"""Procedural Singing Voice Caption builder.

Combines deterministic acoustic, musical, affective, and corpus-metadata signals
into fluent natural-language singing captions and terse conditioning tags —
with **zero LLM hallucinations**:

1. **MIDI / Note Analysis** (:mod:`midi_analyzer`): Stimmfach, exact pitch range
   (e.g. ``G3-E5``), Krumhansl-Schmuckler key/mode, BPM, and tempo/speed bucket.
2. **Humaneness EARS Medium** (:mod:`ears_predictor`): Gender, age, singing
   register, vocal timbre, articulation clarity, genuineness, AudioBox PQ, and
   optional vocal-burst cues.
3. **CLAP2-M Music Emotion-40 + Arousal & Valence** (:mod:`music_emotion_predictor`):
   Music-domain Z-score calibrated top-3 emotions with strict omission below
   ``z < 0.6`` (``>= 2.0`` intense, ``1.2..2.0`` strong, ``0.6..1.2`` subtle),
   plus calibrated Arousal and Valence descriptors.
4. **Corpus Metadata & 497-Subgenre Aesthetics Map** (:mod:`genre_aesthetics_map`):
   Genre, style, mood, language, recording setting, and verified DPO reward slugs.

Supports multiple deterministic natural-language templates, a terse tag mode,
and seeded **on-the-fly attribute dropout** (e.g. ``dropout_prob=0.15``) for
robust generative-model conditioning.
"""
from __future__ import annotations

import random
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .ears_predictor import EarsPrediction, interpret_ears_scores
from .genre_aesthetics_map import AestheticsMapping, map_genre_to_aesthetics
from .midi_analyzer import MidiAnalysis, analyze_midi_notes
from .music_emotion_predictor import (
    EmotionCue,
    MusicEmotionPrediction,
    Z_TIER_SUBTLE,
    interpret_music_emotion,
)

DEFAULT_TRAINING_DROPOUT: float = 0.15

TEMPLATE_NAMES: Tuple[str, ...] = (
    "natural",
    "vocal_first",
    "emotion_led",
    "musical_spec",
    "two_sentence",
    "acestep_cover",
    "tags",
)

RECORDING_SETTINGS: Dict[str, Tuple[str, str]] = {
    "dry_studio": ("dry close-mic studio solo vocal", "dry studio solo vocal"),
    "a_cappella": ("unaccompanied solo a cappella singing voice", "solo a cappella vocal"),
    "isolated_lead": ("clean isolated solo lead vocal", "isolated solo lead vocal"),
    "live_stage": ("expressive live-stage vocal performance", "live vocal performance"),
    "full_mix": ("lead singing voice", "lead vocal"),
}

# Droppable optional attribute slots when dropout_prob > 0 (for training robustness).
DROPPABLE_SLOTS: Tuple[str, ...] = (
    "age",
    "pitch_range",
    "keyscale",
    "tempo_bpm",
    "tempo_bucket",
    "register",
    "timbre",
    "articulation",
    "arousal_valence",
    "metadata_mood",
    "genuineness",
    "vocal_bursts",
)


@dataclass
class SingingCaptionRecord:
    """Complete structured output record for one captioned singing clip."""

    id: str
    caption: str
    terse_caption: str
    template: str
    metadata: Dict[str, Any]
    aesthetics_slug: str
    aesthetics_reward_weights: Dict[str, float]
    stimmfach: Optional[str] = None
    pitch_range: Optional[str] = None
    keyscale: Optional[str] = None
    bpm: Optional[int] = None
    tempo_bucket: Optional[str] = None
    top3_emotions: List[Dict[str, Any]] = field(default_factory=list)
    arousal: Optional[float] = None
    valence: Optional[float] = None
    ears_metrics: Dict[str, Any] = field(default_factory=dict)
    midi_metrics: Dict[str, Any] = field(default_factory=dict)
    dropped_attributes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _stable_hash(text: str) -> int:
    return zlib.crc32(str(text).encode("utf-8")) & 0xFFFFFFFF


def _cap_first(text: str) -> str:
    s = (text or "").strip()
    return s[0].upper() + s[1:] if s else s


def _indef(phrase: str) -> str:
    """Return ``'an <phrase>'`` or ``'a <phrase>'`` with basic English phonetic awareness."""
    s = (phrase or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low.startswith(("uni", "use", "eu", "one", "once")):
        return f"a {s}"
    if low[0] in "aeiou":
        return f"an {s}"
    return f"a {s}"


_REGISTER_PROSE_MAP: Dict[str, str] = {
    "chest voice": "chest voice",
    "head voice": "head voice",
    "mixed belt": "a mixed belt register",
    "breathy": "a breathy vocal register",
    "falsetto": "falsetto",
    "balanced natural register": "a balanced natural register",
}


def _register_in_phrase(register: str) -> str:
    return _REGISTER_PROSE_MAP.get(register, register)


def _join_natural(items: Sequence[str]) -> str:
    clean = [x.strip() for x in items if x and x.strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0]
    if len(clean) == 2:
        return f"{clean[0]} and {clean[1]}"
    return ", ".join(clean[:-1]) + f", and {clean[-1]}"


def _coerce_midi(
    midi: Optional[Union[MidiAnalysis, Mapping[str, Any]]],
    gender: str = "female",
) -> Optional[MidiAnalysis]:
    if midi is None:
        return None
    if isinstance(midi, MidiAnalysis):
        return midi
    if isinstance(midi, Mapping):
        if "notes" in midi and isinstance(midi["notes"], (list, tuple)):
            return analyze_midi_notes(midi["notes"], gender=gender)
        # Accept pre-computed summary dict
        p10 = int(midi.get("p10", 60))
        p50 = int(midi.get("p50", 64))
        p90 = int(midi.get("p90", 69))
        keyscale = str(midi.get("keyscale", "C major"))
        parts = keyscale.split()
        key = str(midi.get("key", parts[0] if parts else "C"))
        mode = str(midi.get("mode", parts[1] if len(parts) > 1 else "major"))
        return MidiAnalysis(
            stimmfach=str(midi.get("stimmfach", "mezzo-soprano" if gender == "female" else "baritone")),
            gender=str(midi.get("gender", gender)),
            p05=int(midi.get("p05", p10)),
            p10=p10,
            p50=p50,
            p90=p90,
            p95=int(midi.get("p95", p90)),
            min_pitch=int(midi.get("min_pitch", p10)),
            max_pitch=int(midi.get("max_pitch", p90)),
            range_str=str(midi.get("range_str", "C4-A4")),
            median_note=str(midi.get("median_note", "E4")),
            range_semitones=int(midi.get("range_semitones", max(0, p90 - p10))),
            full_span_semitones=int(midi.get("full_span_semitones", max(0, p90 - p10))),
            key=key,
            mode=mode,
            keyscale=keyscale,
            key_confidence=float(midi.get("key_confidence", 0.5)),
            bpm=int(midi.get("bpm", 100)),
            tempo_bucket=str(midi.get("tempo_bucket", "moderate steady tempo")),
            notes_per_second=float(midi.get("notes_per_second", midi.get("note_density", 2.5))),
            note_count=int(midi.get("note_count", 0)),
            voiced_duration_s=float(midi.get("voiced_duration_s", 0.0)),
            total_span_s=float(midi.get("total_span_s", 0.0)),
            voiced_fraction=float(midi.get("voiced_fraction", 0.0)),
            mean_note_duration_s=float(midi.get("mean_note_duration_s", 0.0)),
            pitch_std_semitones=float(midi.get("pitch_std_semitones", 0.0)),
            mean_interval_semitones=float(midi.get("mean_interval_semitones", 0.0)),
            tempo_source=str(midi.get("tempo_source", "precomputed")),
        )
    raise TypeError(f"Unsupported midi input type: {type(midi).__name__}")


def _coerce_ears(ears: Optional[Union[EarsPrediction, Mapping[str, Any]]]) -> Optional[EarsPrediction]:
    if ears is None:
        return None
    if isinstance(ears, EarsPrediction):
        return ears
    if isinstance(ears, Mapping):
        if "scores_z" in ears:
            return interpret_ears_scores(
                ears["scores_z"],
                ears.get("scores_raw"),
                burst_proposals=ears.get("burst_event_proposals"),
            )
        return EarsPrediction(
            gender=str(ears.get("gender", "female")),
            gender_z=float(ears.get("gender_z", 0.0)),
            age_label=str(ears.get("age_label", "adult")),
            age_z=float(ears.get("age_z", 0.0)),
            register=str(ears.get("register", "balanced natural register")),
            register_scores=dict(ears.get("register_scores", {})),
            timbre_cues=list(ears.get("timbre_cues", ["clear"])),
            genuineness=float(ears.get("genuineness", 3.5)),
            genuineness_z=float(ears.get("genuineness_z", 0.0)),
            genuineness_label=str(ears.get("genuineness_label", "genuine")),
            audiobox_pq=float(ears.get("audiobox_pq", ears.get("pq", 7.0))),
            audiobox_ce=float(ears["audiobox_ce"]) if ears.get("audiobox_ce") is not None else None,
            articulation_clarity=str(ears.get("articulation_clarity", "clear articulation")),
            articulation_z=float(ears.get("articulation_z", 0.0)),
            vocal_bursts=list(ears.get("vocal_bursts", [])),
        )
    raise TypeError(f"Unsupported ears input type: {type(ears).__name__}")


def _coerce_music_emotion(
    music_emotion: Optional[Union[MusicEmotionPrediction, Mapping[str, Any]]],
    seed: int = 0,
) -> Optional[MusicEmotionPrediction]:
    if music_emotion is None:
        return None
    if isinstance(music_emotion, MusicEmotionPrediction):
        # Enforce strict Z >= 0.6 filter defensively even on externally constructed objects
        filtered = [e for e in music_emotion.top3_emotions if float(e.z) >= Z_TIER_SUBTLE][:3]
        if len(filtered) != len(music_emotion.top3_emotions):
            return MusicEmotionPrediction(
                top3_emotions=filtered,
                arousal=music_emotion.arousal,
                arousal_z=music_emotion.arousal_z,
                arousal_label=music_emotion.arousal_label,
                valence=music_emotion.valence,
                valence_z=music_emotion.valence_z,
                valence_label=music_emotion.valence_label,
                all_emotions_z=music_emotion.all_emotions_z,
                all_emotions_raw=music_emotion.all_emotions_raw,
            )
        return music_emotion
    if isinstance(music_emotion, Mapping):
        return interpret_music_emotion(
            raw_scores=music_emotion.get("raw_scores"),
            z_scores=music_emotion.get("z_scores"),
            arousal=music_emotion.get("arousal"),
            valence=music_emotion.get("valence"),
            arousal_z=music_emotion.get("arousal_z"),
            valence_z=music_emotion.get("valence_z"),
            seed=seed,
        )
    raise TypeError(f"Unsupported music_emotion input type: {type(music_emotion).__name__}")


def _resolve_template(template: str, seed: int, clip_id: str) -> str:
    if template == "random":
        natural_pool = [t for t in TEMPLATE_NAMES if t != "tags"]
        rng = random.Random((int(seed) ^ _stable_hash(clip_id) ^ 0x51A7F3) & 0xFFFFFFFF)
        return rng.choice(natural_pool)
    if template in TEMPLATE_NAMES:
        return template
    return "natural"


def _sample_dropped_slots(dropout_prob: float, seed: int, clip_id: str) -> set[str]:
    if dropout_prob <= 0.0:
        return set()
    p = min(0.95, max(0.0, float(dropout_prob)))
    rng = random.Random((int(seed) ^ _stable_hash(f"drop:{clip_id}")) & 0xFFFFFFFF)
    return {slot for slot in DROPPABLE_SLOTS if rng.random() < p}


def _dedup_moods_against_emotions(
    moods: Sequence[str],
    emotions: Sequence[EmotionCue],
) -> List[str]:
    emo_words = set()
    for e in emotions:
        for tok in (e.name.lower(), e.adjective.lower(), e.noun.lower()):
            emo_words.update(tok.replace("/", " ").split())
    out: List[str] = []
    for m in moods:
        m_low = m.strip().lower()
        if not m_low or m_low in ("neutral", "none", "unknown"):
            continue
        m_toks = set(m_low.replace("-", " ").split())
        if m_toks and m_toks.issubset(emo_words):
            continue
        out.append(m_low)
    return out[:2]


def _compose_components(
    midi: Optional[MidiAnalysis],
    ears: Optional[EarsPrediction],
    emo: Optional[MusicEmotionPrediction],
    aes: AestheticsMapping,
    *,
    recording_setting: Optional[str],
    dropped: set[str],
) -> Dict[str, Any]:
    """Assemble normalized, dropout-filtered natural & terse phrase components."""
    # Recording setting
    setting_key = (recording_setting or "").strip().lower()
    if not setting_key:
        setting_key = "a_cappella" if aes.is_a_cappella else "dry_studio"
    if setting_key in RECORDING_SETTINGS:
        setting_prose, setting_tag = RECORDING_SETTINGS[setting_key]
    else:
        setting_prose = setting_tag = recording_setting.strip() if recording_setting else "solo singing voice"

    # Voice identity: age + gender + Stimmfach + pitch range
    id_bits: List[str] = []
    if ears and "age" not in dropped and ears.age_label:
        id_bits.append(ears.age_label)
    gender_val = ears.gender if ears else (midi.gender if midi else "")
    if gender_val and gender_val != "unknown":
        id_bits.append(gender_val)
    if midi and midi.stimmfach:
        id_bits.append(midi.stimmfach)
    elif id_bits:
        id_bits.append("singer")
    voice_identity = " ".join(id_bits).strip() or "singing voice"

    pitch_range = midi.range_str if (midi and "pitch_range" not in dropped and midi.range_str) else ""
    identity_with_range = f"{voice_identity} ({pitch_range})" if pitch_range else voice_identity

    # Genre & style & language
    lang_name = aes.language_name
    genre_bits: List[str] = []
    if aes.normalized_genre:
        genre_bits.append(aes.normalized_genre)
    for st in aes.normalized_styles:
        if st.lower() not in " ".join(genre_bits).lower():
            genre_bits.append(st)
    genre_phrase = ", ".join(genre_bits[:3])

    # Musical structure: key/mode, tempo bucket, BPM
    keyscale = midi.keyscale if (midi and "keyscale" not in dropped and midi.keyscale) else ""
    tempo_bucket = midi.tempo_bucket if (midi and "tempo_bucket" not in dropped and midi.tempo_bucket) else ""
    bpm_str = f"{midi.bpm} BPM" if (midi and "tempo_bpm" not in dropped and midi.bpm) else ""
    if tempo_bucket and bpm_str:
        tempo_prose = f"{tempo_bucket} ({bpm_str})"
    elif tempo_bucket:
        tempo_prose = tempo_bucket
    elif bpm_str:
        tempo_prose = f"around {bpm_str}"
    else:
        tempo_prose = ""

    # Vocal timbre, register, articulation, genuineness, bursts
    timbre_list = list(ears.timbre_cues) if (ears and "timbre" not in dropped) else []
    timbre_prose = _join_natural(timbre_list)
    register_prose = (
        ears.register
        if (ears and "register" not in dropped and ears.register)
        else ""
    )
    articulation_prose = (
        ears.articulation_clarity
        if (ears and "articulation" not in dropped and ears.articulation_clarity)
        else ""
    )
    genuineness_prose = (
        ears.genuineness_label
        if (ears and "genuineness" not in dropped and ears.genuineness_label)
        else ""
    )
    bursts_list = (
        list(ears.vocal_bursts)
        if (ears and "vocal_bursts" not in dropped and ears.vocal_bursts)
        else []
    )

    # Z-score calibrated music emotions (strictly >= 0.6) + metadata moods + Arousal/Valence
    emo_cues = list(emo.top3_emotions) if emo else []
    emo_phrases = [c.phrase for c in emo_cues]
    emo_tags = [c.tag for c in emo_cues]
    meta_moods = (
        _dedup_moods_against_emotions(aes.normalized_moods, emo_cues)
        if "metadata_mood" not in dropped
        else []
    )
    all_emo_prose = _join_natural(emo_phrases + meta_moods)

    arousal_prose = emo.arousal_label if (emo and "arousal_valence" not in dropped) else ""
    valence_prose = emo.valence_label if (emo and "arousal_valence" not in dropped) else ""

    # Terse tags (zero filler)
    tags: List[str] = [setting_tag]
    if voice_identity:
        tags.append(voice_identity)
    if pitch_range:
        tags.append(pitch_range)
    if lang_name:
        tags.append(lang_name)
    if genre_bits:
        tags.extend(g.lower() for g in genre_bits[:2])
    if keyscale:
        tags.append(keyscale)
    if tempo_bucket:
        tags.append(tempo_bucket)
    if bpm_str:
        tags.append(bpm_str)
    if register_prose and register_prose != "balanced natural register":
        tags.append(register_prose)
    tags.extend(timbre_list[:3])
    if articulation_prose and articulation_prose != "clear articulation":
        tags.append(articulation_prose)
    tags.extend(emo_tags)
    tags.extend(meta_moods)
    if arousal_prose and arousal_prose != "moderate, balanced energy":
        tags.append(arousal_prose)
    if valence_prose and valence_prose != "bittersweet, balanced emotional tone":
        tags.append(valence_prose)
    if genuineness_prose and genuineness_prose != "genuine":
        # Avoid echoing an identical mood word already emitted (e.g. "heartfelt" + "deeply heartfelt")
        if not any(m in genuineness_prose.lower() for m in meta_moods):
            tags.append(genuineness_prose)
    tags.extend(bursts_list)

    # Deduplicate terse tags preserving order
    dedup_tags: List[str] = []
    seen_t = set()
    for t in tags:
        tl = t.strip().lower()
        if tl and tl not in seen_t:
            seen_t.add(tl)
            dedup_tags.append(t.strip())

    return {
        "setting_key": setting_key,
        "setting_prose": setting_prose,
        "setting_tag": setting_tag,
        "voice_identity": voice_identity,
        "identity_with_range": identity_with_range,
        "pitch_range": pitch_range,
        "lang_name": lang_name,
        "genre_phrase": genre_phrase,
        "keyscale": keyscale,
        "tempo_bucket": tempo_bucket,
        "bpm_str": bpm_str,
        "tempo_prose": tempo_prose,
        "timbre_list": timbre_list,
        "timbre_prose": timbre_prose,
        "register_prose": register_prose,
        "articulation_prose": articulation_prose,
        "genuineness_prose": genuineness_prose,
        "bursts_list": bursts_list,
        "emo_phrases": emo_phrases,
        "meta_moods": meta_moods,
        "all_emo_prose": all_emo_prose,
        "arousal_prose": arousal_prose,
        "valence_prose": valence_prose,
        "terse_tags": dedup_tags,
    }


def _render_natural(c: Dict[str, Any]) -> str:
    lead = f"{_cap_first(_indef(c['setting_prose']))} performed by {_indef(c['identity_with_range'])}"
    perf_bits: List[str] = []
    if c["lang_name"] and c["genre_phrase"]:
        perf_bits.append(f"singing {c['lang_name']} {c['genre_phrase']}")
    elif c["genre_phrase"]:
        perf_bits.append(f"in {c['genre_phrase']} style")
    elif c["lang_name"]:
        perf_bits.append(f"in {c['lang_name']}")
    if c["keyscale"]:
        perf_bits.append(f"in {c['keyscale']}")
    if c["tempo_prose"]:
        perf_bits.append(f"at {_indef(c['tempo_prose'])}")
    s1 = lead + (", " + " ".join(perf_bits) if perf_bits else "") + "."

    vocal_bits: List[str] = []
    reg_in = _register_in_phrase(c["register_prose"]) if c["register_prose"] else ""
    if c["timbre_prose"] and reg_in:
        vocal_bits.append(f"{_indef(c['timbre_prose'])} timbre in {reg_in}")
    elif c["timbre_prose"]:
        vocal_bits.append(f"{_indef(c['timbre_prose'])} timbre")
    elif reg_in:
        vocal_bits.append(reg_in)
    if c["articulation_prose"]:
        vocal_bits.append(c["articulation_prose"])
    if c["genuineness_prose"]:
        vocal_bits.append(f"{_indef(c['genuineness_prose'])} delivery")
    s2 = f"The voice features {_join_natural(vocal_bits)}." if vocal_bits else ""

    emo_bits: List[str] = []
    if c["all_emo_prose"]:
        emo_bits.append(f"{c['all_emo_prose']}")
    av_bits = [x for x in (c["valence_prose"], c["arousal_prose"]) if x]
    if av_bits:
        emo_bits.append(f"with {' and '.join(av_bits)}")
    if c["bursts_list"]:
        emo_bits.append(f"accented by {_join_natural(c['bursts_list'])}")
    s3 = f"Emotionally, the performance feels {', '.join(emo_bits)}." if emo_bits else ""
    return " ".join(s for s in (s1, s2, s3) if s)


def _render_vocal_first(c: Dict[str, Any]) -> str:
    bits: List[str] = [_cap_first(c["identity_with_range"])]
    if c["timbre_prose"]:
        bits.append(f"with {_indef(c['timbre_prose'])} tone")
    if c["register_prose"]:
        bits.append(f"sung in {_register_in_phrase(c['register_prose'])}")
    if c["articulation_prose"]:
        bits.append(f"with {c['articulation_prose']}")
    s1 = " ".join(bits) + "."

    ctx: List[str] = [c["setting_prose"]]
    if c["lang_name"] and c["genre_phrase"]:
        ctx.append(f"{c['lang_name']} {c['genre_phrase']}")
    elif c["genre_phrase"]:
        ctx.append(c["genre_phrase"])
    elif c["lang_name"]:
        ctx.append(f"{c['lang_name']} vocal")
    if c["keyscale"]:
        ctx.append(c["keyscale"])
    if c["tempo_prose"]:
        ctx.append(c["tempo_prose"])
    s2 = _cap_first(", ".join(ctx)) + "."

    feel_parts: List[str] = []
    if c["all_emo_prose"]:
        feel_parts.append(f"{c['all_emo_prose']} emotion")
    if c["valence_prose"]:
        feel_parts.append(c["valence_prose"])
    if c["arousal_prose"]:
        feel_parts.append(c["arousal_prose"])
    if c["genuineness_prose"]:
        feel_parts.append(f"{c['genuineness_prose']} expression")
    if c["bursts_list"]:
        feel_parts.append(_join_natural(c["bursts_list"]))
    s3 = f"Conveys {_join_natural(feel_parts)}." if feel_parts else ""
    return " ".join(s for s in (s1, s2, s3) if s)


def _render_emotion_led(c: Dict[str, Any]) -> str:
    emo_lead_parts: List[str] = []
    if c["all_emo_prose"]:
        emo_lead_parts.append(_cap_first(c["all_emo_prose"]))
    elif c["valence_prose"]:
        emo_lead_parts.append(_cap_first(c["valence_prose"]))
    else:
        emo_lead_parts.append("Expressive")

    head_bits: List[str] = []
    if c["lang_name"]:
        head_bits.append(c["lang_name"])
    if c["genre_phrase"]:
        head_bits.append(c["genre_phrase"])
    head_bits.append(c["setting_prose"])
    s1 = f"{emo_lead_parts[0]} {' '.join(head_bits)} by {_indef(c['identity_with_range'])}."

    details: List[str] = []
    if c["keyscale"] and c["tempo_prose"]:
        details.append(f"set in {c['keyscale']} at {_indef(c['tempo_prose'])}")
    elif c["keyscale"]:
        details.append(f"set in {c['keyscale']}")
    elif c["tempo_prose"]:
        details.append(f"paced at {_indef(c['tempo_prose'])}")
    if c["timbre_prose"] or c["register_prose"]:
        reg_in = _register_in_phrase(c["register_prose"]) if c["register_prose"] else ""
        t_reg = " in ".join(x for x in (f"{c['timbre_prose']} timbre" if c["timbre_prose"] else "", reg_in) if x)
        details.append(f"delivered with {t_reg}")
    if c["arousal_prose"]:
        details.append(c["arousal_prose"])
    if c["valence_prose"] and c["all_emo_prose"]:
        details.append(c["valence_prose"])
    if c["articulation_prose"]:
        details.append(c["articulation_prose"])
    if c["bursts_list"]:
        details.append(f"featuring {_join_natural(c['bursts_list'])}")
    s2 = _cap_first(", ".join(details)) + "." if details else ""
    return " ".join(s for s in (s1, s2) if s)


def _render_musical_spec(c: Dict[str, Any]) -> str:
    segs: List[str] = [f"Voice: {_cap_first(c['identity_with_range'])} ({c['setting_tag']})"]
    style_bits = [x for x in (c["lang_name"], c["genre_phrase"]) if x]
    if style_bits:
        segs.append("Style: " + " ".join(style_bits))
    mus_bits = [x for x in (c["keyscale"], c["tempo_prose"]) if x]
    if mus_bits:
        segs.append("Music: " + ", ".join(mus_bits))
    ac_bits = [x for x in (c["timbre_prose"], c["register_prose"], c["articulation_prose"]) if x]
    if ac_bits:
        segs.append("Acoustics: " + ", ".join(ac_bits))
    aff_bits = [x for x in (c["all_emo_prose"], c["valence_prose"], c["arousal_prose"], c["genuineness_prose"]) if x]
    if aff_bits:
        segs.append("Affect: " + ", ".join(aff_bits))
    if c["bursts_list"]:
        segs.append("Cues: " + ", ".join(c["bursts_list"]))
    return " | ".join(segs) + "."


def _render_two_sentence(c: Dict[str, Any]) -> str:
    p1: List[str] = [_cap_first(c["setting_prose"]), c["identity_with_range"]]
    if c["lang_name"] and c["genre_phrase"]:
        p1.append(f"{c['lang_name']} {c['genre_phrase']}")
    elif c["genre_phrase"]:
        p1.append(c["genre_phrase"])
    elif c["lang_name"]:
        p1.append(c["lang_name"])
    if c["keyscale"]:
        p1.append(c["keyscale"])
    if c["tempo_prose"]:
        p1.append(c["tempo_prose"])
    s1 = ", ".join(p1) + "."

    p2: List[str] = []
    if c["timbre_prose"]:
        p2.append(f"{c['timbre_prose']} timbre")
    if c["register_prose"]:
        p2.append(c["register_prose"])
    if c["articulation_prose"]:
        p2.append(c["articulation_prose"])
    if c["all_emo_prose"]:
        p2.append(f"{c['all_emo_prose']} emotional delivery")
    if c["valence_prose"] and c["arousal_prose"]:
        p2.append(f"{c['valence_prose']} with {c['arousal_prose']}")
    elif c["arousal_prose"]:
        p2.append(c["arousal_prose"])
    elif c["valence_prose"]:
        p2.append(c["valence_prose"])
    if c["genuineness_prose"]:
        p2.append(f"{c['genuineness_prose']} phrasing")
    if c["bursts_list"]:
        p2.append(f"punctuated by {_join_natural(c['bursts_list'])}")
    s2 = _cap_first(", ".join(p2)) + "." if p2 else ""
    return " ".join(s for s in (s1, s2) if s)


def _render_acestep_cover(c: Dict[str, Any]) -> str:
    parts: List[str] = [_cap_first(c["setting_prose"]), c["identity_with_range"]]
    if c["lang_name"]:
        parts.append(f"{c['lang_name']} vocal performance")
    if c["genre_phrase"]:
        parts.append(f"{c['genre_phrase']} style")
    if c["keyscale"]:
        parts.append(c["keyscale"])
    if c["tempo_prose"]:
        parts.append(c["tempo_prose"])
    if c["all_emo_prose"]:
        parts.append(f"{c['all_emo_prose']} delivery")
    if c["valence_prose"]:
        parts.append(c["valence_prose"])
    if c["arousal_prose"]:
        parts.append(c["arousal_prose"])
    if c["timbre_prose"] and c["register_prose"]:
        parts.append(f"{c['timbre_prose']} timbre in {c['register_prose']}")
    elif c["timbre_prose"]:
        parts.append(f"{c['timbre_prose']} timbre")
    elif c["register_prose"]:
        parts.append(c["register_prose"])
    if c["articulation_prose"]:
        parts.append(c["articulation_prose"])
    if c["setting_key"] in ("dry_studio", "a_cappella", "isolated_lead"):
        parts.append("pure human singing voice only, no instruments, no accompaniment")
    return ", ".join(parts)


def _render_tags(c: Dict[str, Any]) -> str:
    return ", ".join(c["terse_tags"]) if c["terse_tags"] else "solo singing voice"


_TEMPLATE_RENDERERS = {
    "natural": _render_natural,
    "vocal_first": _render_vocal_first,
    "emotion_led": _render_emotion_led,
    "musical_spec": _render_musical_spec,
    "two_sentence": _render_two_sentence,
    "acestep_cover": _render_acestep_cover,
    "tags": _render_tags,
}


def build_singing_caption(
    *,
    clip_id: str = "clip",
    midi: Optional[Union[MidiAnalysis, Mapping[str, Any]]] = None,
    ears: Optional[Union[EarsPrediction, Mapping[str, Any]]] = None,
    music_emotion: Optional[Union[MusicEmotionPrediction, Mapping[str, Any]]] = None,
    genre: Optional[str] = None,
    style: Optional[Union[str, Sequence[str]]] = None,
    mood: Optional[Union[str, Sequence[str]]] = None,
    language: Optional[str] = None,
    recording_setting: Optional[str] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
    template: str = "natural",
    dropout_prob: float = 0.0,
    seed: int = 0,
) -> SingingCaptionRecord:
    """Build a zero-hallucination procedural singing voice caption + structured record.

    Parameters
    ----------
    clip_id:
        Identifier for the clip (also salts deterministic template/dropout sampling).
    midi:
        :class:`MidiAnalysis` (or precomputed dict / ``{"notes": [...]}``).
    ears:
        :class:`EarsPrediction` (or precomputed dict / ``{"scores_z": ...}``).
    music_emotion:
        :class:`MusicEmotionPrediction` (or precomputed dict with ``raw_scores`` /
        ``z_scores`` / ``arousal`` / ``valence``).
    genre, style, mood, language:
        Optional corpus metadata integrated directly into the caption and mapped
        to verified 497-subgenre aesthetic slugs.
    recording_setting:
        One of ``dry_studio``, ``a_cappella``, ``isolated_lead``, ``live_stage``,
        ``full_mix``, or any custom description.
    template:
        Caption template name in :data:`TEMPLATE_NAMES`, or ``"random"`` for
        deterministic seeded rotation across natural templates.
    dropout_prob:
        Per-slot attribute dropout probability in ``[0.0, 1.0)`` (use ``0.15``
        during generative training for classifier-free guidance & partial-prompt
        robustness; default ``0.0`` for complete captions).
    seed:
        Deterministic RNG seed for template rotation, adverb choice, and dropout.
    """
    ears_obj = _coerce_ears(ears)
    gender_hint = ears_obj.gender if ears_obj else "female"
    midi_obj = _coerce_midi(midi, gender=gender_hint)
    emo_obj = _coerce_music_emotion(music_emotion, seed=seed)
    aes = map_genre_to_aesthetics(
        genre=genre,
        style=style,
        mood=mood,
        language=language,
        extra_metadata=extra_metadata,
    )

    resolved_template = _resolve_template(template, seed=seed, clip_id=clip_id)
    dropped = _sample_dropped_slots(dropout_prob, seed=seed, clip_id=clip_id)
    comps = _compose_components(
        midi_obj,
        ears_obj,
        emo_obj,
        aes,
        recording_setting=recording_setting,
        dropped=dropped,
    )

    caption_text = _TEMPLATE_RENDERERS[resolved_template](comps)
    terse_text = _render_tags(comps)

    meta_out: Dict[str, Any] = {
        "genre": aes.normalized_genre,
        "styles": aes.normalized_styles,
        "moods": aes.normalized_moods,
        "language_code": aes.language_code,
        "language_name": aes.language_name,
        "recording_setting": comps["setting_key"],
        "is_a_cappella": aes.is_a_cappella,
        "aesthetics_match_via": aes.matched_via,
        "aesthetics_display_name": aes.display_name,
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k not in meta_out:
                meta_out[k] = v

    return SingingCaptionRecord(
        id=str(clip_id),
        caption=caption_text,
        terse_caption=terse_text,
        template=resolved_template,
        metadata=meta_out,
        aesthetics_slug=aes.primary_slug,
        aesthetics_reward_weights=aes.reward_weights,
        stimmfach=midi_obj.stimmfach if midi_obj else None,
        pitch_range=midi_obj.range_str if midi_obj else None,
        keyscale=midi_obj.keyscale if midi_obj else None,
        bpm=midi_obj.bpm if midi_obj else None,
        tempo_bucket=midi_obj.tempo_bucket if midi_obj else None,
        top3_emotions=[e.to_dict() for e in emo_obj.top3_emotions] if emo_obj else [],
        arousal=emo_obj.arousal if emo_obj else None,
        valence=emo_obj.valence if emo_obj else None,
        ears_metrics=ears_obj.to_dict() if ears_obj else {},
        midi_metrics=midi_obj.to_dict() if midi_obj else {},
        dropped_attributes=sorted(dropped),
    )


def build_training_caption(
    *,
    dropout_prob: float = DEFAULT_TRAINING_DROPOUT,
    template: str = "random",
    **kwargs: Any,
) -> SingingCaptionRecord:
    """Convenience wrapper enabling 15% attribute dropout and seeded template rotation."""
    return build_singing_caption(dropout_prob=dropout_prob, template=template, **kwargs)
