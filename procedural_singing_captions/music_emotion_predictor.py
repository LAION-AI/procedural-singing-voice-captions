"""Wrapper around ``laion/clap2m-music-emotion40-arousal-valence`` on frozen CLAP2-M.

Predicts 42 independent music-domain affective dimensions simultaneously:

- **40 EmoNet-40 Music Emotions** (`0..5` scale), Z-score calibrated against
  ``emotion42_music_zscore_stats.json`` (69,803 real music segments).
- **Arousal** (`0..5` scale: serene/still -> explosive/high-energy).
- **Valence** (`-2..+2` scale: deeply sombre/dark -> radiant/euphoric).

Z-score intensity buckets used across all captions:
- ``z >= 2.0`` -> intense tier (``intensely`` / ``overwhelmingly``)
- ``1.2 <= z < 2.0`` -> strong tier (``strongly`` / ``deeply``)
- ``0.6 <= z < 1.2`` -> subtle tier (``subtly`` / ``mildly``)
- ``z < 0.6`` -> **omitted** (never pad weak background emotions)
"""
from __future__ import annotations

import json
import math
import random
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

CLAP2M_REPO = "hf-hub:laion/clap2-medium-audioxl-s1B"
EMOTION42_REPO = "laion/clap2m-music-emotion40-arousal-valence"
EMOTION42_WEIGHTS_FILE = "clap2m_emotion42_stacked_bf16.pt"
TARGET_SR = 32_000

_DATA_DIR = Path(__file__).resolve().parent / "data"
BUNDLED_STATS_PATH = _DATA_DIR / "emotion42_music_zscore_stats.json"

# Exact Z-score thresholds for procedural singing captions
Z_TIER_INTENSE = 2.0
Z_TIER_STRONG = 1.2
Z_TIER_SUBTLE = 0.6

INTENSITY_ADVERBS: Dict[str, Tuple[str, ...]] = {
    "intense": ("intensely", "overwhelmingly"),
    "strong": ("strongly", "deeply"),
    "subtle": ("subtly", "mildly"),
}

# Clean natural-language adjective & noun forms for all 40 EmoNet music emotions.
EMOTION_PHRASE_MAP: Dict[str, Dict[str, str]] = {
    "Affection": {"adj": "affectionate", "noun": "affection"},
    "Amusement": {"adj": "amused", "noun": "amusement"},
    "Anger": {"adj": "angry", "noun": "anger"},
    "Astonishment / Surprise": {"adj": "astonished", "noun": "wonder"},
    "Awe": {"adj": "awe-struck", "noun": "awe"},
    "Bitterness": {"adj": "bitter", "noun": "bitterness"},
    "Concentration": {"adj": "focused", "noun": "concentration"},
    "Confusion": {"adj": "bewildered", "noun": "confusion"},
    "Contemplation": {"adj": "contemplative", "noun": "contemplation"},
    "Contempt": {"adj": "scornful", "noun": "contempt"},
    "Contentment": {"adj": "content", "noun": "contentment"},
    "Disappointment": {"adj": "disappointed", "noun": "disappointment"},
    "Disgust": {"adj": "repulsed", "noun": "disgust"},
    "Distress": {"adj": "distressed", "noun": "distress"},
    "Doubt": {"adj": "hesitant", "noun": "doubt"},
    "Elation": {"adj": "elated", "noun": "elation"},
    "Embarrassment": {"adj": "bashful", "noun": "embarrassment"},
    "Emotional Numbness": {"adj": "emotionally detached", "noun": "numbness"},
    "Fatigue / Exhaustion": {"adj": "weary", "noun": "exhaustion"},
    "Fear": {"adj": "fearful", "noun": "fear"},
    "Helplessness": {"adj": "vulnerable", "noun": "helplessness"},
    "Hope / Enthusiasm": {"adj": "hopeful", "noun": "hope and enthusiasm"},
    "Impatience / Irritability": {"adj": "restless", "noun": "impatience"},
    "Infatuation": {"adj": "infatuated", "noun": "romantic yearning"},
    "Interest": {"adj": "engaged", "noun": "curiosity"},
    "Altered States": {"adj": "dreamy and trance-like", "noun": "dreamy reverie"},
    "Jealousy / Envy": {"adj": "envious", "noun": "jealousy"},
    "Longing": {"adj": "longing", "noun": "longing"},
    "Malevolence / Malice": {"adj": "menacing", "noun": "dark menace"},
    "Pain": {"adj": "anguished", "noun": "heartache"},
    "Pleasure / Ecstasy": {"adj": "ecstatic", "noun": "euphoria"},
    "Pride": {"adj": "proud", "noun": "pride"},
    "Relief": {"adj": "relieved", "noun": "relief"},
    "Sadness": {"adj": "sad", "noun": "sadness"},
    "Sexual Lust": {"adj": "sensual", "noun": "sensuality"},
    "Shame": {"adj": "remorseful", "noun": "shame"},
    "Sourness": {"adj": "wry", "noun": "sourness"},
    "Teasing": {"adj": "playfully teasing", "noun": "playfulness"},
    "Gratitude": {"adj": "grateful", "noun": "gratitude"},
    "Triumph": {"adj": "triumphant", "noun": "triumph"},
}


@dataclass
class EmotionCue:
    """Single Z-score-calibrated emotion selected for caption rendering."""

    name: str
    raw: float
    z: float
    tier: str
    adverb: str
    adjective: str
    noun: str
    phrase: str
    tag: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MusicEmotionPrediction:
    """Structured output of CLAP2-M Music Emotion-40 + Arousal & Valence."""

    top3_emotions: List[EmotionCue]
    arousal: float
    arousal_z: float
    arousal_label: str
    valence: float
    valence_z: float
    valence_label: str
    all_emotions_z: Dict[str, float] = field(default_factory=dict)
    all_emotions_raw: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "top3_emotions": [e.to_dict() for e in self.top3_emotions],
            "arousal": self.arousal,
            "arousal_z": self.arousal_z,
            "arousal_label": self.arousal_label,
            "valence": self.valence,
            "valence_z": self.valence_z,
            "valence_label": self.valence_label,
        }


def _stable_hash(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def load_music_emotion_stats(stats_path: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, float]]:
    """Load bundled (or custom) ``emotion42_music_zscore_stats.json`` indexed by head name."""
    p = Path(stats_path) if stats_path else BUNDLED_STATS_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, float]] = {}
    for row in data["heads"]:
        out[str(row["head"])] = {
            "pred_mean": float(row["pred_mean"]),
            "pred_std": max(1e-4, float(row["pred_std"])),
            "clip_min": float(row.get("clip_min", 0.0)),
            "clip_max": float(row.get("clip_max", 5.0)),
        }
    return out


def z_to_intensity_tier(z: float) -> Optional[str]:
    """Map emotion Z-score to intensity tier, or ``None`` if ``z < 0.6`` (omitted)."""
    if z >= Z_TIER_INTENSE:
        return "intense"
    if z >= Z_TIER_STRONG:
        return "strong"
    if z >= Z_TIER_SUBTLE:
        return "subtle"
    return None


def describe_arousal(arousal: float, arousal_z: Optional[float] = None) -> str:
    """Convert Arousal (``0..5``) into a crisp natural-language energy descriptor."""
    a = float(arousal)
    if a < 1.65 or (arousal_z is not None and arousal_z <= -1.90):
        return "serene, ultra-low energy"
    if a < 2.40 or (arousal_z is not None and arousal_z <= -0.75):
        return "calm, restrained energy"
    if a <= 3.35 and (arousal_z is None or -0.75 < arousal_z < 0.75):
        return "moderate, balanced energy"
    if a <= 4.10 and (arousal_z is None or arousal_z < 1.85):
        return "high-energy, driving intensity"
    return "explosive, peak-energy intensity"


def describe_valence(valence: float, valence_z: Optional[float] = None) -> str:
    """Convert Valence (``-2..+2``) into a crisp natural-language mood polarity descriptor."""
    v = float(valence)
    if v <= -0.85 or (valence_z is not None and valence_z <= -1.7):
        return "deeply sombre and dark"
    if v <= -0.15 or (valence_z is not None and valence_z <= -0.75):
        return "melancholic, brooding mood"
    if v < 0.55 and (valence_z is None or -0.75 < valence_z < 0.65):
        return "bittersweet, balanced emotional tone"
    if v < 1.15 and (valence_z is None or valence_z < 1.45):
        return "warm, uplifting mood"
    return "radiant, joyful brightness"


def _resolve_emotion_head_name(name: str, stats: Mapping[str, Any]) -> Optional[str]:
    if name in stats:
        return name
    norm = name.strip().lower().replace("_", " ").replace("/", " ")
    norm = " ".join(norm.split())
    for k in stats:
        kn = " ".join(k.lower().replace("_", " ").replace("/", " ").split())
        if kn == norm:
            return k
    # Short aliases
    alias_map = {
        "hope": "Hope / Enthusiasm",
        "enthusiasm": "Hope / Enthusiasm",
        "optimism": "Hope / Enthusiasm",
        "surprise": "Astonishment / Surprise",
        "astonishment": "Astonishment / Surprise",
        "ecstasy": "Pleasure / Ecstasy",
        "pleasure": "Pleasure / Ecstasy",
        "exhaustion": "Fatigue / Exhaustion",
        "fatigue": "Fatigue / Exhaustion",
        "irritability": "Impatience / Irritability",
        "malice": "Malevolence / Malice",
        "thankfulness": "Gratitude",
        "envy": "Jealousy / Envy",
        "jealousy": "Jealousy / Envy",
    }
    return alias_map.get(norm)


def calibrate_emotion42_scores(
    raw_scores: Mapping[str, float],
    *,
    stats: Optional[Mapping[str, Mapping[str, float]]] = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute music-domain Z-scores from raw CLAP2-M Emotion-40 + Arousal/Valence scores."""
    st = stats or load_music_emotion_stats()
    clipped_raw: Dict[str, float] = {}
    z_scores: Dict[str, float] = {}
    for k, val in raw_scores.items():
        head = _resolve_emotion_head_name(k, st)
        if head is None:
            continue
        meta = st[head]
        r = float(np.clip(float(val), meta["clip_min"], meta["clip_max"]))
        z = (r - meta["pred_mean"]) / max(1e-4, meta["pred_std"])
        clipped_raw[head] = round(r, 4)
        z_scores[head] = round(float(z), 4)
    return clipped_raw, z_scores


def interpret_music_emotion(
    *,
    raw_scores: Optional[Mapping[str, float]] = None,
    z_scores: Optional[Mapping[str, float]] = None,
    arousal: Optional[float] = None,
    valence: Optional[float] = None,
    arousal_z: Optional[float] = None,
    valence_z: Optional[float] = None,
    top_k: int = 3,
    min_z: float = Z_TIER_SUBTLE,
    min_raw: float = 0.0,
    seed: int = 0,
    stats: Optional[Mapping[str, Mapping[str, float]]] = None,
) -> MusicEmotionPrediction:
    """Build a :class:`MusicEmotionPrediction` from raw and/or Z-scored emotion dicts.

    Works completely offline without GPU or PyTorch. Emotions with ``z < min_z``
    (default ``0.6``) are strictly omitted.
    """
    st = stats or load_music_emotion_stats()
    calc_raw: Dict[str, float] = {}
    calc_z: Dict[str, float] = {}

    if raw_scores:
        calc_raw, calc_z = calibrate_emotion42_scores(raw_scores, stats=st)

    if z_scores:
        for k, zv in z_scores.items():
            head = _resolve_emotion_head_name(k, st) or k
            calc_z[head] = round(float(zv), 4)
            if head not in calc_raw and head in st:
                meta = st[head]
                approx_raw = float(np.clip(meta["pred_mean"] + float(zv) * meta["pred_std"], meta["clip_min"], meta["clip_max"]))
                calc_raw[head] = round(approx_raw, 4)

    # Arousal & Valence resolution
    a_meta = st["Arousal"]
    v_meta = st["Valence"]
    if arousal is None:
        if "Arousal" in calc_raw:
            arousal = calc_raw["Arousal"]
        elif arousal_z is not None:
            arousal = float(np.clip(a_meta["pred_mean"] + arousal_z * a_meta["pred_std"], 0.0, 5.0))
        else:
            arousal = a_meta["pred_mean"]
    if arousal_z is None:
        arousal_z = calc_z.get("Arousal", (float(arousal) - a_meta["pred_mean"]) / a_meta["pred_std"])

    if valence is None:
        if "Valence" in calc_raw:
            valence = calc_raw["Valence"]
        elif valence_z is not None:
            valence = float(np.clip(v_meta["pred_mean"] + valence_z * v_meta["pred_std"], -2.0, 2.0))
        else:
            valence = v_meta["pred_mean"]
    if valence_z is None:
        valence_z = calc_z.get("Valence", (float(valence) - v_meta["pred_mean"]) / v_meta["pred_std"])

    # Rank 40 emotions by music-domain Z-score and apply strict Z >= 0.6 cutoff
    emo_candidates: List[Tuple[str, float, float]] = []
    for head, zv in calc_z.items():
        if head in ("Arousal", "Valence"):
            continue
        rv = float(calc_raw.get(head, 0.0))
        if zv >= min_z and rv >= min_raw:
            emo_candidates.append((head, rv, float(zv)))
    emo_candidates.sort(key=lambda x: (x[2], x[1]), reverse=True)

    selected: List[EmotionCue] = []
    for head, rv, zv in emo_candidates[: max(0, int(top_k))]:
        tier = z_to_intensity_tier(zv)
        if tier is None:
            continue
        adverbs = INTENSITY_ADVERBS[tier]
        rng = random.Random((int(seed) ^ _stable_hash(head)) & 0xFFFFFFFF)
        adverb = rng.choice(adverbs)
        lex = EMOTION_PHRASE_MAP.get(head, {"adj": head.lower(), "noun": head.lower()})
        adj = lex["adj"]
        noun = lex["noun"]
        phrase = f"{adverb} {adj}"
        tag = f"{adverb} {adj}"
        selected.append(
            EmotionCue(
                name=head,
                raw=round(rv, 3),
                z=round(zv, 2),
                tier=tier,
                adverb=adverb,
                adjective=adj,
                noun=noun,
                phrase=phrase,
                tag=tag,
            )
        )

    all_emo_z = {k: v for k, v in calc_z.items() if k not in ("Arousal", "Valence")}
    all_emo_raw = {k: v for k, v in calc_raw.items() if k not in ("Arousal", "Valence")}
    return MusicEmotionPrediction(
        top3_emotions=selected,
        arousal=round(float(arousal), 3),
        arousal_z=round(float(arousal_z), 2),
        arousal_label=describe_arousal(float(arousal), float(arousal_z)),
        valence=round(float(valence), 3),
        valence_z=round(float(valence_z), 2),
        valence_label=describe_valence(float(valence), float(valence_z)),
        all_emotions_z=all_emo_z,
        all_emotions_raw=all_emo_raw,
    )


def _load_audio_windows_32k(
    audio_path: Union[str, Path],
    window_sec: float = 20.0,
    max_windows: int = 4,
) -> List[Any]:
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly

    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // g, int(sr) // g).astype(np.float32)
    t_wav = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
    win_len = int(window_sec * TARGET_SR)
    total = int(t_wav.shape[0])
    if total <= win_len or max_windows <= 1:
        return [t_wav[:win_len]]
    n_win = min(max_windows, max(2, int(round(total / win_len))))
    starts = np.linspace(0, max(0, total - win_len), num=n_win, dtype=int)
    return [t_wav[int(s) : int(s) + win_len] for s in starts]


class MusicEmotionPredictor:
    """GPU/CPU wrapper for ``laion/clap2m-music-emotion40-arousal-valence`` on frozen CLAP2-M."""

    def __init__(
        self,
        repo_id: str = EMOTION42_REPO,
        weights_path: Optional[Union[str, Path]] = None,
        stats_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        dtype: Optional[Any] = None,
    ) -> None:
        import open_clip
        import torch
        from huggingface_hub import hf_hub_download

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype or (torch.bfloat16 if self.device.type == "cuda" else torch.float32)
        self.stats = load_music_emotion_stats(stats_path)

        clap_model, prep_factory = open_clip.create_model_from_pretrained(CLAP2M_REPO)
        self.preprocess = prep_factory()
        self.audio_encoder = clap_model.audio.to(self.device, dtype=self.dtype).eval()
        for p in self.audio_encoder.parameters():
            p.requires_grad_(False)
        del clap_model

        w_file = Path(weights_path) if weights_path else Path(hf_hub_download(repo_id, EMOTION42_WEIGHTS_FILE))
        ckpt = torch.load(w_file, map_location="cpu", weights_only=False)
        self.head_names: List[str] = list(ckpt["head_names"])
        self.ln_w = ckpt["ln_weight"].to(self.device, dtype=self.dtype)
        self.ln_b = ckpt["ln_bias"].to(self.device, dtype=self.dtype)
        self.w1 = ckpt["w1"].to(self.device, dtype=self.dtype)
        self.b1 = ckpt["b1"].to(self.device, dtype=self.dtype)
        self.w2 = ckpt["w2"].to(self.device, dtype=self.dtype)
        self.b2 = ckpt["b2"].to(self.device, dtype=self.dtype)
        self.w3 = ckpt["w3"].to(self.device, dtype=self.dtype)
        self.b3 = ckpt["b3"].to(self.device, dtype=self.dtype)
        self.clip_min = ckpt["clip_min"].float().cpu().numpy()
        self.clip_max = ckpt["clip_max"].float().cpu().numpy()
        self.music_pred_mean = ckpt["music_pred_mean"].float().cpu().numpy()
        self.music_pred_std = np.maximum(1e-4, ckpt["music_pred_std"].float().cpu().numpy())

    def encode_windows(self, waveforms_32k: Sequence[Any]) -> Any:
        import torch

        with torch.inference_mode():
            feats = [self.preprocess((w.cpu(), TARGET_SR)) for w in waveforms_32k]
            if isinstance(feats[0], dict):
                batch: Dict[str, Any] = {}
                for k in feats[0]:
                    vals = [f[k] for f in feats]
                    if torch.is_tensor(vals[0]):
                        t = torch.stack(vals, dim=0)
                        batch[k] = t.to(self.device, dtype=self.dtype if t.is_floating_point() else t.dtype)
                    else:
                        batch[k] = vals
            else:
                batch = torch.stack(feats, dim=0).to(self.device, dtype=self.dtype)
            return self.audio_encoder(batch).float()

    def predict_from_embeddings(self, embeddings: Any) -> Tuple[np.ndarray, np.ndarray]:
        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            ef = embeddings.to(self.device, dtype=torch.float32)
            mu = ef.mean(dim=-1, keepdim=True)
            var = ef.var(dim=-1, unbiased=False, keepdim=True)
            xn = ((ef - mu) * torch.rsqrt(var + 1e-5)).to(self.dtype)
            xe = xn.unsqueeze(0) * self.ln_w.unsqueeze(1) + self.ln_b.unsqueeze(1)
            h = F.gelu(torch.bmm(xe, self.w1) + self.b1)
            h = F.gelu(torch.bmm(h, self.w2) + self.b2)
            raw = (torch.bmm(h, self.w3) + self.b3).squeeze(-1).transpose(0, 1).float().cpu().numpy()
            raw = np.clip(raw, self.clip_min[None, :], self.clip_max[None, :])
            z = (raw - self.music_pred_mean[None, :]) / self.music_pred_std[None, :]
            return raw, z

    def predict_file(
        self,
        audio_path: Union[str, Path],
        *,
        window_sec: float = 20.0,
        max_windows: int = 4,
        top_k: int = 3,
        min_z: float = Z_TIER_SUBTLE,
        seed: int = 0,
    ) -> MusicEmotionPrediction:
        """Predict Z-score-calibrated Top-3 music emotions + Arousal & Valence for an audio file."""
        wins = _load_audio_windows_32k(audio_path, window_sec=window_sec, max_windows=max_windows)
        embs = self.encode_windows(wins)
        raw_w, _ = self.predict_from_embeddings(embs)
        raw = raw_w.mean(axis=0)
        z = (raw - self.music_pred_mean) / self.music_pred_std
        raw_map = {self.head_names[i]: float(raw[i]) for i in range(len(self.head_names))}
        z_map = {self.head_names[i]: float(z[i]) for i in range(len(self.head_names))}
        return interpret_music_emotion(
            raw_scores=raw_map,
            z_scores=z_map,
            top_k=top_k,
            min_z=min_z,
            seed=seed,
            stats=self.stats,
        )
