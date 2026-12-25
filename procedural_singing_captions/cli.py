"""Command-line interface for ``procedural-singing-captions``.

Supports:
1. Single audio + MIDI/ROSVOT file captioning.
2. Batch JSONL manifest processing (live model inference or offline ``--no-models``).
3. Batch directory or WebDataset ``.tar`` archive scanning (pairing audio,
   ``.notes.json`` / ``.mid``, and ``.json`` metadata sidecars by record stem).

Outputs rich JSONL records with ``caption``, ``terse_caption``, ``metadata``,
``aesthetics_slug``, ``aesthetics_reward_weights``, ``stimmfach``,
``top3_emotions``, ``arousal``, ``valence``, and ``ears_metrics``.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .caption_builder import TEMPLATE_NAMES, SingingCaptionRecord, build_singing_caption
from .ears_predictor import EarsPrediction
from .midi_analyzer import MidiAnalysis, analyze_midi_notes, load_notes, parse_midi_bytes, parse_notes_json
from .music_emotion_predictor import MusicEmotionPrediction

AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")
MIDI_EXTS = (".notes.json", ".mid", ".midi")


def _extract_metadata_fields(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized genre/style/mood/language from common singing corpus schemas."""
    orig = meta.get("original_metadata") if isinstance(meta.get("original_metadata"), dict) else {}
    genre = meta.get("genre") or orig.get("genre") or meta.get("general") or ""
    style = meta.get("style") or orig.get("style") or ""
    mood = meta.get("mood") or orig.get("mood") or meta.get("observed_procedural_general") or ""
    language = meta.get("language") or meta.get("lang") or orig.get("language") or ""
    recording_setting = meta.get("recording_setting") or (
        "dry_studio" if meta.get("source") == "synthetic_voices" else ""
    )
    return {
        "genre": genre,
        "style": style,
        "mood": mood,
        "language": language,
        "recording_setting": recording_setting,
    }


class SingingCaptionPipeline:
    """Orchestrates optional EARS + CLAP2-M Music Emotion + MIDI analysis + caption builder."""

    def __init__(
        self,
        *,
        use_ears: bool = True,
        use_music_emotion: bool = True,
        device: Optional[str] = None,
        ears_dir: Optional[str] = None,
        emotion_weights: Optional[str] = None,
    ) -> None:
        self.ears_predictor = None
        self.emotion_predictor = None
        if use_ears:
            from .ears_predictor import EarsVocalPredictor

            self.ears_predictor = EarsVocalPredictor(repo_dir=ears_dir, device=device)
        if use_music_emotion:
            from .music_emotion_predictor import MusicEmotionPredictor

            self.emotion_predictor = MusicEmotionPredictor(weights_path=emotion_weights, device=device)

    def process_item(
        self,
        *,
        clip_id: str,
        audio_path: Optional[Path] = None,
        midi_path: Optional[Path] = None,
        midi_bytes: Optional[Tuple[str, bytes]] = None,
        meta: Optional[Dict[str, Any]] = None,
        genre: Optional[str] = None,
        style: Optional[str] = None,
        mood: Optional[str] = None,
        language: Optional[str] = None,
        recording_setting: Optional[str] = None,
        precomputed_ears: Optional[Dict[str, Any]] = None,
        precomputed_emotion: Optional[Dict[str, Any]] = None,
        precomputed_midi: Optional[Dict[str, Any]] = None,
        template: str = "natural",
        dropout_prob: float = 0.0,
        seed: int = 0,
    ) -> SingingCaptionRecord:
        meta_dict = dict(meta or {})
        inferred = _extract_metadata_fields(meta_dict)
        g_val = genre if genre is not None else inferred["genre"]
        st_val = style if style is not None else inferred["style"]
        m_val = mood if mood is not None else inferred["mood"]
        l_val = language if language is not None else inferred["language"]
        rec_val = recording_setting if recording_setting is not None else inferred["recording_setting"]

        ears_pred: Optional[Any] = precomputed_ears
        if ears_pred is None and self.ears_predictor is not None and audio_path is not None:
            ears_pred = self.ears_predictor.predict_file(audio_path)

        emo_pred: Optional[Any] = precomputed_emotion
        if emo_pred is None and self.emotion_predictor is not None and audio_path is not None:
            emo_pred = self.emotion_predictor.predict_file(audio_path, seed=seed)

        gender_hint = "female"
        if isinstance(ears_pred, EarsPrediction):
            gender_hint = ears_pred.gender
        elif isinstance(ears_pred, dict) and ears_pred.get("gender"):
            gender_hint = str(ears_pred["gender"])
        elif meta_dict.get("gender"):
            gender_hint = str(meta_dict["gender"])

        midi_pred: Optional[Any] = precomputed_midi
        if midi_pred is None:
            if midi_path is not None and midi_path.exists():
                notes, explicit_bpm = load_notes(midi_path)
                midi_pred = analyze_midi_notes(notes, gender=gender_hint, explicit_bpm=explicit_bpm)
            elif midi_bytes is not None:
                suf, raw_b = midi_bytes
                if suf in (".mid", ".midi"):
                    notes, explicit_bpm = parse_midi_bytes(raw_b)
                else:
                    notes, explicit_bpm = parse_notes_json(raw_b), None
                midi_pred = analyze_midi_notes(notes, gender=gender_hint, explicit_bpm=explicit_bpm)

        return build_singing_caption(
            clip_id=clip_id,
            midi=midi_pred,
            ears=ears_pred,
            music_emotion=emo_pred,
            genre=g_val or None,
            style=st_val or None,
            mood=m_val or None,
            language=l_val or None,
            recording_setting=rec_val or None,
            template=template,
            dropout_prob=dropout_prob,
            seed=seed,
        )


def _iter_directory_items(input_dir: Path) -> Iterator[Dict[str, Any]]:
    """Scan a directory of loose files OR WebDataset ``.tar`` / ``.tar.gz`` shards."""
    tars = sorted(list(input_dir.glob("*.tar")) + list(input_dir.glob("*.tar.gz")))
    if tars:
        for tar_path in tars:
            groups: Dict[str, Dict[str, bytes]] = {}
            with tarfile.open(tar_path, "r:*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    bn = Path(member.name).name
                    stem = bn.split(".")[0]
                    suffix = bn[len(stem) :].lower()
                    if suffix in AUDIO_EXTS + MIDI_EXTS + (".json",):
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            groups.setdefault(stem, {})[suffix] = fobj.read()
            for stem, files in sorted(groups.items()):
                audio_entry = next(((ext, files[ext]) for ext in AUDIO_EXTS if ext in files), None)
                midi_entry = next(((ext, files[ext]) for ext in MIDI_EXTS if ext in files), None)
                meta = json.loads(files[".json"].decode("utf-8")) if ".json" in files else {}
                yield {
                    "clip_id": f"{tar_path.stem}_{stem}",
                    "audio_bytes": audio_entry,
                    "midi_bytes": midi_entry,
                    "meta": meta,
                }
        return

    # Loose directory mode: group files by stem (before first dot for .notes.json support)
    by_stem: Dict[str, Dict[str, Path]] = {}
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file():
            continue
        name = p.name
        stem = name.split(".")[0]
        suffix = name[len(stem) :].lower()
        if suffix in AUDIO_EXTS + MIDI_EXTS + (".json",):
            by_stem.setdefault(f"{p.parent}/{stem}", {})[suffix] = p

    for key, files in sorted(by_stem.items()):
        audio_p = next((files[ext] for ext in AUDIO_EXTS if ext in files), None)
        midi_p = next((files[ext] for ext in MIDI_EXTS if ext in files), None)
        meta = json.loads(files[".json"].read_text(encoding="utf-8")) if ".json" in files else {}
        stem_name = Path(key).name
        if audio_p is not None or midi_p is not None:
            yield {
                "clip_id": stem_name,
                "audio_path": audio_p,
                "midi_path": midi_p,
                "meta": meta,
            }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="procedural-singing-captions",
        description="Generate zero-hallucination procedural singing voice captions from audio, MIDI/ROSVOT notes, and metadata.",
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio", type=Path, help="Single input audio file (.flac, .wav, .mp3)")
    src.add_argument("--manifest", type=Path, help="Batch JSONL manifest (one clip object per line)")
    src.add_argument("--input-dir", type=Path, help="Directory of paired audio/MIDI/JSON files or WebDataset .tar shards")

    ap.add_argument("--midi", type=Path, default=None, help="Optional ROSVOT .notes.json or .mid/.midi file (single-file mode)")
    ap.add_argument("--meta", type=Path, default=None, help="Optional JSON metadata sidecar (single-file mode)")
    ap.add_argument("--clip-id", type=str, default=None, help="Optional clip ID override (single-file mode)")
    ap.add_argument("--genre", type=str, default=None, help="Optional genre metadata override")
    ap.add_argument("--style", type=str, default=None, help="Optional style metadata override")
    ap.add_argument("--mood", type=str, default=None, help="Optional mood metadata override")
    ap.add_argument("--lang", "--language", dest="language", type=str, default=None, help="Optional language code/name (e.g. en, de, fr, es, nl)")
    ap.add_argument("--setting", dest="recording_setting", type=str, default=None, help="Recording setting (dry_studio, a_cappella, isolated_lead, live_stage, full_mix)")

    ap.add_argument("--template", choices=list(TEMPLATE_NAMES) + ["random"], default="natural", help="Caption surface template (default: natural)")
    ap.add_argument("--dropout", type=float, default=0.0, help="Attribute dropout probability for training augmentation (e.g. 0.15)")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    ap.add_argument("--out", type=Path, default=None, help="Output JSONL file path (prints to stdout if omitted)")

    ap.add_argument("--device", type=str, default=None, help="Torch device (cuda, cuda:0, cpu)")
    ap.add_argument("--ears-dir", type=str, default=None, help="Optional local Humaneness EARS Medium snapshot directory")
    ap.add_argument("--emotion-weights", type=str, default=None, help="Optional local clap2m_emotion42_stacked_bf16.pt path")
    ap.add_argument("--no-ears", action="store_true", help="Skip Humaneness EARS Medium inference")
    ap.add_argument("--no-emotion", action="store_true", help="Skip CLAP2-M Music Emotion-40 inference")
    ap.add_argument("--no-models", action="store_true", help="Offline mode: skip both neural models (use MIDI + metadata + precomputed JSON)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    use_ears = not (args.no_models or args.no_ears)
    use_emo = not (args.no_models or args.no_emotion)
    pipe = SingingCaptionPipeline(
        use_ears=use_ears,
        use_music_emotion=use_emo,
        device=args.device,
        ears_dir=args.ears_dir,
        emotion_weights=args.emotion_weights,
    )

    records: List[Dict[str, Any]] = []

    if args.audio is not None:
        meta = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta else {}
        clip_id = args.clip_id or args.audio.stem
        rec = pipe.process_item(
            clip_id=clip_id,
            audio_path=args.audio,
            midi_path=args.midi,
            meta=meta,
            genre=args.genre,
            style=args.style,
            mood=args.mood,
            language=args.language,
            recording_setting=args.recording_setting,
            template=args.template,
            dropout_prob=args.dropout,
            seed=args.seed,
        )
        records.append(rec.to_dict())

    elif args.manifest is not None:
        for idx, line in enumerate(args.manifest.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            clip_id = str(row.get("id") or f"item_{idx:05d}")
            audio_p = Path(row["audio"]) if row.get("audio") else None
            midi_ref = row.get("midi") or row.get("notes_json")
            midi_p = Path(midi_ref) if isinstance(midi_ref, str) else None
            pre_midi = row.get("midi_info") or ({"notes": row["notes"]} if "notes" in row else None)
            rec = pipe.process_item(
                clip_id=clip_id,
                audio_path=audio_p,
                midi_path=midi_p,
                meta=row,
                genre=row.get("genre", args.genre),
                style=row.get("style", args.style),
                mood=row.get("mood", args.mood),
                language=row.get("language", row.get("lang", args.language)),
                recording_setting=row.get("recording_setting", args.recording_setting),
                precomputed_ears=row.get("ears"),
                precomputed_emotion=row.get("music_emotion") or row.get("emotions"),
                precomputed_midi=pre_midi,
                template=row.get("template", args.template),
                dropout_prob=args.dropout,
                seed=args.seed + idx,
            )
            records.append(rec.to_dict())

    elif args.input_dir is not None:
        with tempfile.TemporaryDirectory(prefix="psvc_") as tmpdir:
            for idx, item in enumerate(_iter_directory_items(args.input_dir)):
                audio_p = item.get("audio_path")
                if audio_p is None and item.get("audio_bytes") is not None and (use_ears or use_emo):
                    ext, raw_audio = item["audio_bytes"]
                    tmp_audio = Path(tmpdir) / f"clip_{idx}{ext}"
                    tmp_audio.write_bytes(raw_audio)
                    audio_p = tmp_audio
                rec = pipe.process_item(
                    clip_id=item["clip_id"],
                    audio_path=audio_p,
                    midi_path=item.get("midi_path"),
                    midi_bytes=item.get("midi_bytes"),
                    meta=item.get("meta"),
                    genre=args.genre,
                    style=args.style,
                    mood=args.mood,
                    language=args.language,
                    recording_setting=args.recording_setting,
                    template=args.template,
                    dropout_prob=args.dropout,
                    seed=args.seed + idx,
                )
                records.append(rec.to_dict())

    out_lines = [json.dumps(r, ensure_ascii=False) for r in records]
    payload = "\n".join(out_lines) + ("\n" if out_lines else "")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
