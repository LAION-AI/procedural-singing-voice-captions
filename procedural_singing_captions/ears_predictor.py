"""Wrapper around ``laion/humaneness-ears-base-medium`` for singing vocal acoustics.

Extracts calibrated acoustic attributes relevant to solo singing and vocal stems:

- **Gender & Age:** ``female`` / ``male`` / ``androgynous``, ``young adult`` /
  ``adult`` / ``mature adult`` (etc.)
- **Singing Register:** ``chest voice``, ``mixed belt``, ``head voice``,
  ``breathy``, ``falsetto``, or ``balanced natural register``
- **Vocal Timbre:** ``warm``, ``bright``, ``raspy``, ``smooth``, ``resonant``,
  plus dynamic cues (``delicate``, ``powerful``, ``slightly nasal``)
- **Performance Quality:** ``genuineness`` (0–6), ``audiobox_pq`` (Production
  Quality), ``audiobox_ce`` (Content Enjoyment), and **Articulation Clarity**
- **Optional Vocal Burst Cues:** Singing-relevant non-verbal vocalizations
  (audible breath intake, sigh, gasp, sob, chuckle, whisper) from the 53-class
  onset/duration burst head.

The pure-Python interpreter :func:`interpret_ears_scores` works completely offline
on precomputed EARS score dictionaries without requiring PyTorch or model downloads.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

EARS_MODEL_REPO = "laion/humaneness-ears-base-medium"
EARS_MODEL_REVISION = "818506970d93c809a3295a0a02c40dee8ff2bfc3"
EARS_SAMPLE_RATE = 16_000
EARS_WINDOW_SAMPLES = 30 * EARS_SAMPLE_RATE
EARS_OVERLAP_SAMPLES = 5 * EARS_SAMPLE_RATE

# Singing-relevant vocal burst labels from EARS's 53-class vocal burst head.
SINGING_RELEVANT_BURSTS: Dict[str, str] = {
    "Deep Breath": "audible deep breath",
    "Sharp Inhale": "sharp breath intake",
    "Heavy Breathing": "audible expressive breathing",
    "Contented Sigh": "soft sigh",
    "Wistful Sigh": "wistful sigh",
    "Relief Sigh": "gentle sigh",
    "Exasperated Sigh": "exasperated sigh",
    "Surprised Gasp": "dramatic gasp",
    "Gasp": "audible gasp",
    "Chuckle": "light chuckle",
    "Breathy Giggle": "breathy giggle",
    "Laugh": "expressive laugh",
    "Sob": "emotional sob",
    "Crying": "tearful catch",
    "Humming": "soft humming",
    "Soft Hum": "gentle humming",
    "Whisper": "whispered phrase",
}


@dataclass
class EarsPrediction:
    """Structured singing-voice acoustic prediction from Humaneness EARS Medium."""

    gender: str
    gender_z: float
    age_label: str
    age_z: float
    register: str
    register_scores: Dict[str, float]
    timbre_cues: List[str]
    genuineness: float
    genuineness_z: float
    genuineness_label: str
    audiobox_pq: float
    audiobox_ce: Optional[float] = None
    articulation_clarity: str = "clear articulation"
    articulation_z: float = 0.0
    vocal_bursts: List[str] = field(default_factory=list)
    ears_top_emotions: List[Tuple[str, float]] = field(default_factory=list)
    duration_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["ears_top_emotions"] = [
            {"emotion": name, "z": round(float(z), 3)} for name, z in self.ears_top_emotions
        ]
        return d


def _get_score(scores: Mapping[str, float], *keys: str, default: float = 0.0) -> float:
    vals = [float(scores[k]) for k in keys if k in scores and scores[k] is not None]
    if not vals:
        return default
    return float(sum(vals) / len(vals))


def interpret_ears_scores(
    scores_z: Mapping[str, float],
    scores_raw: Optional[Mapping[str, float]] = None,
    *,
    burst_proposals: Optional[Sequence[Mapping[str, Any]]] = None,
    burst_onset_threshold: float = 0.65,
    burst_prob_threshold: float = 0.45,
    gender_ambiguous_band: float = 0.12,
    duration_s: Optional[float] = None,
) -> EarsPrediction:
    """Convert raw & standardized Humaneness EARS Medium scores into singing attributes.

    Works completely offline on precomputed score dictionaries without PyTorch.
    """
    raw = scores_raw or {}

    # 1. Gender (average EIV-extra + VoiceCLAP attributes; fall back to VoiceNet GEND)
    g_z = _get_score(scores_z, "eiv_extra:Gender", "voiceclap_attribute:Gender", default=float("nan"))
    if math.isnan(g_z):
        # VoiceNet GEND runs masculine-positive (opposite sign to EIV female-positive)
        vn_g = _get_score(scores_z, "vn_GEND_reg", default=0.0)
        g_z = -vn_g
    if abs(g_z) < gender_ambiguous_band:
        gender = "androgynous"
    elif g_z >= 0.0:
        gender = "female"
    else:
        gender = "male"

    # 2. Age
    age_z = _get_score(scores_z, "eiv_extra:Age", "voiceclap_attribute:Age", default=float("nan"))
    if math.isnan(age_z):
        age_z = _get_score(scores_z, "vn_AGEV_reg", default=0.0)
    if age_z < -1.35:
        age_label = "youthful"
    elif age_z < -0.35:
        age_label = "young adult"
    elif age_z <= 0.55:
        age_label = "adult"
    elif age_z <= 1.35:
        age_label = "mature adult"
    else:
        age_label = "seasoned mature"

    # 3. Singing Register (chest voice, mixed belt, head voice, breathy, falsetto)
    chest_z = _get_score(scores_z, "vn_R_CHST_reg")
    head_z = _get_score(scores_z, "vn_R_HEAD_reg")
    mixed_z = _get_score(scores_z, "vn_R_MIXD_reg")
    whis_z = _get_score(scores_z, "vn_S_WHIS_reg")
    resp_z = _get_score(scores_z, "vn_RESP_reg")
    full_z = _get_score(scores_z, "vn_FULL_reg")
    high_pitch_z = _get_score(scores_z, "vn_REGS_reg")

    breathy_score = 0.70 * whis_z + 0.30 * resp_z
    # Falsetto combines elevated head resonance with light/airy chest drop
    falsetto_score = (
        0.55 * head_z + 0.30 * max(whis_z, -chest_z) + 0.15 * max(high_pitch_z, -full_z)
        if (head_z > 0.50 and (whis_z > 0.25 or chest_z < -0.45))
        else -1.0
    )

    register_scores = {
        "chest voice": round(chest_z, 3),
        "mixed belt": round(mixed_z, 3),
        "head voice": round(head_z, 3),
        "breathy": round(breathy_score, 3),
        "falsetto": round(falsetto_score, 3),
    }
    top_reg_name, top_reg_val = max(register_scores.items(), key=lambda kv: kv[1])
    register = top_reg_name if top_reg_val > 0.25 else "balanced natural register"

    # 4. Vocal Timbre (warm, bright, raspy, smooth, resonant + dynamic weight)
    timbre_candidates: List[Tuple[float, str]] = []
    warm_z = max(_get_score(scores_z, "vn_WARM_reg"), _get_score(scores_z, "eiv_extra:Warm_vs._Cold"))
    bright_z = _get_score(scores_z, "vn_BRGT_reg")
    raspy_z = _get_score(scores_z, "vn_ROUG_reg")
    smooth_z = _get_score(scores_z, "vn_SMTH_reg")
    resonant_z = max(full_z, _get_score(scores_z, "vn_R_MASK_reg"))
    harsh_z = _get_score(scores_z, "eiv_extra:Soft_vs._Harsh")
    nasal_z = _get_score(scores_z, "vn_R_NASL_reg")

    if warm_z > 0.35:
        timbre_candidates.append((warm_z, "warm"))
    if bright_z > 0.35:
        timbre_candidates.append((bright_z, "bright"))
    if raspy_z > 0.45:
        timbre_candidates.append((raspy_z, "raspy"))
    elif smooth_z > 0.35:
        timbre_candidates.append((smooth_z, "smooth"))
    if resonant_z > 0.40:
        timbre_candidates.append((resonant_z, "resonant"))
    if harsh_z < -0.45:
        timbre_candidates.append((abs(harsh_z), "delicate"))
    elif harsh_z > 0.55:
        timbre_candidates.append((harsh_z, "powerful"))
    if nasal_z > 0.85:
        timbre_candidates.append((nasal_z * 0.7, "slightly nasal"))

    timbre_candidates.sort(key=lambda x: x[0], reverse=True)
    timbre_cues = [label for _, label in timbre_candidates[:3]]
    if not timbre_cues:
        timbre_cues = ["clear", "natural"]

    # 5. Articulation Clarity
    clrt_z = _get_score(scores_z, "vn_CLRT_reg")
    if clrt_z >= 0.85:
        articulation = "crisp articulation"
    elif clrt_z >= -0.35:
        articulation = "clear articulation"
    elif clrt_z >= -1.10:
        articulation = "softly blended articulation"
    else:
        articulation = "muffled articulation"

    # 6. Genuineness & AudioBox PQ/CE
    gen_z = _get_score(scores_z, "genuineness_0_6")
    gen_raw = float(raw.get("genuineness_0_6", 3.5 + 0.8 * gen_z))
    if gen_z >= 0.60:
        gen_label = "deeply heartfelt"
    elif gen_z >= -0.20:
        gen_label = "genuine"
    elif gen_z >= -1.00:
        gen_label = "stylized"
    else:
        gen_label = "theatrical"

    pq_raw = float(raw.get("audiobox:PQ", 7.0 + 0.7 * _get_score(scores_z, "audiobox:PQ")))
    ce_raw = float(raw["audiobox:CE"]) if "audiobox:CE" in raw and raw["audiobox:CE"] is not None else None

    # 7. Optional Vocal Burst cues
    bursts_out: List[str] = []
    seen_bursts = set()
    for prop in burst_proposals or ():
        onset_p = float(prop.get("onset_probability", 1.0))
        if onset_p < burst_onset_threshold:
            continue
        top3 = prop.get("top3_classes") or []
        if top3:
            lbl = str(top3[0].get("label", ""))
            prob = float(top3[0].get("softmax_probability", 0.0))
        else:
            lbl = str(prop.get("label", ""))
            prob = float(prop.get("probability", 1.0))
        if prob < burst_prob_threshold:
            continue
        cue = SINGING_RELEVANT_BURSTS.get(lbl)
        if cue and cue not in seen_bursts:
            seen_bursts.add(cue)
            bursts_out.append(cue)

    # 8. Secondary EARS speech-emotion ranking (kept for reference alongside CLAP2-M music emotions)
    emo_pairs: List[Tuple[str, float]] = []
    for k, v in scores_z.items():
        if k.startswith("emo_"):
            clean_name = k[4:].replace("_", " ")
            emo_pairs.append((clean_name, float(v)))
    emo_pairs.sort(key=lambda x: x[1], reverse=True)
    ears_top_emos = [(name, round(z, 3)) for name, z in emo_pairs[:3] if z >= 0.6]

    return EarsPrediction(
        gender=gender,
        gender_z=round(g_z, 3),
        age_label=age_label,
        age_z=round(age_z, 3),
        register=register,
        register_scores=register_scores,
        timbre_cues=timbre_cues,
        genuineness=round(gen_raw, 3),
        genuineness_z=round(gen_z, 3),
        genuineness_label=gen_label,
        audiobox_pq=round(pq_raw, 3),
        audiobox_ce=round(ce_raw, 3) if ce_raw is not None else None,
        articulation_clarity=articulation,
        articulation_z=round(clrt_z, 3),
        vocal_bursts=bursts_out[:3],
        ears_top_emotions=ears_top_emos,
        duration_s=round(float(duration_s), 3) if duration_s is not None else None,
    )


def _window_starts(num_samples: int, window: int = EARS_WINDOW_SAMPLES, overlap: int = EARS_OVERLAP_SAMPLES) -> List[int]:
    if num_samples <= window:
        return [0]
    step = max(1, window - overlap)
    starts = list(range(0, num_samples - window + 1, step))
    if starts[-1] != num_samples - window:
        starts.append(num_samples - window)
    return starts


def _load_mono_16k(audio_path: Union[str, Path]) -> np.ndarray:
    """Load an audio file as 1D float32 mono audio resampled to 16 kHz."""
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if sr != EARS_SAMPLE_RATE:
        g = math.gcd(int(sr), EARS_SAMPLE_RATE)
        mono = resample_poly(mono, EARS_SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


class EarsVocalPredictor:
    """GPU/CPU inference wrapper for ``laion/humaneness-ears-base-medium``.

    Automatically downloads the pinned Humaneness EARS Medium snapshot from
    Hugging Face on first use (or loads from ``repo_dir`` / ``$HUMANENESS_EARS_DIR``).
    """

    def __init__(
        self,
        repo_id: str = EARS_MODEL_REPO,
        revision: str = EARS_MODEL_REVISION,
        repo_dir: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        threads: int = 4,
    ) -> None:
        import torch
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor

        resolved_dir = repo_dir or os.environ.get("HUMANENESS_EARS_DIR")
        if not resolved_dir:
            from huggingface_hub import snapshot_download

            resolved_dir = snapshot_download(
                repo_id,
                revision=revision,
                allow_patterns=[
                    "model.py",
                    "training_normalization.json",
                    "classes.json",
                    "medium/config.json",
                    "medium/model.safetensors",
                    "medium/preprocessor_config.json",
                ],
            )
        self.repo_dir = Path(resolved_dir)
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.set_num_threads(max(1, int(threads)))

        module_name = "_psvc_humaneness_ears_model"
        spec = importlib.util.spec_from_file_location(module_name, self.repo_dir / "model.py")
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load model.py from {self.repo_dir}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)

        self.norm = json.loads((self.repo_dir / "training_normalization.json").read_text(encoding="utf-8"))
        self.class_names: List[str] = list(
            json.loads((self.repo_dir / "classes.json").read_text(encoding="utf-8"))["names"]
        )
        self.score_names: List[str] = list(self.norm["score_names"])
        self.mean = np.asarray(self.norm["score_mean"], dtype=np.float64)
        self.std = np.asarray(self.norm["score_std"], dtype=np.float64)

        self.model = mod.LayeredMultiTaskWhisper(
            self.repo_dir / "medium",
            len(self.class_names),
            initialize_pretrained=False,
        )
        self.model.load_state_dict(
            load_file(str(self.repo_dir / "medium/model.safetensors"), device="cpu"),
            strict=True,
        )
        self.model.to(self.device).eval().requires_grad_(False)
        self.extractor = WhisperFeatureExtractor.from_pretrained(
            str(self.repo_dir / "medium"), local_files_only=True
        )

    def predict_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int = EARS_SAMPLE_RATE,
        *,
        predict_events: bool = True,
        event_threshold: float = 0.65,
        max_events: int = 16,
    ) -> EarsPrediction:
        """Predict singing-voice acoustics from a mono or stereo NumPy waveform."""
        import torch
        from scipy.signal import resample_poly

        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim == 2:
            # Accept either (channels, samples) or (samples, channels)
            wav = wav.mean(axis=0) if wav.shape[0] <= 8 else wav.mean(axis=1)
        wav = wav.reshape(-1)
        if sample_rate != EARS_SAMPLE_RATE:
            g = math.gcd(int(sample_rate), EARS_SAMPLE_RATE)
            wav = resample_poly(wav, EARS_SAMPLE_RATE // g, int(sample_rate) // g).astype(np.float32)

        if len(wav) < 1600:
            wav = np.pad(wav, (0, 1600 - len(wav)))
        duration_s = float(len(wav)) / float(EARS_SAMPLE_RATE)
        starts = _window_starts(len(wav))
        chunks = [wav[s : s + EARS_WINDOW_SAMPLES] for s in starts]
        weights = np.array([len(c) for c in chunks], dtype=np.float64)
        weights /= weights.sum()

        feats = self.extractor(
            chunks,
            sampling_rate=EARS_SAMPLE_RATE,
            padding="longest",
            truncation=True,
            max_length=EARS_WINDOW_SAMPLES,
            return_attention_mask=True,
            return_tensors="np",
        )
        mel = feats["input_features"].astype(np.float32)
        mask = feats["attention_mask"].astype(np.int64)
        if mel.shape[-1] % 2:
            mel = np.pad(mel, ((0, 0), (0, 0), (0, 1)))
            mask = np.pad(mask, ((0, 0), (0, 1)))

        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.startswith("cuda")
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            out = self.model(
                torch.from_numpy(mel).to(self.device),
                torch.from_numpy(mask).to(self.device),
                predict_events=predict_events,
                event_threshold=event_threshold,
                max_pred_events=max_events,
            )

        z_mat = out["scores"].float().cpu().numpy()  # (W, 192)
        z_avg = np.sum(z_mat * weights[:, None], axis=0)
        raw_avg = z_avg * self.std + self.mean

        proposals: List[Dict[str, Any]] = []
        if predict_events and "predicted_event_valid" in out:
            valid = out["predicted_event_valid"].cpu().numpy()
            starts_ev = out["predicted_event_starts"].cpu().numpy()
            ends_ev = out["predicted_event_ends"].cpu().numpy()
            probs = torch.softmax(out["event_class"].float(), dim=-1).cpu().numpy()
            onsets = torch.sigmoid(out["onset"].float()).cpu().numpy()
            for wi, s_off in enumerate(starts):
                t_off = float(s_off) / float(EARS_SAMPLE_RATE)
                for j in np.flatnonzero(valid[wi]):
                    a = int(starts_ev[wi, j])
                    b = int(ends_ev[wi, j])
                    if b <= a:
                        continue
                    top_k = np.argsort(probs[wi, j])[-3:][::-1]
                    proposals.append(
                        {
                            "start_s": round(t_off + a * 0.02, 4),
                            "end_s": round(min(duration_s, t_off + b * 0.02), 4),
                            "onset_probability": float(onsets[wi, min(a, onsets.shape[1] - 1)]),
                            "top3_classes": [
                                {
                                    "label": self.class_names[int(k)],
                                    "softmax_probability": float(probs[wi, j, k]),
                                }
                                for k in top_k
                            ],
                        }
                    )

        scores_z = {name: float(z_avg[i]) for i, name in enumerate(self.score_names)}
        scores_raw = {name: float(raw_avg[i]) for i, name in enumerate(self.score_names)}
        return interpret_ears_scores(
            scores_z,
            scores_raw,
            burst_proposals=proposals,
            burst_onset_threshold=event_threshold,
            duration_s=duration_s,
        )

    def predict_file(
        self,
        audio_path: Union[str, Path],
        *,
        predict_events: bool = True,
        event_threshold: float = 0.65,
    ) -> EarsPrediction:
        """Load an audio file from disk and run Humaneness EARS Medium."""
        wav_16k = _load_mono_16k(audio_path)
        return self.predict_waveform(
            wav_16k,
            sample_rate=EARS_SAMPLE_RATE,
            predict_events=predict_events,
            event_threshold=event_threshold,
        )
