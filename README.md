# Procedural Singing Voice Captions

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](pyproject.toml)

**Turn singing voice recordings, MIDI/ROSVOT note timelines, and corpus metadata into reproducible, zero-hallucination singing voice captions and class-conditional DPO reward targets — without a generative audio LLM.**

Inspired by LAION's sibling speech repository [`LAION-AI/procedural-voice-captions`](https://github.com/LAION-AI/procedural-voice-captions), this standalone Python package combines four specialized, deterministic signal sources:

1. **Exact Musical & Stimmfach Analysis (`midi_analyzer.py`)** — parses ROSVOT `.notes.json` and Standard MIDI (`.mid` / `.midi`, pure Python with zero external MIDI dependencies) to derive classical **Stimmfach** (*Coloratura / Lyric / Dramatic Soprano, Mezzo-Soprano, Contralto / Alto, Countertenor, Lyric / Dramatic Tenor, Baritone, Bass-Baritone, Bass*), exact `p10–p90` pitch range (e.g. `G3-E5`), Krumhansl-Schmuckler key/mode, BPM, and five calibrated singing tempo buckets.
2. **Vocal Acoustics (`ears_predictor.py`)** — wraps [`laion/humaneness-ears-base-medium`](https://huggingface.co/laion/humaneness-ears-base-medium) for gender, age, singing register (*chest voice, mixed belt, head voice, breathy, falsetto*), vocal timbre (*warm, bright, raspy, smooth, resonant*), articulation clarity, genuineness, AudioBox Production Quality (`PQ`), and optional singing-relevant vocal bursts.
3. **Music-Domain Emotion & Affect (`music_emotion_predictor.py`)** — wraps [`laion/clap2m-music-emotion40-arousal-valence`](https://huggingface.co/laion/clap2m-music-emotion40-arousal-valence) on frozen [`laion/clap2-medium-audioxl-s1B`](https://huggingface.co/laion/clap2-medium-audioxl-s1B) with bundled music-domain Z-score calibration (`N = 69,803` music segments) to select Top-3 calibrated EmoNet-40 emotions plus Arousal (`0–5`) and Valence (`-2..+2`).
4. **Metadata & 497-Subgenre Aesthetics Reward Map (`genre_aesthetics_map.py`)** — cleans and merges corpus metadata (Genre, Style, Mood, Language) and maps every singing style to verified class-conditional reward slugs in [`laion/clap2m-497-subgenre-aesthetics`](https://huggingface.co/laion/clap2m-497-subgenre-aesthetics) for downstream DPO / RLHF training and data filtering.

---

## Why Procedural Singing Captions Beat Audio LLMs

Audio-language models frequently hallucinate musical facts that break downstream singing voice synthesis (SVS) and text-to-music conditioning — misreporting baritones as sopranos, inventing instruments on dry a cappella stems, fabricating BPM/key, or repeating generic emotional adjectives regardless of actual intensity.

| Property | Generative Audio LLM Captioning | Procedural Singing Voice Captions |
|---|---|---|
| **Throughput** | Slow autoregressive decoding (seconds/clip) | **~50× faster** single-pass encoder inference + pure-Python rendering |
| **Pitch Range & Stimmfach** | Often guessed or contradictory | **Exact** from MIDI/ROSVOT `p10–p90` + EARS gender (`G3-E5`, *lyric soprano*) |
| **Key, Mode & Tempo** | Frequently hallucinated | **Deterministic** Krumhansl-Schmuckler key/mode + IOI / MIDI meta-tempo BPM |
| **Emotion Calibration** | Uncalibrated base-rate bias | **Music-domain Z-scores** (`N = 69,803` segments); emotions with `z < 0.6` strictly omitted |
| **Genre & Reward Alignment** | Unstructured free text | **Verified 497-subgenre slugs** ready for class-conditional DPO / RLHF rewards |
| **Training Regularization** | Fixed phrasing style | **7 surface templates** (prose + terse tags) + seeded **15% attribute dropout** |

---

## Architecture

```text
Audio (.flac / .wav / .mp3)          MIDI / ROSVOT (.notes.json / .mid)          Corpus Metadata
   │                    │                             │                        (genre, style, mood, lang)
   ▼                    ▼                             ▼                                    │
Humaneness EARS      CLAP2-M + Emotion-42       MIDI Analyzer                              ▼
(Medium encoder)     (40 Emo + A/V heads)       (pure-Python SMF + JSON)         Genre & Aesthetics Map
   │                    │                             │                          (497 verified slugs)
   ├─ Gender & Age      ├─ Top-3 Emotions (Z≥0.6)     ├─ Stimmfach & Range                 │
   ├─ Singing Register  ├─ Arousal (0..5)             ├─ Key & Mode (KS)                   │
   ├─ Timbre & Clarity  └─ Valence (-2..+2)           └─ BPM & Tempo Bucket                │
   └─ Genuineness & PQ          │                             │                            │
           └────────────────────┴──────────────┬──────────────┴────────────────────────────┘
                                               ▼
                                      Caption Builder (CPU)
                         ┌─────────────────────┴─────────────────────┐
                         ▼                                           ▼
               Natural Prose Caption                       Terse Tag Caption
          (6 prose templates + seeded 15%            (comma-separated conditioning tags
           attribute dropout for training)            + JSONL sidecar & DPO reward weights)
```

### Music-Domain Emotion Z-Score Bucketing

All 40 EmoNet music emotions are Z-normalized using bundled music-domain statistics (`pred_mean`, `pred_std` from `emotion42_music_zscore_stats.json`, measured across 69,803 real music segments):

| Music-Domain Z-Score | Intensity Tier | Rendered Intensity Adverbs | Caption Behavior |
|---|---|---|---|
| `z >= 2.0` | **Intense** | `intensely`, `overwhelmingly` | Included (top-3 ranked by Z) |
| `1.2 <= z < 2.0` | **Strong** | `strongly`, `deeply` | Included (top-3 ranked by Z) |
| `0.6 <= z < 1.2` | **Subtle** | `subtly`, `mildly` | Included (top-3 ranked by Z) |
| `z < 0.6` | **Sub-threshold** | *(none)* | **Strictly omitted** — zero filler |

### Stimmfach & Tempo Buckets

- **Female Stimmfach:** `coloratura soprano`, `lyric soprano`, `dramatic soprano`, `mezzo-soprano`, `contralto`, `alto`
- **Male Stimmfach:** `countertenor`, `lyric tenor`, `dramatic tenor`, `baritone`, `bass-baritone`, `bass`
- **Tempo / Speed Buckets:** `very slow adagio`, `gentle ballad pace`, `moderate steady tempo`, `upbeat rhythmic`, `fast virtuosic`

---

## Model & Resource Links

| Component / Artifact | Repository | Role in Ecosystem |
|---|---|---|
| **Vocal Acoustics Encoder** | [`laion/humaneness-ears-base-medium`](https://huggingface.co/laion/humaneness-ears-base-medium) | Gender, age, singing register, vocal timbre, clarity, genuineness, AudioBox PQ & vocal bursts |
| **Shared Music Audio Backbone** | [`laion/clap2-medium-audioxl-s1B`](https://huggingface.co/laion/clap2-medium-audioxl-s1B) | Frozen 640-D `CLAP2-Medium` encoder powering emotion & subgenre aesthetic heads |
| **Music Emotion-40 + A/V** | [`laion/clap2m-music-emotion40-arousal-valence`](https://huggingface.co/laion/clap2m-music-emotion40-arousal-valence) | 40 calibrated music emotions + Arousal (`0–5`) & Valence (`-2..+2`) |
| **497-Subgenre Aesthetics** | [`laion/clap2m-497-subgenre-aesthetics`](https://huggingface.co/laion/clap2m-497-subgenre-aesthetics) | Class-conditional subgenre aesthetic reward models (497 verified slugs) for DPO/RLHF |
| **Singing Voice Corpus** | [`laion/synthetic-singing-voice`](https://huggingface.co/datasets/laion/synthetic-singing-voice) | Solo singing & separated lead-vocal corpus with ROSVOT notes, MIDI & metadata |
| **25 Hz Semantic Tokenizer** | [`laion/ACE-Step-1.5-25Hz-Semantic-Tokenizer`](https://huggingface.co/laion/ACE-Step-1.5-25Hz-Semantic-Tokenizer) | Emotion-aware 25 Hz semantic audio tokenizer for music & singing synthesis |
| **Flow-DPO Music DiT** | [`laion/ACE-Step-1.5-XL-25Hz-DiT-FlowDPO`](https://huggingface.co/laion/ACE-Step-1.5-XL-25Hz-DiT-FlowDPO) | 25 Hz ACE-Step 1.5 XL DiT aligned with Flow-DPO |
| **MIDI-to-Singing LoRA Pilot** | [`laion/ACE-Step-1.5-XL-25Hz-MIDI-Singing-LoRA-Pilot`](https://huggingface.co/laion/ACE-Step-1.5-XL-25Hz-MIDI-Singing-LoRA-Pilot) | Singing voice synthesis LoRA trained with procedural singing captions & MIDI guides |
| **Interactive Pilot Demo Space** | [`laion/acestep-25hz-midi-singing-pilot`](https://huggingface.co/spaces/laion/acestep-25hz-midi-singing-pilot) | Hugging Face Space showcasing MIDI-conditioned singing synthesis outputs |
| **Sibling Speech Captioner** | [`LAION-AI/procedural-voice-captions`](https://github.com/LAION-AI/procedural-voice-captions) | Procedural speech & voice-acting captioning (`GENERAL` / timed `SCRIPT`) |

---

## Installation

```bash
git clone https://github.com/LAION-AI/procedural-singing-voice-captions.git
cd procedural-singing-voice-captions

# Lightweight install (MIDI/ROSVOT analysis, offline Z-calibration, slug mapping & caption builder — NumPy only)
pip install -e .

# Full neural inference install (adds PyTorch, Transformers, OpenCLIP, SoundFile, SciPy, HuggingFace Hub)
pip install -e ".[inference]"
```

Model checkpoints (`laion/humaneness-ears-base-medium`, `laion/clap2-medium-audioxl-s1B`, and `laion/clap2m-music-emotion40-arousal-valence`) download automatically on first inference call. Set `HUMANENESS_EARS_DIR` or pass `--ears-dir` / `--emotion-weights` to use local snapshots offline.

---

## Quickstart

### 1. Python API (Full Audio + MIDI Pipeline)

```python
from procedural_singing_captions import (
    EarsVocalPredictor,
    MusicEmotionPredictor,
    analyze_midi_file,
    build_singing_caption,
    build_training_caption,
)

# 1) Load predictors once
ears_model = EarsVocalPredictor(device="cuda")
emo_model = MusicEmotionPredictor(device="cuda")

# 2) Analyze audio & note timeline (.notes.json or .mid)
ears = ears_model.predict_file("aria.flac")
midi = analyze_midi_file("aria.notes.json", gender=ears.gender)
emo = emo_model.predict_file("aria.flac", seed=42)

# 3) Build complete, zero-hallucination caption + DPO reward mapping
rec = build_singing_caption(
    clip_id="aria_de_001",
    midi=midi,
    ears=ears,
    music_emotion=emo,
    genre="Opera",
    style="classical aria",
    mood="dramatic",
    language="de",
    recording_setting="dry_studio",
    template="natural",
    seed=42,
)

print(rec.caption)
print(rec.terse_caption)
print(rec.stimmfach, rec.pitch_range, rec.keyscale, rec.bpm)
print(rec.aesthetics_slug, rec.aesthetics_reward_weights)

# 4) For generative model training: seeded template rotation + 15% attribute dropout
train_rec = build_training_caption(
    clip_id="aria_de_001",
    midi=midi,
    ears=ears,
    music_emotion=emo,
    genre="Opera",
    language="de",
    dropout_prob=0.15,
    seed=123,
)
print(train_rec.caption)
print("Dropped optional slots:", train_rec.dropped_attributes)
```

### 2. Command-Line Interface (`procedural-singing-captions`)

```bash
# Single audio + MIDI/ROSVOT clip
procedural-singing-captions \
  --audio clip.flac \
  --midi clip.notes.json \
  --genre "Opera" --lang de --setting dry_studio \
  --out caption.jsonl

# Batch directory of paired audio/MIDI/JSON files OR WebDataset .tar shards
procedural-singing-captions \
  --input-dir ./singing_shards/ \
  --template random --dropout 0.15 --seed 42 \
  --out singing_captions.jsonl

# Offline / CPU-only re-captioning from a JSONL manifest (MIDI + precomputed scores + metadata)
procedural-singing-captions \
  --manifest precomputed_clips.jsonl \
  --no-models --template acestep_cover \
  --out recaptioned.jsonl
```

Every output JSONL line contains:
`id`, `caption`, `terse_caption`, `template`, `metadata`, `aesthetics_slug`, `aesthetics_reward_weights`, `stimmfach`, `pitch_range`, `keyscale`, `bpm`, `tempo_bucket`, `top3_emotions`, `arousal`, `valence`, `ears_metrics`, `midi_metrics`, and `dropped_attributes`.

---

## Worked Example Captions (EN / DE / FR / ES / NL)

All examples below are generated directly by `build_singing_caption()` across five languages, genres, Stimmfach classes, and surface templates:

### 1. German Opera Aria (`DE` · `template="natural"` · slug: `opera`)
> **Prose:** A dry close-mic studio solo vocal performed by an adult female lyric soprano (D#4-F5), singing German Opera, classical aria in D minor at a gentle ballad pace (78 BPM). The voice features a resonant and warm timbre in head voice, crisp articulation, and a deeply heartfelt delivery. Emotionally, the performance feels overwhelmingly longing, deeply awe-struck, subtly sad, and dramatic, with melancholic, brooding mood and high-energy, driving intensity.
>
> **Terse:** `dry studio solo vocal, adult female lyric soprano, D#4-F5, German, opera, classical aria, D minor, gentle ballad pace, 78 BPM, head voice, resonant, warm, crisp articulation, overwhelmingly longing, deeply awe-struck, subtly sad, dramatic, high-energy, driving intensity, melancholic, brooding mood, deeply heartfelt`
>
> **DPO Reward Weights:** `{"opera": 0.75, "classical": 0.25}`

### 2. Dutch Lullaby (`NL` · `template="natural"` · slug: `children_s_music`)
> **Prose:** An unaccompanied solo a cappella singing voice performed by a young adult female alto (A3-G4), singing Dutch Lullaby, acoustic in A minor at a very slow adagio (64 BPM). The voice features a warm, smooth, and delicate timbre in a breathy vocal register, clear articulation, and a deeply heartfelt delivery. Emotionally, the performance feels overwhelmingly affectionate, deeply content, mildly relieved, and soothing, with warm, uplifting mood and serene, ultra-low energy.
>
> **Terse:** `solo a cappella vocal, young adult female alto, A3-G4, Dutch, lullaby, acoustic, A minor, very slow adagio, 64 BPM, breathy, warm, smooth, delicate, overwhelmingly affectionate, deeply content, mildly relieved, soothing, serene, ultra-low energy, warm, uplifting mood, deeply heartfelt`
>
> **DPO Reward Weights:** `{"children_s_music": 0.5, "acoustic": 0.3, "soft_pop": 0.2}`

### 3. English Upbeat Pop (`EN` · `template="acestep_cover"` · slug: `pop`)
> **Prose:** Clean isolated solo lead vocal, young adult female mezzo-soprano (E4-C5), English vocal performance, Pop, dance pop style, C major, upbeat rhythmic (126 BPM), overwhelmingly elated, strongly hopeful, subtly amused, and joyful delivery, radiant, joyful brightness, high-energy, driving intensity, bright timbre in mixed belt, crisp articulation, pure human singing voice only, no instruments, no accompaniment
>
> **Terse:** `isolated solo lead vocal, young adult female mezzo-soprano, E4-C5, English, pop, dance pop, C major, upbeat rhythmic, 126 BPM, mixed belt, bright, crisp articulation, overwhelmingly elated, strongly hopeful, subtly amused, joyful, high-energy, driving intensity, radiant, joyful brightness`
>
> **DPO Reward Weights:** `{"pop": 0.75, "contemporary_pop_rock": 0.25}`

### 4. French Vocal Jazz / Chanson (`FR` · `template="vocal_first"` · slug: `vocal_jazz`)
> **Prose:** Mature adult male baritone (E3-D4) with a warm and raspy tone sung in chest voice with clear articulation. Dry close-mic studio solo vocal, French Jazz, Chanson, C major, gentle ballad pace (88 BPM). Conveys deeply contemplative, deeply affectionate, mildly longing, and intimate emotion, bittersweet, balanced emotional tone, calm, restrained energy, and deeply heartfelt expression.
>
> **Terse:** `dry studio solo vocal, mature adult male baritone, E3-D4, French, jazz, chanson, C major, gentle ballad pace, 88 BPM, chest voice, warm, raspy, deeply contemplative, deeply affectionate, mildly longing, intimate, calm, restrained energy, deeply heartfelt`
>
> **DPO Reward Weights:** `{"vocal_jazz": 0.65, "jazz": 0.35}`

### 5. Spanish Folk Ballad (`ES` · `template="two_sentence"` · slug: `folk`)
> **Prose:** Clean isolated solo lead vocal, adult male lyric tenor (G3-G4), Spanish Folk, acoustic, G major, moderate steady tempo (104 BPM). Warm and resonant timbre, chest voice, clear articulation, strongly proud, deeply longing, mildly grateful, and nostalgic emotional delivery, bittersweet, balanced emotional tone with moderate, balanced energy, deeply heartfelt phrasing.
>
> **Terse:** `isolated solo lead vocal, adult male lyric tenor, G3-G4, Spanish, folk, acoustic, G major, moderate steady tempo, 104 BPM, chest voice, warm, resonant, strongly proud, deeply longing, mildly grateful, nostalgic, deeply heartfelt`
>
> **DPO Reward Weights:** `{"folk": 0.65, "contemporary_folk": 0.35}`

---

## Plugging Directly into Downstream 497-Subgenre DPO / RLHF Rewards

Every caption record automatically resolves corpus genre/style metadata into verified subgenre slugs and normalized composite reward weights from [`laion/clap2m-497-subgenre-aesthetics`](https://huggingface.co/laion/clap2m-497-subgenre-aesthetics) (validated at import time against all 497 slugs in `data/label_map_497.json`):

```python
from procedural_singing_captions import map_genre_to_aesthetics

# 1) Map any singing prompt or dataset metadata to verified 497-subgenre aesthetic weights
mapping = map_genre_to_aesthetics(genre="Symphonic Metal", style="operatic soprano", language="en")
print(mapping.primary_slug)     # "symphonic_metal"
print(mapping.reward_weights)   # {"symphonic_metal": 0.65, "heavy_metal": 0.2, "opera": 0.15}

# 2) Score candidate generations directly with laion/clap2m-497-subgenre-aesthetics
# (using CLAP2MSubgenreAesthetics from laion/clap2m-497-subgenre-aesthetics/inference.py):
#
#   scorer = CLAP2MSubgenreAesthetics()
#   r_win  = scorer.reward_score("candidate_a.flac", mapping.reward_weights, use_zscore=True)
#   r_lose = scorer.reward_score("candidate_b.flac", mapping.reward_weights, use_zscore=True)
```

Because `laion/clap2m-music-emotion40-arousal-valence` and `laion/clap2m-497-subgenre-aesthetics` share the exact same frozen `CLAP2-Medium` audio encoder (`640`-D), a single forward pass yields both **affective alignment** (40 emotions + Arousal + Valence) and **genre-conditional aesthetic quality** (497 subgenre heads) for DPO pair ranking and reward-weighted fine-tuning.

---

## Repository Structure

```text
procedural-singing-voice-captions/
├── procedural_singing_captions/
│   ├── __init__.py
│   ├── midi_analyzer.py            # ROSVOT .notes.json & pure-Python .mid parser, Stimmfach, KS key, tempo
│   ├── ears_predictor.py           # laion/humaneness-ears-base-medium wrapper + offline score interpreter
│   ├── music_emotion_predictor.py  # laion/clap2m-music-emotion40-arousal-valence wrapper + Z-score bucketing
│   ├── genre_aesthetics_map.py     # Corpus metadata cleaner + verified 497-subgenre reward slug mapper
│   ├── caption_builder.py          # Multi-template prose/tag builder + 15% seeded attribute dropout
│   ├── cli.py                      # Single-file, JSONL manifest & WebDataset TAR CLI
│   └── data/
│       ├── emotion42_music_zscore_stats.json  # 42-head music-domain Z-score stats (N = 69,803)
│       └── label_map_497.json                 # Exact 497 subgenre slugs & display names
├── tests/
│   └── test_caption_builder.py     # 49 CPU-only unit & CLI integration tests (no GPU / no downloads)
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Running Tests

The full unit & CLI test suite runs in under 0.5 seconds on CPU with zero GPU or network downloads:

```bash
pytest -v tests/test_caption_builder.py
```

---

## License

This repository's code is released under the [MIT License](LICENSE). Model weights referenced via Hugging Face follow their respective model card licenses (e.g., CC-BY-4.0 for the LAION CLAP2-M music understanding suite and `laion/synthetic-singing-voice`; see [`laion/humaneness-ears-base-medium`](https://huggingface.co/laion/humaneness-ears-base-medium) for Humaneness EARS license terms).
