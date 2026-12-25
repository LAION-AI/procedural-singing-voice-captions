"""Procedurally Generated Singing Voice Captions.

Zero-hallucination, acoustically and musically grounded singing voice captions
combining MIDI/ROSVOT pitch & Stimmfach analysis, LAION Humaneness EARS Medium,
LAION CLAP2-M Music Emotion-40 + Arousal & Valence, and 497-subgenre aesthetic
reward mapping.
"""
from __future__ import annotations

from .caption_builder import (
    DEFAULT_TRAINING_DROPOUT,
    TEMPLATE_NAMES,
    SingingCaptionRecord,
    build_singing_caption,
    build_training_caption,
)
from .ears_predictor import (
    EARS_MODEL_REPO,
    EARS_MODEL_REVISION,
    EarsPrediction,
    EarsVocalPredictor,
    interpret_ears_scores,
)
from .genre_aesthetics_map import (
    AESTHETICS_497_REPO,
    VALID_497_SLUGS,
    AestheticsMapping,
    load_497_label_map,
    map_genre_to_aesthetics,
    normalize_language,
)
from .midi_analyzer import (
    TEMPO_BUCKETS,
    MidiAnalysis,
    NoteEvent,
    analyze_midi_file,
    analyze_midi_notes,
    classify_stimmfach,
    classify_tempo_bucket,
    estimate_key_krumhansl_schmuckler,
    hz_to_midi,
    load_notes,
    midi_to_hz,
    midi_to_name,
    name_to_midi,
    parse_midi_bytes,
    parse_midi_file,
    parse_notes_json,
    write_midi_notes,
)
from .music_emotion_predictor import (
    CLAP2M_REPO,
    EMOTION42_REPO,
    Z_TIER_INTENSE,
    Z_TIER_STRONG,
    Z_TIER_SUBTLE,
    EmotionCue,
    MusicEmotionPrediction,
    MusicEmotionPredictor,
    calibrate_emotion42_scores,
    describe_arousal,
    describe_valence,
    interpret_music_emotion,
    load_music_emotion_stats,
    z_to_intensity_tier,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # MIDI & Stimmfach
    "NoteEvent",
    "MidiAnalysis",
    "TEMPO_BUCKETS",
    "midi_to_hz",
    "hz_to_midi",
    "midi_to_name",
    "name_to_midi",
    "parse_notes_json",
    "parse_midi_bytes",
    "parse_midi_file",
    "write_midi_notes",
    "load_notes",
    "classify_stimmfach",
    "estimate_key_krumhansl_schmuckler",
    "classify_tempo_bucket",
    "analyze_midi_notes",
    "analyze_midi_file",
    # EARS
    "EARS_MODEL_REPO",
    "EARS_MODEL_REVISION",
    "EarsPrediction",
    "EarsVocalPredictor",
    "interpret_ears_scores",
    # CLAP2-M Music Emotion-40 + Arousal & Valence
    "CLAP2M_REPO",
    "EMOTION42_REPO",
    "Z_TIER_INTENSE",
    "Z_TIER_STRONG",
    "Z_TIER_SUBTLE",
    "EmotionCue",
    "MusicEmotionPrediction",
    "MusicEmotionPredictor",
    "load_music_emotion_stats",
    "calibrate_emotion42_scores",
    "z_to_intensity_tier",
    "describe_arousal",
    "describe_valence",
    "interpret_music_emotion",
    # Genre & 497 Aesthetics Map
    "AESTHETICS_497_REPO",
    "VALID_497_SLUGS",
    "AestheticsMapping",
    "load_497_label_map",
    "normalize_language",
    "map_genre_to_aesthetics",
    # Caption Builder
    "DEFAULT_TRAINING_DROPOUT",
    "TEMPLATE_NAMES",
    "SingingCaptionRecord",
    "build_singing_caption",
    "build_training_caption",
]
