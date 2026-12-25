"""Comprehensive CPU-only unit tests for procedural-singing-voice-captions.

Verifies Stimmfach logic, ROSVOT .notes.json & binary .mid parsing, Krumhansl-Schmuckler
key/mode detection, tempo/speed bucketing, Humaneness EARS score interpretation,
CLAP2-M Z-score calibration & strict omission (z < 0.6), genre metadata merging,
497-subgenre aesthetic slug mapping, multi-template diversity, 15% attribute dropout,
and CLI single/manifest/WebDataset TAR execution without requiring GPU or downloads.
"""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from procedural_singing_captions import (
    DEFAULT_TRAINING_DROPOUT,
    TEMPLATE_NAMES,
    TEMPO_BUCKETS,
    VALID_497_SLUGS,
    NoteEvent,
    analyze_midi_file,
    analyze_midi_notes,
    build_singing_caption,
    build_training_caption,
    calibrate_emotion42_scores,
    classify_stimmfach,
    classify_tempo_bucket,
    describe_arousal,
    describe_valence,
    estimate_key_krumhansl_schmuckler,
    interpret_ears_scores,
    interpret_music_emotion,
    load_music_emotion_stats,
    map_genre_to_aesthetics,
    midi_to_name,
    name_to_midi,
    parse_midi_file,
    parse_notes_json,
    write_midi_notes,
    z_to_intensity_tier,
)
from procedural_singing_captions.cli import main as cli_main


def _make_melody(pitches, step_s=0.45, dur_s=0.40):
    return [
        {"pitch": int(p), "onset": round(i * step_s, 4), "offset": round(i * step_s + dur_s, 4)}
        for i, p in enumerate(pitches)
    ]


# ---------------------------------------------------------------------------
# 1. Stimmfach, Pitch Range, Key/Mode & Tempo Bucket tests
# ---------------------------------------------------------------------------

class TestMidiAnalyzer:
    @pytest.mark.parametrize(
        "p10,p50,p90,gender,nps,expected",
        [
            # Female Stimmfach classes
            (65, 74, 84, "female", 3.5, "coloratura soprano"),
            (62, 70, 77, "female", 2.4, "lyric soprano"),
            (58, 66, 76, "female", 2.0, "dramatic soprano"),
            (57, 64, 71, "female", 2.2, "mezzo-soprano"),
            (52, 58, 65, "female", 2.0, "contralto"),
            (55, 60, 66, "female", 2.0, "alto"),
            # Male Stimmfach classes
            (60, 68, 76, "male", 2.4, "countertenor"),
            (55, 63, 70, "male", 2.5, "lyric tenor"),
            (49, 59, 68, "male", 2.0, "dramatic tenor"),
            (48, 56, 63, "male", 2.2, "baritone"),
            (45, 53, 60, "male", 2.0, "bass-baritone"),
            (40, 47, 55, "male", 1.8, "bass"),
        ],
    )
    def test_stimmfach_classification(self, p10, p50, p90, gender, nps, expected):
        assert classify_stimmfach(p10, p50, p90, gender=gender, notes_per_second=nps) == expected

    def test_pitch_name_roundtrip(self):
        assert midi_to_name(55) == "G3"
        assert midi_to_name(76) == "E5"
        assert name_to_midi("G3") == 55
        assert name_to_midi("E5") == 76
        assert name_to_midi("Bb4") == 70

    def test_krumhansl_schmuckler_major_and_minor(self):
        # Clear G major melody (G-B-D-G-F#-G-D-B-G)
        g_maj = [67, 71, 74, 79, 78, 79, 74, 71, 67, 74, 67]
        tonic, mode, ks, conf = estimate_key_krumhansl_schmuckler(g_maj, [0.5] * len(g_maj))
        assert tonic == "G" and mode == "major" and ks == "G major"
        assert conf > 0.5

        # Clear A minor melody (A-C-E-A-F-E-D-C-B-A)
        a_min = [57, 60, 64, 69, 65, 64, 62, 60, 59, 57, 64, 57]
        tonic_m, mode_m, ks_m, conf_m = estimate_key_krumhansl_schmuckler(a_min, [0.5] * len(a_min))
        assert tonic_m == "A" and mode_m == "minor" and ks_m == "A minor"
        assert conf_m > 0.5

    def test_tempo_buckets_cover_all_five_tiers(self):
        assert classify_tempo_bucket(62, 0.9) == "very slow adagio"
        assert classify_tempo_bucket(78, 1.7) == "gentle ballad pace"
        assert classify_tempo_bucket(104, 2.8) == "moderate steady tempo"
        assert classify_tempo_bucket(128, 3.9) == "upbeat rhythmic"
        assert classify_tempo_bucket(152, 5.4) == "fast virtuosic"
        for b in TEMPO_BUCKETS:
            assert isinstance(b, str) and len(b) > 0

    def test_rosvot_notes_json_and_binary_midi_roundtrip(self, tmp_path: Path):
        # Lyric soprano melody centered around C5 with upper extension to F5 (p10..p90 ~ E4-F5)
        pitches = [60, 64, 67, 72, 74, 76, 77, 76, 74, 72, 71, 69, 67, 64]
        raw_notes = _make_melody(pitches, step_s=0.65, dur_s=0.58)

        # 1) ROSVOT .notes.json
        nj_path = tmp_path / "aria.notes.json"
        nj_path.write_text(json.dumps({"notes": raw_notes}), encoding="utf-8")
        parsed_json = parse_notes_json(nj_path)
        assert len(parsed_json) == len(raw_notes)
        res_json = analyze_midi_file(nj_path, gender="female")
        assert res_json.stimmfach in ("lyric soprano", "dramatic soprano")
        assert res_json.keyscale == "C major"
        assert res_json.voiced_fraction > 0.8

        # 2) Standard MIDI .mid binary roundtrip at explicit 76 BPM
        mid_path = tmp_path / "aria.mid"
        write_midi_notes(parsed_json, mid_path, bpm=76.0)
        parsed_mid, explicit_bpm = parse_midi_file(mid_path)
        assert len(parsed_mid) == len(raw_notes)
        assert explicit_bpm is not None and abs(explicit_bpm - 76.0) < 0.5
        res_mid = analyze_midi_file(mid_path, gender="female")
        assert res_mid.bpm == 76
        assert res_mid.tempo_source == "explicit_midi"
        assert res_mid.tempo_bucket == "gentle ballad pace"
        assert res_mid.range_str == res_json.range_str


# ---------------------------------------------------------------------------
# 2. Humaneness EARS offline interpreter tests
# ---------------------------------------------------------------------------

class TestEarsInterpreter:
    def test_register_timbre_and_bursts(self):
        pred = interpret_ears_scores(
            scores_z={
                "eiv_extra:Gender": 1.4,
                "voiceclap_attribute:Gender": 1.2,
                "eiv_extra:Age": -0.6,
                "vn_R_HEAD_reg": 1.5,
                "vn_R_CHST_reg": -0.2,
                "vn_WARM_reg": 1.1,
                "vn_FULL_reg": 0.9,
                "vn_SMTH_reg": 0.7,
                "vn_CLRT_reg": 1.0,
                "genuineness_0_6": 0.9,
            },
            scores_raw={"audiobox:PQ": 7.85, "audiobox:CE": 7.20, "genuineness_0_6": 4.9},
            burst_proposals=[
                {
                    "start_s": 1.2,
                    "end_s": 1.6,
                    "onset_probability": 0.82,
                    "top3_classes": [{"label": "Deep Breath", "softmax_probability": 0.71}],
                }
            ],
        )
        assert pred.gender == "female"
        assert pred.age_label == "young adult"
        assert pred.register == "head voice"
        assert "warm" in pred.timbre_cues and "resonant" in pred.timbre_cues
        assert pred.articulation_clarity == "crisp articulation"
        assert pred.genuineness_label == "deeply heartfelt"
        assert pred.audiobox_pq == pytest.approx(7.85, abs=1e-3)
        assert "audible deep breath" in pred.vocal_bursts

    def test_falsetto_detection(self):
        pred = interpret_ears_scores(
            scores_z={
                "eiv_extra:Gender": -1.3,
                "voiceclap_attribute:Gender": -1.1,
                "vn_R_HEAD_reg": 1.1,
                "vn_S_WHIS_reg": 0.95,
                "vn_R_CHST_reg": -1.0,
                "vn_REGS_reg": 1.4,
                "vn_FULL_reg": -0.8,
            }
        )
        assert pred.gender == "male"
        assert pred.register in ("falsetto", "head voice", "breathy")
        assert pred.register_scores["falsetto"] > 0.8


# ---------------------------------------------------------------------------
# 3. CLAP2-M Music Emotion-40 Z-score calibration & strict Z < 0.6 omission
# ---------------------------------------------------------------------------

class TestMusicEmotionCalibration:
    def test_bundled_stats_has_42_heads(self):
        stats = load_music_emotion_stats()
        assert len(stats) == 42
        assert "Arousal" in stats and "Valence" in stats
        assert "Longing" in stats and "Sadness" in stats and "Triumph" in stats

    def test_z_score_tiers_and_strict_omission(self):
        assert z_to_intensity_tier(2.40) == "intense"
        assert z_to_intensity_tier(2.00) == "intense"
        assert z_to_intensity_tier(1.50) == "strong"
        assert z_to_intensity_tier(1.20) == "strong"
        assert z_to_intensity_tier(0.85) == "subtle"
        assert z_to_intensity_tier(0.60) == "subtle"
        assert z_to_intensity_tier(0.59) is None
        assert z_to_intensity_tier(-0.50) is None

    def test_all_below_threshold_emotions_strictly_omitted(self):
        emo = interpret_music_emotion(
            z_scores={
                "Sadness": 0.55,
                "Longing": 0.42,
                "Anger": 0.10,
                "Elation": -0.35,
            },
            arousal=2.9,
            valence=0.2,
        )
        assert emo.top3_emotions == []

    def test_top3_selection_and_calibration_from_raw(self):
        raw_clipped, z_map = calibrate_emotion42_scores(
            {
                "Longing": 3.5,     # pred_mean ~ 0.867, std ~ 1.050 -> z ~ +2.51 (intense)
                "Sadness": 2.2,     # pred_mean ~ 0.634, std ~ 0.997 -> z ~ +1.57 (strong)
                "Affection": 1.5,   # pred_mean ~ 0.656, std ~ 1.042 -> z ~ +0.81 (subtle)
                "Anger": 0.5,       # pred_mean ~ 0.409, std ~ 0.748 -> z ~ +0.12 (omitted)
                "Arousal": 1.8,
                "Valence": -0.6,
            }
        )
        assert z_map["Longing"] >= 2.0
        assert 1.2 <= z_map["Sadness"] < 2.0
        assert 0.6 <= z_map["Affection"] < 1.2
        assert z_map["Anger"] < 0.6

        pred = interpret_music_emotion(raw_scores=raw_clipped, seed=7)
        names = [e.name for e in pred.top3_emotions]
        assert names == ["Longing", "Sadness", "Affection"]
        assert pred.top3_emotions[0].tier == "intense"
        assert pred.top3_emotions[0].adverb in ("intensely", "overwhelmingly")
        assert pred.top3_emotions[1].tier == "strong"
        assert pred.top3_emotions[1].adverb in ("strongly", "deeply")
        assert pred.top3_emotions[2].tier == "subtle"
        assert pred.top3_emotions[2].adverb in ("subtly", "mildly")
        assert "calm" in pred.arousal_label
        assert "melancholic" in pred.valence_label

    def test_arousal_and_valence_extremes(self):
        assert "serene" in describe_arousal(1.2, -2.5)
        assert "explosive" in describe_arousal(4.4, 2.3)
        assert "sombre" in describe_valence(-1.2, -2.4)
        assert "radiant" in describe_valence(1.4, 1.9)


# ---------------------------------------------------------------------------
# 4. Genre Metadata Merging & 497-Subgenre Aesthetics Mapping tests
# ---------------------------------------------------------------------------

class TestGenreAestheticsMap:
    def test_497_slugs_loaded(self):
        assert len(VALID_497_SLUGS) == 497

    @pytest.mark.parametrize(
        "genre,lang,expected_primary",
        [
            ("Opera", "it", "opera"),
            ("Lullaby", "de", "children_s_music"),
            ("Broadway Musical", "en", "musicals"),
            ("Symphonic Metal", "en", "symphonic_metal"),
            ("Jazz", "en", "vocal_jazz"),
            ("Folk", "nl", "folk"),
            ("Hip-Hop/Rap", "en", "hip_hop"),
            ("A Cappella", "en", "doo_wop"),
            ("A Cappella Gospel", "en", "gospel"),
            ("Soul/R&B", "en", "soul"),
            ("Classical Lied", "de", "classical"),
            ("Chanson", "fr", "chanson"),
            ("NDW", "de", "neue_deutsche_welle"),
            ("J-Pop", "ja", "j_pop"),
            ("Solo lead singing. style: Pop", "en", "pop"),
            ("Nederpop", "nl", "nederpop"),
        ],
    )
    def test_verified_slug_mappings(self, genre, lang, expected_primary):
        m = map_genre_to_aesthetics(genre=genre, language=lang)
        assert m.primary_slug == expected_primary
        assert m.primary_slug in VALID_497_SLUGS
        for slug in m.reward_weights:
            assert slug in VALID_497_SLUGS
        assert sum(m.reward_weights.values()) == pytest.approx(1.0, abs=1e-2)

    def test_noisy_prefix_cleaned(self):
        m = map_genre_to_aesthetics(genre="Solo lead singing. style: French Chanson", language="fr")
        assert m.normalized_genre == "French Chanson"
        assert m.language_name == "French"
        assert m.primary_slug == "chanson"

    def test_primary_genre_beats_secondary_style_slug(self):
        m = map_genre_to_aesthetics(genre="Lullaby", style="acoustic", language="nl")
        assert m.primary_slug == "children_s_music"
        assert "acoustic" in m.reward_weights


# ---------------------------------------------------------------------------
# 5. Caption Builder: Merging, Z-omission, Multi-Template Diversity & Dropout
# ---------------------------------------------------------------------------

class TestCaptionBuilder:
    def _sample_inputs(self):
        midi = analyze_midi_notes(
            _make_melody([60, 64, 67, 72, 74, 76, 74, 72, 69, 67, 64, 60], step_s=0.60, dur_s=0.52),
            gender="female",
            explicit_bpm=78.0,
        )
        ears = interpret_ears_scores(
            scores_z={
                "eiv_extra:Gender": 1.3,
                "voiceclap_attribute:Gender": 1.3,
                "eiv_extra:Age": -0.1,
                "vn_R_HEAD_reg": 1.2,
                "vn_WARM_reg": 1.0,
                "vn_FULL_reg": 0.85,
                "vn_CLRT_reg": 0.9,
                "genuineness_0_6": 0.8,
            },
            scores_raw={"audiobox:PQ": 8.1, "genuineness_0_6": 5.0},
        )
        emo = interpret_music_emotion(
            z_scores={"Longing": 2.35, "Sadness": 1.45, "Awe": 0.80, "Anger": 0.20},
            arousal=2.1,
            valence=-0.45,
            seed=42,
        )
        return midi, ears, emo

    def test_full_caption_and_terse_caption(self):
        midi, ears, emo = self._sample_inputs()
        rec = build_singing_caption(
            clip_id="opera_de_001",
            midi=midi,
            ears=ears,
            music_emotion=emo,
            genre="Opera",
            style="classical aria",
            mood="tragic",
            language="de",
            recording_setting="dry_studio",
            template="natural",
            seed=42,
        )
        assert rec.stimmfach == midi.stimmfach
        assert rec.pitch_range == midi.range_str
        assert rec.aesthetics_slug == "opera"
        assert len(rec.top3_emotions) == 3
        assert "Opera" in rec.caption
        assert "German" in rec.caption
        assert midi.stimmfach in rec.caption
        assert midi.range_str in rec.caption
        assert "tragic" in rec.caption
        assert "anger" not in rec.caption.lower()
        assert "opera" in rec.terse_caption.lower()
        assert "german" in rec.terse_caption.lower()

    def test_z_below_0_6_omitted_from_caption(self):
        midi, ears, _ = self._sample_inputs()
        weak_emo = interpret_music_emotion(
            z_scores={"Anger": 0.58, "Fear": 0.40, "Elation": 0.12},
            arousal=2.9,
            valence=0.2,
        )
        rec = build_singing_caption(
            clip_id="neutral_001",
            midi=midi,
            ears=ears,
            music_emotion=weak_emo,
            genre="Pop",
            language="en",
        )
        assert rec.top3_emotions == []
        low = rec.caption.lower()
        assert "angry" not in low and "fearful" not in low and "elated" not in low

    def test_all_templates_produce_diverse_valid_outputs(self):
        midi, ears, emo = self._sample_inputs()
        rendered = {}
        for tmpl in TEMPLATE_NAMES:
            rec = build_singing_caption(
                clip_id="div_001",
                midi=midi,
                ears=ears,
                music_emotion=emo,
                genre="Broadway Musical",
                language="en",
                template=tmpl,
                seed=11,
            )
            assert rec.template == tmpl
            assert len(rec.caption) > 30
            rendered[tmpl] = rec.caption
        # Every template must render a distinct surface form
        assert len(set(rendered.values())) == len(TEMPLATE_NAMES)

    def test_attribute_dropout_15_percent_is_seeded_and_effective(self):
        midi, ears, emo = self._sample_inputs()
        full = build_singing_caption(
            clip_id="drop_test",
            midi=midi,
            ears=ears,
            music_emotion=emo,
            genre="Jazz",
            language="en",
            dropout_prob=0.0,
            seed=0,
        )
        assert full.dropped_attributes == []

        # Across 40 seeded training draws at 15% dropout, we see deterministic variety
        dropped_counts = []
        for s in range(40):
            r = build_training_caption(
                clip_id=f"drop_test_{s}",
                midi=midi,
                ears=ears,
                music_emotion=emo,
                genre="Jazz",
                language="en",
                dropout_prob=DEFAULT_TRAINING_DROPOUT,
                seed=s,
            )
            dropped_counts.append(len(r.dropped_attributes))
            # Determinism check
            r_again = build_training_caption(
                clip_id=f"drop_test_{s}",
                midi=midi,
                ears=ears,
                music_emotion=emo,
                genre="Jazz",
                language="en",
                dropout_prob=DEFAULT_TRAINING_DROPOUT,
                seed=s,
            )
            assert r.caption == r_again.caption
            assert r.dropped_attributes == r_again.dropped_attributes

        assert any(c > 0 for c in dropped_counts)
        assert any(c < 6 for c in dropped_counts)

    def test_zero_hallucination_when_optional_signals_absent(self):
        rec = build_singing_caption(clip_id="meta_only", genre="Folk", language="es")
        assert rec.stimmfach is None
        assert rec.pitch_range is None
        assert rec.keyscale is None
        assert rec.bpm is None
        assert "BPM" not in rec.caption
        assert "soprano" not in rec.caption.lower()
        assert "Spanish" in rec.caption and "Folk" in rec.caption
        assert rec.aesthetics_slug == "folk"


# ---------------------------------------------------------------------------
# 6. CLI End-to-End Tests (Manifest + WebDataset TAR, offline --no-models)
# ---------------------------------------------------------------------------

class TestCLI:
    def test_cli_manifest_offline(self, tmp_path: Path):
        manifest = tmp_path / "batch.jsonl"
        out_jsonl = tmp_path / "out.jsonl"
        row = {
            "id": "chanson_01",
            "genre": "Chanson",
            "mood": "nostalgic",
            "language": "fr",
            "notes": _make_melody([57, 60, 64, 67, 64, 62, 60, 57], step_s=0.55, dur_s=0.48),
            "ears": {
                "gender": "female",
                "age_label": "adult",
                "register": "chest voice",
                "timbre_cues": ["warm", "smooth"],
                "audiobox_pq": 7.6,
            },
            "music_emotion": {
                "z_scores": {"Longing": 1.8, "Affection": 0.9, "Anger": 0.1},
                "arousal": 2.2,
                "valence": 0.1,
            },
        }
        manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
        rc = cli_main(["--manifest", str(manifest), "--no-models", "--out", str(out_jsonl)])
        assert rc == 0
        lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["id"] == "chanson_01"
        assert rec["aesthetics_slug"] == "chanson"
        assert rec["stimmfach"] == "alto"
        assert len(rec["top3_emotions"]) == 2
        assert "French" in rec["caption"]

    def test_cli_webdataset_tar_offline(self, tmp_path: Path):
        tar_dir = tmp_path / "tars"
        tar_dir.mkdir()
        tar_path = tar_dir / "part-0000.tar"
        notes_bytes = json.dumps(
            {"notes": _make_melody([48, 52, 55, 60, 59, 55, 52, 48], step_s=0.42, dur_s=0.38)}
        ).encode("utf-8")
        meta_bytes = json.dumps(
            {"genre": "Neue Deutsche Welle", "language": "de", "gender": "male"}
        ).encode("utf-8")

        with tarfile.open(tar_path, "w") as tf:
            for name, payload in [("clip01.notes.json", notes_bytes), ("clip01.json", meta_bytes)]:
                ti = tarfile.TarInfo(name=name)
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))

        out_jsonl = tmp_path / "tar_out.jsonl"
        rc = cli_main(["--input-dir", str(tar_dir), "--no-models", "--out", str(out_jsonl)])
        assert rc == 0
        rec = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
        assert rec["aesthetics_slug"] == "neue_deutsche_welle"
        assert rec["stimmfach"] == "baritone"
        assert "German" in rec["caption"]
