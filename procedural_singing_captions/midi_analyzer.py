"""Musical analysis of singing-voice note timelines (ROSVOT ``.notes.json`` & Standard MIDI).

Extracts deterministic, zero-hallucination vocal and musical descriptors directly from
note-level pitch and timing timelines:

- **Stimmfach (Vocal Fach):** Coloratura Soprano, Lyric Soprano, Dramatic Soprano,
  Mezzo-Soprano, Contralto / Alto, Countertenor, Lyric Tenor, Dramatic Tenor,
  Baritone, Bass-Baritone, or Bass — derived from gender + ``p10..p90`` pitch tessitura.
- **Pitch & Voiced Statistics:** Percentile range (e.g. ``G3-E5``), median pitch,
  semitone span, mean note duration, notes per second, and melodic interval spread.
- **Key & Mode:** Duration-weighted Krumhansl-Schmuckler major/minor key-finding.
- **Tempo & Speed Bucket:** BPM (from explicit MIDI tempo events or IOI estimation)
  and five calibrated singing-pace buckets:
  ``very slow adagio``, ``gentle ballad pace``, ``moderate steady tempo``,
  ``upbeat rhythmic``, and ``fast virtuosic``.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

NOTE_NAMES: Tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)

# Standardized Krumhansl-Schmuckler (1990) major and minor pitch-class profiles.
_RAW_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_RAW_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
KS_MAJOR = (_RAW_KS_MAJOR - _RAW_KS_MAJOR.mean()) / (_RAW_KS_MAJOR.std() + 1e-8)
KS_MINOR = (_RAW_KS_MINOR - _RAW_KS_MINOR.mean()) / (_RAW_KS_MINOR.std() + 1e-8)

TEMPO_BUCKETS: Tuple[str, ...] = (
    "very slow adagio",
    "gentle ballad pace",
    "moderate steady tempo",
    "upbeat rhythmic",
    "fast virtuosic",
)


@dataclass
class NoteEvent:
    """A single sung note event in concert MIDI pitch and seconds."""

    pitch: int
    onset: float
    offset: float
    velocity: int = 100

    @property
    def duration(self) -> float:
        return max(0.0, float(self.offset) - float(self.onset))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pitch": int(self.pitch),
            "onset": round(float(self.onset), 4),
            "offset": round(float(self.offset), 4),
            "velocity": int(self.velocity),
        }


@dataclass
class MidiAnalysis:
    """Structured musical & Stimmfach analysis extracted from vocal MIDI notes."""

    stimmfach: str
    gender: str
    p05: int
    p10: int
    p50: int
    p90: int
    p95: int
    min_pitch: int
    max_pitch: int
    range_str: str
    median_note: str
    range_semitones: int
    full_span_semitones: int
    key: str
    mode: str
    keyscale: str
    key_confidence: float
    bpm: int
    tempo_bucket: str
    notes_per_second: float
    note_count: int
    voiced_duration_s: float
    total_span_s: float
    voiced_fraction: float
    mean_note_duration_s: float
    pitch_std_semitones: float
    mean_interval_semitones: float
    tempo_source: str = "ioi"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def midi_to_hz(midi: float) -> float:
    """Convert MIDI note number (A4 = 69) to frequency in Hz."""
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def hz_to_midi(freq_hz: float) -> float:
    """Convert positive frequency in Hz to continuous MIDI pitch."""
    if freq_hz <= 0.0:
        raise ValueError(f"Frequency must be positive, got {freq_hz}")
    return 69.0 + 12.0 * math.log2(float(freq_hz) / 440.0)


def midi_to_name(midi: Union[int, float]) -> str:
    """Convert MIDI note number to scientific pitch notation (C4 = 60)."""
    m = int(round(float(midi)))
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def name_to_midi(name: str) -> int:
    """Parse scientific pitch notation (e.g. ``'G3'``, ``'C#5'``, ``'Bb4'``) into MIDI."""
    s = name.strip()
    if len(s) < 2:
        raise ValueError(f"Invalid pitch name: {name!r}")
    letter = s[0].upper()
    flat_map = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}
    if len(s) >= 3 and s[1] in ("#", "b", "B"):
        pc_str = letter + ("#" if s[1] == "#" else "B")
        pc_str = flat_map.get(pc_str, pc_str)
        octave = int(s[2:])
    else:
        pc_str = letter
        octave = int(s[1:])
    if pc_str not in NOTE_NAMES:
        raise ValueError(f"Unknown pitch class in {name!r}")
    return (octave + 1) * 12 + NOTE_NAMES.index(pc_str)


# ---------------------------------------------------------------------------
# ROSVOT .notes.json & pure-Python Standard MIDI File (.mid / .midi) parsers
# ---------------------------------------------------------------------------

def _normalize_note_dict(raw: Dict[str, Any]) -> Optional[NoteEvent]:
    pitch_val = raw.get("pitch", raw.get("midi", raw.get("note")))
    onset_val = raw.get("onset", raw.get("start", raw.get("start_s")))
    offset_val = raw.get("offset", raw.get("end", raw.get("end_s")))
    if pitch_val is None or onset_val is None or offset_val is None:
        return None
    if isinstance(pitch_val, str):
        pitch_i = name_to_midi(pitch_val)
    else:
        pitch_i = int(round(float(pitch_val)))
    onset_f = float(onset_val)
    offset_f = float(offset_val)
    if not (math.isfinite(onset_f) and math.isfinite(offset_f)):
        return None
    if offset_f <= onset_f:
        return None
    vel = int(round(float(raw.get("velocity", 100))))
    return NoteEvent(pitch=pitch_i, onset=onset_f, offset=offset_f, velocity=max(1, min(127, vel)))


def parse_notes_json(source: Union[str, Path, bytes, Dict[str, Any], Sequence[Dict[str, Any]]]) -> List[NoteEvent]:
    """Parse ROSVOT ``.notes.json`` (file path, JSON bytes, dict, or list of note dicts)."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        data = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(source, (bytes, bytearray)):
        data = json.loads(source.decode("utf-8"))
    else:
        data = source

    if isinstance(data, dict):
        raw_notes = data.get("notes") or data.get("note_events") or []
    elif isinstance(data, (list, tuple)):
        raw_notes = data
    else:
        raise ValueError(f"Unsupported notes JSON structure: {type(data).__name__}")

    events: List[NoteEvent] = []
    for item in raw_notes:
        if isinstance(item, NoteEvent):
            events.append(item)
        elif isinstance(item, dict):
            ev = _normalize_note_dict(item)
            if ev is not None:
                events.append(ev)
    events.sort(key=lambda n: (n.onset, n.offset, n.pitch))
    return events


def _read_vlq(buf: bytes, pos: int) -> Tuple[int, int]:
    """Read a MIDI variable-length quantity starting at ``pos``."""
    val = 0
    for _ in range(4):
        if pos >= len(buf):
            raise ValueError("Unexpected EOF while reading MIDI VLQ")
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos
    raise ValueError("MIDI VLQ exceeded 4 bytes")


def _encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as a MIDI variable-length quantity."""
    if value < 0:
        raise ValueError("VLQ value must be non-negative")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.reverse()
    return bytes(out)


def parse_midi_bytes(
    data: bytes,
    *,
    include_percussion: bool = False,
    track_index: Optional[int] = None,
) -> Tuple[List[NoteEvent], Optional[float]]:
    """Pure-Python Standard MIDI File (SMF Type 0/1) parser.

    Returns ``(note_events, explicit_tempo_bpm)`` where ``explicit_tempo_bpm`` is
    the duration-weighted median tempo from ``Set Tempo`` meta-events (or ``None``
    if the MIDI file contains no tempo meta-events).
    """
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("Invalid MIDI file: missing MThd header")
    hdr_len = struct.unpack(">I", data[4:8])[0]
    if hdr_len < 6 or 8 + hdr_len > len(data):
        raise ValueError("Invalid MIDI header length")
    _fmt, n_tracks, division = struct.unpack(">HHH", data[8:14])
    is_smpte = bool(division & 0x8000)
    if is_smpte:
        fps_raw = (division >> 8) & 0xFF
        fps = float(256 - fps_raw) if fps_raw >= 128 else float(fps_raw)
        if fps == 29.0:
            fps = 29.97
        ticks_per_second = fps * float(division & 0xFF)
        tpqn = 480
    else:
        tpqn = max(1, int(division))
        ticks_per_second = 0.0

    pos = 8 + hdr_len
    tempo_events: List[Tuple[int, int]] = []  # (abs_tick, us_per_qn)
    raw_notes: List[Tuple[int, int, int, int, int]] = []  # (track, start_tick, end_tick, pitch, vel)

    for trk_idx in range(n_tracks):
        if pos + 8 > len(data):
            break
        chunk_id = data[pos : pos + 4]
        chunk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        pos += 8
        trk_end = min(len(data), pos + chunk_len)
        if chunk_id != b"MTrk":
            pos = trk_end
            continue

        abs_tick = 0
        running_status = 0
        active: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

        while pos < trk_end:
            delta, pos = _read_vlq(data, pos)
            abs_tick += delta
            if pos >= trk_end:
                break
            b = data[pos]
            if b & 0x80:
                status = b
                pos += 1
                if status < 0xF0:
                    running_status = status
                elif status in (0xF0, 0xF7, 0xFF):
                    running_status = 0
            else:
                if running_status == 0:
                    raise ValueError(f"MIDI running status missing at byte {pos}")
                status = running_status

            if status == 0xFF:
                if pos >= trk_end:
                    break
                meta_type = data[pos]
                pos += 1
                meta_len, pos = _read_vlq(data, pos)
                meta_data = data[pos : min(trk_end, pos + meta_len)]
                pos += meta_len
                if meta_type == 0x51 and len(meta_data) == 3:
                    us_per_qn = (meta_data[0] << 16) | (meta_data[1] << 8) | meta_data[2]
                    if us_per_qn > 0:
                        tempo_events.append((abs_tick, us_per_qn))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                sysex_len, pos = _read_vlq(data, pos)
                pos += sysex_len
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                if msg_type in (0xC0, 0xD0):
                    pos += 1
                elif msg_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if pos + 2 > trk_end:
                        break
                    d1, d2 = data[pos], data[pos + 1]
                    pos += 2
                    keep_track = track_index is None or trk_idx == track_index
                    keep_ch = include_percussion or ch != 9
                    if not (keep_track and keep_ch):
                        continue
                    if msg_type == 0x90 and d2 > 0:
                        active.setdefault((ch, d1), []).append((abs_tick, d2))
                    elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                        stack = active.get((ch, d1))
                        if stack:
                            start_t, vel = stack.pop(0)
                            if abs_tick > start_t:
                                raw_notes.append((trk_idx, start_t, abs_tick, d1, vel))
                else:
                    # Unknown system common message; stop track cleanly
                    break

        # Close any dangling notes at end of track
        for (_ch, pitch), stack in active.items():
            for start_t, vel in stack:
                if abs_tick > start_t:
                    raw_notes.append((trk_idx, start_t, abs_tick, pitch, vel))
        pos = trk_end

    # Build tempo map (ticks -> seconds)
    tempo_events.sort(key=lambda x: x[0])
    explicit_bpm: Optional[float] = None
    if tempo_events and not is_smpte:
        bpms = [60_000_000.0 / float(us) for _, us in tempo_events]
        explicit_bpm = float(np.median(bpms))

    # Deduplicate same-tick tempo changes (last one wins per SMF spec)
    dedup_tempos: List[Tuple[int, int]] = []
    for t_tick, us in tempo_events:
        if dedup_tempos and dedup_tempos[-1][0] == t_tick:
            dedup_tempos[-1] = (t_tick, us)
        else:
            dedup_tempos.append((t_tick, us))
    if not dedup_tempos or dedup_tempos[0][0] > 0:
        dedup_tempos.insert(0, (0, 500_000))  # 120 BPM default

    # Precompute cumulative seconds at each tempo breakpoint
    seg_ticks: List[int] = []
    seg_secs: List[float] = []
    seg_sec_per_tick: List[float] = []
    cum_s = 0.0
    for i, (t_tick, us) in enumerate(dedup_tempos):
        if i > 0:
            prev_t = dedup_tempos[i - 1][0]
            cum_s += (t_tick - prev_t) * seg_sec_per_tick[-1]
        seg_ticks.append(t_tick)
        seg_secs.append(cum_s)
        seg_sec_per_tick.append((us / 1_000_000.0) / float(tpqn))

    def tick_to_sec(tick: int) -> float:
        if is_smpte:
            return float(tick) / max(1.0, ticks_per_second)
        # Binary search rightmost tempo segment <= tick
        lo, hi = 0, len(seg_ticks) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if seg_ticks[mid] <= tick:
                lo = mid
            else:
                hi = mid - 1
        return seg_secs[lo] + (tick - seg_ticks[lo]) * seg_sec_per_tick[lo]

    events = [
        NoteEvent(
            pitch=int(p),
            onset=round(tick_to_sec(st), 5),
            offset=round(tick_to_sec(en), 5),
            velocity=int(vel),
        )
        for (_trk, st, en, p, vel) in raw_notes
        if en > st
    ]
    events.sort(key=lambda n: (n.onset, n.offset, n.pitch))
    return events, explicit_bpm


def parse_midi_file(
    path: Union[str, Path],
    *,
    include_percussion: bool = False,
    track_index: Optional[int] = None,
) -> Tuple[List[NoteEvent], Optional[float]]:
    """Parse a standard ``.mid`` / ``.midi`` file into ``(NoteEvent list, explicit_bpm)``."""
    return parse_midi_bytes(
        Path(path).read_bytes(),
        include_percussion=include_percussion,
        track_index=track_index,
    )


def write_midi_notes(
    notes: Sequence[Union[NoteEvent, Dict[str, Any]]],
    out_path: Union[str, Path],
    *,
    bpm: float = 120.0,
    tpqn: int = 480,
) -> Path:
    """Write note events to a clean SMF Type 0 ``.mid`` file (pure Python, zero dependencies)."""
    parsed: List[NoteEvent] = []
    for n in notes:
        if isinstance(n, NoteEvent):
            parsed.append(n)
        else:
            ev = _normalize_note_dict(n)
            if ev is not None:
                parsed.append(ev)

    us_per_qn = int(round(60_000_000.0 / max(20.0, float(bpm))))
    sec_per_tick = (us_per_qn / 1_000_000.0) / float(tpqn)

    # Collect (tick, priority, message_bytes); Note Off before Note On at same tick
    midi_msgs: List[Tuple[int, int, bytes]] = [
        (0, 0, bytes([0xFF, 0x51, 0x03, (us_per_qn >> 16) & 0xFF, (us_per_qn >> 8) & 0xFF, us_per_qn & 0xFF]))
    ]
    for ev in parsed:
        t0 = max(0, int(round(ev.onset / sec_per_tick)))
        t1 = max(t0 + 1, int(round(ev.offset / sec_per_tick)))
        p = max(0, min(127, int(ev.pitch)))
        v = max(1, min(127, int(ev.velocity)))
        midi_msgs.append((t0, 2, bytes([0x90, p, v])))
        midi_msgs.append((t1, 1, bytes([0x80, p, 0])))

    midi_msgs.sort(key=lambda x: (x[0], x[1]))
    trk_buf = bytearray()
    prev_tick = 0
    for tick, _prio, msg in midi_msgs:
        trk_buf.extend(_encode_vlq(tick - prev_tick))
        trk_buf.extend(msg)
        prev_tick = tick
    trk_buf.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpqn)
    track = b"MTrk" + struct.pack(">I", len(trk_buf)) + bytes(trk_buf)
    p_out = Path(out_path)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_bytes(header + track)
    return p_out


def load_notes(path: Union[str, Path]) -> Tuple[List[NoteEvent], Optional[float]]:
    """Auto-detect and load either ROSVOT ``.notes.json`` / ``.json`` or ``.mid`` / ``.midi``."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".mid", ".midi"):
        return parse_midi_file(p)
    return parse_notes_json(p), None


# ---------------------------------------------------------------------------
# Stimmfach, Key/Mode & Tempo Bucket classifiers
# ---------------------------------------------------------------------------

def classify_stimmfach(
    p10: int,
    p50: int,
    p90: int,
    gender: str = "female",
    *,
    notes_per_second: float = 2.5,
) -> str:
    """Classify classical / singing **Stimmfach** from gender and MIDI pitch percentiles.

    Standard concert MIDI reference: ``C3=48, G3=55, C4=60, G4=67, A4=69, C5=72, E5=76, A5=81, C6=84``.

    Supported Stimmfach classes:
    - Female: ``coloratura soprano``, ``lyric soprano``, ``dramatic soprano``,
      ``mezzo-soprano``, ``contralto``, ``alto``.
    - Male: ``countertenor``, ``lyric tenor``, ``dramatic tenor``,
      ``baritone``, ``bass-baritone``, ``bass``.
    - Androgynous / unknown: register-based vocal range label.
    """
    g = (gender or "unknown").strip().lower()
    if g in ("f", "woman", "feminine", "female"):
        if p90 >= 81 or (p90 >= 79 and p50 >= 72 and notes_per_second >= 3.0):
            return "coloratura soprano"
        if p90 >= 75 or p50 >= 69:
            if p10 <= 59 and p50 <= 67:
                return "dramatic soprano"
            return "lyric soprano"
        if p90 >= 68 or p50 >= 63:
            return "mezzo-soprano"
        if p50 <= 59 and p10 <= 54:
            return "contralto"
        return "alto"

    if g in ("m", "man", "masculine", "male"):
        if p90 >= 74 or (p50 >= 67 and p10 >= 58):
            return "countertenor"
        if p90 >= 67 or p50 >= 61:
            if p10 <= 50 and p50 <= 60:
                return "dramatic tenor"
            return "lyric tenor"
        if p90 >= 59 or p50 >= 53:
            if p10 <= 46 and p50 <= 54:
                return "bass-baritone"
            return "baritone"
        if p50 <= 48 or p10 <= 41:
            return "bass"
        return "bass-baritone"

    # Gender-neutral / unknown fallback
    if p90 >= 76 or p50 >= 70:
        return "high soprano-range voice"
    if p90 >= 68 or p50 >= 62:
        return "mid-high singing voice"
    if p90 >= 59 or p50 >= 53:
        return "mid-low singing voice"
    return "deep bass-range voice"


def estimate_key_krumhansl_schmuckler(
    pitches: Sequence[float],
    durations: Sequence[float],
) -> Tuple[str, str, str, float]:
    """Estimate musical key and mode (major/minor) via Krumhansl-Schmuckler profiles.

    Returns ``(tonic, mode, keyscale, correlation)`` e.g. ``('G', 'major', 'G major', 0.84)``.
    """
    if len(pitches) == 0:
        return "C", "major", "C major", 0.0
    pc_hist = np.zeros(12, dtype=np.float64)
    for p, d in zip(pitches, durations):
        pc_hist[int(round(float(p))) % 12] += max(0.01, float(d))
    std = float(pc_hist.std())
    if std < 1e-8:
        tonic = NOTE_NAMES[int(round(float(pitches[0]))) % 12]
        return tonic, "major", f"{tonic} major", 0.0
    pc_norm = (pc_hist - pc_hist.mean()) / std

    best_corr = -2.0
    best_tonic = "C"
    best_mode = "major"
    for r in range(12):
        rot = np.roll(pc_norm, -r)
        c_maj = float(np.dot(rot, KS_MAJOR)) / 12.0
        c_min = float(np.dot(rot, KS_MINOR)) / 12.0
        if c_maj > best_corr:
            best_corr, best_tonic, best_mode = c_maj, NOTE_NAMES[r], "major"
        if c_min > best_corr:
            best_corr, best_tonic, best_mode = c_min, NOTE_NAMES[r], "minor"
    return best_tonic, best_mode, f"{best_tonic} {best_mode}", round(best_corr, 3)


def classify_tempo_bucket(bpm: float, notes_per_second: float) -> str:
    """Map BPM and vocal note density (notes/sec) to a canonical singing tempo bucket.

    Returns one of:
    - ``"very slow adagio"``
    - ``"gentle ballad pace"``
    - ``"moderate steady tempo"``
    - ``"upbeat rhythmic"``
    - ``"fast virtuosic"``
    """
    bpm_f = float(bpm)
    nps_f = float(notes_per_second)

    # Virtuosic melisma or rapid vocal runs override slow nominal pulse
    if nps_f >= 4.8 or (bpm_f >= 142.0 and nps_f >= 3.2):
        return "fast virtuosic"
    if nps_f <= 1.25 and bpm_f <= 74.0:
        return "very slow adagio"

    # Weighted blend of normalized pulse and lyrical articulation pace
    bpm_score = (bpm_f - 60.0) / 85.0          # ~0.0 at 60 BPM -> 1.0 at 145 BPM
    nps_score = (nps_f - 0.8) / 4.0            # ~0.0 at 0.8 NPS -> 1.0 at 4.8 NPS
    pace = 0.45 * bpm_score + 0.55 * nps_score

    if pace < 0.14:
        return "very slow adagio"
    if pace < 0.34:
        return "gentle ballad pace"
    if pace < 0.58:
        return "moderate steady tempo"
    if pace < 0.82:
        return "upbeat rhythmic"
    return "fast virtuosic"


def analyze_midi_notes(
    notes: Sequence[Union[NoteEvent, Dict[str, Any]]],
    *,
    gender: str = "female",
    explicit_bpm: Optional[float] = None,
    min_midi: int = 28,
    max_midi: int = 96,
) -> MidiAnalysis:
    """Compute complete vocal Stimmfach, pitch range, key/mode, BPM, and tempo bucket."""
    parsed: List[NoteEvent] = []
    for n in notes:
        if isinstance(n, NoteEvent):
            ev = n
        elif isinstance(n, dict):
            ev = _normalize_note_dict(n)
        else:
            ev = None
        if ev is not None and min_midi <= ev.pitch <= max_midi and ev.duration >= 0.02:
            parsed.append(ev)

    g_norm = (gender or "unknown").strip().lower()
    if g_norm in ("f", "woman", "feminine"):
        g_norm = "female"
    elif g_norm in ("m", "man", "masculine"):
        g_norm = "male"

    if not parsed:
        default_fach = "mezzo-soprano" if g_norm == "female" else ("baritone" if g_norm == "male" else "mid-range singing voice")
        return MidiAnalysis(
            stimmfach=default_fach,
            gender=g_norm,
            p05=60, p10=60, p50=64, p90=69, p95=69,
            min_pitch=60, max_pitch=69,
            range_str="C4-A4", median_note="E4",
            range_semitones=9, full_span_semitones=9,
            key="C", mode="major", keyscale="C major", key_confidence=0.0,
            bpm=int(round(explicit_bpm)) if explicit_bpm else 100,
            tempo_bucket="moderate steady tempo",
            notes_per_second=0.0, note_count=0,
            voiced_duration_s=0.0, total_span_s=0.0, voiced_fraction=0.0,
            mean_note_duration_s=0.0, pitch_std_semitones=0.0,
            mean_interval_semitones=0.0,
            tempo_source="explicit_midi" if explicit_bpm else "default",
        )

    parsed.sort(key=lambda e: (e.onset, e.offset, e.pitch))
    pitches = np.array([float(e.pitch) for e in parsed], dtype=np.float64)
    durs = np.array([max(0.03, e.duration) for e in parsed], dtype=np.float64)
    onsets = np.array([e.onset for e in parsed], dtype=np.float64)
    offsets = np.array([e.offset for e in parsed], dtype=np.float64)

    p05 = int(round(float(np.percentile(pitches, 5))))
    p10 = int(round(float(np.percentile(pitches, 10))))
    p50 = int(round(float(np.percentile(pitches, 50))))
    p90 = int(round(float(np.percentile(pitches, 90))))
    p95 = int(round(float(np.percentile(pitches, 95))))
    min_p = int(np.min(pitches))
    max_p = int(np.max(pitches))
    range_str = f"{midi_to_name(p10)}-{midi_to_name(p90)}"
    median_note = midi_to_name(p50)

    total_span = max(0.5, float(np.max(offsets) - np.min(onsets)))
    # Merge overlapping intervals for accurate voiced duration
    merged_voiced = 0.0
    cur_s, cur_e = parsed[0].onset, parsed[0].offset
    for ev in parsed[1:]:
        if ev.onset <= cur_e:
            cur_e = max(cur_e, ev.offset)
        else:
            merged_voiced += cur_e - cur_s
            cur_s, cur_e = ev.onset, ev.offset
    merged_voiced += cur_e - cur_s
    voiced_frac = float(np.clip(merged_voiced / total_span, 0.0, 1.0))
    nps = float(len(parsed)) / total_span

    stimmfach = classify_stimmfach(p10, p50, p90, gender=g_norm, notes_per_second=nps)
    tonic, mode, keyscale, key_conf = estimate_key_krumhansl_schmuckler(pitches, durs)

    # Estimate BPM: prefer explicit MIDI tempo meta-event when authored; else IOI estimation
    if explicit_bpm is not None and 35.0 <= float(explicit_bpm) <= 220.0:
        bpm_i = int(round(float(explicit_bpm)))
        tempo_source = "explicit_midi"
    else:
        iois = np.diff(onsets)
        iois = iois[(iois >= 0.12) & (iois <= 1.80)]
        if len(iois) >= 3:
            med_ioi = float(np.median(iois))
            bpm = 60.0 / max(med_ioi, 0.12)
            while bpm < 56.0:
                bpm *= 2.0
            while bpm > 176.0:
                bpm *= 0.5
            bpm_i = int(round(bpm))
            tempo_source = "ioi"
        else:
            bpm_i = 100
            tempo_source = "default"

    tempo_bucket = classify_tempo_bucket(bpm_i, nps)
    intervals = np.abs(np.diff(pitches)) if len(pitches) >= 2 else np.array([0.0])

    return MidiAnalysis(
        stimmfach=stimmfach,
        gender=g_norm,
        p05=p05,
        p10=p10,
        p50=p50,
        p90=p90,
        p95=p95,
        min_pitch=min_p,
        max_pitch=max_p,
        range_str=range_str,
        median_note=median_note,
        range_semitones=max(0, p90 - p10),
        full_span_semitones=max(0, max_p - min_p),
        key=tonic,
        mode=mode,
        keyscale=keyscale,
        key_confidence=key_conf,
        bpm=bpm_i,
        tempo_bucket=tempo_bucket,
        notes_per_second=round(nps, 2),
        note_count=len(parsed),
        voiced_duration_s=round(merged_voiced, 3),
        total_span_s=round(total_span, 3),
        voiced_fraction=round(voiced_frac, 3),
        mean_note_duration_s=round(float(np.mean(durs)), 3),
        pitch_std_semitones=round(float(np.std(pitches)), 2),
        mean_interval_semitones=round(float(np.mean(intervals)), 2),
        tempo_source=tempo_source,
    )


def analyze_midi_file(
    path: Union[str, Path],
    *,
    gender: str = "female",
) -> MidiAnalysis:
    """Convenience helper: load ``.notes.json`` or ``.mid``/``.midi`` and analyze it."""
    notes, explicit_bpm = load_notes(path)
    return analyze_midi_notes(notes, gender=gender, explicit_bpm=explicit_bpm)
