"""Metadata normalization & exact 497-subgenre aesthetics reward slug mapping.

Integrates existing corpus metadata (Genre, Style, Mood, Language — e.g. Opera,
Lullaby, Broadway Musical, Pop, Rock, Symphonic Metal, Jazz, Folk, Hip-Hop/Rap,
A Cappella, Gospel, Soul/R&B, Classical Lied, Chanson, Neue Deutsche Welle, J-Pop)
and maps singing styles to verified class-conditional aesthetic reward slugs from
``laion/clap2m-497-subgenre-aesthetics`` for downstream DPO / RLHF / filtering.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

_DATA_DIR = Path(__file__).resolve().parent / "data"
BUNDLED_LABEL_MAP_PATH = _DATA_DIR / "label_map_497.json"

AESTHETICS_497_REPO = "laion/clap2m-497-subgenre-aesthetics"

LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "nl": "Dutch",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Mandarin Chinese",
    "sv": "Swedish",
    "no": "Norwegian",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "ru": "Russian",
    "tr": "Turkish",
    "ar": "Arabic",
    "hi": "Hindi",
    "la": "Latin",
}

LANGUAGE_FALLBACK_SLUGS: Dict[str, str] = {
    "de": "german_pop",
    "fr": "chanson",
    "nl": "nederpop",
    "es": "latin_pop",
    "it": "italian_singer_songwriter",
    "ja": "j_pop",
    "ko": "k_pop",
    "zh": "mandopop",
    "sv": "swedish_pop",
    "no": "norwegian_pop",
    "fi": "finnish_pop",
}

# Curated singing-voice genre/style mappings -> verified 497 subgenre slugs & DPO weights.
# Every single slug referenced below is validated against bundled label_map_497.json.
CURATED_SINGING_GENRE_MAP: Dict[str, Tuple[str, Dict[str, float]]] = {
    # Classical, Opera & Vocal Art Song
    "opera": ("opera", {"opera": 0.75, "classical": 0.25}),
    "operatic": ("opera", {"opera": 0.75, "classical": 0.25}),
    "operatic aria": ("opera", {"opera": 0.80, "classical": 0.20}),
    "aria": ("opera", {"opera": 0.80, "classical": 0.20}),
    "bel canto": ("opera", {"opera": 0.80, "classical": 0.20}),
    "classical lied": ("classical", {"classical": 0.65, "opera": 0.35}),
    "lied": ("classical", {"classical": 0.65, "opera": 0.35}),
    "kunstlied": ("classical", {"classical": 0.65, "opera": 0.35}),
    "art song": ("classical", {"classical": 0.65, "opera": 0.35}),
    "classical": ("classical", {"classical": 0.75, "opera": 0.25}),
    "classical vocal": ("classical", {"classical": 0.65, "opera": 0.35}),
    "choral": ("classical", {"classical": 0.65, "opera": 0.20, "gospel": 0.15}),
    "sacred": ("classical", {"classical": 0.60, "gospel": 0.40}),
    # Lullaby & Children's / Intimate Acoustic
    "lullaby": ("children_s_music", {"children_s_music": 0.50, "acoustic": 0.30, "soft_pop": 0.20}),
    "wiegenlied": ("children_s_music", {"children_s_music": 0.50, "folk": 0.30, "acoustic": 0.20}),
    "berceuse": ("children_s_music", {"children_s_music": 0.50, "chanson": 0.25, "acoustic": 0.25}),
    "cradle song": ("children_s_music", {"children_s_music": 0.55, "acoustic": 0.45}),
    "children": ("children_s_music", {"children_s_music": 1.0}),
    "nursery rhyme": ("children_s_music", {"children_s_music": 1.0}),
    # Musical Theatre / Broadway / Cabaret
    "broadway": ("musicals", {"musicals": 0.60, "show_tunes": 0.40}),
    "broadway musical": ("musicals", {"musicals": 0.60, "show_tunes": 0.40}),
    "musical": ("musicals", {"musicals": 0.65, "show_tunes": 0.35}),
    "musical theater": ("musicals", {"musicals": 0.60, "show_tunes": 0.40}),
    "musical theatre": ("musicals", {"musicals": 0.60, "show_tunes": 0.40}),
    "show tune": ("show_tunes", {"show_tunes": 0.65, "musicals": 0.35}),
    "show tunes": ("show_tunes", {"show_tunes": 0.65, "musicals": 0.35}),
    "cabaret": ("show_tunes", {"show_tunes": 0.50, "chanson": 0.30, "vocal_jazz": 0.20}),
    # A Cappella
    "a cappella": ("doo_wop", {"doo_wop": 0.45, "acoustic": 0.35, "singer_songwriter": 0.20}),
    "acappella": ("doo_wop", {"doo_wop": 0.45, "acoustic": 0.35, "singer_songwriter": 0.20}),
    "barbershop": ("doo_wop", {"doo_wop": 0.70, "traditional_pop": 0.30}),
    # European Pop / Chanson / NDW / Schlager / Nederpop
    "chanson": ("chanson", {"chanson": 0.70, "variete_francaise": 0.30}),
    "french chanson": ("chanson", {"chanson": 0.70, "variete_francaise": 0.30}),
    "chanson francaise": ("chanson", {"chanson": 0.70, "variete_francaise": 0.30}),
    "variete francaise": ("variete_francaise", {"variete_francaise": 0.65, "chanson": 0.35}),
    "ndw": ("neue_deutsche_welle", {"neue_deutsche_welle": 0.75, "german_pop": 0.25}),
    "neue deutsche welle": ("neue_deutsche_welle", {"neue_deutsche_welle": 0.75, "german_pop": 0.25}),
    "schlager": ("schlager", {"schlager": 0.75, "german_pop": 0.25}),
    "german pop": ("german_pop", {"german_pop": 0.75, "pop": 0.25}),
    "nederpop": ("nederpop", {"nederpop": 0.75, "pop": 0.25}),
    "dutch pop": ("nederpop", {"nederpop": 0.75, "pop": 0.25}),
    "french pop": ("french_pop", {"french_pop": 0.70, "chanson": 0.30}),
    # Pop & Singer-Songwriter
    "pop": ("pop", {"pop": 0.75, "contemporary_pop_rock": 0.25}),
    "pop ballad": ("soft_pop", {"soft_pop": 0.50, "piano_pop": 0.30, "pop": 0.20}),
    "ballad": ("soft_pop", {"soft_pop": 0.45, "piano_pop": 0.30, "singer_songwriter": 0.25}),
    "power ballad": ("soft_rock", {"soft_rock": 0.45, "arena_rock": 0.30, "pop_rock": 0.25}),
    "synthpop": ("synthpop", {"synthpop": 0.70, "electropop": 0.30}),
    "synth pop": ("synthpop", {"synthpop": 0.70, "electropop": 0.30}),
    "dance pop": ("dance_pop", {"dance_pop": 0.75, "pop": 0.25}),
    "indie pop": ("indie_pop", {"indie_pop": 0.70, "bedroom_pop": 0.30}),
    "dream pop": ("dream_pop", {"dream_pop": 0.75, "ambient_pop": 0.25}),
    "acoustic pop": ("acoustic_pop", {"acoustic_pop": 0.65, "singer_songwriter": 0.35}),
    "singer songwriter": ("singer_songwriter", {"singer_songwriter": 0.70, "acoustic": 0.30}),
    "singer-songwriter": ("singer_songwriter", {"singer_songwriter": 0.70, "acoustic": 0.30}),
    # Rock & Metal
    "rock": ("rock", {"rock": 0.70, "classic_rock": 0.30}),
    "indie rock": ("indie_rock", {"indie_rock": 0.70, "alternative_rock": 0.30}),
    "alternative rock": ("alternative_rock", {"alternative_rock": 0.75, "rock": 0.25}),
    "hard rock": ("hard_rock", {"hard_rock": 0.75, "classic_rock": 0.25}),
    "punk": ("punk_rock", {"punk_rock": 0.70, "punk": 0.30}),
    "rock opera": ("rock_opera", {"rock_opera": 0.65, "symphonic_rock": 0.20, "opera": 0.15}),
    "symphonic metal": ("symphonic_metal", {"symphonic_metal": 0.65, "heavy_metal": 0.20, "opera": 0.15}),
    "gothic metal": ("gothic_metal", {"gothic_metal": 0.65, "symphonic_metal": 0.35}),
    "power metal": ("power_metal", {"power_metal": 0.70, "heavy_metal": 0.30}),
    "heavy metal": ("heavy_metal", {"heavy_metal": 0.75, "metal": 0.25}),
    "metal": ("metal", {"metal": 0.60, "heavy_metal": 0.40}),
    # Jazz & Blues
    "jazz": ("vocal_jazz", {"vocal_jazz": 0.65, "jazz": 0.35}),
    "vocal jazz": ("vocal_jazz", {"vocal_jazz": 0.75, "jazz": 0.25}),
    "jazz ballad": ("vocal_jazz", {"vocal_jazz": 0.60, "smooth_jazz": 0.40}),
    "jazz standard": ("vocal_jazz", {"vocal_jazz": 0.60, "adult_standards": 0.40}),
    "swing": ("swing", {"swing": 0.65, "big_band": 0.35}),
    "bossa nova": ("bossa_nova", {"bossa_nova": 0.75, "vocal_jazz": 0.25}),
    "blues": ("blues", {"blues": 0.70, "classic_blues": 0.30}),
    # Folk & Country
    "folk": ("folk", {"folk": 0.65, "contemporary_folk": 0.35}),
    "traditional folk": ("folk", {"folk": 0.75, "acoustic": 0.25}),
    "volkslied": ("folk", {"folk": 0.80, "acoustic": 0.20}),
    "indie folk": ("indie_folk", {"indie_folk": 0.70, "folk": 0.30}),
    "celtic": ("celtic", {"celtic": 0.75, "folk": 0.25}),
    "celtic folk": ("celtic", {"celtic": 0.70, "folk": 0.30}),
    "country": ("country", {"country": 0.70, "americana": 0.30}),
    "americana": ("americana", {"americana": 0.70, "folk": 0.30}),
    "bluegrass": ("bluegrass", {"bluegrass": 0.75, "country": 0.25}),
    # Gospel, Soul & R&B
    "gospel": ("gospel", {"gospel": 0.75, "gospel_r_and_b": 0.25}),
    "worship": ("worship", {"worship": 0.70, "gospel": 0.30}),
    "soul": ("soul", {"soul": 0.70, "neo_soul": 0.30}),
    "neo soul": ("neo_soul", {"neo_soul": 0.75, "soul": 0.25}),
    "neo-soul": ("neo_soul", {"neo_soul": 0.75, "soul": 0.25}),
    "r&b": ("r_and_b", {"r_and_b": 0.65, "contemporary_r_and_b": 0.35}),
    "rnb": ("r_and_b", {"r_and_b": 0.65, "contemporary_r_and_b": 0.35}),
    "soul/r&b": ("soul", {"soul": 0.55, "r_and_b": 0.45}),
    "r&b/soul": ("r_and_b", {"r_and_b": 0.55, "soul": 0.45}),
    "motown": ("motown", {"motown": 0.75, "soul": 0.25}),
    "funk": ("funk", {"funk": 0.75, "soul": 0.25}),
    # Hip-Hop & Rap
    "hip hop": ("hip_hop", {"hip_hop": 0.70, "rap": 0.30}),
    "hip-hop": ("hip_hop", {"hip_hop": 0.70, "rap": 0.30}),
    "hip-hop/rap": ("hip_hop", {"hip_hop": 0.60, "rap": 0.40}),
    "hip hop/rap": ("hip_hop", {"hip_hop": 0.60, "rap": 0.40}),
    "rap": ("rap", {"rap": 0.70, "hip_hop": 0.30}),
    "melodic rap": ("melodic_rap", {"melodic_rap": 0.75, "hip_hop": 0.25}),
    "trap": ("trap", {"trap": 0.75, "hip_hop": 0.25}),
    "spoken word": ("spoken_word", {"spoken_word": 1.0}),
    # Asian & Latin Styles
    "j-pop": ("j_pop", {"j_pop": 0.75, "pop": 0.25}),
    "jpop": ("j_pop", {"j_pop": 0.75, "pop": 0.25}),
    "j-rock": ("j_rock", {"j_rock": 0.75, "rock": 0.25}),
    "anime": ("anime", {"anime": 0.70, "j_pop": 0.30}),
    "k-pop": ("k_pop", {"k_pop": 0.75, "pop": 0.25}),
    "kpop": ("k_pop", {"k_pop": 0.75, "pop": 0.25}),
    "k-ballad": ("k_ballad", {"k_ballad": 0.75, "soft_pop": 0.25}),
    "c-pop": ("c_pop", {"c_pop": 0.65, "mandopop": 0.35}),
    "mandopop": ("mandopop", {"mandopop": 0.75, "c_pop": 0.25}),
    "latin": ("latin", {"latin": 0.65, "latin_pop": 0.35}),
    "latin pop": ("latin_pop", {"latin_pop": 0.75, "latin": 0.25}),
    "reggaeton": ("reggaeton", {"reggaeton": 0.80, "latin": 0.20}),
    "bachata": ("bachata", {"bachata": 0.75, "latin": 0.25}),
    "flamenco": ("latin", {"latin": 0.55, "acoustic": 0.45}),
    "reggae": ("reggae", {"reggae": 0.75, "roots_reggae": 0.25}),
    # Holiday & Electronic
    "christmas": ("christmas_music", {"christmas_music": 0.75, "christmas": 0.25}),
    "carol": ("christmas_music", {"christmas_music": 0.75, "classical": 0.25}),
    "electronic": ("electronic", {"electronic": 0.70, "electropop": 0.30}),
    "edm": ("edm", {"edm": 0.70, "dance_pop": 0.30}),
    "disco": ("disco", {"disco": 0.75, "dance_pop": 0.25}),
}

_NOISY_GENRE_PREFIX_RE = re.compile(
    r"^(?:solo\s+lead\s+singing\.?\s*style:\s*|solo\s+singing\.?\s*style:\s*|style:\s*|genre:\s*)",
    flags=re.IGNORECASE,
)


@dataclass
class AestheticsMapping:
    """Normalized corpus metadata paired with verified 497-subgenre aesthetic slugs."""

    primary_slug: str
    display_name: str
    reward_weights: Dict[str, float]
    matched_via: str
    confidence: float
    normalized_genre: str = ""
    normalized_styles: List[str] = field(default_factory=list)
    normalized_moods: List[str] = field(default_factory=list)
    language_code: str = ""
    language_name: str = ""
    is_a_cappella: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_497_label_map(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load the verified 497-subgenre slug table from ``laion/clap2m-497-subgenre-aesthetics``."""
    p = Path(path) if path else BUNDLED_LABEL_MAP_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    if len(data.get("slugs", [])) != 497:
        raise ValueError(f"Expected 497 slugs in {p}, found {len(data.get('slugs', []))}")
    return data


_LABEL_MAP_CACHE = load_497_label_map()
VALID_497_SLUGS: frozenset[str] = frozenset(_LABEL_MAP_CACHE["slugs"])
DISPLAY_NAMES_497: Dict[str, str] = dict(_LABEL_MAP_CACHE["display_names"])
SLUG_TO_ID_497: Dict[str, int] = {k: int(v) for k, v in _LABEL_MAP_CACHE["slug_to_id"].items()}

# Validate curated map at import time so no broken slug can ever ship.
for _alias, (_prim, _weights) in CURATED_SINGING_GENRE_MAP.items():
    if _prim not in VALID_497_SLUGS:
        raise RuntimeError(f"Curated primary slug {_prim!r} for {_alias!r} is not in 497-slug table")
    for _wslug in _weights:
        if _wslug not in VALID_497_SLUGS:
            raise RuntimeError(f"Curated weight slug {_wslug!r} for {_alias!r} is not in 497-slug table")
for _lang, _lslug in LANGUAGE_FALLBACK_SLUGS.items():
    if _lslug not in VALID_497_SLUGS:
        raise RuntimeError(f"Language fallback slug {_lslug!r} for {_lang!r} is not in 497-slug table")


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _to_slug_candidate(text: str) -> str:
    s = _strip_accents(text).lower().strip()
    s = s.replace("&", " and ")
    s = re.sub(r"['’`]", "_", s)
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def _clean_text_field(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        parts = [_clean_text_field(v) for v in value]
        return ", ".join(p for p in parts if p)
    s = str(value).strip()
    s = _NOISY_GENRE_PREFIX_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.;:/|-")
    if s.lower() in ("none", "null", "n/a", "na", "unknown", "other", "unspecified"):
        return ""
    return s


def _split_clean_tags(value: Any) -> List[str]:
    if value is None:
        return []
    raw_items = list(value) if isinstance(value, (list, tuple)) else re.split(r"[,;|]+", str(value))
    out: List[str] = []
    seen = set()
    for item in raw_items:
        c = _clean_text_field(item)
        if c and c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return out


def normalize_language(language: Optional[str]) -> Tuple[str, str]:
    """Normalize ISO-639-1 code or full English language name to ``(code, full_name)``."""
    raw = _clean_text_field(language)
    if not raw:
        return "", ""
    low = raw.lower().split("-")[0].split("_")[0]
    if low in LANGUAGE_NAMES:
        return low, LANGUAGE_NAMES[low]
    for code, full in LANGUAGE_NAMES.items():
        if low == full.lower():
            return code, full
    return low[:8], raw.title()


def map_genre_to_aesthetics(
    genre: Optional[str] = None,
    *,
    style: Optional[Union[str, Sequence[str]]] = None,
    mood: Optional[Union[str, Sequence[str]]] = None,
    language: Optional[str] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> AestheticsMapping:
    """Normalize singing metadata and map it to exact ``clap2m-497-subgenre-aesthetics`` slugs.

    Resolution priority:
    1. Exact slug match in the 497-class taxonomy (e.g. ``"Symphonic Metal"`` -> ``"symphonic_metal"``).
    2. Curated singing-domain alias table (e.g. ``"Lullaby"`` -> ``"children_s_music"``,
       ``"Broadway Musical"`` -> ``"musicals"``, ``"Classical Lied"`` -> ``"classical"``).
    3. Multi-token / phrase match inside free-text genre/style descriptors (prioritizing
       more specific singing genres over generic ``a cappella`` when combined, e.g.
       ``"a cappella gospel"`` -> ``"gospel"``).
    4. Token overlap against all 497 subgenre slugs.
    5. Language-informed pop/chanson fallback (e.g. ``fr`` -> ``chanson``, ``nl`` -> ``nederpop``),
       otherwise ``singer_songwriter``.
    """
    meta = dict(extra_metadata or {})
    genre_clean = _clean_text_field(genre if genre is not None else meta.get("genre"))
    style_list = _split_clean_tags(style if style is not None else meta.get("style"))
    mood_list = _split_clean_tags(mood if mood is not None else meta.get("mood"))
    lang_code, lang_name = normalize_language(
        language if language is not None else meta.get("language", meta.get("lang"))
    )

    combined_phrases: List[str] = []
    if genre_clean:
        combined_phrases.append(genre_clean)
        combined_phrases.extend(_split_clean_tags(genre_clean))
    combined_phrases.extend(style_list)
    full_blob = " ".join(combined_phrases)
    low_blob = _strip_accents(full_blob).lower()
    is_a_cappella = bool(re.search(r"\b(a\s*cappella|acappella|unaccompanied|solo\s+vocal)\b", low_blob))

    def _finish(primary: str, weights: Dict[str, float], via: str, conf: float) -> AestheticsMapping:
        # Normalize weights to sum to 1.0
        tot = sum(max(0.0, float(w)) for w in weights.values()) or 1.0
        norm_w = {s: round(float(w) / tot, 4) for s, w in weights.items() if s in VALID_497_SLUGS}
        if not norm_w:
            norm_w = {primary: 1.0}
        return AestheticsMapping(
            primary_slug=primary,
            display_name=DISPLAY_NAMES_497.get(primary, primary.replace("_", " ").title()),
            reward_weights=norm_w,
            matched_via=via,
            confidence=round(conf, 3),
            normalized_genre=genre_clean,
            normalized_styles=style_list,
            normalized_moods=mood_list,
            language_code=lang_code,
            language_name=lang_name,
            is_a_cappella=is_a_cappella,
        )

    # Prioritize primary genre phrases over secondary style tags, and skip generic
    # "a cappella" when a more specific musical genre co-occurs.
    genre_phrases: List[str] = []
    if genre_clean:
        genre_phrases.append(genre_clean)
        for p in _split_clean_tags(genre_clean):
            if p not in genre_phrases:
                genre_phrases.append(p)
    style_phrases = [p for p in style_list if p not in genre_phrases]

    def _prioritize(phrases: List[str]) -> List[str]:
        specific = [p for p in phrases if _strip_accents(p).lower().strip() not in ("a cappella", "acappella")]
        generic = [p for p in phrases if p not in specific]
        return specific + generic

    def _match_phrase_list(phrases: List[str]) -> Optional[AestheticsMapping]:
        # 1. Exact slug match (upgraded with curated composite weights when available)
        for phrase in phrases:
            cand = _to_slug_candidate(phrase)
            if cand in VALID_497_SLUGS:
                low_p = _strip_accents(phrase).lower().strip()
                if low_p in CURATED_SINGING_GENRE_MAP:
                    p_slug, w_map = CURATED_SINGING_GENRE_MAP[low_p]
                    return _finish(p_slug, w_map, "exact", 1.0)
                return _finish(cand, {cand: 1.0}, "exact", 1.0)
        # 2. Exact curated alias match
        for phrase in phrases:
            low_p = re.sub(r"\s+", " ", _strip_accents(phrase).lower()).strip()
            if low_p in CURATED_SINGING_GENRE_MAP:
                p_slug, w_map = CURATED_SINGING_GENRE_MAP[low_p]
                return _finish(p_slug, w_map, "alias", 0.95)
        return None

    for bucket in (_prioritize(genre_phrases), _prioritize(style_phrases)):
        hit = _match_phrase_list(bucket)
        if hit is not None:
            return hit

    # 3. Substring phrase match against curated singing genres (longest match first, skipping a cappella until end)
    curated_keys = sorted(
        CURATED_SINGING_GENRE_MAP.keys(),
        key=lambda k: (k in ("a cappella", "acappella"), -len(k)),
    )
    for key in curated_keys:
        if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", low_blob):
            p_slug, w_map = CURATED_SINGING_GENRE_MAP[key]
            return _finish(p_slug, w_map, "curated_phrase", 0.90)

    # 4. Token overlap against all 497 slugs
    tokens = set(re.findall(r"[a-z0-9]+", low_blob)) - {"solo", "vocal", "voice", "singing", "song", "music", "style"}
    if tokens:
        best_slug = ""
        best_score = 0.0
        for slug in VALID_497_SLUGS:
            s_toks = set(slug.split("_"))
            overlap = tokens & s_toks
            if not overlap:
                continue
            # Prefer complete slug coverage and multi-word specificity
            score = (len(overlap) / len(s_toks)) + 0.15 * len(overlap)
            if score > best_score:
                best_score = score
                best_slug = slug
        if best_slug and best_score >= 0.5:
            return _finish(best_slug, {best_slug: 1.0}, "token_overlap", min(0.85, 0.55 + 0.2 * best_score))

    # 5. Language fallback or generic solo vocal fallback
    if lang_code in LANGUAGE_FALLBACK_SLUGS:
        lslug = LANGUAGE_FALLBACK_SLUGS[lang_code]
        return _finish(lslug, {lslug: 0.70, "singer_songwriter": 0.30}, "language_fallback", 0.50)

    return _finish("singer_songwriter", {"singer_songwriter": 0.65, "acoustic": 0.35}, "default", 0.35)
