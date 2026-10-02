"""
Subtitle languages.

Responsible for:
    - The fixed set of languages this app downloads subtitles in
      (English and Arabic), and validating requested language codes
      against it.
    - Finding a video's real track in each of those languages among the
      manual (human-authored) subtitles and auto-generated captions
      yt-dlp reports -- skipping the site's own machine translations
      (see _is_machine_translation), and accepting the regional and
      three-letter codes some sites use ("en-US", "eng").
    - When a video has no real track in a language, choosing the track
      to translate it from instead (app.translate does the
      translating), so either language is available for any video
      that has subtitles at all.
    - The language menu a user picks from, and narrowing yt-dlp's own
      subtitle selection down to those tracks at download time (see
      app.downloader's _SubtitleTrackFilter).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from app.validators import ValidationError

# The languages subtitles can be downloaded in, in menu order.
SUBTITLE_LANGUAGES: Dict[str, str] = {"en": "English", "ar": "Arabic"}

# ISO 639-2 codes -- a few sites label tracks "eng"/"ara" rather than
# "en"/"ar".
_ISO_639_2 = {"en": "eng", "ar": "ara"}

# Track keys that aren't subtitles: YouTube lists a live stream's chat
# replay among them.
_NOT_SUBTITLES = {"live_chat"}

# Appended to a language code to name the track downloaded to be
# translated into that language: "<name>.ar-source.srt" is translated
# into "<name>.ar.srt", then deleted.
TRANSLATION_SOURCE_SUFFIX = "-source"


@dataclass(frozen=True)
class SubtitleOption:
    """One selectable subtitle language."""

    lang: str  # a SUBTITLE_LANGUAGES code, e.g. "en"
    label: str  # display text, e.g. "English" or "Arabic (auto-translated)"
    auto_only: bool  # True if no manual (human-authored) track exists for this language
    translated: bool = False  # True if the video has no track in it, so it'll be machine-translated


def _codes(lang: str) -> Tuple[str, ...]:
    return tuple(code for code in (lang, _ISO_639_2.get(lang)) if code)


def _is_in_language(key: str, lang: str) -> bool:
    """Whether a site's track key -- "en", "en-US", "en_GB", "eng", "en-orig" -- is in ``lang``."""
    return re.split(r"[-_]", key.lower(), maxsplit=1)[0] in _codes(lang)


def _is_machine_translation(formats: List[Dict[str, Any]]) -> bool:
    """Whether a track is a site's machine translation of another track.

    YouTube offers every captioned video's track machine-translated
    into ~150 languages, by adding "tlang" to the caption URL. Those
    aren't real subtitles in that language, and YouTube refuses almost
    every request for one (HTTP 429) -- so a video whose only "Arabic"
    is a translation of its English track has no Arabic subtitles.
    """
    return any("tlang" in parse_qs(urlparse(f.get("url") or "").query) for f in formats or [])


def _find_track(info: Dict[str, Any], lang: str) -> Optional[Tuple[str, bool]]:
    """The key of ``info``'s best real track in ``lang``, and whether it's auto-generated.

    A manual track beats an auto-generated one; within each, the bare
    code ("en") beats a variant ("en-US", "en-orig"), and variants are
    taken alphabetically so the choice is stable.
    """
    for source, is_auto in (("subtitles", False), ("automatic_captions", True)):
        tracks: Dict[str, List[Dict[str, Any]]] = info.get(source) or {}
        keys = sorted(
            (
                key
                for key, formats in tracks.items()
                if _is_in_language(key, lang) and not _is_machine_translation(formats)
            ),
            key=lambda key: (key.lower() not in _codes(lang), key),
        )
        if keys:
            return keys[0], is_auto
    return None


def _find_translation_source(info: Dict[str, Any], lang: str) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """The track (key and formats) to machine-translate into ``lang``, for a video with none in it.

    A manual track beats an auto-generated one (an auto-generated
    caption's errors would only compound); within each, English is
    preferred, as the language machine translation handles best.
    """
    for source in ("subtitles", "automatic_captions"):
        tracks: Dict[str, List[Dict[str, Any]]] = info.get(source) or {}
        keys = sorted(
            (
                key
                for key, formats in tracks.items()
                if key not in _NOT_SUBTITLES
                and not _is_in_language(key, lang)
                and not _is_machine_translation(formats)
            ),
            key=lambda key: (not _is_in_language(key, "en"), key),
        )
        if keys:
            return keys[0], tracks[keys[0]]
    return None


def _choose_format(formats: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pick a track's format the way ``subtitlesformat: "srt/best"`` makes yt-dlp do."""
    srt = [f for f in formats if f.get("ext") == "srt"]
    return srt[-1] if srt else formats[-1]


def available_subtitle_options(info: Dict[str, Any]) -> List[SubtitleOption]:
    """The subtitle languages a video can be downloaded with, as a menu.

    ``info`` is the raw dict from a non-flat extraction (e.g.
    ``ExtractedTarget.raw`` for a single video), since subtitle
    metadata isn't populated by flat playlist extraction.

    A language the video has a track in is labeled by that track's
    kind -- auto-generated captions are marked, since the accuracy
    differs from a human-authored track. One it has no track in is
    offered as machine-translated, as long as the video has any
    subtitles to translate from -- so both languages are offered for
    any video with subtitles, as they are for a playlist.
    """
    options: List[SubtitleOption] = []
    for lang, name in SUBTITLE_LANGUAGES.items():
        track = _find_track(info, lang)
        if track is not None:
            _, is_auto = track
            label = f"{name} (auto-generated)" if is_auto else name
            options.append(SubtitleOption(lang=lang, label=label, auto_only=is_auto))
        elif _find_translation_source(info, lang) is not None:
            options.append(
                SubtitleOption(lang=lang, label=f"{name} (auto-translated)", auto_only=True, translated=True)
            )
    return options


def all_subtitle_options() -> List[SubtitleOption]:
    """Every supported language, for when a video's own tracks aren't known yet (a playlist)."""
    return [SubtitleOption(lang=lang, label=name, auto_only=False) for lang, name in SUBTITLE_LANGUAGES.items()]


def parse_subtitle_langs(codes: Iterable[str]) -> List[str]:
    """Normalize requested language codes (" EN", "ar") to supported ones, without duplicates.

    Raises :class:`ValidationError` if a code isn't a supported language.
    """
    langs: List[str] = []
    for code in codes:
        lang = str(code).strip().lower()
        if not lang:
            continue
        if lang not in SUBTITLE_LANGUAGES:
            supported = ", ".join(f"{code} ({name})" for code, name in SUBTITLE_LANGUAGES.items())
            raise ValidationError(f"Subtitles aren't available in '{code}'. Choose from: {supported}.")
        if lang not in langs:
            langs.append(lang)
    return langs


def language_names(langs: Iterable[str], conjunction: str = "or") -> str:
    """"Arabic", "English or Arabic" -- ``langs`` named for a message."""
    names = [SUBTITLE_LANGUAGES.get(lang, lang) for lang in langs]
    return f" {conjunction} ".join(names)


def subtitle_langs_pattern(lang: str) -> str:
    """A yt-dlp ``subtitleslangs`` entry matching every track key in ``lang``.

    yt-dlp matches entries as case-insensitive regexes against the
    whole key, so "en" alone would miss a site's only English track
    when it's labeled "en-US".
    """
    codes = "|".join(re.escape(code) for code in _codes(lang))
    return f"(?:{codes})(?:[-_].+)?"


def pick_subtitle_tracks(info: Dict[str, Any], langs: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Narrow ``info["requested_subtitles"]`` to one track per language.

    ``requested_subtitles`` is yt-dlp's own pick (one format per
    matching track key, after ``subtitleslangs`` from
    :func:`subtitle_langs_pattern`). A language's real track is keyed by
    the requested code rather than the site's, so a site's "en-US"
    track is still saved as "<name>.en.srt". A language with no real
    track gets the track to translate it from instead, keyed
    "<code>-source" (see TRANSLATION_SOURCE_SUFFIX) -- or nothing, if
    the video has no subtitles at all.
    """
    requested: Dict[str, Dict[str, Any]] = info.get("requested_subtitles") or {}
    picked: Dict[str, Dict[str, Any]] = {}
    for lang in langs:
        track = _find_track(info, lang)
        if track is not None:
            if track[0] in requested:
                picked[lang] = requested[track[0]]
            continue
        source = _find_translation_source(info, lang)
        if source is not None:
            # Not among yt-dlp's picks (it only matched the requested
            # languages), so its format is chosen here.
            _, formats = source
            picked[lang + TRANSLATION_SOURCE_SUFFIX] = _choose_format(formats)
    return picked
