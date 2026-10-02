"""
Machine translation of subtitle files.

Responsible for:
    - Translating a downloaded subtitle file (.srt or .vtt) into another
      language cue by cue, keeping every timestamp -- used when a video
      has no real track in a requested language (see app.subtitles).
    - Talking to Google Translate's free endpoint. Requests go through
      curl_cffi impersonating a browser: Google answers Python's own
      HTTP client with HTTP 429. (YouTube's built-in caption
      translations can't stand in for this -- YouTube refuses those
      requests whatever the client.)
    - Pacing those requests across every download running at once (see
      _Pacer), since Google blocks a burst of them for minutes.
"""

from __future__ import annotations

import functools
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

_ENDPOINT = "https://translate.googleapis.com/translate_a/single"

# The endpoint rejects requests much over ~5000 characters, so cues are
# sent in batches below that -- a two-hour lecture is ~20 requests.
_BATCH_CHARS = 4000

# Google blocks a burst of requests (HTTP 429) for minutes at a time --
# measured: ~140 requests within a minute from three parallel playlist
# items got this machine blocked for over two minutes. So requests are
# spaced out, one at a time across all downloads, ...
_MIN_INTERVAL = 1.0
# ... and a 429 pauses every download's translating, for longer each
# time it happens again ...
_COOLDOWNS = (30.0, 60.0, 120.0)
# ... until, if Google still refuses, translations fail straight away
# for a while rather than every remaining file sitting through the
# cooldowns too ("try again later" -- a rerun with "skip existing
# files" translates just the ones missing).
_GIVE_UP_FOR = 300.0

# Translates one block of text (lines separated by "\n") into a language.
TextTranslator = Callable[[str, str], str]


class TranslationError(Exception):
    """A subtitle file couldn't be translated."""


class _Pacer:
    """Schedules translation requests from any number of threads.

    Each request reserves the next free slot, ``interval`` after the
    previous one; a cooldown pushes every slot back. Waiting for a slot
    happens outside the lock, so it can be cancelled.
    """

    def __init__(self, interval: float):
        self._lock = threading.Lock()
        self._interval = interval
        self._next_slot = 0.0
        self._refusing_until = 0.0

    def reserve(self) -> float:
        """Seconds to wait before sending; raises if requests are currently refused."""
        with self._lock:
            now = time.monotonic()
            if now < self._refusing_until:
                raise TranslationError("The translator is refusing requests (HTTP 429).")
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
            return slot - now

    def cool_down(self, seconds: float) -> None:
        with self._lock:
            self._next_slot = max(self._next_slot, time.monotonic() + seconds)

    def give_up(self, seconds: float) -> None:
        with self._lock:
            self._refusing_until = time.monotonic() + seconds


_pacer = _Pacer(_MIN_INTERVAL)


def _wait(seconds: float, cancel_event: Optional[threading.Event]) -> None:
    if seconds <= 0:
        return
    if cancel_event is None:
        time.sleep(seconds)
    elif cancel_event.wait(seconds):
        raise TranslationError("Cancelled")


def google_translate(text: str, lang: str, cancel_event: Optional[threading.Event] = None) -> str:
    """Translate ``text`` into ``lang`` (an ISO 639-1 code), keeping its line breaks.

    Setting ``cancel_event`` interrupts a wait for the next request slot
    or a cooldown.
    """
    try:
        from curl_cffi import requests
    except ImportError as exc:  # a core dependency; only missing in a broken install
        raise TranslationError("curl_cffi is not installed") from exc

    cooldowns = list(_COOLDOWNS)
    while True:
        _wait(_pacer.reserve(), cancel_event)
        try:
            response = requests.post(
                _ENDPOINT,
                params={"client": "gtx", "sl": "auto", "tl": lang, "dt": "t"},
                data={"q": text},
                impersonate="chrome",
                timeout=30,
            )
        except Exception as exc:  # noqa: BLE001 -- curl_cffi raises several unrelated types (impersonation included)
            raise TranslationError(f"Couldn't reach the translator: {exc}") from exc

        if response.status_code == 200:
            try:
                segments = response.json()[0] or []
                return "".join(segment[0] for segment in segments if segment and segment[0])
            except (ValueError, IndexError, TypeError) as exc:
                raise TranslationError(f"Unexpected response from the translator: {exc}") from exc
        if response.status_code != 429 and response.status_code < 500:
            raise TranslationError(f"The translator refused the request (HTTP {response.status_code}).")
        if not cooldowns:
            _pacer.give_up(_GIVE_UP_FOR)
            raise TranslationError(f"The translator kept refusing requests (HTTP {response.status_code}).")
        _pacer.cool_down(cooldowns.pop(0))


def translate_lines(lines: List[str], lang: str, translate: TextTranslator) -> List[str]:
    """Translate each of ``lines`` (no line breaks inside one) into ``lang``.

    Lines are sent many to a request and matched back up by position.
    If a batch comes back with a different number of lines -- the
    translator merged or split one -- it's halved and retried, so
    every translation stays on its own cue.
    """
    translated: List[str] = []
    batch: List[str] = []
    size = 0
    for line in lines:
        if batch and size + len(line) + 1 > _BATCH_CHARS:
            translated += _translate_batch(batch, lang, translate)
            batch, size = [], 0
        batch.append(line)
        size += len(line) + 1
    if batch:
        translated += _translate_batch(batch, lang, translate)
    return translated


def _translate_batch(lines: List[str], lang: str, translate: TextTranslator) -> List[str]:
    result = translate("\n".join(lines), lang).split("\n")
    if len(result) == len(lines):
        return [line.strip() for line in result]
    if len(lines) == 1:
        return [" ".join(part.strip() for part in result).strip()]
    middle = len(lines) // 2
    return _translate_batch(lines[:middle], lang, translate) + _translate_batch(lines[middle:], lang, translate)


def translate_subtitle_file(
    source: Path,
    target: Path,
    lang: str,
    translate: Optional[TextTranslator] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Write ``source`` (an .srt or .vtt file) translated into ``lang`` to ``target``.

    Every cue keeps its number and timing; a cue's text becomes one
    translated line (players wrap it). Blocks without a timing line --
    a WebVTT header, NOTE or STYLE block -- are copied unchanged.
    Written via a temporary file, so a failed translation never leaves
    a partial ``target`` that would later pass for a finished one.

    ``translate`` defaults to :func:`google_translate`, interruptible by
    ``cancel_event``. Raises :class:`TranslationError` if it fails.
    """
    if translate is None:
        translate = functools.partial(google_translate, cancel_event=cancel_event)
    content = source.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    blocks = [block.split("\n") for block in re.split(r"\n[ \t]*\n", content.strip())]

    # (block index, number of header lines up to the timing line, text)
    cues = []
    for i, lines in enumerate(blocks):
        timing = next((n for n, line in enumerate(lines) if "-->" in line), None)
        if timing is None:
            continue
        text = " ".join(line.strip() for line in lines[timing + 1:] if line.strip())
        if text:
            cues.append((i, timing + 1, text))

    translations = translate_lines([text for _, _, text in cues], lang, translate)
    for (i, header_length, _), translation in zip(cues, translations):
        blocks[i] = blocks[i][:header_length] + [translation]

    partial = target.with_name(target.name + ".part")
    partial.write_text("\n\n".join("\n".join(lines) for lines in blocks) + "\n", encoding="utf-8")
    os.replace(partial, target)
