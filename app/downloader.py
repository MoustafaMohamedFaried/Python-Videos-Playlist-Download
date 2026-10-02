"""
Download engine built on top of yt-dlp.

Responsible for:
    - Extracting metadata (without downloading) for a video or playlist.
    - Configuring yt-dlp options (format selector, output template,
      ffmpeg postprocessors, resume behavior).
    - Performing the actual download(s) with progress callbacks.
    - Translating yt-dlp / network errors into friendly, categorized
      exceptions the CLI can present without a traceback.

Nothing here talks to the terminal directly -- it reports progress and
results through plain callables/dataclasses so the CLI layer owns all
presentation.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yt_dlp
from yt_dlp.postprocessor import PostProcessor

from app.filename import (
    build_filename,
    dedupe_path,
    existing_outputs,
    existing_subtitle_file,
)
from app.formats import QualityChoice, build_format_selector
from app.subtitles import (
    TRANSLATION_SOURCE_SUFFIX,
    language_names,
    pick_subtitle_tracks,
    subtitle_langs_pattern,
)
from app.translate import TranslationError, translate_subtitle_file
from app.utils import ffmpeg_available

logger = logging.getLogger("youtube_downloader")


class _SilentYtdlpLogger:
    """Swallows yt-dlp's own console output.

    yt-dlp writes warnings/errors straight to stderr even with
    ``quiet=True`` (quiet only suppresses informational/progress output).
    We want a single, friendly error message from *this* application
    instead of yt-dlp's raw text appearing as well, so every
    ``yt_dlp.YoutubeDL`` instance in this module is configured with this
    logger. The underlying exception (and its message) is still raised
    and handled via :func:`classify_ytdlp_error`.
    """

    def debug(self, msg: str) -> None:
        logger.debug("yt-dlp: %s", msg)

    def info(self, msg: str) -> None:
        logger.debug("yt-dlp: %s", msg)

    def warning(self, msg: str) -> None:
        logger.warning("yt-dlp warning: %s", msg)

    def error(self, msg: str) -> None:
        logger.debug("yt-dlp (suppressed console error): %s", msg)


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class DownloadAppError(Exception):
    """Base class for all user-facing download errors."""


class URLUnavailableError(DownloadAppError):
    """The video/playlist could not be found or accessed."""


class PrivateVideoError(DownloadAppError):
    """The video is private."""


class AgeRestrictedError(DownloadAppError):
    """The video requires authentication due to age restriction."""


class NetworkError(DownloadAppError):
    """A network-level failure occurred (timeout, DNS, connection reset)."""


class FFmpegRequiredError(DownloadAppError):
    """FFmpeg is required for the requested operation but not available."""


class UnsupportedFormatError(DownloadAppError):
    """The requested quality/format is not available for this video."""


class DiskSpaceError(DownloadAppError):
    """The destination disk appears to be out of space."""


class PermissionDeniedError(DownloadAppError):
    """The destination path could not be written to."""


def classify_ytdlp_error(exc: Exception) -> DownloadAppError:
    """Map a raw yt-dlp/OSError exception to a friendly, typed error."""
    message = str(exc).lower()

    if "private video" in message:
        return PrivateVideoError("This video is private and cannot be downloaded.")
    if "sign in to confirm your age" in message or "age" in message and "restrict" in message:
        return AgeRestrictedError(
            "This video is age-restricted and requires authentication to download."
        )
    if "video unavailable" in message:
        return URLUnavailableError("This video is unavailable.")
    if "[tiktok]" in message and (
        "ip address is blocked" in message or "http error 403" in message
    ):
        # TikTok reports deleted, private and region-locked posts this
        # way (and answers 403 for them), not as a network failure.
        return URLUnavailableError(
            "This TikTok post is unavailable. It may have been deleted, "
            "made private, or be blocked in your region."
        )
    if "this playlist does not exist" in message or "playlist does not exist" in message:
        return URLUnavailableError("This playlist does not exist or is unavailable.")
    if "unable to download webpage" in message or "urlopen error" in message or "name or service not known" in message:
        return NetworkError("A network error occurred. Please check your internet connection.")
    if "timed out" in message or "timeout" in message:
        return NetworkError("The connection timed out. Please try again.")
    if "no space left on device" in message:
        return DiskSpaceError("Insufficient disk space to complete the download.")
    if "permission denied" in message:
        return PermissionDeniedError("Permission denied while writing the downloaded file.")
    if "requested format is not available" in message:
        return UnsupportedFormatError("The requested quality/format is not available for this video.")
    if "ffmpeg" in message and "not found" in message:
        return FFmpegRequiredError(
            "FFmpeg was not found. FFmpeg is required to merge the selected "
            "video and audio streams. Please install FFmpeg and make sure "
            "it is available in PATH."
        )
    if "impersonat" in message:
        return NetworkError(
            "This download needs the app to imitate a web browser, which isn't "
            "working on this computer. Check that curl_cffi is installed "
            "(pip install -r requirements.txt) and that no system proxy "
            "setting is interfering, then try again."
        )
    if "certificate" in message or "ssl" in message:
        return NetworkError(
            "A secure connection to the site could not be established "
            "(SSL/certificate error). Check your network/proxy settings "
            "and try again."
        )

    return DownloadAppError(f"An unexpected error occurred: {exc}")


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------

@dataclass
class VideoInfo:
    """Lightweight metadata for one video, as needed by the CLI/filename layer."""

    id: str
    title: str
    uploader: str = "unknown"
    duration: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedTarget:
    """Result of a metadata-only extraction (no download)."""

    is_playlist: bool
    playlist_title: Optional[str]
    videos: List[VideoInfo]
    formats: List[Dict[str, Any]]  # populated only for a single video
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProgressEvent:
    """One progress update, passed to the CLI's progress callback."""

    status: str  # "downloading" | "finished" | "error"
    video_index: int  # 1-based position within this run
    video_total: int
    title: str
    downloaded_bytes: Optional[float]
    total_bytes: Optional[float]
    speed: Optional[float]
    eta: Optional[float]
    quality_label: str


@dataclass
class VideoResult:
    index: int
    title: str
    success: bool
    skipped: bool = False
    error: Optional[str] = None
    output_path: Optional[Path] = None
    # Set when a requested subtitle language is missing from an item
    # that otherwise succeeded -- the video has no track in it, or its
    # fetch failed (see download_one's subtitle retry loop) -- and, on a
    # skipped subtitles-only item, to say why nothing was downloaded.
    warning: Optional[str] = None


@dataclass
class DownloadRunResult:
    downloaded: int = 0
    failed: int = 0
    skipped: int = 0
    results: List[VideoResult] = field(default_factory=list)
    destination: Optional[Path] = None


ProgressCallback = Callable[[ProgressEvent], None]


# --------------------------------------------------------------------------
# Extraction (metadata only, no download)
# --------------------------------------------------------------------------

# TikTok's anti-bot layer intermittently answers the webpage request
# with HTTP 403 -- the same video can fail and then succeed seconds
# later (roughly half of requests in testing) -- so a 403 from the
# TikTok extractor is retried a few times before being reported.
_TIKTOK_RETRY_DELAYS = (1.0, 2.0, 3.0)


def _is_impersonation_error(exc: Exception) -> bool:
    """yt-dlp couldn't impersonate a browser for a request that asked for it."""
    return "impersonat" in str(exc).lower()


def _is_transient_tiktok_block(exc: Exception) -> bool:
    message = str(exc).lower()
    return "[tiktok]" in message and "http error 403" in message


def _extract_info(ydl_opts: Dict[str, Any], url: str) -> Optional[Dict[str, Any]]:
    """``YoutubeDL.extract_info`` with the TikTok 403 retry applied."""
    for delay in (*_TIKTOK_RETRY_DELAYS, None):
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                return ydl.extract_info(url, download=False)
        except yt_dlp.utils.DownloadError as exc:
            if delay is None or not _is_transient_tiktok_block(exc):
                raise
            logger.info("TikTok returned 403, retrying in %.0fs | url=%s", delay, url)
            time.sleep(delay)
    return None  # unreachable; keeps type checkers happy


def extract_target(url: str, *, flat: bool = True) -> ExtractedTarget:
    """Fetch metadata for ``url`` without downloading anything.

    ``flat=True`` (the default) uses yt-dlp's flat playlist extraction,
    which is fast but leaves each playlist entry as a stub (formats
    unknown, and on some sites no direct video URL). Pass ``flat=False``
    to fully resolve every entry -- used as a fallback when a flat
    entry doesn't carry enough information to download it (see
    :func:`entry_download_url`).

    Raises a :class:`DownloadAppError` subclass on failure.
    """
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist" if flat else False,
        "skip_download": True,
        "logger": _SilentYtdlpLogger(),
    }
    try:
        info = _extract_info(ydl_opts, url)
    except yt_dlp.utils.DownloadError as exc:
        raise classify_ytdlp_error(exc) from exc
    except Exception as exc:  # noqa: BLE001 - translate anything unexpected
        raise classify_ytdlp_error(exc) from exc

    if info is None:
        raise URLUnavailableError("Could not retrieve any information for this URL.")

    if info.get("_type") in ("playlist", "multi_video") or "entries" in info:
        entries = [e for e in (info.get("entries") or []) if e]
        videos = [
            VideoInfo(
                id=e.get("id", ""),
                title=e.get("title") or "Untitled",
                uploader=e.get("uploader") or info.get("uploader") or "unknown",
                duration=e.get("duration"),
                raw=e,
            )
            for e in entries
        ]
        return ExtractedTarget(
            is_playlist=True,
            playlist_title=info.get("title"),
            videos=videos,
            formats=[],
            raw=info,
        )

    # Single video -- fetch full (non-flat) info so we get real formats.
    formats = info.get("formats") or []
    video = VideoInfo(
        id=info.get("id", ""),
        title=info.get("title") or "Untitled",
        uploader=info.get("uploader") or "unknown",
        duration=info.get("duration"),
        raw=info,
    )
    return ExtractedTarget(
        is_playlist=False,
        playlist_title=None,
        videos=[video],
        formats=formats,
        raw=info,
    )


def entry_download_url(entry: Dict[str, Any]) -> Optional[str]:
    """Extract a directly-downloadable URL from a (possibly flat) playlist entry.

    yt-dlp's flat playlist entries vary by site: most carry a full
    ``webpage_url``, some only a partial ``url`` (occasionally just an
    id fragment on obscure extractors), and ``original_url`` is a
    fallback some extractors set. This is deliberately site-agnostic --
    no per-site URL reconstruction (e.g. hand-building a YouTube watch
    URL from an id) -- because that only works for the one site it was
    written for.
    """
    for key in ("webpage_url", "url", "original_url"):
        value = entry.get(key)
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value
    return None


def fetch_formats_for_video(url: str) -> List[Dict[str, Any]]:
    """Fetch the full (non-flat) format list for a single video URL."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "logger": _SilentYtdlpLogger(),
    }
    try:
        info = _extract_info(ydl_opts, url)
    except yt_dlp.utils.DownloadError as exc:
        raise classify_ytdlp_error(exc) from exc
    return (info or {}).get("formats") or []


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------

# yt-dlp raises exactly this shape (YoutubeDL._write_subtitles) when one
# subtitle language's fetch fails -- e.g. a site rate-limiting the
# second or third language request in the same run (HTTP 429). It
# aborts the *entire* download (video included, since subtitles are
# fetched before the media file) unless the caller works around it --
# see download_one's retry loop, which parses the language out of this
# message to drop it and retry rather than losing the whole item over
# one language.
_SUBTITLE_FETCH_ERROR_RE = re.compile(r"Unable to download video subtitles for '([^']+)':")


class _SubtitleTrackFilter(PostProcessor):
    """Keeps one track per requested language, before any is fetched.

    Added by download_one as a "pre_process" postprocessor, which yt-dlp
    runs after choosing the tracks that match ``subtitleslangs`` (see
    Downloader._build_ydl_opts) but before writing any of them. See
    :func:`app.subtitles.pick_subtitle_tracks` -- this is what stops a
    video with no real Arabic track from failing on YouTube's machine
    translation of its English one, and fetches the English track to
    translate ourselves instead (see Downloader._translate_missing).
    """

    def __init__(self, langs: List[str], impersonate: bool = True):
        super().__init__()
        self._langs = list(langs)
        # False drops YouTube's "impersonate a browser" flag from the
        # picked tracks -- see download_one, which retries that way
        # when impersonation fails.
        self._impersonate = impersonate

    def run(self, info: Dict[str, Any]):
        picked = pick_subtitle_tracks(info, self._langs)
        if not self._impersonate:
            picked = {
                lang: {key: value for key, value in track.items() if key != "impersonate"}
                for lang, track in picked.items()
            }
        info["requested_subtitles"] = picked
        return [], info


class Downloader:
    """Configures and runs yt-dlp downloads for a video or playlist."""

    def __init__(
        self,
        destination: Path,
        quality: QualityChoice,
        filename_mode: str,
        filename_pattern: Optional[str],
        existing_file_behavior: str = "skip",
        progress_callback: Optional[ProgressCallback] = None,
        ask_overwrite_callback: Optional[Callable[[str], str]] = None,
        prefer_mp4: bool = True,
        concurrent_fragments: int = 4,
        cancel_event: Optional[threading.Event] = None,
        subtitle_langs: Optional[List[str]] = None,
        subtitles_only: bool = False,
    ):
        self.destination = destination
        self.quality = quality
        self.filename_mode = filename_mode
        self.filename_pattern = filename_pattern
        self.existing_file_behavior = existing_file_behavior
        self.progress_callback = progress_callback
        self.ask_overwrite_callback = ask_overwrite_callback
        # Language codes to fetch subtitles for (both manual and
        # auto-generated -- see _build_ydl_opts), saved as sidecar
        # files next to the media. Empty means "no subtitles".
        self.subtitle_langs = subtitle_langs or []
        # When True, skip the video/audio entirely and download only
        # the requested subtitle_langs -- see _build_ydl_opts and
        # download_one's post-download file lookup.
        self.subtitles_only = subtitles_only
        # Whether forcing a remux to .mp4 makes sense for what's being
        # downloaded. Callers with real formats up front (a single
        # video) should pass formats_support_mp4(formats); a webm/vp9
        # -only site shouldn't have mp4 forced on it. Defaults to True
        # (today's YouTube-shaped assumption) when the caller doesn't
        # know in advance (e.g. a playlist, whose per-item formats
        # aren't resolved until download time).
        self.prefer_mp4 = prefer_mp4
        # yt-dlp's own DASH/HLS fragment parallelism *within* one item;
        # unrelated to how many playlist items run at once (that's
        # download_many's `concurrency` argument).
        self.concurrent_fragments = concurrent_fragments
        # Checked from the progress hook (called frequently during a
        # download) and before submitting each new item in
        # download_many; set it to interrupt an in-progress run.
        self.cancel_event = cancel_event

        if not self.subtitles_only and not self.quality.is_audio_only and not ffmpeg_available():
            # We don't hard-fail here because many single-quality
            # "progressive" streams don't need merging -- yt-dlp will
            # raise its own FFmpeg-related error at download time if a
            # merge actually turns out to be necessary, and we translate
            # that via classify_ytdlp_error. We just warn upfront.
            logger.info("FFmpeg not found on PATH -- merges will fail if needed.")

    def _video_index_to_stem(self, index: int, metadata: Dict[str, Any]) -> str:
        return build_filename(
            mode=self.filename_mode,
            index=index,
            metadata=metadata,
            pattern=self.filename_pattern,
        )

    def _make_progress_hook(self, video_index: int, video_total: int, title: str):
        def hook(d: Dict[str, Any]) -> None:
            if self.cancel_event is not None and self.cancel_event.is_set():
                # Progress hook exceptions propagate out of ydl.download()
                # uncaught (verified: FileDownloader doesn't swallow
                # them), so this is how a cancel_event actually stops an
                # in-progress download rather than just skipping queued
                # ones.
                raise yt_dlp.utils.DownloadCancelled("Cancelled by user")
            if not self.progress_callback:
                return
            status = d.get("status")
            if status == "downloading":
                event = ProgressEvent(
                    status="downloading",
                    video_index=video_index,
                    video_total=video_total,
                    title=title,
                    downloaded_bytes=d.get("downloaded_bytes"),
                    total_bytes=d.get("total_bytes") or d.get("total_bytes_estimate"),
                    speed=d.get("speed"),
                    eta=d.get("eta"),
                    quality_label=self.quality.label,
                )
                self.progress_callback(event)
            elif status == "finished":
                event = ProgressEvent(
                    status="finished",
                    video_index=video_index,
                    video_total=video_total,
                    title=title,
                    downloaded_bytes=d.get("downloaded_bytes"),
                    total_bytes=d.get("total_bytes"),
                    speed=None,
                    eta=0,
                    quality_label=self.quality.label,
                )
                self.progress_callback(event)

        return hook

    def _report_finished(self, video_index: int, video_total: int, title: str) -> None:
        """Count an item that ended without downloading anything as done.

        yt-dlp's progress hook only fires for files it actually
        downloads, so without this a skipped item would leave a
        playlist's progress stuck short of "N/N done".
        """
        if not self.progress_callback:
            return
        self.progress_callback(
            ProgressEvent(
                status="finished",
                video_index=video_index,
                video_total=video_total,
                title=title,
                downloaded_bytes=None,
                total_bytes=None,
                speed=None,
                eta=0,
                quality_label=self.quality.label,
            )
        )

    def _build_ydl_opts(
        self,
        stem_path: Path,
        video_index: int,
        video_total: int,
        title: str,
        subtitle_langs: Optional[List[str]] = None,
        playlist_position: Optional[int] = None,
        skip_media: Optional[bool] = None,
    ) -> Dict[str, Any]:
        # Accepts an explicit override (rather than always reading
        # self.subtitle_langs) so download_one's per-item retry loop can
        # narrow the language list for just that item without mutating
        # shared state -- this Downloader instance is reused across
        # concurrently-running items in download_many's thread pool.
        subtitle_langs = self.subtitle_langs if subtitle_langs is None else subtitle_langs
        # Likewise per item: download_one fetches only the missing
        # subtitles of a video that's already on disk.
        skip_media = self.subtitles_only if skip_media is None else skip_media
        outtmpl = f"{stem_path}.%(ext)s"

        opts: Dict[str, Any] = {
            "outtmpl": outtmpl,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "logger": _SilentYtdlpLogger(),
            "continuedl": True,  # resume partial downloads
            "retries": 5,
            "fragment_retries": 5,
            "progress_hooks": [self._make_progress_hook(video_index, video_total, title)],
            "noplaylist": True,  # we drive playlist iteration ourselves
            "concurrent_fragment_downloads": self.concurrent_fragments,
        }

        if playlist_position is not None:
            # This item has no URL of its own -- it's the Nth video
            # inside a single page (an Instagram carousel post, say),
            # so it can only be selected by position. "noplaylist"
            # would defeat that: it tells yt-dlp to ignore the other
            # videos on the page and take the first one, which is how
            # every item of such a post ended up being the same video.
            opts["noplaylist"] = False
            opts["playlist_items"] = str(playlist_position)

        postprocessors: List[Dict[str, Any]] = []

        if skip_media:
            opts["skip_download"] = True
        else:
            opts["format"] = build_format_selector(self.quality)
            # A preference list, not a hard requirement (yt-dlp picks the
            # first one whose codecs actually fit -- see
            # get_compatible_ext): falls back to mkv rather than forcing
            # an incompatible mp4 mux when the codecs don't fit it.
            opts["merge_output_format"] = "mp4/mkv"

            if self.quality.is_audio_only:
                postprocessors.append(
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "mp3",
                        "preferredquality": "192",
                    }
                )
            elif self.prefer_mp4:
                # Force a remux to mp4 only when the site's codecs are
                # known to fit it -- this is a no-op stream-copy if the
                # merge/download already produced mp4, but on a
                # webm/vp9-only site it would otherwise force a lossy or
                # failing conversion.
                postprocessors.append({"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"})

        if subtitle_langs:
            # Both flags enabled, and a pattern per language matching
            # every track in it ("en", "en-US", "en-orig", ...): yt-dlp
            # picks from manual (human-authored) tracks and
            # auto-generated captions alike, then _SubtitleTrackFilter
            # (added in download_one) keeps one real track per language
            # -- manual first, never a machine translation -- before
            # anything is fetched. So the caller doesn't need to know
            # in advance which source each language comes from, or
            # whether the video has it at all.
            opts["writesubtitles"] = True
            opts["writeautomaticsub"] = True
            opts["subtitleslangs"] = [subtitle_langs_pattern(lang) for lang in subtitle_langs]
            opts["subtitlesformat"] = "srt/best"
            if len(subtitle_langs) > 1:
                # A brief pause between each language's subtitle fetch
                # -- some sites (YouTube included) rate-limit rapid
                # back-to-back subtitle requests for the same video
                # with HTTP 429, which otherwise aborts the whole item
                # (see _SUBTITLE_FETCH_ERROR_RE and the retry loop in
                # download_one).
                opts["sleep_interval_subtitles"] = 1
            if ffmpeg_available():
                # Normalizes to .srt regardless of the site's native
                # subtitle format (commonly .vtt) for maximum player
                # compatibility. Skipped without ffmpeg rather than
                # failing the whole download -- the subtitle is still
                # saved, just in its original format. Runs before the
                # media download, as yt-dlp's own --convert-subs does:
                # the default after-download stage never runs when only
                # subtitles are downloaded.
                postprocessors.append(
                    {"key": "FFmpegSubtitlesConvertor", "format": "srt", "when": "before_dl"}
                )

        if postprocessors:
            opts["postprocessors"] = postprocessors

        return opts

    def download_one(
        self,
        url: Optional[str],
        index: int,
        video_total: int,
        metadata: Dict[str, Any],
        playlist_position: Optional[int] = None,
    ) -> VideoResult:
        """Download a single video (by URL) to its computed target path.

        ``playlist_position`` selects the Nth video of ``url`` instead of
        whatever the page leads with -- for sites that put several
        videos behind one URL (see :func:`app.service.playlist_positions`).

        A requested subtitle language the video has no track in is
        noted in the result's ``warning`` rather than failing the item.
        """
        title = metadata.get("title") or "Untitled"

        if not url:
            logger.error("No direct URL available for item %d (%s)", index, title)
            return VideoResult(
                index=index,
                title=title,
                success=False,
                error="This site did not provide a direct link for this item.",
            )

        stem = self._video_index_to_stem(index, metadata)
        stem_path = self.destination / stem

        # What this item is made of: its media file (unless subtitles
        # only) and one subtitle file per requested language.
        need_media = not self.subtitles_only
        need_langs = list(self.subtitle_langs)
        media_files = existing_outputs(self.destination, stem) if need_media else []
        subtitle_files = self._existing_subtitle_files(stem)

        existing = media_files + list(subtitle_files.values())
        if existing:
            behavior = self.existing_file_behavior
            if behavior == "ask" and self.ask_overwrite_callback:
                behavior = self.ask_overwrite_callback(str(existing[0]))
            if behavior == "skip":
                # Skip only the files that are there: asking for
                # subtitles for videos downloaded earlier still fetches
                # the subtitles, on their own.
                need_media = need_media and not media_files
                need_langs = [lang for lang in need_langs if lang not in subtitle_files]
                if not need_media and not need_langs:
                    logger.info("Skipping existing file: %s", existing[0])
                    self._report_finished(index, video_total, title)
                    return VideoResult(index=index, title=title, success=True, skipped=True, output_path=existing[0])
            elif behavior == "overwrite":
                for path in existing:
                    try:
                        path.unlink()
                    except OSError:
                        pass
            # "overwrite" (and a "skip" with files still missing) falls
            # through to a download below. Any other behavior value
            # also falls through defensively.

        logger.info(
            "Starting download | url=%s | quality=%s | destination=%s | filename=%s | subtitles=%s",
            url,
            self.quality.label if need_media else "(subtitles only)",
            self.destination,
            stem,
            ",".join(need_langs) or "none",
        )

        # The real output extension depends on the site's actual codecs
        # (mp4, webm, mkv, mp3, ...) -- post_hooks fires with the final
        # path after all postprocessing, so this is the authoritative
        # way to learn it rather than assuming .mp4/.mp3.
        captured_paths: List[Path] = []

        # yt-dlp fetches subtitles *before* the media file and aborts
        # the entire item if even one requested language's fetch fails
        # (a transient rate limit, most commonly) -- see
        # _SUBTITLE_FETCH_ERROR_RE. Rather than losing the video (and
        # any subtitle languages that already succeeded) over that,
        # retry with the failing language dropped -- capped at one
        # retry per requested language so a genuinely broken language
        # can't loop forever.
        remaining_subtitle_langs = list(need_langs)
        failed_subtitle_langs: List[str] = []
        attempts_left = len(remaining_subtitle_langs) + 1
        tiktok_retry_delays = list(_TIKTOK_RETRY_DELAYS)
        # YouTube marks its subtitle tracks "impersonate a browser",
        # which fails outright -- with yt-dlp's raw RequestError, not a
        # DownloadError -- wherever curl_cffi can't do it (a broken or
        # unsupported install, a proxy it can't use). The tracks
        # download fine without it, so that's retried once.
        subtitle_impersonation = True

        # Ends early, with nothing left to fetch, once a subtitles-only
        # run has dropped every language.
        while need_media or remaining_subtitle_langs:
            ydl_opts = self._build_ydl_opts(
                stem_path,
                index,
                video_total,
                title,
                subtitle_langs=remaining_subtitle_langs,
                playlist_position=playlist_position,
                skip_media=not need_media,
            )
            ydl_opts["post_hooks"] = [lambda path: captured_paths.append(Path(path))]
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    if remaining_subtitle_langs:
                        ydl.add_post_processor(
                            _SubtitleTrackFilter(remaining_subtitle_langs, impersonate=subtitle_impersonation),
                            when="pre_process",
                        )
                    ydl.download([url])
                break
            except yt_dlp.utils.DownloadCancelled:
                logger.info("Download cancelled | url=%s", url)
                return VideoResult(index=index, title=title, success=False, error="Cancelled")
            except yt_dlp.utils.DownloadError as exc:
                if tiktok_retry_delays and _is_transient_tiktok_block(exc):
                    delay = tiktok_retry_delays.pop(0)
                    logger.info("TikTok returned 403, retrying in %.0fs | url=%s", delay, url)
                    cancelled = (
                        self.cancel_event.wait(delay)
                        if self.cancel_event is not None
                        else time.sleep(delay)
                    )
                    if cancelled:
                        return VideoResult(index=index, title=title, success=False, error="Cancelled")
                    continue
                attempts_left -= 1
                match = _SUBTITLE_FETCH_ERROR_RE.search(str(exc))
                # A failed "ar-source" is the track Arabic was to be
                # translated from -- dropping "ar" covers it too.
                failed_lang = match.group(1).removesuffix(TRANSLATION_SOURCE_SUFFIX) if match else None
                if failed_lang and failed_lang in remaining_subtitle_langs and attempts_left > 0:
                    remaining_subtitle_langs.remove(failed_lang)
                    failed_subtitle_langs.append(failed_lang)
                    logger.warning(
                        "Dropping subtitle language %r after fetch failure (%s) | url=%s",
                        failed_lang, exc, url,
                    )
                    continue
                friendly = classify_ytdlp_error(exc)
                logger.error("Download failed | url=%s | reason=%s", url, friendly)
                return VideoResult(index=index, title=title, success=False, error=str(friendly))
            except yt_dlp.utils.YoutubeDLError as exc:
                # Anything else yt-dlp raises unwrapped (a RequestError,
                # most likely) fails just this item -- uncaught, it
                # would end the whole playlist.
                if subtitle_impersonation and remaining_subtitle_langs and _is_impersonation_error(exc):
                    subtitle_impersonation = False
                    logger.warning(
                        "Browser impersonation failed (%s); retrying subtitles without it | url=%s", exc, url
                    )
                    continue
                friendly = classify_ytdlp_error(exc)
                logger.error("Download failed | url=%s | reason=%s", url, friendly)
                return VideoResult(index=index, title=title, success=False, error=str(friendly))
            except OSError as exc:
                friendly = classify_ytdlp_error(exc)
                logger.error("Download failed (OS error) | url=%s | reason=%s", url, friendly)
                return VideoResult(index=index, title=title, success=False, error=str(friendly))

        translated, translation_failed = self._translate_missing(stem, remaining_subtitle_langs, url)

        # Judged by what's on disk: post_hooks only fires for media
        # files, and a language the video has no subtitles at all for
        # is never written (see _SubtitleTrackFilter) rather than
        # raising.
        subtitle_files = self._existing_subtitle_files(stem)
        downloaded = need_media or any(lang in subtitle_files for lang in need_langs)
        failed = [lang for lang in failed_subtitle_langs if lang not in subtitle_files]
        unavailable = [
            lang
            for lang in self.subtitle_langs
            if lang not in subtitle_files and lang not in failed and lang not in translation_failed
        ]
        notes = []
        if unavailable:
            notes.append(f"No {language_names(unavailable)} subtitles for this video.")
        if translated:
            notes.append(f"The {language_names(translated, 'and')} subtitles are machine-translated.")
        if failed:
            notes.append(f"Downloading the {language_names(failed, 'and')} subtitles failed; try again later.")
        if translation_failed:
            notes.append(
                f"Translating the {language_names(translation_failed, 'and')} subtitles failed; try again later."
            )
        warning = " ".join(notes) or None

        if not downloaded:
            if failed or translation_failed:
                logger.error(
                    "Subtitle download failed | url=%s | langs=%s", url, failed + translation_failed
                )
                return VideoResult(index=index, title=title, success=False, error=warning)
            # Nothing new to download isn't an error: the video just has
            # no subtitles in the language(s) still missing.
            logger.info("No subtitles in the requested language(s) | url=%s | langs=%s", url, unavailable)
            self._report_finished(index, video_total, title)
            already_there = media_files + list(subtitle_files.values())
            return VideoResult(
                index=index,
                title=title,
                success=True,
                skipped=True,
                output_path=already_there[0] if already_there else None,
                warning=warning,
            )

        if self.subtitles_only:
            output_path = next(iter(subtitle_files.values()))
            logger.info("Subtitle download succeeded | url=%s | file=%s", url, output_path.name)
            return VideoResult(index=index, title=title, success=True, output_path=output_path, warning=warning)

        if need_media:
            output_path = captured_paths[-1] if captured_paths else stem_path
        else:
            output_path = media_files[0]  # already on disk; only subtitles were fetched
        logger.info("Download succeeded | url=%s | file=%s", url, output_path.name)
        return VideoResult(index=index, title=title, success=True, output_path=output_path, warning=warning)

    def _translate_missing(self, stem: str, langs: List[str], url: str) -> Tuple[List[str], List[str]]:
        """Translate each downloaded "<stem>.<lang>-source" track into "<stem>.<lang>".

        Those are the tracks _SubtitleTrackFilter fetched for languages
        the video has no track in. Each source file is deleted
        afterwards, translated or not. Returns the languages
        translated, and those whose translation failed.
        """
        translated: List[str] = []
        failed: List[str] = []
        for lang in langs:
            source = existing_subtitle_file(self.destination, stem, lang + TRANSLATION_SOURCE_SUFFIX)
            if source is None:
                continue
            try:
                cancelled = self.cancel_event is not None and self.cancel_event.is_set()
                if not cancelled and existing_subtitle_file(self.destination, stem, lang) is None:
                    target = self.destination / f"{stem}.{lang}{source.suffix}"
                    translate_subtitle_file(source, target, lang, cancel_event=self.cancel_event)
                    translated.append(lang)
            except (TranslationError, OSError) as exc:
                logger.warning("Translating subtitles to %r failed (%s) | url=%s", lang, exc, url)
                failed.append(lang)
            finally:
                try:
                    source.unlink()
                except OSError:
                    pass
        return translated, failed

    def _existing_subtitle_files(self, stem: str) -> Dict[str, Path]:
        """The requested languages' subtitle files already on disk for ``stem``, in request order."""
        files: Dict[str, Path] = {}
        for lang in self.subtitle_langs:
            path = existing_subtitle_file(self.destination, stem, lang)
            if path is not None:
                files[lang] = path
        return files

    def download_many(
        self,
        video_urls: List[Optional[str]],
        metadatas: List[Dict[str, Any]],
        stop_on_first_failure: bool = False,
        concurrency: int = 1,
        playlist_positions: Optional[List[Optional[int]]] = None,
    ) -> DownloadRunResult:
        """Download a sequence of videos (used for playlists).

        A failure on one item does not stop the rest unless
        ``stop_on_first_failure`` is True (which then also sets
        ``cancel_event`` if one was provided, so an already-downloading
        item's progress hook can stop it rather than just preventing new
        ones from starting).

        ``playlist_positions`` (aligned with ``video_urls``, ``None``
        where unused) selects items by position for sites that give
        every entry the same URL -- see :func:`app.service.playlist_positions`.

        ``concurrency == 1`` (the default) downloads strictly in order,
        exactly as before -- deterministic and gentle on sites that
        rate-limit. ``concurrency > 1`` downloads that many items at
        once via a thread pool; results are still returned in original
        order regardless of completion order. Each item gets its own
        ``yt_dlp.YoutubeDL`` instance (download_one already does this) --
        required, not just safer, since a YoutubeDL instance owns
        mutable per-download state (cookiejar, extractor instances,
        counters) and isn't safe to share across threads.
        """
        total = len(video_urls)
        run_result = DownloadRunResult(destination=self.destination)
        positions: List[Optional[int]] = list(playlist_positions or []) + [None] * total

        def record(result: VideoResult) -> None:
            if result.skipped:
                run_result.skipped += 1
            elif result.success:
                run_result.downloaded += 1
            else:
                run_result.failed += 1
                if stop_on_first_failure and self.cancel_event is not None:
                    self.cancel_event.set()

        if concurrency <= 1:
            for i, (url, meta) in enumerate(zip(video_urls, metadatas), start=1):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    break
                result = self.download_one(url, i, total, meta, positions[i - 1])
                run_result.results.append(result)
                record(result)
                if not result.success and not result.skipped and stop_on_first_failure:
                    break
            return run_result

        results: Dict[int, VideoResult] = {}
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {}
            for i, (url, meta) in enumerate(zip(video_urls, metadatas), start=1):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    break
                futures[executor.submit(self.download_one, url, i, total, meta, positions[i - 1])] = i

            for future in as_completed(futures):
                result = future.result()
                results[result.index] = result
                record(result)

        run_result.results = [results[i] for i in sorted(results)]
        return run_result
