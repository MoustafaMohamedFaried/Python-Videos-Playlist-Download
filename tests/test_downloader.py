import copy
import functools
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yt_dlp
from yt_dlp.networking.exceptions import RequestError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.downloader import Downloader, VideoResult, _SubtitleTrackFilter
from app.formats import QualityChoice
from app.subtitles import subtitle_langs_pattern
from app.translate import TranslationError, translate_subtitle_file


class _FakeWorkDownloader(Downloader):
    """Downloader subclass with download_one faked out.

    Tests download_many's orchestration (ordering, concurrency,
    cancellation) without touching yt-dlp or the network -- the thing
    actually under test here is the ThreadPoolExecutor wiring in
    app/downloader.py, not yt-dlp itself.
    """

    def __init__(self, *args, delay: float = 0.05, fail_indices=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.delay = delay
        self.fail_indices = set(fail_indices)
        self.active = 0
        self.max_active = 0
        self.started_order = []
        self._lock = threading.Lock()

    def download_one(self, url, index, video_total, metadata, playlist_position=None):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.started_order.append(index)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1

        title = metadata.get("title", "")
        if index in self.fail_indices:
            return VideoResult(index=index, title=title, success=False, error="boom")
        return VideoResult(index=index, title=title, success=True, output_path=Path(f"/tmp/item{index}"))


def _make_downloader(cls=_FakeWorkDownloader, **kwargs):
    return cls(
        destination=Path("/tmp/ytdl_test_downloader"),
        quality=QualityChoice(label="best"),
        filename_mode="original",
        filename_pattern=None,
        **kwargs,
    )


class TestDownloadManySequential(unittest.TestCase):
    def test_downloads_in_order_one_at_a_time(self):
        d = _make_downloader(delay=0.02)
        urls = [f"https://example.com/{i}" for i in range(1, 6)]
        metas = [{"title": f"Item {i}"} for i in range(1, 6)]

        result = d.download_many(urls, metas, concurrency=1)

        self.assertEqual(d.max_active, 1)
        self.assertEqual(d.started_order, [1, 2, 3, 4, 5])
        self.assertEqual([r.index for r in result.results], [1, 2, 3, 4, 5])
        self.assertEqual(result.downloaded, 5)

    def test_stop_on_first_failure_halts_remaining_items(self):
        d = _make_downloader(delay=0.01, fail_indices={2})
        urls = [f"https://example.com/{i}" for i in range(1, 6)]
        metas = [{"title": f"Item {i}"} for i in range(1, 6)]

        result = d.download_many(urls, metas, concurrency=1, stop_on_first_failure=True)

        self.assertEqual([r.index for r in result.results], [1, 2])
        self.assertEqual(result.failed, 1)
        self.assertEqual(result.downloaded, 1)


class TestDownloadManyConcurrent(unittest.TestCase):
    def test_items_run_in_parallel(self):
        d = _make_downloader(delay=0.1)
        urls = [f"https://example.com/{i}" for i in range(1, 6)]
        metas = [{"title": f"Item {i}"} for i in range(1, 6)]

        result = d.download_many(urls, metas, concurrency=3)

        self.assertGreater(d.max_active, 1)
        self.assertLessEqual(d.max_active, 3)
        self.assertEqual(result.downloaded, 5)

    def test_results_are_returned_in_original_order_regardless_of_completion_order(self):
        # Later-indexed items finish first (shorter delay) to prove
        # ordering comes from a post-hoc sort, not completion order.
        d = _make_downloader(delay=0.0)
        d.download_one = lambda url, index, total, meta, playlist_position=None: (
            time.sleep(0.05 / index),  # higher index finishes sooner
            VideoResult(index=index, title="", success=True),
        )[1]
        urls = [f"https://example.com/{i}" for i in range(1, 6)]
        metas = [{"title": f"Item {i}"} for i in range(1, 6)]

        result = d.download_many(urls, metas, concurrency=5)

        self.assertEqual([r.index for r in result.results], [1, 2, 3, 4, 5])

    def test_stop_on_first_failure_sets_cancel_event(self):
        cancel_event = threading.Event()
        d = _make_downloader(delay=0.02, fail_indices={1}, cancel_event=cancel_event)
        urls = [f"https://example.com/{i}" for i in range(1, 4)]
        metas = [{"title": f"Item {i}"} for i in range(1, 4)]

        d.download_many(urls, metas, concurrency=3, stop_on_first_failure=True)

        self.assertTrue(cancel_event.is_set())

    def test_preset_cancel_event_skips_all_items(self):
        cancel_event = threading.Event()
        cancel_event.set()
        d = _make_downloader(cancel_event=cancel_event)
        urls = [f"https://example.com/{i}" for i in range(1, 4)]
        metas = [{"title": f"Item {i}"} for i in range(1, 4)]

        result = d.download_many(urls, metas, concurrency=3)

        self.assertEqual(result.results, [])
        self.assertEqual(d.started_order, [])


class TestProgressHookCancellation(unittest.TestCase):
    def test_hook_raises_download_cancelled_when_event_is_set(self):
        cancel_event = threading.Event()
        cancel_event.set()
        d = _make_downloader(cls=Downloader, cancel_event=cancel_event)
        hook = d._make_progress_hook(1, 1, "Title")
        with self.assertRaises(yt_dlp.utils.DownloadCancelled):
            hook({"status": "downloading"})

    def test_hook_does_not_raise_when_no_cancel_event(self):
        d = _make_downloader(cls=Downloader)
        hook = d._make_progress_hook(1, 1, "Title")
        hook({"status": "downloading"})  # must not raise


class TestDownloadOneErrorClassification(unittest.TestCase):
    """The one place mocking yt_dlp.YoutubeDL directly is justified:
    verifying download_one translates a raw yt-dlp DownloadError into
    the app's friendly, typed error message -- this is the only path
    that actually needs a real yt-dlp exception shape, which nothing
    else in the fixture-based test suite can produce without a real
    network call.
    """

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_private_video_error_is_classified(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.download.side_effect = yt_dlp.utils.DownloadError(
            "ERROR: Private video. Sign in if you've been granted access to this video"
        )
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            d = _make_downloader(cls=Downloader)
            d.destination = Path(tmp)
            result = d.download_one("https://example.com/v", 1, 1, {"title": "T"})

        self.assertFalse(result.success)
        self.assertIn("private", result.error.lower())

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_ffmpeg_missing_error_is_classified(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.download.side_effect = yt_dlp.utils.DownloadError(
            "ERROR: ffmpeg not found. Please install"
        )
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            d = _make_downloader(cls=Downloader)
            d.destination = Path(tmp)
            result = d.download_one("https://example.com/v", 1, 1, {"title": "T"})

        self.assertFalse(result.success)
        self.assertIn("ffmpeg", result.error.lower())


class TestBuildYdlOptsSubtitles(unittest.TestCase):
    def test_no_subtitles_requested_omits_subtitle_opts(self):
        d = _make_downloader(cls=Downloader)
        opts = d._build_ydl_opts(Path("/tmp/stem"), 1, 1, "Title")
        self.assertNotIn("writesubtitles", opts)
        self.assertIn("format", opts)

    def test_subtitle_langs_sets_write_flags(self):
        d = _make_downloader(cls=Downloader, subtitle_langs=["en", "ar"])
        opts = d._build_ydl_opts(Path("/tmp/stem"), 1, 1, "Title")
        self.assertTrue(opts["writesubtitles"])
        self.assertTrue(opts["writeautomaticsub"])
        # Patterns, so a site's "en-US" track still matches "en".
        self.assertEqual(
            opts["subtitleslangs"], [subtitle_langs_pattern("en"), subtitle_langs_pattern("ar")]
        )
        # Still downloads video/audio -- subtitles_only wasn't set.
        self.assertIn("format", opts)

    @patch("app.downloader.ffmpeg_available", return_value=True)
    def test_subtitle_conversion_runs_before_the_media_download(self, _ffmpeg):
        # The default (after-download) stage never runs when there's no
        # media download, which left subtitles-only files unconverted.
        d = _make_downloader(cls=Downloader, subtitle_langs=["en"], subtitles_only=True)
        opts = d._build_ydl_opts(Path("/tmp/stem"), 1, 1, "Title")
        convertor = next(pp for pp in opts["postprocessors"] if pp["key"] == "FFmpegSubtitlesConvertor")
        self.assertEqual(convertor["when"], "before_dl")

    def test_skip_media_override_fetches_only_subtitles(self):
        d = _make_downloader(cls=Downloader, subtitle_langs=["ar"])
        opts = d._build_ydl_opts(Path("/tmp/stem"), 1, 1, "Title", skip_media=True)
        self.assertTrue(opts["skip_download"])
        self.assertNotIn("format", opts)

    def test_playlist_position_selects_that_item_and_clears_noplaylist(self):
        # Sites that put several videos behind one URL (an Instagram
        # carousel post) can only be addressed by position, and
        # "noplaylist" would override that and take the first video.
        d = _make_downloader(cls=Downloader)
        opts = d._build_ydl_opts(Path("/tmp/stem"), 2, 3, "Title", playlist_position=2)
        self.assertEqual(opts["playlist_items"], "2")
        self.assertFalse(opts["noplaylist"])

    def test_without_playlist_position_noplaylist_stays_on(self):
        d = _make_downloader(cls=Downloader)
        opts = d._build_ydl_opts(Path("/tmp/stem"), 1, 1, "Title")
        self.assertTrue(opts["noplaylist"])
        self.assertNotIn("playlist_items", opts)

    def test_subtitles_only_skips_download_and_omits_format(self):
        d = _make_downloader(cls=Downloader, subtitle_langs=["en"], subtitles_only=True)
        opts = d._build_ydl_opts(Path("/tmp/stem"), 1, 1, "Title")
        self.assertTrue(opts["skip_download"])
        self.assertNotIn("format", opts)
        self.assertNotIn("merge_output_format", opts)

    def test_subtitles_only_ignores_audio_extraction_postprocessor(self):
        d = Downloader(
            destination=Path("/tmp/ytdl_test_downloader"),
            quality=QualityChoice(label="audio"),
            filename_mode="original",
            filename_pattern=None,
            subtitle_langs=["en"],
            subtitles_only=True,
        )
        opts = d._build_ydl_opts(Path("/tmp/stem"), 1, 1, "Title")
        keys = [pp["key"] for pp in opts.get("postprocessors", [])]
        self.assertNotIn("FFmpegExtractAudio", keys)


class TestSubtitleFetchRetry(unittest.TestCase):
    """A subtitle fetch failure for one language (e.g. a rate limit)
    aborts yt-dlp's entire download -- video included, since subtitles
    are fetched before the media file. download_one must retry without
    the failing language rather than losing the whole item.
    """

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_retries_without_failing_language_and_succeeds(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_ydl_cls.return_value = mock_instance

        calls = {"n": 0}

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)

            def fake_download(urls):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise yt_dlp.utils.DownloadError(
                        "Unable to download video subtitles for 'ar': HTTP Error 429: Too Many Requests"
                    )
                (destination / "Title.en.srt").write_text("subtitle")

            mock_instance.download.side_effect = fake_download

            d = _make_downloader(cls=Downloader, subtitle_langs=["en", "ar"])
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(result.warning, "Downloading the Arabic subtitles failed; try again later.")

        second_call_opts = mock_ydl_cls.call_args_list[1].args[0]
        self.assertEqual(second_call_opts["subtitleslangs"], [subtitle_langs_pattern("en")])

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_failing_translation_source_drops_its_language(self, mock_ydl_cls):
        # "ar-source" is the track Arabic would be translated from.
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            attempts = iter([
                yt_dlp.utils.DownloadError(
                    "Unable to download video subtitles for 'ar-source': HTTP Error 429: Too Many Requests"
                ),
                None,
            ])

            def fake_download(urls):
                error = next(attempts)
                if error:
                    raise error
                (destination / "Title.mp4").write_bytes(b"video")

            mock_instance.download.side_effect = fake_download
            d = _make_downloader(cls=Downloader, subtitle_langs=["ar"])
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        self.assertEqual(result.warning, "Downloading the Arabic subtitles failed; try again later.")
        self.assertNotIn("subtitleslangs", mock_ydl_cls.call_args_list[1].args[0])

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_failed_impersonation_retries_subtitles_without_it(self, mock_ydl_cls):
        # The reported error: yt-dlp raises it as a bare RequestError,
        # which used to escape and end the whole playlist job.
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            calls = {"n": 0}

            def fake_download(urls):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RequestError(
                        'Impersonate target "" is not available. See --list-impersonate-targets for '
                        "available targets. This request requires browser impersonation, however you "
                        "may be missing dependencies required to support this target."
                    )
                (destination / "Title.en.srt").write_text("s")

            mock_instance.download.side_effect = fake_download
            d = _make_downloader(cls=Downloader, subtitle_langs=["en"], subtitles_only=True)
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        filters = [c.args[0] for c in mock_instance.add_post_processor.call_args_list]
        self.assertEqual([f._impersonate for f in filters], [True, False])

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_other_request_error_fails_only_this_item(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.download.side_effect = RequestError("Unsupported url scheme")
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            d = _make_downloader(cls=Downloader, subtitle_langs=["en"])
            d.destination = Path(tmp)
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})  # must not raise

        self.assertFalse(result.success)
        self.assertEqual(mock_instance.download.call_count, 1)

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_unrelated_download_error_is_not_retried(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.download.side_effect = yt_dlp.utils.DownloadError(
            "ERROR: Private video. Sign in if you've been granted access to this video"
        )
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            d = _make_downloader(cls=Downloader, subtitle_langs=["en"])
            d.destination = Path(tmp)
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertFalse(result.success)
        self.assertEqual(mock_instance.download.call_count, 1)
        self.assertIn("private", result.error.lower())

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_no_subtitles_requested_never_enters_retry_path(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.download.return_value = None
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            d = _make_downloader(cls=Downloader)
            d.destination = Path(tmp)
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        self.assertIsNone(result.warning)
        self.assertEqual(mock_instance.download.call_count, 1)


class TestDownloadOneSubtitlesOnly(unittest.TestCase):
    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_success_when_subtitle_file_lands_on_disk(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            d = _make_downloader(cls=Downloader, subtitle_langs=["en"], subtitles_only=True)
            d.destination = destination

            def fake_download(urls):
                (destination / "Title.en.srt").write_bytes(b"1\n00:00:00,000 --> 00:00:01,000\nHi\n")

            mock_instance.download.side_effect = fake_download

            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        self.assertEqual(result.output_path.name, "Title.en.srt")

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_video_without_the_language_is_skipped_not_failed(self, mock_ydl_cls):
        # The reported bug: asking for Arabic subtitles of a video that
        # has none must not come back as an error.
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.download.return_value = None
        mock_ydl_cls.return_value = mock_instance

        events = []
        with tempfile.TemporaryDirectory() as tmp:
            d = _make_downloader(
                cls=Downloader, subtitle_langs=["ar"], subtitles_only=True, progress_callback=events.append
            )
            d.destination = Path(tmp)
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        self.assertTrue(result.skipped)
        self.assertIsNone(result.error)
        self.assertEqual(result.warning, "No Arabic subtitles for this video.")
        # Still counted as done, so a playlist's progress reaches N/N.
        self.assertEqual([e.status for e in events], ["finished"])

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_only_the_missing_language_is_noted(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            mock_instance.download.side_effect = lambda urls: (destination / "Title.en.srt").write_text("s")
            d = _make_downloader(cls=Downloader, subtitle_langs=["en", "ar"], subtitles_only=True)
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        self.assertFalse(result.skipped)
        self.assertEqual(result.output_path.name, "Title.en.srt")
        self.assertEqual(result.warning, "No Arabic subtitles for this video.")

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_failed_fetch_of_the_only_language_is_a_failure(self, mock_ydl_cls):
        # Unlike a missing language, a fetch that errored is worth
        # reporting: the subtitles exist and a retry may get them.
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.download.side_effect = yt_dlp.utils.DownloadError(
            "Unable to download video subtitles for 'en': HTTP Error 429: Too Many Requests"
        )
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            d = _make_downloader(cls=Downloader, subtitle_langs=["en"], subtitles_only=True)
            d.destination = Path(tmp)
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertFalse(result.success)
        self.assertEqual(result.error, "Downloading the English subtitles failed; try again later.")
        # Nothing left to fetch after dropping it -- no pointless second run.
        self.assertEqual(mock_instance.download.call_count, 1)

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_track_filter_is_registered_before_download(self, mock_ydl_cls):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_ydl_cls.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmp:
            d = _make_downloader(cls=Downloader, subtitle_langs=["en", "ar"], subtitles_only=True)
            d.destination = Path(tmp)
            d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        pp, = mock_instance.add_post_processor.call_args.args
        self.assertIsInstance(pp, _SubtitleTrackFilter)
        self.assertEqual(mock_instance.add_post_processor.call_args.kwargs, {"when": "pre_process"})


# A caption URL on a local port nothing listens on: if anything tried to
# fetch one of these tracks it would fail at once, never reach a server.
_CAPTION_URL = "http://127.0.0.1:9/api/timedtext?v=abc&lang=en"
_SRT = "1\n00:00:00,000 --> 00:00:01,000\nHello\n"


def _caption(url=_CAPTION_URL, data=_SRT):
    # "data" lets yt-dlp write the track without fetching it.
    return [{"ext": "srt", "url": url, "data": data, "name": "Caption"}]


class _OfflineYoutubeDL(yt_dlp.YoutubeDL):
    """The real yt-dlp pipeline, fed a canned info dict instead of extracting one."""

    info = {}

    def download(self, url_list):
        self.process_ie_result(copy.deepcopy(self.info), download=True)
        return 0


def _fake_translate(text, lang):
    return "\n".join(f"[{lang}] {line}" for line in text.split("\n"))


class TestSubtitleSelectionWithRealYtdlp(unittest.TestCase):
    """End-to-end through yt-dlp's own subtitle selection and writing.

    Guards the assumption the fix rests on: a "pre_process"
    postprocessor runs after yt-dlp picks subtitle tracks but before it
    fetches them. Shaped like the real YouTube video from the bug
    report -- English captions, and "Arabic" only as a machine
    translation, which YouTube answers with HTTP 429. The translator
    is faked; the file translation around it is real.
    """

    INFO = {
        "id": "abc",
        "title": "Title",
        "extractor": "youtube",
        "extractor_key": "Youtube",
        "webpage_url": "https://www.youtube.com/watch?v=abc",
        "formats": [{"format_id": "18", "url": "http://127.0.0.1:9/video.mp4", "ext": "mp4"}],
        "subtitles": {"en-US": _caption()},
        "automatic_captions": {
            "en": _caption(),
            "en-orig": _caption(),
            "ar": _caption(url=_CAPTION_URL + "&tlang=ar", data=None),
        },
    }

    def _download(self, destination, langs, info=None, translate=_fake_translate):
        offline = type("Offline", (_OfflineYoutubeDL,), {"info": info or self.INFO})
        translate_file = functools.partial(translate_subtitle_file, translate=translate)
        with patch("app.downloader.yt_dlp.YoutubeDL", offline), patch(
            "app.downloader.translate_subtitle_file", translate_file
        ):
            d = _make_downloader(cls=Downloader, subtitle_langs=langs, subtitles_only=True)
            d.destination = destination
            return d.download_one("https://www.youtube.com/watch?v=abc", 1, 1, {"title": "Title"})

    def test_arabic_is_translated_instead_of_fetched_from_youtube(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            result = self._download(destination, ["en", "ar"])
            files = sorted(p.name for p in destination.iterdir())
            arabic = (destination / "Title.ar.srt").read_text(encoding="utf-8")

        self.assertTrue(result.success)
        # Not "failed to download": YouTube's translation was dropped
        # before yt-dlp tried to fetch it.
        self.assertEqual(result.warning, "The Arabic subtitles are machine-translated.")
        # The regional manual track is saved under the plain code, and
        # the copy fetched for translating is gone.
        self.assertEqual(files, ["Title.ar.srt", "Title.en.srt"])
        self.assertEqual(arabic, "1\n00:00:00,000 --> 00:00:01,000\n[ar] Hello\n")

    def test_arabic_only_request_is_translated_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            result = self._download(destination, ["ar"])
            files = sorted(p.name for p in destination.iterdir())

        self.assertTrue(result.success)
        self.assertEqual(result.output_path.name, "Title.ar.srt")
        self.assertEqual(files, ["Title.ar.srt"])

    def test_failed_translation_is_reported_and_cleaned_up(self):
        def refuse(text, lang):
            raise TranslationError("HTTP 429")

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            result = self._download(destination, ["ar"], translate=refuse)
            files = sorted(p.name for p in destination.iterdir())

        self.assertFalse(result.success)
        self.assertEqual(result.error, "Translating the Arabic subtitles failed; try again later.")
        self.assertEqual(files, [])

    def test_filter_can_drop_the_impersonation_flag(self):
        info = copy.deepcopy(self.INFO)
        info["subtitles"]["en-US"][0]["impersonate"] = True
        info["requested_subtitles"] = {"en-US": info["subtitles"]["en-US"][0]}
        _, kept = _SubtitleTrackFilter(["en"]).run(copy.deepcopy(info))
        _, stripped = _SubtitleTrackFilter(["en"], impersonate=False).run(copy.deepcopy(info))
        self.assertTrue(kept["requested_subtitles"]["en"]["impersonate"])
        self.assertNotIn("impersonate", stripped["requested_subtitles"]["en"])

    def test_video_without_any_subtitles_is_skipped_with_a_note(self):
        info = dict(self.INFO, subtitles={}, automatic_captions={})
        with tempfile.TemporaryDirectory() as tmp:
            result = self._download(Path(tmp), ["ar"], info=info)

        self.assertTrue(result.skipped)
        self.assertEqual(result.warning, "No Arabic subtitles for this video.")


class TestExistingFilesWithSubtitles(unittest.TestCase):
    def _mock_ydl(self, mock_ydl_cls, on_download=None):
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.download.side_effect = on_download
        mock_ydl_cls.return_value = mock_instance
        return mock_instance

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_existing_video_still_gets_its_missing_subtitles(self, mock_ydl_cls):
        # Adding subtitles to a playlist downloaded earlier: "skip" must
        # skip the videos, not the subtitles.
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            (destination / "Title.mp4").write_bytes(b"video")
            self._mock_ydl(mock_ydl_cls, lambda urls: (destination / "Title.en.srt").write_text("s"))
            d = _make_downloader(cls=Downloader, subtitle_langs=["en"])
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        self.assertFalse(result.skipped)
        self.assertEqual(result.output_path.name, "Title.mp4")
        opts = mock_ydl_cls.call_args.args[0]
        self.assertTrue(opts["skip_download"])  # the video isn't downloaded again

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_only_missing_languages_are_fetched(self, mock_ydl_cls):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            (destination / "Title.en.srt").write_text("s")
            self._mock_ydl(mock_ydl_cls, lambda urls: (destination / "Title.ar.srt").write_text("s"))
            d = _make_downloader(cls=Downloader, subtitle_langs=["en", "ar"], subtitles_only=True)
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.success)
        self.assertEqual(mock_ydl_cls.call_args.args[0]["subtitleslangs"], [subtitle_langs_pattern("ar")])

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_existing_video_without_the_language_is_skipped_with_a_note(self, mock_ydl_cls):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            (destination / "Title.mp4").write_bytes(b"video")
            self._mock_ydl(mock_ydl_cls)
            d = _make_downloader(cls=Downloader, subtitle_langs=["ar"])
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.skipped)
        self.assertEqual(result.output_path.name, "Title.mp4")
        self.assertEqual(result.warning, "No Arabic subtitles for this video.")

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_everything_present_is_skipped_without_downloading(self, mock_ydl_cls):
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            (destination / "Title.mp4").write_bytes(b"video")
            (destination / "Title.en.srt").write_text("s")
            self._mock_ydl(mock_ydl_cls)
            d = _make_downloader(cls=Downloader, subtitle_langs=["en"], progress_callback=events.append)
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})

        self.assertTrue(result.skipped)
        mock_ydl_cls.assert_not_called()
        self.assertEqual([e.status for e in events], ["finished"])

    @patch("app.downloader.yt_dlp.YoutubeDL")
    def test_overwrite_replaces_the_subtitle_files_too(self, mock_ydl_cls):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            (destination / "Title.en.srt").write_text("old")
            self._mock_ydl(mock_ydl_cls, lambda urls: (destination / "Title.en.srt").write_text("new"))
            d = _make_downloader(
                cls=Downloader, subtitle_langs=["en"], subtitles_only=True, existing_file_behavior="overwrite"
            )
            d.destination = destination
            result = d.download_one("https://example.com/v", 1, 1, {"title": "Title"})
            content = (destination / "Title.en.srt").read_text()

        self.assertTrue(result.success)
        self.assertEqual(content, "new")
        self.assertEqual(mock_ydl_cls.call_args.args[0]["subtitleslangs"], [subtitle_langs_pattern("en")])


if __name__ == "__main__":
    unittest.main()
