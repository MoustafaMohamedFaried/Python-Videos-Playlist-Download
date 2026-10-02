import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import translate as translate_module
from app.translate import TranslationError, google_translate, translate_lines, translate_subtitle_file


def _tag(text, lang):
    return "\n".join(f"<{lang}>{line}" for line in text.split("\n"))


class TestTranslateLines(unittest.TestCase):
    def test_translations_stay_on_their_own_line(self):
        self.assertEqual(translate_lines(["one", "two"], "ar", _tag), ["<ar>one", "<ar>two"])

    def test_long_input_is_sent_in_batches(self):
        calls = []

        def counting(text, lang):
            calls.append(text)
            return text

        lines = ["x" * 100] * 100  # ~10k characters
        self.assertEqual(translate_lines(lines, "ar", counting), lines)
        self.assertGreater(len(calls), 1)
        self.assertTrue(all(len(text) <= 4000 for text in calls))

    def test_batch_that_loses_a_line_is_split_until_it_lines_up(self):
        # A translator that merges the first two lines of any batch
        # longer than one line -- each line must still get its own
        # translation once batches are small enough.
        def merging(text, lang):
            lines = text.split("\n")
            if len(lines) > 1:
                lines = [lines[0] + " " + lines[1]] + lines[2:]
            return "\n".join(f"<{lang}>{line}" for line in lines)

        self.assertEqual(translate_lines(["a", "b", "c"], "ar", merging), ["<ar>a", "<ar>b", "<ar>c"])


class TestTranslateSubtitleFile(unittest.TestCase):
    def _translate(self, content, name="Title.ar-source.srt", **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / name
            source.write_text(content, encoding="utf-8")
            target = Path(tmp) / "Title.ar.srt"
            translate_subtitle_file(source, target, "ar", translate=kwargs.get("translate", _tag))
            leftovers = sorted(p.name for p in Path(tmp).iterdir())
            return target.read_text(encoding="utf-8"), leftovers

    def test_srt_keeps_numbers_and_timings(self):
        srt = (
            "1\n00:00:01,000 --> 00:00:02,000\nHello\nworld\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nBye\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\n"
        )
        result, _ = self._translate(srt)
        self.assertEqual(
            result,
            "1\n00:00:01,000 --> 00:00:02,000\n<ar>Hello world\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\n<ar>Bye\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\n",
        )

    def test_vtt_header_is_copied_unchanged(self):
        vtt = "WEBVTT\nKind: captions\n\n00:00:01.000 --> 00:00:02.000\nHello\n"
        result, _ = self._translate(vtt, name="Title.ar-source.vtt")
        self.assertEqual(result, "WEBVTT\nKind: captions\n\n00:00:01.000 --> 00:00:02.000\n<ar>Hello\n")

    def test_windows_line_endings_and_bom(self):
        result, _ = self._translate("﻿1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\n")
        self.assertEqual(result, "1\n00:00:01,000 --> 00:00:02,000\n<ar>Hello\n")

    def test_failure_leaves_no_partial_target(self):
        def refuse(text, lang):
            raise TranslationError("HTTP 429")

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "Title.ar-source.srt"
            source.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n", encoding="utf-8")
            with self.assertRaises(TranslationError):
                translate_subtitle_file(source, Path(tmp) / "Title.ar.srt", "ar", translate=refuse)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["Title.ar-source.srt"])


class TestGoogleTranslate(unittest.TestCase):
    """The HTTP exchange, with curl_cffi's post() and every wait faked out."""

    def setUp(self):
        # A fresh pacer per test (no leftover cooldown), and waits
        # recorded instead of slept.
        self.waits = []
        patches = [
            patch.object(translate_module, "_pacer", translate_module._Pacer(interval=1.0)),
            patch.object(translate_module, "_wait", lambda seconds, cancel_event: self.waits.append(seconds)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _response(self, status, payload=None):
        response = MagicMock()
        response.status_code = status
        response.json.return_value = payload
        return response

    @patch("curl_cffi.requests.post")
    def test_joins_the_translated_segments(self, post):
        post.return_value = self._response(200, [[["مرحبا\n", "Hello\n"], ["وداعا", "Bye"]], None, "en"])
        self.assertEqual(google_translate("Hello\nBye", "ar"), "مرحبا\nوداعا")
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["params"]["tl"], "ar")
        self.assertEqual(kwargs["data"], {"q": "Hello\nBye"})
        self.assertEqual(kwargs["impersonate"], "chrome")

    @patch("curl_cffi.requests.post")
    def test_requests_are_spaced_out(self, post):
        post.return_value = self._response(200, [[["مرحبا", "Hello"]]])
        google_translate("Hello", "ar")
        google_translate("Hello", "ar")
        self.assertEqual(self.waits[0], 0)
        self.assertAlmostEqual(self.waits[1], 1.0, delta=0.1)

    @patch("curl_cffi.requests.post")
    def test_rate_limit_cools_down_then_retries(self, post):
        post.side_effect = [self._response(429), self._response(200, [[["مرحبا", "Hello"]]])]
        self.assertEqual(google_translate("Hello", "ar"), "مرحبا")
        self.assertAlmostEqual(self.waits[1], translate_module._COOLDOWNS[0], delta=0.1)

    @patch("curl_cffi.requests.post")
    def test_gives_up_after_repeated_rate_limits_and_refuses_for_a_while(self, post):
        post.return_value = self._response(429)
        with self.assertRaises(TranslationError) as ctx:
            google_translate("Hello", "ar")
        self.assertIn("429", str(ctx.exception))
        self.assertEqual(post.call_count, len(translate_module._COOLDOWNS) + 1)

        # The next file fails at once instead of sitting through the
        # cooldowns again.
        with self.assertRaises(TranslationError):
            google_translate("Hello", "ar")
        self.assertEqual(post.call_count, len(translate_module._COOLDOWNS) + 1)

    @patch("curl_cffi.requests.post")
    def test_client_error_is_not_retried(self, post):
        post.return_value = self._response(400)
        with self.assertRaises(TranslationError):
            google_translate("Hello", "ar")
        self.assertEqual(post.call_count, 1)


class TestCancellableWait(unittest.TestCase):
    def test_cancel_interrupts_a_wait(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(TranslationError):
            translate_module._wait(60, cancel)


if __name__ == "__main__":
    unittest.main()
