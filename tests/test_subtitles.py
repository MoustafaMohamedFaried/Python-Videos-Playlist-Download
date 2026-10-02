import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.subtitles import (
    all_subtitle_options,
    available_subtitle_options,
    language_names,
    parse_subtitle_langs,
    pick_subtitle_tracks,
    subtitle_langs_pattern,
)
from app.validators import ValidationError

CAPTION_URL = "https://www.youtube.com/api/timedtext?v=abc&lang=en&fmt=srt"


def _track(name, url=CAPTION_URL, ext="srt"):
    return [{"name": name, "ext": ext, "url": url}]


def _translated(name, tlang):
    # How YouTube lists a machine translation of a caption track.
    return _track(name, url=f"{CAPTION_URL}&tlang={tlang}")


# Shaped like a real YouTube video with only English captions: every
# other language is a machine translation of the English track.
ENGLISH_ONLY_VIDEO = {
    "subtitles": {"en": _track("English")},
    "automatic_captions": {
        "en": _track("English"),
        "en-orig": _track("English (Original)"),
        "ar": _translated("Arabic", "ar"),
        "fr": _translated("French", "fr"),
    },
}


class TestAvailableSubtitleOptions(unittest.TestCase):
    def _menu(self, info):
        return [(o.lang, o.label, o.auto_only, o.translated) for o in available_subtitle_options(info)]

    def test_manual_subtitles_labeled_without_qualification(self):
        info = {"subtitles": {"en": _track("English"), "ar": _track("Arabic")}, "automatic_captions": {}}
        self.assertEqual(
            self._menu(info), [("en", "English", False, False), ("ar", "Arabic", False, False)]
        )

    def test_auto_only_language_is_marked(self):
        info = {"subtitles": {}, "automatic_captions": {"ar": _track("Arabic")}}
        self.assertIn(("ar", "Arabic (auto-generated)", True, False), self._menu(info))

    def test_manual_track_preferred_when_language_has_both(self):
        info = {"subtitles": {"en": _track("English")}, "automatic_captions": {"en": _track("English")}}
        self.assertEqual(self._menu(info)[0], ("en", "English", False, False))

    def test_arabic_is_offered_as_translated_for_an_english_only_video(self):
        # The request: Arabic always available, even for a video whose
        # only "Arabic" is YouTube's own (unfetchable) translation.
        self.assertEqual(
            self._menu(ENGLISH_ONLY_VIDEO),
            [("en", "English", False, False), ("ar", "Arabic (auto-translated)", True, True)],
        )

    def test_english_is_offered_as_translated_for_an_arabic_only_video(self):
        info = {"subtitles": {"ar": _track("Arabic")}}
        self.assertEqual(self._menu(info)[0], ("en", "English (auto-translated)", True, True))

    def test_only_english_and_arabic_are_offered(self):
        info = {"subtitles": {"fr": _track("French"), "de": _track("German"), "ar": _track("Arabic")}}
        self.assertEqual([o.lang for o in available_subtitle_options(info)], ["en", "ar"])

    def test_live_chat_is_not_something_to_translate(self):
        info = {"subtitles": {"live_chat": [{"ext": "json", "url": "https://example.com/chat"}]}}
        self.assertEqual(available_subtitle_options(info), [])

    def test_english_is_listed_before_arabic(self):
        info = {"subtitles": {"ar": _track("Arabic")}, "automatic_captions": {"en": _track("English")}}
        options = available_subtitle_options(info)
        self.assertEqual([o.lang for o in options], ["en", "ar"])

    def test_regional_and_three_letter_codes_count(self):
        info = {"subtitles": {"en-US": _track("English (US)"), "ara": _track("Arabic")}}
        options = available_subtitle_options(info)
        self.assertEqual([o.label for o in options], ["English", "Arabic"])

    def test_no_subtitle_data_returns_empty(self):
        self.assertEqual(available_subtitle_options({}), [])


class TestAllSubtitleOptions(unittest.TestCase):
    def test_offers_english_and_arabic(self):
        self.assertEqual([(o.lang, o.label) for o in all_subtitle_options()], [("en", "English"), ("ar", "Arabic")])


class TestParseSubtitleLangs(unittest.TestCase):
    def test_normalizes_case_whitespace_and_duplicates(self):
        self.assertEqual(parse_subtitle_langs([" EN", "ar", "en", ""]), ["en", "ar"])

    def test_other_language_is_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            parse_subtitle_langs(["en", "es"])
        self.assertIn("'es'", str(ctx.exception))
        self.assertIn("ar (Arabic)", str(ctx.exception))

    def test_empty_means_no_subtitles(self):
        self.assertEqual(parse_subtitle_langs([]), [])


class TestLanguageNames(unittest.TestCase):
    def test_joins_names(self):
        self.assertEqual(language_names(["ar"]), "Arabic")
        self.assertEqual(language_names(["en", "ar"]), "English or Arabic")
        self.assertEqual(language_names(["en", "ar"], "and"), "English and Arabic")


class TestSubtitleLangsPattern(unittest.TestCase):
    """yt-dlp fullmatches subtitleslangs entries as case-insensitive regexes."""

    def _matches(self, lang, key):
        return re.fullmatch(subtitle_langs_pattern(lang), key, re.I) is not None

    def test_matches_every_track_in_the_language(self):
        for key in ("en", "EN", "en-US", "en_GB", "en-orig", "eng"):
            self.assertTrue(self._matches("en", key), key)

    def test_does_not_match_other_languages(self):
        for key in ("ar", "es", "enm", "de-en", "live_chat"):
            self.assertFalse(self._matches("en", key), key)


class TestPickSubtitleTracks(unittest.TestCase):
    def test_replaces_a_machine_translation_with_the_track_to_translate(self):
        # YouTube's own "ar" (tlang=ar) is never fetched; the manual
        # English track is fetched as "ar-source" to translate instead.
        info = dict(ENGLISH_ONLY_VIDEO)
        info["requested_subtitles"] = {
            "en": {"ext": "srt", "url": CAPTION_URL},
            "en-orig": {"ext": "srt", "url": CAPTION_URL},
            "ar": {"ext": "srt", "url": f"{CAPTION_URL}&tlang=ar"},
        }
        picked = pick_subtitle_tracks(info, ["en", "ar"])
        self.assertEqual(list(picked), ["en", "ar-source"])
        self.assertNotIn("tlang", picked["ar-source"]["url"])

    def test_translation_source_prefers_manual_then_english(self):
        info = {
            "subtitles": {"fr": _track("French", url=CAPTION_URL + "&lang=fr"), "en": _track("English")},
            "automatic_captions": {"de": _track("German", url=CAPTION_URL + "&lang=de")},
            "requested_subtitles": {},
        }
        self.assertEqual(pick_subtitle_tracks(info, ["ar"]), {"ar-source": info["subtitles"]["en"][0]})

    def test_translation_source_format_prefers_srt(self):
        formats = [
            {"ext": "vtt", "url": CAPTION_URL + "&fmt=vtt"},
            {"ext": "srt", "url": CAPTION_URL},
            {"ext": "json3", "url": CAPTION_URL + "&fmt=json3"},
        ]
        info = {"subtitles": {"en": formats}, "requested_subtitles": {}}
        self.assertEqual(pick_subtitle_tracks(info, ["ar"])["ar-source"]["ext"], "srt")

    def test_rekeys_a_regional_track_to_the_requested_code(self):
        # So it's saved as "<name>.en.srt", not "<name>.en-US.srt".
        chosen = {"ext": "srt", "url": CAPTION_URL}
        info = {
            "subtitles": {"en-US": _track("English (US)")},
            "requested_subtitles": {"en-US": chosen},
        }
        self.assertEqual(pick_subtitle_tracks(info, ["en"]), {"en": chosen})

    def test_prefers_manual_track_over_auto_generated(self):
        manual = {"ext": "srt", "url": CAPTION_URL + "&kind=manual"}
        info = {
            "subtitles": {"ar-EG": _track("Arabic (Egypt)")},
            "automatic_captions": {"ar": _track("Arabic")},
            "requested_subtitles": {"ar-EG": manual, "ar": {"ext": "srt", "url": CAPTION_URL}},
        }
        self.assertEqual(pick_subtitle_tracks(info, ["ar"]), {"ar": manual})

    def test_video_without_any_subtitles_gets_nothing(self):
        info = {"subtitles": {}, "automatic_captions": {}, "requested_subtitles": None}
        self.assertEqual(pick_subtitle_tracks(info, ["en", "ar"]), {})


if __name__ == "__main__":
    unittest.main()
