"""Auto Detect must decide from the whole text, not from its first known character."""

import sys
import types
import unittest
from unittest.mock import Mock, patch

from support.repository_modules import repository_importer


class SharedScriptDetectionTests(unittest.TestCase):
    def setUp(self):
        self.langid = types.ModuleType("langid")
        self.langid.rank = Mock(return_value=[])
        self.langid.classify = Mock(return_value=("en", 0.0))
        self.langid.set_languages = Mock(side_effect=AssertionError("set_languages changes shared state"))
        self.enterContext(patch.dict(sys.modules, {"langid": self.langid}))
        self.module = repository_importer(self)("utils.language_detect")
        self.detect = self.module.detect_source_lang_code

    def assert_codes(self, cases):
        for expected, text in cases:
            with self.subTest(expected=expected, text=text):
                self.assertEqual(self.detect(text), expected)

    def rank(self, **scores):
        self.langid.rank.return_value = sorted(scores.items(), key=lambda item: -item[1])

    def margin(self):
        return self.module._SHARED_SCRIPT_MARGIN

    def test_japanese_that_starts_with_kanji(self):
        self.assert_codes([
            ("ja", "日本語の文章を翻訳してください。"), ("ja", "東京は今日も雨です。"),
            ("ja", "これは日本語の文章です。"), ("ja", "カタカナ"),
        ])

    def test_chinese_that_quotes_kana_stays_chinese(self):
        self.assert_codes([
            ("zh", "这个产品名称里的「の」字是日语中的助词，意思类似中文的“的”。"),
            ("zh_Hant", "這款飲料包裝上寫著一個「の」字，許多顧客都覺得很有特色。"),
            ("zh", "阿尔伯特・爱因斯坦是一位著名的物理学家。"),
            ("zh", "・中文内容"),
        ])

    def test_the_dominant_script_wins_and_a_tie_goes_to_the_first(self):
        self.assert_codes([
            ("ru", "π примерно равно трём, и это знают все школьники."),
            ("zh", "α 版本的软件已经发布给测试人员使用"),
            ("ru", "да 世界"),
            ("zh", "世界 да"),
            ("ko", "안녕하세요 world"),
        ])

    def test_distinctive_letters_decide_without_langid(self):
        with patch.dict(sys.modules, {"langid": None}):
            self.assert_codes([
                ("uk", "Це український текст, який потрібно перекласти."),
                ("sr", "Молим вас да преведете овај документ."),
                ("ur", "یہ اردو کا متن ہے جس کا ترجمہ کرنا ہے۔"),
                ("ur", "بہت شکریہ"),
                ("ur", "پاکستان کے گاؤں میں لڑکے کھیلتے ہیں۔"),
                ("fa", "این یک متن فارسی است که باید ترجمه شود."),
                ("mr", "शाळा आणि महाविद्यालय"),
                # Scripts with no distinctive letter keep their default.
                ("ru", "Това е български текст."),
                ("ar", "هذا نص عربي."),
                ("hi", "नेपाली पाठ"),
            ])

    def test_one_quoted_foreign_letter_does_not_change_the_language(self):
        russian = "Мы долго гуляли по старому городу и вспоминали, как прошлым летом ездили в Київ к друзьям на неделю."
        arabic = "قال الرجل إن المدينة القديمة جميلة جدا وإن الزوار يأتون إليها من كل مكان في العالم ليشاهدوا گ الأثر."
        self.assert_codes([("ru", russian), ("ar", arabic)])

    def test_a_candidate_leaves_the_default_only_past_the_margin(self):
        text = "Това е текст без особени букви."
        self.rank(ru=-100.0, bg=-100.0 + self.margin())
        self.assertEqual(self.detect(text), "bg")
        self.rank(ru=-100.0, bg=-100.0 + self.margin() - 0.5)
        self.assertEqual(self.detect(text), "ru")
        self.rank(kk=500.0, ru=-100.0, bg=-101.0)
        self.assertEqual(self.detect(text), "ru")
        self.langid.set_languages.assert_not_called()

    def test_every_shared_script_ranks_only_its_own_candidates(self):
        for text, default, candidate in (
            ("Това е текст.", "ru", "sr"),
            ("هذا نص عربي.", "ar", "fa"),
            ("नेपाली पाठ।", "hi", "ne"),
        ):
            with self.subTest(candidate=candidate):
                self.rank(**{"en": 900.0, candidate: 50.0, default: 0.0})
                self.assertEqual(self.detect(text), candidate)

    def test_devanagari_words_and_endings_decide_without_ranking(self):
        self.assert_codes([
            ("hi", "यह किताब मेज़ पर है और वह नहीं है।"),
            ("mr", "हा मराठी मजकूर आहे ज्याचे भाषांतर करायचे आहे."),
            ("mr", "शहरातील रस्त्यांच्या कामाला सुरुवात"),
            ("ne", "यो नेपाली पाठ हो जसको अनुवाद गर्नुपर्छ।"),
            ("ne", "विद्यार्थीहरू विद्यालय जान्छन्।"),
        ])
        self.langid.rank.assert_not_called()

    def test_one_foreign_word_or_name_keeps_hindi(self):
        self.assert_codes([
            ("hi", "मराठी में आहे का मतलब है होता है।"),
            ("hi", "लोकमान्य टिळक एक महान नेता थे।"),
            ("hi", "नेपाली शब्द पनि का अर्थ भी होता है।"),
        ])

    def test_hindi_words_that_end_like_nepali_or_marathi_forms_do_not_count(self):
        for word in ("कुछ", "मलाई", "भलाई", "आपको", "सबको", "बच्चे", "बच्चा", "पहले", "खून", "जानवर", "आता", "केला", "केले"):
            with self.subTest(word=word):
                self.assertNotIn(self.module._detect_by_devanagari_words(word), ("mr", "ne"))

    def test_the_danda_ends_a_word_and_a_tie_is_left_to_ranking(self):
        self.assertEqual(self.module._detect_by_devanagari_words("घर जान्छ।"), "ne")
        self.assertEqual(self.module._detect_by_devanagari_words("ते घर आहे॥"), "mr")
        self.assertIsNone(self.module._detect_by_devanagari_words("आहे है"))
        self.rank(hi=0.0, mr=50.0, ne=0.0)
        self.assertEqual(self.detect("आहे है।"), "mr")

    def test_devanagari_is_ranked_only_for_text_that_ends_like_a_sentence(self):
        self.rank(hi=0.0, mr=50.0, ne=0.0)
        for label in ("राष्ट्रीय शिक्षा नीति लागू", "विश्व पर्यावरण दिवस समारोह:"):
            with self.subTest(label=label):
                self.assertEqual(self.detect(label), "hi")
        self.langid.rank.assert_not_called()
        for end in (".", "?", "!", "\u0964", "\u0965", '\u0964"', ".) ", "?\u201d\n"):
            with self.subTest(end=end):
                self.assertEqual(self.detect("शाखा सोमवारपासून सुरू होईल" + end), "mr")

    def test_a_sentence_without_hindi_words_needs_the_general_lead_too(self):
        # A smaller lead turned Hindi interface sentences into Nepali; there is none.
        text = "डोंगरावर बर्फ पडल्याने रस्ते।"
        self.rank(hi=0.0, mr=self.margin() - 0.5, ne=-9.0)
        self.assertEqual(self.detect(text), "hi")
        self.rank(hi=0.0, mr=self.margin(), ne=-9.0)
        self.assertEqual(self.detect(text), "mr")

    def test_a_ranking_error_or_an_incomplete_ranking_keeps_the_default(self):
        for failure in (Mock(side_effect=RuntimeError("synthetic")), Mock(return_value=[]),
                        Mock(return_value=[("bg", 10.0)])):
            with self.subTest(failure=failure), patch.object(self.langid, "rank", failure):
                self.assertEqual(self.detect("Това е текст."), "ru")
                failure.assert_called_once()

    def test_latin_text_still_uses_the_classifier(self):
        self.langid.classify.return_value = ("fr", -10.0)
        self.assertEqual(self.detect("Bonjour tout le monde"), "fr")
        self.langid.rank.assert_not_called()


if __name__ == "__main__":
    unittest.main()
