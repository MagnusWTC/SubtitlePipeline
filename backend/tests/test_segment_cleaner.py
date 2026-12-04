import unittest

from app.segment_cleaner import clean_segments, compress_repetitions, has_spoken_text


class TestSegmentCleaner(unittest.TestCase):
    def test_repetition_keeps_dialogue_and_time(self):
        segments = [{"start": 325.665, "end": 353.401,
                     "text": "え?なになになになになに?何してるんですか?"},
                    {"start": 358.0, "end": 360.0, "text": "ああああああ"}]
        result = clean_segments(segments)
        self.assertEqual(result[0]["text"], "え?なに?何してるんですか?")
        self.assertEqual(result[0]["start"], 325.67)
        self.assertEqual(result[0]["end"], 353.4)
        self.assertEqual(result[1]["text"], "あ")
        self.assertEqual(result[1]["end"], 360.0)

    def test_long_untimed_text_is_not_split(self):
        segment = {"start": 448.838, "end": 466.275, "text": "おいしい"}
        result = clean_segments([segment])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], "おいしい")
        self.assertEqual(result[0]["end"], 466.27)

    def test_word_timestamps_split_dialogue_at_actual_boundaries(self):
        segment = {"start": 1.0, "end": 6.0, "text": "こんにちは。 お元気ですか？", "words": [
            {"word": "こんにちは。", "start": 1.2, "end": 2.0},
            {"word": "お元気ですか？", "start": 4.0, "end": 5.0},
        ]}
        self.assertEqual(clean_segments([segment]), [
            {"start": 1.2, "end": 2.0, "text": "こんにちは。"},
            {"start": 4.0, "end": 5.0, "text": "お元気ですか？"},
        ])

    def test_incomplete_word_timing_falls_back_without_losing_text(self):
        segment = {"start": 0, "end": 20, "text": "こんにちは。さようなら。", "words": [
            {"word": "こんにちは。", "start": 1, "end": 2},
            {"word": "さようなら。"},
        ]}
        self.assertEqual(clean_segments([segment]), [{"start": 0.0, "end": 20.0, "text": segment["text"]}])

    def test_only_adjacent_matching_vocalizations_merge(self):
        result = clean_segments([
            {"start": 0, "end": 1, "text": "ああああ"},
            {"start": 1.2, "end": 2, "text": "ああああ"},
            {"start": 5, "end": 6, "text": "ああああ"},
            {"start": 6.1, "end": 7, "text": "待って"},
            {"start": 7.1, "end": 8, "text": "待って"},
        ])
        self.assertEqual(result, [
            {"start": 0.0, "end": 2.0, "text": "あ"},
            {"start": 5.0, "end": 6.0, "text": "あ"},
            {"start": 6.1, "end": 7.0, "text": "待って"},
            {"start": 7.1, "end": 8.0, "text": "待って"},
        ])

    def test_spaced_decorated_and_short_vocalizations_are_shown_once(self):
        for source, expected in (("ああ", "あ"), ("あああ", "あ"), ("ん ん", "ん"),
                                 ("あ゛あ゛あ゛", "あ"), ("はぁ…はぁ…", "はぁ"),
                                 ("うんうん", "うん"), ("嗯，嗯。", "嗯。"), ("啊——啊——", "啊")):
            with self.subTest(source=source):
                self.assertEqual(compress_repetitions(source), expected)

    def test_sound_normalization_does_not_change_words_or_meaningful_repeats(self):
        for text in ("ああいう話", "ええと", "いいです", "待って待って", "やだ、やだ", "寝よ。寝よ。"):
            self.assertEqual(compress_repetitions(text), text)

    def test_character_timing_never_splits_a_word_due_to_duration(self):
        text = "私のビデオを見てくれてありがとう"
        segment = {"start": 0, "end": 10, "text": text, "words": [
            {"word": char, "start": i * 10 / len(text), "end": (i + 1) * 10 / len(text)}
            for i, char in enumerate(text)
        ]}
        result = clean_segments([segment])
        self.assertEqual(result, [{"start": 0.0, "end": 10.0, "text": text}])

    def test_punctuation_and_symbols_never_become_subtitle_cues(self):
        result = clean_segments([{"start": i, "end": i + 1, "text": text}
                                 for i, text in enumerate(("。", "、", "？", "🐬🐬", "゛", "はい"))])
        self.assertEqual([item["text"] for item in result], ["はい"])

    def test_long_punctuation_stays_with_the_preceding_sentence(self):
        segment = {"start": 0, "end": 14, "text": "本当に。次です。", "words": [
            {"word": "本当に", "start": 0, "end": 1}, {"word": "。", "start": 1, "end": 12},
            {"word": "次です。", "start": 12, "end": 14},
        ]}
        result = clean_segments([segment])
        self.assertEqual("".join(item["text"] for item in result), segment["text"])
        self.assertTrue(all(has_spoken_text(item["text"]) for item in result))

    def test_vocalization_mapping_uses_original_text_before_compression(self):
        text = "あああ。ありがとう。"
        segment = {"start": 0, "end": len(text), "text": text, "words": [
            {"word": char, "start": i, "end": i + 1} for i, char in enumerate(text)
        ]}
        self.assertEqual(clean_segments([segment]), [
            {"start": 0.0, "end": 4.0, "text": "あ。"},
            {"start": 4.0, "end": 10.0, "text": "ありがとう。"},
        ])

    def test_variant_vocalizations_merge_but_separate_utterances_do_not(self):
        result = clean_segments([{"start": 0, "end": 1, "text": "あ"},
                                 {"start": 1, "end": 2, "text": "アー"},
                                 {"start": 4, "end": 5, "text": "あ゛あ゛"}])
        self.assertEqual([(item["start"], item["end"], item["text"]) for item in result],
                         [(0, 2, "あ"), (4, 5, "あ")])

    def test_decimal_point_is_not_a_sentence_boundary(self):
        segment = {"start": 0, "end": 4, "text": "3.5です。", "words": [
            {"word": char, "start": i * 0.5, "end": (i + 1) * 0.5}
            for i, char in enumerate("3.5です。")
        ]}
        self.assertEqual(len(clean_segments([segment])), 1)


if __name__ == "__main__":
    unittest.main()
