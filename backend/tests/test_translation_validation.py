import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import Mock, patch

from app.defaults import copy_default_config

from app.pipeline import (
    LLMTranslationProvider,
    ChunkedTranslator,
    TranslationRateLimitError,
    MAX_PARTIAL_RETRIES,
    PipelineError,
    TaskContext,
    build_chunks,
    build_srt_content,
    parse_chunk_output,
    render_srt,
    _infer_resume_stage,
    save_asr_result,
    save_aligned_segments,
    save_processed_segments,
    save_translations,
    get_intermediate_path,
    translate_segments,
)


class TranslationValidationTests(unittest.TestCase):
    def test_rejects_missing_duplicate_reordered_empty_and_unnumbered(self):
        for response in ("0|甲\n2|丙", "0|甲\n0|乙\n2|丙", "1|乙\n0|甲\n2|丙",
                         "0|甲\n1|\n2|丙", "甲\n乙\n丙", "0|甲\n1|乙\n2|丙\n3|额外"):
            with self.subTest(response=response), self.assertRaises(PipelineError):
                parse_chunk_output(response, [0, 1, 2], ["a", "b", "c"])

    def test_retries_missing_suffix_without_shifting_translations(self):
        provider = LLMTranslationProvider.__new__(LLMTranslationProvider)
        provider._request_translation = Mock(side_effect=["0|甲\n2|丙", "1|乙\n2|丙"])
        chunk = build_chunks([{"text": value} for value in ("a", "b", "c")])[0]
        self.assertEqual(provider.translate_chunk(chunk, "zh", "general", ""), ["甲", "乙", "丙"])
        retried = provider._request_translation.call_args_list[1].args[1]
        self.assertIn("1|b", retried)
        self.assertIn("2|c", retried)

    def test_exhaustion_fails_and_preserves_only_verified_translations(self):
        provider = LLMTranslationProvider.__new__(LLMTranslationProvider)
        provider._request_translation = Mock(side_effect=["0|甲\n1|"] + ["invalid"] * ((MAX_PARTIAL_RETRIES + 1) * 3))
        chunk = build_chunks([{"text": value} for value in ("a", "b", "c")])[0]
        completed = Mock()
        with self.assertRaises(PipelineError) as error:
            provider.translate_chunk(chunk, "zh", "general", "", on_line_complete=completed)
        self.assertEqual(error.exception.error_code, "TRANSLATION_INCOMPLETE")
        self.assertEqual(error.exception.details["failed_ids"], [1, 2])
        completed.assert_called_once_with(0, "甲")

    def test_untranslated_japanese_and_punctuation_trigger_retry(self):
        for response in ("0|ありがとう", "0|。", "0|🐬"):
            with self.subTest(response=response):
                provider = LLMTranslationProvider.__new__(LLMTranslationProvider)
                provider._request_translation = Mock(side_effect=[response, "0|谢谢。"])
                chunk = build_chunks([{"text": "ありがとう"}])[0]
                self.assertEqual(provider.translate_chunk(chunk, "zh", "general", ""), ["谢谢。"])

    def test_single_line_recovery_after_malformed_batch(self):
        provider = LLMTranslationProvider.__new__(LLMTranslationProvider)
        provider._request_translation = Mock(side_effect=["invalid"] * (MAX_PARTIAL_RETRIES + 1)
                                             + ["0|甲", "1|乙"])
        chunk = build_chunks([{"text": "a"}, {"text": "b"}])[0]
        self.assertEqual(provider.translate_chunk(chunk, "zh", "general", ""), ["甲", "乙"])

    def test_rate_limit_after_partial_success_does_not_retranslate_verified_prefix(self):
        provider = LLMTranslationProvider.__new__(LLMTranslationProvider)
        provider._request_translation = Mock(side_effect=["0|甲\n1|", TranslationRateLimitError("limited"), "1|乙"])
        translator = ChunkedTranslator(provider, "general", "")
        translator._wait_for_rate_limit_backoff = Mock()
        self.assertEqual(translator.translate_language([{"text": "a"}, {"text": "b"}], "zh"), ["甲", "乙"])
        self.assertEqual([line.index for line in provider._request_translation.call_args.kwargs["chunk"].main_segments], [1])

    def test_verified_prefix_survives_process_restart_and_config_changes_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            config = copy_default_config()
            config["translation"]["max_retries"] = 1
            context = TaskContext(1, str(Path(folder) / "video.mp4"), config, Path(folder) / "work")
            segments = [{"start": 0, "end": 1, "text": "one"}, {"start": 1, "end": 2, "text": "two"}]
            first = LLMTranslationProvider.__new__(LLMTranslationProvider)
            responses = iter(["0|甲\n1|"])
            first._request_translation = Mock(side_effect=lambda *args, **kwargs: next(responses, "invalid"))
            with patch("app.pipeline.get_translation_provider", return_value=first):
                with self.assertRaises(PipelineError):
                    translate_segments(context, segments)
            progress_path = context.intermediates_dir / "translation_progress.json"
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            self.assertEqual(progress["languages"]["zh"]["0"]["status"], "translated")
            self.assertEqual(progress["languages"]["zh"]["1"]["status"], "failed")

            second = LLMTranslationProvider.__new__(LLMTranslationProvider)
            second._request_translation = Mock(return_value="1|乙")
            with patch("app.pipeline.get_translation_provider", return_value=second):
                self.assertEqual(translate_segments(context, segments), {"zh": ["甲", "乙"]})
            self.assertEqual([line.index for line in second._request_translation.call_args.kwargs["chunk"].main_segments], [1])
            self.assertIn("0|one", second._request_translation.call_args.args[1])

            config["translation"]["custom_prompt"] = "new style"
            third = LLMTranslationProvider.__new__(LLMTranslationProvider)
            third._request_translation = Mock(return_value="0|新甲\n1|新乙")
            with patch("app.pipeline.get_translation_provider", return_value=third):
                self.assertEqual(translate_segments(context, segments), {"zh": ["新甲", "新乙"]})
            self.assertEqual(len(third._request_translation.call_args.kwargs["chunk"].main_segments), 2)

    def test_resume_returns_to_the_stage_needed_to_repair_legacy_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            context = TaskContext(1, str(Path(folder) / "video.mp4"), copy_default_config(), Path(folder) / "work")
            segments = [{"start": 0, "end": 2, "text": "ありがとう。"}]
            save_asr_result(context, {"segments": segments, "language": "ja"})
            get_intermediate_path(context, "audio.wav").write_bytes(b"audio")
            save_aligned_segments(context, segments)
            save_processed_segments(context, segments)
            save_translations(context, {"zh": ["ありがとう。"]})
            self.assertEqual(_infer_resume_stage("subtitle_render", context), "translate")
            save_processed_segments(context, segments + [{"start": 2, "end": 3, "text": "。"}])
            self.assertEqual(_infer_resume_stage("translate", context), "text_process")
            save_aligned_segments(context, [{"start": 0, "end": 20, "text": "寝よ。" * 52}])
            self.assertEqual(_infer_resume_stage("text_process", context), "text_process")
            self.assertEqual(_infer_resume_stage("subtitle_render", context), "text_process")


class SubtitleDurationTests(unittest.TestCase):
    def test_extends_short_subtitles_without_new_overlap(self):
        segments = [
            {"start": 1.0, "end": 1.1, "text": "a"},
            {"start": 1.5, "end": 1.6, "text": "b"},
            {"start": 3.0, "end": 3.1, "text": "c"},
        ]
        srt = build_srt_content(segments, None)
        self.assertIn("00:00:01,000 --> 00:00:01,500", srt)
        self.assertIn("00:00:01,500 --> 00:00:02,300", srt)
        self.assertIn("00:00:03,000 --> 00:00:03,800", srt)
        self.assertEqual(segments[0]["end"], 1.1)

    def test_preserves_existing_overlaps_and_long_subtitles(self):
        segments = [
            {"start": 0.0, "end": 0.4, "text": "a"},
            {"start": 0.2, "end": 2.0, "text": "b"},
        ]
        srt = build_srt_content(segments, None)
        self.assertIn("00:00:00,000 --> 00:00:00,400", srt)
        self.assertIn("00:00:00,200 --> 00:00:02,000", srt)

    def test_adjacent_flashes_merge_with_all_bilingual_content(self):
        segments = [{"start": 0, "end": 0.2, "text": "こんにちは。"},
                    {"start": 0.2, "end": 1.5, "text": "元気ですか？"}]
        content = build_srt_content(segments, ["你好。", "你好吗？"])
        self.assertEqual(content.count(" --> "), 1)
        self.assertIn("こんにちは。元気ですか？", content)
        self.assertIn("你好。你好吗？", content)

    def test_symbols_are_filtered_and_subtitles_are_renumbered(self):
        content = build_srt_content([{"start": 0, "end": 1, "text": "🐬"},
                                     {"start": 1, "end": 2, "text": "ありがとう。"}],
                                    ["🐬", "谢谢。"], replace_source=True)
        self.assertTrue(content.startswith("1\n"))
        self.assertNotIn("🐬", content)
        self.assertIn("谢谢。", content)

    def test_short_text_does_not_linger_and_translated_vocalizations_show_once(self):
        content = build_srt_content([{"start": 0, "end": 26, "text": "あああ"}],
                                    ["啊啊啊啊！"], replace_source=True)
        self.assertIn("00:00:00,000 --> 00:00:07,000", content)
        self.assertIn("\n啊！\n", content)
        content = build_srt_content([{"start": 0, "end": 22, "text": "何？"}], ["什么？"], True)
        self.assertNotIn("00:00:22,000", content)

    def test_empty_short_or_untranslated_results_cannot_publish_files(self):
        with tempfile.TemporaryDirectory() as folder:
            config = copy_default_config()
            config["subtitle"]["bilingual_mode"] = "separate"
            config["translation"]["target_languages"] = ["zh", "en"]
            context = TaskContext(1, str(Path(folder) / "video.mp4"), config, Path(folder) / "work")
            segments = [{"start": 0, "end": 1, "text": "ありがとう"}]
            for translations in ({}, {"zh": []}, {"zh": [""]}, {"zh": ["ありがとう"]},
                                 {"zh": ["谢谢"], "en": []}):
                with self.subTest(translations=translations), self.assertRaises(PipelineError):
                    render_srt(context, segments, translations)
            self.assertEqual(list(Path(folder).glob("*.srt")), [])
