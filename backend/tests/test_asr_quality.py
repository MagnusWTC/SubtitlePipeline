import math
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import wave

from app.asr.aligners.whisperx_aligner import WhisperXAligner
from app.asr.helpers import normalize_asr_segments
from app.asr.quality import alignment_issues, audio_window, recognition_issues
from app.asr.service import run_asr, sanitize_recognition
from app.defaults import copy_default_config
from app.pipeline import TaskContext, align_segments, process_text_segments


def write_audio(path, seconds=10, active_start=0, active_end=10):
    rate = 8000
    frames = bytearray()
    for index in range(round(seconds * rate)):
        value = round(5000 * math.sin(index * 2 * math.pi * 300 / rate)) if active_start <= index / rate < active_end else 0
        frames.extend(struct.pack("<h", value))
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(frames)


class ASRQualityTests(unittest.TestCase):
    def test_meaningful_loops_are_flagged_but_short_repeats_and_sounds_are_preserved(self):
        self.assertEqual(recognition_issues("お願いします。" + "寝よ。" * 52), ["repetition_loop"])
        self.assertEqual(recognition_issues("待って" * 147), ["repetition_loop"])
        for text in ("待って待って", "あ" * 100, "はぁ…はぁ…", "ありがとう"):
            self.assertEqual(recognition_issues(text), [])
        self.assertEqual(recognition_issues("🐬🐬"), ["non_speech_symbols"])

    def test_loop_keeps_surrounding_dialogue_and_continues_without_recognition(self):
        report = Mock()
        original = "お願いします。" + "待って" * 147 + "さようなら。"
        segments, diagnostics = sanitize_recognition([
            {"start": 0, "end": 5, "text": original, "words": [{"word": original}]},
            {"start": 6, "end": 9, "text": "次の台詞。"},
        ], report)
        self.assertEqual(segments[0]["text"], "お願いします。待ってさようなら。")
        self.assertNotIn("words", segments[0])
        self.assertEqual(segments[1]["text"], "次の台詞。")
        self.assertEqual(diagnostics[0]["original_text"], original)
        self.assertEqual(diagnostics[0]["fallback"], "collapsed_original")
        self.assertIn("可能有遗漏", report.call_args_list[-1].args[0])
        self.assertTrue(process_text_segments(segments))

    def test_old_aligned_loops_do_not_stop_processing(self):
        self.assertEqual(process_text_segments([{"start": 0, "end": 5, "text": "寝よ。" * 52}])[0]["text"], "寝よ。")

    def test_asr_invokes_provider_once_for_a_loop(self):
        provider = Mock()
        provider.provider_name = "test"
        provider.transcribe.return_value = {"language": "ja", "segments": [
            {"start": 0, "end": 5, "text": "待って" * 20},
        ]}
        context = TaskContext(1, "unused.mp4", copy_default_config(), Path("unused"))
        with patch("app.asr.service.ASRProviderFactory.create", return_value=provider):
            result = run_asr(context, Path("unused.wav"))
        self.assertEqual(provider.transcribe.call_count, 1)
        self.assertEqual(result["segments"][0]["text"], "待って")
        self.assertEqual(result["quality_issues"][0]["fallback"], "collapsed_original")

    def test_energy_trim_only_removes_quiet_edges_and_cleans_temporary_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.wav"
            write_audio(path, seconds=3, active_start=1, active_end=2)
            original = path.read_bytes()
            with audio_window(path, 0, 3, trim_silence=True) as (clip, offset, duration):
                self.assertTrue(clip.exists())
                self.assertAlmostEqual(offset, 0.88, places=2)
                self.assertAlmostEqual(duration, 1.24, places=2)
            self.assertFalse(clip.exists())
            self.assertEqual(path.read_bytes(), original)

    def test_long_character_is_suspicious_even_with_high_alignment_score(self):
        segment = {"start": 0, "end": 12, "text": "ください", "words": [
            {"word": "くだ", "start": 0, "end": 0.2, "score": 1},
            {"word": "さ", "start": 0.2, "end": 8, "score": 0.999},
            {"word": "い", "start": 8, "end": 12, "score": 0.999},
        ]}
        self.assertIn("stretched_word", alignment_issues(segment))

    def test_lost_alignment_text_falls_back_to_the_complete_original(self):
        cache = Mock()
        cache.get_align_model.return_value = ("model", {})
        fake = types.SimpleNamespace(align=Mock(return_value={"segments": [{"start": 0, "end": 1, "text": "こんにちは"}]}))
        original = [{"start": 0, "end": 4, "text": "こんにちは。さようなら。"}]
        with patch.dict(sys.modules, {"whisperx": fake}):
            result = WhisperXAligner(cache).align(original, Path("unused.wav"), "ja", "cpu")
        self.assertEqual(result[0]["text"], original[0]["text"])
        self.assertEqual(result[0]["timing_source"], "asr_fallback")

    def test_local_realign_replaces_stretched_character_times(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.wav"
            write_audio(path)
            original = [{"start": 0, "end": 10, "text": "こんにちは"}]
            bad = {**original[0], "words": [{"word": "こんにちは", "start": 0, "end": 10, "score": 1}]}
            good = {"start": 1, "end": 3, "text": "こんにちは", "words": [
                {"word": "こんにちは", "start": 1, "end": 3, "score": 0.9}]}
            cache = Mock()
            cache.get_align_model.return_value = ("model", {})
            fake = types.SimpleNamespace(align=Mock(side_effect=[{"segments": [bad]}, {"segments": [good]}]))
            with patch.dict(sys.modules, {"whisperx": fake}):
                result = WhisperXAligner(cache).align(original, path, "ja", "cpu")
            self.assertEqual(fake.align.call_count, 2)
            self.assertEqual(result[0]["start"], 1)
            self.assertEqual(result[0]["end"], 3)
            self.assertEqual(result[0]["words"][0]["start"], 1)

    def test_word_timestamps_survive_normalization_and_skipped_alignment(self):
        segments = [{"start": 0, "end": 1, "text": "はい", "words": [{"word": "はい", "start": 0, "end": 1}]}]
        self.assertEqual(normalize_asr_segments(segments), segments)
        config = copy_default_config()
        config["whisper"]["align_provider"] = "none"
        context = TaskContext(1, "unused.mp4", config, Path("unused"))
        self.assertEqual(align_segments(context, {"segments": segments, "language": "ja"}, Path("unused.wav")), segments)

    def test_collapsed_zero_confidence_vocalization_falls_back_to_asr_span(self):
        original = [{"start": 10, "end": 16, "text": "ん ん"}]
        collapsed = {"start": 15.8, "end": 15.84, "text": "ん ん", "words": [
            {"word": "ん", "start": 15.8, "end": 15.82, "score": 0},
            {"word": "ん", "start": 15.82, "end": 15.84, "score": 0},
        ]}
        cache = Mock()
        cache.get_align_model.return_value = ("model", {})
        fake = types.SimpleNamespace(align=Mock(return_value={"segments": [collapsed]}))
        with patch.dict(sys.modules, {"whisperx": fake}):
            result = WhisperXAligner(cache).align(original, Path("unavailable.wav"), "ja", "cpu")
        self.assertEqual((result[0]["start"], result[0]["end"]), (10, 16))
        self.assertIn("collapsed_vocalization", result[0]["alignment_issues"])
