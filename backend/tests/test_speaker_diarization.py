from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from app.asr.cache import WhisperModelCache
from app.asr.diarizer import WhisperXDiarizer, resolve_diarization_hf_token
from app.asr.providers.whisperx import WhisperXProvider
from app.asr.quality import alignment_issues, is_hallucination_segment, normalize_aligned_words
from app.asr.service import sanitize_recognition
from app.defaults import copy_default_config
from app.llm import sanitize_diagnostic_data
from app.pipeline import (
    ChunkedTranslator,
    LLMTranslationProvider,
    PipelineError,
    TaskContext,
    build_chunk_user_message,
    build_chunks,
    build_srt_content,
    build_translation_prompt,
    check_resume_feasibility,
    get_intermediate_path,
    parse_numbered_lines_ordered,
    process_text_segments,
    render_srt,
    save_aligned_segments,
    save_asr_result,
    translate_vocalization_locally,
)
from app.runtime import WorkerService
from app.segment_cleaner import clean_segments, split_long_segment
from app.store import Database


def _char_words(text: str, start: float, step: float, speaker: str | None = None) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    cursor = start
    for ch in text:
        item: dict[str, object] = {"word": ch, "start": round(cursor, 3), "end": round(cursor + step, 3)}
        if speaker is not None:
            item["speaker"] = speaker
        items.append(item)
        cursor += step
    return items


class WhisperXTuningAndDiarizationTests(unittest.TestCase):
    def test_whisperx_forwards_chunk_size_batch_size_vad_and_beam_options(self) -> None:
        load_calls: list[dict[str, object]] = []
        transcribe_calls: list[dict[str, object]] = []

        class FakeModel:
            def transcribe(self, audio_path: str, chunk_size: int = 30, batch_size: int = 16):
                transcribe_calls.append({"audio_path": audio_path, "chunk_size": chunk_size, "batch_size": batch_size})
                return {"language": "ja", "segments": [{"start": 0.0, "end": 2.0, "text": "こんにちは"}]}

        def fake_load_model(name, device, download_root=None, language=None, compute_type=None, vad_options=None, asr_options=None):
            load_calls.append(
                {
                    "name": name,
                    "device": device,
                    "language": language,
                    "vad_options": vad_options,
                    "asr_options": asr_options,
                }
            )
            return FakeModel()

        fake_whisperx = types.SimpleNamespace(load_model=fake_load_model)
        config = copy_default_config()["whisper"]
        config["model_name"] = "whisperx-large-v2"
        config["device"] = "cuda"
        config["beam_size"] = 7
        config["vad_threshold"] = 0.6
        config["advanced"]["whisperx_chunk_size"] = 10
        config["advanced"]["whisperx_batch_size"] = 8
        config["advanced"]["whisperx_no_speech_threshold"] = 0.45
        config["advanced"]["whisperx_initial_prompt"] = "こんにちは、元気？"

        cache = WhisperModelCache()
        provider = WhisperXProvider(config, cache)
        with patch.dict(sys.modules, {"whisperx": fake_whisperx}, clear=False):
            result = provider.transcribe(Path("audio.wav"), "ja")

        self.assertEqual(result["language"], "ja")
        self.assertEqual(
            load_calls[0]["asr_options"],
            {"beam_size": 7, "no_speech_threshold": 0.45, "initial_prompt": "こんにちは、元気？"},
        )
        self.assertEqual(load_calls[0]["vad_options"], {"vad_onset": 0.6, "vad_offset": 0.463})
        self.assertEqual(transcribe_calls[0]["chunk_size"], 10)
        self.assertEqual(transcribe_calls[0]["batch_size"], 8)

    def test_diarizer_assigns_word_speakers_caches_model_and_propagates_punctuation(self) -> None:
        init_calls: list[dict[str, object]] = []
        run_calls: list[dict[str, object]] = []

        class FakeDiarizationPipeline:
            def __init__(self, model_name=None, token=None, device="cpu"):
                init_calls.append({"model_name": model_name, "token": token, "device": device})

            def __call__(self, audio_path, num_speakers=None, min_speakers=None, max_speakers=None):
                run_calls.append(
                    {
                        "audio_path": audio_path,
                        "num_speakers": num_speakers,
                        "min_speakers": min_speakers,
                        "max_speakers": max_speakers,
                    }
                )
                return [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}, {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01"}]

        def fake_assign_word_speakers(diarize_segments, aligned_result):
            segs = aligned_result["segments"]
            segs[0]["words"][0]["speaker"] = "SPEAKER_00"
            # Leave punctuation word[1] unlabeled to verify propagation.
            segs[0]["words"][2]["speaker"] = "SPEAKER_01"
            return {"segments": segs}

        fake_diarize_mod = types.SimpleNamespace(
            DiarizationPipeline=FakeDiarizationPipeline,
            assign_word_speakers=fake_assign_word_speakers,
        )
        fake_whisperx = types.SimpleNamespace(diarize=fake_diarize_mod)

        segments = [
            {
                "start": 0.0,
                "end": 2.0,
                "text": "大丈夫？うん",
                "words": [
                    {"word": "大丈夫", "start": 0.0, "end": 0.8},
                    {"word": "？"},
                    {"word": "うん", "start": 1.0, "end": 1.8},
                ],
            }
        ]
        cache = WhisperModelCache()
        diarizer = WhisperXDiarizer(cache)
        with patch.dict(sys.modules, {"whisperx": fake_whisperx, "whisperx.diarize": fake_diarize_mod}, clear=False):
            first = diarizer.diarize(
                segments,
                Path("clip.wav"),
                "cpu",
                hf_token="hf_secretToken123456",
                min_speakers=2,
                max_speakers=2,
            )
            second = diarizer.diarize(
                segments,
                Path("clip.wav"),
                "cpu",
                hf_token="hf_secretToken123456",
                min_speakers=2,
                max_speakers=2,
            )

        self.assertEqual(len(init_calls), 1)
        self.assertEqual(init_calls[0]["token"], "hf_secretToken123456")
        self.assertEqual(run_calls[0]["num_speakers"], 2)
        self.assertEqual([w["speaker"] for w in first[0]["words"]], ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(second[0]["words"][1]["speaker"], "SPEAKER_00")
        # Original input should not be mutated.
        self.assertNotIn("speaker", segments[0]["words"][0])

    def test_diarizer_redacts_hf_token_on_error_and_supports_env_fallback(self) -> None:
        secret = "hf_superSecretToken987654"
        with patch.dict(os.environ, {"HF_TOKEN": secret}, clear=False):
            self.assertEqual(resolve_diarization_hf_token({"diarization_hf_token": ""}), secret)
        self.assertNotIn(secret, str(sanitize_diagnostic_data(f"401 Unauthorized for {secret}")))

        class FailingPipeline:
            def __init__(self, model_name=None, use_auth_token=None, device="cpu"):
                raise RuntimeError(f"Gated repo rejected token {use_auth_token}")

        fake_diarize_mod = types.SimpleNamespace(DiarizationPipeline=FailingPipeline)
        fake_whisperx = types.SimpleNamespace(diarize=fake_diarize_mod)
        diarizer = WhisperXDiarizer(WhisperModelCache())
        with patch.dict(sys.modules, {"whisperx": fake_whisperx, "whisperx.diarize": fake_diarize_mod}, clear=False):
            with self.assertRaises(PipelineError) as raised:
                diarizer.diarize(
                    [{"start": 0.0, "end": 1.0, "text": "はい"}],
                    Path("clip.wav"),
                    "cpu",
                    hf_token=secret,
                )
        self.assertEqual(raised.exception.error_code, "DIARIZATION_FAILED")
        self.assertNotIn(secret, str(raised.exception))

    def test_diarizer_prefers_local_mounted_model_without_token(self) -> None:
        init_calls: list[dict[str, object]] = []

        class FakeLocalPipeline:
            def __init__(self, model_name=None, token=None, device="cpu", cache_dir=None):
                init_calls.append({"model_name": model_name, "token": token, "device": device, "cache_dir": cache_dir})

            def __call__(self, audio_path):
                return []

        fake_diarize_mod = types.SimpleNamespace(DiarizationPipeline=FakeLocalPipeline)
        fake_whisperx = types.SimpleNamespace(diarize=fake_diarize_mod)
        with tempfile.TemporaryDirectory() as folder:
            local_dir = Path(folder) / "pyannote-speaker-diarization-community-1"
            local_dir.mkdir(parents=True)
            (local_dir / "config.yaml").write_text("pipeline: {}", encoding="utf-8")
            with patch.dict(os.environ, {"SUBPIPELINE_MODELS_DIR": folder}, clear=False):
                with patch.dict(sys.modules, {"whisperx": fake_whisperx, "whisperx.diarize": fake_diarize_mod}, clear=False):
                    result = WhisperXDiarizer(WhisperModelCache()).diarize(
                        [{"start": 0.0, "end": 1.0, "text": "はい"}],
                        Path("clip.wav"),
                        "cpu",
                        hf_token="hf_unusedToken123456",
                    )
        self.assertEqual(init_calls[0]["model_name"], str(local_dir))
        self.assertEqual(init_calls[0]["cache_dir"], str(Path(folder) / "hf_cache"))
        self.assertIsNone(init_calls[0]["token"])
        self.assertEqual(result[0]["text"], "はい")

    def test_windowed_diarization_chunks_long_wav_and_preserves_timestamps(self) -> None:
        import wave

        window_calls: list[str] = []
        progress_updates: list[tuple[int, int]] = []

        class FakeWindowPipeline:
            def __init__(self, model_name=None, token=None, device="cpu", cache_dir=None):
                pass

            def __call__(self, audio_path, num_speakers=None):
                window_calls.append(audio_path)
                return [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}]

        def fake_assign(diarize_segments, aligned_result, fill_nearest=False):
            for seg in aligned_result["segments"]:
                seg["speaker"] = "SPEAKER_00"
                for w in seg.get("words", []):
                    w["speaker"] = "SPEAKER_00"
            return aligned_result

        fake_diarize_mod = types.SimpleNamespace(
            DiarizationPipeline=FakeWindowPipeline,
            assign_word_speakers=fake_assign,
        )
        fake_whisperx = types.SimpleNamespace(diarize=fake_diarize_mod)

        with tempfile.TemporaryDirectory() as folder:
            wav_path = Path(folder) / "long.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(1000)
                wf.writeframes(b"\x00\x00" * 1000 * 30)  # 30s WAV

            segments = [
                {"start": 1.0, "end": 3.0, "text": "前半", "words": [{"word": "前半", "start": 1.0, "end": 3.0}]},
                {"start": 20.0, "end": 22.0, "text": "後半", "words": [{"word": "後半", "start": 20.0, "end": 22.0}]},
            ]
            with patch.dict(sys.modules, {"whisperx": fake_whisperx, "whisperx.diarize": fake_diarize_mod}, clear=False):
                result = WhisperXDiarizer(WhisperModelCache()).diarize(
                    segments,
                    wav_path,
                    "cpu",
                    window_seconds=10.0,
                    progress_callback=lambda cur, tot: progress_updates.append((cur, tot)),
                )

        self.assertEqual(len(window_calls), 2)
        self.assertEqual(progress_updates, [(1, 2), (2, 2)])
        self.assertEqual(result[0]["speaker"], "W0_SPEAKER_00")
        self.assertEqual(result[1]["speaker"], "W1_SPEAKER_00")
        self.assertEqual((result[1]["start"], result[1]["end"]), (20.0, 22.0))


class SpeakerSegmentationAndRenderingTests(unittest.TestCase):
    def test_splits_continuous_japanese_dialogue_on_speaker_switch_without_punctuation(self) -> None:
        words = _char_words("気持ちいい", 0.0, 0.2, "SPEAKER_00") + _char_words("うんすごくいい", 1.1, 0.2, "SPEAKER_01")
        segment = {"start": 0.0, "end": 2.4, "text": "気持ちいいうんすごくいい", "words": words}

        result = clean_segments([segment], single_speaker_display=True)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["text"], "気持ちいい")
        self.assertEqual(result[0]["speaker"], "SPEAKER_00")
        self.assertEqual(result[1]["text"], "うんすごくいい")
        self.assertEqual(result[1]["speaker"], "SPEAKER_01")

    def test_smooths_single_char_mid_word_speaker_blip(self) -> None:
        words = _char_words("ありがとう", 0.0, 0.15, "SPEAKER_00")
        words[2]["speaker"] = "SPEAKER_01"  # single 0.15s char blip inside one word
        segment = {"start": 0.0, "end": 0.8, "text": "ありがとう", "words": words}

        parts = split_long_segment(segment)
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0]["text"], "ありがとう")
        self.assertEqual(parts[0]["speaker"], "SPEAKER_00")

    def test_snaps_boundary_bleed_to_sentence_punctuation_and_anchors_untimed_punctuation(self) -> None:
        words = [
            {"word": "大", "start": 0.0, "end": 0.15, "speaker": "SPEAKER_00"},
            {"word": "丈", "start": 0.15, "end": 0.30, "speaker": "SPEAKER_00"},
            {"word": "夫", "start": 0.30, "end": 0.45, "speaker": "SPEAKER_01"},  # 1-char early bleed before ？
            {"word": "？", "speaker": "SPEAKER_01"},  # untimed punctuation from wav2vec2
            {"word": "う", "start": 0.60, "end": 0.75, "speaker": "SPEAKER_01"},
            {"word": "ん", "start": 0.75, "end": 0.90, "speaker": "SPEAKER_01"},
            {"word": "い", "start": 0.90, "end": 1.05, "speaker": "SPEAKER_01"},
            {"word": "い", "start": 1.05, "end": 1.20, "speaker": "SPEAKER_01"},
            {"word": "よ", "start": 1.20, "end": 1.35, "speaker": "SPEAKER_01"},
        ]
        segment = {"start": 0.0, "end": 1.4, "text": "大丈夫？うんいいよ", "words": words}

        result = clean_segments([segment], single_speaker_display=True)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["text"], "大丈夫？")
        self.assertEqual(result[0]["speaker"], "SPEAKER_00")
        self.assertEqual(result[1]["text"], "うんいいよ")
        self.assertEqual(result[1]["speaker"], "SPEAKER_01")

    def test_splits_normal_dialogue_on_inter_word_pause_without_speaker_tags(self) -> None:
        words = _char_words("ちょっと待って", 0.0, 0.15) + _char_words("どうしたの", 1.8, 0.15)
        segment = {"start": 0.0, "end": 2.6, "text": "ちょっと待ってどうしたの", "words": words}

        result = clean_segments([segment], pause_split_seconds=0.6, single_speaker_display=True)
        self.assertEqual([item["text"] for item in result], ["ちょっと待って", "どうしたの"])

    def test_splits_long_dialogue_at_comma_when_exceeding_max_chars(self) -> None:
        part1 = "今日は本当にすごく楽しかったんだけど、"
        part2 = "また今度ゆっくり二人で話そうね"
        words = _char_words(part1, 0.0, 0.12) + _char_words(part2, len(part1) * 0.12, 0.12)
        segment = {"start": 0.0, "end": (len(part1) + len(part2)) * 0.12, "text": part1 + part2, "words": words}

        result = clean_segments([segment], max_duration=7.0, max_chars=16, single_speaker_display=True)
        self.assertEqual([item["text"] for item in result], [part1, part2])

    def test_never_merges_different_speakers_or_completed_sentences_in_single_speaker_mode(self) -> None:
        # Different speakers with tiny gap and short duration must never merge.
        by_speaker = clean_segments(
            [
                {"start": 0.0, "end": 0.5, "text": "ほんと", "speaker": "SPEAKER_00"},
                {"start": 0.6, "end": 1.2, "text": "うん", "speaker": "SPEAKER_01"},
            ],
            single_speaker_display=False,
        )
        self.assertEqual(len(by_speaker), 2)

        # Different speakers' matching vocalizations must not merge either.
        vocals = clean_segments(
            [
                {"start": 0.0, "end": 0.6, "text": "あああ", "speaker": "SPEAKER_00"},
                {"start": 0.7, "end": 1.3, "text": "あああ", "speaker": "SPEAKER_01"},
            ],
            single_speaker_display=True,
        )
        self.assertEqual(len(vocals), 2)

        # Completed sentence + short reply without speaker tags must not merge in single_speaker_display mode.
        completed = clean_segments(
            [
                {"start": 0.0, "end": 0.5, "text": "大丈夫？"},
                {"start": 0.6, "end": 1.8, "text": "うん、大丈夫だよ。"},
            ],
            single_speaker_display=True,
        )
        self.assertEqual([item["text"] for item in completed], ["大丈夫？", "うん、大丈夫だよ。"])

    def test_single_speaker_srt_immediately_hides_speaker_a_when_speaker_b_starts(self) -> None:
        segments = [
            {"start": 1.0, "end": 3.5, "text": "ねえ、聞いてる？", "speaker": "SPEAKER_00"},
            {"start": 2.4, "end": 4.2, "text": "うん、聞いてるよ。", "speaker": "SPEAKER_01"},
        ]
        srt = build_srt_content(
            segments,
            ["喂，你在听吗？", "嗯，我在听哦。"],
            replace_source=True,
            single_speaker_display=True,
        )
        self.assertIn("00:00:01,000 --> 00:00:02,400\n喂，你在听吗？", srt)
        self.assertIn("00:00:02,400 --> 00:00:04,200\n嗯，我在听哦。", srt)
        # Input segments stay untouched.
        self.assertEqual(segments[0]["end"], 3.5)

    def test_simultaneous_start_times_resolve_without_overlap_in_single_speaker_mode(self) -> None:
        segments = [
            {"start": 1.0, "end": 2.0, "text": "待って！", "speaker": "SPEAKER_00"},
            {"start": 1.0, "end": 3.0, "text": "やめて！", "speaker": "SPEAKER_01"},
        ]
        srt = build_srt_content(segments, None, single_speaker_display=True)
        self.assertIn("00:00:01,000 --> 00:00:02,000\n待って！", srt)
        self.assertIn("00:00:02,000 --> 00:00:03,000\nやめて！", srt)
        self.assertEqual(segments[1]["start"], 1.0)

    def test_process_text_segments_preserves_speaker_and_config_validation(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Database(str(Path(folder) / "test.db"))
            db.initialize()
            # Simulate a legacy DB row missing newly added advanced keys.
            with db.connect() as conn:
                conn.execute(
                    "UPDATE system_config SET value_json = ? WHERE group_name = 'whisper' AND key_name = 'advanced'",
                    (json.dumps({"whisperx_align_extend": 3, "whisperx_compute_type": "float16"}),),
                )
            cfg = db.get_config()
            self.assertEqual(cfg["whisper"]["advanced"]["whisperx_align_extend"], 3)
            self.assertEqual(cfg["whisper"]["advanced"]["whisperx_chunk_size"], 10)
            self.assertEqual(cfg["whisper"]["advanced"]["whisperx_batch_size"], 16)
            self.assertEqual(cfg["subtitle"]["pause_split_seconds"], 0.4)
            self.assertEqual(cfg["subtitle"]["max_subtitle_chars"], 20)
            self.assertTrue(cfg["subtitle"]["single_speaker_display"])

            with self.assertRaises(ValueError):
                db.update_config({"whisper": {"diarization_min_speakers": 4, "diarization_max_speakers": 2}})
            with self.assertRaises(ValueError):
                db.update_config({"whisper": {"advanced": {"whisperx_chunk_size": 0}}})

        processed = process_text_segments(
            [{"start": 0.0, "end": 1.0, "text": "はい", "speaker": "SPEAKER_00"}],
            {"single_speaker_display": True, "pause_split_seconds": 0.6, "max_subtitle_chars": 24, "max_subtitle_duration": 6.0},
        )
        self.assertEqual(processed[0]["speaker"], "SPEAKER_00")

    def test_worker_runs_diarize_stage_and_resume_check_requires_diarized_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            db = Database(str(root / "sub.db"))
            db.initialize()
            db.update_config(
                {
                    "file": {"input_dir": str(root / "in"), "output_to_source_dir": True},
                    "processing": {"work_dir": str(root / "work"), "keep_intermediates": True},
                    "whisper": {"diarization_enabled": True, "diarization_min_speakers": 2, "diarization_max_speakers": 2},
                    "translation": {"enabled": False},
                    "subtitle": {"bilingual": False, "source_language": "ja", "single_speaker_display": True},
                }
            )
            video = root / "in" / "demo.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"video")
            file_rec = db.observe_file(str(video), 5, 1.0)
            task = db.create_task(file_rec["file_id"], str(video), 5, 1.0)

            # Verify resume check falls back to 'diarize' when diarized_segments.json is missing.
            snapshot = db.get_config()
            context = TaskContext(task["id"], str(video), snapshot, root / "work" / str(task["id"]))
            get_intermediate_path(context, "audio.wav", create=True).write_bytes(b"wav")
            save_asr_result(context, {"segments": [{"start": 0.0, "end": 2.0, "text": "あいう"}], "language": "ja"})
            save_aligned_segments(context, [{"start": 0.0, "end": 2.0, "text": "あいう"}])
            resume_info = check_resume_feasibility({"id": task["id"], "file_path": str(video), "stage": "text_process", "config_snapshot": snapshot})
            self.assertTrue(resume_info["can_resume"])
            self.assertEqual(resume_info["resume_stage"], "diarize")

            # Now run worker end-to-end with mocked stages:
            # Segment 1 has two speakers inside one aligned segment (monotonic words);
            # Segment 2 overlaps the tail of Segment 1 to verify instant speaker cutoff in SRT.
            aligned = [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "text": "大丈夫？うん",
                    "words": [
                        {"word": "大丈夫？", "start": 0.0, "end": 1.2},
                        {"word": "うん", "start": 1.2, "end": 2.0},
                    ],
                },
                {
                    "start": 1.8,
                    "end": 2.8,
                    "text": "本当？",
                    "words": [
                        {"word": "本当？", "start": 1.8, "end": 2.8},
                    ],
                },
            ]
            diarized = [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "text": "大丈夫？うん",
                    "speaker": "SPEAKER_00",
                    "words": [
                        {"word": "大丈夫？", "start": 0.0, "end": 1.2, "speaker": "SPEAKER_00"},
                        {"word": "うん", "start": 1.2, "end": 2.0, "speaker": "SPEAKER_01"},
                    ],
                },
                {
                    "start": 1.8,
                    "end": 2.8,
                    "text": "本当？",
                    "speaker": "SPEAKER_00",
                    "words": [
                        {"word": "本当？", "start": 1.8, "end": 2.8, "speaker": "SPEAKER_00"},
                    ],
                },
            ]
            worker = WorkerService(db)
            with (
                patch("app.runtime.extract_audio", return_value=get_intermediate_path(context, "audio.wav")),
                patch("app.runtime.run_asr", return_value={"segments": aligned, "language": "ja"}),
                patch("app.runtime.align_segments", return_value=aligned),
                patch("app.runtime.diarize_segments", return_value=diarized) as mock_diarize,
            ):
                processed_any = worker.process_next_task()

            self.assertTrue(processed_any)
            self.assertEqual(mock_diarize.call_count, 1)
            finished = db.get_task(task["id"])
            self.assertEqual(finished["status"], "done")
            srt_path = Path(finished["result_payload"]["subtitle_paths"][0])
            srt_text = srt_path.read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 --> 00:00:01,200\n大丈夫？", srt_text)
            self.assertIn("00:00:01,200 --> 00:00:01,800\nうん\n", srt_text)
            self.assertIn("00:00:01,800 --> 00:00:02,800\n本当？", srt_text)
            self.assertTrue(get_intermediate_path(context, "diarized_segments.json").exists())


class HighPriorityAVOptimizationsTests(unittest.TestCase):
    def test_hallucination_filter_drops_phantom_captions_but_keeps_real_dialogue(self) -> None:
        self.assertTrue(is_hallucination_segment("ご視聴ありがとうございました。"))
        self.assertTrue(is_hallucination_segment("チャンネル登録お願いします！"))
        self.assertTrue(is_hallucination_segment("字幕作成：テスト"))
        self.assertTrue(is_hallucination_segment("Thanks for watching!"))
        self.assertFalse(is_hallucination_segment("ありがとう。"))
        self.assertFalse(is_hallucination_segment("本当にありがとう、嬉しかったよ。"))

        cleaned, diagnostics = sanitize_recognition(
            [
                {"start": 0.0, "end": 2.0, "text": "ご視聴ありがとうございました。"},
                {"start": 2.5, "end": 4.0, "text": "ありがとう。"},
            ],
            filter_hallucinations=True,
        )
        self.assertEqual([item["text"] for item in cleaned], ["ありがとう。"])
        self.assertEqual(diagnostics[0]["fallback"], "filtered_hallucination")

    def test_speaker_context_tags_prompt_and_strips_echoed_prefix(self) -> None:
        segments = [
            {"start": 0.0, "end": 1.0, "text": "大丈夫？", "speaker": "SPEAKER_00"},
            {"start": 1.0, "end": 2.0, "text": "うん、いいよ", "speaker": "SPEAKER_01"},
        ]
        chunks = build_chunks(segments, include_speaker_context=True)
        self.assertTrue(chunks[0].has_speaker_tags)
        message = build_chunk_user_message(chunks[0])
        self.assertIn("0|[S1] 大丈夫？", message)
        self.assertIn("1|[S2] うん、いいよ", message)
        prompt = build_translation_prompt("zh", "movie", has_speaker_tags=True)
        self.assertIn("[S1]/[S2]", prompt)
        parsed = parse_numbered_lines_ordered("0|[S1] 没事吧？\n1|S2: 嗯，挺好的", [0, 1])
        self.assertEqual(parsed.matched, {0: "没事吧？", 1: "嗯，挺好的"})

    def test_vocalization_bypass_translates_locally_without_llm_calls(self) -> None:
        self.assertEqual(translate_vocalization_locally("あああ", "zh"), "啊")
        self.assertEqual(translate_vocalization_locally("はぁ…", "zh-CN"), "哈")
        self.assertEqual(translate_vocalization_locally("うん。", "zh"), "嗯。")
        self.assertIsNone(translate_vocalization_locally("ありがとう", "zh"))

        called_batches: list[list[str]] = []

        class CountingProvider:
            def translate_batch(self, texts: list[str], target_language: str) -> list[str]:
                called_batches.append(list(texts))
                return ["你好" for _ in texts]

        translator = ChunkedTranslator(
            CountingProvider(),
            "general",
            "",
            skip_vocalization_llm=True,
            max_workers=2,
        )
        result = translator.translate_language(
            [
                {"start": 0.0, "end": 1.0, "text": "あああ"},
                {"start": 1.0, "end": 2.0, "text": "こんにちは"},
                {"start": 2.0, "end": 3.0, "text": "ん"},
            ],
            "zh",
        )
        self.assertEqual(result, ["啊", "你好", "嗯"])
        self.assertEqual(called_batches, [["こんにちは"]])

    def test_refusal_split_and_keep_source_isolates_only_refused_line_and_renders_srt(self) -> None:
        provider = LLMTranslationProvider.__new__(LLMTranslationProvider)
        provider.max_requests_per_chunk = 8
        provider.max_split_depth = 4
        provider.transient_retries = 0
        provider.refusal_policy = "split_and_keep_source"

        def fake_request(prompt, user_content, cancel_token=None, *, target_language="", chunk=None, attempt=1):
            lines = chunk.main_segments
            if any("SENSITIVE" in line.text for line in lines):
                raise PipelineError("refused", {"failure_kind": "explicit_refusal", "retryable": False}, error_code="LLM_EMPTY_RESPONSE")
            return "\n".join(f"{line.index}|已翻译{line.index}" for line in lines)

        provider._request_translation = fake_request
        segments = [
            {"start": 0.0, "end": 1.0, "text": "こんにちは"},
            {"start": 1.0, "end": 2.0, "text": "SENSITIVE台詞"},
            {"start": 2.0, "end": 3.0, "text": "ありがとう"},
            {"start": 3.0, "end": 4.0, "text": "またね"},
        ]
        translator = ChunkedTranslator(provider, "general", "", allow_source_fallback=True, max_workers=2)
        translated = translator.translate_language(segments, "zh")
        self.assertEqual(translated, ["已翻译0", "SENSITIVE台詞", "已翻译2", "已翻译3"])

        with tempfile.TemporaryDirectory() as folder:
            cfg = copy_default_config()
            cfg["translation"]["refusal_policy"] = "split_and_keep_source"
            cfg["subtitle"]["bilingual"] = False
            ctx = TaskContext(1, str(Path(folder) / "demo.mp4"), cfg, Path(folder) / "work")
            paths = render_srt(ctx, segments, {"zh": translated})
            content = Path(paths[0]).read_text(encoding="utf-8")
            self.assertIn("已翻译0", content)
            self.assertIn("SENSITIVE台詞", content)
            self.assertIn("已翻译3", content)

    def test_config_validates_concurrency_refusal_policy_and_no_speech_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Database(str(Path(folder) / "cfg.db"))
            db.initialize()
            updated = db.update_config(
                {
                    "translation": {"concurrency": 4, "refusal_policy": "split_and_keep_source"},
                    "whisper": {"advanced": {"whisperx_no_speech_threshold": 0.5}},
                }
            )
            self.assertEqual(updated["translation"]["concurrency"], 4)
            self.assertEqual(updated["translation"]["refusal_policy"], "split_and_keep_source")
            self.assertEqual(updated["whisper"]["advanced"]["whisperx_no_speech_threshold"], 0.5)
            with self.assertRaises(ValueError):
                db.update_config({"translation": {"concurrency": 16}})
            with self.assertRaises(ValueError):
                db.update_config({"translation": {"refusal_policy": "invalid_policy"}})
            with self.assertRaises(ValueError):
                db.update_config({"whisper": {"advanced": {"whisperx_no_speech_threshold": 1.5}}})

    def test_normalize_aligned_words_repairs_stretched_punctuation_and_isolated_untimed_word(self) -> None:
        raw = {
            "start": 0.0,
            "end": 5.0,
            "text": "大野誰？売主だよ。",
            "words": [
                {"word": "大", "start": 0.1, "end": 0.4},
                {"word": "野", "start": 0.4, "end": 0.7},
                {"word": "誰", "start": 0.7, "end": 1.0},
                {"word": "？", "start": 1.0, "end": 2.8},  # absorbed 1.8s pause between A and B
                {"word": "売", "start": 2.8, "end": 3.1},
                {"word": "主"},  # isolated untimed kanji skipped by wav2vec2
                {"word": "だ", "start": 3.5, "end": 3.8},
                {"word": "よ", "start": 3.8, "end": 4.2},
                {"word": "。", "start": 4.2, "end": 5.0},
            ],
        }
        repaired = normalize_aligned_words(raw)
        self.assertEqual(alignment_issues(repaired), [])
        # Punctuation clamped back to 1.0 so the 1.8s pause stays intact between A and B.
        self.assertEqual(repaired["words"][3]["end"], 1.0)
        self.assertEqual(repaired["words"][5]["start"], 3.1)
        self.assertEqual(repaired["words"][5]["end"], 3.5)

        split = clean_segments([repaired], single_speaker_display=True)
        self.assertEqual([s["text"] for s in split], ["大野誰？", "売主だよ。"])
        self.assertLessEqual(split[0]["end"], 1.1)
        self.assertGreaterEqual(split[1]["start"], 2.7)

    def test_untimed_multisection_splits_multi_sentence_dialogue_and_long_commas(self) -> None:
        untimed_multi = {
            "start": 531.21,
            "end": 541.28,
            "text": "おい、やめろよ。やめろって言ってるだろ！おい、いい加減にしろ。ほら早く閉めろ。冗談だよ。",
        }
        result = clean_segments([untimed_multi], max_duration=6.0, max_chars=20, single_speaker_display=True)
        self.assertEqual(
            [s["text"] for s in result],
            ["おい、やめろよ。", "やめろって言ってるだろ！", "おい、いい加減にしろ。", "ほら早く閉めろ。", "冗談だよ。"],
        )
        self.assertAlmostEqual(result[0]["start"], 531.21, places=2)
        self.assertAlmostEqual(result[-1]["end"], 541.28, places=2)
        for left, right in zip(result, result[1:]):
            self.assertLessEqual(left["end"], right["start"] + 0.01)

        untimed_long_commas = {
            "start": 0.0,
            "end": 10.0,
            "text": "雨は降っていたけど、駅前の小さな喫茶店で、久しぶりにゆっくり話せて、本当に楽しかったよ。",
        }
        comma_result = clean_segments([untimed_long_commas], max_duration=6.0, max_chars=20, single_speaker_display=True)
        self.assertGreaterEqual(len(comma_result), 2)
        self.assertEqual("".join(s["text"] for s in comma_result), untimed_long_commas["text"])

    def test_post_translation_splitter_splits_dashes_questions_and_protects_tiny_shards(self) -> None:
        segments = [
            {"start": 0.0, "end": 8.0, "text": "さっきの映画面白かったでしょ何言ってんの"},
            {"start": 10.0, "end": 18.0, "text": "あいつはいつも遅刻するんだよケンジ"},
            {"start": 20.0, "end": 24.0, "text": "明日も一緒に散歩しようよほら"},
        ]
        translated = [
            "小红，刚才那部电影挺好看的吧？你在说什么啊？你刚才不是笑得很开心吗？",
            "那家伙每次开会都要迟到。——小明。",
            "明天也一起去公园散步吧？来，",
        ]
        srt = build_srt_content(
            segments,
            translated,
            replace_source=True,
            single_speaker_display=True,
            max_duration=6.0,
            max_chars=20,
        )
        # First cue split into 3 distinct questions.
        self.assertIn("\n小红，刚才那部电影挺好看的吧？\n", srt)
        self.assertIn("\n你在说什么啊？\n", srt)
        self.assertIn("\n你刚才不是笑得很开心吗？\n", srt)
        # Second cue split on '——' with dash stripped and short reply '小明。' preserved.
        self.assertIn("\n那家伙每次开会都要迟到。\n", srt)
        self.assertIn("\n小明。\n", srt)
        self.assertNotIn("——", srt)
        # Third cue must NOT split off the 1-char trailing comma shard '来，'.
        self.assertIn("\n明天也一起去公园散步吧？来，\n", srt)

    def test_atomic_write_falls_back_in_place_on_persistent_smb_permission_error(self) -> None:
        from app.translation_cache import _atomic_write

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "translation_progress.json"
            target.write_text('{"old": true}', encoding="utf-8")
            with (
                patch.object(Path, "replace", side_effect=PermissionError(13, "Permission denied")),
                patch("app.translation_cache.time.sleep"),
            ):
                _atomic_write(target, {"updated": 123})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"updated": 123})
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_checkpoint_concurrent_record_batch_is_thread_safe(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from app.translation_cache import TranslationCheckpoint

        config = copy_default_config()["translation"]
        segments = [{"text": f"line {idx}"} for idx in range(40)]
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "translation_progress.json"
            checkpoint = TranslationCheckpoint(
                target,
                segments,
                config,
                lambda lang: f"prompt-{lang}",
                lambda src, tr, lang: bool(tr),
            )

            def write_slice(start: int) -> None:
                items = [(idx, f"译文{idx}") for idx in range(start, start + 5)]
                checkpoint.record_batch("zh", items)

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(write_slice, range(0, 40, 5)))

            persisted = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(len(persisted["languages"]["zh"]), 40)
            for idx in range(40):
                self.assertEqual(persisted["languages"]["zh"][str(idx)]["text"], f"译文{idx}")
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_translate_segments_flushes_checkpoint_per_batch_not_per_line(self) -> None:
        from app.pipeline import TaskContext, translate_segments
        from app.translation_cache import _atomic_write as real_atomic_write

        config = copy_default_config()
        config["translation"]["chunk_size"] = 12
        config["translation"]["concurrency"] = 2
        config["translation"]["skip_vocalization_llm"] = False
        segments = [{"start": float(i), "end": float(i + 1), "text": f"hello line {i}"} for i in range(12)]

        class _BatchProvider(LLMTranslationProvider):
            def __init__(self) -> None:
                self.max_requests_per_chunk = 4
                self.max_split_depth = 2
                self.transient_retries = 0
                self.refusal_policy = "stop"

            def _request_translation(self, prompt, user_content, cancel_token=None, **kwargs):
                chunk = kwargs["chunk"]
                return "\n".join(f"{line.index}|译文{line.index}" for line in chunk.main_segments)

        write_calls = 0

        def counting_atomic_write(path: Path, value: dict):
            nonlocal write_calls
            write_calls += 1
            return real_atomic_write(path, value)

        with tempfile.TemporaryDirectory() as folder:
            context = TaskContext(1, str(Path(folder) / "video.mp4"), config, Path(folder) / "work")
            with (
                patch("app.pipeline.get_translation_provider", return_value=_BatchProvider()),
                patch("app.translation_cache._atomic_write", side_effect=counting_atomic_write),
            ):
                result = translate_segments(context, segments)
        self.assertEqual(result["zh"], [f"译文{i}" for i in range(12)])
        # 1 initial checkpoint.save() + 1 batched flush for the 12-line chunk (not 13 writes).
        self.assertEqual(write_calls, 2)


if __name__ == "__main__":
    unittest.main()
