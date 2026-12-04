from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletionChunk

from app.defaults import copy_default_config
from app.llm import LLMError, LLMMessage, create_llm_client
from app.main import create_app
from app.pipeline import (CancellationRequested, LLMTranslationProvider, PipelineError, TaskContext,
    build_chunks, build_translation_prompt, get_intermediate_path, migrate_legacy_translation_checkpoint,
    translation_line_is_valid, translate_segments)
from app.runtime import _extract_failure_diagnostics
from app.store import Database
from app.translation_cache import TranslationCheckpoint, legacy_fingerprint, validate_translation_settings


def sdk_chunk(delta=None, finish=None, usage=None):
    return ChatCompletionChunk.model_validate({"id": "synthetic", "object": "chat.completion.chunk",
        "created": 0, "model": "synthetic", "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
        **({"usage": usage} if usage else {})})


def limit_error(kind="empty_at_limit"):
    return PipelineError("synthetic limit", {"finish_reason": "length", "failure_kind": kind, "retryable": True},
                         error_code="LLM_EMPTY_RESPONSE")


class StreamDiagnosticsTests(unittest.TestCase):
    @patch("app.llm.providers.OpenAI")
    def test_real_sdk_extras_usage_and_stream_cleanup(self, openai):
        stream = Mock()
        stream.__iter__ = Mock(return_value=iter([
            sdk_chunk({"reasoning_content": "private reasoning"}),
            sdk_chunk({"content": None}, "length", {"prompt_tokens": 12, "completion_tokens": 8192,
                "total_tokens": 8204, "completion_tokens_details": {"reasoning_tokens": 8192}}),
        ]))
        openai.return_value.chat.completions.create.return_value = stream
        client = create_llm_client("openai-compatible", "https://example.invalid", "synthetic-key", "model", 30)
        with self.assertRaises(LLMError) as raised:
            client.complete([LLMMessage("user", "private source")])
        details = raised.exception.details
        self.assertEqual(details["failure_kind"], "reasoning_without_answer_at_limit")
        self.assertEqual(details["reasoning_chars"], len("private reasoning"))
        self.assertIn("reasoning_content", details["actual_delta_keys"])
        self.assertNotIn("function_call", details["actual_delta_keys"])
        self.assertEqual(details["usage"]["reasoning_tokens"], 8192)
        self.assertNotIn("private", json.dumps(details))
        stream.close.assert_called_once()
        stored = _extract_failure_diagnostics(raised.exception)
        self.assertEqual(stored["reasoning_chars"], len("private reasoning"))
        self.assertEqual(stored["failure_kind"], details["failure_kind"])

    @patch("app.llm.providers.OpenAI")
    def test_8134_empty_chunks_are_not_assumed_to_be_reasoning(self, openai):
        openai.return_value.chat.completions.create.return_value = iter(
            [sdk_chunk({"content": None})] * 8133 + [sdk_chunk({}, "length")])
        client = create_llm_client("openai-chat", "https://example.invalid", "key", "model", 30, 4096)
        with self.assertRaises(LLMError) as raised:
            client.complete([LLMMessage("user", "hello")])
        self.assertEqual(raised.exception.details["chunk_count"], 8134)
        self.assertEqual(raised.exception.details["failure_kind"], "empty_at_limit")
        self.assertEqual(raised.exception.details["content_chars"], 0)
        self.assertNotIn("usage", raised.exception.details)
        self.assertEqual(openai.return_value.chat.completions.create.call_args.kwargs["max_tokens"], 4096)

    @patch("app.llm.providers.OpenAI")
    def test_usage_can_prove_hidden_reasoning_without_exposing_its_text(self, openai):
        openai.return_value.chat.completions.create.return_value = iter([sdk_chunk({}, "length", {
            "prompt_tokens": 12, "completion_tokens": 8192, "total_tokens": 8204,
            "completion_tokens_details": {"reasoning_tokens": 8192}})])
        client = create_llm_client("openai-chat", "https://example.invalid", "key", "model", 30)
        with self.assertRaises(LLMError) as raised:
            client.complete([LLMMessage("user", "hello")])
        self.assertEqual(raised.exception.details["failure_kind"], "reasoning_without_answer_at_limit")
        self.assertEqual(raised.exception.details["reasoning_chars"], 0)
        self.assertTrue(raised.exception.details["reasoning_present"])

    @patch("app.llm.providers.OpenAI")
    def test_refusal_precedes_length_even_with_some_content(self, openai):
        openai.return_value.chat.completions.create.return_value = iter([
            sdk_chunk({"content": "0|partial", "refusal": "private refusal"}, "length")])
        client = create_llm_client("openai-chat", "https://example.invalid", "key", "model", 30)
        with self.assertRaises(LLMError) as raised:
            client.complete([LLMMessage("user", "hello")])
        self.assertEqual(raised.exception.details["failure_kind"], "explicit_refusal")
        self.assertFalse(raised.exception.details["retryable"])
        self.assertEqual(raised.exception.partial_text, "")
        self.assertNotIn("private refusal", json.dumps(raised.exception.details))

    @patch("app.llm.providers.OpenAI")
    def test_stream_closed_on_cooperative_cancel(self, openai):
        stream = Mock()
        stream.__iter__ = Mock(return_value=iter([sdk_chunk({"content": "hello"})]))
        openai.return_value.chat.completions.create.return_value = stream
        client = create_llm_client("openai-chat", "https://example.invalid", "key", "model", 30)
        check = Mock(side_effect=[None, CancellationRequested("translate")])
        with self.assertRaises(CancellationRequested):
            client.complete([LLMMessage("user", "hello")], check)
        stream.close.assert_called_once()

    @patch("app.llm.providers.OpenAI")
    def test_truncated_sdk_response_reaches_recovery_without_logging_text(self, openai):
        openai.return_value.chat.completions.create.side_effect = [
            iter([sdk_chunk({"content": "0|完整译文\n1|截断正文"}, "length")]),
            iter([sdk_chunk({"content": "1|完整补译"}, "stop")]),
        ]
        provider = LLMTranslationProvider("openai-compatible", "https://example.invalid", "key", "model", 30)
        with self.assertLogs("app.pipeline", level="ERROR") as logs:
            result = provider.translate_chunk(build_chunks([{"text": "one"}, {"text": "two"}])[0], "zh", "general", "")
        self.assertEqual(result, ["完整译文", "完整补译"])
        self.assertNotIn("截断正文", "\n".join(logs.output))
        self.assertNotIn("完整译文", "\n".join(logs.output))


class RecoveryTests(unittest.TestCase):
    def provider(self, request):
        provider = LLMTranslationProvider.__new__(LLMTranslationProvider)
        provider.max_requests_per_chunk = 8
        provider.max_split_depth = 4
        provider.transient_retries = 1
        provider._request_translation = Mock(side_effect=request)
        return provider

    def test_length_failure_splits_only_missing_lines(self):
        def request(*args, **kwargs):
            lines = kwargs["chunk"].main_segments
            if len(lines) > 2:
                raise limit_error()
            return "\n".join(f"{line.index}|译文{line.index}" for line in lines)
        provider = self.provider(request)
        chunks = build_chunks([{"text": "source"} for _ in range(19)])
        result = provider.translate_chunk(chunks[1], "zh", "general", "")
        self.assertEqual(result, [f"译文{i}" for i in range(15, 19)])
        calls = [c.kwargs["chunk"].main_segments for c in provider._request_translation.call_args_list]
        self.assertEqual([[line.index for line in lines] for lines in calls], [[15, 16, 17, 18], [15, 16], [17, 18]])

    def test_truncated_last_line_is_retried_and_prefix_saved(self):
        error = limit_error("truncated_answer")
        error.partial_text = "0|完整\n1|可能截断"
        provider = self.provider([error, "1|完成"])
        completed = Mock()
        result = provider.translate_chunk(build_chunks([{"text": "one"}, {"text": "two"}])[0], "zh", "general", "",
                                          on_line_complete=completed)
        self.assertEqual(result, ["完整", "完成"])
        self.assertEqual([line.index for line in provider._request_translation.call_args.kwargs["chunk"].main_segments], [1])
        self.assertEqual(completed.call_count, 2)

    def test_budget_exhaustion_does_not_restart_language(self):
        provider = self.provider(lambda *a, **kw: "invalid")
        config = copy_default_config()
        config["translation"]["max_retries"] = 10
        with tempfile.TemporaryDirectory() as folder:
            context = TaskContext(1, str(Path(folder) / "video.mp4"), config, Path(folder) / "work")
            with patch("app.pipeline.get_translation_provider", return_value=provider):
                with self.assertRaises(PipelineError) as raised:
                    translate_segments(context, [{"text": "one"}, {"text": "two"}])
            self.assertEqual(provider._request_translation.call_count, 8)
            self.assertEqual(raised.exception.details["request_count"], 8)
            self.assertFalse(raised.exception.details["retryable"])

    def test_explicit_refusal_is_not_split_or_retried(self):
        error = PipelineError("refused", {"failure_kind": "explicit_refusal", "retryable": False})
        provider = self.provider([error])
        with self.assertRaises(PipelineError):
            provider.translate_chunk(build_chunks([{"text": "one"}, {"text": "two"}])[0], "zh", "general", "")
        self.assertEqual(provider._request_translation.call_count, 1)

    def test_cancellation_during_backoff_does_not_send_retry(self):
        from app.pipeline import CancellationToken
        error = PipelineError("limited", {"retry_after_seconds": 60}, error_code="LLM_RATE_LIMIT")
        provider = self.provider([error])
        token = Mock(spec=CancellationToken)
        token.raise_if_cancelled.return_value = None
        token.wait.side_effect = CancellationRequested("translate")
        with self.assertRaises(CancellationRequested):
            provider.translate_chunk(build_chunks([{"text": "one"}])[0], "zh", "general", "", token)
        self.assertEqual(provider._request_translation.call_count, 1)
        token.wait.assert_called_once_with(60, "translate")

    def test_source_character_budget_and_settings_validation(self):
        self.assertEqual([len(c.main_segments) for c in build_chunks([{"text": "abc"}] * 5, max_source_chars=7)], [2, 2, 1])
        for settings in ({"chunk_size": 0}, {"max_requests_per_chunk": True}, {"max_output_tokens": -1}):
            with self.assertRaises(ValueError):
                validate_translation_settings(settings)
        with self.assertRaises(ValueError):
            build_chunks([{"text": "hello"}], chunk_size=0)


class CacheTests(unittest.TestCase):
    def checkpoint(self, path, config):
        return TranslationCheckpoint(path, [{"text": "hello"}], config,
            lambda lang: build_translation_prompt(lang, config.get("content_type", "general"), config.get("custom_prompt", "")),
            translation_line_is_valid)

    def test_runtime_changes_and_added_language_reuse_model_changes_isolate(self):
        config = copy_default_config()["translation"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "translation_progress.json"
            first = self.checkpoint(path, config)
            first.record("zh", 0, "你好")
            config.update(timeout_seconds=120, max_retries=3, api_key="new-key", max_output_tokens=16384,
                          chunk_size=5, max_requests_per_chunk=4)
            resumed = self.checkpoint(path, config)
            self.assertEqual(resumed.cached["zh"], {0: "你好"})
            resumed.save()
            config["target_languages"] = ["zh", "en"]
            added = self.checkpoint(path, config)
            self.assertEqual(added.cached["zh"], {0: "你好"})
            self.assertEqual(added.cached["en"], {})
            added.save()
            model = config["model"]
            config["model"] = "another-model"
            switched = self.checkpoint(path, config)
            self.assertEqual(switched.cached["zh"], {})
            switched.save()
            config["model"] = model
            self.assertEqual(self.checkpoint(path, config).cached["zh"], {0: "你好"})

    def test_legacy_identity_requires_proof_and_keeps_original(self):
        config = copy_default_config()["translation"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "translation_progress.json"
            legacy = {"fingerprint": legacy_fingerprint([{"text": "hello"}], config),
                "languages": {"zh": {"0": {"status": "translated", "text": "你好"}}}}
            path.write_text(json.dumps(legacy), encoding="utf-8")
            valid = self.checkpoint(path, config)
            self.assertEqual(valid.cached["zh"], {0: "你好"})
            self.assertTrue(list((path.parent / "translation_cache").glob("legacy-*.json")))
            config["model"] = "changed"
            unknown = self.checkpoint(path, config)
            self.assertEqual(unknown.cached["zh"], {})
            self.assertEqual(unknown.cache_reason, "legacy_identity_unknown")

    def test_custom_prompt_overrides_unused_preset(self):
        config = copy_default_config()["translation"]
        config["custom_prompt"] = "custom tone"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "translation_progress.json"
            self.checkpoint(path, config).record("zh", 0, "你好")
            config["content_type"] = "movie"
            self.assertEqual(self.checkpoint(path, config).cached["zh"], {0: "你好"})
            config["custom_prompt"] = "different tone"
            self.assertEqual(self.checkpoint(path, config).cached["zh"], {})

    def test_readonly_preview_and_legacy_rollback(self):
        config = copy_default_config()["translation"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "translation_progress.json"
            legacy = {"fingerprint": legacy_fingerprint([{"text": "hello"}], config),
                "languages": {"zh": {"0": {"status": "translated", "text": "你好"}}}}
            original = json.dumps(legacy).encode()
            path.write_bytes(original)
            preview = TranslationCheckpoint(path, [{"text": "hello"}], config,
                lambda lang: build_translation_prompt(lang), translation_line_is_valid, preserve=False)
            self.assertEqual(preview.cached["zh"], {0: "你好"})
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse((Path(folder) / "translation_cache").exists())
            upgraded = self.checkpoint(path, config)
            upgraded.save()
            legacy_backup = next((Path(folder) / "translation_cache").glob("legacy-*.json"))
            # Restore the original v1 structure that the old application can read.
            path.write_bytes(legacy_backup.read_bytes())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), legacy)


class ReliabilityApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.database = Database(str(self.base / "config.db"))
        self.database.initialize()
        self.addCleanup(self.database.close)
        self.database.update_config({"processing": {"work_dir": str(self.base / "work"), "max_retries": 3},
                                    "translation": {"enabled": True, "api_key": "synthetic-key"}})
        path = self.base / "video.mp4"
        path.write_bytes(b"synthetic video")
        observed = self.database.observe_file(str(path), path.stat().st_size, path.stat().st_mtime)
        task = self.database.create_task(observed["file_id"], str(path), path.stat().st_size, path.stat().st_mtime)
        self.task = self.database.claim_next_pending_task()
        self.assertEqual(task["id"], self.task["id"])
        self.context = TaskContext(task["id"], str(path), self.task["config_snapshot"], self.base / "work" / str(task["id"]))
        get_intermediate_path(self.context, "processed_segments.json", create=True).write_text(
            json.dumps([{"start": 0, "end": 1, "text": "hello"}]), encoding="utf-8")
        self.database.mark_task_failure(task["id"], "translate", "synthetic failure", {
            "error_code": "LLM_EMPTY_RESPONSE", "failure_kind": "empty_at_limit", "retryable": False,
            "chunk_start_index": 0, "chunk_end_index": 0, "target_language": "zh"})
        app = create_app()
        app.state.database = self.database
        self.client = TestClient(app)

    def test_nonretryable_failure_preserves_artifacts_and_does_not_queue(self):
        task = self.database.get_task(self.task["id"])
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["retry_count"], 0)
        self.assertTrue(get_intermediate_path(self.context, "processed_segments.json").exists())

    def test_connection_test_uses_custom_prompt_and_output_limit(self):
        with patch("app.llm.providers.OpenAI") as openai:
            openai.return_value.chat.completions.create.return_value = iter([sdk_chunk({"content": "0|连接检查"}, "stop")])
            response = self.client.post("/api/translation/test", json={"llm_type": "openai-compatible",
                "api_key": "synthetic-key", "model": "model", "custom_prompt": "custom tone", "max_output_tokens": 2048})
            self.assertTrue(response.json()["success"])
            request = openai.return_value.chat.completions.create.call_args.kwargs
            self.assertIn("custom tone", request["messages"][0]["content"])
            self.assertEqual(request["max_tokens"], 2048)
            self.assertNotIn("LLM_EMPTY_RESPONSE", json.dumps(response.json()))

    def test_diagnostic_preview_is_readonly_and_execution_is_one_request(self):
        url = f"/api/tasks/{self.task['id']}/translation-diagnostic"
        with patch("app.llm.providers.OpenAI") as openai:
            plan = self.client.get(url).json()
            openai.assert_not_called()
            openai.return_value.chat.completions.create.return_value = iter([sdk_chunk({"content": "0|你好"}, "stop")])
            result = self.client.post(url, json={"configuration_fingerprint": plan["configuration_fingerprint"]})
            self.assertTrue(result.json()["success"])
            self.assertEqual(openai.return_value.chat.completions.create.call_count, 1)
            self.assertNotIn("你好", json.dumps(result.json(), ensure_ascii=False))
        self.assertEqual(self.database.get_task(self.task["id"])["status"], "failed")

    def test_changed_config_prevents_sending_previewed_request(self):
        url = f"/api/tasks/{self.task['id']}/translation-diagnostic"
        plan = self.client.get(url).json()
        self.database.update_config({"translation": {"model": "changed"}})
        with patch("app.llm.providers.OpenAI") as openai:
            response = self.client.post(url, json={"configuration_fingerprint": plan["configuration_fingerprint"]})
            self.assertEqual(response.status_code, 409)
            openai.assert_not_called()

    def test_legacy_migration_before_claiming_overwrites_snapshot(self):
        old = self.task["config_snapshot"]["translation"]
        path = get_intermediate_path(self.context, "translation_progress.json")
        path.write_text(json.dumps({"fingerprint": legacy_fingerprint([{"text": "hello"}], old),
            "languages": {"zh": {"0": {"status": "translated", "text": "你好"}}}}), encoding="utf-8")
        self.database.update_config({"translation": {"timeout_seconds": 120}})
        original = path.read_bytes()
        preview = self.client.get(f"/api/tasks/{self.task['id']}/resume-check").json()
        self.assertEqual(preview["verified_lines"], 1)
        self.assertEqual(path.read_bytes(), original)
        # Claiming an automatically queued retry must migrate against the old snapshot first.
        with self.database.connect() as connection:
            connection.execute("UPDATE tasks SET status='pending' WHERE id=?", (self.task["id"],))
        self.database.claim_next_pending_task()
        current = self.database.get_config()["translation"]
        checkpoint = TranslationCheckpoint(path, [{"text": "hello"}], current,
            lambda lang: build_translation_prompt(lang), translation_line_is_valid)
        self.assertEqual(checkpoint.cached["zh"], {0: "你好"})

    def test_invalid_settings_return_400(self):
        response = self.client.put("/api/config", json={"translation": {"chunk_size": 0}})
        self.assertEqual(response.status_code, 400)
