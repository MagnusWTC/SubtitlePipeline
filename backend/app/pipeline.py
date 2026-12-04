from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.segment_cleaner import (clean_segments, compress_repetitions, has_spoken_text,
                                 join_subtitle_text, vocalization_key, _display_length,
                                 _ends_with_sentence_punctuation, _semantic_boundaries)

logger = logging.getLogger(__name__)

CHUNK_SIZE = 15
CONTEXT_SIZE = 5
MAX_CHUNK_WORKERS = 1
MAX_CHUNK_RETRIES = 5
MAX_PARTIAL_RETRIES = 3
MIN_SUBTITLE_DURATION_SECONDS = 0.8
MAX_SUBTITLE_DURATION_SECONDS = 7.0
FFMPEG_TIMEOUT_SECONDS = 7200
FFMPEG_POLL_INTERVAL_SECONDS = 0.25
FFMPEG_TERMINATE_TIMEOUT_SECONDS = 5.0

TRANSLATION_PRESETS = {
    "general": "You are a professional subtitle translator. Keep the translation natural, accurate, concise, and easy to read on screen.",
    "movie": "You are a professional film and TV subtitle translator. Keep dialogue natural and conversational, preserve character voice, and localize idioms smoothly.",
    "documentary": "You are a documentary subtitle translator. Keep the tone clear, informative, and slightly formal. Preserve important terms accurately.",
    "anime": "You are an anime subtitle translator. Preserve character tone, emotional rhythm, and genre-specific expressions while keeping subtitles natural.",
    "tech_talk": "You are a technical talk subtitle translator. Keep terminology precise, preserve key English technical terms when appropriate, and maintain logical clarity.",
    "variety_show": "You are a variety show subtitle translator. Keep the tone lively, witty, and audience-friendly while preserving humor and timing.",
    "news": "You are a news subtitle translator. Keep the tone formal, objective, and consistent with standard naming conventions for people and places.",
}

FORMAT_INSTRUCTION = (
    "Translate the numbered lines into {target_language}. "
    'Return exactly one line per item using the format "编号|译文". '
    "Only translate the [翻译] section when it exists. "
    "The [上文] and [下文] sections are context only and must not be translated. "
    "If no [翻译] section exists, translate all numbered lines. "
    "Keep the same ids and line count as the content to translate. "
    "Do not output markdown, JSON, code fences, explanations, or any extra text."
)


_SPEAKER_TAG_PREFIX = re.compile(r"^\s*(?:\[(?:S\d+|SPEAKER_\d+)\]|(?:S\d+|SPEAKER_\d+)\s*[:：])\s*", re.IGNORECASE)
_ZH_VOCALIZATION_MAP = {
    "あ": "啊",
    "う": "唔",
    "え": "诶",
    "お": "哦",
    "ん": "嗯",
    "うん": "嗯",
    "はぁ": "哈",
    "啊": "啊",
    "呀": "呀",
    "嗯": "嗯",
    "唔": "唔",
    "呜": "呜",
    "哦": "哦",
    "喔": "喔",
    "呃": "呃",
    "哈": "哈",
    "呵": "呵",
    "哼": "哼",
    "诶": "诶",
    "欸": "欸",
}


def translate_vocalization_locally(text: str, target_language: str) -> str | None:
    """Translate pure single-unit vocalizations locally for Chinese targets to save LLM calls."""
    target = target_language.strip().lower().replace("_", "-")
    if not target.startswith("zh"):
        return None
    key = vocalization_key(text)
    if not key:
        return None
    mapped = _ZH_VOCALIZATION_MAP.get(key)
    if not mapped:
        return None
    ending = re.search(r"[。！？!?]+$", text.strip())
    return mapped + (ending.group() if ending else "")


def build_translation_prompt(
    target_language: str,
    content_type: str = "general",
    custom_prompt: str = "",
    *,
    has_speaker_tags: bool = False,
) -> str:
    style_prompt = custom_prompt.strip() or TRANSLATION_PRESETS.get(content_type, TRANSLATION_PRESETS["general"])
    if not custom_prompt.strip():
        style_prompt += " Preserve meaningful interjections, exclamations, and vocalizations; do not omit short utterances."
        if target_language.strip().lower().replace("_", "-") in {"zh", "zh-cn", "zh-hans"}:
            style_prompt += (
                " Translate into natural, concise Simplified Chinese. Use neighboring lines to understand complete sentences; "
                "do not merge subtitles or move translations between lines. Preserve the speaker's tone "
                "and intensity, and do not add information absent from the source."
            )
    speaker_hint = (
        " Lines prefixed with [S1]/[S2] indicate different speakers; use them only as context to keep "
        "tone, pronouns, and honorifics natural, and never include [S1]/[S2] tags in your output."
        if has_speaker_tags
        else ""
    )
    return (f"{style_prompt}\n\n{FORMAT_INSTRUCTION.format(target_language=target_language)}{speaker_hint} "
            "Translate every meaningful utterance, including short replies. Render a continuous repeated "
            "vocalization once; do not repeat its characters. Keep all other dialogue and its meaning.")


class PipelineError(RuntimeError):
    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
        *,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": str(self),
            "details": self.details,
        }


class TranslationRateLimitError(PipelineError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details, error_code="LLM_RATE_LIMIT")


class CancellationRequested(RuntimeError):
    def __init__(self, stage: str = "unknown") -> None:
        self.stage = stage
        super().__init__(f"任务已在阶段 {stage} 取消")


@dataclass(frozen=True)
class CancellationToken:
    """Read-only cancellation probe shared by long-running pipeline stages."""

    probe: Callable[[], bool]

    @classmethod
    def never(cls) -> "CancellationToken":
        return cls(lambda: False)

    def is_cancelled(self) -> bool:
        try:
            return bool(self.probe())
        except Exception:
            logger.exception("取消状态检查失败")
            return False

    def raise_if_cancelled(self, stage: str) -> None:
        if self.is_cancelled():
            raise CancellationRequested(stage)

    def wait(self, seconds: float, stage: str, interval: float = 0.1) -> None:
        deadline = time.monotonic() + max(seconds, 0)
        while True:
            self.raise_if_cancelled(stage)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(interval, remaining))


def _raise_if_cancelled(cancel_token: CancellationToken | None, stage: str) -> None:
    if cancel_token is not None:
        cancel_token.raise_if_cancelled(stage)


@dataclass
class TaskContext:
    task_id: int
    file_path: str
    config_snapshot: dict[str, Any]
    work_dir: Path
    intermediates_dir: Path | None = None
    using_fallback_intermediates: bool = False


from .asr import (
    ASRProvider,
    ASRProviderFactory,
    AnimeWhisperProvider,
    DEFAULT_DIARIZATION_MODEL,
    FasterWhisperProvider,
    QwenASRProvider,
    WhisperModelCache,
    WhisperXDiarizer,
    WhisperXProvider,
    resolve_diarization_hf_token,
    run_asr,
)
from .asr.aligners import QwenForcedAligner, WhisperXAligner
from .asr.helpers import normalize_asr_segments
from .asr.quality import collapse_recognition_loops, recognition_issues
from .asr.helpers import get_models_root
from .llm import (
    LLM_RATE_LIMIT,
    LLM_UNKNOWN_ERROR,
    LLMError,
    LLMMessage,
    LLMRateLimitError,
    create_llm_client,
    sanitize_diagnostic_data,
    public_diagnostics,
)
from .model_manager import DEFAULT_PROVIDER, infer_provider_from_model_name, normalize_provider_name


def _pipeline_error_from(exc: Exception, message: str | None = None) -> PipelineError:
    error_message = message or str(exc)
    details = getattr(exc, "details", None)
    error_code = getattr(exc, "error_code", None)
    if isinstance(exc, TranslationRateLimitError):
        return TranslationRateLimitError(error_message, details)
    return PipelineError(error_message, details, error_code=error_code)


def _diagnostic_log_payload(exc: Exception) -> dict[str, Any]:
    return sanitize_diagnostic_data(
        {
            "error_code": getattr(exc, "error_code", None),
            "message": str(exc),
            "details": public_diagnostics(getattr(exc, "details", None) or {}),
        }
    )


def _log_exception_safely(message: str, exc: Exception) -> None:
    """Log with logger.exception without exposing an upstream exception chain."""
    safe_error = PipelineError(
        str(sanitize_diagnostic_data(str(exc))),
        public_diagnostics(getattr(exc, "details", None) or {}),
        error_code=getattr(exc, "error_code", None),
    )
    try:
        raise safe_error from None
    except PipelineError:
        logger.exception(message)


STAGE_ALIAS_MAP = {
    "asr": "run_asr",
}
STAGE_PROGRESS = {
    "extract_audio": 10,
    "run_asr": 35,
    "align_segments": 45,
    "diarize": 50,
    "text_process": 55,
    "translate": 60,
    "subtitle_render": 95,
    "output_finalize": 100,
    "mux": 100,
}


@dataclass(frozen=True)
class ChunkLine:
    index: int
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class TranslationChunk:
    start_index: int
    context_before: list[ChunkLine]
    main_segments: list[ChunkLine]
    context_after: list[ChunkLine]
    use_sections: bool

    @property
    def has_speaker_tags(self) -> bool:
        return any(
            line.speaker
            for group in (self.context_before, self.main_segments, self.context_after)
            for line in group
        )


class TranslationProvider:
    def translate_batch(self, texts: list[str], target_language: str) -> list[str]:
        raise NotImplementedError


def normalize_stage_name(stage: str) -> str:
    return STAGE_ALIAS_MAP.get(str(stage), str(stage))


def _build_speaker_aliases(segments: list[dict[str, Any]]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for segment in segments:
        raw = str(segment.get("speaker") or "").strip()
        if raw and raw not in aliases:
            aliases[raw] = f"S{len(aliases) + 1}"
    return aliases


def _chunk_line(index: int, segment: dict[str, Any], speaker_aliases: dict[str, str] | None) -> ChunkLine:
    speaker = None
    if speaker_aliases:
        raw = str(segment.get("speaker") or "").strip()
        speaker = speaker_aliases.get(raw)
    return ChunkLine(index=index, text=str(segment["text"]), speaker=speaker)


def build_chunks(
    segments: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    context_size: int = CONTEXT_SIZE,
    max_source_chars: int = 0,
    *,
    include_speaker_context: bool = False,
) -> list[TranslationChunk]:
    if chunk_size < 1 or context_size < 0 or max_source_chars < 0:
        raise ValueError("字幕分块参数无效")
    if not segments:
        return []
    speaker_aliases = _build_speaker_aliases(segments) if include_speaker_context else None
    total = len(segments)
    use_sections = total > chunk_size
    chunks: list[TranslationChunk] = []
    start = 0
    while start < total:
        end = min(start + chunk_size, total)
        if max_source_chars > 0:
            chars = 0
            end = start
            while end < min(start + chunk_size, total):
                size = len(str(segments[end]["text"]))
                if end > start and chars + size > max_source_chars:
                    break
                chars += size
                end += 1
        context_before = [
            _chunk_line(index, segments[index], speaker_aliases)
            for index in range(max(0, start - context_size), start)
        ]
        main_segments = [_chunk_line(index, segments[index], speaker_aliases) for index in range(start, end)]
        context_after = [
            _chunk_line(index, segments[index], speaker_aliases)
            for index in range(end, min(total, end + context_size))
        ]
        chunks.append(
            TranslationChunk(
                start_index=start,
                context_before=context_before,
                main_segments=main_segments,
                context_after=context_after,
                use_sections=use_sections,
            )
        )
        start = end
    return chunks


def build_chunk_user_message(chunk: TranslationChunk) -> str:
    def format_lines(lines: list[ChunkLine]) -> str:
        return "\n".join(
            f"{line.index}|[{line.speaker}] {line.text}" if line.speaker else f"{line.index}|{line.text}"
            for line in lines
        )

    if not chunk.use_sections:
        return format_lines(chunk.main_segments)
    parts: list[str] = []
    if chunk.context_before:
        parts.extend(["[上文]", format_lines(chunk.context_before)])
    parts.extend(["[翻译]", format_lines(chunk.main_segments)])
    if chunk.context_after:
        parts.extend(["[下文]", format_lines(chunk.context_after)])
    return "\n\n".join(parts)


def strip_code_fence(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def strip_number_prefix(line: str) -> str:
    """Strip number prefix from translation line.

    Handles formats:
    - 编号|译文 (half-width pipe)
    - 编号｜译文 (full-width pipe)
    - 编号||译文 (double pipe)
    - 编号. 译文
    - 编号: 译文 / 编号：译文
    - 编号译文 (bare number, last resort)
    - |译文 (bare leading pipe, no number)
    """
    # Try numbered formats with delimiters first
    stripped = re.sub(r"^\s*\d+[|｜.:：]+\s*", "", line, count=1)
    if stripped != line:
        # Also strip any remaining leading pipes
        return stripped.lstrip("|｜").strip()

    # Bare leading pipe(s) with no number prefix
    if line.strip().startswith("|") or line.strip().startswith("｜"):
        return line.strip().lstrip("|｜").strip()

    # Last resort: bare number at start (e.g., "9怎么样？")
    stripped = re.sub(r"^\s*\d+", "", line, count=1)
    return stripped.strip()


@dataclass
class ParseResult:
    """Result of parsing numbered translation lines.

    ``matched`` maps expected line index -> translated text for all lines
    that were successfully parsed in order.  ``first_failed_position``
    is the 0-based position in ``expected_ids`` where the first gap or
    mismatch occurred (``None`` means everything matched).
    """
    matched: dict[int, str]
    first_failed_position: int | None


def parse_numbered_lines_ordered(
    raw_output: str,
    expected_ids: list[int],
) -> ParseResult:
    """Accept only a unique, nonempty, correctly ordered numbered prefix."""
    parsed: list[tuple[int, str] | None] = []
    for line in strip_code_fence(raw_output).splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.match(r"^(\d+)\s*[|｜.:：]+\s*(.*)$", line)
        if not match:
            match = re.match(r"^(\d+)(\D.*)$", line)
        if match:
            cleaned_text = _SPEAKER_TAG_PREFIX.sub("", match.group(2).strip()).strip()
            parsed.append((int(match.group(1)), cleaned_text))
        else:
            parsed.append(None)

    counts: dict[int, int] = {}
    for item in parsed:
        if item is not None:
            counts[item[0]] = counts.get(item[0], 0) + 1
    matches: dict[int, str] = {}
    for position, expected_id in enumerate(expected_ids):
        if position >= len(parsed):
            return ParseResult(matches, position)
        item = parsed[position]
        if item is None or item[0] != expected_id or not item[1] or counts[item[0]] != 1:
            return ParseResult(matches, position)
        matches[expected_id] = item[1]
    if len(parsed) != len(expected_ids):
        return ParseResult({}, 0)
    return ParseResult(matches, None)


def parse_numbered_lines(
    raw_output: str,
    expected_ids: list[int],
    source_texts: list[str] | None = None,
) -> list[str] | None:
    result = parse_numbered_lines_ordered(raw_output, expected_ids)
    if result.first_failed_position is None:
        return [result.matched[eid] for eid in expected_ids]
    return None


def parse_chunk_output(
    raw_output: str,
    expected_ids: list[int],
    source_texts: list[str],
    json_array_parser=None,
) -> list[str]:
    numbered = parse_numbered_lines(raw_output, expected_ids, source_texts)
    if numbered is None:
        raise PipelineError("翻译结果编号缺失、重复、错序或译文为空")
    return numbered


def translation_line_is_valid(
    source: str,
    translated: Any,
    language: str,
    *,
    allow_source_fallback: bool = False,
) -> bool:
    if not isinstance(translated, str) or not has_spoken_text(translated):
        return False
    if allow_source_fallback and translated.strip() == source.strip():
        return True
    target = language.strip().lower().replace("_", "-")
    if target.startswith("zh"):
        # Japanese long-vowel marks alone are not untranslated Japanese.
        if re.search(r"[\u3041-\u3096\u30a1-\u30fa]", translated):
            return False
        if (re.search(r"[a-zA-Z]", source) and (len(source.split()) >= 2 or re.search(r"\b[a-z]{4,}\b", source))
                and source.strip().casefold() == translated.strip().casefold()):
            return False
    return True


def validate_translation_lines(
    segments: list[dict[str, Any]],
    lines: Any,
    language: str = "",
    *,
    allow_source_fallback: bool = False,
) -> None:
    if not isinstance(lines, list) or len(lines) != len(segments):
        raise PipelineError("译文条数与原文不一致，已停止字幕输出", error_code="TRANSLATION_INCOMPLETE")
    failed = [index for index, (segment, line) in enumerate(zip(segments, lines))
              if has_spoken_text(str(segment["text"]))
              and not translation_line_is_valid(
                  str(segment["text"]),
                  line,
                  language,
                  allow_source_fallback=allow_source_fallback,
              )]
    if failed:
        raise PipelineError("译文为空、不是目标语言或包含未翻译原文，已停止字幕输出",
                            {"failed_ids": failed, "target_language": language}, error_code="TRANSLATION_INCOMPLETE")


class ChunkedTranslator:
    def __init__(
        self,
        provider: TranslationProvider,
        content_type: str,
        custom_prompt: str,
        on_chunk_complete=None,
        cancel_token: CancellationToken | None = None,
        on_line_complete=None,
        on_batch_complete=None,
        cached_results: dict[str, dict[int, str]] | None = None,
        chunk_size: int = CHUNK_SIZE,
        max_source_chars: int = 0,
        *,
        max_workers: int = MAX_CHUNK_WORKERS,
        include_speaker_context: bool = False,
        skip_vocalization_llm: bool = False,
        allow_source_fallback: bool = False,
    ):
        self.provider = provider
        self.content_type = content_type
        self.custom_prompt = custom_prompt
        self.on_chunk_complete = on_chunk_complete
        self.cancel_token = cancel_token
        self.on_line_complete = on_line_complete
        self.on_batch_complete = on_batch_complete
        self.cached_results = cached_results if cached_results is not None else {}
        self.chunk_size = chunk_size
        self.max_source_chars = max_source_chars
        self.max_workers = max(1, int(max_workers))
        self.include_speaker_context = include_speaker_context
        self.skip_vocalization_llm = skip_vocalization_llm
        self.allow_source_fallback = allow_source_fallback
        self._cache_lock = threading.Lock()

    def translate_language(self, segments: list[dict[str, Any]], target_language: str) -> list[str]:
        _raise_if_cancelled(self.cancel_token, "translate")
        speaker_aliases = _build_speaker_aliases(segments) if self.include_speaker_context else None
        chunks = build_chunks(
            segments,
            self.chunk_size,
            CONTEXT_SIZE,
            self.max_source_chars,
            include_speaker_context=self.include_speaker_context,
        )
        if not chunks:
            return []
        cached = self.cached_results.setdefault(target_language, {})
        if self.skip_vocalization_llm:
            local_batch: list[tuple[int, str]] = []
            for index, segment in enumerate(segments):
                if index in cached:
                    continue
                local_vocal = translate_vocalization_locally(str(segment["text"]), target_language)
                if local_vocal is not None:
                    local_batch.append((index, local_vocal))
            if local_batch:
                self._record_batch(target_language, local_batch)
        merged: list[str | None] = [cached.get(index) for index in range(len(segments))]
        pending = []
        for chunk in chunks:
            missing = [line for line in chunk.main_segments if line.index not in cached]
            if not missing:
                if self.on_chunk_complete is not None:
                    self.on_chunk_complete()
                continue
            before = [_chunk_line(index, segments[index], speaker_aliases)
                      for index in range(max(0, missing[0].index - CONTEXT_SIZE), missing[0].index)]
            pending.append(TranslationChunk(missing[0].index, before, missing,
                                            chunk.context_after, chunk.use_sections))
        attempts = {chunk.start_index: 0 for chunk in pending}
        max_workers = self.max_workers
        while pending:
            _raise_if_cancelled(self.cancel_token, "translate")
            current_batch = pending[:max_workers]
            pending = pending[max_workers:]
            rate_limited: list[TranslationChunk] = []
            max_wait = 0
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(self._translate_chunk, chunk, target_language): chunk
                    for chunk in current_batch
                }
                for future in as_completed(futures):
                    chunk = futures[future]
                    try:
                        translated_lines = future.result()
                    except CancellationRequested:
                        raise
                    except TranslationRateLimitError as exc:
                        attempts[chunk.start_index] += 1
                        if attempts[chunk.start_index] > MAX_CHUNK_RETRIES:
                            raise _pipeline_error_from(exc, f"分块翻译多次触发限流: {exc}") from exc
                        rate_limited.append(chunk)
                        max_wait = max(max_wait, 2 ** (attempts[chunk.start_index] - 1))
                    except Exception as exc:
                        raise _pipeline_error_from(exc) from exc
                    else:
                        chunk_batch: list[tuple[int, str]] = []
                        for position, line in enumerate(chunk.main_segments):
                            merged[line.index] = translated_lines[position]
                            chunk_batch.append((line.index, translated_lines[position]))
                        self._record_batch(target_language, chunk_batch)
                        if self.on_chunk_complete is not None:
                            self.on_chunk_complete()
            if rate_limited:
                self._wait_for_rate_limit_backoff(max_wait)
                if max_workers > 1:
                    max_workers -= 1
                pending = rate_limited + pending
        _raise_if_cancelled(self.cancel_token, "translate")
        if any(item is None for item in merged):
            raise PipelineError("分块翻译结果不完整")
        completed = [item or "" for item in merged]
        validate_translation_lines(
            segments,
            completed,
            target_language,
            allow_source_fallback=self.allow_source_fallback,
        )
        return completed

    def _record_line(self, language: str, index: int, text: str) -> None:
        self._record_batch(language, [(index, text)])

    def _record_batch(self, language: str, items: list[tuple[int, str]]) -> None:
        if not items:
            return
        changed: list[tuple[int, str]] = []
        with self._cache_lock:
            cached = self.cached_results.setdefault(language, {})
            for index, text in items:
                if cached.get(index) == text:
                    continue
                cached[index] = text
                changed.append((index, text))
        if not changed:
            return
        if self.on_batch_complete is not None:
            self.on_batch_complete(language, changed)
        elif self.on_line_complete is not None:
            for index, text in changed:
                self.on_line_complete(language, index, text)

    def _wait_for_rate_limit_backoff(self, seconds: float) -> None:
        if self.cancel_token is not None:
            self.cancel_token.wait(seconds, "translate")
            return
        time.sleep(max(seconds, 0.0))

    def _translate_chunk(self, chunk: TranslationChunk, target_language: str) -> list[str]:
        _raise_if_cancelled(self.cancel_token, "translate")
        with self._cache_lock:
            cached = self.cached_results.setdefault(target_language, {})
            missing = [line for line in chunk.main_segments if line.index not in cached]
            if not missing:
                return [cached[line.index] for line in chunk.main_segments]
        before = (chunk.context_before + [line for line in chunk.main_segments if line.index < missing[0].index])[-CONTEXT_SIZE:]
        request_chunk = TranslationChunk(missing[0].index, before, missing, chunk.context_after,
                                         chunk.use_sections or bool(before))
        if isinstance(self.provider, LLMTranslationProvider):
            result = self.provider.translate_chunk(
                request_chunk,
                target_language,
                self.content_type,
                self.custom_prompt,
                self.cancel_token,
                on_batch_complete=lambda batch: self._record_batch(target_language, batch),
            )
        else:
            result = self.provider.translate_batch([line.text for line in missing], target_language)
        _raise_if_cancelled(self.cancel_token, "translate")
        validate_translation_lines(
            [{"text": line.text} for line in missing],
            result,
            target_language,
            allow_source_fallback=self.allow_source_fallback,
        )
        self._record_batch(target_language, [(line.index, translated) for line, translated in zip(missing, result)])
        with self._cache_lock:
            cached = self.cached_results[target_language]
            return [cached[line.index] for line in chunk.main_segments]


class LLMTranslationProvider(TranslationProvider):
    def __init__(self, llm_type: str, api_base_url: str, api_key: str, model: str, timeout_seconds: int,
                 max_output_tokens: int = 8192, max_requests_per_chunk: int = 8, max_split_depth: int = 4,
                 transient_retries: int = 1, refusal_policy: str = "stop"):
        self.llm_type = llm_type
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_requests_per_chunk = max_requests_per_chunk
        self.max_split_depth = max_split_depth
        self.transient_retries = min(max(transient_retries, 0), 1)
        self.refusal_policy = str(refusal_policy or "stop").strip() or "stop"
        self.client = create_llm_client(
            llm_type=self.llm_type,
            api_base_url=self.api_base_url,
            api_key=self.api_key,
            model=self.model,
            timeout_seconds=self.timeout_seconds,
            max_output_tokens=max_output_tokens,
        )

    def translate_batch(self, texts: list[str], target_language: str) -> list[str]:
        chunk = TranslationChunk(
            start_index=0,
            context_before=[],
            main_segments=[ChunkLine(index=index, text=text) for index, text in enumerate(texts)],
            context_after=[],
            use_sections=False,
        )
        return self.translate_chunk(chunk, target_language, "general", "")

    def translate_chunk(
        self,
        chunk: TranslationChunk,
        target_language: str,
        content_type: str,
        custom_prompt: str,
        cancel_token: CancellationToken | None = None,
        on_line_complete=None,
        on_batch_complete=None,
    ) -> list[str]:
        _raise_if_cancelled(cancel_token, "translate")
        if not chunk.main_segments:
            return []
        has_speaker_tags = chunk.has_speaker_tags
        prompt = self._build_prompt(target_language, content_type, custom_prompt, has_speaker_tags=has_speaker_tags)
        results: dict[int, str] = {}
        refusal_policy = getattr(self, "refusal_policy", "stop")
        allow_source_fallback = refusal_policy == "split_and_keep_source"
        budget = getattr(self, "max_requests_per_chunk", 8)
        if allow_source_fallback:
            budget = max(budget, len(chunk.main_segments) * 2 + 2)
        max_depth = getattr(self, "max_split_depth", 4)
        transient_retries = getattr(self, "transient_retries", 1)
        used = 0
        source_lines = chunk.context_before + chunk.main_segments + chunk.context_after
        last_details: dict[str, Any] = {}

        def record_batch(batch_items: list[tuple[ChunkLine, str]]) -> None:
            if not batch_items:
                return
            for line, text in batch_items:
                results[line.index] = text
                if on_line_complete is not None:
                    on_line_complete(line.index, text)
            if on_batch_complete is not None:
                on_batch_complete([(line.index, text) for line, text in batch_items])

        def handle_isolated_refusal(lines_to_handle: list[ChunkLine]) -> None:
            batch_items: list[tuple[ChunkLine, str]] = []
            for line in lines_to_handle:
                logger.warning("单句触发内容审查（index=%s），已保留原文继续", line.index)
                batch_items.append((line, line.text))
            record_batch(batch_items)

        def stop(message: str, details: dict[str, Any] | None = None, code: str | None = None) -> None:
            pending_ids = [line.index for line in chunk.main_segments if line.index not in results]
            raise PipelineError(message, public_diagnostics({**(details or last_details),
                "failed_ids": pending_ids, "completed_count": len(results), "target_language": target_language,
                "request_count": used, "request_budget": budget, "remaining_requests": max(0, budget - used),
                "retryable": False, "recovery_exhausted": (details or last_details).get("failure_kind") != "explicit_refusal"}),
                error_code=code or (details or last_details).get("error_code") or "TRANSLATION_INCOMPLETE")

        def recover(lines: list[ChunkLine], depth: int = 0) -> None:
            nonlocal used, last_details
            remaining = [line for line in lines if line.index not in results]
            malformed_attempts = 0
            transient_attempts = 0
            while remaining:
                _raise_if_cancelled(cancel_token, "translate")
                if used >= budget:
                    stop("翻译恢复请求次数已达上限，已保留完成译文；请检查诊断后续传")
                window = CONTEXT_SIZE if depth == 0 else 2
                before = [line for line in source_lines if line.index < remaining[0].index][-window:]
                after = [line for line in source_lines if line.index > remaining[-1].index][:window]
                request_chunk = TranslationChunk(remaining[0].index, before, remaining, after,
                                                 chunk.use_sections or bool(before or after))
                used += 1
                truncated = False
                try:
                    content = self._request_translation(
                        prompt, build_chunk_user_message(request_chunk), cancel_token,
                        target_language=target_language, chunk=request_chunk, attempt=used,
                    )
                except CancellationRequested:
                    raise
                except PipelineError as exc:
                    last_details = public_diagnostics(exc.details)
                    last_details.update(split_depth=depth, context_before_count=len(before), context_after_count=len(after))
                    kind = last_details.get("failure_kind")
                    if kind == "explicit_refusal" and allow_source_fallback:
                        if len(remaining) > 1 and depth < max_depth:
                            middle = (len(remaining) + 1) // 2
                            recover(remaining[:middle], depth + 1)
                            recover(remaining[middle:], depth + 1)
                            return
                        handle_isolated_refusal(remaining)
                        return
                    if last_details.get("retryable") is False:
                        stop(str(exc), last_details, exc.error_code)
                    if kind == "truncated_answer":
                        content = getattr(exc, "partial_text", "")
                        truncated = True
                    elif kind in {"empty_at_limit", "reasoning_without_answer_at_limit"}:
                        if len(remaining) > 1 and depth < max_depth:
                            middle = (len(remaining) + 1) // 2
                            recover(remaining[:middle], depth + 1)
                            recover(remaining[middle:], depth + 1)
                            return
                        stop(str(exc), last_details, exc.error_code)
                    elif (exc.error_code in {"LLM_TIMEOUT", "LLM_CONNECTION_ERROR", "LLM_RATE_LIMIT"}
                          or kind == "empty_after_stop" or last_details.get("status_code", 0) in {500, 502, 503, 504}):
                        if transient_attempts >= transient_retries or used >= budget:
                            stop(str(exc), last_details, exc.error_code)
                        transient_attempts += 1
                        wait = min(max(float(last_details.get("retry_after_seconds", 1)), 0), 60)
                        if cancel_token is not None:
                            cancel_token.wait(wait, "translate")
                        else:
                            time.sleep(wait)
                        continue
                    else:
                        stop(str(exc), last_details, exc.error_code)
                _raise_if_cancelled(cancel_token, "translate")
                if truncated:
                    # Even a syntactically valid last line may have been cut mid-sentence.
                    output_lines = content.rstrip().splitlines()
                    content = "\n".join(output_lines[:-1])
                parsed = parse_numbered_lines_ordered(content, [line.index for line in remaining])
                accepted = []
                accepted_pairs: list[tuple[ChunkLine, str]] = []
                for line in remaining:
                    translated = parsed.matched.get(line.index)
                    if not translation_line_is_valid(line.text, translated, target_language):
                        break
                    translated = compress_repetitions(translated.strip())
                    accepted_pairs.append((line, translated))
                    accepted.append(line)
                record_batch(accepted_pairs)
                remaining = remaining[len(accepted):]
                if not remaining:
                    return
                malformed_attempts += 1
                if accepted:
                    malformed_attempts = 0
                if truncated or malformed_attempts > MAX_PARTIAL_RETRIES:
                    if len(remaining) > 1 and depth < max_depth:
                        middle = (len(remaining) + 1) // 2
                        recover(remaining[:middle], depth + 1)
                        recover(remaining[middle:], depth + 1)
                        return
                    if malformed_attempts > MAX_PARTIAL_RETRIES:
                        stop("翻译补译后仍不完整，已保留完成译文；请检查诊断后续传")

        recover(list(chunk.main_segments))
        return [results[line.index] for line in chunk.main_segments]

    def _resolve_base_url(self) -> str:
        return self.client.resolved_base_url()

    def _request_translation(
        self,
        prompt: str,
        user_content: str,
        cancel_token: CancellationToken | None = None,
        *,
        target_language: str = "",
        chunk: TranslationChunk | None = None,
        attempt: int = 1,
    ) -> str:
        _raise_if_cancelled(cancel_token, "translate")
        started_at = time.perf_counter()

        def error_details(exc_details: dict[str, Any] | None, error_code: str | None) -> dict[str, Any]:
            context: dict[str, Any] = {
                "provider": getattr(self.client, "provider_name", self.llm_type),
                "model": self.model,
                "target_language": target_language or None,
                "attempt": attempt,
                "elapsed_ms": round((time.perf_counter() - started_at) * 1000, 2),
                "error_code": error_code,
            }
            if chunk is not None and chunk.main_segments:
                context["chunk_start_index"] = chunk.main_segments[0].index
                context["chunk_end_index"] = chunk.main_segments[-1].index
            provider_elapsed = (exc_details or {}).get("elapsed_ms")
            if provider_elapsed is not None:
                context["provider_elapsed_ms"] = provider_elapsed
            return public_diagnostics({**(exc_details or {}), **context})

        try:
            return self.client.complete(
                [
                    LLMMessage(role="system", content=prompt),
                    LLMMessage(role="user", content=user_content),
                ],
                cancellation_check=lambda: _raise_if_cancelled(cancel_token, "translate"),
            )
        except CancellationRequested:
            raise
        except LLMRateLimitError as exc:
            details = error_details(exc.details, exc.error_code)
            _log_exception_safely(
                "LLM 翻译调用失败: "
                + json.dumps(_diagnostic_log_payload(exc) | {"details": details}, ensure_ascii=False),
                exc,
            )
            raise TranslationRateLimitError(str(exc), details) from exc
        except LLMError as exc:
            details = error_details(exc.details, exc.error_code)
            _log_exception_safely(
                "LLM 翻译调用失败: "
                + json.dumps(_diagnostic_log_payload(exc) | {"details": details}, ensure_ascii=False),
                exc,
            )
            error = PipelineError(str(exc), details, error_code=exc.error_code)
            error.partial_text = getattr(exc, "partial_text", "")
            raise error from exc
        except Exception as exc:
            safe_exception_message = str(sanitize_diagnostic_data(str(exc))).strip()
            friendly_message = (
                f"翻译服务调用失败: {safe_exception_message}"
                if safe_exception_message
                else "翻译服务调用失败"
            )
            details = error_details(
                {
                    "exception_type": type(exc).__name__,
                    "exception_message": safe_exception_message or None,
                },
                LLM_UNKNOWN_ERROR,
            )
            _log_exception_safely(
                "LLM 翻译调用失败: "
                + json.dumps(
                    {"error_code": LLM_UNKNOWN_ERROR, "message": friendly_message, "details": details},
                    ensure_ascii=False,
                ),
                exc,
            )
            raise PipelineError(friendly_message, details, error_code=LLM_UNKNOWN_ERROR) from exc

    def _build_prompt(
        self,
        target_language: str,
        content_type: str = "general",
        custom_prompt: str = "",
        *,
        has_speaker_tags: bool = False,
    ) -> str:
        return build_translation_prompt(target_language, content_type, custom_prompt, has_speaker_tags=has_speaker_tags)

    def _parse_json_array_content(self, content: str) -> list[Any]:
        candidates = [
            content.strip(),
            strip_code_fence(content),
            self._extract_json_array(content),
        ]
        seen: set[str] = set()
        for candidate in candidates:
            normalized = candidate.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            try:
                parsed = json.loads(normalized)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, list):
                return parsed
        raise PipelineError(f"真实翻译 provider 未返回 JSON 数组，原始响应: {content[:200]}")

    def _strip_code_fence(self, content: str) -> str:
        return strip_code_fence(content)

    def _extract_json_array(self, content: str) -> str:
        start = content.find("[")
        end = content.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return ""
        return content[start : end + 1]


def debug_translation_request(
    llm_type: str,
    api_base_url: str,
    api_key: str,
    model: str,
    timeout_seconds: int,
    target_language: str,
    texts: list[str],
    content_type: str = "general",
    custom_prompt: str = "",
) -> dict[str, Any]:
    provider = LLMTranslationProvider(
        llm_type=llm_type,
        api_base_url=api_base_url,
        api_key=api_key,
        model=model,
        timeout_seconds=timeout_seconds,
    )
    chunk = TranslationChunk(
        start_index=0,
        context_before=[],
        main_segments=[ChunkLine(index=index, text=text) for index, text in enumerate(texts)],
        context_after=[],
        use_sections=False,
    )
    prompt = provider._build_prompt(target_language, content_type, custom_prompt)
    content = provider._request_translation(prompt, build_chunk_user_message(chunk))
    parsed = parse_chunk_output(content, [line.index for line in chunk.main_segments], texts, provider._parse_json_array_content)
    return {
        "llm_type": llm_type,
        "base_url": provider._resolve_base_url(),
        "model": model,
        "target_language": target_language,
        "texts": texts,
        "raw_content": content,
        "parsed": [str(item).strip() for item in parsed],
    }


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def get_intermediates_dir(source_path: Path) -> Path:
    return source_path.parent / ".subpipeline" / source_path.stem


def _intermediate_filenames() -> tuple[str, ...]:
    return ("audio.wav", "asr_result.json", "aligned_segments.json", "diarized_segments.json",
            "processed_segments.json", "translations.json", "translation_progress.json",
            "translation_progress.json.tmp")


def ensure_intermediates_dir(context: TaskContext) -> Path:
    if context.intermediates_dir is not None:
        return context.intermediates_dir
    target_dir = get_intermediates_dir(Path(context.file_path))
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        context.intermediates_dir = target_dir
        context.using_fallback_intermediates = False
    except OSError:
        context.work_dir.mkdir(parents=True, exist_ok=True)
        context.intermediates_dir = context.work_dir
        context.using_fallback_intermediates = True
    return context.intermediates_dir


def resolve_intermediates_dir(context: TaskContext) -> Path:
    if context.intermediates_dir is not None:
        return context.intermediates_dir
    target_dir = get_intermediates_dir(Path(context.file_path))
    if target_dir.exists():
        context.intermediates_dir = target_dir
        context.using_fallback_intermediates = False
        return target_dir
    context.intermediates_dir = context.work_dir
    context.using_fallback_intermediates = True
    return context.work_dir


def get_intermediate_path(context: TaskContext, filename: str, create: bool = False) -> Path:
    base_dir = ensure_intermediates_dir(context) if create else resolve_intermediates_dir(context)
    return base_dir / filename


def cleanup_intermediates(source_path: Path) -> None:
    shutil.rmtree(get_intermediates_dir(source_path), ignore_errors=True)


def cleanup_work_dir_intermediates(work_dir: Path) -> None:
    shutil.rmtree(work_dir / "translation_cache", ignore_errors=True)
    for filename in _intermediate_filenames():
        path = work_dir / filename
        if path.exists():
            path.unlink()


def _write_json(path: Path, payload: Any) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _stop_ffmpeg(process: subprocess.Popen[str], stage: str, reason: str) -> tuple[str, str]:
    logger.warning("FFmpeg [%s] %s，发送 terminate (pid=%s)", stage, reason, process.pid)
    try:
        process.terminate()
    except OSError:
        logger.info("FFmpeg [%s] terminate 时进程已退出 (pid=%s)", stage, process.pid)
    try:
        return process.communicate(timeout=FFMPEG_TERMINATE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        logger.warning(
            "FFmpeg [%s] terminate 后 %.1f 秒仍未退出，发送 kill (pid=%s)",
            stage,
            FFMPEG_TERMINATE_TIMEOUT_SECONDS,
            process.pid,
        )
        try:
            process.kill()
        except OSError:
            logger.info("FFmpeg [%s] kill 时进程已退出 (pid=%s)", stage, process.pid)
        return process.communicate()


def _run_ffmpeg(
    command: list[str],
    timeout_message: str,
    failure_message: str,
    *,
    cancel_token: CancellationToken | None = None,
    stage: str = "ffmpeg",
) -> subprocess.CompletedProcess[str]:
    _raise_if_cancelled(cancel_token, stage)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    logger.info("FFmpeg [%s] 已启动 (pid=%s)", stage, process.pid)
    deadline = time.monotonic() + FFMPEG_TIMEOUT_SECONDS
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _stop_ffmpeg(process, stage, "执行超时")
                raise PipelineError(timeout_message)
            try:
                stdout, stderr = process.communicate(timeout=min(remaining, FFMPEG_POLL_INTERVAL_SECONDS))
                break
            except subprocess.TimeoutExpired:
                _raise_if_cancelled(cancel_token, stage)
        _raise_if_cancelled(cancel_token, stage)
    except CancellationRequested:
        if process.poll() is None:
            stdout, stderr = _stop_ffmpeg(process, stage, "收到取消请求")
        logger.info("FFmpeg [%s] 已停止，阶段取消 (pid=%s)", stage, process.pid)
        raise
    except BaseException:
        if process.poll() is None:
            _stop_ffmpeg(process, stage, "调用异常")
        raise
    result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if result.returncode != 0:
        stderr_lines = [line.strip() for line in (result.stderr or "").splitlines() if line.strip()]
        # Skip leading FFmpeg build banner lines if present and keep the actual error tail.
        error_lines = [
            line for line in stderr_lines
            if not line.startswith(("ffmpeg version ", "built with ", "configuration:", "lib"))
        ]
        summary = "\n".join((error_lines or stderr_lines)[-6:]).strip()
        raise PipelineError(summary or failure_message)
    return result


def extract_audio(context: TaskContext, cancel_token: CancellationToken | None = None) -> Path:
    _raise_if_cancelled(cancel_token, "extract_audio")
    whisper_config = context.config_snapshot["whisper"]
    source_path = Path(context.file_path)
    audio_format = str(whisper_config["audio_format"]).strip().lower()
    audio_path = get_intermediate_path(context, f"audio.{audio_format}", create=True)
    ensure_parent(audio_path)
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise PipelineError("ffmpeg 未安装，无法执行真实音频提取")
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(whisper_config["sample_rate"]),
        str(audio_path),
    ]
    _run_ffmpeg(
        command,
        "音频提取超时，FFmpeg 执行超过 7200 秒",
        "ffmpeg 执行失败",
        cancel_token=cancel_token,
        stage="extract_audio",
    )
    return audio_path


def save_asr_result(context: TaskContext, payload: dict[str, Any]) -> Path:
    path = get_intermediate_path(context, "asr_result.json", create=True)
    _write_json(path, payload)
    return path


def load_asr_result(context: TaskContext) -> dict[str, Any]:
    path = get_intermediate_path(context, "asr_result.json")
    if not path.exists():
        raise PipelineError("缺少 asr_result.json，无法继续执行")
    payload = _read_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise PipelineError("asr_result.json 内容无效，无法继续执行")
    return payload


def save_aligned_segments(context: TaskContext, payload: list[dict[str, Any]]) -> Path:
    path = get_intermediate_path(context, "aligned_segments.json", create=True)
    _write_json(path, payload)
    return path


def load_aligned_segments(context: TaskContext) -> list[dict[str, Any]]:
    path = get_intermediate_path(context, "aligned_segments.json")
    if not path.exists():
        raise PipelineError("缺少 aligned_segments.json，无法继续执行")
    payload = _read_json(path)
    if not isinstance(payload, list):
        raise PipelineError("aligned_segments.json 内容无效，无法继续执行")
    return payload


def save_diarized_segments(context: TaskContext, payload: list[dict[str, Any]]) -> Path:
    path = get_intermediate_path(context, "diarized_segments.json", create=True)
    _write_json(path, payload)
    return path


def load_diarized_segments(context: TaskContext) -> list[dict[str, Any]]:
    path = get_intermediate_path(context, "diarized_segments.json")
    if not path.exists():
        raise PipelineError("缺少 diarized_segments.json，无法继续执行")
    payload = _read_json(path)
    if not isinstance(payload, list):
        raise PipelineError("diarized_segments.json 内容无效，无法继续执行")
    return payload


def _resolve_align_provider(config_snapshot: dict[str, Any]) -> str:
    whisper_config = config_snapshot.get("whisper", {})
    return str(whisper_config.get("align_provider", whisper_config.get("align_method", "auto"))).strip().lower() or "auto"


def _has_qwen_forced_aligner_model() -> bool:
    model_dir = get_models_root() / "qwen3-forced-aligner"
    return model_dir.exists() and any(model_dir.iterdir())


def align_segments(
    context: TaskContext,
    asr_result: dict[str, Any],
    audio_path: Path,
    model_cache: WhisperModelCache | None = None,
    database: Any = None,
) -> list[dict[str, Any]]:
    original_segments = asr_result.get("segments", [])
    normalized_segments = normalize_asr_segments(original_segments)
    align_provider = _resolve_align_provider(context.config_snapshot)
    asr_provider = normalize_provider_name(
        asr_result.get("provider")
        or context.config_snapshot["whisper"].get("provider")
        or infer_provider_from_model_name(str(context.config_snapshot["whisper"].get("model_name", "")), DEFAULT_PROVIDER)
    )
    language = str(asr_result.get("language", "")).strip() or None

    if align_provider == "none":
        if database is not None:
            database.log(context.task_id, "align_segments", "INFO", "已跳过时间轴对齐，直接使用 ASR 时间戳")
        return normalized_segments

    selected_provider = align_provider
    if align_provider == "auto":
        if asr_provider == "whisperx":
            selected_provider = "whisperx"
        elif _has_qwen_forced_aligner_model():
            selected_provider = "qwen-forced"
        else:
            if database is not None:
                database.log(
                    context.task_id,
                    "align_segments",
                    "WARNING",
                    "建议下载 qwen3-forced-aligner 以提升时间戳精度，当前使用内置 timestamps 继续",
                )
            return normalized_segments

    if selected_provider == "whisperx":
        aligned = WhisperXAligner(model_cache).align(normalized_segments, audio_path, language, context.config_snapshot["whisper"]["device"])
    elif selected_provider == "qwen-forced":
        aligned = QwenForcedAligner().align(normalized_segments, audio_path, language, context.config_snapshot["whisper"]["device"])
    else:
        raise PipelineError(f"不支持的对齐 Provider: {selected_provider}")
    if database is not None:
        uncertain = sum(bool(segment.get("alignment_issues")) for segment in aligned)
        database.log(context.task_id, "align_segments", "WARNING" if uncertain else "INFO",
                     f"对齐完成: {len(aligned)} 个片段，{uncertain} 个片段使用整句时间回退；完整原文已保留")
    return aligned


def diarize_segments(
    context: TaskContext,
    aligned_segments: list[dict[str, Any]],
    audio_path: Path,
    model_cache: WhisperModelCache | None = None,
    database: Any = None,
    progress_callback=None,
    cancel_token: CancellationToken | None = None,
) -> list[dict[str, Any]]:
    _raise_if_cancelled(cancel_token, "diarize")
    whisper_config = context.config_snapshot.get("whisper", {})
    if not bool(whisper_config.get("diarization_enabled", False)):
        return aligned_segments
    model_name = str(whisper_config.get("diarization_model", DEFAULT_DIARIZATION_MODEL) or DEFAULT_DIARIZATION_MODEL).strip()
    hf_token = resolve_diarization_hf_token(whisper_config)
    min_speakers = int(whisper_config.get("diarization_min_speakers", 0) or 0)
    max_speakers = int(whisper_config.get("diarization_max_speakers", 0) or 0)
    device = str(whisper_config.get("device", "cpu"))

    if model_cache is not None and device == "cuda":
        model_cache.release_gpu_models(keep="diarize")

    try:
        diarized = WhisperXDiarizer(model_cache).diarize(
            aligned_segments,
            audio_path,
            device,
            model_name=model_name,
            hf_token=hf_token,
            min_speakers=min_speakers if min_speakers > 0 else None,
            max_speakers=max_speakers if max_speakers > 0 else None,
            progress_callback=progress_callback,
            cancel_check=lambda: _raise_if_cancelled(cancel_token, "diarize"),
        )
    finally:
        if model_cache is not None and device == "cuda":
            model_cache.release_gpu_models(keep="none")
    if database is not None:
        speakers: set[str] = set()
        labeled = 0
        for segment in diarized:
            seg_speakers = {
                str(word.get("speaker")).strip()
                for word in (segment.get("words") or [])
                if isinstance(word, dict) and str(word.get("speaker") or "").strip()
            }
            if str(segment.get("speaker") or "").strip():
                seg_speakers.add(str(segment["speaker"]).strip())
            if seg_speakers:
                labeled += 1
                speakers.update(seg_speakers)
        database.log(
            context.task_id,
            "diarize",
            "INFO" if speakers else "WARNING",
            f"说话人分离完成: 识别到 {len(speakers)} 位说话人，覆盖 {labeled}/{len(diarized)} 个片段"
            if speakers
            else "说话人分离未识别到说话人标签，将仅使用停顿和标点规则切分",
        )
    return diarized


def process_text_segments(
    segments: list[dict[str, Any]],
    subtitle_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    sanitized = []
    for segment in segments:
        text = str(segment.get("text", ""))
        if "repetition_loop" in recognition_issues(text):
            logger.warning("历史对齐结果存在异常循环，压缩重复后继续: %s–%s", segment.get("start"), segment.get("end"))
            segment = {key: value for key, value in segment.items() if key != "words"}
            segment["text"] = collapse_recognition_loops(text)
        sanitized.append(segment)
    # Preserve dialogue while compressing repeated vocalizations and using aligned word times.
    if subtitle_config is not None:
        max_duration = float(subtitle_config.get("max_subtitle_duration", 6.0))
        pause_split_seconds = float(subtitle_config.get("pause_split_seconds", 0.4))
        max_chars = int(subtitle_config.get("max_subtitle_chars", 20))
        single_speaker_display = bool(subtitle_config.get("single_speaker_display", True))
        cleaned = clean_segments(
            sanitized,
            max_duration=max_duration,
            pause_split_seconds=pause_split_seconds,
            max_chars=max_chars,
            single_speaker_display=single_speaker_display,
        )
    else:
        cleaned = clean_segments(sanitized)

    # Step 2: Normalize whitespace and add trailing punctuation for Latin/ASCII endings only
    processed: list[dict[str, Any]] = []
    for segment in cleaned:
        text = " ".join(str(segment["text"]).split())
        if text and text[-1].isascii() and text[-1].isalnum():
            text = f"{text}."
        item: dict[str, Any] = {
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "text": text,
        }
        speaker = str(segment.get("speaker") or "").strip()
        if speaker:
            item["speaker"] = speaker
        processed.append(item)
    return processed


def save_processed_segments(context: TaskContext, payload: list[dict[str, Any]]) -> Path:
    path = get_intermediate_path(context, "processed_segments.json", create=True)
    _write_json(path, payload)
    return path


def load_processed_segments(context: TaskContext) -> list[dict[str, Any]]:
    path = get_intermediate_path(context, "processed_segments.json")
    if not path.exists():
        raise PipelineError("缺少 processed_segments.json，无法继续执行")
    payload = _read_json(path)
    if not isinstance(payload, list):
        raise PipelineError("processed_segments.json 内容无效，无法继续执行")
    return payload


def get_translation_provider(config_snapshot: dict[str, Any]) -> TranslationProvider:
    translation = config_snapshot["translation"]
    refusal_policy = str(translation.get("refusal_policy", "stop") or "stop").strip()
    return LLMTranslationProvider(
        llm_type=str(translation.get("llm_type", "openai-compatible")).strip(),
        api_base_url=str(translation["api_base_url"]).strip(),
        api_key=str(translation["api_key"]).strip(),
        model=str(translation["model"]).strip(),
        timeout_seconds=int(translation["timeout_seconds"]),
        max_output_tokens=int(translation.get("max_output_tokens", 8192)),
        max_requests_per_chunk=int(translation.get("max_requests_per_chunk", 8)),
        max_split_depth=int(translation.get("max_split_depth", 4)),
        transient_retries=int(translation.get("max_retries", 1)),
        refusal_policy=refusal_policy,
    )


def migrate_legacy_translation_checkpoint(task: dict[str, Any]) -> None:
    """Prove legacy cache identity using the old snapshot before claiming a retry."""
    snapshot = task.get("config_snapshot")
    if not snapshot or "translation" not in snapshot:
        return

    context = TaskContext(task["id"], task["file_path"], snapshot,
                          Path(snapshot["processing"]["work_dir"]) / str(task["id"]))
    path = get_intermediate_path(context, "translation_progress.json")
    segments_path = get_intermediate_path(context, "processed_segments.json")
    if not path.exists() or not segments_path.exists():
        return
    from .translation_cache import TranslationCheckpoint, legacy_fingerprint
    try:
        saved, segments = _read_json(path), _read_json(segments_path)
        config = snapshot["translation"]
        if saved.get("schema_version") is not None or saved.get("fingerprint") != legacy_fingerprint(segments, config):
            return
        checkpoint = TranslationCheckpoint(path, segments, config,
            lambda lang: build_translation_prompt(lang, config.get("content_type", "general"), config.get("custom_prompt", "")),
            translation_line_is_valid)
        checkpoint.save()
    except (ValueError, TypeError, KeyError, AttributeError):
        # Invalid artifacts are diagnosed by normal resume validation; never guess identity.
        return


def translation_resume_summary(task: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    snapshot = task.get("config_snapshot") or config
    context = TaskContext(task["id"], task["file_path"], snapshot,
                          Path(snapshot["processing"]["work_dir"]) / str(task["id"]))
    from .translation_cache import TranslationCheckpoint
    try:
        segments = load_processed_segments(context)
        translation = config["translation"]
        checkpoint = TranslationCheckpoint(get_intermediate_path(context, "translation_progress.json"), segments,
            translation, lambda lang: build_translation_prompt(lang, translation.get("content_type", "general"),
                                                               translation.get("custom_prompt", "")),
            translation_line_is_valid, preserve=False)
        counts = {lang: len(records) for lang, records in checkpoint.cached.items()}
        if checkpoint.cache_reason == "legacy_identity_unknown" and snapshot.get("translation"):
            old = snapshot["translation"]
            legacy = TranslationCheckpoint(get_intermediate_path(context, "translation_progress.json"), segments, old,
                lambda lang: build_translation_prompt(lang, old.get("content_type", "general"), old.get("custom_prompt", "")),
                translation_line_is_valid, preserve=False)
            if legacy.cache_reason == "legacy_migrated":
                for lang in counts:
                    if checkpoint.fingerprints[lang] == legacy.fingerprints.get(lang):
                        counts[lang] = len(legacy.cached.get(lang, {}))
                if any(counts.values()):
                    checkpoint.cache_reason = "legacy_migration_ready"
        verified = sum(counts.values())
        return {"verified_lines": verified, "pending_lines": len(segments) * len(checkpoint.cached) - verified,
                "cache_reason": checkpoint.cache_reason}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, PipelineError):
        return {"cache_reason": "artifacts_unavailable"}

def translate_segments(
    context: TaskContext,
    segments: list[dict[str, Any]],
    progress_callback=None,
    cancel_token: CancellationToken | None = None,
) -> dict[str, list[str]]:
    _raise_if_cancelled(cancel_token, "translate")
    translation_config = context.config_snapshot["translation"]
    if not translation_config["enabled"]:
        return {}
    from .translation_cache import TranslationCheckpoint, validate_translation_settings
    validate_translation_settings(translation_config)
    provider = get_translation_provider(context.config_snapshot)
    translations: dict[str, list[str]] = {}
    target_languages = [str(language) for language in translation_config["target_languages"]]
    chunk_size = int(translation_config.get("chunk_size", CHUNK_SIZE))
    max_source_chars = int(translation_config.get("max_source_chars", 4000))
    concurrency = max(1, int(translation_config.get("concurrency", MAX_CHUNK_WORKERS)))
    include_speaker_context = bool(translation_config.get("include_speaker_context", True))
    skip_vocalization_llm = bool(translation_config.get("skip_vocalization_llm", True))
    refusal_policy = str(translation_config.get("refusal_policy", "stop") or "stop").strip()
    allow_source_fallback = refusal_policy == "split_and_keep_source"
    has_speakers = include_speaker_context and any(str(seg.get("speaker") or "").strip() for seg in segments)
    chunks = build_chunks(
        segments,
        chunk_size,
        CONTEXT_SIZE,
        max_source_chars,
        include_speaker_context=include_speaker_context,
    )
    total_chunks = len(chunks) * len(target_languages)
    completed_chunks = 0
    progress_lock = threading.Lock()
    content_type = str(translation_config.get("content_type", "general") or "general")
    custom_prompt = str(translation_config.get("custom_prompt", "") or "")
    checkpoint = TranslationCheckpoint(
        get_intermediate_path(context, "translation_progress.json", create=True),
        segments,
        translation_config,
        lambda lang: build_translation_prompt(lang, content_type, custom_prompt, has_speaker_tags=has_speakers),
        lambda src, tr, lang: translation_line_is_valid(src, tr, lang, allow_source_fallback=allow_source_fallback),
    )
    cached = {lang: dict(lines) for lang, lines in checkpoint.cached.items()}

    def on_batch_complete(language: str, items: list[tuple[int, str]]) -> None:
        checkpoint.record_batch(language, items)

    checkpoint.save()

    def on_chunk_complete() -> None:
        nonlocal completed_chunks
        if progress_callback is None or total_chunks <= 0:
            return
        with progress_lock:
            completed_chunks += 1
            progress_callback(min(completed_chunks, total_chunks), total_chunks)

    translator = ChunkedTranslator(
        provider,
        content_type,
        custom_prompt,
        on_chunk_complete,
        cancel_token,
        on_batch_complete=on_batch_complete,
        cached_results=cached,
        chunk_size=chunk_size,
        max_source_chars=max_source_chars,
        max_workers=concurrency,
        include_speaker_context=include_speaker_context,
        skip_vocalization_llm=skip_vocalization_llm,
        allow_source_fallback=allow_source_fallback,
    )
    for language in target_languages:
        _raise_if_cancelled(cancel_token, "translate")
        try:
            translations[language] = translator.translate_language(segments, language)
        except CancellationRequested:
            raise
        except Exception as exc:
            checkpoint.fail_pending(language)
            error = _pipeline_error_from(exc)
            error.details.update(cache_reason=checkpoint.cache_reason,
                                 verified_lines=len(cached.get(language, {})), total_lines=len(segments))
            raise error from exc
    return translations


def save_translations(context: TaskContext, payload: dict[str, list[str]]) -> Path:
    path = get_intermediate_path(context, "translations.json", create=True)
    _write_json(path, payload)
    return path


def load_translations(context: TaskContext) -> dict[str, list[str]]:
    path = get_intermediate_path(context, "translations.json")
    if not path.exists():
        raise PipelineError("缺少 translations.json，无法继续执行")
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise PipelineError("translations.json 内容无效，无法继续执行")
    normalized: dict[str, list[str]] = {}
    for language, values in payload.items():
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise PipelineError("translations.json 内容无效，无法继续执行")
        normalized[str(language)] = values
    return normalized


def format_srt_time(seconds: float) -> str:
    total_milliseconds = int(round(seconds * 1000))
    milliseconds = total_milliseconds % 1000
    total_seconds = total_milliseconds // 1000
    minutes, seconds_value = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds_value:02},{milliseconds:03}"


def get_subtitle_target_dir(context: TaskContext) -> Path:
    file_config = context.config_snapshot["file"]
    source_path = Path(context.file_path)
    output_to_source_dir = bool(file_config.get("output_to_source_dir", True))
    if output_to_source_dir:
        return source_path.parent
    return Path(os.environ.get("SUBPIPELINE_OUTPUT_DIR", "/output"))


def build_subtitle_tracks(context: TaskContext, translations: dict[str, list[str]]) -> list[dict[str, Any]]:
    subtitle_config = context.config_snapshot["subtitle"]
    source_path = Path(context.file_path)
    target_dir = get_subtitle_target_dir(context)
    template = str(subtitle_config["filename_template"])
    tracks: list[dict[str, Any]] = []
    if subtitle_config["bilingual"] and translations and subtitle_config["bilingual_mode"] == "merge":
        language = next(iter(translations))
        tracks.append(
            {
                "language": language,
                "path": target_dir / template.format(stem=source_path.stem, lang="bilingual"),
                "translated_lines": translations.get(language),
            }
        )
        return tracks
    if not translations:
        tracks.append(
            {
                "language": str(subtitle_config.get("source_language", "source")),
                "path": target_dir / template.format(stem=source_path.stem, lang="source"),
                "translated_lines": None,
            }
        )
        return tracks
    for language, translated_lines in translations.items():
        if subtitle_config["bilingual_mode"] == "merge":
            tracks.append(
                {
                    "language": language,
                    "path": target_dir / template.format(stem=source_path.stem, lang=language),
                    "translated_lines": translated_lines,
                }
            )
        else:
            # separate mode: only target language, replace source text
            tracks.append(
                {
                    "language": language,
                    "path": target_dir / template.format(stem=source_path.stem, lang=language),
                    "translated_lines": translated_lines,
                    "replace_source": True,
                }
            )
    return tracks


def render_srt(
    context: TaskContext,
    segments: list[dict[str, Any]],
    translations: dict[str, list[str]],
) -> list[str]:
    translation_config = context.config_snapshot.get("translation", {})
    subtitle_config = context.config_snapshot.get("subtitle", {})
    refusal_policy = str(translation_config.get("refusal_policy", "stop") or "stop").strip()
    allow_source_fallback = refusal_policy == "split_and_keep_source"
    if translation_config.get("enabled"):
        for language in translation_config["target_languages"]:
            validate_translation_lines(
                segments,
                translations.get(language),
                str(language),
                allow_source_fallback=allow_source_fallback,
            )
    single_speaker_display = bool(subtitle_config.get("single_speaker_display", True))
    max_duration = float(subtitle_config.get("max_subtitle_duration", MAX_SUBTITLE_DURATION_SECONDS))
    max_chars = int(subtitle_config.get("max_subtitle_chars", 20))
    # Validate every track before publishing any output, including resumed artifacts.
    tracks = build_subtitle_tracks(context, translations)
    rendered = [(Path(track["path"]), build_srt_content(
        segments,
        track["translated_lines"],
        replace_source=track.get("replace_source", False),
        single_speaker_display=single_speaker_display,
        max_duration=max_duration,
        max_chars=max_chars,
    )) for track in tracks]
    outputs = []
    for path, content in rendered:
        ensure_parent(path)
        path.write_text(content, encoding="utf-8")
        outputs.append(str(path))
    return outputs


def _same_or_unknown_speaker(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_speaker = left.get("speaker")
    right_speaker = right.get("speaker")
    if left_speaker is None and right_speaker is None:
        return True
    return left_speaker == right_speaker


def _split_translated_cue_text(
    start: float,
    end: float,
    text: str,
    *,
    max_chars: int = 20,
    max_duration: float = 6.0,
) -> list[tuple[float, float, str]]:
    """Post-translation fallback splitter for monolingual translated cues when ASR omitted
    punctuation but the LLM restored sentence boundaries or '——' speaker switches."""
    cleaned = text.strip()
    if not cleaned or vocalization_key(cleaned):
        return [(start, end, cleaned)]
    dur = end - start
    has_dash = bool(re.search(r"—{2,}", cleaned))
    char_limit = max(max_chars, 12) if max_chars > 0 else 20
    if not has_dash and _display_length(cleaned) <= char_limit and dur <= max_duration:
        return [(start, end, cleaned)]

    raw_turns = [turn.strip() for turn in re.split(r"\s*—{2,}\s*", cleaned) if turn.strip()]
    parts: list[str] = []
    for turn in raw_turns:
        boundaries = sorted(_semantic_boundaries(turn))
        sents: list[str] = []
        prev = 0
        for end_pos in boundaries:
            piece = turn[prev:end_pos].strip()
            if piece:
                if has_spoken_text(piece) or not sents:
                    sents.append(piece)
                else:
                    sents[-1] += piece
            prev = end_pos
        # Do not split off a tiny <=2-char trailing non-sentence shard (e.g. "来，").
        if (
            len(sents) >= 2
            and _display_length(sents[-1]) <= 2.0
            and not _ends_with_sentence_punctuation(sents[-1])
        ):
            sents[-2] = join_subtitle_text(sents[-2], sents[-1])
            sents.pop()

        for sent in sents:
            if _display_length(sent) <= char_limit * 1.35:
                parts.append(sent)
                continue
            clauses = [c.strip() for c in re.split(r"(?<=[，,、；;：:])\s*", sent) if c.strip()]
            if len(clauses) <= 1:
                parts.append(sent)
                continue
            grouped: list[str] = []
            buf = ""
            for clause in clauses:
                if buf and _display_length(buf + clause) > char_limit:
                    grouped.append(buf)
                    buf = clause
                else:
                    buf = join_subtitle_text(buf, clause) if buf else clause
            if buf:
                if grouped and _display_length(buf) <= 2.0 and not _ends_with_sentence_punctuation(buf):
                    grouped[-1] = join_subtitle_text(grouped[-1], buf)
                else:
                    grouped.append(buf)
            parts.extend(grouped)

    parts = [p for p in parts if has_spoken_text(p)]
    if len(parts) < 2:
        return [(start, end, cleaned)]

    # Enforce a 3-char minimum weight floor so short replies ("啊？"/"大君。") stay readable.
    weights = [max(_display_length(piece), 3.0) for piece in parts]
    total_weight = sum(weights)
    cursor = start
    result: list[tuple[float, float, str]] = []
    for idx, (piece, weight) in enumerate(zip(parts, weights)):
        part_end = end if idx == len(parts) - 1 else cursor + dur * (weight / total_weight)
        if part_end <= cursor:
            part_end = cursor + 0.05
        result.append((cursor, part_end, piece))
        cursor = part_end
    return result


def build_srt_content(
    segments: list[dict[str, Any]],
    translated_lines: list[str] | None,
    replace_source: bool = False,
    *,
    single_speaker_display: bool = False,
    max_duration: float = MAX_SUBTITLE_DURATION_SECONDS,
    max_chars: int = 20,
) -> str:
    if translated_lines is not None:
        validate_translation_lines(segments, translated_lines)
    effective_max_duration = max(MIN_SUBTITLE_DURATION_SECONDS, float(max_duration))
    cues: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        source = str(segment["text"])
        if not has_spoken_text(source):
            continue
        start, end = float(segment["start"]), float(segment["end"])
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise PipelineError("字幕时间戳无效，已停止输出")
        source = compress_repetitions(source)
        translated = compress_repetitions(translated_lines[index]) if translated_lines is not None else None
        speaker = str(segment.get("speaker") or "").strip() or None
        if single_speaker_display and replace_source and translated is not None:
            split_items = _split_translated_cue_text(
                start,
                end,
                translated,
                max_chars=max_chars,
                max_duration=effective_max_duration,
            )
            pending_cues = [
                {"start": item_start, "end": item_end, "lines": [item_text], "vocal": vocalization_key(item_text), "speaker": speaker}
                for item_start, item_end, item_text in split_items
            ]
        else:
            lines = [translated] if replace_source and translated is not None else [source]
            if translated is not None and not replace_source:
                lines.append(translated)
            pending_cues = [{"start": start, "end": end, "lines": lines, "vocal": vocalization_key(source), "speaker": speaker}]
        for cue in pending_cues:
            c_start, c_end, lines = cue["start"], cue["end"], cue["lines"]
            previous = cues[-1] if cues else None
            gap = c_start - previous["end"] if previous else math.inf
            same_speaker = previous is not None and _same_or_unknown_speaker(previous, cue)
            matching_vocal = (previous and same_speaker and cue["vocal"] and previous["vocal"] == cue["vocal"])
            flash = (not single_speaker_display and previous and same_speaker
                     and not cue["vocal"] and not previous["vocal"]
                     and min(previous["end"] - previous["start"], c_end - c_start) < MIN_SUBTITLE_DURATION_SECONDS
                     and c_end - previous["start"] <= effective_max_duration
                     and max(len(a) + len(b) for a, b in zip(previous["lines"], lines)) <= 80)
            if previous and 0 <= gap <= (0.5 if matching_vocal else 0.25) and (matching_vocal or flash):
                previous["end"] = c_end
                if not matching_vocal:
                    previous["lines"] = [join_subtitle_text(a, b) for a, b in zip(previous["lines"], lines)]
            else:
                cues.append(cue)
    if single_speaker_display:
        cues.sort(key=lambda item: (item["start"], item["end"]))
    blocks = []
    for index, cue in enumerate(cues):
        start, end = cue["start"], cue["end"]
        length = max(sum(char.isalnum() for char in line) for line in cue["lines"])
        # Short text must not linger for tens of seconds. Keep longer sentences readable.
        if cue["vocal"] or length <= 4:
            end = min(end, start + effective_max_duration)
        elif single_speaker_display:
            end = min(end, start + max(effective_max_duration * 2.0, 12.0))
        reading_time = max(MIN_SUBTITLE_DURATION_SECONDS, min(effective_max_duration, length / 9 + 0.25))
        desired_end = max(end, start + reading_time)
        next_cue = cues[index + 1] if index + 1 < len(cues) else None
        next_start = next_cue["start"] if next_cue is not None else None
        speaker_switched = bool(
            next_cue is not None
            and cue.get("speaker")
            and next_cue.get("speaker")
            and cue["speaker"] != next_cue["speaker"]
        )
        enforce_exclusive = single_speaker_display or speaker_switched
        if next_start is None:
            end = desired_end
        elif enforce_exclusive:
            if next_start > start:
                end = min(desired_end, next_start)
            elif next_cue is not None and next_cue["end"] > start + 0.1:
                cut = min(end, start + max(0.1, (next_cue["end"] - start) / 2))
                end = cut
                next_cue["start"] = cut
            else:
                end = min(desired_end, start + 0.1)
        elif next_start >= end:
            end = min(desired_end, next_start)
        blocks.append("\n".join([str(index + 1), f"{format_srt_time(start)} --> {format_srt_time(end)}", *cue["lines"]]))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def build_result_payload(
    context: TaskContext,
    audio_path: Path,
    subtitle_paths: list[str],
    translations: dict[str, list[str]],
) -> dict[str, Any]:
    return {
        "audio_path": str(audio_path),
        "subtitle_paths": subtitle_paths,
        "device": context.config_snapshot["whisper"]["device"],
        "translations": list(translations.keys()),
        "file_path_key": str(Path(context.file_path).expanduser().resolve()).lower(),
    }


def write_stage_artifacts(context: TaskContext, payload: dict[str, Any]) -> None:
    artifact_path = context.work_dir / "artifacts.json"
    ensure_parent(artifact_path)
    artifact_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_stage_artifacts(context: TaskContext) -> dict[str, Any]:
    artifact_path = context.work_dir / "artifacts.json"
    if not artifact_path.exists():
        raise PipelineError("缺少 artifacts.json，无法继续执行")
    payload = _read_json(artifact_path)
    if not isinstance(payload, dict):
        raise PipelineError("artifacts.json 内容无效，无法继续执行")
    return payload


def resolve_audio_path(context: TaskContext) -> Path:
    source_dir_audio = get_intermediate_path(context, "audio.wav")
    if source_dir_audio.exists():
        return source_dir_audio
    audio_format = str(context.config_snapshot["whisper"]["audio_format"]).strip().lower()
    fallback_audio = get_intermediate_path(context, f"audio.{audio_format}")
    if fallback_audio.exists():
        return fallback_audio
    raise PipelineError("缺少音频中间产物，无法继续执行")


def _sanitize_language_code(value: str) -> str:
    normalized = value.replace("_", "-").strip()
    return normalized or "und"


def _resolve_mux_output_path(context: TaskContext) -> Path:
    mux_config = context.config_snapshot["mux"]
    source_path = Path(context.file_path)
    output_to_source_dir = bool(context.config_snapshot["file"].get("output_to_source_dir", True))
    target_dir = source_path.parent if output_to_source_dir else Path(os.environ.get("SUBPIPELINE_OUTPUT_DIR", "/output"))
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = str(mux_config["filename_template"]).format(stem=source_path.stem)
    output_path = target_dir / filename
    if output_path.suffix.lower() != ".mkv":
        output_path = output_path.with_suffix(".mkv")
    return output_path


def mux_subtitle(
    context: TaskContext,
    subtitle_paths: list[str],
    cancel_token: CancellationToken | None = None,
) -> str:
    _raise_if_cancelled(cancel_token, "mux")
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise PipelineError("ffmpeg 未安装，无法执行字幕封装")
    source_path = Path(context.file_path)
    expected_languages: dict[str, str] = {}
    translations = load_translations(context) if context.config_snapshot["translation"]["enabled"] else {}
    for track in build_subtitle_tracks(context, translations):
        expected_languages[str(track["path"])] = _sanitize_language_code(str(track["language"]))
    command = [ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source_path)]
    for subtitle_path in subtitle_paths:
        command.extend(["-i", subtitle_path])
    command.extend(["-map", "0:v", "-map", "0:a"])
    for index in range(len(subtitle_paths)):
        command.extend(["-map", str(index + 1)])
    command.extend(["-c", "copy", "-c:s", "srt"])
    for index, subtitle_path in enumerate(subtitle_paths):
        command.extend(
            [
                f"-metadata:s:s:{index}",
                f"language={expected_languages.get(subtitle_path, 'und')}",
            ]
        )
    output_path = _resolve_mux_output_path(context)
    command.append(str(output_path))
    _run_ffmpeg(
        command,
        "字幕封装超时，FFmpeg 执行超过 7200 秒",
        "ffmpeg 字幕封装失败",
        cancel_token=cancel_token,
        stage="mux",
    )
    return str(output_path)


def _required_resume_files(task: dict[str, Any], context: TaskContext) -> list[tuple[str, Path]]:
    stage = normalize_stage_name(str(task["stage"]))
    translation_enabled = bool(context.config_snapshot["translation"]["enabled"])
    diarization_enabled = bool(context.config_snapshot.get("whisper", {}).get("diarization_enabled", False))
    audio_format = str(context.config_snapshot["whisper"]["audio_format"]).strip().lower()
    files: list[tuple[str, Path]] = []
    if stage in {"run_asr", "align_segments", "diarize", "text_process", "translate", "subtitle_render", "output_finalize", "mux"}:
        files.append((f"audio.{audio_format}", get_intermediate_path(context, f"audio.{audio_format}")))
    if stage in {"align_segments", "diarize", "text_process", "translate", "subtitle_render", "output_finalize", "mux"}:
        files.append(("asr_result.json", get_intermediate_path(context, "asr_result.json")))
    if stage in {"diarize", "text_process", "translate", "subtitle_render", "output_finalize", "mux"}:
        files.append(("aligned_segments.json", get_intermediate_path(context, "aligned_segments.json")))
    if diarization_enabled and stage in {"text_process", "translate", "subtitle_render", "output_finalize", "mux"}:
        files.append(("diarized_segments.json", get_intermediate_path(context, "diarized_segments.json")))
    if stage in {"translate", "subtitle_render", "output_finalize", "mux"}:
        files.append(("processed_segments.json", get_intermediate_path(context, "processed_segments.json")))
    if translation_enabled and stage in {"subtitle_render", "output_finalize", "mux"}:
        files.append(("translations.json", get_intermediate_path(context, "translations.json")))
    if stage in {"output_finalize", "mux"}:
        translations: dict[str, list[str]] = {}
        if translation_enabled:
            translations_path = get_intermediate_path(context, "translations.json")
            if translations_path.exists():
                payload = _read_json(translations_path)
                if isinstance(payload, dict):
                    translations = {
                        str(language): [str(value) for value in values]
                        for language, values in payload.items()
                        if isinstance(values, list)
                    }
        for track in build_subtitle_tracks(context, translations):
            files.append((Path(track["path"]).name, Path(track["path"])))
    if stage == "mux":
        files.append(("artifacts.json", context.work_dir / "artifacts.json"))
    return files


def _infer_resume_stage(current_stage: str, context: TaskContext) -> str:
    stage = normalize_stage_name(current_stage)
    diarization_enabled = bool(context.config_snapshot.get("whisper", {}).get("diarization_enabled", False))
    audio_format = str(context.config_snapshot["whisper"]["audio_format"]).strip().lower()
    audio_exists = get_intermediate_path(context, f"audio.{audio_format}").exists()
    asr_exists = get_intermediate_path(context, "asr_result.json").exists()
    aligned_exists = get_intermediate_path(context, "aligned_segments.json").exists()
    diarized_exists = get_intermediate_path(context, "diarized_segments.json").exists()
    processed_exists = get_intermediate_path(context, "processed_segments.json").exists()
    translations_exists = get_intermediate_path(context, "translations.json").exists()
    artifacts_exist = (context.work_dir / "artifacts.json").exists()

    if stage in {"run_asr", "align_segments", "diarize", "text_process", "translate", "subtitle_render", "output_finalize", "mux"} and not audio_exists:
        return "extract_audio"
    if stage in {"align_segments", "diarize", "text_process", "translate", "subtitle_render", "output_finalize", "mux"} and not asr_exists:
        return "run_asr"
    if stage in {"diarize", "text_process", "translate", "subtitle_render", "output_finalize", "mux"} and not aligned_exists:
        return "align_segments"
    if stage in {"diarize", "text_process", "translate", "subtitle_render", "output_finalize", "mux"}:
        try:
            aligned = load_aligned_segments(context)
            if any("repetition_loop" in recognition_issues(str(item.get("text", ""))) for item in aligned):
                return "diarize" if (diarization_enabled and not diarized_exists) else "text_process"
        except (OSError, ValueError, AttributeError, PipelineError):
            return "align_segments"
    if diarization_enabled and stage in {"text_process", "translate", "subtitle_render", "output_finalize", "mux"}:
        if not diarized_exists:
            return "diarize"
        try:
            load_diarized_segments(context)
        except (OSError, ValueError, AttributeError, PipelineError):
            return "diarize"
    if not diarization_enabled and stage == "diarize":
        return "text_process"
    if stage in {"translate", "subtitle_render", "output_finalize", "mux"} and not processed_exists:
        return "text_process"
    if stage in {"translate", "subtitle_render", "output_finalize", "mux"}:
        try:
            processed = load_processed_segments(context)
            if any(not has_spoken_text(str(item["text"])) for item in processed):
                return "text_process"
        except (OSError, ValueError, KeyError, TypeError, PipelineError):
            return "text_process"
    if bool(context.config_snapshot["translation"]["enabled"]) and stage in {"subtitle_render", "output_finalize", "mux"} and not translations_exists:
        return "translate"
    if bool(context.config_snapshot["translation"]["enabled"]) and stage in {"subtitle_render", "output_finalize", "mux"}:
        try:
            translations = load_translations(context)
            refusal_policy = str(context.config_snapshot["translation"].get("refusal_policy", "stop") or "stop").strip()
            allow_source_fallback = refusal_policy == "split_and_keep_source"
            for language in context.config_snapshot["translation"]["target_languages"]:
                validate_translation_lines(
                    processed,
                    translations.get(language),
                    str(language),
                    allow_source_fallback=allow_source_fallback,
                )
        except (OSError, ValueError, PipelineError):
            return "translate"
    if stage in {"output_finalize", "mux"} and not artifacts_exist and stage == "mux":
        return "output_finalize"
    return stage


def check_resume_feasibility(task: dict[str, Any]) -> dict[str, Any]:
    snapshot = task.get("config_snapshot")
    if not snapshot:
        return {"can_resume": False, "missing": ["config_snapshot"]}
    work_dir = Path(snapshot["processing"]["work_dir"]) / str(task["id"])
    context = TaskContext(
        task_id=int(task["id"]),
        file_path=str(task["file_path"]),
        config_snapshot=snapshot,
        work_dir=work_dir,
    )
    resume_stage = _infer_resume_stage(str(task["stage"]), context)
    missing: list[str] = []
    files = _required_resume_files({"stage": resume_stage}, context)
    for name, path in files:
        if not path.exists():
            missing.append(name)
            continue
        if path.suffix.lower() == ".json":
            try:
                _read_json(path)
            except Exception:
                missing.append(name)
    return {"can_resume": not missing, "missing": missing, "resume_stage": resume_stage}
