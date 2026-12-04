from __future__ import annotations

from pathlib import Path
import logging
from typing import Any

from ..model_manager import (
    DEFAULT_PROVIDER,
    get_default_model_name,
    infer_provider_from_model_name,
    normalize_provider_name,
    resolve_model_name,
)
from .cache import WhisperModelCache
from .factory import ASRProviderFactory
from .helpers import normalize_asr_segments
from .quality import collapse_recognition_loops, recognition_issues


logger = logging.getLogger(__name__)


def sanitize_recognition(
    segments: list[dict[str, Any]],
    report: Any = None,
    *,
    filter_hallucinations: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cleaned = []
    diagnostics = []
    for segment in segments:
        issues = recognition_issues(str(segment["text"]), check_hallucination=filter_hallucinations)
        if not issues:
            cleaned.append(segment)
            continue
        diagnostic = {"start": segment["start"], "end": segment["end"], "issues": issues,
                      "original_text": segment["text"], "recovered": False}
        diagnostics.append(diagnostic)
        if "hallucination" in issues:
            diagnostic["fallback"] = "filtered_hallucination"
            diagnostic["recovered"] = True
            message = (
                f"已过滤疑似 ASR 幻觉片段: {segment['start']:.2f}–{segment['end']:.2f}s "
                f"({str(segment['text']).strip()[:40]})"
            )
        elif "repetition_loop" in issues:
            fallback = {key: value for key, value in segment.items() if key != "words"}
            fallback["text"] = collapse_recognition_loops(str(segment["text"]))
            cleaned.append(fallback)
            diagnostic["fallback"] = "collapsed_original"
            message = (f"识别结果存在异常重复，已压缩并继续；该片段可能有遗漏，请核查: "
                       f"{segment['start']:.2f}–{segment['end']:.2f}s")
        else:
            cleaned.append(segment)
            message = f"识别结果仅包含符号，后续将过滤: {segment['start']:.2f}–{segment['end']:.2f}s"
        logger.warning(message)
        if report:
            report(message)
    return cleaned, diagnostics


def run_asr(
    context: Any,
    audio_path: Path,
    model_cache: WhisperModelCache | None = None,
    database: Any = None,
) -> dict[str, Any]:
    whisper_config = context.config_snapshot["whisper"]
    subtitle_config = context.config_snapshot["subtitle"]
    source_language = str(subtitle_config.get("source_language", "auto")).strip().lower()
    language_hint = source_language if source_language and source_language != "auto" else None
    provider_name = normalize_provider_name(
        whisper_config.get("provider")
        or infer_provider_from_model_name(str(whisper_config.get("model_name", "")), DEFAULT_PROVIDER)
    )
    canonical_whisper_config = {
        **whisper_config,
        "provider": provider_name,
        "model_name": resolve_model_name(
            str(whisper_config.get("model_name", get_default_model_name(provider_name))),
            provider_name,
        ),
    }

    model_name = canonical_whisper_config["model_name"]
    device = canonical_whisper_config["device"]
    if database is not None:
        database.log(context.task_id, "run_asr", "INFO", f"ASR 配置: 模型={model_name}, Provider={provider_name}, 设备={device}")

    provider = ASRProviderFactory.create(canonical_whisper_config, model_cache or WhisperModelCache())
    result = provider.transcribe(audio_path, language_hint)
    report = None if database is None else lambda message: database.log(context.task_id, "run_asr", "WARNING", message)
    advanced = canonical_whisper_config.get("advanced", {})
    filter_hallucinations = bool(advanced.get("whisperx_filter_hallucinations", True)) if isinstance(advanced, dict) else True
    segments, diagnostics = sanitize_recognition(
        normalize_asr_segments(result.get("segments", [])),
        report,
        filter_hallucinations=filter_hallucinations,
    )

    if database is not None:
        database.log(
            context.task_id,
            "run_asr",
            "INFO",
            f"ASR 完成: 识别到 {len(segments)} 个片段, 语言={result.get('language', 'unknown')}",
        )

    return {
        "segments": segments,
        "language": str(result.get("language", language_hint or "auto")),
        "device": canonical_whisper_config["device"],
        "audio_path": str(audio_path),
        "provider": provider.provider_name,
        "quality_issues": diagnostics,
    }
