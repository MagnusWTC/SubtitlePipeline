from __future__ import annotations

from pathlib import Path
import logging
from typing import Any

from ..cache import WhisperModelCache
from ..exceptions import PipelineError
from ..helpers import normalize_asr_segments
from ..quality import alignment_issues, audio_window, normalize_aligned_words, offset_segments, same_dialogue


logger = logging.getLogger(__name__)


class WhisperXAligner:
    def __init__(self, model_cache: WhisperModelCache | None = None) -> None:
        self.model_cache = model_cache or WhisperModelCache()

    def align(
        self,
        segments: list[dict[str, Any]],
        audio_path: Path,
        language: str | None,
        device: str,
    ) -> list[dict[str, Any]]:
        if not segments:
            return []
        try:
            import whisperx  # type: ignore
        except ImportError as exc:
            raise PipelineError("whisperx 未安装，无法执行强制对齐") from exc

        align_language = str(language or "en").strip() or "en"
        align_model, metadata = self.model_cache.get_align_model(align_language, device)
        aligned = whisperx.align(segments, align_model, metadata, str(audio_path), device)
        normalized = normalize_asr_segments(aligned.get("segments", []))
        if not same_dialogue(segments, normalized):
            logger.warning("对齐结果未覆盖全部识别文本，保留完整原文和原始时间戳")
            return [{**segment, "alignment_issues": ["text_coverage"], "timing_source": "asr_fallback"}
                    for segment in segments]
        repaired = []
        for raw_segment in normalized:
            segment = normalize_aligned_words(raw_segment)
            issues = alignment_issues(segment)
            if not issues:
                repaired.append(segment)
                continue
            matches = [source for source in segments if same_dialogue([source], [segment])]
            reference = min(matches, key=lambda source: abs(source["start"] - segment["start"])) if matches else segment
            logger.warning("对齐异常 %s，尝试局部重对齐: %.2f–%.2fs", issues, segment["start"], segment["end"])
            try:
                with audio_window(audio_path, reference["start"], reference["end"], trim_silence=True) as (clip, offset, duration):
                    local = [{"start": 0.0, "end": duration, "text": segment["text"]}]
                    result = whisperx.align(local, align_model, metadata, str(clip), device)
                    candidates = [normalize_aligned_words(item) for item in normalize_asr_segments(result.get("segments", []))]
                    if not candidates or not same_dialogue(local, candidates) or any(alignment_issues(item) for item in candidates):
                        raise ValueError("局部对齐质量检查未通过")
                    repaired.extend(offset_segments(candidates, offset, duration))
            except Exception as exc:
                logger.warning("局部对齐仍不可靠，保留整句而不按异常字时间切分: %s", exc)
                repaired.append({"start": reference["start"], "end": reference["end"], "text": segment["text"],
                                 "alignment_issues": issues, "timing_source": "asr_fallback"})
        return repaired
