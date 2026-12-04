from __future__ import annotations

from collections import Counter
from copy import deepcopy
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable

from ..llm import sanitize_diagnostic_data
from .cache import WhisperModelCache
from .exceptions import PipelineError
from .helpers import filter_supported_kwargs
from .quality import audio_window

logger = logging.getLogger(__name__)

DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
DIARIZE_WINDOW_SECONDS = 600.0  # 10-minute active windows avoid O(N^2) clustering blowups on 2-3h videos
DIARIZE_SILENCE_SPLIT_SECONDS = 45.0
DIARIZE_WINDOW_MARGIN_SECONDS = 0.5


def resolve_diarization_hf_token(whisper_config: dict[str, Any]) -> str | None:
    configured = str(whisper_config.get("diarization_hf_token", "") or "").strip()
    if configured:
        return configured
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = str(os.environ.get(env_key, "") or "").strip()
        if value:
            return value
    return None


def _is_empty_diarization(diarize_segments: Any) -> bool:
    if diarize_segments is None:
        return True
    empty_attr = getattr(diarize_segments, "empty", None)
    if isinstance(empty_attr, bool):
        return empty_attr
    try:
        return len(diarize_segments) == 0
    except TypeError:
        return False


def _load_assign_word_speakers() -> Any:
    try:
        from whisperx.diarize import assign_word_speakers  # type: ignore

        return assign_word_speakers
    except ImportError:
        try:
            import whisperx  # type: ignore

            assign_fn = getattr(whisperx, "assign_word_speakers", None)
            if callable(assign_fn):
                return assign_fn
        except ImportError as exc:
            raise PipelineError("whisperx 未安装，无法执行说话人分配", error_code="DIARIZATION_FAILED") from exc
    raise PipelineError("当前 whisperx 版本缺少 assign_word_speakers，无法分配说话人", error_code="DIARIZATION_FAILED")


def _clean_speaker(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _propagate_speakers(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fill minor word-level speaker gaps (e.g. untimed punctuation) without altering timing."""
    normalized: list[dict[str, Any]] = []
    for raw_segment in segments:
        segment = dict(raw_segment)
        seg_speaker = _clean_speaker(segment.get("speaker"))
        words = segment.get("words")
        if isinstance(words, list) and words:
            copied_words = [dict(word) if isinstance(word, dict) else word for word in words]
            word_speakers = [
                _clean_speaker(word.get("speaker")) if isinstance(word, dict) else None
                for word in copied_words
            ]
            if any(word_speakers):
                first_known = next(spk for spk in word_speakers if spk is not None)
                last_known = first_known
                counts: Counter[str] = Counter()
                for idx, word in enumerate(copied_words):
                    if not isinstance(word, dict):
                        continue
                    spk = word_speakers[idx]
                    if spk is not None:
                        last_known = spk
                    else:
                        spk = last_known
                    word["speaker"] = spk
                    counts[spk] += 1
                if seg_speaker is None and counts:
                    seg_speaker = counts.most_common(1)[0][0]
            elif seg_speaker is not None:
                for word in copied_words:
                    if isinstance(word, dict):
                        word["speaker"] = seg_speaker
            segment["words"] = copied_words

        if seg_speaker is not None:
            segment["speaker"] = seg_speaker
        else:
            segment.pop("speaker", None)
        normalized.append(segment)
    return normalized


def _safe_error_text(exc: Exception, secret: str | None) -> str:
    raw = str(exc) or type(exc).__name__
    if secret:
        raw = raw.replace(secret, "[REDACTED]")
    sanitized = sanitize_diagnostic_data(raw)
    return str(sanitized).strip()


def _build_diarization_windows(
    segments: list[dict[str, Any]],
    *,
    max_window_seconds: float = DIARIZE_WINDOW_SECONDS,
    silence_split_seconds: float = DIARIZE_SILENCE_SPLIT_SECONDS,
) -> list[tuple[float, float, list[int]]]:
    """Group segment indices into active speech windows bounded by max_window_seconds."""
    if not segments:
        return []
    windows: list[tuple[float, float, list[int]]] = []
    current_indices: list[int] = []
    win_start = 0.0
    win_end = 0.0

    for idx, segment in enumerate(segments):
        seg_start = max(0.0, float(segment.get("start", 0.0)))
        seg_end = max(seg_start, float(segment.get("end", seg_start)))
        if not current_indices:
            current_indices = [idx]
            win_start = seg_start
            win_end = seg_end
            continue
        gap = seg_start - win_end
        projected_span = max(win_end, seg_end) - win_start
        if projected_span > max_window_seconds or gap >= silence_split_seconds:
            windows.append(
                (
                    max(0.0, win_start - DIARIZE_WINDOW_MARGIN_SECONDS),
                    win_end + DIARIZE_WINDOW_MARGIN_SECONDS,
                    current_indices,
                )
            )
            current_indices = [idx]
            win_start = seg_start
            win_end = seg_end
        else:
            current_indices.append(idx)
            win_end = max(win_end, seg_end)

    if current_indices:
        windows.append(
            (
                max(0.0, win_start - DIARIZE_WINDOW_MARGIN_SECONDS),
                win_end + DIARIZE_WINDOW_MARGIN_SECONDS,
                current_indices,
            )
        )
    return windows


def _shift_segment_times(segment: dict[str, Any], offset: float) -> dict[str, Any]:
    shifted = dict(segment)
    shifted["start"] = max(0.0, float(segment.get("start", 0.0)) - offset)
    shifted["end"] = max(shifted["start"], float(segment.get("end", shifted["start"])) - offset)
    words = segment.get("words")
    if isinstance(words, list):
        shifted_words = []
        for word in words:
            if not isinstance(word, dict):
                shifted_words.append(word)
                continue
            item = dict(word)
            if item.get("start") is not None:
                item["start"] = max(0.0, float(item["start"]) - offset)
            if item.get("end") is not None:
                item["end"] = max(item.get("start", 0.0), float(item["end"]) - offset)
            shifted_words.append(item)
        shifted["words"] = shifted_words
    return shifted


def _apply_assigned_speakers(
    targets: list[dict[str, Any]],
    assigned_segments: list[dict[str, Any]],
    *,
    speaker_prefix: str = "",
) -> None:
    """Copy speaker labels back onto original segments without altering original timestamps."""
    for target, assigned in zip(targets, assigned_segments):
        seg_spk = _clean_speaker(assigned.get("speaker"))
        if seg_spk:
            target["speaker"] = f"{speaker_prefix}{seg_spk}"
        target_words = target.get("words")
        assigned_words = assigned.get("words")
        if isinstance(target_words, list) and isinstance(assigned_words, list):
            for t_word, a_word in zip(target_words, assigned_words):
                if isinstance(t_word, dict) and isinstance(a_word, dict):
                    w_spk = _clean_speaker(a_word.get("speaker"))
                    if w_spk:
                        t_word["speaker"] = f"{speaker_prefix}{w_spk}"


class WhisperXDiarizer:
    def __init__(self, model_cache: WhisperModelCache | None = None) -> None:
        self.model_cache = model_cache or WhisperModelCache()

    def diarize(
        self,
        segments: list[dict[str, Any]],
        audio_path: Path,
        device: str,
        *,
        model_name: str = DEFAULT_DIARIZATION_MODEL,
        hf_token: str | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        window_seconds: float = DIARIZE_WINDOW_SECONDS,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> list[dict[str, Any]]:
        if not segments:
            return []

        if cancel_check is not None:
            cancel_check()

        copied_segments = deepcopy(segments)
        try:
            diarize_model = self.model_cache.get_diarize_model(model_name, device, hf_token=hf_token)
        except PipelineError:
            raise
        except Exception as exc:
            safe_msg = _safe_error_text(exc, hf_token)
            raise PipelineError(
                f"说话人分离模型加载失败（请配置有效 HF_TOKEN 并同意 HuggingFace 上 {model_name} 协议，"
                f"或将模型挂载到 /models）: {safe_msg}",
                error_code="DIARIZATION_FAILED",
            ) from None

        raw_call_kwargs: dict[str, Any] = {}
        if min_speakers is not None and max_speakers is not None and min_speakers > 0 and min_speakers == max_speakers:
            raw_call_kwargs["num_speakers"] = int(min_speakers)
        else:
            if min_speakers is not None and min_speakers > 0:
                raw_call_kwargs["min_speakers"] = int(min_speakers)
            if max_speakers is not None and max_speakers > 0:
                raw_call_kwargs["max_speakers"] = int(max_speakers)
        call_kwargs = filter_supported_kwargs(diarize_model, raw_call_kwargs)

        windows = _build_diarization_windows(copied_segments, max_window_seconds=window_seconds)
        total_span = max((float(seg.get("end", 0.0)) for seg in copied_segments), default=0.0)
        can_slice_wav = audio_path.exists() and audio_path.suffix.lower() == ".wav"
        use_windowed = can_slice_wav and (len(windows) > 1 or total_span > window_seconds)

        if not use_windowed:
            started_at = time.perf_counter()
            try:
                diarize_segments = diarize_model(str(audio_path), **call_kwargs)
            except PipelineError:
                raise
            except Exception as exc:
                safe_msg = _safe_error_text(exc, hf_token)
                raise PipelineError(f"说话人分离执行失败: {safe_msg}", error_code="DIARIZATION_FAILED") from None

            if _is_empty_diarization(diarize_segments):
                logger.warning("说话人分离未检测到有效说话人区间，保留原始时间戳继续")
                return copied_segments

            assign_word_speakers = _load_assign_word_speakers()
            assign_kwargs = filter_supported_kwargs(assign_word_speakers, {"fill_nearest": True})
            try:
                assigned = assign_word_speakers(diarize_segments, {"segments": copied_segments}, **assign_kwargs)
            except PipelineError:
                raise
            except Exception as exc:
                safe_msg = _safe_error_text(exc, hf_token)
                raise PipelineError(f"说话人标签分配失败: {safe_msg}", error_code="DIARIZATION_FAILED") from None

            assigned_segments = assigned.get("segments", copied_segments) if isinstance(assigned, dict) else copied_segments
            if not isinstance(assigned_segments, list):
                return copied_segments
            if progress_callback is not None:
                progress_callback(1, 1)
            logger.info("说话人分离完成（整段模式），耗时 %.1fs", time.perf_counter() - started_at)
            return _propagate_speakers(assigned_segments)

        total_windows = len(windows)
        logger.info(
            "长音频启用分段说话人分离: 共 %d 个活跃窗口（单窗上限 %.0fs，总跨度 %.0fs）",
            total_windows,
            window_seconds,
            total_span,
        )
        assign_word_speakers = None
        assign_kwargs: dict[str, Any] = {}
        for win_idx, (win_start, win_end, seg_indices) in enumerate(windows):
            if cancel_check is not None:
                cancel_check()
            started_at = time.perf_counter()
            target_segs = [copied_segments[i] for i in seg_indices]
            try:
                with audio_window(audio_path, win_start, win_end, trim_silence=False) as (clip_path, actual_offset, _):
                    diarize_segments = diarize_model(str(clip_path), **call_kwargs)
                    if _is_empty_diarization(diarize_segments):
                        logger.warning(
                            "说话人分离窗口 %d/%d (%.0f–%.0fs) 未检测到说话人区间",
                            win_idx + 1,
                            total_windows,
                            win_start,
                            win_end,
                        )
                    else:
                        if assign_word_speakers is None:
                            assign_word_speakers = _load_assign_word_speakers()
                            assign_kwargs = filter_supported_kwargs(assign_word_speakers, {"fill_nearest": True})
                        local_segs = [_shift_segment_times(seg, actual_offset) for seg in target_segs]
                        assigned = assign_word_speakers(diarize_segments, {"segments": local_segs}, **assign_kwargs)
                        assigned_segments = assigned.get("segments", local_segs) if isinstance(assigned, dict) else local_segs
                        if isinstance(assigned_segments, list):
                            prefix = f"W{win_idx}_" if total_windows > 1 else ""
                            _apply_assigned_speakers(target_segs, assigned_segments, speaker_prefix=prefix)
            except PipelineError:
                raise
            except Exception as exc:
                safe_msg = _safe_error_text(exc, hf_token)
                raise PipelineError(
                    f"说话人分离窗口 {win_idx + 1}/{total_windows} 执行失败: {safe_msg}",
                    error_code="DIARIZATION_FAILED",
                ) from None

            logger.info(
                "说话人分离窗口 %d/%d (%.0f–%.0fs, %d 片段) 完成，耗时 %.1fs",
                win_idx + 1,
                total_windows,
                win_start,
                win_end,
                len(seg_indices),
                time.perf_counter() - started_at,
            )
            if progress_callback is not None:
                progress_callback(win_idx + 1, total_windows)

        return _propagate_speakers(copied_segments)
