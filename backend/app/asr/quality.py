"""Bounded local recovery for recognizer loops and implausible word alignment."""

from array import array
from contextlib import contextmanager
import logging
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Iterator
import wave

from ..segment_cleaner import _timed_words, has_spoken_text, vocalization_key


logger = logging.getLogger(__name__)
_LOOP = re.compile(r"(?P<unit>[^\W_]{2,12}?[。．.！？!?、，,\s]{0,2})(?P=unit){7,}")
_HALLUCINATION_STRIP = re.compile(r"[\s。．.！？!?、，,・…ー〜～—―「」『』【】（）()\[\]\"'`♪♫★☆]+")
_EXACT_HALLUCINATIONS = frozenset({
    # Japanese YouTube / broadcast phantom captions frequently hallucinated by Whisper on silent/BGM spans
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご視聴いただきありがとうございました",
    "ご視聴いただきありがとうございます",
    "ご覧いただきありがとうございます",
    "ご覧いただきありがとうございました",
    "最後までご視聴ありがとうございました",
    "最後までご視聴ありがとうございます",
    "最後まで見てくれてありがとう",
    "最後まで見てくれてありがとうございました",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "チャンネル登録高評価お願いします",
    "チャンネル登録と高評価お願いします",
    "チャンネル登録と高評価よろしくお願いします",
    "高評価お願いします",
    "高評価よろしくお願いします",
    "本日の動画は以上です",
    "字幕作成",
    "字幕提供",
    "字幕制作",
    "mbcニュース",
    "nhkニュース",
    # Chinese & English Whisper phantom captions
    "感谢观看",
    "谢谢观看",
    "感谢您的观看",
    "请不吝点赞订阅转发打赏支持明镜与点点栏目",
    "字幕由amaraorg社区提供",
    "thanksforwatching",
    "thankyouforwatching",
    "pleasesubscribe",
    "subtitlesbytheamaraorgcommunity",
    "amaraorg",
})
_HALLUCINATION_PREFIXES = (
    "字幕作成",
    "字幕提供",
    "字幕制作",
    "翻訳:",
    "翻訳：",
    "字幕:",
    "字幕：",
    "subtitlesby",
)


def is_hallucination_segment(text: str) -> bool:
    """Return True when the entire segment matches a known Whisper phantom caption."""
    compact = _HALLUCINATION_STRIP.sub("", text).strip().casefold()
    if not compact:
        return False
    if compact in _EXACT_HALLUCINATIONS:
        return True
    if len(compact) <= 28 and any(compact.startswith(prefix) for prefix in _HALLUCINATION_PREFIXES):
        return True
    return False


def recognition_issues(text: str, *, check_hallucination: bool = False) -> list[str]:
    if not has_spoken_text(text):
        return ["non_speech_symbols"] if text.strip() else []
    if check_hallucination and is_hallucination_segment(text):
        return ["hallucination"]
    if not vocalization_key(text) and _LOOP.search(text):
        return ["repetition_loop"]
    return []


def collapse_recognition_loops(text: str) -> str:
    """Keep one copy of each detected loop while preserving surrounding text."""
    def collapse(match: re.Match[str]) -> str:
        unit = match.group("unit")
        for size in range(1, len(unit) + 1):
            if len(unit) % size == 0 and unit == unit[:size] * (len(unit) // size):
                return unit[:size]
        return unit

    return _LOOP.sub(collapse, text)


def normalize_aligned_words(segment: dict[str, Any]) -> dict[str, Any]:
    """Repair harmless wav2vec2 quirks (pause-stretched punctuation & isolated untimed tokens)
    before running alignment_issues() so valid word timings are not discarded."""
    words = segment.get("words")
    if not isinstance(words, list) or not words:
        return segment

    seg_start = float(segment.get("start", 0.0))
    seg_end = max(seg_start, float(segment.get("end", seg_start)))
    repaired = [dict(w) if isinstance(w, dict) else w for w in words]

    def _valid_span(item: Any) -> tuple[float, float] | None:
        if not isinstance(item, dict):
            return None
        s, e = item.get("start"), item.get("end")
        if s is None or e is None:
            return None
        try:
            sf, ef = float(s), float(e)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(sf) or not math.isfinite(ef) or ef < sf:
            return None
        return sf, ef

    spoken_indices = [
        i for i, w in enumerate(repaired)
        if isinstance(w, dict) and has_spoken_text(str(w.get("word", "")))
    ]
    timed_spoken = [i for i in spoken_indices if _valid_span(repaired[i]) is not None]

    # 1. Interpolate isolated untimed spoken tokens when >= 60% of spoken tokens have valid timings.
    if spoken_indices and len(timed_spoken) < len(spoken_indices) and (len(timed_spoken) / len(spoken_indices)) >= 0.6:
        i = 0
        while i < len(repaired):
            item = repaired[i]
            if not isinstance(item, dict) or not has_spoken_text(str(item.get("word", ""))) or _valid_span(item) is not None:
                i += 1
                continue
            run_end = i
            while (
                run_end + 1 < len(repaired)
                and isinstance(repaired[run_end + 1], dict)
                and has_spoken_text(str(repaired[run_end + 1].get("word", "")))
                and _valid_span(repaired[run_end + 1]) is None
            ):
                run_end += 1
            left_time = seg_start
            for k in range(i - 1, -1, -1):
                span = _valid_span(repaired[k])
                if span is not None:
                    left_time = span[1]
                    break
            right_time = seg_end
            for k in range(run_end + 1, len(repaired)):
                span = _valid_span(repaired[k])
                if span is not None:
                    right_time = span[0]
                    break
            right_time = max(left_time, right_time)
            count = run_end - i + 1
            step = (right_time - left_time) / count
            for offset, idx in enumerate(range(i, run_end + 1)):
                repaired[idx]["start"] = round(left_time + offset * step, 3)
                repaired[idx]["end"] = round(left_time + (offset + 1) * step, 3)
            i = run_end + 1

    # 2. Clamp punctuation tokens that absorbed inter-sentence silence back onto the adjacent spoken word.
    last_spoken_end: float | None = None
    for idx, item in enumerate(repaired):
        if not isinstance(item, dict):
            continue
        word_text = str(item.get("word", ""))
        span = _valid_span(item)
        if has_spoken_text(word_text):
            if span is not None:
                last_spoken_end = span[1]
            continue
        if span is None or (span[1] - span[0]) > 0.15:
            anchor = last_spoken_end
            if anchor is None:
                for nxt in repaired[idx + 1:]:
                    nxt_span = _valid_span(nxt)
                    if nxt_span is not None:
                        anchor = nxt_span[0]
                        break
            if anchor is None:
                anchor = seg_start
            anchor = max(seg_start, min(seg_end, anchor))
            item["start"] = round(anchor, 3)
            item["end"] = round(anchor, 3)

    return {**segment, "words": repaired}


def alignment_issues(segment: dict[str, Any]) -> list[str]:
    words = segment.get("words")
    if not words:
        return []
    if not _timed_words(segment):
        return ["incomplete_word_timing"]
    if vocalization_key(str(segment.get("text", ""))):
        if all(float(w["end"]) - float(w["start"]) <= 0.041 and w.get("score", 1.0) == 0 for w in words):
            return ["collapsed_vocalization"]
        return []
    spoken = [word for word in words if has_spoken_text(str(word.get("word", "")))]
    issues = []
    if any(not has_spoken_text(str(w.get("word", ""))) and float(w["end"]) - float(w["start"]) > 0.8 for w in words):
        issues.append("stretched_punctuation")
    if any(float(w["end"]) - float(w["start"]) > max(2.0, len(str(w["word"])) * 0.8) for w in spoken):
        issues.append("stretched_word")
    if len(spoken) >= 5:
        tiny = sum(float(w["end"]) - float(w["start"]) <= 0.041 for w in spoken)
        low = sum(w.get("score") is not None and float(w["score"]) < 0.1 for w in spoken if "score" in w)
        if tiny / len(spoken) > 0.6 and low / len(spoken) > 0.5:
            issues.append("compressed_low_confidence_words")
    return issues


def same_dialogue(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> bool:
    def compact(items: list[dict[str, Any]]) -> str:
        return re.sub(r"\s+", "", "".join(str(item.get("text", "")) for item in items))
    return compact(left) == compact(right)


@contextmanager
def audio_window(audio_path: Path, start: float, end: float, *, trim_silence: bool = False) -> Iterator[tuple[Path, float, float]]:
    """Crop PCM WAV without re-encoding. Energy trimming only removes quiet edges."""
    with wave.open(str(audio_path), "rb") as source:
        params = source.getparams()
        rate = source.getframerate()
        first = max(0, min(round(start * rate), source.getnframes()))
        last = min(round(end * rate), source.getnframes())
        if last <= first:
            raise ValueError("局部音频窗口为空")
        source.setpos(first)
        frames = source.readframes(last - first)
    frame_width = params.sampwidth * params.nchannels
    if trim_silence and params.sampwidth == 2:
        samples = array("h", frames)
        if sys.byteorder != "little":
            samples.byteswap()
        hop = max(1, round(rate * 0.02))
        energies = []
        for offset in range(0, last - first, hop):
            chunk = samples[offset * params.nchannels:(offset + hop) * params.nchannels]
            energies.append(math.sqrt(sum(float(x) ** 2 for x in chunk) / max(len(chunk), 1)) / 32768)
        peak = max(energies, default=0)
        floor = sorted(energies)[len(energies) // 5] if energies else 0
        threshold = max(0.001, min(peak * 0.08, floor * 3))
        active = [i for i, value in enumerate(energies) if value > threshold]
        if active:
            leading = max(0, active[0] * hop - round(rate * 0.12))
            trailing = min(last - first, (active[-1] + 1) * hop + round(rate * 0.12))
            frames = frames[leading * frame_width:trailing * frame_width]
            first += leading
    with tempfile.TemporaryDirectory(prefix="subpipeline-audio-") as folder:
        clip = Path(folder) / "window.wav"
        with wave.open(str(clip), "wb") as output:
            output.setparams(params)
            output.writeframes(frames)
        yield clip, first / rate, len(frames) / frame_width / rate


def offset_segments(segments: list[dict[str, Any]], offset: float, duration: float) -> list[dict[str, Any]]:
    result = []
    for segment in segments:
        start, end = float(segment["start"]), float(segment["end"])
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("局部模型返回了无效时间戳")
        item = {**segment, "start": offset + max(0, min(start, duration)),
                "end": offset + max(0, min(end, duration))}
        if item["end"] <= item["start"]:
            raise ValueError("局部模型返回了无效时间戳")
        if isinstance(segment.get("words"), list):
            item["words"] = [
                {**w, **{key: float(w[key]) + offset for key in ("start", "end") if w.get(key) is not None}}
                for w in segment["words"]
            ]
        result.append(item)
    return result
