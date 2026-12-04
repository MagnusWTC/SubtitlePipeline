"""Keep semantic subtitle units and their original alignment boundaries together."""

from collections import Counter
import math
import re
from typing import Any


MIN_CUE_DURATION = 0.8
DEFAULT_PAUSE_SPLIT_SECONDS = 0.4
DEFAULT_MAX_SUBTITLE_CHARS = 20
_DECORATION = r"[ー〜～—―っッ゛゜\u3099\u309a…\.\s、,，。!！?？]*"
_VOCAL_UNITS = ("はぁ", "ハァ", "うん", "ウン", "あ", "ア", "ぁ", "う", "ウ", "ぅ",
                "え", "エ", "ぇ", "お", "オ", "ぉ", "ん", "ン", "啊", "呀", "嗯", "唔", "呜", "嗚", "哦", "喔", "呃", "哈", "呵", "哼", "诶", "欸")
_VOCAL_RUN = re.compile(
    r"(?<![^\W_])(?:" + "|".join(r"(?:" + re.escape(unit) + _DECORATION + r"){2,}" for unit in _VOCAL_UNITS) + r")(?![^\W_])"
)
_SENTENCE_END = frozenset("。！？!?.")
_CLOSERS = frozenset('」』】）》”’\"\'')


def has_spoken_text(text: str) -> bool:
    # Punctuation, emoji and isolated voicing marks are not spoken dialogue.
    return any(char.isalnum() and char not in "゛゜ー" for char in text)


def _spoken_char_count(text: str) -> int:
    return sum(1 for char in text if char.isalnum() and char not in "゛゜ー")


def _display_length(text: str) -> float:
    """Estimate visual line width (CJK/kana = 1.0, ASCII alnum/space = 0.5)."""
    total = 0.0
    for char in text:
        if char.isspace():
            total += 0.5
        elif char.isascii() and char.isalnum():
            total += 0.5
        elif char.isalnum() and char not in "゛゜":
            total += 1.0
    return total


def _clean_speaker(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _speakers_compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_speaker = _clean_speaker(left.get("speaker"))
    right_speaker = _clean_speaker(right.get("speaker"))
    if left_speaker is None and right_speaker is None:
        return True
    return left_speaker == right_speaker


def _ends_with_sentence_punctuation(text: str) -> bool:
    stripped = text.strip()
    while stripped and stripped[-1] in _CLOSERS:
        stripped = stripped[:-1].rstrip()
    return bool(stripped and stripped[-1] in _SENTENCE_END)


def fix_timestamp_anomalies(segment: dict[str, Any]) -> dict[str, Any]:
    start, end = float(segment["start"]), float(segment["end"])
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError("字幕时间戳必须是有限数值")
    start = round(max(0.0, start), 2)
    end = round(end, 2)
    return {**segment, "start": start, "end": end if end > start else round(start + 0.1, 2)}


def vocalization_key(text: str) -> str | None:
    compact = re.sub(r"[\s。.!！?？、,，…ー〜～—―っッ゛゜\u3099\u309a]", "", text)
    compact = compact.translate(str.maketrans("アぁウぅエぇオぉン嗚", "ああううええおおん呜"))
    compact = compact.replace("ハァ", "はぁ").replace("はあ", "はぁ")
    if "うん" in compact and re.fullmatch(r"[うん]+", compact):
        return "うん"
    for unit in _VOCAL_UNITS:
        if compact and re.fullmatch(r"(?:" + re.escape(unit) + r")+", compact):
            return {"ア": "あ", "ぁ": "あ", "ウ": "う", "ぅ": "う", "エ": "え", "ぇ": "え",
                    "オ": "お", "ぉ": "お", "ン": "ん", "ウン": "うん", "ハァ": "はぁ"}.get(unit, unit)
    return None


def compress_repetitions(text: str) -> str:
    """Collapse sounds, including decorated/spaced variants, but preserve dialogue."""
    vocal = vocalization_key(text)
    if vocal:
        ending = re.search(r"[。.!！?？]+$", text.strip())
        return vocal + (ending.group() if ending else "")

    def collapse(match: re.Match[str]) -> str:
        value = match.group()
        ending = re.search(r"[。.!！?？、,，]+\s*$", value)
        return (vocalization_key(value) or value) + (ending.group().strip() if ending else "")

    text = _VOCAL_RUN.sub(collapse, text)
    return re.sub(r"(えっ|あっ|なに|何)(?:\1){3,}", r"\1", text)


def _timed_words(segment: dict[str, Any]) -> list[tuple[int, int, float, float, str | None]]:
    text = str(segment["text"])
    words = segment.get("words")
    if not isinstance(words, list) or not words:
        return []
    result: list[tuple[int, int, float, float, str | None]] = []
    cursor = 0
    seg_start = float(segment["start"])
    seg_end = float(segment["end"])
    previous_end = seg_start
    for item in words:
        if not isinstance(item, dict):
            return []
        word = str(item.get("word", "")).strip()
        if not word:
            return []
        raw_start, raw_end = item.get("start"), item.get("end")
        if raw_start is None or raw_end is None:
            # WhisperX wav2vec2 alignment frequently leaves pure punctuation untimed;
            # anchor punctuation to previous_end rather than discarding all word timings.
            if has_spoken_text(word):
                return []
            start = previous_end
            end = previous_end
        else:
            try:
                start, end = float(raw_start), float(raw_end)
            except (TypeError, ValueError):
                return []
        position = text.find(word, cursor)
        if (position < 0 or text[cursor:position].strip() or not math.isfinite(start)
                or not math.isfinite(end) or start < previous_end - 0.05 or end < start
                or start < seg_start - 0.1 or end > seg_end + 0.1):
            return []
        cursor = position + len(word)
        speaker = _clean_speaker(item.get("speaker"))
        result.append((position, cursor, start, end, speaker))
        previous_end = end
    return [] if text[cursor:].strip() else result


def _semantic_boundaries(text: str) -> set[int]:
    boundaries = {len(text)}
    for i, char in enumerate(text):
        if char not in _SENTENCE_END:
            continue
        if char == "." and i and i + 1 < len(text) and text[i - 1].isdigit() and text[i + 1].isdigit():
            continue
        end = i + 1
        while end < len(text) and (text[end] in _SENTENCE_END or text[end] in _CLOSERS):
            end += 1
        boundaries.add(end)
    return boundaries


def _smooth_word_speakers(
    words: list[tuple[int, int, float, float, str | None]],
    text: str,
    boundaries: set[int],
) -> list[tuple[int, int, float, float, str | None]]:
    """Stabilize noisy character/word speaker transitions without erasing real turns."""
    speakers: list[str | None] = [word[4] for word in words]
    if not any(speakers):
        return words

    # 1. Fill missing speakers (punctuation inherits preceding spoken token).
    first_known = next(spk for spk in speakers if spk is not None)
    last_known = first_known
    for i, (pos, end_pos, _, _, spk) in enumerate(words):
        if not has_spoken_text(text[pos:end_pos]):
            speakers[i] = last_known
        elif spk is not None:
            last_known = spk
            speakers[i] = spk
        else:
            speakers[i] = last_known

    # 2. Debounce tiny 1-char mid-word blips sandwiched inside the same speaker (A -> blip B -> A).
    runs: list[list[Any]] = []
    for i, spk in enumerate(speakers):
        if runs and runs[-1][0] == spk:
            runs[-1][2] = i
        else:
            runs.append([spk, i, i])

    for k in range(1, len(runs) - 1):
        prev_spk = runs[k - 1][0]
        next_spk = runs[k + 1][0]
        if prev_spk != next_spk:
            continue
        run_start, run_end = runs[k][1], runs[k][2]
        run_text = text[words[run_start][0]:words[run_end][1]]
        run_duration = words[run_end][3] - words[run_start][2]
        left_gap = words[run_start][2] - words[run_start - 1][3]
        right_gap = words[run_end + 1][2] - words[run_end][3]
        boundary_adjacent = words[run_start - 1][1] in boundaries or words[run_end][1] in boundaries
        if (
            _spoken_char_count(run_text) <= 1
            and run_duration < 0.25
            and left_gap < 0.25
            and right_gap < 0.25
            and not boundary_adjacent
        ):
            for idx in range(run_start, run_end + 1):
                speakers[idx] = prev_spk

    # 3. Snap slight boundary bleed (<= 2 chars / <= 0.25s) onto adjacent sentence punctuation.
    for i in range(len(words) - 1):
        if speakers[i] == speakers[i + 1] or words[i][1] in boundaries:
            continue
        if i > 0 and words[i - 1][1] in boundaries:
            token_text = text[words[i][0]:words[i][1]]
            if _spoken_char_count(token_text) <= 2 and (words[i][3] - words[i][2]) <= 0.25:
                speakers[i] = speakers[i + 1]
                continue
        next_hits_boundary = words[i + 1][1] in boundaries or (
            i + 2 < len(words)
            and not has_spoken_text(text[words[i + 2][0]:words[i + 2][1]])
            and words[i + 2][1] in boundaries
        )
        if next_hits_boundary:
            token_text = text[words[i + 1][0]:words[i + 1][1]]
            if _spoken_char_count(token_text) <= 2 and (words[i + 1][3] - words[i + 1][2]) <= 0.25:
                speakers[i + 1] = speakers[i]

    # 4. Keep pure punctuation attached to its preceding spoken token's speaker.
    for i in range(1, len(words)):
        if not has_spoken_text(text[words[i][0]:words[i][1]]):
            speakers[i] = speakers[i - 1]

    return [(pos, end_pos, start, end, speakers[i]) for i, (pos, end_pos, start, end, _) in enumerate(words)]


def _dominant_speaker(
    words_slice: list[tuple[int, int, float, float, str | None]],
    text: str,
    fallback: str | None = None,
) -> str | None:
    counts: Counter[str] = Counter()
    for pos, end_pos, _, _, speaker in words_slice:
        if speaker and has_spoken_text(text[pos:end_pos]):
            counts[speaker] += 1
    if counts:
        return counts.most_common(1)[0][0]
    for _, _, _, _, speaker in words_slice:
        if speaker:
            return speaker
    return fallback


def _make_part(start: float, end: float, text: str, speaker: str | None) -> dict[str, Any]:
    part: dict[str, Any] = {"start": start, "end": end, "text": text}
    if speaker:
        part["speaker"] = speaker
    return part


def _split_untimed_multisection(
    segment: dict[str, Any],
    max_duration: float,
    max_chars: int,
) -> list[dict[str, Any]]:
    """Fallback splitter when alignment lacked word timestamps: split at sentence boundaries
    (and soft comma boundaries for overly long single sentences) with proportional timing."""
    text = str(segment.get("text", "")).strip()
    if not text or vocalization_key(text):
        return [segment]

    seg_start = float(segment["start"])
    seg_end = float(segment["end"])
    duration = seg_end - seg_start
    speaker = _clean_speaker(segment.get("speaker"))

    boundaries = sorted(_semantic_boundaries(text))
    sentences: list[str] = []
    prev = 0
    for end_pos in boundaries:
        piece = text[prev:end_pos].strip()
        if piece:
            if has_spoken_text(piece) or not sentences:
                sentences.append(piece)
            else:
                sentences[-1] += piece
        prev = end_pos

    # Further split any single long sentence at soft comma/semicolon boundaries when exceeding limits.
    refined: list[str] = []
    char_limit = max(max_chars, 12) if max_chars > 0 else 24
    for sentence in sentences:
        if len(sentences) == 1 and duration <= max_duration and _display_length(sentence) <= char_limit * 1.3:
            refined.append(sentence)
            continue
        if _display_length(sentence) <= char_limit * 1.3:
            refined.append(sentence)
            continue
        clauses = [c.strip() for c in re.split(r"(?<=[、,，;；：:])\s*", sentence) if c.strip()]
        if len(clauses) <= 1:
            refined.append(sentence)
            continue
        buf = ""
        for clause in clauses:
            if buf and _display_length(buf + clause) > char_limit:
                refined.append(buf)
                buf = clause
            else:
                buf = join_subtitle_text(buf, clause) if buf else clause
        if buf:
            refined.append(buf)

    if len(refined) < 2:
        return [segment]

    weights = [max(_display_length(piece), 1.0) for piece in refined]
    total_weight = sum(weights)
    cursor = seg_start
    parts: list[dict[str, Any]] = []
    for idx, (piece, weight) in enumerate(zip(refined, weights)):
        part_end = seg_end if idx == len(refined) - 1 else cursor + duration * (weight / total_weight)
        parts.append(fix_timestamp_anomalies(_make_part(cursor, part_end, piece, speaker)))
        cursor = part_end
    return parts


def split_long_segment(
    segment: dict[str, Any],
    max_duration: float = 7.0,
    *,
    pause_split_seconds: float = DEFAULT_PAUSE_SPLIT_SECONDS,
    max_chars: int = DEFAULT_MAX_SUBTITLE_CHARS,
    split_untimed_sentences: bool = False,
) -> list[dict[str, Any]]:
    """Split at speaker switches, pauses, and mapped semantic boundaries."""
    words = _timed_words(segment)
    if len(words) < 2:
        if split_untimed_sentences:
            return _split_untimed_multisection(segment, max_duration, max_chars)
        return [segment]
    text = str(segment["text"])
    fallback_speaker = _clean_speaker(segment.get("speaker"))
    boundaries = _semantic_boundaries(text)
    words = _smooth_word_speakers(words, text, boundaries)

    if vocalization_key(text):
        # A real pause or speaker change starts another utterance even if grouped.
        first = 0
        parts = []
        for i in range(len(words)):
            is_last = i + 1 == len(words)
            pause_break = not is_last and (words[i + 1][2] - words[i][3] > 0.5)
            speaker_break = (
                not is_last
                and words[i][4] is not None
                and words[i + 1][4] is not None
                and words[i][4] != words[i + 1][4]
            )
            if is_last or pause_break or speaker_break:
                part_speaker = _dominant_speaker(words[first:i + 1], text, fallback_speaker)
                parts.append(
                    _make_part(
                        words[first][2],
                        words[i][3],
                        text[words[first][0]:words[i][1]].strip(),
                        part_speaker,
                    )
                )
                first = i + 1
        return [fix_timestamp_anomalies(part) for part in parts]

    parts: list[dict[str, Any]] = []
    first = 0
    for i, (position, end_pos, _, end, speaker) in enumerate(words):
        next_word = words[i + 1] if i + 1 < len(words) else None
        next_position = next_word[0] if next_word is not None else len(text)
        next_is_punct = bool(next_word is not None and not has_spoken_text(text[next_word[0]:next_word[1]]))
        chunk_text = text[words[first][0]:end_pos]
        if not has_spoken_text(chunk_text):
            continue

        whitespace = next_position > end_pos and not text[end_pos:next_position].strip()
        soft_boundary = text[position:end_pos].endswith(("、", ",", "，", ";", "；", "：", ":")) or whitespace
        elapsed = end - words[first][2]
        hard_boundary = end_pos in boundaries
        speaker_change = bool(
            next_word is not None
            and not next_is_punct
            and speaker is not None
            and next_word[4] is not None
            and next_word[4] != speaker
        )
        pause_boundary = bool(
            pause_split_seconds > 0
            and next_word is not None
            and not next_is_punct
            and (next_word[2] - end) >= pause_split_seconds
        )
        over_duration = elapsed >= max_duration
        over_chars = bool(max_chars > 0 and _display_length(chunk_text) >= max_chars)
        soft_split = soft_boundary and (over_duration or over_chars)

        if not (hard_boundary or speaker_change or pause_boundary or soft_split):
            continue
        part_speaker = _dominant_speaker(words[first:i + 1], text, fallback_speaker)
        parts.append(_make_part(words[first][2], end, chunk_text.strip(), part_speaker))
        first = i + 1

    if first < len(words):
        tail = text[words[first][0]:].strip()
        if has_spoken_text(tail) or not parts:
            part_speaker = _dominant_speaker(words[first:], text, fallback_speaker)
            parts.append(_make_part(words[first][2], words[-1][3], tail, part_speaker))
        else:
            parts[-1]["text"] += tail
    return [fix_timestamp_anomalies(part) for part in parts] or [segment]


def join_subtitle_text(left: str, right: str) -> str:
    separator = " " if left and right and left[-1].isascii() and right[0].isascii() else ""
    return left + separator + right


def clean_segments(
    segments: list[dict[str, Any]],
    max_duration: float = 7.0,
    max_gap: float = 0.5,
    *,
    pause_split_seconds: float = DEFAULT_PAUSE_SPLIT_SECONDS,
    max_chars: int = DEFAULT_MAX_SUBTITLE_CHARS,
    single_speaker_display: bool = False,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for original in segments:
        segment = fix_timestamp_anomalies(original)
        if not has_spoken_text(str(segment.get("text", ""))):
            continue
        # Mapping always uses untouched source; normalization happens afterwards.
        for part in split_long_segment(
            segment,
            max_duration,
            pause_split_seconds=pause_split_seconds,
            max_chars=max_chars,
            split_untimed_sentences=single_speaker_display,
        ):
            text = compress_repetitions(str(part["text"]).strip())
            if not has_spoken_text(text):
                continue
            cue: dict[str, Any] = {"start": part["start"], "end": part["end"], "text": text}
            speaker = _clean_speaker(part.get("speaker"))
            if speaker:
                cue["speaker"] = speaker
            vocal = vocalization_key(text)
            previous = result[-1] if result else None
            if (
                previous
                and vocal
                and vocalization_key(previous["text"]) == vocal
                and _speakers_compatible(previous, cue)
                and -0.05 <= cue["start"] - previous["end"] <= max_gap
            ):
                previous["end"] = max(previous["end"], cue["end"])
                continue
            result.append(cue)

    # Combine adjacent same-speaker flashes before translation, retaining all dialogue.
    merged: list[dict[str, Any]] = []
    effective_gap = min(max_gap, 0.25) if single_speaker_display else max_gap
    for cue in result:
        previous = merged[-1] if merged else None
        if previous is None:
            merged.append(cue)
            continue
        gap = cue["start"] - previous["end"]
        prev_duration = previous["end"] - previous["start"]
        curr_duration = cue["end"] - cue["start"]
        can_merge = (
            not vocalization_key(previous["text"])
            and not vocalization_key(cue["text"])
            and _speakers_compatible(previous, cue)
            and 0 <= gap <= effective_gap
            and min(prev_duration, curr_duration) < MIN_CUE_DURATION
            and cue["end"] - previous["start"] <= max_duration
        )
        if can_merge and single_speaker_display:
            # Never merge across completed sentences or snowball into long cues.
            can_merge = (
                not _ends_with_sentence_punctuation(previous["text"])
                and prev_duration < 2.0
                and (max_chars <= 0 or (_display_length(previous["text"]) + _display_length(cue["text"]) <= max_chars))
            )
        elif can_merge:
            can_merge = len(previous["text"]) + len(cue["text"]) <= 60

        if can_merge:
            previous["end"] = cue["end"]
            previous["text"] = join_subtitle_text(previous["text"], cue["text"])
        else:
            merged.append(cue)
    return merged
