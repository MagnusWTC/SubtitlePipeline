from __future__ import annotations

from pathlib import Path
from typing import Any

from ...model_manager import resolve_model_name
from ..base import ASRProvider
from ..cache import WhisperModelCache
from ..exceptions import PipelineError
from ..helpers import filter_supported_kwargs, normalize_asr_segments


class WhisperXProvider(ASRProvider):
    def __init__(self, config: dict[str, Any], model_cache: WhisperModelCache | None = None) -> None:
        super().__init__(config, "whisperx")
        self.model_cache = model_cache or WhisperModelCache()
        self.align_extend = int(self.advanced.get("whisperx_align_extend", 2))
        self.compute_type = self.advanced.get("whisperx_compute_type", "auto")
        self.chunk_size = max(1, min(30, int(self.advanced.get("whisperx_chunk_size", 10))))
        self.batch_size = max(1, int(self.advanced.get("whisperx_batch_size", 16)))
        raw_no_speech = self.advanced.get("whisperx_no_speech_threshold", 0.6)
        self.no_speech_threshold = max(0.0, min(1.0, float(raw_no_speech))) if raw_no_speech is not None else 0.6
        self.initial_prompt = str(self.advanced.get("whisperx_initial_prompt", "") or "").strip()

    def supports_model(self, model_name: str) -> bool:
        return resolve_model_name(model_name, "whisperx").startswith("whisperx-")

    def transcribe(self, audio_path: Path, language: str | None) -> dict[str, Any]:
        try:
            import whisperx  # type: ignore
        except ImportError as exc:
            raise PipelineError("whisperx 未安装，无法执行真实识别") from exc
        vad_onset = max(0.05, min(0.95, float(self.vad_threshold)))
        vad_offset = round(max(0.05, min(vad_onset - 0.137, vad_onset)), 3)
        vad_options = {"vad_onset": vad_onset, "vad_offset": vad_offset} if self.vad_filter else None
        asr_options: dict[str, Any] = {}
        if self.beam_size > 0:
            asr_options["beam_size"] = self.beam_size
        if self.no_speech_threshold is not None:
            asr_options["no_speech_threshold"] = self.no_speech_threshold
        if self.initial_prompt:
            asr_options["initial_prompt"] = self.initial_prompt
        model = self.model_cache.get_model(
            self.model_name,
            self.device,
            language,
            self.compute_type,
            vad_options=vad_options,
            asr_options=asr_options or None,
        )
        transcribe_kwargs = filter_supported_kwargs(
            model.transcribe,
            {
                "chunk_size": self.chunk_size,
                "batch_size": self.batch_size,
            },
        )
        result = model.transcribe(str(audio_path), **transcribe_kwargs)
        return {
            "segments": normalize_asr_segments(result.get("segments", [])),
            "language": str(result.get("language", language or "auto")),
        }
