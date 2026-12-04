from __future__ import annotations

from pathlib import Path
import logging
from typing import Any

from .exceptions import PipelineError
from .helpers import filter_supported_kwargs, get_models_root

logger = logging.getLogger(__name__)

_WHISPERX_COMPUTE_TYPE_ALIASES = {
    "fp16": "float16",
    "half": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp32": "float32",
    "float32": "float32",
    "int8": "int8",
    "int8_float32": "int8_float32",
    "int8-float32": "int8_float32",
    "int8_fp32": "int8_float32",
    "int8-fp32": "int8_float32",
    "int8_float16": "int8_float16",
    "int8-float16": "int8_float16",
    "int8_fp16": "int8_float16",
    "int8-fp16": "int8_float16",
    "int8_bfloat16": "int8_bfloat16",
    "int8-bfloat16": "int8_bfloat16",
    "int8_bf16": "int8_bfloat16",
    "int8-bf16": "int8_bfloat16",
    "int16": "int16",
    "auto": "auto",
    "default": "default",
}


def _resolve_whisperx_compute_type(value: Any) -> str | None:
    requested = str(value or "auto").strip().lower()
    if not requested or requested == "auto":
        return None
    compute_type = _WHISPERX_COMPUTE_TYPE_ALIASES.get(requested)
    if compute_type is None:
        raise PipelineError(
            "whisperx compute_type 不支持: "
            f"{value!r}，可用 auto/default/float32/float16/bfloat16/int8/int8_float16/int8_float32/int8_bfloat16/int16"
        )
    return compute_type


def _freeze_options(options: dict[str, Any] | None) -> tuple[tuple[str, Any], ...] | None:
    if not options:
        return None
    return tuple(sorted(options.items()))


def _resolve_diarization_model_reference(model_name: str) -> tuple[str, bool]:
    """Return ``(model_reference, is_local_path)`` for a pyannote diarization model."""
    candidate = str(model_name or "pyannote/speaker-diarization-community-1").strip() or "pyannote/speaker-diarization-community-1"
    direct_path = Path(candidate)
    if direct_path.exists():
        return str(direct_path), True
    models_root = get_models_root()
    for relative in (candidate, candidate.replace("/", "-")):
        local_dir = models_root / relative
        if local_dir.exists() and any(local_dir.iterdir()):
            return str(local_dir), True
    return candidate, False


class WhisperModelCache:
    def __init__(self) -> None:
        self._model: Any | None = None
        self._model_name: str | None = None
        self._model_device: str | None = None
        self._model_language: str | None = None
        self._model_compute_type: str | None = None
        self._model_vad_options: tuple[tuple[str, Any], ...] | None = None
        self._model_asr_options: tuple[tuple[str, Any], ...] | None = None
        self._align_model: Any | None = None
        self._align_metadata: Any | None = None
        self._align_language: str | None = None
        self._align_device: str | None = None
        self._diarize_model: Any | None = None
        self._diarize_model_ref: str | None = None
        self._diarize_device: str | None = None
        self._diarize_token_fingerprint: str | None = None

    def get_model(
        self,
        name: str,
        device: str,
        language: str | None = None,
        compute_type: Any = "auto",
        vad_options: dict[str, Any] | None = None,
        asr_options: dict[str, Any] | None = None,
    ) -> Any:
        resolved_compute_type = _resolve_whisperx_compute_type(compute_type)
        frozen_vad = _freeze_options(vad_options)
        frozen_asr = _freeze_options(asr_options)
        if (
            self._model is not None
            and self._model_name == name
            and self._model_device == device
            and self._model_language == language
            and self._model_compute_type == resolved_compute_type
            and self._model_vad_options == frozen_vad
            and self._model_asr_options == frozen_asr
        ):
            return self._model
        try:
            import whisperx  # type: ignore
        except ImportError as exc:
            raise PipelineError("whisperx 未安装，无法执行真实识别") from exc
        models_root = get_models_root()
        local_model_dir = models_root / name
        model_reference = str(local_model_dir) if local_model_dir.exists() else name
        kwargs: dict[str, Any] = {"download_root": str(models_root)}
        if language is not None:
            kwargs["language"] = language
        if resolved_compute_type is not None:
            kwargs["compute_type"] = resolved_compute_type
        if vad_options:
            kwargs["vad_options"] = dict(vad_options)
        if asr_options:
            kwargs["asr_options"] = dict(asr_options)
        supported_kwargs = filter_supported_kwargs(whisperx.load_model, kwargs)
        logger.info(
            "加载 WhisperX 模型: %s, device=%s, compute_type=%s, vad_options=%s, asr_options=%s",
            model_reference,
            device,
            resolved_compute_type or "auto",
            supported_kwargs.get("vad_options"),
            supported_kwargs.get("asr_options"),
        )
        self._model = whisperx.load_model(model_reference, device, **supported_kwargs)
        self._model_name = name
        self._model_device = device
        self._model_language = language
        self._model_compute_type = resolved_compute_type
        self._model_vad_options = frozen_vad
        self._model_asr_options = frozen_asr
        logger.info("WhisperX 模型加载完成: %s", model_reference)
        return self._model

    def get_align_model(self, language: str, device: str) -> tuple[Any, Any]:
        if (
            self._align_model is not None
            and self._align_language == language
            and self._align_device == device
        ):
            return self._align_model, self._align_metadata
        try:
            import whisperx  # type: ignore
        except ImportError as exc:
            raise PipelineError("whisperx 未安装，无法执行真实识别") from exc
        self._align_model, self._align_metadata = whisperx.load_align_model(
            language_code=language,
            device=device,
        )
        self._align_language = language
        self._align_device = device
        return self._align_model, self._align_metadata

    def get_diarize_model(self, model_name: str, device: str, hf_token: str | None = None) -> Any:
        import hashlib

        model_reference, is_local = _resolve_diarization_model_reference(model_name)
        token = (hf_token or "").strip() or None
        token_fp = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12] if token else ""
        if (
            self._diarize_model is not None
            and self._diarize_model_ref == model_reference
            and self._diarize_device == device
            and self._diarize_token_fingerprint == token_fp
        ):
            return self._diarize_model

        diarization_cls = None
        try:
            from whisperx.diarize import DiarizationPipeline as _DiarizationPipeline  # type: ignore

            diarization_cls = _DiarizationPipeline
        except ImportError:
            try:
                import whisperx  # type: ignore

                diarization_cls = getattr(whisperx, "DiarizationPipeline", None)
            except ImportError as exc:
                raise PipelineError("whisperx 未安装，无法执行说话人分离") from exc

        if diarization_cls is None:
            raise PipelineError("当前 whisperx 版本缺少 DiarizationPipeline，无法执行说话人分离")

        cache_dir = get_models_root() / "hf_cache"
        raw_kwargs: dict[str, Any] = {
            "model_name": model_reference,
            "device": device,
            "cache_dir": str(cache_dir),
        }
        if not is_local and token is not None:
            raw_kwargs["use_auth_token"] = token
            raw_kwargs["token"] = token
        supported = filter_supported_kwargs(diarization_cls.__init__, raw_kwargs)
        if "token" in supported and "use_auth_token" in supported:
            supported.pop("use_auth_token", None)

        logger.info(
            "加载说话人分离模型: %s (local=%s), device=%s",
            model_reference,
            is_local,
            device,
        )
        self._diarize_model = diarization_cls(**supported)
        self._diarize_model_ref = model_reference
        self._diarize_device = device
        self._diarize_token_fingerprint = token_fp
        logger.info("说话人分离模型加载完成: %s", model_reference)
        return self._diarize_model

    def release_gpu_models(self, *, keep: str = "none") -> None:
        """Release cached GPU models between heavy stages to avoid VRAM thrashing on 8–12 GB GPUs."""
        import gc

        released: list[str] = []
        if keep != "asr" and self._model is not None and self._model_device == "cuda":
            self._model = None
            self._model_name = None
            self._model_device = None
            self._model_language = None
            self._model_compute_type = None
            self._model_vad_options = None
            self._model_asr_options = None
            released.append("asr")
        if keep != "align" and self._align_model is not None and self._align_device == "cuda":
            self._align_model = None
            self._align_metadata = None
            self._align_language = None
            self._align_device = None
            released.append("align")
        if keep != "diarize" and self._diarize_model is not None and self._diarize_device == "cuda":
            self._diarize_model = None
            self._diarize_model_ref = None
            self._diarize_device = None
            self._diarize_token_fingerprint = None
            released.append("diarize")
        if not released:
            return
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("已释放 GPU 缓存模型以腾出显存: %s", ", ".join(released))
