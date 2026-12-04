from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .llm import sanitize_diagnostic_data, public_diagnostics, sanitize_url
from .logging_utils import setup_logging
from .model_manager import (
    DEFAULT_PROVIDER,
    PROVIDER_INFO,
    ModelManager,
    infer_provider_from_model_name,
    normalize_provider_name,
    resolve_model_name,
)
from .pipeline import (PipelineError, TaskContext, TranslationChunk, ChunkLine, build_chunk_user_message,
                       build_translation_prompt, check_resume_feasibility, get_translation_provider,
                       load_processed_segments, parse_chunk_output, validate_translation_lines, translation_resume_summary)
from .translation_cache import digest
from .runtime import ScannerService, WorkerService
from .store import Database
from .worker_control import FORCED_CANCEL_STAGES, request_forced_worker_shutdown


class ConfigUpdateRequest(BaseModel):
    file: dict[str, Any] | None = None
    processing: dict[str, Any] | None = None
    whisper: dict[str, Any] | None = None
    translation: dict[str, Any] | None = None
    subtitle: dict[str, Any] | None = None
    mux: dict[str, Any] | None = None
    logging: dict[str, Any] | None = None


class RetryRequest(BaseModel):
    mode: Literal["restart", "resume"] = "restart"


class TaskActionResponse(BaseModel):
    id: int
    status: str
    stage: str
    progress: float
    cancel_requested: bool
    outcome: str
    message: str


class ScanResponse(BaseModel):
    scanned: int
    queued: int
    skipped: int


class TranslationTestRequest(BaseModel):
    enabled: bool = True
    llm_type: str = "openai-compatible"
    api_base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout_seconds: int = Field(default=30, ge=1, le=3600)
    max_output_tokens: int = Field(default=8192, ge=1, le=131072)
    target_language: str = "zh"
    content_type: str = "general"
    custom_prompt: str = ""


class TranslationDiagnosticRequest(BaseModel):
    configuration_fingerprint: str


class SetupCompleteRequest(BaseModel):
    setup_complete: bool = True


def get_proxy_status() -> dict[str, str | None]:
    return {
        "http_proxy": os.environ.get("HTTP_PROXY"),
        "https_proxy": os.environ.get("HTTPS_PROXY"),
        "hf_endpoint": os.environ.get("HF_ENDPOINT"),
    }


def resolve_db_path() -> str:
    return os.environ.get("SUBPIPELINE_DB_PATH", "/config/subpipeline.db")


def resolve_frontend_dist() -> Path:
    return Path(os.environ.get("SUBPIPELINE_FRONTEND_DIST", Path(__file__).resolve().parents[2] / "frontend" / "dist"))


def resolve_models_dir() -> str:
    return os.environ.get("SUBPIPELINE_MODELS_DIR", "/models")


def resolve_browse_roots() -> list[Path]:
    roots = [Path("/data"), Path("/output"), Path("/config")]
    extra = os.environ.get("SUBPIPELINE_BROWSE_ROOTS", "")
    for value in extra.split(","):
        stripped = value.strip()
        if stripped:
            roots.append(Path(stripped))
    resolved: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        candidate = root.expanduser().resolve()
        key = str(candidate).lower()
        if key not in seen:
            seen.add(key)
            resolved.append(candidate)
    return resolved


def is_within_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def resolve_browse_target(raw_path: str | None) -> tuple[Path, list[Path]]:
    roots = resolve_browse_roots()
    requested = roots[0] if not raw_path or not raw_path.strip() else Path(raw_path).expanduser().resolve()
    for root in roots:
        if is_within_root(requested, root):
            return requested, roots
    raise HTTPException(status_code=403, detail="请求路径不在允许浏览的目录范围内")


@asynccontextmanager
async def lifespan(app: FastAPI):
    database = Database(resolve_db_path())
    database.initialize()
    setup_logging(database)
    app.state.database = database
    app.state.model_manager = ModelManager(resolve_models_dir())
    yield
    database.close()


def get_database(app: FastAPI) -> Database:
    return app.state.database


def get_model_manager(app: FastAPI) -> ModelManager:
    return app.state.model_manager


def create_app() -> FastAPI:
    app = FastAPI(title="SubPipeline", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    frontend_dist = resolve_frontend_dist()

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/tasks")
    def list_tasks(
        page: int = Query(1, ge=1),
        page_size: int = Query(20, ge=1, le=100),
        status: str | None = Query(None),
    ) -> dict[str, Any]:
        database = get_database(app)
        result = database.list_tasks(page=page, page_size=page_size, status=status)
        return {
            "items": result.items,
            "page": result.page,
            "page_size": result.page_size,
            "total": result.total,
            "status_counts": result.status_counts,
        }

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: int) -> dict[str, Any]:
        database = get_database(app)
        task = database.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="task not found")
        sanitized = sanitize_diagnostic_data(task)
        return sanitized if isinstance(sanitized, dict) else task

    @app.post("/api/tasks/{task_id}/cancel", response_model=TaskActionResponse)
    def cancel_task(task_id: int, response: Response) -> TaskActionResponse:
        database = get_database(app)
        task, newly_requested = database.request_cancel_with_result(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="task not found")
        if task["status"] in {"done", "failed"}:
            outcome = "not_cancellable"
            message = "任务已完成，无法取消" if task["status"] == "done" else "任务已失败，无法取消"
            response.status_code = status.HTTP_409_CONFLICT
        elif task["status"] == "cancelled":
            outcome = "cancelled"
            message = "任务已取消"
        elif task["status"] == "processing" and bool(task["cancel_requested"]):
            outcome = "cancelling"
            message = "取消请求已接受，等待当前阶段安全停止"
            response.status_code = status.HTTP_202_ACCEPTED
            if newly_requested and str(task["stage"]) in FORCED_CANCEL_STAGES:
                shutdown = request_forced_worker_shutdown(database, task_id)
                database.log(
                    task_id,
                    str(task["stage"]),
                    "WARNING" if shutdown.requested else "INFO",
                    "已请求强制终止 Worker" if shutdown.requested else "未找到可安全终止的 Worker，回退协作取消",
                    {
                        "requested": shutdown.requested,
                        "reason": shutdown.reason,
                        "pid": shutdown.pid,
                    },
                )
        else:
            outcome = "not_cancellable"
            message = "当前任务状态不能取消"
        return TaskActionResponse(
            id=task["id"],
            status=task["status"],
            stage=task["stage"],
            progress=task["progress"],
            cancel_requested=bool(task["cancel_requested"]),
            outcome=outcome,
            message=message,
        )

    @app.post("/api/tasks/{task_id}/retry", response_model=TaskActionResponse)
    def retry_task(task_id: int, request: RetryRequest) -> TaskActionResponse:
        database = get_database(app)
        try:
            task = database.request_retry(task_id, request.mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not task:
            raise HTTPException(status_code=404, detail="task not found or not retryable")
        return TaskActionResponse(
            id=task["id"],
            status=task["status"],
            stage=task["stage"],
            progress=task["progress"],
            cancel_requested=bool(task["cancel_requested"]),
            outcome="retried",
            message="任务已重新进入队列",
        )

    @app.get("/api/tasks/{task_id}/resume-check")
    def get_resume_check(task_id: int) -> dict[str, Any]:
        database = get_database(app)
        task = database.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="task not found")
        return {**check_resume_feasibility(task), **translation_resume_summary(task, database.get_config())}

    @app.get("/api/tasks/{task_id}/logs")
    def get_task_logs(
        task_id: int,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
    ) -> dict[str, Any]:
        database = get_database(app)
        task = database.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="task not found")
        result = database.get_logs(task_id=task_id, page=page, page_size=page_size)
        return {
            "items": result.items,
            "page": result.page,
            "page_size": result.page_size,
            "total": result.total,
        }

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        database = get_database(app)
        return database.get_config()

    @app.put("/api/config")
    def update_config(request: ConfigUpdateRequest) -> dict[str, Any]:
        database = get_database(app)
        payload = request.model_dump(exclude_none=True)
        try:
            return database.update_config(payload)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/browse")
    def browse_directory(path: str | None = Query(None)) -> dict[str, Any]:
        target_path, roots = resolve_browse_target(path)
        if not target_path.exists():
            raise HTTPException(status_code=404, detail="目录不存在")
        if not target_path.is_dir():
            raise HTTPException(status_code=400, detail="请求路径不是目录")
        parent = target_path.parent if any(is_within_root(target_path.parent, root) for root in roots) else None
        dirs = sorted(item.name for item in target_path.iterdir() if item.is_dir())
        return {
            "current": str(target_path),
            "parent": str(parent) if parent is not None else None,
            "dirs": dirs,
        }

    @app.get("/api/system/status")
    def get_system_status() -> dict[str, Any]:
        database = get_database(app)
        model_manager = get_model_manager(app)
        config = database.get_config()
        system_status = database.get_system_status()
        current_provider = normalize_provider_name(
            config["whisper"].get("provider")
            or infer_provider_from_model_name(str(config["whisper"]["model_name"]), DEFAULT_PROVIDER)
        )
        current_model = resolve_model_name(str(config["whisper"]["model_name"]), current_provider)
        return {
            **system_status,
            "asr_ready": model_manager.has_model(current_model, current_provider),
            "current_model": current_model,
            "current_provider": current_provider,
            "proxy": get_proxy_status(),
        }

    @app.post("/api/system/setup-complete")
    def set_setup_complete(request: SetupCompleteRequest) -> dict[str, Any]:
        database = get_database(app)
        updated = database.set_setup_complete(request.setup_complete)
        config = database.get_config()
        model_manager = get_model_manager(app)
        current_provider = normalize_provider_name(
            config["whisper"].get("provider")
            or infer_provider_from_model_name(str(config["whisper"]["model_name"]), DEFAULT_PROVIDER)
        )
        current_model = resolve_model_name(str(config["whisper"]["model_name"]), current_provider)
        return {
            **updated,
            "asr_ready": model_manager.has_model(current_model, current_provider),
            "current_model": current_model,
            "current_provider": current_provider,
            "proxy": get_proxy_status(),
        }

    @app.post("/api/translation/test")
    def test_translation(request: TranslationTestRequest) -> dict[str, Any]:
        if not request.enabled:
            return {"success": True, "message": "翻译已禁用，跳过连接测试"}
        try:
            provider = get_translation_provider(
                {
                    "translation": {
                        "enabled": True,
                        "llm_type": request.llm_type,
                        "api_base_url": request.api_base_url,
                        "api_key": request.api_key,
                        "model": request.model,
                        "timeout_seconds": request.timeout_seconds,
                        "max_output_tokens": request.max_output_tokens,
                        "content_type": request.content_type,
                        "custom_prompt": request.custom_prompt,
                    }
                }
            )
            chunk = TranslationChunk(0, [], [ChunkLine(0, "connection check")], [], False)
            content = provider._request_translation(
                build_translation_prompt(request.target_language, request.content_type, request.custom_prompt),
                build_chunk_user_message(chunk), target_language=request.target_language, chunk=chunk,
            )
            parsed = parse_chunk_output(content, [0], ["connection check"])
            validate_translation_lines([{"text": "connection check"}], parsed, request.target_language)
        except Exception as exc:
            return {"success": False, "message": str(sanitize_diagnostic_data(str(exc))),
                    "details": public_diagnostics(getattr(exc, "details", {}))}
        return {"success": True, "message": "翻译服务连接成功（仅验证本次短文本请求）",
                "details": public_diagnostics(getattr(provider.client, "last_diagnostics", {}))}

    def diagnostic_context(task_id: int) -> tuple[dict[str, Any], TranslationChunk, str, str]:
        database = get_database(app)
        task = database.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="task not found")
        if task["status"] in {"processing", "pending"}:
            raise HTTPException(status_code=409, detail="请等待任务停止后再诊断失败批次")
        config = database.get_config()
        if not config["translation"]["enabled"]:
            raise HTTPException(status_code=400, detail="请先启用翻译")
        snapshot = task.get("config_snapshot") or config
        context = TaskContext(task_id, task["file_path"], snapshot,
                              Path(snapshot["processing"]["work_dir"]) / str(task_id))
        try:
            segments = load_processed_segments(context)
        except (OSError, ValueError, TypeError, PipelineError) as exc:
            raise HTTPException(status_code=400, detail="缺少可诊断的字幕中间文件") from exc
        logs = database.get_logs(task_id, page=1, page_size=200).items
        failure = next((item["details"] for item in logs if isinstance(item.get("details"), dict)
                        and item["details"].get("error_code") and "chunk_start_index" in item["details"]), None)
        if not failure:
            raise HTTPException(status_code=404, detail="未找到包含字幕编号的失败记录")
        start, end = failure["chunk_start_index"], failure.get("chunk_end_index", failure["chunk_start_index"])
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end < len(segments):
            raise HTTPException(status_code=400, detail="失败批次编号与当前字幕文件不匹配")
        languages = config["translation"]["target_languages"]
        target = str(failure.get("target_language") or (languages[0] if languages else ""))
        if not target:
            raise HTTPException(status_code=400, detail="请先设置目标语言")
        chunk = TranslationChunk(start,
            [ChunkLine(i, str(segments[i]["text"])) for i in range(max(0, start - 5), start)],
            [ChunkLine(i, str(segments[i]["text"])) for i in range(start, end + 1)],
            [ChunkLine(i, str(segments[i]["text"])) for i in range(end + 1, min(len(segments), end + 6))], True)
        fingerprint = digest({"task_id": task_id, "config": config["translation"], "source": [s["text"] for s in segments],
                              "range": [start, end], "target": target})
        return config, chunk, target, fingerprint

    @app.get("/api/tasks/{task_id}/translation-diagnostic")
    def translation_diagnostic_plan(task_id: int) -> dict[str, Any]:
        config, chunk, target, fingerprint = diagnostic_context(task_id)
        translation = config["translation"]
        return {"configuration_fingerprint": fingerprint, "model": translation["model"],
                "provider": translation["llm_type"], "endpoint": sanitize_url(translation["api_base_url"]),
                "target_language": target, "start_index": chunk.main_segments[0].index,
                "end_index": chunk.main_segments[-1].index, "requests": 1}

    @app.post("/api/tasks/{task_id}/translation-diagnostic")
    def run_translation_diagnostic(task_id: int, request: TranslationDiagnosticRequest) -> dict[str, Any]:
        config, chunk, target, fingerprint = diagnostic_context(task_id)
        if fingerprint != request.configuration_fingerprint:
            raise HTTPException(status_code=409, detail="配置或字幕已变化，请重新预览诊断请求")
        translation = config["translation"]
        try:
            provider = get_translation_provider(config)
            content = provider._request_translation(
                build_translation_prompt(target, translation.get("content_type", "general"), translation.get("custom_prompt", "")),
                build_chunk_user_message(chunk), target_language=target, chunk=chunk,
            )
            parsed = parse_chunk_output(content, [line.index for line in chunk.main_segments], [line.text for line in chunk.main_segments])
            validate_translation_lines([{"text": line.text} for line in chunk.main_segments], parsed, target)
        except Exception as exc:
            return {"success": False, "message": str(sanitize_diagnostic_data(str(exc))),
                    "details": public_diagnostics(getattr(exc, "details", {}))}
        return {"success": True, "message": "本次失败批次诊断通过（未修改任务或译文缓存）",
                "details": public_diagnostics(getattr(provider.client, "last_diagnostics", {}))}

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        database = get_database(app)
        model_manager = get_model_manager(app)
        config = database.get_config()
        current_provider = normalize_provider_name(
            config["whisper"].get("provider")
            or infer_provider_from_model_name(str(config["whisper"]["model_name"]), DEFAULT_PROVIDER)
        )
        current_model = resolve_model_name(str(config["whisper"]["model_name"]), current_provider)
        return {
            "items": model_manager.list_models(current_model),
            "current_model": current_model,
            "current_provider": current_provider,
            "providers": PROVIDER_INFO,
        }

    @app.post("/api/models/{name}/download", status_code=202)
    def download_model(name: str) -> dict[str, str]:
        model_manager = get_model_manager(app)
        try:
            model_manager.start_download(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"message": f"模型 {name} 下载已启动"}

    @app.delete("/api/models/{name}")
    def delete_model(name: str) -> dict[str, str]:
        database = get_database(app)
        model_manager = get_model_manager(app)
        config = database.get_config()
        current_provider = normalize_provider_name(
            config["whisper"].get("provider")
            or infer_provider_from_model_name(str(config["whisper"]["model_name"]), DEFAULT_PROVIDER)
        )
        current_model = resolve_model_name(str(config["whisper"]["model_name"]), current_provider)
        try:
            model_manager.delete_model(name, current_model)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"message": f"模型 {name} 已删除"}

    @app.post("/api/models/{name}/activate")
    def activate_model(name: str) -> dict[str, Any]:
        database = get_database(app)
        model_manager = get_model_manager(app)
        provider = infer_provider_from_model_name(name, DEFAULT_PROVIDER)
        canonical_name = resolve_model_name(name, provider)
        if not model_manager.has_model(canonical_name, provider):
            raise HTTPException(status_code=400, detail="模型尚未安装，无法切换")
        try:
            updated = database.update_config({"whisper": {"model_name": canonical_name, "provider": provider}})
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "message": f"当前模型已切换为 {canonical_name}",
            "config": updated,
        }

    @app.post("/api/admin/scans/run", response_model=ScanResponse)
    def run_scan_once() -> ScanResponse:
        database = get_database(app)
        result = ScannerService(database).scan_once()
        return ScanResponse(scanned=result.scanned, queued=result.queued, skipped=result.skipped)

    @app.post("/api/admin/work/run-next")
    def run_next_task() -> dict[str, bool]:
        database = get_database(app)
        processed = WorkerService(database).process_next_task()
        return {"processed": processed}

    if frontend_dist.exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        def spa_fallback(full_path: str):
            candidate = frontend_dist / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(candidate)
            index_path = frontend_dist / "index.html"
            if index_path.exists():
                return FileResponse(index_path)
            raise HTTPException(status_code=404, detail="frontend not built")

    return app


app = create_app()
