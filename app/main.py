from __future__ import annotations

import hmac
import uuid
from typing import Annotated, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agents.pipeline import (
    check_user_quotas,
    create_initial_state,
    execute_pipeline,
    get_pipeline_status_view,
    is_job_owned_by,
    register_job,
)
from app.config import settings
from app.services.storage import (
    MAX_PROJECT_UPLOAD_BYTES,
    StorageError,
    cleanup_expired_projects,
    resolve_output_file,
    save_uploaded_files,
)

app = FastAPI(title="Aaa Agents Pipeline", version="2.0.0")


class ResumeRequest(BaseModel):
    answer: str = Field(..., min_length=1, max_length=5000)


def require_user(x_api_key: Annotated[Optional[str], Header()] = None) -> str:
    if settings.AUTH_DISABLED:
        return "anonymous"
    valid_keys = [k.strip() for k in settings.API_KEYS.split(",") if k.strip()]
    if not x_api_key or not any(hmac.compare_digest(x_api_key, k) for k in valid_keys):
        raise HTTPException(status_code=401, detail="Неверный или отсутствующий X-API-Key.")
    return x_api_key[:12]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/pipeline/start")
async def start_pipeline(
    background_tasks: BackgroundTasks,
    task: Annotated[str, Form()] = "",
    files: Annotated[Optional[list[UploadFile]], File()] = None,
    owner: str = Depends(require_user),
) -> dict[str, str]:
    clean_task = task.strip()
    valid_files = [f for f in (files or []) if f.filename and f.filename.strip()]
    if not clean_task and not valid_files:
        raise HTTPException(status_code=400, detail="Передайте текст задачи или хотя бы один файл.")

    cleanup_expired_projects()
    try:
        check_user_quotas(owner)
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    raw_files: list[tuple[str, bytes]] = []
    total_bytes = 0
    for f in valid_files:
        chunks: list[bytes] = []
        while chunk := await f.read(65536):
            total_bytes += len(chunk)
            if total_bytes > MAX_PROJECT_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Превышен суммарный лимит загрузки ({MAX_PROJECT_UPLOAD_BYTES // (1024 * 1024)} МБ).",
                )
            chunks.append(chunk)
        raw_files.append((f.filename or "file", b"".join(chunks)))

    project_id = uuid.uuid4().hex
    try:
        file_metas = save_uploaded_files(project_id, raw_files)
    except StorageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    register_job(project_id, owner)
    initial_state = create_initial_state(project_id, raw_input=clean_task, input_files=file_metas)
    background_tasks.add_task(execute_pipeline, project_id, initial_state=initial_state)

    return {"project_id": project_id, "status": "queued"}


@app.post("/api/v1/pipeline/{project_id}/resume")
async def resume_pipeline(
    project_id: str,
    body: ResumeRequest,
    background_tasks: BackgroundTasks,
    owner: str = Depends(require_user),
) -> dict[str, str]:
    if not is_job_owned_by(project_id, owner):
        raise HTTPException(status_code=403, detail="Нет доступа к указанному проекту.")

    status_view = await get_pipeline_status_view(project_id)
    if status_view is None:
        raise HTTPException(status_code=404, detail="Проект не найден.")
    if status_view["pipeline_status"] != "WAITING_USER":
        raise HTTPException(status_code=409, detail="Проект не ожидает ответа пользователя.")

    background_tasks.add_task(execute_pipeline, project_id, resume_clarification=body.answer)
    return {"project_id": project_id, "status": "resumed"}


@app.get("/api/v1/pipeline/status/{project_id}")
async def pipeline_status(
    project_id: str,
    owner: str = Depends(require_user),
) -> dict[str, object]:
    if not is_job_owned_by(project_id, owner):
        raise HTTPException(status_code=403, detail="Нет доступа к указанному проекту.")

    status_view = await get_pipeline_status_view(project_id)
    if status_view is None:
        raise HTTPException(status_code=404, detail="Проект не найден.")
    return status_view


@app.get("/api/v1/pipeline/file/{project_id}/{filename}")
async def download_file(
    project_id: str,
    filename: str,
    owner: str = Depends(require_user),
) -> FileResponse:
    if not is_job_owned_by(project_id, owner):
        raise HTTPException(status_code=403, detail="Нет доступа к указанному проекту.")

    try:
        file_path = resolve_output_file(project_id, filename)
    except (StorageError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return FileResponse(path=str(file_path), filename=file_path.name)
