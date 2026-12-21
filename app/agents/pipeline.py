from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.agent1_ingest.logic import run_agent_1
from app.agents.agent2_plan.logic import run_agent_2
from app.agents.agent3_compute.logic import run_agent_3
from app.agents.agent4_generate.logic import run_agent_4
from app.agents.agent5_qa.logic import run_agent_5
from app.config import settings
from app.core.state import InputFileMeta, ProjectState
from app.services.storage import list_output_filenames

try:
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
except ImportError:
    AsyncSqliteSaver = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

_job_meta: dict[str, dict[str, Any]] = {}
_start_history: dict[str, list[float]] = {}
_memory_checkpointer = MemorySaver()


def _route_after_a1(state: ProjectState) -> str:
    if state.status == "PLAN":
        return "agent_2"
    return END


def _route_after_a2(state: ProjectState) -> str:
    return END if state.status == "FAIL" else "agent_3"


def _route_after_a3(state: ProjectState) -> str:
    return END if state.status == "FAIL" else "agent_4"


def _route_after_a4(state: ProjectState) -> str:
    return END if state.status == "FAIL" else "agent_5"


def _route_after_a5(state: ProjectState) -> str:
    return "agent_3" if state.status == "RETRY" else END


def build_graph(checkpointer: Any = None) -> Any:
    """Собирает и компилирует граф выполнения 5 агентов."""
    workflow = StateGraph(ProjectState)

    workflow.add_node("agent_1", run_agent_1)
    workflow.add_node("agent_2", run_agent_2)
    workflow.add_node("agent_3", run_agent_3)
    workflow.add_node("agent_4", run_agent_4)
    workflow.add_node("agent_5", run_agent_5)

    workflow.add_edge(START, "agent_1")
    workflow.add_conditional_edges(
        "agent_1",
        _route_after_a1,
        {"agent_2": "agent_2", END: END},
    )
    workflow.add_conditional_edges(
        "agent_2",
        _route_after_a2,
        {"agent_3": "agent_3", END: END},
    )
    workflow.add_conditional_edges(
        "agent_3",
        _route_after_a3,
        {"agent_4": "agent_4", END: END},
    )
    workflow.add_conditional_edges(
        "agent_4",
        _route_after_a4,
        {"agent_5": "agent_5", END: END},
    )
    workflow.add_conditional_edges(
        "agent_5",
        _route_after_a5,
        {"agent_3": "agent_3", END: END},
    )

    return workflow.compile(checkpointer=checkpointer or _memory_checkpointer)


@asynccontextmanager
async def open_pipeline_graph() -> AsyncIterator[Any]:
    """Открывает чекпоинтер (SQLite или Memory) и отдаёт скомпилированный граф."""
    if AsyncSqliteSaver is None:
        yield build_graph(checkpointer=_memory_checkpointer)
        return

    output_dir = Path(settings.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = str((output_dir / "checkpoints.db").resolve())
    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
        yield build_graph(checkpointer=checkpointer)


def check_user_quotas(owner_id: str) -> None:
    """Проверяет лимит активных задач и частоту запусков для пользователя."""
    now = time.time()
    recent = [ts for ts in _start_history.get(owner_id, []) if now - ts < 60.0]
    if len(recent) >= settings.START_RATE_LIMIT_PER_MINUTE:
        raise RuntimeError("Превышен лимит запусков в минуту. Повторите позже.")
    _start_history[owner_id] = recent

    active_total = sum(1 for m in _job_meta.values() if m.get("active"))
    if active_total >= settings.MAX_ACTIVE_JOBS_TOTAL:
        raise RuntimeError("Сервер перегружен: достигнут общий лимит активных задач.")

    max_per_user = getattr(
        settings,
        "MAX_ACTIVE_JOBS_PER_USER",
        getattr(settings, "MAX_ACTIVE_JOBS_PER_KEY", 2),
    )
    active_user = sum(
        1 for m in _job_meta.values() if m.get("active") and m.get("owner") == owner_id
    )
    if active_user >= max_per_user:
        raise RuntimeError("Достигнут лимит одновременных задач для вашего ключа.")


def register_job(project_id: str, owner_id: str) -> None:
    """Регистрирует метаданные запуска и фиксирует метку времени для rate-limit."""
    now = time.time()
    _start_history.setdefault(owner_id, []).append(now)
    _job_meta[project_id] = {
        "owner": owner_id,
        "created_at": now,
        "active": True,
        "runtime_status": "queued",
        "error": None,
    }


def is_job_owned_by(project_id: str, owner_id: str) -> bool:
    """Проверяет принадлежность задачи пользователю (если задача в памяти)."""
    meta = _job_meta.get(project_id)
    if meta is None:
        return True
    return meta.get("owner") == owner_id


async def execute_pipeline(
    project_id: str,
    initial_state: Optional[ProjectState] = None,
    resume_clarification: Optional[str] = None,
) -> None:
    """Фоновый запуск или продолжение графа под общим таймаутом JOB_TIMEOUT_SECONDS."""
    meta = _job_meta.setdefault(
        project_id,
        {"owner": "unknown", "created_at": time.time(), "active": True},
    )
    meta["active"] = True
    meta["runtime_status"] = "running"
    meta["error"] = None

    config = {"configurable": {"thread_id": project_id}}

    try:
        async with open_pipeline_graph() as graph:
            if resume_clarification is not None:
                snapshot = await graph.aget_state(config)
                if not snapshot or not snapshot.values:
                    raise ValueError(f"Состояние проекта {project_id} не найдено для продолжения.")
                current = ProjectState.model_validate(snapshot.values)
                if current.status != "WAITING_USER":
                    raise ValueError(
                        f"Проект {project_id} не ожидает ответа (текущий статус: {current.status})."
                    )
                updated_clarifications = [*current.user_clarifications, resume_clarification.strip()]
                await graph.aupdate_state(
                    config,
                    {
                        "user_clarifications": updated_clarifications,
                        "clarification_question": None,
                        "status": "START",
                        "error": None,
                    },
                    as_node="__start__",
                )
                graph_input: Any = None
            else:
                if initial_state is None:
                    raise ValueError("Не передано начальное состояние ProjectState.")
                graph_input = initial_state

            final_values = await asyncio.wait_for(
                graph.ainvoke(graph_input, config=config),
                timeout=settings.JOB_TIMEOUT_SECONDS,
            )
            final_state = ProjectState.model_validate(final_values)

            if final_state.status == "WAITING_USER":
                meta["runtime_status"] = "waiting_user"
            elif final_state.status == "FAIL":
                meta["runtime_status"] = "failed"
                meta["error"] = final_state.error
            else:
                meta["runtime_status"] = "completed"

    except asyncio.TimeoutError:
        logger.error("Таймаут выполнения конвейера для проекта %s", project_id)
        meta["runtime_status"] = "failed"
        meta["error"] = f"Превышен лимит времени выполнения ({settings.JOB_TIMEOUT_SECONDS} сек)."
    except Exception as exc:
        logger.exception("Критическая ошибка конвейера для проекта %s", project_id)
        meta["runtime_status"] = "failed"
        meta["error"] = str(exc)
    finally:
        meta["active"] = False


async def get_pipeline_status_view(project_id: str) -> Optional[dict[str, Any]]:
    """Читает актуальный снимок ProjectState из чекпоинтера и формирует публичный ответ."""
    meta = _job_meta.get(project_id)
    config = {"configurable": {"thread_id": project_id}}

    state: Optional[ProjectState] = None
    async with open_pipeline_graph() as graph:
        snapshot = await graph.aget_state(config)
        if snapshot and snapshot.values:
            state = ProjectState.model_validate(snapshot.values)

    if state is None and meta is None:
        return None

    pipeline_status = state.status if state else "START"
    runtime_status = meta.get("runtime_status", "unknown") if meta else "persisted"
    if state is not None and not (meta and meta.get("active")):
        if state.status == "WAITING_USER":
            runtime_status = "waiting_user"
        elif state.status == "FAIL":
            runtime_status = "failed"
        elif state.status == "PASS":
            runtime_status = "completed"

    files = list_output_filenames(project_id)
    download_urls = [f"/api/v1/pipeline/file/{project_id}/{name}" for name in files]

    return {
        "project_id": project_id,
        "runtime_status": runtime_status,
        "pipeline_status": pipeline_status,
        "loop_count": state.loop_count if state else 0,
        "clarification_question": state.clarification_question if state else None,
        "error": (state.error if state and state.error else (meta.get("error") if meta else None)),
        "files": files,
        "download_urls": download_urls,
        "qa_report": state.qa_report if state else None,
    }


def create_initial_state(
    project_id: str,
    raw_input: str = "",
    input_files: Optional[list[InputFileMeta]] = None,
) -> ProjectState:
    """Фабрика начального состояния задачи."""
    return ProjectState(
        project_id=project_id,
        status="START",
        raw_input=raw_input,
        input_files=input_files or [],
    )
