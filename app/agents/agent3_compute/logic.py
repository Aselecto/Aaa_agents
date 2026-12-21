from __future__ import annotations

import json
import logging
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from app.agents.agent3_compute.prompts import AGENT3_PLAN_SYSTEM_PROMPT
from app.core.state import PassportSchema, ProjectState
from app.services.compute_tools import (
    ComputeToolError,
    calculate_template_operation,
    load_sql_dataframe,
    run_sandboxed_python,
    save_computed_artifact,
)
from app.services.ingest.docs_and_code import search_project_index
from app.services.llm import ask_structured
from app.services.untrusted import UNTRUSTED_RULE, wrap_untrusted

logger = logging.getLogger(__name__)

STATUS_COMPUTE = "COMPUTE"
STATUS_RETRY = "RETRY"
STATUS_GENERATE = "GENERATE"
STATUS_FAIL = "FAIL"
MAX_TASK_ATTEMPTS = 2


class TaskExecutionSpec(BaseModel):
    """Инструкция от LLM для детерминированного выполнения одного ComputeTask."""

    mode: Literal["sql_template", "python_sandbox", "text_extraction"] = Field(
        description="Режим выполнения: sql_template, python_sandbox или text_extraction"
    )
    operation: Literal["share_percent", "growth_percent", "mean", "sum", "raw"] = Field(
        default="raw",
        description="Типовая операция для режимов sql_template и text_extraction",
    )
    sql_query: str = Field(
        default="",
        description="Безопасный SELECT-запрос (для режима sql_template, возвращает 2 колонки: метка и число)",
    )
    python_code: str = Field(
        default="",
        description="Python-код для песочницы (для режима python_sandbox, пишет результат в словарь result)",
    )
    labels: list[str] = Field(
        default_factory=list,
        description="Извлечённые текстовые метки (только для режима text_extraction)",
    )
    values: list[float] = Field(
        default_factory=list,
        description="Извлечённые числовые значения (только для режима text_extraction)",
    )
    chart_type: Literal["bar", "pie", "line"] = Field(
        default="bar",
        description="Тип графика, если в outputs задания есть артефакт kind='chart'",
    )
    x_label: str = Field(default="", description="Подпись оси X для графика")
    y_label: str = Field(default="", description="Подпись оси Y для графика")


def _extract_compute_tasks(task_specifications: dict[str, Any]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for deliverable in task_specifications.get("deliverables", []):
        for task in deliverable.get("compute_tasks", []):
            tasks.append(task)
    return tasks


def _extract_qa_errors(qa_report: Optional[dict[str, Any]]) -> list[str]:
    if not qa_report:
        return []
    errors = qa_report.get("errors")
    return [str(e) for e in errors] if isinstance(errors, list) else []


def _execute_spec(
    project_id: str,
    task: dict[str, Any],
    spec: TaskExecutionSpec,
    sqlite_db_path: Optional[str],
) -> list[dict[str, Any]]:
    """Детерминированно исполняет спецификацию LLM и сохраняет все выходные артефакты задания."""
    columns: list[str] = []
    rows: list[list[Any]] = []
    metrics: dict[str, Any] = {}

    if spec.mode == "sql_template":
        if not sqlite_db_path:
            raise ComputeToolError("Режим sql_template недоступен: в проекте нет SQLite-базы.")
        df = load_sql_dataframe(sqlite_db_path, spec.sql_query)
        if df.empty or len(df.columns) < 2:
            raise ComputeToolError("SQL-запрос вернул пустой результат или меньше 2 колонок.")
        sub_df = df.iloc[:, :2].dropna(subset=[df.columns[0], df.columns[1]])
        if sub_df.empty:
            raise ComputeToolError("SQL-запрос не вернул ни одной строки без пустых значений (NULL).")
        labels = [str(v) for v in sub_df.iloc[:, 0].tolist()]
        try:
            values = [float(v) for v in sub_df.iloc[:, 1].tolist()]
        except (ValueError, TypeError) as exc:
            raise ComputeToolError(f"Вторая колонка SQL-выборки содержит нечисловые значения: {exc}") from exc
        columns, rows, metrics = calculate_template_operation(spec.operation, labels, values)

    elif spec.mode == "python_sandbox":
        if not spec.python_code.strip():
            raise ComputeToolError("Пустой python_code для режима python_sandbox.")
        res = run_sandboxed_python(spec.python_code, sqlite_db_path=sqlite_db_path)
        columns = [str(c) for c in res.get("columns", [])]
        raw_rows = res.get("rows", [])
        rows = [list(r) for r in raw_rows] if isinstance(raw_rows, list) else []
        raw_metrics = res.get("metrics", {})
        metrics = dict(raw_metrics) if isinstance(raw_metrics, dict) else {}
        if not rows and not metrics:
            raise ComputeToolError("Скрипт песочницы вернул пустые rows и metrics.")

    else:
        columns, rows, metrics = calculate_template_operation(spec.operation, spec.labels, spec.values)

    saved_artifacts: list[dict[str, Any]] = []
    for out in task.get("outputs", []):
        art = save_computed_artifact(
            project_id=project_id,
            artifact_id=str(out["id"]),
            kind=out["kind"],
            fmt=out["format"],
            title=str(out.get("title", out["id"])),
            columns=columns,
            rows=rows,
            metrics=metrics,
            chart_type=spec.chart_type,
            x_label=spec.x_label,
            y_label=spec.y_label,
        )
        saved_artifacts.append(art)

    return saved_artifacts


async def run_agent_3(state: ProjectState) -> dict[str, Any]:
    """
    Узел Агента 3 (Вычислитель): выполняет compute_tasks из плана Агента 2
    через SQLite, шаблонные операции или AST-песочницу Python.
    """
    status = str(state.status).upper()
    if status not in {STATUS_COMPUTE, STATUS_RETRY}:
        return {
            "status": STATUS_FAIL,
            "error": f"Агент 3 запущен при неверном статусе: {state.status!r}.",
        }

    if not state.task_specifications or not state.task_specifications.get("ok", True):
        return {
            "status": STATUS_FAIL,
            "error": "Агент 3 не получил корректное ТЗ от Агента 2.",
        }

    tasks = _extract_compute_tasks(state.task_specifications)
    if not tasks:
        logger.info("Агент 3: вычислительные задачи отсутствуют, переход в GENERATE.")
        return {
            "status": STATUS_GENERATE,
            "computed_data": {"ok": True, "artifacts": {}, "notes": ["Вычислительные задачи не требовались."]},
        }

    passport = PassportSchema.model_validate(state.project_passport) if state.project_passport else PassportSchema()
    qa_errors = _extract_qa_errors(state.qa_report) if status == STATUS_RETRY else []

    tables_context = (
        json.dumps([t.model_dump() for t in passport.table_schemas], ensure_ascii=False, indent=2)
        if passport.table_schemas
        else "Таблицы SQLite отсутствуют."
    )

    doc_snippets = ""
    if passport.vector_index_path:
        query_hint = " ".join(str(t.get("goal", "")) for t in tasks)[:300]
        doc_snippets = search_project_index(passport.vector_index_path, query_hint, top_k=4)

    artifacts_map: dict[str, Any] = {}
    notes: list[str] = []

    for task in tasks:
        task_id = str(task.get("id", "task"))
        attempt_errors: list[str] = []
        completed = False

        for attempt in range(1, MAX_TASK_ATTEMPTS + 1):
            payload_parts = [
                f"Вычислительное задание (JSON):\n{json.dumps(task, ensure_ascii=False, indent=2)}",
                f"Доступные таблицы SQLite (sqlite_db_path={bool(passport.sqlite_db_path)}):\n{tables_context}",
            ]
            if doc_snippets:
                payload_parts.append(f"Релевантные фрагменты документов проекта:\n{doc_snippets}")
            if state.raw_input.strip():
                payload_parts.append(f"Исходный запрос пользователя:\n{wrap_untrusted(state.raw_input)}")
            if qa_errors:
                payload_parts.append(f"Замечания контроля качества (QA) с прошлого прогона:\n{qa_errors}")
            if attempt_errors:
                payload_parts.append(f"Ошибки предыдущей попытки (обязательно исправь):\n{attempt_errors}")

            messages = [
                ("system", AGENT3_PLAN_SYSTEM_PROMPT + "\n\n" + UNTRUSTED_RULE),
                ("human", "\n\n".join(payload_parts)),
            ]

            try:
                spec = await ask_structured(TaskExecutionSpec, messages, temperature=0.1)
                saved = _execute_spec(
                    project_id=state.project_id,
                    task=task,
                    spec=spec,
                    sqlite_db_path=passport.sqlite_db_path,
                )
                for art in saved:
                    artifacts_map[art["id"]] = art
                completed = True
                break
            except (ComputeToolError, ValueError, TypeError, KeyError) as exc:
                logger.warning("Агент 3: попытка %s для задачи %s не удалась: %s", attempt, task_id, exc)
                attempt_errors.append(str(exc))
            except Exception as exc:
                logger.exception("Агент 3: непредвиденный сбой на задаче %s", task_id)
                return {
                    "status": STATUS_FAIL,
                    "error": f"Агент 3: сбой при выполнении задачи {task_id}: {exc}",
                }

        if not completed:
            return {
                "status": STATUS_FAIL,
                "error": f"Агент 3 не смог выполнить задачу {task_id} после {MAX_TASK_ATTEMPTS} попыток: {attempt_errors[-1]}",
            }

    logger.info("Агент 3: успешно создано артефактов — %d", len(artifacts_map))
    return {
        "status": STATUS_GENERATE,
        "computed_data": {
            "ok": True,
            "artifacts": artifacts_map,
            "notes": notes,
        },
    }
