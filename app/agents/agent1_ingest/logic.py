from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from app.agents.agent1_ingest.prompts import (
    AGENT1_EXPLORE_SYSTEM_PROMPT,
    AGENT1_PASSPORT_SYSTEM_PROMPT,
)
from app.core.state import InputFileMeta, PassportSchema, ProjectState, SourceTrustInfo, TableSummary
from app.services.ingest.docs_and_code import (
    INDEX_SUBDIR,
    build_project_knowledge_index,
    search_project_index,
)
from app.services.ingest.sources import extract_urls, verify_urls_batch
from app.services.ingest.tables import (
    TableIngestError,
    execute_readonly_sql,
    ingest_tables_to_sqlite,
)
from app.services.llm import ask_structured
from app.services.storage import get_project_dir
from app.services.untrusted import wrap_untrusted

logger = logging.getLogger(__name__)

MAX_CLARIFICATION_ROUNDS = 2


class Agent1ExploreDecision(BaseModel):
    """Решение Агента 1 на этапе первичной разведки данных."""

    action: Literal["ask_user", "query_data", "proceed"] = Field(
        default="proceed",
        description="ask_user — запросить уточнение у пользователя; query_data — выполнить SELECT/поиск; proceed — перейти к сборке паспорта.",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Один конкретный вопрос пользователю, если action == 'ask_user'.",
    )
    sql_queries: list[str] = Field(
        default_factory=list,
        description="До 3 безопасных SELECT-запросов к SQLite-базе проекта для просмотра данных.",
    )
    index_queries: list[str] = Field(
        default_factory=list,
        description="До 2 поисковых запросов к индексу документов/кода проекта.",
    )


class _PassportSemanticDraft(BaseModel):
    """Только смысловые поля для Gemini Structured Outputs (без dict[str, Any])."""

    content_type: str = "general"
    domain: str = "general"
    topic: str = ""
    key_entities: list[str] = Field(default_factory=list)
    research_questions: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    numeric_data_summary: str = ""


def _failure_patch(message: str) -> dict[str, Any]:
    return {"status": "FAIL", "error": message}


def _partition_files(files: list[InputFileMeta]) -> tuple[list[InputFileMeta], list[InputFileMeta], list[InputFileMeta]]:
    tables = [f for f in files if f.category == "table"]
    docs = [f for f in files if f.category == "text"]
    code = [f for f in files if f.category == "code"]
    return tables, docs, code


def _restore_cached_tables(db_path: Path) -> list[TableSummary]:
    """Восстанавливает схемы уже созданных SQLite-таблиц при повторном запуске после WAITING_USER."""
    summaries: list[TableSummary] = []
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for (table_name,) in rows:
            df = pd.read_sql_query(f'SELECT * FROM "{table_name}" LIMIT 3', conn)
            count_row = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
            row_count = int(count_row[0]) if count_row else len(df)
            sample_df = df.where(pd.notna(df), None)
            summaries.append(
                TableSummary(
                    table_name=str(table_name),
                    source_file="cached_sqlite",
                    columns=[str(c) for c in df.columns],
                    column_types={str(c): str(dtype) for c, dtype in df.dtypes.items()},
                    row_count=row_count,
                    sample_rows=sample_df.to_dict(orient="records"),
                )
            )
    return summaries


def _run_or_load_etl(
    state: ProjectState,
) -> tuple[str | None, list[TableSummary], str | None, list[dict[str, str]], list[str]]:
    """
    Выполняет детерминированный ETL при первом запуске или подхватывает уже готовые
    data.db и knowledge_index/ при возобновлении после WAITING_USER.
    """
    project_dir = get_project_dir(state.project_id, create=True)
    cached_db = (project_dir / "data.db").resolve()
    cached_index = (project_dir / INDEX_SUBDIR).resolve()
    cached_chunks_file = cached_index / "chunks.json"

    table_files, doc_files, code_files = _partition_files(state.input_files)
    ingest_notes: list[str] = []

    if table_files and cached_db.is_file():
        sqlite_db_path: str | None = str(cached_db)
        table_schemas = _restore_cached_tables(cached_db)
    else:
        sqlite_db_path, table_schemas, table_notes = ingest_tables_to_sqlite(
            state.project_id, table_files
        )
        ingest_notes.extend(table_notes)

    if (doc_files or code_files) and cached_chunks_file.is_file():
        index_dir: str | None = str(cached_index)
        raw_chunks = json.loads(cached_chunks_file.read_text(encoding="utf-8"))
        preview_chunks = raw_chunks[:6] if isinstance(raw_chunks, list) else []
    else:
        index_dir, preview_chunks, index_notes = build_project_knowledge_index(
            state.project_id, doc_files, code_files
        )
        ingest_notes.extend(index_notes)

    return sqlite_db_path, table_schemas, index_dir, preview_chunks, ingest_notes


def _build_context_payload(
    state: ProjectState,
    sqlite_db_path: str | None,
    table_schemas: list[TableSummary],
    index_dir: str | None,
    preview_chunks: list[dict[str, str]],
    verified_sources: list[SourceTrustInfo],
    ingest_notes: list[str],
    exploration_results: dict[str, Any] | None = None,
) -> str:
    """Формирует компактный и безопасный контекст для промптов Агента 1 без двойного экранирования."""
    safe_query = wrap_untrusted(state.raw_input, source="user_input", origin="raw_input")
    safe_clarifications = [
        wrap_untrusted(ans, source="user_input", origin=f"clarification_{idx + 1}")
        for idx, ans in enumerate(state.user_clarifications)
    ]
    safe_previews = [
        {
            "filename": ch.get("filename", ""),
            "language": ch.get("language", ""),
            "preview": wrap_untrusted(
                ch.get("text", "")[:1200],
                source="document",
                origin=ch.get("filename", "doc"),
            ),
        }
        for ch in preview_chunks[:4]
    ]

    payload: dict[str, Any] = {
        "user_query": safe_query,
        "user_clarifications": safe_clarifications,
        "clarification_rounds_used": len(state.user_clarifications),
        "max_clarification_rounds": MAX_CLARIFICATION_ROUNDS,
        "uploaded_files": [f.model_dump() for f in state.input_files],
        "has_sqlite_db": bool(sqlite_db_path),
        "table_schemas": [t.model_dump() for t in table_schemas],
        "has_knowledge_index": bool(index_dir),
        "document_and_code_previews": safe_previews,
        "verified_sources": [s.model_dump() for s in verified_sources],
        "ingest_notes": ingest_notes,
    }
    if exploration_results:
        payload["exploration_results"] = exploration_results

    return json.dumps(payload, ensure_ascii=False, indent=2)


def _run_exploratory_queries(
    decision: Agent1ExploreDecision,
    sqlite_db_path: str | None,
    index_dir: str | None,
) -> dict[str, Any]:
    """Выполняет безопасные SELECT-запросы и поиск по индексу по запросу Агента 1."""
    results: dict[str, Any] = {"sql": [], "index": []}

    if sqlite_db_path and decision.sql_queries:
        for sql in decision.sql_queries[:3]:
            try:
                csv_out = execute_readonly_sql(sqlite_db_path, sql, max_rows=30)
                results["sql"].append(
                    {
                        "query": sql,
                        "result_csv": wrap_untrusted(csv_out, source="table", origin="sqlite_query"),
                    }
                )
            except TableIngestError as exc:
                results["sql"].append({"query": sql, "error": str(exc)})

    if index_dir and decision.index_queries:
        for q in decision.index_queries[:2]:
            found = search_project_index(index_dir, q, top_k=3)
            results["index"].append({"query": q, "matches": found})

    return results


async def run_agent_1(state: ProjectState) -> dict[str, Any]:
    """
    Узел Агента 1 (Ingest & Research):
    1. Валидирует входное состояние.
    2. Запускает детерминированный ETL (или подхватывает кэш при возврате после WAITING_USER).
    3. Проводит разведку данных и при необходимости задаёт уточняющий вопрос (WAITING_USER).
    4. Формирует расширенный PassportSchema через безопасный _PassportSemanticDraft и переводит граф в PLAN.
    """
    if state.status != "START":
        return _failure_patch(f"Агент 1 ожидает статус START, получен: {state.status}")

    if not state.raw_input.strip() and not state.input_files:
        return _failure_patch("Отсутствуют входные данные: не передан ни текст запроса, ни файлы.")

    try:
        # 1. Детерминированный этап ETL с кэшированием на диске проекта
        sqlite_db_path, table_schemas, index_dir, preview_chunks, ingest_notes = _run_or_load_etl(state)

        text_fragments = [
            state.raw_input,
            *state.user_clarifications,
            *(ch.get("text", "") for ch in preview_chunks),
        ]
        urls = extract_urls(text_fragments)
        verified_sources = await verify_urls_batch(urls)

        # 2. Первичная оценка данных и разведочные запросы (SQL / индекс)
        base_context = _build_context_payload(
            state=state,
            sqlite_db_path=sqlite_db_path,
            table_schemas=table_schemas,
            index_dir=index_dir,
            preview_chunks=preview_chunks,
            verified_sources=verified_sources,
            ingest_notes=ingest_notes,
        )

        explore_messages = [
            {"role": "system", "content": AGENT1_EXPLORE_SYSTEM_PROMPT},
            {"role": "user", "content": base_context},
        ]
        decision = await ask_structured(Agent1ExploreDecision, explore_messages)

        if (
            decision.action == "ask_user"
            and decision.clarification_question
            and decision.clarification_question.strip()
            and len(state.user_clarifications) < MAX_CLARIFICATION_ROUNDS
        ):
            return {
                "status": "WAITING_USER",
                "clarification_question": decision.clarification_question.strip(),
                "error": None,
            }

        exploration_results: dict[str, Any] | None = None
        if decision.action == "query_data" and (decision.sql_queries or decision.index_queries):
            exploration_results = _run_exploratory_queries(decision, sqlite_db_path, index_dir)

        # 3. Финальная сборка расширенного PassportSchema без dict[str, Any] в схеме Gemini
        final_context = _build_context_payload(
            state=state,
            sqlite_db_path=sqlite_db_path,
            table_schemas=table_schemas,
            index_dir=index_dir,
            preview_chunks=preview_chunks,
            verified_sources=verified_sources,
            ingest_notes=ingest_notes,
            exploration_results=exploration_results,
        )
        passport_messages = [
            {"role": "system", "content": AGENT1_PASSPORT_SYSTEM_PROMPT},
            {"role": "user", "content": final_context},
        ]
        draft = await ask_structured(_PassportSemanticDraft, passport_messages)

        passport = PassportSchema(
            **draft.model_dump(),
            sqlite_db_path=sqlite_db_path,
            table_schemas=table_schemas,
            vector_index_path=index_dir,
            verified_sources=verified_sources,
            ingest_notes=ingest_notes,
        )

        if not passport.sources and state.input_files:
            passport.sources = [f.filename for f in state.input_files]

        return {
            "project_passport": passport.model_dump(),
            "clarification_question": None,
            "status": "PLAN",
            "error": None,
        }

    except Exception as exc:
        logger.exception("Ошибка выполнения Агента 1 для проекта %s", state.project_id)
        return _failure_patch(f"Ошибка Агента 1 (Ingest): {exc}")
