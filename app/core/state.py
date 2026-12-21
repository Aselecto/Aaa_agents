from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


PipelineStatus = Literal[
    "START",
    "PLAN",
    "COMPUTE",
    "GENERATE",
    "QA",
    "RETRY",
    "WAITING_USER",
    "PASS",
    "FAIL",
]

FileCategory = Literal["text", "table", "code", "other"]


class InputFileMeta(BaseModel):
    """Метаданные входного файла, загруженного пользователем в папку проекта."""

    filename: str
    path: str
    extension: str
    category: FileCategory
    size_bytes: int = 0


class TableSummary(BaseModel):
    """Краткая схема таблицы, загруженной Агентом 1 в проектную SQLite-базу."""

    table_name: str
    source_file: str
    columns: list[str] = Field(default_factory=list)
    column_types: dict[str, str] = Field(default_factory=dict)
    row_count: int = 0
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class SourceTrustInfo(BaseModel):
    """Результат проверки ссылки/источника на достоверность."""

    url: str
    trust_level: Literal["trusted", "caution", "untrusted", "unknown"] = "unknown"
    reason: str = ""


class PassportSchema(BaseModel):
    """
    Единый паспорт проекта, формируемый Агентом 1.
    Сохраняет обратную совместимость со схемой Агента 2 и дополняется
    ссылками на подготовленные хранилища (SQLite, LlamaIndex, проверка ссылок).
    """

    # Базовые поля (совместимы с текущим Агентом 2)
    content_type: str = Field(
        default="general",
        description=(
            "Свободный тип задачи/контента: например, scientific_report, "
            "business_analysis, financial_review, codebase_audit, legal_doc, general"
        ),
    )
    domain: str = "general"
    topic: str = ""
    key_entities: list[str] = Field(default_factory=list)
    research_questions: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    numeric_data_summary: str = ""

    # Расширенные поля для гибридного ETL + Research конвейера
    sqlite_db_path: Optional[str] = None
    table_schemas: list[TableSummary] = Field(default_factory=list)
    vector_index_path: Optional[str] = None
    verified_sources: list[SourceTrustInfo] = Field(default_factory=list)
    ingest_notes: list[str] = Field(default_factory=list)


class ProjectState(BaseModel):
    """Единое состояние задачи, передаваемое между всеми узлами графа."""

    model_config = ConfigDict(validate_assignment=True)

    # Идентификация и жизненный цикл
    project_id: str
    status: PipelineStatus = "START"
    loop_count: int = 0
    error: Optional[str] = None

    # Входные данные пользователя
    raw_input: str = ""
    input_files: list[InputFileMeta] = Field(default_factory=list)

    # Механизм уточняющего вопроса от Агента 1 (Human-in-the-loop)
    clarification_question: Optional[str] = None
    user_clarifications: list[str] = Field(default_factory=list)

    # Выходные данные агентов (словари сохранены для совместимости с Агентами 2-5)
    project_passport: Optional[dict[str, Any]] = None
    task_specifications: Optional[dict[str, Any]] = None
    computed_data: Optional[dict[str, Any]] = None
    generated_content: Optional[dict[str, Any]] = None
    qa_report: Optional[dict[str, Any]] = None
