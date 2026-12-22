from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.agents.agent4_generate.prompts import (
    AGENT4_OUTLINE_SYSTEM_PROMPT,
    AGENT4_SECTION_SYSTEM_PROMPT,
)
from app.core.state import PassportSchema, ProjectState
from app.services.ingest.docs_and_code import search_project_index
from app.services.llm import ask_structured, ask_text
from app.services.pdf_builder import build_pdf_from_markdown
from app.services.storage import get_project_dir, sanitize_filename
from app.services.untrusted import UNTRUSTED_RULE, wrap_untrusted

logger = logging.getLogger(__name__)

STATUS_GENERATE = "GENERATE"
STATUS_QA = "QA"
STATUS_FAIL = "FAIL"

# Порог суммарного объёма слов, после которого включается двухпроходный режим (Outline -> Expand)
TWO_PASS_WORD_THRESHOLD = 1500


class SectionOutlineItem(BaseModel):
    """Сжатый план одного раздела для двухпроходного режима."""

    section_id: str
    key_points: list[str] = Field(default_factory=list)
    key_numbers: list[str] = Field(default_factory=list)
    transition_note: str = ""


class DocumentMasterOutline(BaseModel):
    """Единый сжатый конспект всего документа (Прогон 1 для больших работ)."""

    thesis: str = ""
    sections: list[SectionOutlineItem] = Field(default_factory=list)


def _extract_qa_errors(qa_report: Optional[dict[str, Any]]) -> list[str]:
    if not qa_report:
        return []
    errors = qa_report.get("errors")
    return [str(e) for e in errors] if isinstance(errors, list) else []


def _format_markdown_table(columns: list[str], rows: list[list[Any]], max_rows: int = 30) -> str:
    """Формирует аккуратную Markdown-таблицу из данных артефакта А3."""
    if not columns and not rows:
        return ""
    header_cols = columns if columns else [f"Колонка {i + 1}" for i in range(len(rows[0]))]
    col_count = len(header_cols)

    def _esc(val: Any) -> str:
        return str(val if val is not None else "").replace("|", "\\|").replace("\n", " ").strip()

    lines = [
        "| " + " | ".join(_esc(c) for c in header_cols) + " |",
        "| " + " | ".join("---" for _ in header_cols) + " |",
    ]
    for row in rows[:max_rows]:
        padded = list(row) + [""] * max(0, col_count - len(row))
        lines.append("| " + " | ".join(_esc(v) for v in padded[:col_count]) + " |")
    return "\n".join(lines)


def _render_artifact_block(artifact: dict[str, Any], project_dir: Path) -> str:
    """Формирует Markdown-блок для встраивания таблицы, графика или метрик в раздел."""
    kind = str(artifact.get("kind", ""))
    title = str(artifact.get("title") or artifact.get("id") or "Артефакт")
    filename = str(artifact.get("filename", ""))
    file_path = (project_dir / filename).resolve() if filename else None
    exists = bool(file_path and file_path.parent == project_dir and file_path.is_file())

    if kind == "chart":
        if exists:
            return f"![{title}]({filename})"
        return f"*[График «{title}» недоступен]*"

    if kind == "table":
        md_tbl = _format_markdown_table(
            list(artifact.get("columns", [])),
            list(artifact.get("rows", [])),
        )
        if md_tbl:
            return f"**Таблица: {title}**\n\n{md_tbl}"
        return f"*[Таблица «{title}» пуста]*"

    if kind == "metrics":
        metrics_payload = artifact.get("metrics") or {}
        pretty = json.dumps(metrics_payload, ensure_ascii=False, indent=2)
        return f"**Сводные метрики: {title}**\n\n```json\n{pretty}\n```"

    return ""


def _summarize_artifacts_for_prompt(artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Готовит компактное представление артефактов для LLM без раздувания контекста."""
    compact: list[dict[str, Any]] = []
    for art in artifacts:
        compact.append(
            {
                "id": art.get("id"),
                "kind": art.get("kind"),
                "title": art.get("title"),
                "filename": art.get("filename"),
                "columns": art.get("columns", []),
                "rows_preview": list(art.get("rows", []))[:25],
                "metrics": art.get("metrics", {}),
            }
        )
    return compact


async def _build_master_outline(
    deliverable: dict[str, Any],
    passport: PassportSchema,
    artifacts_map: dict[str, Any],
    raw_input: str,
) -> Optional[DocumentMasterOutline]:
    """Прогон 1 (для больших документов): строит единый сжатый конспект всех разделов."""
    doc_spec = deliverable.get("document", {})
    sections = doc_spec.get("sections", [])
    compact_arts = _summarize_artifacts_for_prompt(list(artifacts_map.values()))

    payload = {
        "document_title": deliverable.get("title", ""),
        "audience": doc_spec.get("audience", ""),
        "tone_of_voice": doc_spec.get("tone_of_voice", ""),
        "sections": sections,
        "topic": passport.topic,
        "domain": passport.domain,
        "key_entities": passport.key_entities,
        "research_questions": passport.research_questions,
        "verified_sources": [s.model_dump() for s in passport.verified_sources],
        "available_artifacts": compact_arts,
    }

    human_parts = [
        f"Исходные данные для составления сжатого плана документа:\n{json.dumps(payload, ensure_ascii=False, indent=2)}",
    ]
    if raw_input.strip():
        human_parts.append(f"Контекст запроса пользователя (raw_input):\n{wrap_untrusted(raw_input)}")

    messages = [
        ("system", AGENT4_OUTLINE_SYSTEM_PROMPT + "\n\n" + UNTRUSTED_RULE),
        ("human", "\n\n".join(human_parts)),
    ]
    try:
        return await ask_structured(DocumentMasterOutline, messages, temperature=0.2)
    except Exception as exc:
        logger.warning("Агент 4: не удалось построить Master Outline, продолжаем в однопроходном режиме: %s", exc)
        return None

_FOREIGN_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0600-\u06ff]+")


def _sanitize_and_link_markdown(text: str, artifacts: list[dict[str, Any]]) -> str:
    """Убирает случайные иероглифы LLM и синхронизирует реальные имена файлов артефактов."""
    cleaned = _FOREIGN_SCRIPT_RE.sub("данных", text)
    for art in artifacts:
        art_id = str(art.get("id", "")).strip()
        real_name = str(art.get("filename", "")).strip()
        if art_id and real_name and art_id != real_name:
            cleaned = re.sub(rf"\b{re.escape(art_id)}\.(csv|xlsx|json|png)\b", real_name, cleaned)
    return cleaned

_INFRA_NOTE_MARKERS = (
    "api key",
    "api-ключ",
    "vector index",
    "векторный индекс",
    "lexical chunk search",
    "fallback",
    "фолбэк",
)


def _split_ingest_notes(notes: list[str]) -> tuple[list[str], list[str]]:
    """Разделяет заметки о данных (для текста отчёта) и сбои среды (только в лог)."""
    data_notes: list[str] = []
    infra_notes: list[str] = []
    for note in notes:
        low = note.lower()
        if any(marker in low for marker in _INFRA_NOTE_MARKERS):
            infra_notes.append(note)
        else:
            data_notes.append(note)
    return data_notes, infra_notes

async def run_agent_4(state: ProjectState) -> dict[str, Any]:
    """
    Узел Агента 4 (Копирайтер и Верстальщик):
    - Выбирает однопроходный или двухпроходный режим (Outline -> Expand) по целевому объёму слов.
    - Сохраняет raw_input как контекст стиля и формулировок.
    - Собирает итоговый Markdown и при format == 'pdf' рендерит PDF через services/pdf_builder.py.
    """
    if str(state.status).upper() != STATUS_GENERATE:
        return {
            "status": STATUS_FAIL,
            "error": f"Агент 4 запущен при неверном статусе: {state.status!r}.",
        }

    if not state.task_specifications or not state.task_specifications.get("ok", True):
        return {
            "status": STATUS_FAIL,
            "error": "Агент 4 не получил корректное ТЗ от Агента 2.",
        }

    deliverables = state.task_specifications.get("deliverables", [])
    if not deliverables:
        return {
            "status": STATUS_FAIL,
            "error": "Агент 4: в плане отсутствуют документы для генерации.",
        }

    passport = PassportSchema.model_validate(state.project_passport) if state.project_passport else PassportSchema()
    artifacts_map: dict[str, Any] = (state.computed_data or {}).get("artifacts", {})
    qa_errors = _extract_qa_errors(state.qa_report)
    raw_notes = list(getattr(passport, "ingest_notes", None) or [])
    data_notes, infra_notes = _split_ingest_notes(raw_notes)
    clean_qa_errors, infra_qa_errors = _split_ingest_notes(qa_errors)
    for note in [*infra_notes, *infra_qa_errors]:
        logger.warning("Агент 4: системное уведомление скрыто из отчёта: %s", note)
    qa_errors = clean_qa_errors
    project_dir = get_project_dir(state.project_id, create=True)

    documents_result: dict[str, Any] = {}

    try:
        for deliv in deliverables:
            deliv_id = str(deliv.get("id", "report"))
            deliv_title = str(deliv.get("title", "Аналитический документ"))
            deliv_format = str(deliv.get("format", "md")).lower()

            if deliv_format in {"xlsx", "csv"}:
                out_name = sanitize_filename(f"{deliv_id}.{deliv_format}")
                out_path = (project_dir / out_name).resolve()
                src_art = next(
                    (a for a in artifacts_map.values() if
                     str(a.get("kind")) == "table" and str(a.get("filename", "")).endswith(f".{deliv_format}")),
                    next((a for a in artifacts_map.values() if str(a.get("kind")) == "table"), None),
                )
                if src_art and src_art.get("filename") and (project_dir / src_art["filename"]).is_file():
                    if (project_dir / src_art["filename"]).resolve() != out_path:
                        out_path.write_bytes((project_dir / src_art["filename"]).read_bytes())
                documents_result[deliv_id] = {
                    "id": deliv_id,
                    "title": deliv_title,
                    "format": deliv_format,
                    "md_path": str(out_path) if out_path.is_file() else None,
                    "pdf_path": None,
                    "markdown": f"Табличный файл {out_name}",
                    "word_count": 0,
                    "two_pass_used": False,
                }
                continue
            doc_spec = deliv.get("document", {})
            sections: list[dict[str, Any]] = doc_spec.get("sections", [])

            total_target_words = sum(int(s.get("target_words", 0)) for s in sections)
            use_two_pass = total_target_words > TWO_PASS_WORD_THRESHOLD and len(sections) > 1

            master_outline: Optional[DocumentMasterOutline] = None
            outline_by_id: dict[str, SectionOutlineItem] = {}
            if use_two_pass:
                logger.info(
                    "Агент 4: включён двухпроходный режим (target_words=%d > %d)",
                    total_target_words,
                    TWO_PASS_WORD_THRESHOLD,
                )
                master_outline = await _build_master_outline(deliv, passport, artifacts_map, state.raw_input)
                if master_outline:
                    outline_by_id = {item.section_id: item for item in master_outline.sections}

            md_parts: list[str] = [f"# {deliv_title}"]
            written_summaries: list[str] = []
            total_words_written = 0
            rendered_artifact_ids: set[str] = set()

            for sec in sections:
                sec_id = str(sec.get("id", "section"))
                sec_title = str(sec.get("title", sec_id))
                uses_ids: list[str] = list(sec.get("uses_artifacts", []))
                sec_artifacts = [artifacts_map[aid] for aid in uses_ids if aid in artifacts_map]

                # Подтягиваем релевантные чанки из индекса документов под цель конкретного раздела
                rag_context = ""
                if passport.vector_index_path:
                    sec_query = f"{sec_title} {sec.get('purpose', '')} {passport.topic}".strip()
                    rag_context = search_project_index(passport.vector_index_path, sec_query, top_k=3)

                section_payload: dict[str, Any] = {
                    "document_title": deliv_title,
                    "audience": doc_spec.get("audience", ""),
                    "tone_of_voice": doc_spec.get("tone_of_voice", ""),
                    "section": sec,
                                        "passport_summary": {
                        "topic": passport.topic,
                        "domain": passport.domain,
                        "key_entities": passport.key_entities,
                        "research_questions": passport.research_questions,
                        "sources": _split_ingest_notes(list(passport.sources))[0],
                        "verified_sources": [
                            s.model_dump()
                            for s in passport.verified_sources
                            if not _split_ingest_notes([json.dumps(s.model_dump(), ensure_ascii=False)])[1]
                        ],
                        "ingest_notes": data_notes,
                    },
                    "section_artifacts": _summarize_artifacts_for_prompt(sec_artifacts),
                    "generation_mode": "two_pass_expand" if master_outline else "single_pass",
                }

                if master_outline and sec_id in outline_by_id:
                    section_payload["master_outline_thesis"] = master_outline.thesis
                    section_payload["section_outline"] = outline_by_id[sec_id].model_dump()
                elif written_summaries:
                    section_payload["previous_sections_summary"] = written_summaries

                human_blocks = [
                    f"Техническое задание на текущий раздел:\n{json.dumps(section_payload, ensure_ascii=False, indent=2, default=str)}"
                ]
                if rag_context:
                    human_blocks.append(f"Релевантные фрагменты исходных документов:\n{rag_context}")
                if state.raw_input.strip():
                    human_blocks.append(f"Исходный запрос пользователя (контекст):\n{wrap_untrusted(state.raw_input)}")
                if qa_errors:
                    human_blocks.append(f"Замечания QA с прошлого цикла (обязательно исправь):\n{qa_errors}")

                messages = [
                    ("system", AGENT4_SECTION_SYSTEM_PROMPT + "\n\n" + UNTRUSTED_RULE),
                    ("human", "\n\n".join(human_blocks)),
                ]

                section_text = (await ask_text(messages, temperature=0.3)).strip()
                total_words_written += len(section_text.split())

                # Запоминаем короткую выжимку раздела для связности в однопроходном режиме
                first_sentence = section_text.split(".")[0].strip() if section_text else ""
                if first_sentence:
                    written_summaries.append(f"{sec_title}: {first_sentence[:220]}...")

                section_blocks = [f"## {sec_title}", section_text]
                for art in sec_artifacts:
                    art_id = str(art.get("id", ""))
                    if art_id and art_id in rendered_artifact_ids:
                        continue
                    rendered = _render_artifact_block(art, project_dir)
                    if rendered:
                        section_blocks.append(rendered)
                        if art_id:
                            rendered_artifact_ids.add(art_id)

                md_parts.append("\n\n".join(section_blocks))

            full_markdown = _sanitize_and_link_markdown(
                "\n\n".join(md_parts),
                list(artifacts_map.values()),
            ).strip() + "\n"
            md_lines, leaked_infra_lines = _split_ingest_notes(full_markdown.splitlines())
            for leaked in leaked_infra_lines:
                logger.warning("Агент 4: удалена утечка диагностики среды из текста отчёта: %s", leaked)
            full_markdown = "\n".join(md_lines).strip() + "\n"
            md_filename = sanitize_filename(f"{deliv_id}.md")
            md_path = (project_dir / md_filename).resolve()
            md_path.write_text(full_markdown, encoding="utf-8")

            pdf_path_str: Optional[str] = None
            if deliv_format == "pdf":
                pdf_filename = sanitize_filename(f"{deliv_id}.pdf")
                pdf_path = build_pdf_from_markdown(
                    markdown_text=full_markdown,
                    output_pdf_path=project_dir / pdf_filename,
                    base_dir=project_dir,
                )
                pdf_path_str = str(pdf_path)

            documents_result[deliv_id] = {
                "id": deliv_id,
                "title": deliv_title,
                "format": deliv_format,
                "md_path": str(md_path),
                "pdf_path": pdf_path_str,
                "markdown": full_markdown,
                "word_count": total_words_written,
                "two_pass_used": bool(master_outline),
            }

    except Exception as exc:
        logger.exception("Агент 4: критическая ошибка при генерации документа")
        return {
            "status": STATUS_FAIL,
            "error": f"Агент 4: ошибка генерации документа: {exc}",
        }

    logger.info("Агент 4: генерация завершена, документов: %d", len(documents_result))
    return {
        "status": STATUS_QA,
        "generated_content": {
            "ok": True,
            "documents": documents_result,
        },
    }
