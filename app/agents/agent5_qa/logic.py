from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.agents.agent5_qa.prompts import AGENT5_QA_SYSTEM_PROMPT
from app.config import settings
from app.core.state import PassportSchema, ProjectState
from app.services.llm import ask_structured
from app.services.storage import get_project_dir
from app.services.untrusted import UNTRUSTED_RULE, wrap_untrusted

logger = logging.getLogger(__name__)

STATUS_QA = "QA"
STATUS_PASS = "PASS"
STATUS_RETRY = "RETRY"
STATUS_FAIL = "FAIL"


class QACheckItemResult(BaseModel):
    """Результат проверки одного пункта чек-листа."""

    id: str = Field(description="Точный идентификатор пункта (например, c1, c2)")
    passed: bool = Field(description="True, если требование выполнено; False, если найдено нарушение")
    evidence: str = Field(description="Конкретное доказательство или цитата из документа (не пустое)")
    issue: str = Field(default="", description="Описание проблемы, если passed=False")


class QASemanticReport(BaseModel):
    """Структурированный отчёт смысловой проверки от LLM."""

    checks: list[QACheckItemResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _collect_checklist(task_specifications: dict[str, Any]) -> list[dict[str, str]]:
    """Собирает единый нумерованный чек-лист (c1, c2...) из qa_checks и acceptance_criteria."""
    items: list[dict[str, str]] = []
    idx = 1

    for check_text in task_specifications.get("qa_checks", []):
        clean = str(check_text).strip()
        if clean:
            items.append({"id": f"c{idx}", "criterion": clean})
            idx += 1

    for deliv in task_specifications.get("deliverables", []):
        for task in deliv.get("compute_tasks", []):
            for crit in task.get("acceptance_criteria", []):
                clean = str(crit).strip()
                if clean:
                    items.append({"id": f"c{idx}", "criterion": clean})
                    idx += 1

    return items


def _run_structural_checks(
    project_id: str,
    task_specifications: dict[str, Any],
    computed_data: Optional[dict[str, Any]],
    generated_content: Optional[dict[str, Any]],
) -> list[str]:
    """
    Уровень 1 (детерминированный без LLM): проверяет наличие файлов, разделов и встроенных графиков.
    """
    errors: list[str] = []
    if not generated_content or not generated_content.get("ok"):
        return ["Агент 4 не сформировал итоговый документ."]

    documents: dict[str, Any] = generated_content.get("documents", {})
    if not documents:
        return ["В generated_content отсутствуют сгенерированные документы."]

    artifacts_map: dict[str, Any] = (computed_data or {}).get("artifacts", {})
    project_dir = get_project_dir(project_id, create=False)

    for deliv in task_specifications.get("deliverables", []):
        deliv_id = str(deliv.get("id", "report"))
        deliv_format = str(deliv.get("format", "md")).lower()
        doc_entry = documents.get(deliv_id)
        if not doc_entry:
            errors.append(f"Отсутствует сгенерированный документ '{deliv_id}'.")
            continue

        md_path_str = doc_entry.get("md_path")
        if not md_path_str or not Path(md_path_str).is_file() or Path(md_path_str).stat().st_size == 0:
            errors.append(f"Файл документа '{deliv_id}' не найден на диске или пуст.")

        if deliv_format in {"xlsx", "csv"}:
            continue

        if deliv_format == "md":
            md_path_str = doc_entry.get("md_path")
            if not md_path_str or not Path(md_path_str).is_file() or Path(md_path_str).stat().st_size == 0:
                errors.append(f"Markdown-файл документа '{deliv_id}' не найден на диске или пуст.")

        if deliv_format in {"xlsx", "csv"}:
            continue

        md_text = str(doc_entry.get("markdown", "")).strip()
        if not md_text:
            errors.append(f"Markdown-текст документа '{deliv_id}' пуст.")
            continue

        if deliv_format == "pdf":
            pdf_path_str = doc_entry.get("pdf_path")
            if not pdf_path_str or not Path(pdf_path_str).is_file() or Path(pdf_path_str).stat().st_size == 0:
                errors.append(f"Запрошенный PDF-файл документа '{deliv_id}' не создан или пуст.")

        doc_spec = deliv.get("document", {})
        for sec in doc_spec.get("sections", []):
            sec_title = str(sec.get("title", "")).strip()
            if sec_title and f"## {sec_title}" not in md_text:
                errors.append(f"В документе '{deliv_id}' отсутствует обязательный раздел '## {sec_title}'.")

            for art_id in sec.get("uses_artifacts", []):
                art = artifacts_map.get(art_id)
                if not art:
                    errors.append(f"Артефакт '{art_id}', указанный в разделе '{sec_title}', не найден в computed_data.")
                    continue
                fname = str(art.get("filename", ""))
                fpath = (project_dir / fname).resolve() if fname else None
                if not fpath or fpath.parent != project_dir or not fpath.is_file():
                    errors.append(f"Файл артефакта '{fname}' не существует на диске.")
                if str(art.get("kind", "")) == "chart" and fname and f"]({fname})" not in md_text:
                    errors.append(f"График '{fname}' не встроен в текст раздела '{sec_title}'.")

    return errors


def _build_lightweight_artifacts_summary(computed_data: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Облегчает JSON-пейлоад для QA: передаёт метаданные, сводные метрики и только первые 15 строк таблиц
    вместо полных многостраничных дампов CSV.
    """
    artifacts_map: dict[str, Any] = (computed_data or {}).get("artifacts", {})
    summary: list[dict[str, Any]] = []
    for art in artifacts_map.values():
        rows = list(art.get("rows", []))
        summary.append(
            {
                "id": art.get("id"),
                "kind": art.get("kind"),
                "title": art.get("title"),
                "filename": art.get("filename"),
                "columns": art.get("columns", []),
                "total_rows": len(rows),
                "rows_sample": rows[:15],
                "metrics": art.get("metrics", {}),
            }
        )
    return summary


def _decide_next_status(
    current_loop: int,
    errors: list[str],
    warnings: list[str],
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Формирует итоговый патч состояния (PASS, RETRY или FAIL при исчерпании MAX_QA_LOOPS)."""
    next_loop = current_loop + 1
    if not errors:
        logger.info("Агент 5 (QA): проверка успешно пройдена (PASS) на цикле %d.", next_loop)
        return {
            "status": STATUS_PASS,
            "loop_count": next_loop,
            "error": None,
            "qa_report": {
                "ok": True,
                "status": STATUS_PASS,
                "loop_count": next_loop,
                "checks": checks,
                "errors": [],
                "warnings": warnings,
            },
        }

    if next_loop >= settings.MAX_QA_LOOPS:
        logger.error("Агент 5 (QA): исчерпан лимит циклов (%d). Ошибки: %s", settings.MAX_QA_LOOPS, errors)
        return {
            "status": STATUS_FAIL,
            "loop_count": next_loop,
            "error": f"QA не пройдено после {next_loop} попыток: {errors[0]}",
            "qa_report": {
                "ok": False,
                "status": STATUS_FAIL,
                "loop_count": next_loop,
                "checks": checks,
                "errors": errors,
                "warnings": warnings,
            },
        }

    logger.warning("Агент 5 (QA): найдены ошибки (%d), возврат на доработку (RETRY).", len(errors))
    return {
        "status": STATUS_RETRY,
        "loop_count": next_loop,
        "error": None,
        "qa_report": {
            "ok": False,
            "status": STATUS_RETRY,
            "loop_count": next_loop,
            "checks": checks,
            "errors": errors,
            "warnings": warnings,
        },
    }


async def run_agent_5(state: ProjectState) -> dict[str, Any]:
    """
    Узел Агента 5 (Контроль качества / QA):
    1. Выполняет детерминированную проверку файлов, разделов и встроенных графиков.
    2. Проводит смысловую проверку по чек-листу на облегчённом контексте (без тяжёлых дампов таблиц)
       с учётом статусов проверки ссылок из паспорта Агента 1.
    """
    if str(state.status).upper() != STATUS_QA:
        return {
            "status": STATUS_FAIL,
            "error": f"Агент 5 запущен при неверном статусе: {state.status!r}.",
        }

    if not state.task_specifications or not state.task_specifications.get("ok", True):
        return {
            "status": STATUS_FAIL,
            "error": "Агент 5 не получил корректное ТЗ от Агента 2.",
        }

    # Уровень 1: быстрая структурная проверка без вызова LLM
    structural_errors = _run_structural_checks(
        project_id=state.project_id,
        task_specifications=state.task_specifications,
        computed_data=state.computed_data,
        generated_content=state.generated_content,
    )
    if structural_errors:
        return _decide_next_status(
            current_loop=state.loop_count,
            errors=structural_errors,
            warnings=list(state.task_specifications.get("warnings", [])),
            checks=[],
        )

    # Уровень 2: смысловая проверка по чек-листу через LLM
    checklist = _collect_checklist(state.task_specifications)
    plan_warnings = [str(w) for w in state.task_specifications.get("warnings", [])]

    if not checklist:
        return _decide_next_status(
            current_loop=state.loop_count,
            errors=[],
            warnings=plan_warnings,
            checks=[],
        )

    passport = PassportSchema.model_validate(state.project_passport) if state.project_passport else PassportSchema()
    documents = (state.generated_content or {}).get("documents", {})
    docs_for_qa = {
        doc_id: {
            "title": doc.get("title"),
            "format": doc.get("format"),
            "word_count": doc.get("word_count"),
            "markdown": doc.get("markdown", ""),
        }
        for doc_id, doc in documents.items()
    }

    qa_payload = {
        "checklist": checklist,
        "artifacts_summary": _build_lightweight_artifacts_summary(state.computed_data),
        "verified_sources": [s.model_dump() for s in passport.verified_sources],
        "documents": docs_for_qa,
    }

    human_parts = [
        f"Данные для контроля качества:\n{json.dumps(qa_payload, ensure_ascii=False, indent=2, default=str)}",
    ]
    if state.raw_input.strip():
        human_parts.append(f"Исходный запрос пользователя (контекст):\n{wrap_untrusted(state.raw_input)}")

    messages = [
        ("system", AGENT5_QA_SYSTEM_PROMPT + "\n\n" + UNTRUSTED_RULE),
        ("human", "\n\n".join(human_parts)),
    ]

    try:
        report = await ask_structured(QASemanticReport, messages, temperature=0.1)
    except Exception as exc:
        logger.exception("Агент 5: сбой при смысловой проверке LLM")
        return {
            "status": STATUS_FAIL,
            "error": f"Агент 5: ошибка выполнения QA-проверки: {exc}",
        }

    by_id = {c.id: c for c in report.checks}
    semantic_errors: list[str] = []
    serialized_checks: list[dict[str, Any]] = []

    for item in checklist:
        cid = item["id"]
        criterion = item["criterion"]
        res = by_id.get(cid)
        if res is None:
            semantic_errors.append(f"QA-модель пропустила обязательный пункт проверки {cid}: {criterion}")
            serialized_checks.append({"id": cid, "criterion": criterion, "passed": False, "evidence": "", "issue": "Не проверено"})
            continue

        evidence_clean = res.evidence.strip()
        if not evidence_clean:
            semantic_errors.append(f"Пункт {cid} не содержит текстового доказательства (evidence).")
            serialized_checks.append(
                {"id": cid, "criterion": criterion, "passed": False, "evidence": "", "issue": "Пустое evidence"}
            )
            continue

        if not res.passed:
            issue_text = res.issue.strip() or f"Не выполнено требование: {criterion}"
            semantic_errors.append(f"[{cid}] {issue_text}")

        serialized_checks.append(
            {
                "id": cid,
                "criterion": criterion,
                "passed": res.passed,
                "evidence": evidence_clean,
                "issue": res.issue.strip(),
            }
        )

    all_warnings = list(dict.fromkeys(plan_warnings + [w.strip() for w in report.warnings if w.strip()]))
    return _decide_next_status(
        current_loop=state.loop_count,
        errors=semantic_errors,
        warnings=all_warnings,
        checks=serialized_checks,
    )
