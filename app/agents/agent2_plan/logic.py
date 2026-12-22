from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import ValidationError

from app.agents.agent2_plan.prompts import AGENT2_SYSTEM_PROMPT, FIX_REQUEST_TEMPLATE
from app.agents.agent2_plan.schemas import Agent2Plan
from app.agents.agent2_plan.validation import find_problems, repair_plan
from app.config import get_logger
from app.core.state import PassportSchema, ProjectState
from app.services.llm import ask_structured
from app.services.untrusted import UNTRUSTED_RULE, wrap_untrusted

logger = get_logger("Agent2")

EXPECTED_STATUS = "PLAN"
NEXT_STATUS = "COMPUTE"
FAILED_STATUS = "FAIL"
MAX_SELF_FIXES = 2

Planner = Callable[[List[Tuple[str, str]]], Any]


def _default_planner() -> Planner:
    async def _call(messages: List[Tuple[str, str]]) -> Agent2Plan:
        return await ask_structured(Agent2Plan, messages, temperature=0.1)

    return _call


def _failure_patch(code: str, message: str, warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "status": FAILED_STATUS,
        "error": f"[{code}] {message}",
        "task_specifications": {
            "ok": False,
            "error_code": code,
            "error": message,
            "warnings": warnings or [],
            "deliverables": [],
        },
    }


def _check_state(state: ProjectState) -> Optional[Dict[str, Any]]:
    if state.status == FAILED_STATUS or state.error:
        return _failure_patch(
            "UPSTREAM_FAILED",
            state.error or "Предыдущий шаг завершился с ошибкой.",
        )

    if state.status != EXPECTED_STATUS:
        return _failure_patch(
            "WRONG_STATUS",
            f"Агент 2 ожидает status='{EXPECTED_STATUS}', получено '{state.status}'.",
        )

    if not state.project_passport:
        return _failure_patch(
            "NO_PASSPORT",
            "В состоянии нет project_passport — Агент 1 не передал данные.",
        )

    return None


def _passport_warnings(passport: PassportSchema) -> List[str]:
    warnings: List[str] = []
    if not passport.topic.strip():
        warnings.append("В паспорте не заполнена тема (topic).")
    if not passport.research_questions:
        warnings.append("В паспорте нет исследовательских вопросов (research_questions).")
    if not passport.key_entities:
        warnings.append("В паспорте не выделены ключевые сущности (key_entities).")
    return warnings


def _build_messages(state: ProjectState, passport: PassportSchema) -> List[Tuple[str, str]]:
    system_prompt = f"{AGENT2_SYSTEM_PROMPT}\n\n{UNTRUSTED_RULE}"

    passport_json = json.dumps(passport.model_dump(), ensure_ascii=False, indent=2)
    safe_raw = wrap_untrusted(state.raw_input or "(Текстовый комментарий не задан, см. файлы в паспорте)")

    extras: List[str] = []
    if state.user_clarifications:
        clar_text = "\n".join(f"- {c}" for c in state.user_clarifications)
        extras.append("Дополнительные уточнения от пользователя:\n" + wrap_untrusted(clar_text))

    if passport.table_schemas:
        tables_desc: List[str] = []
        for t in passport.table_schemas:
            cols = ", ".join(f"{c} ({t.column_types.get(c, 'text')})" for c in t.columns)
            tables_desc.append(
                f"- Таблица `{t.table_name}` (файл {t.source_file}, строк: {t.row_count}): колонки [{cols}]"
            )
        extras.append(
            "Доступные таблицы в проектной SQLite-базе (используй их имена и колонки в compute_tasks):\n"
            + "\n".join(tables_desc)
        )

    if passport.verified_sources:
        src_lines = [
            f"- {s.url} -> статус: {s.trust_level} ({s.reason})"
            for s in passport.verified_sources
        ]
        extras.append("Результаты проверки ссылок на достоверность:\n" + "\n".join(src_lines))

    extras_block = ("\n\n" + "\n\n".join(extras)) if extras else ""

    user_prompt = (
        "Паспорт проекта от Агента 1:\n"
        f"{passport_json}\n\n"
        "Исходный запрос пользователя:\n"
        f"{safe_raw}"
        f"{extras_block}\n\n"
        "Сформируй строго валидный Agent2Plan для одного итогового документа."
    )
    return [("system", system_prompt), ("human", user_prompt)]


async def _plan_with_self_fixes(
    planner: Planner,
    base_messages: List[Tuple[str, str]],
) -> Tuple[Optional[Agent2Plan], List[str], List[str]]:
    messages = list(base_messages)
    last_problems: List[str] = []
    collected_warnings: List[str] = []

    for attempt in range(MAX_SELF_FIXES + 1):
        plan = await planner(messages)
        if not isinstance(plan, Agent2Plan):
            plan = Agent2Plan.model_validate(plan)

        repair_warnings = repair_plan(plan)
        fixed_plan = plan
        collected_warnings.extend(repair_warnings)

        problems = find_problems(fixed_plan)
        if not problems:
            return fixed_plan, collected_warnings, []

        last_problems = problems
        if attempt < MAX_SELF_FIXES:
            problems_bullet = "\n".join(f"- {p}" for p in problems)
            fix_msg = FIX_REQUEST_TEMPLATE.format(problems=problems_bullet)
            messages.append(("human", fix_msg))

    return None, collected_warnings, last_problems


async def plan_project(
    state: ProjectState,
    planner_factory: Callable[[], Planner] = _default_planner,
) -> Dict[str, Any]:
    bad_state = _check_state(state)
    if bad_state is not None:
        return bad_state

    try:
        passport = PassportSchema.model_validate(state.project_passport)
    except ValidationError as exc:
        return _failure_patch("INVALID_PASSPORT", f"Некорректный формат паспорта: {exc}")

    warnings = _passport_warnings(passport)
    messages = _build_messages(state, passport)
    planner = planner_factory()

    try:
        plan, repair_warnings, problems = await _plan_with_self_fixes(planner, messages)
    except Exception as exc:
        logger.exception("Агент 2 завершился с ошибкой при обращении к модели.")
        return _failure_patch("LLM_ERROR", str(exc), warnings)

    all_warnings = [*warnings, *repair_warnings]
    if plan is None:
        return _failure_patch(
            "INVALID_PLAN",
            "Не удалось получить валидный план: " + "; ".join(problems),
            all_warnings,
        )

    plan_dict = plan.model_dump()
    plan_dict["ok"] = True
    plan_dict["warnings"] = [*plan_dict.get("warnings", []), *all_warnings]

    return {
        "status": NEXT_STATUS,
        "task_specifications": plan_dict,
    }


async def run_agent_2(state: ProjectState) -> Dict[str, Any]:
    return await plan_project(state)
