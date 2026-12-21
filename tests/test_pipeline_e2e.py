from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.agents import pipeline
from app.agents.agent1_ingest import logic as a1_logic
from app.agents.agent3_compute import logic as a3_logic
from app.agents.agent4_generate import logic as a4_logic
from app.agents.agent5_qa import logic as a5_logic
from app.config import settings
from app.core.state import ProjectState
from app.main import app


@pytest.fixture()
def test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "AUTH_DISABLED", False)
    monkeypatch.setattr(settings, "API_KEYS", "test-secret-key")
    monkeypatch.setattr(settings, "MAX_QA_LOOPS", 3)
    pipeline._job_meta.clear()
    pipeline._start_history.clear()
    return tmp_path


def test_e2e_clarify_resume_and_qa_retry_loop(test_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Сквозной сценарий (E2E):
    1. Старт с CSV-файлом -> Агент 1 уходит в паузу WAITING_USER.
    2. Клиент отвечает через /resume -> Агент 1 подхватывает кэш SQLite и переводит в PLAN.
    3. Агент 2 формирует ТЗ -> Агент 3 строит таблицу и график -> Агент 4 генерирует MD/PDF.
    4. Агент 5 на 1-м цикле возвращает RETRY (имитация ошибки), на 2-м цикле -> PASS.
    """
    # Мок проверки ссылок без выхода в сеть
    monkeypatch.setattr(a1_logic, "verify_urls_batch", AsyncMock(return_value=[]))

    # Агент 1: на 1-м заходе спрашивает уточнение, после /resume (2-й заход) собирает паспорт
    explore_calls = {"count": 0}

    async def fake_a1_structured(schema: Any, messages: Any, **kwargs: Any) -> Any:
        if schema.__name__ == "Agent1ExploreDecision":
            explore_calls["count"] += 1
            if explore_calls["count"] == 1:
                return schema(action="ask_user", clarification_question="Уточните валюту отчёта?")
            return schema(action="proceed")
        return schema(
            content_type="business_analysis",
            domain="retail",
            topic="Выручка по отделам",
            key_entities=["Отдел А", "Отдел Б"],
            research_questions=["Какова доля каждого отдела?"],
            sources=[],
            numeric_data_summary="Есть таблица sales с 2 строками",
        )

    monkeypatch.setattr(a1_logic, "ask_structured", fake_a1_structured)

    # Агент 2: детерминированный план с 1 документом и 1 вычислительной задачей
    async def fake_agent_2(state: ProjectState) -> dict[str, Any]:
        return {
            "status": "COMPUTE",
            "task_specifications": {
                "ok": True,
                "warnings": [],
                "qa_checks": ["Проверить наличие долей отделов в тексте"],
                "deliverables": [
                    {
                        "id": "report_1",
                        "title": "Анализ выручки",
                        "format": "pdf",
                        "compute_tasks": [
                            {
                                "id": "t1",
                                "purpose": "Посчитать доли отделов",
                                "inputs": ["sales"],
                                "method": "sql_template",
                                "outputs": [
                                    {"id": "art_chart", "kind": "chart", "format": "png", "title": "Доли отделов"}
                                ],
                                "acceptance_criteria": ["График долей построен корректно"],
                            }
                        ],
                        "document": {
                            "audience": "Руководство",
                            "tone_of_voice": "Деловой",
                            "sections": [
                                {
                                    "id": "analysis",
                                    "title": "Анализ данных",
                                    "purpose": "Показать доли",
                                    "target_words": 150,
                                    "uses_artifacts": ["art_chart"],
                                }
                            ],
                        },
                    }
                ],
            },
        }

    monkeypatch.setattr(pipeline, "run_agent_2", fake_agent_2)

    # Агент 3: выполняет реальный SQL-запрос к data.db и рисует PNG через compute_tools
    async def fake_a3_structured(schema: Any, messages: Any, **kwargs: Any) -> Any:
        return schema(
            mode="sql_template",
            sql_query="SELECT dept, amount FROM sales ORDER BY amount DESC",
            operation="share_percent",
            chart_type="bar",
        )

    monkeypatch.setattr(a3_logic, "ask_structured", fake_a3_structured)

    # Агент 4: пишет текст раздела и собирает реальный PDF через pdf_builder
    monkeypatch.setattr(
        a4_logic,
        "ask_text",
        AsyncMock(return_value="Доля Отдела А составляет 60%, Отдела Б — 40% согласно графику."),
    )

    # Агент 5: 1-й проход -> RETRY, 2-й проход -> PASS
    qa_calls = {"count": 0}

    async def fake_a5_structured(schema: Any, messages: Any, **kwargs: Any) -> Any:
        qa_calls["count"] += 1
        if qa_calls["count"] == 1:
            return schema(
                checks=[
                    {"id": "c1", "passed": False, "evidence": "Отсутствует пояснение", "issue": "Нужно уточнить вывод"},
                    {"id": "c2", "passed": True, "evidence": "График встроен"},
                ],
                warnings=[],
            )
        return schema(
            checks=[
                {"id": "c1", "passed": True, "evidence": "Доля Отдела А составляет 60%"},
                {"id": "c2", "passed": True, "evidence": "График встроен в раздел Анализ данных"},
            ],
            warnings=[],
        )

    monkeypatch.setattr(a5_logic, "ask_structured", fake_a5_structured)

    # Тестируем через FastAPI TestClient
    client = TestClient(app)
    headers = {"X-API-Key": "test-secret-key"}

    # Проверка авторизации
    bad_resp = client.post("/api/v1/pipeline/start", data={"task": "Тест"})
    assert bad_resp.status_code == 401

    # Шаг 1: Старт с задачей и CSV-файлом
    csv_bytes = "dept,amount\nОтдел А,600\nОтдел Б,400\n".encode("utf-8")
    start_resp = client.post(
        "/api/v1/pipeline/start",
        headers=headers,
        data={"task": "Проанализируй выручку отделов"},
        files={"files": ("sales.csv", csv_bytes, "text/csv")},
    )
    assert start_resp.status_code == 200
    project_id = start_resp.json()["project_id"]

    # Проверяем, что граф остановился на WAITING_USER
    st1 = client.get(f"/api/v1/pipeline/status/{project_id}", headers=headers).json()
    assert st1["pipeline_status"] == "WAITING_USER"
    assert "валюту" in st1["clarification_question"]

    # Шаг 2: Отвечаем на вопрос через /resume -> граф проходит A1 -> A2 -> A3 -> A4 -> A5(RETRY) -> A3 -> A4 -> A5(PASS)
    res_resp = client.post(
        f"/api/v1/pipeline/{project_id}/resume",
        headers=headers,
        json={"answer": "Считаем в рублях"},
    )
    assert res_resp.status_code == 200

    st2 = client.get(f"/api/v1/pipeline/status/{project_id}", headers=headers).json()
    assert st2["pipeline_status"] == "PASS"
    assert st2["runtime_status"] == "completed"
    assert st2["loop_count"] == 2
    assert "report_1.pdf" in st2["files"]
    assert "art_chart.png" in st2["files"]

    # Проверяем скачивание готового PDF и блокировку скачивания исходного CSV
    pdf_dl = client.get(f"/api/v1/pipeline/file/{project_id}/report_1.pdf", headers=headers)
    assert pdf_dl.status_code == 200
    assert pdf_dl.content.startswith(b"%PDF")

    raw_dl = client.get(f"/api/v1/pipeline/file/{project_id}/inputs/sales.csv", headers=headers)
    assert raw_dl.status_code == 404
