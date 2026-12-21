"""
### Фабрика языковой модели (Gemini через LangChain)

Нужна агентам, которым важны async-вызовы (`ainvoke`) и свои лимиты на токены.
Модель и ключ берутся из `app.config.settings`, параметры можно переопределить при вызове.
Неверные значения (пустая строка, текст вместо числа, выход за допустимый диапазон) не ломают код:
вместо них берётся значение по умолчанию, а в лог пишется предупреждение.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Type, TypeVar

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from app.config import get_logger, settings

logger = get_logger("LLM")

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TIMEOUT_SECONDS = 90.0
MAX_RETRIES = 2  # повторы запроса при сетевых сбоях
MOCK_API_KEY = "mock_key"  # значение по умолчанию в config.py: ключ не настроен

T = TypeVar("T", bound=BaseModel)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.IGNORECASE)


class LLMConfigError(Exception):
    """Модель не настроена: в .env нет ключа API."""


def _clean_number(value: Any, default: float, low: float, high: float, name: str) -> float:
    """
    Превращает значение в число из диапазона [low, high] или возвращает значение по умолчанию.
    """
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        logger.warning(f"{name}={value!r} не число, используется значение по умолчанию {default}")
        return default
    if not low <= number <= high:
        logger.warning(f"{name}={number} вне диапазона [{low}, {high}], используется {default}")
        return default
    return number


def _clean_model_name(model: Optional[str]) -> str:
    """Берёт непустое имя модели: из аргумента, затем из settings, затем DEFAULT_MODEL."""
    for candidate in (model, settings.GEMINI_MODEL):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    logger.warning(f"Имя модели не задано, используется {DEFAULT_MODEL}")
    return DEFAULT_MODEL


def get_llm(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
    timeout: Optional[float] = None,
) -> ChatGoogleGenerativeAI:
    """
    Создаёт клиент Gemini. Любой аргумент можно не указывать — тогда берётся значение из настроек.
    Поддерживает кастомный шлюз через GEMINI_BASE_URL (например, ProxyAPI).
    """
    api_key = settings.GEMINI_API_KEY
    if not api_key or api_key == MOCK_API_KEY:
        raise LLMConfigError("Не задан GEMINI_API_KEY (или GOOGLE_API_KEY) в .env")

    base_url = (getattr(settings, "GEMINI_BASE_URL", "") or "").strip() or None

    return ChatGoogleGenerativeAI(
        model=_clean_model_name(model),
        google_api_key=api_key,
        base_url=base_url,
        temperature=_clean_number(temperature, DEFAULT_TEMPERATURE, 0.0, 2.0, "temperature"),
        max_output_tokens=int(
            _clean_number(max_output_tokens, settings.MAX_OUTPUT_TOKENS, 1, 65536, "max_output_tokens")
        ),
        timeout=_clean_number(timeout, DEFAULT_TIMEOUT_SECONDS, 1.0, 600.0, "timeout"),
        max_retries=MAX_RETRIES,
    )



def _extract_text_content(content: Any) -> str:
    """Нормализует ответ LangChain AIMessage.content (строку или список блоков) в чистый текст."""
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text", "")))
        return "".join(parts).strip()
    return str(content or "").strip()


def _parse_json_fallback(raw_text: str, schema: Type[T]) -> T:
    """Извлекает JSON из текста (включая блоки ```json ... ```) и валидирует через Pydantic."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    return schema.model_validate(data)


async def ask_structured(
    schema: Type[T],
    messages: Any,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
) -> T:
    """
    Запрашивает структурированный ответ модели в виде Pydantic-объекта `schema`.
    1. Основной путь: нативный `with_structured_output(schema)` с мягкой довалидацией dict -> schema.
    2. Фолбэк: если нативный режим вернул None или упал на сложной вложенной схеме,
       запрашивает JSON-текст по схеме и парсит его вручную.
    """
    llm = get_llm(temperature=temperature, max_output_tokens=max_output_tokens)

    try:
        result = await llm.with_structured_output(schema).ainvoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except LLMConfigError:
        raise
    except Exception as primary_exc:
        logger.warning(
            "with_structured_output для %s завершился сбоем (%s), переключаемся на JSON-фолбэк.",
            schema.__name__,
            primary_exc,
        )

    # Резервный прогон через обычный текстовый вызов с явной JSON-схемой
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    fallback_instruction = (
        "Верни ответ СТРОГО в виде валидного JSON-объекта, соответствующего следующей JSON Schema, "
        "без поясняющего текста до или после JSON:\n"
        f"{schema_json}"
    )
    fallback_messages = [*list(messages), ("human", fallback_instruction)]
    raw_msg = await llm.ainvoke(fallback_messages)
    raw_text = _extract_text_content(raw_msg.content)

    try:
        return _parse_json_fallback(raw_text, schema)
    except (json.JSONDecodeError, ValidationError, ValueError) as fb_exc:
        raise ValueError(f"Модель не вернула ответ нужной структуры ({schema.__name__}): {fb_exc}") from fb_exc


async def ask_text(
    messages: Any,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
) -> str:
    """Текстовый ответ модели с нормализацией списка блоков в строку."""
    llm = get_llm(temperature=temperature, max_output_tokens=max_output_tokens)
    msg = await llm.ainvoke(messages)
    return _extract_text_content(msg.content)
