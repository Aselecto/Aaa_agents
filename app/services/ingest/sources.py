from __future__ import annotations

import logging
import re
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from app.config import settings
from app.core.state import SourceTrustInfo
from app.services.untrusted import UNTRUSTED_RULE, wrap_untrusted

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\}]+", flags=re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?)]}>\"'"


class _GroundingVerdict(BaseModel):
    trust_level: Literal["trusted", "caution", "untrusted", "unknown"] = "unknown"
    reason: str = Field(default="", description="Краткое обоснование оценки источника (1-2 предложения)")


def extract_urls(texts: list[str], max_urls: int = 10) -> list[str]:
    """Извлекает уникальные HTTP/HTTPS ссылки из списка текстов с очисткой хвостовой пунктуации."""
    seen: set[str] = set()
    urls: list[str] = []

    for text in texts:
        if not text:
            continue
        for match in _URL_RE.findall(text):
            cleaned = match.rstrip(_TRAILING_PUNCT)
            parsed = urlparse(cleaned)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                continue
            if cleaned not in seen:
                seen.add(cleaned)
                urls.append(cleaned)
                if len(urls) >= max_urls:
                    return urls
    return urls


async def verify_single_url_with_grounding(url: str) -> SourceTrustInfo:
    """
    Проверяет достоверность и репутацию ссылки/домена через Gemini + Google Search Grounding.
    При отсутствии ключа или пакета google-genai возвращает статус unknown без падения конвейера.
    """
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key or api_key == "mock_key":
        return SourceTrustInfo(
            url=url,
            trust_level="unknown",
            reason="Проверка через Google Search пропущена (не задан GEMINI_API_KEY).",
        )

    parsed = urlparse(url)
    domain = parsed.netloc.lower()

    try:
        from google import genai  # type: ignore[import-untyped]
        from google.genai import types  # type: ignore[import-untyped]

        base_url = (getattr(settings, "GEMINI_BASE_URL", "") or "").strip()
        if base_url:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(base_url=base_url),
            )
        else:
            client = genai.Client(api_key=api_key)

        safe_url_block = wrap_untrusted(url, source="web_page", origin=domain)
        prompt = (
            f"{UNTRUSTED_RULE}\n\n"
            "Проверь через поиск Google достоверность, репутацию и характер указанного веб-ресурса. "
            "Оцени, является ли источник официальным/научным/авторитетным (trusted), "
            "требующим перепроверки вроде блогов/форумов/агрегаторов (caution), "
            "известным фейковым/спам/ненадёжным ресурсом (untrusted) или информации недостаточно (unknown).\n\n"
            f"{safe_url_block}"
        )

        response = await client.aio.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                response_mime_type="application/json",
                response_schema=_GroundingVerdict,
                temperature=0.1,
            ),
        )

        raw_text = (response.text or "").strip()
        if not raw_text:
            return SourceTrustInfo(
                url=url,
                trust_level="unknown",
                reason="Google Search Grounding вернул пустой ответ.",
            )

        verdict = _GroundingVerdict.model_validate_json(raw_text)
        return SourceTrustInfo(
            url=url,
            trust_level=verdict.trust_level,
            reason=verdict.reason.strip() or f"Проверено через Google Search для домена {domain}.",
        )
    except ImportError:
        logger.warning("Пакет google-genai не установлен: проверка ссылок переведена в режим unknown.")
        return SourceTrustInfo(
            url=url,
            trust_level="unknown",
            reason="Пакет google-genai не установлен в окружении.",
        )
    except Exception as exc:
        logger.warning("Ошибка проверки ссылки %s через Google Search Grounding: %s", url, exc)
        return SourceTrustInfo(
            url=url,
            trust_level="unknown",
            reason=f"Не удалось проверить источник автоматически ({exc}).",
        )


async def verify_urls_batch(urls: list[str]) -> list[SourceTrustInfo]:
    """Проверяет список уникальных ссылок через Google Search Grounding."""
    results: list[SourceTrustInfo] = []
    for url in urls:
        results.append(await verify_single_url_with_grounding(url))
    return results
