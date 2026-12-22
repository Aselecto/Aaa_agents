from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.state import InputFileMeta
from app.services.storage import get_project_dir
from app.services.untrusted import wrap_untrusted

logger = logging.getLogger(__name__)

INDEX_SUBDIR = "knowledge_index"

_CODE_LANG_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
    ".cpp": "cpp",
    ".java": "java",
}

_BLOCK_BOUNDARY_RE = re.compile(
    r"(?m)^(?=(?:async\s+def|def|class|function|export\s+function|CREATE\s+|SELECT\s+|public\s+|private\s+|protected\s+|void\s+|int\s+))"
)


def _read_text_smart(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1251", "latin1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def parse_document_to_markdown(file_meta: InputFileMeta) -> tuple[str, list[str]]:
    """
    Конвертирует текстовый документ (PDF, DOCX, TXT, RTF, MD) в Markdown.
    Для PDF приоритетно использует Docling, при его отсутствии — базовый фолбэк.
    """
    path = Path(file_meta.path)
    ext = file_meta.extension.lower()
    notes: list[str] = []

    if ext in {".txt", ".md"}:
        return _read_text_smart(path), notes

    if ext == ".docx":
        try:
            import docx  # type: ignore[import-untyped]

            doc = docx.Document(str(path))
            parts: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                if not table.rows:
                    continue
                rows_md = [
                    " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
                    for row in table.rows
                ]
                if rows_md and table.rows[0].cells:
                    header = rows_md[0]
                    sep = " | ".join("---" for _ in table.rows[0].cells)
                    parts.append("\n".join([header, sep, *rows_md[1:]]))
            return "\n\n".join(parts), notes
        except ImportError:
            notes.append(f"python-docx не установлен: {file_meta.filename} прочитан как сырой текст.")
            return _read_text_smart(path), notes

    if ext == ".rtf":
        raw = _read_text_smart(path)
        try:
            from striprtf.striprtf import rtf_to_text  # type: ignore[import-untyped]

            return rtf_to_text(raw), notes
        except ImportError:
            notes.append(f"striprtf не установлен: {file_meta.filename} очищен базовым фильтром.")
            cleaned = re.sub(r"\\[a-z]+\d* ?|[{}]", "", raw)
            return cleaned.strip(), notes

    if ext == ".pdf":
        # 1. Основной путь: Docling (сохраняет таблицы, заголовки и сложную вёрстку в Markdown)
        try:
            from docling.document_converter import DocumentConverter  # type: ignore[import-untyped]

            converter = DocumentConverter()
            result = converter.convert(str(path))
            md_text = result.document.export_to_markdown()
            if md_text and md_text.strip():
                return md_text, notes
        except ImportError:
            notes.append("Docling не установлен, использован запасной PDF-парсер.")
        except Exception as exc:
            notes.append(f"Docling не смог разобрать {file_meta.filename} ({exc}), использован фолбэк.")

        # 2. Запасной путь: pypdf
        try:
            from pypdf import PdfReader  # type: ignore[import-untyped]

            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(p for p in pages if p.strip()), notes
        except ImportError:
            notes.append(f"Не установлены docling и pypdf: не удалось извлечь текст из {file_meta.filename}.")
            return "", notes

    return _read_text_smart(path), notes


def chunk_code_file(file_meta: InputFileMeta, max_chunk_chars: int = 2500) -> list[dict[str, str]]:
    """
    Разбивает файл исходного кода на смысловые блоки с сохранением метаданных.
    Приоритетно использует CodeSplitter (LlamaIndex + tree-sitter), при отсутствии — регулярный фолбэк.
    """
    path = Path(file_meta.path)
    ext = file_meta.extension.lower()
    lang = _CODE_LANG_MAP.get(ext, "text")
    code_text = _read_text_smart(path)
    if not code_text.strip():
        return []

    # 1. Попытка семантической нарезки через LlamaIndex CodeSplitter
    if lang in {"python", "javascript", "html", "css", "cpp", "java"}:
        try:
            from llama_index.core.node_parser import CodeSplitter  # type: ignore[import-untyped]

            splitter = CodeSplitter(language=lang, chunk_lines=60, chunk_lines_overlap=10, max_chars=max_chunk_chars)
            parts = splitter.split_text(code_text)
            if parts:
                return [
                    {"filename": file_meta.filename, "language": lang, "text": part.strip()}
                    for part in parts
                    if part.strip()
                ]
        except Exception:
            pass

    # 2. Надёжный фолбэк по границам определений функций/классов/блоков
    raw_blocks = _BLOCK_BOUNDARY_RE.split(code_text)
    chunks: list[dict[str, str]] = []
    current = ""

    for block in raw_blocks:
        if not block.strip():
            continue
        if len(current) + len(block) <= max_chunk_chars:
            current += block
        else:
            if current.strip():
                chunks.append({"filename": file_meta.filename, "language": lang, "text": current.strip()})
            if len(block) > max_chunk_chars:
                for i in range(0, len(block), max_chunk_chars):
                    part = block[i : i + max_chunk_chars].strip()
                    if part:
                        chunks.append({"filename": file_meta.filename, "language": lang, "text": part})
                current = ""
            else:
                current = block

    if current.strip():
        chunks.append({"filename": file_meta.filename, "language": lang, "text": current.strip()})

    return chunks


def _split_markdown_chunks(text: str, filename: str, max_chunk_chars: int = 2500) -> list[dict[str, str]]:
    """Делит Markdown по заголовкам/абзацам на управляемые чанки."""
    sections = re.split(r"(?m)(?=^#{1,3}\s+)", text)
    chunks: list[dict[str, str]] = []
    for sec in sections:
        clean = sec.strip()
        if not clean:
            continue
        for i in range(0, len(clean), max_chunk_chars):
            part = clean[i : i + max_chunk_chars].strip()
            if part:
                chunks.append({"filename": filename, "language": "markdown", "text": part})
    return chunks


def _resolve_real_embed_model() -> Any | None:
    """
    Возвращает реальную модель эмбеддингов (Gemini), если установлен пакет и задан API-ключ.
    Никогда не подставляет MockEmbedding и не лезет в OpenAI по умолчанию.
    """
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key or api_key == "mock_key":
        return None
    try:
        from llama_index.embeddings.gemini import GeminiEmbedding  # type: ignore[import-untyped]

        return GeminiEmbedding(model_name="models/text-embedding-004", api_key=api_key)
    except ImportError:
        return None


def build_project_knowledge_index(
    project_id: str,
    doc_files: list[InputFileMeta],
    code_files: list[InputFileMeta],
) -> tuple[str | None, list[dict[str, str]], list[str]]:
    """
    Парсит документы и код, сохраняет чанки и строит векторный индекс LlamaIndex
    при наличии реального эмбеддера (иначе сохраняет chunks.json для лексического поиска).
    """
    if not doc_files and not code_files:
        return None, [], []

    project_dir = get_project_dir(project_id, create=True)
    index_dir = (project_dir / INDEX_SUBDIR).resolve()
    all_chunks: list[dict[str, str]] = []
    notes: list[str] = []

    for f_meta in doc_files:
        try:
            md_text, doc_notes = parse_document_to_markdown(f_meta)
            notes.extend(doc_notes)
            if md_text.strip():
                all_chunks.extend(_split_markdown_chunks(md_text, f_meta.filename))
            else:
                notes.append(f"Документ {f_meta.filename} не содержит извлекаемого текста.")
        except Exception as exc:
            notes.append(f"Ошибка разбора документа {f_meta.filename}: {exc}")

    for f_meta in code_files:
        try:
            code_chunks = chunk_code_file(f_meta)
            if code_chunks:
                all_chunks.extend(code_chunks)
            else:
                notes.append(f"Файл кода {f_meta.filename} пуст.")
        except Exception as exc:
            notes.append(f"Ошибка разбора кода {f_meta.filename}: {exc}")

    if not all_chunks:
        return None, [], notes

    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "chunks.json").write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    embed_model = _resolve_real_embed_model()
    if embed_model is not None:
        try:
            from llama_index.core import Document, VectorStoreIndex  # type: ignore[import-untyped]

            llama_docs = [
                Document(
                    text=ch["text"],
                    metadata={"filename": ch["filename"], "language": ch["language"]},
                )
                for ch in all_chunks
            ]
            index = VectorStoreIndex.from_documents(llama_docs, embed_model=embed_model)
            index.storage_context.persist(persist_dir=str(index_dir))
        except Exception as exc:
            notes.append(f"Векторный индекс не построен ({exc}): активен лексический поиск по чанкам.")
    else:
        notes.append("Эмбеддинги не сконфигурированы: активен локальный поиск по chunks.json.")

    return str(index_dir), all_chunks[:6], notes


def search_project_index(index_dir: str, query: str, top_k: int = 5) -> str:
    """
    Ищет релевантные фрагменты в индексе проекта (векторный LlamaIndex или лексический chunks.json)
    и возвращает результат в безопасной обёртке wrap_untrusted.
    """
    base = Path(index_dir).resolve()
    chunks_file = base / "chunks.json"
    if not chunks_file.is_file():
        return ""

    raw_chunks: list[dict[str, Any]] = json.loads(chunks_file.read_text(encoding="utf-8"))
    if not raw_chunks:
        return ""

    embed_model = _resolve_real_embed_model()
    if embed_model is not None and (base / "docstore.json").is_file():
        try:
            from llama_index.core import StorageContext, load_index_from_storage  # type: ignore[import-untyped]

            storage_ctx = StorageContext.from_defaults(persist_dir=str(base))
            index = load_index_from_storage(storage_ctx, embed_model=embed_model)
            retriever = index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(query)
            if nodes:
                formatted = [
                    wrap_untrusted(
                        node.get_content(),
                        source="document",
                        origin=str(node.metadata.get("filename", "doc")),
                    )
                    for node in nodes
                ]
                return "\n\n".join(formatted)
        except Exception as exc:
            logger.warning("Ошибка векторного поиска LlamaIndex, переключение на лексический поиск: %s", exc)

    terms = {w.lower() for w in re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9_]{3,}", query)}
    scored: list[tuple[int, dict[str, Any]]] = []
    for ch in raw_chunks:
        text_lower = str(ch.get("text", "")).lower()
        score = sum(1 for t in terms if t in text_lower)
        scored.append((score, ch))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [ch for _, ch in scored[:top_k]]
    return "\n\n".join(
        wrap_untrusted(
            str(ch.get("text", "")),
            source="document",
            origin=str(ch.get("filename", "doc")),
        )
        for ch in selected
    )
