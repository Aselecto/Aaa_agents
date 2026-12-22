from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Iterable

from app.config import settings
from app.core.state import FileCategory, InputFileMeta

TEXT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".rtf", ".md"})
TABLE_EXTENSIONS: frozenset[str] = frozenset({".csv", ".tsv", ".xlsx", ".json", ".xml", ".yaml", ".yml"})
CODE_EXTENSIONS: frozenset[str] = frozenset({".py", ".js", ".html", ".css", ".sql", ".cpp", ".java"})
ALLOWED_EXTENSIONS: frozenset[str] = TEXT_EXTENSIONS | TABLE_EXTENSIONS | CODE_EXTENSIONS

MAX_PROJECT_UPLOAD_BYTES: int = 30 * 1024 * 1024  # 30 МБ на один проект
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Zа-яА-ЯёЁ0-9._-]+")


class StorageError(ValueError):
    """Ошибка валидации или безопасности при работе с файлами проекта."""


def get_project_dir(project_id: str, create: bool = True) -> Path:
    """Возвращает корневую директорию артефактов проекта."""
    base = Path(settings.OUTPUT_DIR).resolve()
    target = (base / project_id).resolve()
    if target.parent != base:
        raise StorageError("Некорректный идентификатор проекта.")
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def get_inputs_dir(project_id: str, create: bool = True) -> Path:
    """Возвращает поддиректорию для исходных файлов, загруженных пользователем."""
    inputs_dir = get_project_dir(project_id, create=create) / "inputs"
    if create:
        inputs_dir.mkdir(parents=True, exist_ok=True)
    return inputs_dir


def sanitize_filename(filename: str) -> str:
    """Очищает имя файла от путей и небезопасных символов с сохранением кириллицы и расширения."""
    raw_name = os.path.basename(filename or "").strip()
    if not raw_name:
        raise StorageError("Пустое имя файла.")

    ext = Path(raw_name).suffix.lower()
    raw_stem = Path(raw_name).stem
    cleaned_stem = _SAFE_FILENAME_RE.sub("_", raw_stem).strip("._-")
    if not cleaned_stem:
        cleaned_stem = f"file_{uuid.uuid4().hex[:6]}"

    return f"{cleaned_stem}{ext}"


def detect_file_category(extension: str) -> FileCategory:
    """Определяет категорию файла по расширению в нижнем регистре."""
    ext = extension.lower()
    if ext in TEXT_EXTENSIONS:
        return "text"
    if ext in TABLE_EXTENSIONS:
        return "table"
    if ext in CODE_EXTENSIONS:
        return "code"
    return "other"


def save_uploaded_files(
    project_id: str,
    files: Iterable[tuple[str, bytes]],
    max_total_bytes: int = MAX_PROJECT_UPLOAD_BYTES,
) -> list[InputFileMeta]:
    """
    Атомарно валидирует и сохраняет загруженные файлы в папку inputs/ проекта.
    Сначала проверяет все имена, расширения и общий объём, и только затем пишет на диск.
    """
    validated: list[tuple[str, str, bytes]] = []
    total_size = 0

    for raw_name, content in files:
        safe_name = sanitize_filename(raw_name)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise StorageError(f"Неподдерживаемый формат файла: {ext or 'без расширения'}")

        total_size += len(content)
        if total_size > max_total_bytes:
            raise StorageError(
                f"Превышен суммарный лимит загрузки ({max_total_bytes // (1024 * 1024)} МБ)."
            )
        validated.append((safe_name, ext, content))

    if not validated:
        return []

    inputs_dir = get_inputs_dir(project_id, create=True)
    saved_metas: list[InputFileMeta] = []

    for safe_name, ext, content in validated:
        target_path = (inputs_dir / safe_name).resolve()
        if target_path.parent != inputs_dir:
            raise StorageError("Обнаружена попытка выхода за пределы папки проекта.")

        counter = 1
        while target_path.exists():
            stem = Path(safe_name).stem
            target_path = inputs_dir / f"{stem}_{counter}{ext}"
            counter += 1

        target_path.write_bytes(content)
        saved_metas.append(
            InputFileMeta(
                filename=target_path.name,
                path=str(target_path),
                extension=ext,
                category=detect_file_category(ext),
                size_bytes=len(content),
            )
        )

    return saved_metas


def resolve_output_file(project_id: str, filename: str) -> Path:
    """
    Безопасно находит выходной файл артефакта в корне outputs/{project_id} для отдачи клиенту.
    Защищает от Path Traversal и не отдаёт сырые файлы из подпапки inputs/.
    """
    project_dir = get_project_dir(project_id, create=False)
    safe_name = sanitize_filename(filename)
    target = (project_dir / safe_name).resolve()
    if target.parent != project_dir or not target.is_file():
        raise FileNotFoundError(f"Файл {safe_name} не найден в проекте {project_id}.")
    return target


def list_output_filenames(project_id: str) -> list[str]:
    """Возвращает имена всех готовых выходных файлов в корне папки проекта (кроме служебных БД)."""
    project_dir = get_project_dir(project_id, create=False)
    if not project_dir.exists():
        return []
    ignored_suffixes = {".db", ".sqlite", ".sqlite3"}
    return sorted(
        item.name
        for item in project_dir.iterdir()
        if item.is_file() and item.suffix.lower() not in ignored_suffixes
    )


def cleanup_expired_projects(ttl_seconds: int | None = None) -> int:
    """Удаляет директории проектов старше ttl_seconds. Возвращает количество удалённых папок."""
    ttl = settings.STATUS_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    base = Path(settings.OUTPUT_DIR)
    if not base.exists():
        return 0

    now = time.time()
    removed = 0
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        try:
            age = now - entry.stat().st_mtime
            if age > ttl:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed
