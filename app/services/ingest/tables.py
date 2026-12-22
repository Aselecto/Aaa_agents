from __future__ import annotations

import io
import json
import re
import sqlite3
from pathlib import Path
from urllib.parse import quote

import openpyxl
import pandas as pd
import yaml

from app.core.state import InputFileMeta, TableSummary
from app.services.storage import get_project_dir

_SQL_FORBIDDEN_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b",
    flags=re.IGNORECASE,
)
_CURRENCY_SPACE_RE = re.compile(
    r"(?:[\s\u00a0₽$€£¥%]+|\bруб\.?|\bр\.|\busd\b|\beur\b)",
    flags=re.IGNORECASE,
)
_COL_SANITIZE_RE = re.compile(r"[^a-zA-Zа-яА-ЯёЁ0-9_]+")
_LEADING_ZERO_CODE_RE = re.compile(r"^0\d+")
_MULTI_DOT_OR_DATE_RE = re.compile(r"(?:\..*\.|\d{1,4}[-/]\d{1,2}[-/]\d{1,4})")
_CURRENCY_SYMBOLS_RE = re.compile(r"[₽$€£¥]")


class TableIngestError(ValueError):
    """Ошибка разбора табличных файлов или выполнения SQL-запроса."""


def _sanitize_identifier(name: str, fallback: str) -> str:
    cleaned = _COL_SANITIZE_RE.sub("_", str(name or "").strip()).strip("_").lower()
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"col_{cleaned}"
    return cleaned


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for idx, col in enumerate(df.columns):
        base = _sanitize_identifier(str(col), f"col_{idx + 1}")
        count = seen.get(base, 0)
        seen[base] = count + 1
        new_cols.append(base if count == 0 else f"{base}_{count}")
    df.columns = new_cols
    return df


def _read_csv_smart(path: Path, default_sep: str = ",") -> pd.DataFrame:
    """Читает CSV/TSV как строки с автоподбором кодировки (UTF-8-SIG / CP1251) и разделителя."""
    encodings = ("utf-8-sig", "cp1251", "latin1")
    last_err: Exception | None = None
    for enc in encodings:
        try:
            if default_sep == "\t":
                return pd.read_csv(path, sep="\t", encoding=enc, dtype=str)
            return pd.read_csv(path, sep=None, engine="python", encoding=enc, dtype=str)
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_err = exc
            continue
    raise TableIngestError(f"Не удалось определить кодировку или разделитель CSV: {last_err}")


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """
    Очищает количественные/финансовые колонки от валют, пробелов в разрядах и запятых.
    Защищает от порчи телефоны, ИНН/артикулы с ведущими нулями, даты и смешанные валюты.
    """
    if not pd.api.types.is_object_dtype(series) and not pd.api.types.is_string_dtype(series):
        return series

    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return series

    if non_null.str.startswith("+").any():
        return series
    if non_null.str.match(_LEADING_ZERO_CODE_RE).any():
        return series
    if non_null.str.contains(_MULTI_DOT_OR_DATE_RE, regex=True).any():
        return series

    currencies_found = set("".join(non_null.str.findall(_CURRENCY_SYMBOLS_RE).sum()))
    if len(currencies_found) > 1:
        return series

    cleaned = non_null.str.replace(_CURRENCY_SPACE_RE, "", regex=True).str.replace(",", ".", regex=False)

    int_parts = cleaned.str.lstrip("-").str.split(".").str[0]
    if (int_parts.str.len() > 12).any():
        return series

    numeric = pd.to_numeric(cleaned, errors="coerce")
    if numeric.notna().mean() >= 0.8:
        full_cleaned = (
            series.astype(str)
            .str.strip()
            .str.replace(_CURRENCY_SPACE_RE, "", regex=True)
            .str.replace(",", ".", regex=False)
        )
        return pd.to_numeric(full_cleaned, errors="coerce")
    return series


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет пустые строки/колонки, обрезает пробелы, убирает дубликаты и чистит числа."""
    if df.empty:
        return df

    cleaned = df.dropna(axis=0, how="all").dropna(axis=1, how="all").copy()
    if cleaned.empty:
        return cleaned

    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned = _normalize_columns(cleaned)
    for col in cleaned.columns:
        cleaned[col] = _clean_numeric_series(cleaned[col])
    for col in cleaned.columns:
        if any(k in col for k in ("date", "time", "created", "delivered", "дата", "время")):
            raw_series = cleaned[col].astype("string").str.strip()
            parsed_dt = pd.to_datetime(raw_series, format="mixed", dayfirst=True, errors="coerce")
            still_missing = parsed_dt.isna() & raw_series.notna() & (raw_series != "")
            if still_missing.any():
                parsed_dt = parsed_dt.fillna(
                    pd.to_datetime(raw_series, format="%d.%m.%Y %H:%M", errors="coerce")
                )
            if parsed_dt.notna().mean() >= 0.6:
                cleaned[col] = parsed_dt.dt.strftime("%Y-%m-%d %H:%M:%S")

    return cleaned



def _load_structured_to_frames(file_meta: InputFileMeta) -> list[tuple[str, pd.DataFrame]]:
    """Читает файл формата таблицы и возвращает список (логическое_имя_таблицы, DataFrame)."""
    path = Path(file_meta.path)
    ext = file_meta.extension.lower()
    base_stem = _sanitize_identifier(path.stem, "table")

    if ext == ".csv":
        return [(base_stem, _read_csv_smart(path))]
    if ext == ".tsv":
        return [(base_stem, _read_csv_smart(path, default_sep="\t"))]
    if ext == ".xlsx":
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        visible_sheets = [ws.title for ws in wb.worksheets if ws.sheet_state == "visible"]
        wb.close()
        frames: list[tuple[str, pd.DataFrame]] = []
        for sheet in visible_sheets:
            df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl", dtype=str)
            t_name = base_stem if len(visible_sheets) == 1 else f"{base_stem}_{_sanitize_identifier(sheet, 'sheet')}"
            frames.append((t_name, df))
        return frames
    if ext == ".json":
        raw_obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw_obj, list):
            return [(base_stem, pd.json_normalize(raw_obj))]
        if isinstance(raw_obj, dict):
            list_keys = [k for k, v in raw_obj.items() if isinstance(v, list)]
            if list_keys:
                return [
                    (f"{base_stem}_{_sanitize_identifier(k, 'items')}", pd.json_normalize(raw_obj[k]))
                    for k in list_keys
                ]
            return [(base_stem, pd.json_normalize([raw_obj]))]
    if ext in {".yaml", ".yml"}:
        raw_obj = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw_obj, list):
            return [(base_stem, pd.json_normalize(raw_obj))]
        if isinstance(raw_obj, dict):
            return [(base_stem, pd.json_normalize([raw_obj]))]
    if ext == ".xml":
        return [(base_stem, pd.read_xml(path))]

    raise TableIngestError(f"Неподдерживаемый табличный формат: {ext}")


def ingest_tables_to_sqlite(
    project_id: str,
    table_files: list[InputFileMeta],
) -> tuple[str | None, list[TableSummary], list[str]]:
    """
    Очищает все табличные файлы проекта и сохраняет их в outputs/{project_id}/data.db.
    Возвращает: (путь_к_sqlite_или_None, список_схем_таблиц, заметки_об_ошибках_или_пропусках).
    """
    if not table_files:
        return None, [], []

    project_dir = get_project_dir(project_id, create=True)
    db_path = (project_dir / "data.db").resolve()
    summaries: list[TableSummary] = []
    notes: list[str] = []
    used_names: set[str] = set()

    with sqlite3.connect(str(db_path)) as conn:
        for f_meta in table_files:
            try:
                raw_frames = _load_structured_to_frames(f_meta)
            except Exception as exc:
                notes.append(f"Не удалось прочитать таблицу {f_meta.filename}: {exc}")
                continue

            for raw_table_name, raw_df in raw_frames:
                before_rows = len(raw_df.dropna(axis=0, how="all"))
                cleaned_df = clean_dataframe(raw_df)
                if cleaned_df.empty:
                    notes.append(f"Таблица из {f_meta.filename} ({raw_table_name}) оказалась пустой после очистки.")
                    continue
                dropped_dups = before_rows - len(cleaned_df)
                if dropped_dups > 0:
                    notes.append(f"Из таблицы {raw_table_name} ({f_meta.filename}) удалено полных дубликатов строк: {dropped_dups}.")
                cleaned_df = clean_dataframe(raw_df)
                if cleaned_df.empty:
                    notes.append(f"Таблица из {f_meta.filename} ({raw_table_name}) оказалась пустой после очистки.")
                    continue

                table_name = raw_table_name
                suffix = 1
                while table_name in used_names:
                    table_name = f"{raw_table_name}_{suffix}"
                    suffix += 1
                used_names.add(table_name)

                cleaned_df.to_sql(table_name, conn, if_exists="replace", index=False)

                sample_df = cleaned_df.head(3).where(pd.notna(cleaned_df.head(3)), None)
                col_types = {str(col): str(dtype) for col, dtype in cleaned_df.dtypes.items()}
                summaries.append(
                    TableSummary(
                        table_name=table_name,
                        source_file=f_meta.filename,
                        columns=[str(c) for c in cleaned_df.columns],
                        column_types=col_types,
                        row_count=int(len(cleaned_df)),
                        sample_rows=sample_df.to_dict(orient="records"),
                    )
                )

    if not summaries:
        if db_path.exists():
            db_path.unlink(missing_ok=True)
        return None, [], notes

    return str(db_path), summaries, notes


def execute_readonly_sql(
    db_path: str,
    query: str,
    max_rows: int = 100,
) -> str:
    """
    Выполняет безопасный SELECT-запрос к проектной SQLite-базе в режиме только для чтения
    и возвращает результат в компактном CSV-формате.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        raise TableIngestError("Пустой SQL-запрос.")
    if ";" in clean_query.rstrip(";"):
        raise TableIngestError("Запрещено выполнять несколько SQL-инструкций за один вызов.")
    clean_query = clean_query.rstrip(";").strip()

    lowered = clean_query.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise TableIngestError("Разрешены только запросы SELECT / WITH.")
    if _SQL_FORBIDDEN_RE.search(clean_query):
        raise TableIngestError("Обнаружены запрещённые SQL-ключевые слова.")

    resolved_db = Path(db_path).resolve()
    if not resolved_db.is_file():
        raise TableIngestError("Файл SQLite-базы проекта не найден.")

    ro_uri = f"file:{quote(str(resolved_db))}?mode=ro"
    with sqlite3.connect(ro_uri, uri=True) as conn:
        df = pd.read_sql_query(clean_query, conn)

    truncated = False
    if len(df) > max_rows:
        df = df.head(max_rows)
        truncated = True

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    csv_text = buf.getvalue().strip()
    if truncated:
        csv_text += "\n# Показаны первые " + str(max_rows) + " строк результата"
    return csv_text
