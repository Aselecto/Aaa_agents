from __future__ import annotations

import ast
import io
import json
import math
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.services.ingest.tables import execute_readonly_sql
from app.services.storage import get_project_dir, sanitize_filename


class ComputeToolError(ValueError):
    """Ошибка выполнения вычислений, построения графика или сохранения артефакта."""


_ALLOWED_IMPORTS = frozenset({"math", "json", "statistics", "numpy", "np", "pandas", "pd"})
_FORBIDDEN_ATTRS = frozenset({
    "__subclasses__", "__bases__", "__globals__", "__builtins__", "__import__",
    "system", "popen", "exec", "eval", "open", "remove", "unlink", "rmdir", "rmtree",
    "to_csv", "to_excel", "to_sql", "to_json", "to_pickle", "to_parquet", "to_feather",
    "read_csv", "read_excel", "read_sql", "read_sql_query", "read_sql_table",
    "read_json", "read_pickle", "read_parquet", "read_table", "read_fwf",
    "load", "save", "savez", "savez_compressed", "fromfile", "tofile",
})
_FORBIDDEN_CALLS = frozenset({"exec", "eval", "compile", "open", "__import__", "input", "breakpoint"})


def _validate_sandbox_ast(code: str) -> None:
    """Проверяет Python-скрипт через AST: разрешает только вычисления и запрещает I/O и сеть."""
    code = "\n".join(
        line
        for line in code.splitlines()
        if not line.lstrip().startswith(("import matplotlib", "from matplotlib", "import seaborn", "from seaborn"))
    )
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ComputeToolError(f"Синтаксическая ошибка в сгенерированном Python-коде: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    raise ComputeToolError(f"Запрещённый импорт в песочнице: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                raise ComputeToolError(f"Запрещённый импорт в песочнице: {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS or node.attr.startswith("__"):
                raise ComputeToolError(f"Запрещённый доступ к атрибуту: {node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                raise ComputeToolError(f"Запрещённый вызов функции: {node.func.id}")


def load_sql_dataframe(db_path: str, query: str, max_rows: int = 5000) -> pd.DataFrame:
    """Выполняет безопасный SELECT-запрос через execute_readonly_sql и возвращает DataFrame."""
    csv_text = execute_readonly_sql(db_path, query, max_rows=max_rows)
    clean_lines = [line for line in csv_text.splitlines() if not line.startswith("#")]
    if not clean_lines:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO("\n".join(clean_lines)))


def calculate_template_operation(
    operation: Literal["share_percent", "growth_percent", "mean", "sum", "raw"],
    labels: list[str],
    values: list[float],
) -> tuple[list[str], list[list[Any]], dict[str, Any]]:
    """
    Выполняет типовые детерминированные расчёты над рядом (labels, values).
    Возвращает: (columns, rows, metrics_dict).
    """
    if not labels or not values or len(labels) != len(values):
        raise ComputeToolError("Некорректные или несовпадающие по длине списки меток и значений.")

    clean_vals = [float(v) for v in values]

    if operation == "share_percent":
        total = sum(clean_vals)
        if total == 0:
            raise ComputeToolError("Невозможно посчитать доли: сумма значений равна нулю.")
        shares = [round((v / total) * 100.0, 2) for v in clean_vals]
        cols = ["category", "value", "share_percent"]
        rows = [[lbl, val, sh] for lbl, val, sh in zip(labels, clean_vals, shares)]
        return cols, rows, {"total": round(total, 4), "count": len(clean_vals), "shares": dict(zip(labels, shares))}

    if operation == "growth_percent":
        if len(clean_vals) < 2:
            raise ComputeToolError("Для расчёта темпа роста нужно минимум 2 точки.")
        cols = ["period", "value", "growth_percent"]
        rows = []
        growths: list[float | None] = []
        for idx, (lbl, val) in enumerate(zip(labels, clean_vals)):
            if idx == 0 or clean_vals[idx - 1] == 0:
                rows.append([lbl, val, None])
                growths.append(None)
            else:
                g = round(((val - clean_vals[idx - 1]) / abs(clean_vals[idx - 1])) * 100.0, 2)
                rows.append([lbl, val, g])
                growths.append(g)
        first_v, last_v = clean_vals[0], clean_vals[-1]
        overall = round(((last_v - first_v) / abs(first_v)) * 100.0, 2) if first_v != 0 else None
        return cols, rows, {"overall_growth_percent": overall, "period_growths": growths}

    if operation == "mean":
        avg = round(sum(clean_vals) / len(clean_vals), 4)
        cols = ["category", "value", "diff_from_mean"]
        rows = [[lbl, val, round(val - avg, 4)] for lbl, val in zip(labels, clean_vals)]
        return cols, rows, {"mean": avg, "min": min(clean_vals), "max": max(clean_vals), "count": len(clean_vals)}

    if operation == "sum":
        total = round(sum(clean_vals), 4)
        cols = ["category", "value"]
        rows = [[lbl, val] for lbl, val in zip(labels, clean_vals)]
        return cols, rows, {"sum": total, "count": len(clean_vals)}

    cols = ["category", "value"]
    rows = [[lbl, val] for lbl, val in zip(labels, clean_vals)]
    return cols, rows, {"count": len(clean_vals), "sum": round(sum(clean_vals), 4)}

_ALLOWED_AGGS = {"sum", "mean", "min", "max", "count"}


def aggregate_sqlite_table(
    sqlite_db_path: str,
    table_name: str,
    group_by: str,
    aggregations: dict[str, str],
    live_schema: dict[str, list[str]] | None = None,
) -> tuple[list[str], list[list[Any]], dict[str, Any]]:
    """
    Декларативная группировка и агрегация по таблице SQLite без генерации Python-кода.
    `aggregations`: словарь вида {"order_total": "sum", "order_id": "count"}.
    Автоматически добавляет итоговые суммы/значения в `metrics`, чтобы Агент 4 не считал их сам.
    """
    if live_schema and table_name not in live_schema:
        raise ComputeToolError(
            f"Таблица '{table_name}' не найдена. Доступные таблицы и колонки: {live_schema}"
        )

    df = load_sql_dataframe(sqlite_db_path, f'SELECT * FROM "{table_name}"')
    available_cols = list(df.columns)

    requested_cols = [group_by, *aggregations.keys()]
    missing = [c for c in requested_cols if c not in available_cols]
    if missing:
        raise ComputeToolError(
            f"Колонки {missing} не найдены в таблице '{table_name}'. "
            f"Доступные колонки: {available_cols}"
        )

    agg_map: dict[str, str] = {}
    for col, func in aggregations.items():
        fn = func.strip().lower()
        if fn not in _ALLOWED_AGGS:
            raise ComputeToolError(
                f"Неподдерживаемая агрегация '{func}' для '{col}'. "
                f"Допустимые: {sorted(_ALLOWED_AGGS)}"
            )
        if fn != "count":
            df[col] = pd.to_numeric(df[col], errors="coerce")
        agg_map[col] = fn

    grouped = df.groupby(group_by, dropna=False, as_index=False).agg(agg_map)
    columns = [str(c) for c in grouped.columns]
    rows = grouped.where(pd.notna(grouped), None).values.tolist()

    metrics: dict[str, Any] = {"row_count": int(len(rows))}
    for col, fn in agg_map.items():
        numeric_col = pd.to_numeric(grouped[col], errors="coerce").dropna()
        if not numeric_col.empty:
            metrics[f"total_{col}"] = round(float(numeric_col.sum()), 4)
            if fn == "mean":
                metrics[f"avg_{col}"] = round(float(numeric_col.mean()), 4)

    return columns, rows, metrics

def _safe_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"Импорт модуля '{name}' запрещён в песочнице.")
    return __import__(name, globals, locals, fromlist, level)

def run_sandboxed_python(
    code: str,
    sqlite_db_path: str | None = None,
    live_schema: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """
    Выполняет короткий аналитический Python-скрипт в ограниченной песочнице.
    Скрипт получает helper `query_sql(sql) -> pd.DataFrame` и должен записать результат
    в словарь `result` с ключами `columns` (list[str]), `rows` (list[list]) и/или `metrics` (dict).
    """
    _validate_sandbox_ast(code)

    def _query_sql(sql: str) -> pd.DataFrame:
        if not sqlite_db_path:
            raise ComputeToolError("В проекте отсутствует SQLite-база для выполнения query_sql.")
        return load_sql_dataframe(sqlite_db_path, sql)

    safe_builtins = {
        "len": len, "sum": sum, "min": min, "max": max, "abs": abs, "round": round,
        "sorted": sorted, "enumerate": enumerate, "zip": zip, "range": range,
        "list": list, "dict": dict, "set": set, "tuple": tuple, "str": str,
        "int": int, "float": float, "bool": bool, "ValueError": ValueError,
        "__import__": _safe_import,
    }

    sandbox_globals: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "pd": pd,
        "np": np,
        "math": math,
        "json": json,
        "query_sql": _query_sql,
        "result": {},
    }

    try:
        exec(compile(code, "<agent3_sandbox>", "exec"), sandbox_globals, sandbox_globals)  # noqa: S102
    except ComputeToolError:
        raise
    except KeyError as exc:
        parts = [f"Обращение к несуществующей колонке: {exc}."]
        if "_x" not in str(exc) and "_y" not in str(exc):
            parts.append("После merge двух таблиц с одинаковыми именами колонок Pandas добавляет суффиксы '_x' и '_y'.")
        if live_schema:
            parts.append(f"Доступные таблицы и колонки: {live_schema}")
        raise ComputeToolError(" ".join(parts)) from exc
    except Exception as exc:
        hint = f" Доступные таблицы и колонки: {live_schema}" if live_schema else ""
        raise ComputeToolError(f"Ошибка при выполнении аналитического кода: {exc}.{hint}") from exc

    raw_res = sandbox_globals.get("result")
    res: dict[str, Any] = dict(raw_res) if isinstance(raw_res, dict) else {}

    # Поддержка формата, когда LLM пишет в отдельные переменные result_columns / result_rows / result_metrics
    if "columns" not in res and "result_columns" in sandbox_globals:
        res["columns"] = sandbox_globals["result_columns"]
    if "rows" not in res and "result_rows" in sandbox_globals:
        res["rows"] = sandbox_globals["result_rows"]
    if "metrics" not in res and "result_metrics" in sandbox_globals:
        res["metrics"] = sandbox_globals["result_metrics"]

    # Если LLM положила DataFrame в result_rows или result_df — конвертируем в обычные списки
    for df_key in ("result_df", "df", "result_rows", "rows"):
        candidate = sandbox_globals.get(df_key) if df_key in ("result_df", "df") else res.get(df_key)
        if isinstance(candidate, pd.DataFrame):
            res["columns"] = [str(c) for c in candidate.columns]
            res["rows"] = candidate.where(pd.notna(candidate), None).values.tolist()
            break

    return res


def render_chart_file(
    target_path: Path,
    chart_type: str,
    title: str,
    labels: list[str],
    values: list[float],
    x_label: str = "",
    y_label: str = "",
    series: dict[str, list[float]] | None = None,
) -> Path:
    """Строит график (одно- или многосерийный bar/line, либо pie) с поддержкой кириллицы и сохраняет в PNG или SVG."""
    if not labels or not values or len(labels) != len(values):
        raise ComputeToolError("Для построения графика нужны непустые списки меток и значений равной длины.")

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    active_series: dict[str, list[float]] = (
        {str(k): [float(x) for x in v] for k, v in series.items() if v}
        if series
        else {(y_label or "Значение"): [float(v) for v in values]}
    )
    series_count = len(active_series)
    x_positions = np.arange(len(labels), dtype=float)

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    try:
        if chart_type == "pie":
            clean_vals = next(iter(active_series.values()))
            if any(v < 0 for v in clean_vals) or sum(clean_vals) == 0:
                raise ComputeToolError("Круговая диаграмма не поддерживает отрицательные или нулевые суммы.")
            ax.pie(clean_vals, labels=labels, autopct="%1.1f%%", startangle=90)
            ax.axis("equal")

        elif chart_type == "line":
            for idx, (s_name, s_vals) in enumerate(active_series.items()):
                y_vals = s_vals[: len(labels)]
                x_slice = x_positions[: len(y_vals)]
                line_kwargs: dict[str, Any] = {"marker": "o", "linewidth": 2, "label": s_name}
                if series_count == 1 and idx == 0:
                    line_kwargs["color"] = "#2563eb"
                ax.plot(x_slice, y_vals, **line_kwargs)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.grid(True, linestyle="--", alpha=0.5)
            if x_label:
                ax.set_xlabel(x_label)
            if y_label:
                ax.set_ylabel(y_label)
            if series_count > 1:
                ax.legend()

        else:
            width = 0.6 if series_count == 1 else 0.8 / series_count
            for idx, (s_name, s_vals) in enumerate(active_series.items()):
                y_vals = s_vals[: len(labels)]
                x_slice = x_positions[: len(y_vals)]
                offset = 0.0 if series_count == 1 else (idx - (series_count - 1) / 2.0) * width
                bar_kwargs: dict[str, Any] = {"width": width, "label": s_name}
                if series_count == 1 and idx == 0:
                    bar_kwargs["color"] = "#2563eb"
                bars = ax.bar(x_slice + offset, y_vals, **bar_kwargs)
                ax.bar_label(bars, fmt="%g", padding=3, fontsize=7.5 if series_count > 1 else 8)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            if x_label:
                ax.set_xlabel(x_label)
            if y_label:
                ax.set_ylabel(y_label)
            if series_count > 1:
                ax.legend()

        ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
        if chart_type != "pie":
            ax.margins(y=0.18)
        fig.tight_layout()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(target_path), format=target_path.suffix.lstrip(".").lower())
    finally:
        plt.close(fig)

    return target_path


def save_computed_artifact(
    project_id: str,
    artifact_id: str,
    kind: Literal["table", "chart", "metrics"],
    fmt: Literal["csv", "xlsx", "png", "svg", "json"],
    title: str,
    columns: list[str] | None = None,
    rows: list[list[Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    chart_type: Literal["bar", "pie", "line"] = "bar",
    x_label: str = "",
    y_label: str = "",
) -> dict[str, Any]:
    """
    Сохраняет готовый артефакт Агента 3 в корень папки outputs/{project_id}
    и возвращает стандартизированные метаданные, совместимые с Агентом 4, Агентом 5 и main.py.
    """
    project_dir = get_project_dir(project_id, create=True)
    safe_base = sanitize_filename(f"{artifact_id}.{fmt}")
    target_path = (project_dir / safe_base).resolve()
    if target_path.parent != project_dir:
        raise ComputeToolError("Недопустимый путь для сохранения артефакта.")

    cols = columns or []
    data_rows = rows or []

    if kind == "chart" or fmt in {"png", "svg"}:
        if fmt not in {"png", "svg"}:
            raise ComputeToolError(f"Неподдерживаемый формат графика: {fmt}")
        if not data_rows or len(data_rows[0]) < 2:
            raise ComputeToolError("Для сохранения графика нужны минимум 2 колонки: метка и значение.")

        labels = [str(r[0]) for r in data_rows]
        series_map: dict[str, list[float]] = {}
        for col_idx in range(1, len(data_rows[0])):
            col_name = str(columns[col_idx]) if col_idx < len(columns) else f"series_{col_idx}"
            try:
                series_map[col_name] = [float(r[col_idx]) if r[col_idx] is not None else 0.0 for r in data_rows]
            except (ValueError, TypeError):
                continue

        if not series_map:
            raise ComputeToolError("В данных графика нет ни одной числовой колонки значений.")

        render_chart_file(
            target_path=target_path,
            chart_type=chart_type,
            title=title,
            labels=labels,
            values=next(iter(series_map.values())),
            series=series_map,
            x_label=x_label,
            y_label=y_label,
        )
    elif fmt == "csv":
        df = pd.DataFrame(data_rows, columns=cols if cols else None)
        df.to_csv(target_path, index=False, encoding="utf-8-sig")
    elif fmt == "xlsx":
        df = pd.DataFrame(data_rows, columns=cols if cols else None)
        df.to_excel(target_path, index=False, engine="openpyxl")
    elif fmt == "json":
        payload = metrics if metrics is not None else {"columns": cols, "rows": data_rows}
        target_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        raise ComputeToolError(f"Неподдерживаемый формат файла артефакта: {fmt}")

    return {
        "id": artifact_id,
        "kind": kind,
        "format": fmt,
        "title": title,
        "filename": target_path.name,
        "path": str(target_path),
        "columns": cols,
        "rows": data_rows,
        "metrics": metrics or {},
    }
