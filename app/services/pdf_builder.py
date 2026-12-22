from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

_FONTS_REGISTERED = False
_FONT_REGULAR = "DejaVuSans"
_FONT_BOLD = "DejaVuSans-Bold"
_FONT_MONO = "DejaVuSansMono"

_IMG_RE = re.compile(r"^!\[(?P<alt>.*?)\]\((?P<src>[^)\s]+)\)\s*$")
_BOLD_ITALIC_RE = re.compile(r"\*\*\*(.+?)\*\*\*")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_CODE_INLINE_RE = re.compile(r"`([^`]+)`")


def _ensure_cyrillic_fonts() -> tuple[str, str, str]:
    """Регистрирует шрифты DejaVuSans и DejaVuSansMono из комплекта matplotlib для кириллицы."""
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return _FONT_REGULAR, _FONT_BOLD, _FONT_MONO

    mpl_fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    reg_path = mpl_fonts / "DejaVuSans.ttf"
    bold_path = mpl_fonts / "DejaVuSans-Bold.ttf"
    mono_path = mpl_fonts / "DejaVuSansMono.ttf"

    if reg_path.is_file() and bold_path.is_file():
        pdfmetrics.registerFont(TTFont(_FONT_REGULAR, str(reg_path)))
        pdfmetrics.registerFont(TTFont(_FONT_BOLD, str(bold_path)))
        if mono_path.is_file():
            pdfmetrics.registerFont(TTFont(_FONT_MONO, str(mono_path)))
            mono_name = _FONT_MONO
        else:
            mono_name = _FONT_REGULAR
        _FONTS_REGISTERED = True
        return _FONT_REGULAR, _FONT_BOLD, mono_name

    return "Helvetica", "Helvetica-Bold", "Courier"


def _format_inline_markup(text: str, font_mono: str = _FONT_MONO) -> str:
    """Экранирует HTML и переводит базовый Markdown (**жирный**, *курсив*, `код`) в теги ReportLab."""
    escaped = html.escape(text, quote=False)
    escaped = _CODE_INLINE_RE.sub(rf'<font name="{font_mono}">\1</font>', escaped)
    escaped = _BOLD_ITALIC_RE.sub(r"<b><i>\1</i></b>", escaped)
    escaped = _BOLD_RE.sub(r"<b>\1</b>", escaped)
    escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)
    return escaped

def _build_table_flowable(
    table_lines: list[str],
    font_reg: str,
    font_bold: str,
    font_mono: str,
    max_width: float,
) -> Table | None:
    """Превращает блок строк Markdown-таблицы в объект Table ReportLab с умной шириной колонок."""
    parsed_rows: list[list[str]] = []
    for idx, raw_line in enumerate(table_lines):
        stripped = raw_line.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        if idx == 1 and all(set(c) <= {"-", ":", " "} for c in cells if c):
            continue
        parsed_rows.append(cells)

    if not parsed_rows:
        return None

    col_count = max(len(r) for r in parsed_rows)
    normalized = [r + [""] * (col_count - len(r)) for r in parsed_rows]
    normalized[0] = [h.replace("_", " ") for h in normalized[0]]

    is_wide = col_count >= 6
    f_size = 7.0 if is_wide else 8.5
    leading = 9.0 if is_wide else 11.0
    h_pad = 2.5 if is_wide else 5.0

    cell_style = ParagraphStyle("TableCell", fontName=font_reg, fontSize=f_size, leading=leading)
    head_style = ParagraphStyle("TableHead", fontName=font_bold, fontSize=f_size, leading=leading, textColor=colors.white)

    flow_rows: list[list[Paragraph]] = []
    for r_idx, row in enumerate(normalized):
        style = head_style if r_idx == 0 else cell_style
        flow_rows.append([Paragraph(_format_inline_markup(cell, font_mono), style) for cell in row])

    weights: list[float] = []
    for c_idx in range(col_count):
        max_len = max((len(row[c_idx]) for row in normalized), default=4)
        effective_len = max_len + 4 if max_len <= 16 else min(max_len, 28)
        weights.append(float(max(6, effective_len)))

    total_w = sum(weights) or 1.0
    col_widths = [max_width * (w / total_w) for w in weights]

    tbl = Table(flow_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), h_pad),
                ("RIGHTPADDING", (0, 0), (-1, -1), h_pad),
            ]
        )
    )
    return tbl


def build_pdf_from_markdown(
    markdown_text: str,
    output_pdf_path: str | Path,
    base_dir: str | Path | None = None,
) -> Path:
    """
    Конвертирует итоговый Markdown-документ в PDF с поддержкой кириллицы, таблиц и графиков.
    Возвращает Path созданного PDF-файла.
    """
    target = Path(output_pdf_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    assets_root = Path(base_dir).resolve() if base_dir else target.parent

    font_reg, font_bold, font_mono = _ensure_cyrillic_fonts()
    base_styles = getSampleStyleSheet()

    styles = {
        "h1": ParagraphStyle("DocH1", parent=base_styles["Heading1"], fontName=font_bold, fontSize=16, leading=20, spaceBefore=10, spaceAfter=8, textColor=colors.HexColor("#0f172a")),
        "h2": ParagraphStyle("DocH2", parent=base_styles["Heading2"], fontName=font_bold, fontSize=13, leading=17, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1e293b")),
        "h3": ParagraphStyle("DocH3", parent=base_styles["Heading3"], fontName=font_bold, fontSize=11, leading=14, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#334155")),
        "body": ParagraphStyle("DocBody", parent=base_styles["BodyText"], fontName=font_reg, fontSize=10, leading=14, spaceAfter=6, textColor=colors.HexColor("#1e293b")),
        "bullet": ParagraphStyle("DocBullet", parent=base_styles["BodyText"], fontName=font_reg, fontSize=10, leading=14, leftIndent=14, spaceAfter=4),
        "caption": ParagraphStyle("DocCaption", parent=base_styles["BodyText"], fontName=font_reg, fontSize=8.5, leading=11, alignment=1, textColor=colors.HexColor("#64748b"), spaceAfter=8),
        "code": ParagraphStyle("DocCode", fontName=font_mono, fontSize=8, leading=10.5, backColor=colors.HexColor("#f1f5f9"), leftIndent=6, rightIndent=6),
    }

    page_w, page_h = A4
    usable_width = page_w - 36 * mm
    max_img_height = page_h - 55 * mm
    flowables: list[Any] = []

    lines = markdown_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            flowables.append(KeepTogether([Preformatted("\n".join(code_lines), styles["code"]), Spacer(1, 4 * mm)]))
            continue

        if stripped.startswith("|") and "|" in stripped[1:]:
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            tbl = _build_table_flowable(tbl_lines, font_reg, font_bold, font_mono, usable_width)
            if tbl is not None:
                flowables.append(tbl)
                flowables.append(Spacer(1, 4 * mm))
            continue

        img_match = _IMG_RE.match(stripped)
        if img_match:
            alt_text = img_match.group("alt") or "График"
            rel_src = img_match.group("src")
            img_path = (assets_root / rel_src).resolve()
            if img_path.parent == assets_root and img_path.is_file() and img_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                img = Image(str(img_path))
                orig_w = float(img.drawWidth or usable_width)
                orig_h = float(img.drawHeight or max_img_height)
                scale = min(1.0, usable_width / orig_w, max_img_height / orig_h)
                img.drawWidth = orig_w * scale
                img.drawHeight = orig_h * scale
                flowables.append(img)
                flowables.append(Paragraph(_format_inline_markup(alt_text, font_mono), styles["caption"]))
            i += 1
            continue

        if stripped.startswith("### "):
            flowables.append(Paragraph(_format_inline_markup(stripped[4:], font_mono), styles["h3"]))
        elif stripped.startswith("## "):
            flowables.append(Paragraph(_format_inline_markup(stripped[3:], font_mono), styles["h2"]))
        elif stripped.startswith("# "):
            flowables.append(Paragraph(_format_inline_markup(stripped[2:], font_mono), styles["h1"]))
        elif stripped.startswith(("- ", "* ")):
            flowables.append(Paragraph(f"• {_format_inline_markup(stripped[2:], font_mono)}", styles["bullet"]))
        elif re.match(r"^\d+\.\s+", stripped):
            flowables.append(Paragraph(_format_inline_markup(stripped, font_mono), styles["bullet"]))
        else:
            next_idx = i + 1
            while next_idx < len(lines) and not lines[next_idx].strip():
                next_idx += 1
            next_is_table = next_idx < len(lines) and lines[next_idx].lstrip().startswith("|")
            p_style = (
                ParagraphStyle("DocBodyKeep", parent=styles["body"], keepWithNext=True)
                if next_is_table
                else styles["body"]
            )
            flowables.append(Paragraph(_format_inline_markup(stripped, font_mono), p_style))

        i += 1

    if not flowables:
        flowables.append(Paragraph("Документ не содержит текстового содержимого.", styles["body"]))

    doc = SimpleDocTemplate(
        str(target),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )
    doc.build(flowables)
    return target
