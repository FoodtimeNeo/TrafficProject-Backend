#!/usr/bin/env python3
"""Build formatted DOCX versions of the two risk experiment reports.

The Markdown files remain the source of truth.  This script renders the
restricted Markdown subset used by those reports (headings, paragraphs,
bullets, numbered lists, pipe tables, images, inline code, bold/italic text,
links and fenced code) into a styled Word document.

Dependencies: python-docx, Pillow.  This is a report-building utility, not a
runtime dependency of the backend.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor
from docx.enum.style import WD_STYLE_TYPE
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
REPORTS = [
    (ROOT / "docs" / "EXPERIMENT_REPORT_REALTIME_RISK.md", ROOT / "docs" / "EXPERIMENT_REPORT_REALTIME_RISK.docx"),
    (ROOT / "docs" / "EXPERIMENT_REPORT_ROAD_RISK.md", ROOT / "docs" / "EXPERIMENT_REPORT_ROAD_RISK.docx"),
]
TEXT_WIDTH_CM = 17.0
INLINE_RE = re.compile(
    r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|\*[^*]+\*)"
)
NUMBERED_RE = re.compile(r"^(\d+)[.)]\s+(.*)$")
IMAGE_RE = re.compile(r"^!\[(.*?)\]\((.+?)\)\s*$")


def set_east_asia(style_or_run, font_name: str) -> None:
    element = style_or_run.element if hasattr(style_or_run, "element") else style_or_run._r
    rpr = element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)


def set_font(style, name: str, east_asia: str, size: float, *, bold: bool | None = None, color: str | None = None) -> None:
    style.font.name = name
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color:
        style.font.color.rgb = RGBColor.from_string(color)
    set_east_asia(style, east_asia)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:shd")):
        tc_pr.remove(old)
    shade = OxmlElement("w:shd")
    shade.set(qn("w:val"), "clear")
    shade.set(qn("w:color"), "auto")
    shade.set(qn("w:fill"), fill)
    tc_pr.append(shade)


def shade_paragraph(paragraph, fill: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:val"), "clear")
    shade.set(qn("w:color"), "auto")
    shade.set(qn("w:fill"), fill)
    p_pr.append(shade)


def add_bottom_border(paragraph, color: str = "1F4E79", size: str = "8") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    p_pr.append(borders)


def add_page_field(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run("第 ")
    begin_run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin_run._r.append(begin)
    instr_run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    instr_run._r.append(instr)
    separate_run = paragraph.add_run()
    separator = OxmlElement("w:fldChar")
    separator.set(qn("w:fldCharType"), "separate")
    separate_run._r.append(separator)
    paragraph.add_run("1")
    end_run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    end_run._r.append(end)
    paragraph.add_run(" 页")


def add_hyperlink(paragraph, text: str, url: str) -> None:
    part = paragraph.part
    rel_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    run.append(rpr)
    text_el = OxmlElement("w:t")
    text_el.set(qn("xml:space"), "preserve")
    text_el.text = text
    run.append(text_el)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def add_inline_text(paragraph, text: str) -> None:
    position = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > position:
            paragraph.add_run(text[position : match.start()])
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            set_east_asia(run, "宋体")
        elif token.startswith("["):
            link_match = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token)
            label, url = link_match.group(1), link_match.group(2)
            if url.startswith(("http://", "https://")):
                add_hyperlink(paragraph, label, url)
            else:
                paragraph.add_run(label)
        elif token.startswith("*") and token.endswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            paragraph.add_run(token)
        position = match.end()
    if position < len(text):
        paragraph.add_run(text[position:])


def add_heading(doc: Document, text: str, level: int) -> None:
    paragraph = doc.add_paragraph(style=f"Heading {min(max(level, 1), 3)}")
    add_inline_text(paragraph, text)
    for run in paragraph.runs:
        run.bold = True
        run.font.color.rgb = RGBColor.from_string("1F4E79")


def parse_table(lines: list[str]) -> tuple[list[str], list[str], list[list[str]]]:
    rows = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        rows.append([cell.strip() for cell in stripped.split("|")])
    header = rows[0]
    alignments = []
    for cell in rows[1]:
        left = cell.startswith(":")
        right = cell.endswith(":")
        alignments.append("center" if left and right else "right" if right else "left")
    return header, alignments, rows[2:]


def add_table(doc: Document, header: list[str], alignments: list[str], data: list[list[str]]) -> None:
    n_columns = len(header)
    header = header + [""] * (n_columns - len(header))
    cleaned_data = []
    for row in data:
        row = row + [""] * (n_columns - len(row))
        cleaned_data.append(row[:n_columns])
    table = doc.add_table(rows=1, cols=n_columns)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = [max(8, max(len(re.sub(r"[*`]", "", cell)) for cell in column)) for column in zip(header, *cleaned_data)]
    total = float(sum(widths)) or 1.0
    widths_cm = [TEXT_WIDTH_CM * width / total for width in widths]
    if n_columns <= 6 and widths_cm[0] < 2.4:
        deficit = 2.4 - widths_cm[0]
        remaining = sum(widths_cm[1:]) or 1.0
        widths_cm = [2.4] + [width - deficit * width / remaining for width in widths_cm[1:]]
    for index, width in enumerate(widths_cm):
        table.columns[index].width = Cm(width)
    for row_index, values in enumerate([header] + cleaned_data):
        row = table.rows[0] if row_index == 0 else table.add_row()
        for column_index, value in enumerate(values):
            cell = row.cells[column_index]
            cell.width = Cm(widths_cm[column_index])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            alignment = alignments[column_index] if column_index < len(alignments) else "left"
            paragraph.alignment = {
                "right": WD_ALIGN_PARAGRAPH.RIGHT,
                "center": WD_ALIGN_PARAGRAPH.CENTER,
                "left": WD_ALIGN_PARAGRAPH.LEFT,
            }[alignment]
            add_inline_text(paragraph, value)
            for run in paragraph.runs:
                run.font.size = Pt(9)
                if row_index == 0:
                    run.bold = True
            if row_index == 0:
                shade_cell(cell, "D9EAF7")
            elif row_index % 2 == 0:
                shade_cell(cell, "F5F8FC")
    header_row = table.rows[0]
    tr_pr = header_row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)
    doc.add_paragraph()


def add_image(doc: Document, alt: str, path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    with Image.open(path) as image:
        width_px, _ = image.size
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    width_cm = 15.5
    paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
    caption = doc.add_paragraph(style="Caption")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.add_run(alt)


def add_code_block(doc: Document, lines: list[str]) -> None:
    paragraph = doc.add_paragraph(style="Code Block")
    for index, line in enumerate(lines):
        if index:
            paragraph.add_run().add_break()
        paragraph.add_run(line)
    shade_paragraph(paragraph, "F2F4F7")


def is_block_start(line: str, next_line: str = "") -> bool:
    stripped = line.strip()
    return bool(
        not stripped
        or stripped.startswith(("#", "|", "![", "```", ">", "- ", "* "))
        or NUMBERED_RE.match(stripped)
        or (stripped.startswith("|") and next_line.strip().startswith("|"))
    )


def add_list_item(doc: Document, text: str, *, numbered: int | None = None) -> None:
    if numbered is None:
        paragraph = doc.add_paragraph(style="List Bullet")
        add_inline_text(paragraph, text)
    else:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.63)
        paragraph.paragraph_format.first_line_indent = Cm(-0.63)
        paragraph.add_run(f"{numbered}. ")
        add_inline_text(paragraph, text)


def configure_document(doc: Document, title: str) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)
    section.different_first_page_header_footer = True

    set_font(doc.styles["Normal"], "Times New Roman", "宋体", 10.5, color="000000")
    doc.styles["Normal"].paragraph_format.line_spacing = 1.25
    doc.styles["Normal"].paragraph_format.space_after = Pt(4)
    set_font(doc.styles["Heading 1"], "Microsoft YaHei", "微软雅黑", 15, bold=True, color="1F4E79")
    set_font(doc.styles["Heading 2"], "Microsoft YaHei", "微软雅黑", 12.5, bold=True, color="1F4E79")
    set_font(doc.styles["Heading 3"], "Microsoft YaHei", "微软雅黑", 11.5, bold=True, color="1F4E79")
    for name in ["Heading 1", "Heading 2", "Heading 3"]:
        doc.styles[name].paragraph_format.keep_with_next = True
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(18)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(8)
    doc.styles["Heading 2"].paragraph_format.space_before = Pt(12)
    doc.styles["Heading 2"].paragraph_format.space_after = Pt(5)
    doc.styles["Heading 3"].paragraph_format.space_before = Pt(10)
    doc.styles["Heading 3"].paragraph_format.space_after = Pt(4)
    set_font(doc.styles["Title"], "Microsoft YaHei", "微软雅黑", 21, bold=True, color="1F4E79")
    set_font(doc.styles["Caption"], "Times New Roman", "宋体", 9, color="555555")
    doc.styles["Caption"].font.italic = True
    doc.styles["List Bullet"].font.size = Pt(10.5)

    if "Code Block" not in [style.name for style in doc.styles]:
        code_style = doc.styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
        code_style.base_style = doc.styles["Normal"]
        code_style.font.name = "Consolas"
        code_style.font.size = Pt(8.5)
        set_east_asia(code_style, "宋体")
        code_style.paragraph_format.space_before = Pt(2)
        code_style.paragraph_format.space_after = Pt(4)
        code_style.paragraph_format.line_spacing = 1.0

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header_run = header.add_run("TrafficProject-Backend · 风险模块实验报告")
    header_run.font.size = Pt(8.5)
    header_run.font.color.rgb = RGBColor.from_string("777777")
    footer = section.footer.paragraphs[0]
    add_page_field(footer)

    doc.core_properties.title = title
    doc.core_properties.subject = "TrafficProject-Backend 风险模块实验报告"
    doc.core_properties.author = "TrafficProject-Backend"


def read_report(md_path: Path) -> tuple[str, list[str], list[str]]:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    title = md_path.stem
    h1_index = next((i for i, line in enumerate(lines) if line.startswith("# ")), None)
    h2_index = next((i for i, line in enumerate(lines) if line.startswith("## ")), len(lines))
    if h1_index is not None:
        title = lines[h1_index][2:].strip()
        metadata = [line.strip() for line in lines[h1_index + 1 : h2_index] if line.strip()]
    else:
        metadata = []
    return title, metadata, lines[h2_index:]


def add_cover(doc: Document, title: str, metadata: list[str]) -> None:
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(90)
    label = doc.add_paragraph()
    label.alignment = WD_ALIGN_PARAGRAPH.CENTER
    label_run = label.add_run("TrafficProject-Backend · 风险模块")
    label_run.font.size = Pt(11)
    label_run.font.color.rgb = RGBColor.from_string("777777")
    title_paragraph = doc.add_paragraph(style="Title")
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if "：" in title:
        first, second = title.split("：", 1)
        title_paragraph.add_run(f"{first}：")
        title_paragraph.add_run().add_break()
        title_paragraph.add_run(second)
    else:
        add_inline_text(title_paragraph, title)
    add_bottom_border(title_paragraph)
    for line in metadata:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(3)
        add_inline_text(paragraph, line)
    doc.add_page_break()


def convert(md_path: Path, docx_path: Path) -> None:
    title, metadata, body = read_report(md_path)
    doc = Document()
    configure_document(doc, title)
    add_cover(doc, title, metadata)

    index = 0
    while index < len(body):
        line = body[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith("```"):
            code_lines: list[str] = []
            index += 1
            while index < len(body) and not body[index].strip().startswith("```"):
                code_lines.append(body[index])
                index += 1
            index += 1
            add_code_block(doc, code_lines)
            continue
        if stripped.startswith("## "):
            add_heading(doc, stripped[3:].strip(), 1)
            index += 1
            continue
        if stripped.startswith("### "):
            add_heading(doc, stripped[4:].strip(), 2)
            index += 1
            continue
        if stripped.startswith("#### "):
            add_heading(doc, stripped[5:].strip(), 3)
            index += 1
            continue
        image_match = IMAGE_RE.match(stripped)
        if image_match:
            add_image(doc, image_match.group(1), md_path.parent / image_match.group(2))
            index += 1
            continue
        if stripped.startswith("|") and index + 1 < len(body) and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", body[index + 1]):
            table_lines = []
            while index < len(body) and body[index].strip().startswith("|"):
                table_lines.append(body[index])
                index += 1
            header, alignments, data = parse_table(table_lines)
            add_table(doc, header, alignments, data)
            continue
        numbered = NUMBERED_RE.match(stripped)
        if numbered:
            add_list_item(doc, numbered.group(2), numbered=int(numbered.group(1)))
            index += 1
            continue
        if stripped.startswith(("- ", "* ")):
            add_list_item(doc, stripped[2:].strip())
            index += 1
            continue
        if stripped.startswith(">"):
            quoted = stripped.lstrip(">").strip()
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.6)
            paragraph.paragraph_format.right_indent = Cm(0.6)
            add_inline_text(paragraph, quoted)
            index += 1
            continue
        paragraph_lines = [stripped]
        index += 1
        while index < len(body):
            next_line = body[index].strip()
            if is_block_start(next_line, body[index + 1] if index + 1 < len(body) else ""):
                break
            paragraph_lines.append(next_line)
            index += 1
        paragraph = doc.add_paragraph()
        add_inline_text(paragraph, " ".join(paragraph_lines))

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)
    print(f"Wrote {docx_path}")


def main() -> None:
    for md_path, docx_path in REPORTS:
        convert(md_path, docx_path)


if __name__ == "__main__":
    main()
