from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parent
DOCX_PATH = ROOT / "mmadl_fall_manuscript_v1.docx"
OUTPUT = ROOT / "render" / "docx_structure_audit.json"


def main():
    document = Document(DOCX_PATH)
    paragraphs = document.paragraphs
    text = "\n".join(paragraph.text for paragraph in paragraphs)
    references = [
        paragraph.text
        for paragraph in paragraphs
        if re.match(r"^\[\d+\]", paragraph.text.strip())
    ]
    title_paragraphs = [
        paragraph
        for paragraph in paragraphs
        if paragraph.style is not None and paragraph.style.name == "Title"
    ]
    tables = document.tables
    header_flags = []
    for table in tables:
        first_row = table.rows[0]
        tr_pr = first_row._tr.get_or_add_trPr()
        header_flags.append(tr_pr.find(qn("w:tblHeader")) is not None)

    errors = []
    if len(title_paragraphs) != 1:
        errors.append(f"Expected 1 title paragraph, found {len(title_paragraphs)}")
    if len(references) != 20:
        errors.append(f"Expected 20 references, found {len(references)}")
    if len(document.inline_shapes) != 3:
        errors.append(
            f"Expected 3 figures, found {len(document.inline_shapes)}"
        )
    if len(tables) != 2:
        errors.append(f"Expected 2 tables, found {len(tables)}")
    if [len(table.rows) for table in tables] != [8, 6]:
        errors.append(
            f"Unexpected table row counts: {[len(table.rows) for table in tables]}"
        )
    if not all(header_flags):
        errors.append("A table header row is not marked to repeat")
    if "`" in text:
        errors.append("Literal Markdown backticks remain in body text")
    if "[" not in text:
        errors.append("Citation markers appear to be missing")

    report = {
        "passed": not errors,
        "errors": errors,
        "paragraphs": len(paragraphs),
        "tables": len(tables),
        "table_rows": [len(table.rows) for table in tables],
        "repeat_header_rows": header_flags,
        "figures": len(document.inline_shapes),
        "references": len(references),
        "headings": [
            paragraph.text
            for paragraph in paragraphs
            if paragraph.text
            and (
                re.match(r"^\d+\s", paragraph.text)
                or re.match(r"^\d+\.\d+\s", paragraph.text)
                or paragraph.text in {"摘要", "参考文献", "数据可用性"}
            )
        ],
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
