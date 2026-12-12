"""Word questionnaire: one unit per question, with its instructions and answer options.

Questions are paragraphs in the document's question style (auto-numbered by Word, so
the number is not in the text). They are numbered here in document order, which
matches the questionnaire's own numbering (its filter instructions refer to e.g. Q16).
Screening items with a printed code (V4., N5., ...) keep that code.
"""

from __future__ import annotations

import re
from pathlib import Path

import docx
from docx.oxml.ns import qn

from ..models import ChartData, SourceInfo, Unit

CODE = re.compile(r"^([A-Z]{1,2}\d{1,3})\.\s*")


def _text(el) -> str:
    return " ".join("".join(t.text or "" for t in el.iter(qn("w:t"))).split())


def _style(doc, p_el) -> str:
    ps = p_el.find(qn("w:pPr"))
    if ps is None or ps.find(qn("w:pStyle")) is None:
        return "Normal"
    sid = ps.find(qn("w:pStyle")).get(qn("w:val"))
    try:
        return doc.styles.get_by_id(sid, 1).name  # 1 = paragraph style
    except Exception:  # noqa: BLE001
        return sid or "Normal"


def _is_bold(p_el) -> bool:
    runs = [r for r in p_el.iter(qn("w:r")) if _text(r)]
    if not runs:
        return False
    for r in runs:
        rpr = r.find(qn("w:rPr"))
        b = rpr.find(qn("w:b")) if rpr is not None else None
        if b is None or b.get(qn("w:val")) in ("0", "false"):
            return False
    return True


def _table_md(tbl) -> str:
    rows = []
    for tr in tbl.iter(qn("w:tr")):
        cells = [_text(tc).replace("|", "/") for tc in tr.iter(qn("w:tc"))]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    first_is_header = (
        ncol > 2
        and len(rows) > 1
        and sum(1 for c in rows[0] if c) >= ncol - 1
        and not any(re.fullmatch(r"-?\d+", c) for c in rows[0])
    )
    if first_is_header:  # grid question: first row holds the answer scale
        header, body = rows[0], rows[1:]
    else:  # plain answer-option list: add a neutral header
        header, body = (["Answer option", "Code"] + [""] * (ncol - 2))[:ncol], rows
    return "\n".join(
        ["| " + " | ".join(header) + " |", "|" + " --- |" * ncol] + ["| " + " | ".join(r) + " |" for r in body]
    )


def extract_docx(path: Path, src: SourceInfo) -> list[Unit]:
    d = docx.Document(str(path))
    units: list[Unit] = []
    section = "Introduction and screening"
    qn_counter = 0
    cur: dict | None = {"label": "Introduction", "title": "Introduction and screening", "num": 0,
                        "section": section, "lines": [], "tables": []}

    def flush():
        nonlocal cur
        if cur and (cur["lines"] or cur["tables"]):
            uid_num = cur["num"] if cur["num"] else 1000 + len(units)
            units.append(
                Unit(
                    id=f"{src.id}:question:{uid_num}" if cur["num"] else f"{src.id}:part:{len(units)}",
                    source_id=src.id,
                    loc_kind="question",
                    loc_num=cur["num"],
                    label=cur["label"],
                    title=cur["title"],
                    section=cur["section"],
                    text="\n".join(cur["lines"]),
                    charts=[ChartData(title=f"Answer options – {cur['label']}", markdown=t,
                                      provenance="table", kind="answer options") for t in cur["tables"]],
                    open_url=src.landing_url,
                )
            )
        cur = None

    for el in d.element.body.iterchildren():
        tag = el.tag.split("}")[1]
        if tag == "tbl":
            md = _table_md(el)
            if md and cur is not None:
                cur["tables"].append(md)
            elif md:
                cur = {"label": section, "title": section, "num": 0, "section": section, "lines": [], "tables": [md]}
            continue
        if tag != "p":
            continue
        text = _text(el)
        if not text:
            continue
        style = _style(d, el).lower()
        if style.startswith("section") or style.startswith("heading"):
            flush()
            section = text.rstrip(":")
            cur = {"label": section, "title": section, "num": 0, "section": section, "lines": [], "tables": []}
            continue
        code = CODE.match(text)
        if style == "quest" or (code and _is_bold(el)):
            flush()
            if code:
                label = code.group(1)
                qtext = text[code.end():]
                num = 0
            else:
                qn_counter += 1
                label = f"Q{qn_counter}"
                qtext = text
                num = qn_counter
            cur = {"label": label, "title": qtext, "num": num, "section": section,
                   "lines": [f"{label}. {qtext}"], "tables": []}
            continue
        if cur is None:
            cur = {"label": section, "title": section, "num": 0, "section": section, "lines": [], "tables": []}
        cur["lines"].append(text)
    flush()
    # stable, unique ids for non-numbered parts
    seen: set[str] = set()
    for i, u in enumerate(units):
        if u.id in seen or ":part:" in u.id:
            u.id = f"{src.id}:part:{i}"
        seen.add(u.id)
    return units
