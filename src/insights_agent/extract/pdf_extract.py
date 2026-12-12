"""PDF: page text, tables, and charts (vector drawings or images) read by the vision model."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import pymupdf

from ..models import ChartData, SourceInfo, Unit
from .vision import VisionReader, parse_readings

log = logging.getLogger(__name__)

MIN_DRAWINGS = 15  # vector paths on a page that suggest a chart
MIN_IMAGE_AREA = 0.05  # share of the page an image must cover to be a possible chart


def _glyph_unicode(font_bytes: bytes) -> dict[int, str]:
    """glyph id -> character, from the embedded font's own cmap and glyph names."""
    import io

    from fontTools import agl
    from fontTools.ttLib import TTFont

    try:
        f = TTFont(io.BytesIO(font_bytes), lazy=True)
        order = f.getGlyphOrder()
    except Exception:  # noqa: BLE001
        return {}
    by_name: dict[str, str] = {}
    try:
        for cp, gname in (f.getBestCmap() or {}).items():
            by_name.setdefault(gname, chr(cp))
    except Exception:  # noqa: BLE001
        pass
    out = {}
    for gid, gname in enumerate(order):
        ch = by_name.get(gname) or agl.toUnicode(gname)
        if ch and len(ch) == 1:
            out[gid] = ch
    return out


def _hex_to_str(h: str) -> str:
    b = bytes.fromhex(h)
    return b.decode("utf-16-be", errors="replace")


def _parse_tounicode(cmap: str) -> dict[int, str]:
    """Parse a ToUnicode CMap (bfchar, bfrange with offsets, bfrange with arrays)."""
    out: dict[int, str] = {}
    for block in re.findall(r"beginbfchar(.*?)endbfchar", cmap, flags=re.S):
        for src, dst in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]*)>", block):
            out[int(src, 16)] = _hex_to_str(dst)
    for block in re.findall(r"beginbfrange(.*?)endbfrange", cmap, flags=re.S):
        for lo, hi, rest in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(\[[^\]]*\]|<[0-9A-Fa-f]*>)", block):
            lo_i, hi_i = int(lo, 16), int(hi, 16)
            if rest.startswith("["):
                for i, dst in enumerate(re.findall(r"<([0-9A-Fa-f]*)>", rest)):
                    out[lo_i + i] = _hex_to_str(dst)
            else:
                base = bytes.fromhex(rest[1:-1])
                start = int.from_bytes(base, "big")
                for i, cid in enumerate(range(lo_i, hi_i + 1)):
                    out[cid] = (start + i).to_bytes(len(base), "big").decode("utf-16-be", errors="replace")
    return out


def _write_tounicode(mapping: dict[int, str]) -> str:
    items = sorted(mapping.items())
    body = []
    for i in range(0, len(items), 100):
        chunk = items[i : i + 100]
        body.append(f"{len(chunk)} beginbfchar")
        body += [f"<{cid:04X}> <{s.encode('utf-16-be').hex().upper()}>" for cid, s in chunk]
        body.append("endbfchar")
    return (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        + "\n".join(body)
        + "\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    )


def repair_tounicode(doc: pymupdf.Document) -> int:
    """Fix fonts whose ToUnicode map turns real glyphs into spaces.

    Some PDFs (e.g. the Georgia report) map glyphs such as "3" or "k" to U+0020 in
    the font's ToUnicode CMap, so "35%" is extracted as " 5%". The embedded font
    still names those glyphs ("three"), so the map can be corrected in memory before
    any text is read. Only entries that claim to be a space are changed.
    """
    fixed = 0
    seen: set[int] = set()
    for page in doc:
        for xref, _ext, ftype, _base, _name, enc in page.get_fonts(full=False):
            if xref in seen or ftype != "Type0" or "Identity" not in (enc or ""):
                continue
            seen.add(xref)
            kind, val = doc.xref_get_key(xref, "ToUnicode")
            if kind != "xref":
                continue
            tu_xref = int(val.split()[0])
            try:
                _n, _e, _t, font_bytes = doc.extract_font(xref)
            except Exception:  # noqa: BLE001
                continue
            gmap = _glyph_unicode(font_bytes)
            if not gmap:
                continue
            mapping = _parse_tounicode(doc.xref_stream(tu_xref).decode("latin-1"))
            changes = 0
            for cid, uni in list(mapping.items()):
                if uni == " " and gmap.get(cid, " ") != " ":
                    mapping[cid] = gmap[cid]
                    changes += 1
            if changes:
                doc.update_stream(tu_xref, _write_tounicode(mapping).encode("latin-1"))
                fixed += changes
    if fixed:
        log.info("repaired %d broken glyph mappings in PDF fonts", fixed)
    return fixed


def _norm_line(s: str) -> str:
    return re.sub(r"\d+", "#", s.strip().lower())


def _repeated_lines(doc: pymupdf.Document) -> set[str]:
    """Running headers/footers: lines (digits ignored) that repeat on many pages."""
    counts: Counter[str] = Counter()
    for page in doc:
        lines = {_norm_line(ln) for ln in page.get_text().splitlines() if ln.strip()}
        counts.update(lines)
    limit = max(3, int(doc.page_count * 0.3))
    return {ln for ln, c in counts.items() if c >= limit and len(ln) < 90}


def _printed_page_number(page: pymupdf.Page) -> str:
    label = page.get_label()
    if label:
        return label
    # a short number in the top or bottom band of the page
    h = page.rect.height
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        t = text.strip()
        if (y1 < h * 0.08 or y0 > h * 0.92) and re.fullmatch(r"\d{1,3}", t.split()[-1] if t else ""):
            return t.split()[-1]
    return ""


def _sections_by_page(doc: pymupdf.Document) -> dict[int, str]:
    toc = doc.get_toc(simple=True)  # [level, title, page]
    out: dict[int, str] = {}
    if not toc:
        return out
    entries = sorted(((p, " ".join(t.split())) for lvl, t, p in toc if lvl <= 2 and p > 0), key=lambda e: e[0])
    current = ""
    it = iter(entries)
    nxt = next(it, None)
    for pno in range(1, doc.page_count + 1):
        while nxt and nxt[0] <= pno:
            current = nxt[1]
            nxt = next(it, None)
        out[pno] = current
    return out


def _heading_sections(doc: pymupdf.Document) -> dict[int, str]:
    """Fallback when there is no outline: the largest-font line that looks like a heading."""
    sizes: Counter[float] = Counter()
    spans_by_page = []
    for page in doc:
        spans = []
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for sp in ln["spans"]:
                    t = sp["text"].strip()
                    if t:
                        sizes[round(sp["size"])] += len(t)
                        spans.append((round(sp["size"]), t, sp["flags"]))
        spans_by_page.append(spans)
    if not sizes:
        return {}
    body = sizes.most_common(1)[0][0]
    out, current = {}, ""
    for pno, spans in enumerate(spans_by_page, start=1):
        big = [t for s, t, f in spans if s >= body + 4 and 3 < len(t) < 80 and not re.fullmatch(r"[\d\s%.,]+", t)]
        if big:
            cand = big[0]
            if cand.isupper() or re.match(r"^\d+\.\s", cand):
                current = cand.title() if cand.isupper() else cand
        out[pno] = current
    return out


def _tables(page: pymupdf.Page) -> list[ChartData]:
    out = []
    try:
        found = page.find_tables()
    except Exception:  # noqa: BLE001
        return out
    for t in found.tables:
        try:
            rows = t.extract()
        except Exception:  # noqa: BLE001
            continue
        rows = [[" ".join((c or "").split()) for c in r] for r in rows if any(c for c in r)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue
        filled = sum(1 for r in rows for c in r if c)
        total = sum(len(r) for r in rows)
        # charts are often mis-detected as sparse grids; keep only real, mostly filled tables
        if filled < 4 or filled / total < 0.6:
            continue
        ncol = max(len(r) for r in rows)
        md = ["| " + " | ".join(c.replace("|", "/") for c in rows[0]) + " |", "|" + " --- |" * ncol]
        md += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in rows[1:]]
        out.append(ChartData(title="", markdown="\n".join(md), provenance="table", kind="table"))
    return out


def is_visual_page(page: pymupdf.Page) -> bool:
    try:
        if len(page.get_drawings()) >= MIN_DRAWINGS:
            return True
    except Exception:  # noqa: BLE001
        pass
    area = page.rect.width * page.rect.height
    for img in page.get_images(full=True):
        try:
            bb = page.get_image_bbox(img)
        except Exception:  # noqa: BLE001
            continue
        if bb.is_valid and bb.width * bb.height >= MIN_IMAGE_AREA * area:
            return True
    return False


def extract_pdf(
    path: Path,
    src: SourceInfo,
    vision: VisionReader | None,
    thumbs_dir: Path | None = None,
    vision_dpi: int = 110,
) -> list[Unit]:
    doc = pymupdf.open(str(path))
    repair_tounicode(doc)
    repeated = _repeated_lines(doc)
    sections = _sections_by_page(doc) or _heading_sections(doc)
    units: list[Unit] = []
    for pno, page in enumerate(doc, start=1):
        # content-stream order keeps multi-column layouts in reading order
        # (sorting by position interleaves the columns of two-column pages)
        raw = page.get_text("text")
        lines = [ln.rstrip() for ln in raw.splitlines()]
        lines = [ln for ln in lines if ln.strip() and _norm_line(ln) not in repeated]
        text = re.sub(r"[ \t]+", " ", "\n".join(lines)).strip()
        printed = _printed_page_number(page)
        title = next((ln.strip() for ln in lines if len(ln.strip()) > 12), "")[:140]

        visual = is_visual_page(page)
        charts = _tables(page) if visual else []
        if vision is not None and visual:
            png = page.get_pixmap(dpi=vision_dpi).tobytes("png")
            out, _status = vision.read(png, text)
            if out:
                charts.extend(parse_readings(out, text, vision.model))

        has_thumb = False
        if thumbs_dir is not None:
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            page.get_pixmap(dpi=72).pil_save(thumbs_dir / f"{src.id}_page_{pno}.jpg", quality=70)
            has_thumb = True

        if not text and not charts:
            continue
        label = f"p. {printed}" if printed and printed != str(pno) else f"p. {pno}"
        if printed and printed != str(pno):
            label += f" (PDF page {pno})"
        units.append(
            Unit(
                id=f"{src.id}:page:{pno}",
                source_id=src.id,
                loc_kind="page",
                loc_num=pno,
                label=label,
                title=title,
                section=sections.get(pno, ""),
                text=text,
                charts=charts,
                open_url=f"{src.url}#page={pno}" if src.kind == "direct" else src.landing_url,
                has_thumb=has_thumb,
            )
        )
    return units
