"""PowerPoint: slide text, tables, speaker notes, native chart data, and pictures of charts.

Native charts keep their numbers inside the file (the chart's data cache), so they are
read exactly from the chart XML, whatever the chart type. Pictures that are large
enough to be charts are sent to the vision model.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Emu

from ..models import ChartData, SourceInfo, Unit
from .vision import VisionReader, parse_readings

log = logging.getLogger(__name__)

C_NS = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
# Share of the slide a visible picture must cover to be read as a chart. Smaller pictures
# in this deck are logos, flags, icons and photos; reference images parked off-slide are
# not shown and are ignored.
MIN_PICTURE_AREA = 0.08
READABLE_IMAGES = {"png", "jpg", "jpeg", "gif", "bmp", "tiff"}
HEADLINE_PT = 28  # text this large holding a number is a slide's call-out figure


def _walk(shapes, dx: int = 0, dy: int = 0):
    """Yield (top, left, shape) for every shape, descending into groups."""
    for sh in shapes:
        top = (sh.top or 0) + dy
        left = (sh.left or 0) + dx
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _walk(sh.shapes, dx, dy)
        else:
            yield top, left, sh


def _font(size_px: int):
    from PIL import ImageFont

    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size_px)
        except OSError:
            continue
    return ImageFont.load_default(size_px)


def _abs_shapes(shapes, tf=None):
    """Yield (shape, x, y, w, h) in slide EMUs, applying group transforms."""
    tf = tf or (lambda x, y, w, h: (x, y, w, h))
    for sh in shapes:
        if sh.left is None or sh.width is None:
            continue
        x, y, w, h = tf(sh.left, sh.top, sh.width, sh.height)
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            xfrm = sh._element.grpSpPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}xfrm")
            ch_off = xfrm.find("{http://schemas.openxmlformats.org/drawingml/2006/main}chOff") if xfrm is not None else None
            ch_ext = xfrm.find("{http://schemas.openxmlformats.org/drawingml/2006/main}chExt") if xfrm is not None else None
            if ch_off is not None and ch_ext is not None and int(ch_ext.get("cx")) and int(ch_ext.get("cy")):
                cx0, cy0 = int(ch_off.get("x")), int(ch_off.get("y"))
                sx, sy = w / int(ch_ext.get("cx")), h / int(ch_ext.get("cy"))

                def child_tf(a, b, c, d, x=x, y=y, cx0=cx0, cy0=cy0, sx=sx, sy=sy):
                    return x + (a - cx0) * sx, y + (b - cy0) * sy, c * sx, d * sy

                yield from _abs_shapes(sh.shapes, child_tf)
            else:
                yield from _abs_shapes(sh.shapes, tf)
        else:
            yield sh, x, y, w, h


def render_slide_composite(slide, slide_w: int, slide_h: int, width_px: int = 1400) -> bytes:
    """Draw a slide's pictures and text boxes at their positions (no LibreOffice needed).

    Used as the vision model's input for slides whose data labels are text boxes laid
    over a picture (e.g. a map with a percentage next to each country): the model then
    sees which label sits where, instead of guessing pairs from a list of text.
    """
    import io

    from PIL import Image, ImageDraw

    scale = width_px / slide_w
    canvas = Image.new("RGB", (width_px, int(slide_h * scale)), "white")
    draw = ImageDraw.Draw(canvas)
    texts = []
    for sh, x, y, w, h in _abs_shapes(slide.shapes):
        box = (int(x * scale), int(y * scale), max(1, int(w * scale)), max(1, int(h * scale)))
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            try:
                img = Image.open(io.BytesIO(sh.image.blob)).convert("RGBA")
            except Exception:  # noqa: BLE001 - linked or unreadable picture
                continue
            canvas.paste(img.resize(box[2:]), box[:2], img.resize(box[2:]))
        elif getattr(sh, "has_chart", False) and sh.has_chart:
            draw.rectangle([box[0], box[1], box[0] + box[2], box[1] + box[3]], outline="#bbbbbb")
        elif sh.has_text_frame and sh.text_frame.text.strip():
            size_pt = next((r.font.size.pt for p in sh.text_frame.paragraphs for r in p.runs if r.font.size), 14)
            texts.append((box, sh.text_frame.text.strip(), max(10, int(size_pt * 12700 * scale))))
    for (bx, by, bw, _bh), text, size in texts:  # text on top of pictures
        draw.multiline_text((bx + 2, by + 2), text, fill="black", font=_font(size), spacing=2)
    out = io.BytesIO()
    canvas.save(out, "PNG")
    return out.getvalue()


def _slide_fingerprint(slide) -> bytes:
    """Identify a slide by what is drawn on it (pictures, text, positions), not by the
    re-drawn image, whose pixels depend on the fonts of the machine that drew it."""
    import hashlib

    h = hashlib.sha256(b"slide-composite-v1")
    for sh, x, y, w, hgt in _abs_shapes(slide.shapes):
        h.update(f"{sh.shape_type}|{int(x)}|{int(y)}|{int(w)}|{int(hgt)}|".encode())
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            try:
                h.update(hashlib.sha256(sh.image.blob).digest())
            except ValueError:
                pass
        elif sh.has_text_frame:
            h.update(sh.text_frame.text.encode())
    return h.digest()


def _fmt_number(v: float, fmt: str) -> str:
    """Format a chart value the way its Excel number format displays it.

    An unquoted % scales by 100 (0.52 -> "52%"); an escaped or quoted one (0\\% or
    0"%") is a literal sign (82 -> "82%"), as in some of the deck's charts.
    """
    scaling = re.sub(r'"[^"]*"|\\.', "", fmt)  # drop quoted and escaped literals
    if "%" in scaling:
        decimals = len(scaling.split(".")[1].split("%")[0]) if "." in scaling else 0
        return f"{v * 100:.{decimals}f}%"
    if abs(v - round(v)) < 1e-9:
        s = f"{int(round(v)):,}" if abs(v) >= 10000 else str(int(round(v)))
    else:
        s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s + "%" if "%" in fmt else s


def _pts(el) -> dict[int, str]:
    """Read a c:strCache / c:numCache (or literal) into {index: value}."""
    out = {}
    for pt in el.iterfind(".//c:pt", C_NS):
        v = pt.find("c:v", C_NS)
        if v is not None and v.text is not None:
            out[int(pt.get("idx"))] = v.text
    return out


def chart_to_table(chart_space) -> tuple[str, str, str]:
    """Return (title, kind, markdown table) from a chart's XML."""
    cs = chart_space
    title_el = cs.find(".//c:chart/c:title", C_NS)
    title = " ".join(t.text or "" for t in title_el.iterfind(".//a:t", C_NS)).strip() if title_el is not None else ""
    plot_area = cs.find(".//c:plotArea", C_NS)
    kinds, columns, categories = [], [], {}
    for plot in plot_area:
        tag = etree.QName(plot).localname
        if not tag.endswith("Chart"):
            continue
        kind = tag[:-5]
        bar_dir = plot.find("c:barDir", C_NS)
        if bar_dir is not None:
            kind = "bar (horizontal)" if bar_dir.get("val") == "bar" else "column"
        grouping = plot.find("c:grouping", C_NS)
        if grouping is not None and grouping.get("val") in ("stacked", "percentStacked"):
            kind = f"{grouping.get('val')} {kind}"
        kinds.append(kind)
        for ser in plot.iterfind("c:ser", C_NS):
            name_el = ser.find("c:tx", C_NS)
            name = " ".join(_pts(name_el).values()) if name_el is not None else ""
            if not name and name_el is not None:
                name = "".join(t.text or "" for t in name_el.iterfind(".//c:v", C_NS))
            cat_el = ser.find("c:cat", C_NS)
            if cat_el is None:
                cat_el = ser.find("c:xVal", C_NS)
            val_el = ser.find("c:val", C_NS)
            if val_el is None:
                val_el = ser.find("c:yVal", C_NS)
            if val_el is None:
                continue
            fmt_el = val_el.find(".//c:formatCode", C_NS)
            fmt = fmt_el.text if fmt_el is not None and fmt_el.text else "General"
            # data labels may carry the displayed format (e.g. 0% on a General series)
            dl_fmt = ser.find("c:dLbls/c:numFmt", C_NS)
            if dl_fmt is None:
                dl_fmt = plot.find("c:dLbls/c:numFmt", C_NS)
            if "%" not in fmt and dl_fmt is not None and "%" in (dl_fmt.get("formatCode") or ""):
                fmt = dl_fmt.get("formatCode")
            cats = _pts(cat_el) if cat_el is not None else {}
            # multi-level categories: join levels
            if cat_el is not None and cat_el.find(".//c:lvl", C_NS) is not None:
                levels = [_pts(lvl) for lvl in cat_el.iterfind(".//c:lvl", C_NS)]
                idxs = sorted(set().union(*[lv.keys() for lv in levels]))
                cats = {i: " / ".join(lv[i] for lv in reversed(levels) if i in lv) for i in idxs}
            for i, c in cats.items():
                categories.setdefault(i, c)
            vals = {}
            for i, v in _pts(val_el).items():
                try:
                    vals[i] = _fmt_number(float(v), fmt)
                except ValueError:
                    vals[i] = v
            columns.append((name or f"Series {len(columns) + 1}", vals))
    if not columns:
        return title, "/".join(kinds), ""
    idxs = sorted(set(categories) | set().union(*[set(v) for _, v in columns]))
    header = "| Category | " + " | ".join(n.replace("|", "/") for n, _ in columns) + " |"
    sep = "|" + " --- |" * (len(columns) + 1)
    rows = []
    for i in idxs:
        cat = categories.get(i, str(i + 1)).replace("|", "/").replace("\n", " ")
        rows.append(f"| {cat} | " + " | ".join(v.get(i, "") for _, v in columns) + " |")
    return title, "/".join(dict.fromkeys(kinds)), "\n".join([header, sep, *rows])


def _table_md(table) -> str:
    rows = []
    for r in table.rows:
        cells = [" ".join(c.text.split()).replace("|", "/") for c in r.cells]
        rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return ""
    ncol = len(table.columns)
    return "\n".join([rows[0], "|" + " --- |" * ncol, *rows[1:]])


def extract_pptx(path: Path, src: SourceInfo, vision: VisionReader | None) -> list[Unit]:
    prs = Presentation(str(path))
    W, H = prs.slide_width, prs.slide_height
    units: list[Unit] = []
    section = ""
    for n, slide in enumerate(prs.slides, start=1):
        shapes = sorted(_walk(slide.shapes), key=lambda t: (round(t[0] / Emu(200000)), t[1]))
        title = ""
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            title = " ".join(slide.shapes.title.text_frame.text.split())
        texts, charts, pictures = [], [], []
        for _top, _left, sh in shapes:
            if getattr(sh, "has_chart", False) and sh.has_chart:
                try:
                    ctitle, kind, md = chart_to_table(sh.chart._chartSpace)
                except Exception as e:  # noqa: BLE001
                    log.warning("slide %d: chart unreadable (%s)", n, e)
                    continue
                if md:
                    charts.append(ChartData(title=ctitle or title, markdown=md, provenance="native", kind=kind))
            elif getattr(sh, "has_table", False) and sh.has_table:
                md = _table_md(sh.table)
                if md:
                    charts.append(ChartData(title=title, markdown=md, provenance="table", kind="table"))
            elif sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                continue  # handled below with true (group-aware) positions
            elif sh.has_text_frame:
                t = "\n".join(" ".join(p.text.split()) for p in sh.text_frame.paragraphs if p.text.strip())
                if t and t != str(n) and t != title:
                    # Big call-out numbers (e.g. "37%" in 32pt under "Trust in news, global")
                    # lose their visual emphasis as plain text; label them so the model
                    # knows they are the slide's headline figure.
                    sizes = [r.font.size.pt for p in sh.text_frame.paragraphs for r in p.runs if r.font.size]
                    if sizes and max(sizes) >= HEADLINE_PT and len(t) <= 40 and any(ch.isdigit() for ch in t):
                        t = "Headline figure: " + " ".join(t.split())
                    texts.append(t)
        # Large, visible pictures may be charts. Pictures parked off the slide are not shown.
        for sh, x, y, w, h in _abs_shapes(slide.shapes):
            if sh.shape_type != MSO_SHAPE_TYPE.PICTURE:
                continue
            visible_w = max(0, min(x + w, W) - max(x, 0))
            visible_h = max(0, min(y + h, H) - max(y, 0))
            try:
                ext = sh.image.ext.lower()
            except ValueError:  # linked, not embedded
                continue
            if visible_w * visible_h / (W * H) >= MIN_PICTURE_AREA and ext in READABLE_IMAGES:
                pictures.append(sh.name)
        if not title and texts:
            title = texts[0].split("\n")[0][:120]
        notes = ""
        if slide.has_notes_slide:
            notes = " ".join(slide.notes_slide.notes_text_frame.text.split())
        body = "\n".join(texts)
        if notes:
            body += f"\nSpeaker notes: {notes}"

        # Section divider slides: short title, no data
        if not charts and not pictures and len(body) < 40 and title and len(title) < 50:
            section = title

        if vision is not None and pictures:
            # one reading of the whole slide (pictures + text boxes in place), so labels
            # placed over a picture are paired with the right bar / country
            context = f"{title}\n{body}"
            image = render_slide_composite(slide, W, H)
            out, _status = vision.read(image, context, key_material=_slide_fingerprint(slide))
            if out:
                charts.extend(parse_readings(out, context, vision.model))

        hidden = slide._element.get("show") == "0"
        units.append(
            Unit(
                id=f"{src.id}:slide:{n}",
                source_id=src.id,
                loc_kind="slide",
                loc_num=n,
                label=f"Slide {n}" + (" (hidden)" if hidden else ""),
                title=title,
                section=section,
                text=body,
                charts=charts,
                open_url=src.url,
            )
        )
    return units
