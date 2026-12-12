"""Build the index: fetch every file from its source, extract it fully, and index it.

    python -m insights_agent.ingest                  # vision model used if reachable, else cache
    python -m insights_agent.ingest --vision cache   # never call the vision model
    python -m insights_agent.ingest --save-derived   # also export the chart readings used

Chart readings need a vision model, which a small free server can't run. They are
cached by page-image hash; `--save-derived` copies the readings this build used into
derived/vision/ (in git), and any build seeds its cache from there. The source files
themselves are never stored: every build downloads them again.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time

from .config import ROOT, Settings, get_settings

DERIVED_VISION = ROOT / "derived" / "vision"
from .embeddings import Embedder
from .extract.docx_extract import extract_docx
from .extract.pdf_extract import extract_pdf
from .extract.pptx_extract import extract_pptx
from .extract.vision import VisionReader
from .index import build_vectors, make_passages, save_index
from .models import Unit
from .sources import fetch_all, load_sources

log = logging.getLogger("insights_agent.ingest")


def _keep_awake(on: bool) -> None:
    """On Windows, stop the machine idling into sleep while ingestion runs."""
    import sys

    if sys.platform != "win32":
        return
    import ctypes

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def pack_cache(settings: Settings, out: str) -> None:
    """Write data/cache (chart readings + embeddings) to a .tar.gz for a server to reuse."""
    import tarfile

    with tarfile.open(out, "w:gz") as tar:
        for f in sorted(settings.cache_dir.rglob("*")):
            if f.is_file():
                tar.add(f, arcname=str(f.relative_to(settings.cache_dir)))
    log.info("wrote %s", out)


def seed_from_derived(settings: Settings) -> int:
    """Copy chart readings from derived/vision into the cache (missing files only)."""
    if not DERIVED_VISION.exists():
        return 0
    dest = settings.cache_dir / "vision"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in DERIVED_VISION.glob("*.json"):
        if not (dest / f.name).exists():
            shutil.copy2(f, dest / f.name)
            n += 1
    if n:
        log.info("seeded %d chart readings from derived/vision", n)
    return n


def save_derived(settings: Settings, used: list[str]) -> None:
    """Replace derived/vision with exactly the readings the last build used."""
    DERIVED_VISION.mkdir(parents=True, exist_ok=True)
    for f in DERIVED_VISION.glob("*.json"):
        if f.name not in used:
            f.unlink()
    for name in used:
        shutil.copy2(settings.cache_dir / "vision" / name, DERIVED_VISION / name)
    log.info("saved %d chart readings to %s", len(used), DERIVED_VISION)


def fetch_cache(settings: Settings) -> None:
    """Download and unpack VISION_CACHE_URL into data/cache if no readings are cached yet."""
    import io
    import tarfile

    import httpx

    seed_from_derived(settings)
    vision_dir = settings.cache_dir / "vision"
    if not settings.vision_cache_url or (vision_dir.exists() and any(vision_dir.glob("*.json"))):
        return
    log.info("downloading cached chart readings from %s", settings.vision_cache_url)
    r = httpx.get(settings.vision_cache_url, follow_redirects=True, timeout=120)
    r.raise_for_status()
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    root = settings.cache_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
        for m in tar.getmembers():
            target = (root / m.name).resolve()
            if not m.isfile() or root not in target.parents:
                continue  # skip anything that is not a plain file inside data/cache
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(m).read())


def run(settings: Settings, vision_mode: str | None = None, progress=None) -> dict:
    _keep_awake(True)
    try:
        return _run(settings, vision_mode, progress)
    finally:
        _keep_awake(False)


def _run(settings: Settings, vision_mode: str | None = None, progress=None) -> dict:
    t0 = time.time()
    say = progress or (lambda msg: log.info(msg))
    fetch_cache(settings)
    sources = load_sources(settings.sources_file)
    say(f"Fetching {len(sources)} files from their sources")
    paths = fetch_all(sources, settings.downloads_dir)

    vision = VisionReader(
        base_url=settings.vision_base_url,
        model=settings.vision_model,
        cache_dir=settings.cache_dir / "vision",
        mode=vision_mode or settings.vision_mode,
    )
    thumbs = settings.index_dir / "thumbs"
    all_units: list[Unit] = []
    all_passages = []
    per_source = {}
    for src in sources:
        say(f"Reading {src.short_name}")
        ts = time.time()
        if src.format == "pptx":
            units = extract_pptx(paths[src.id], src, vision)
        elif src.format == "pdf":
            units = extract_pdf(paths[src.id], src, vision, thumbs_dir=thumbs, vision_dpi=settings.vision_dpi)
        elif src.format == "docx":
            units = extract_docx(paths[src.id], src)
        else:
            raise ValueError(f"unsupported format {src.format}")
        passages = make_passages(src, units)
        all_units += units
        all_passages += passages
        per_source[src.id] = {
            "units": len(units),
            "passages": len(passages),
            "charts": {p: sum(1 for u in units for c in u.charts if c.provenance == p) for p in ("native", "table", "vision")},
            "seconds": round(time.time() - ts, 1),
        }
        log.info("%s: %s", src.id, per_source[src.id])

    say(f"Embedding {len(all_passages)} passages")
    embedder = Embedder(settings.embed_repo, settings.embed_file, settings.data_dir / "models")
    vectors = build_vectors(embedder, all_passages, settings.cache_dir)

    info = {
        "seconds": round(time.time() - t0, 1),
        "embedder": embedder.name,
        "vision_model": settings.vision_model,
        "vision_mode": vision.mode,
        "vision": vision.stats,
        "vision_files": sorted(vision.used),
        "per_source": per_source,
    }
    save_index(settings.index_dir, sources, all_units, all_passages, vectors, info)
    say(f"Index ready: {len(all_units)} units, {len(all_passages)} passages in {info['seconds']}s")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vision", choices=["auto", "cache", "off"], help="override VISION_MODE")
    ap.add_argument("--pack-cache", metavar="FILE.tar.gz", help="only write data/cache to an archive and exit")
    ap.add_argument("--save-derived", action="store_true", help="export the chart readings used to derived/vision")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.pack_cache:
        pack_cache(get_settings(), args.pack_cache)
        return
    info = run(get_settings(), args.vision)
    if args.save_derived:
        save_derived(get_settings(), info["vision_files"])
    print(json.dumps({k: v for k, v in info.items() if k != "vision_files"}, indent=1))


if __name__ == "__main__":
    main()
