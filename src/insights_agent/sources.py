"""Fetch every source file from where it lives (a direct link or the Zenodo API).

Files are downloaded into data/downloads at ingestion time. A small manifest keeps the
ETag / checksum of the last download so an unchanged file is not downloaded again,
and a changed file is picked up automatically.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import httpx
import yaml

from .models import SourceInfo

log = logging.getLogger(__name__)

ZENODO_API = "https://zenodo.org/api/records/{record}"
USER_AGENT = "insights-knowledge-agent/0.1 (+https://github.com)"


def load_sources(path: Path) -> list[SourceInfo]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = []
    for s in raw["sources"]:
        out.append(
            SourceInfo(
                id=s["id"],
                kind=s["kind"],
                format=s["format"],
                title=s["title"],
                short_name=s.get("short_name", s["title"]),
                publisher=s["publisher"],
                year=int(s["year"]),
                about=" ".join(s.get("about", "").split()),
                url=s.get("url", ""),
                record=s.get("record"),
                file=s.get("file", ""),
                author=s.get("author", ""),
            )
        )
    ids = [s.id for s in out]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate source ids in {path}")
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _retry(fn, what: str, attempts: int = 4):
    """Call fn(), retrying on network errors and 5xx/429 answers with growing waits."""
    import time

    for i in range(attempts):
        try:
            return fn()
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            retriable = not isinstance(e, httpx.HTTPStatusError) or e.response.status_code in (429, 500, 502, 503, 504)
            if not retriable or i == attempts - 1:
                raise
            wait = 3 * 2**i
            log.warning("%s failed (%s); retrying in %ss", what, e, wait)
            time.sleep(wait)


def _download(client: httpx.Client, url: str, dest: Path, headers: dict | None = None) -> httpx.Response:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, headers=headers or {}) as r:
        if r.status_code == 304:
            return r
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
    tmp.replace(dest)
    return r


def resolve_zenodo(client: httpx.Client, src: SourceInfo) -> dict:
    """Look up the record via the Zenodo REST API and pick the configured file.

    Only the exact file named in sources.yaml is used; the record holds other files
    (other languages, raw datasets) that are deliberately ignored.
    """
    def get():
        r = client.get(ZENODO_API.format(record=src.record))
        r.raise_for_status()
        return r

    rec = _retry(get, f"Zenodo record {src.record}").json()
    files = {f["key"]: f for f in rec.get("files", [])}
    if src.file not in files:
        raise FileNotFoundError(
            f"Zenodo record {src.record} has no file named {src.file!r}; it has: {sorted(files)}"
        )
    f = files[src.file]
    meta = rec.get("metadata", {})
    return {
        "url": f["links"].get("content") or f["links"]["self"],
        "checksum": f.get("checksum", ""),  # e.g. "md5:abc..."
        "size": f.get("size", 0),
        "landing_url": rec.get("links", {}).get("self_html", f"https://zenodo.org/records/{src.record}"),
        "doi": rec.get("doi") or meta.get("doi", ""),
        "license": (meta.get("license") or {}).get("id", ""),
        "record_title": meta.get("title", ""),
        "updated": rec.get("updated", ""),
    }


def _fetch_one(client: httpx.Client, src: SourceInfo, dest: Path, prev: dict) -> None:
    if src.kind == "direct":
        headers = {}
        if dest.exists() and prev.get("etag"):
            headers["If-None-Match"] = prev["etag"]
        r = _retry(lambda: _download(client, src.url, dest, headers), f"download {src.id}")
        changed = r.status_code != 304
        src.etag = r.headers.get("etag", prev.get("etag", ""))
        src.last_modified = r.headers.get("last-modified", prev.get("last_modified", ""))
        src.landing_url = src.url
        log.info("%s: %s", src.id, "downloaded" if changed else "unchanged (304)")
        return

    z = resolve_zenodo(client, src)
    src.url = z["url"]
    src.landing_url = z["landing_url"]
    src.doi = z["doi"]
    src.license = z["license"]
    need = not dest.exists() or prev.get("zenodo_checksum") != z["checksum"]
    if need:
        _retry(lambda: _download(client, z["url"], dest), f"download {src.id}")
        algo, _, expected = z["checksum"].partition(":")
        if algo and expected:
            actual = hashlib.new(algo, dest.read_bytes()).hexdigest()
            if actual != expected:
                dest.unlink(missing_ok=True)
                raise IOError(f"{src.id}: checksum mismatch ({algo})")
    src.etag = z["checksum"]
    src.last_modified = z["updated"]
    log.info("%s: %s from Zenodo record %s", src.id, "downloaded" if need else "unchanged", src.record)


def fetch_all(sources: list[SourceInfo], downloads_dir: Path) -> dict[str, Path]:
    """Download (or re-validate) every source. Returns source id -> local file path."""
    downloads_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = downloads_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    paths: dict[str, Path] = {}

    with httpx.Client(
        follow_redirects=True, timeout=httpx.Timeout(60, read=300), headers={"User-Agent": USER_AGENT}
    ) as client:
        for src in sources:
            dest = downloads_dir / f"{src.id}.{src.format}"
            prev = manifest.get(src.id, {})
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")

            if src.kind not in ("direct", "zenodo"):
                raise ValueError(f"unknown source kind {src.kind!r} for {src.id}")
            try:
                _fetch_one(client, src, dest, prev)
                src.fetched_at = now
            except (httpx.HTTPError, IOError) as e:
                # Source unreachable even after retries: reuse the last good download if
                # there is one (and say so), rather than failing the whole build.
                if not (dest.exists() and prev.get("sha256") and _sha256(dest) == prev["sha256"]):
                    raise
                log.warning("%s: source unreachable (%s); reusing the copy fetched %s", src.id, e, prev.get("fetched_at"))
                src.url = prev.get("url", src.url)
                src.landing_url = src.landing_url or (f"https://zenodo.org/records/{src.record}" if src.record else src.url)
                src.etag, src.last_modified = prev.get("etag", ""), prev.get("last_modified", "")
                src.fetched_at = prev.get("fetched_at", "")
                now = src.fetched_at

            src.size = dest.stat().st_size
            src.sha256 = _sha256(dest)
            manifest[src.id] = {
                "etag": src.etag,
                "last_modified": src.last_modified,
                "sha256": src.sha256,
                "zenodo_checksum": src.etag if src.kind == "zenodo" else "",
                "fetched_at": now,
                "url": src.url,
            }
            paths[src.id] = dest

    manifest_path.write_text(json.dumps(manifest, indent=2))
    return paths


def zenodo_file_url(record: int, key: str) -> str:
    return f"https://zenodo.org/api/records/{record}/files/{quote(key)}/content"
