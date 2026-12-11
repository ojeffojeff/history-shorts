"""Background images: LLM picks search terms, Wikimedia Commons supplies freely licensed pictures
(licence + author kept for the credits), and each picture gets a slow eased zoom."""

from __future__ import annotations

import html
import json
import logging
import re
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from . import config

_SSL = None


def _ssl_context() -> ssl.SSLContext:
    """Verify HTTPS with the operating system's trust store (python.org builds on macOS ship
    without CA certificates, so urllib's default context fails there)."""
    global _SSL
    if _SSL is None:
        try:
            import truststore

            _SSL = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            _SSL = ssl.create_default_context()
    return _SSL

log = logging.getLogger(__name__)

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
# Licences we accept: public domain, CC0, CC BY, CC BY-SA (no NonCommercial / NoDerivatives / fair use).
_FREE = re.compile(r"^(public domain|pd\b|cc0|cc[ -]by(-sa)?( \d(\.\d)?)?\b)", re.I)
_NOT_FREE = re.compile(r"\b(nc|nd|non-?commercial|no ?deriv|fair use)\b", re.I)


def is_free_license(short_name: str) -> bool:
    s = (short_name or "").strip()
    return bool(_FREE.match(s)) and not _NOT_FREE.search(s)


def strip_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def image_queries(narration: str, n: int = config.N_IMAGES) -> list[str]:
    from . import llm

    data = llm.chat_json(
        "You pick background pictures for a short history video. Reply as JSON: "
        '{"queries": ["...", ...]}. Give search terms for Wikimedia Commons, in the order the '
        "narration needs them. Each 2-5 words, concrete and findable (a named artefact, place, "
        "map, painting or person), e.g. 'Lion Capital of Ashoka', 'Pataliputra ruins'. No abstract ideas.",
        f"Give {n} search terms for this narration:\n{narration}",
        temperature=0.3,
    )
    return [str(q).strip() for q in data.get("queries", []) if str(q).strip()][:n]


def _get_json(params: dict) -> dict:
    url = COMMONS_API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": config.USER_AGENT})
    with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as r:
        return json.load(r)


def commons_search(query: str, limit: int = 12) -> list[dict]:
    """Freely licensed bitmap results for `query`, best first, with credit fields."""
    data = _get_json({
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6, "gsrlimit": limit,
        "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1600,
        "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit",
    })
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for p in pages:
        info = (p.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        lic = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
        if info.get("mime") not in ("image/jpeg", "image/png") or not is_free_license(lic):
            continue
        if min(info.get("width", 0), info.get("height", 0)) < 500:
            continue
        out.append({
            "query": query,
            "title": p.get("title", "").removeprefix("File:"),
            "page_url": info.get("descriptionurl"),
            "download_url": info.get("thumburl") or info.get("url"),
            "license": lic,
            "license_url": meta.get("LicenseUrl", {}).get("value"),
            "artist": strip_html(meta.get("Artist", {}).get("value", ""))[:120],
        })
    return out


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": config.USER_AGENT})
    with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as r:
        dest.write_bytes(r.read())


def fetch_images(queries: list[str], folder: Path) -> list[dict]:
    """One picture per query (skipping duplicates). Returns credit records with local paths."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    credits: list[dict] = []
    seen: set[str] = set()
    for q in queries:
        try:
            results = commons_search(q)
        except OSError as e:
            log.warning("Commons search failed for %r: %s", q, e)
            continue
        for r in results:
            if r["title"] in seen:
                continue
            path = folder / f"img_{len(credits):02d}.jpg"
            raw = path.with_suffix(".src")
            try:
                download(r["download_url"], raw)
                cover_crop(Image.open(raw)).save(path, "JPEG", quality=92)
            except (OSError, ValueError) as e:
                log.warning("skipping %s: %s", r["title"], e)
                continue
            finally:
                raw.unlink(missing_ok=True)
            seen.add(r["title"])
            credits.append({**r, "file": path.name})
            break
        else:
            log.warning("no freely licensed image found for %r", q)
    return credits


# ---------------------------------------------------------------------------
# framing + motion
# ---------------------------------------------------------------------------

def cover_crop(img, size: tuple[int, int] = config.VIDEO_SIZE):
    """Scale to cover the frame, then centre-crop (fixes the old resize loop)."""
    from PIL import Image

    img = img.convert("RGB")
    W, H = size
    scale = max(W / img.width, H / img.height)
    resized = img.resize((max(W, round(img.width * scale)), max(H, round(img.height * scale))),
                         Image.Resampling.LANCZOS)
    left, top = (resized.width - W) // 2, (resized.height - H) // 2
    return resized.crop((left, top, left + W, top + H))


def ease_in_out_quad(t: float, duration: float) -> float:
    """0 -> 1 over `duration` seconds, slow at both ends; clamped outside [0, duration]."""
    if duration <= 0:
        return 1.0
    x = min(max(t / duration, 0.0), 1.0)
    return 2 * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 2 / 2


def zoom_scale(t: float, duration: float, max_zoom: float = 0.1) -> float:
    return 1.0 + max_zoom * ease_in_out_quad(t, duration)


def zoom_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    """Zoom into the centre by `scale` (>= 1) and keep the frame size."""
    from PIL import Image

    if scale <= 1.0001:
        return frame
    h, w = frame.shape[:2]
    cw, ch = w / scale, h / scale
    left, top = (w - cw) / 2, (h - ch) / 2
    img = Image.fromarray(frame).resize((w, h), Image.Resampling.BILINEAR, box=(left, top, left + cw, top + ch))
    return np.asarray(img)


def zoom_clip(image_path: Path, duration: float, zoom_seconds: float):
    from moviepy import VideoClip
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    if img.size != config.VIDEO_SIZE:  # downloads are pre-cropped; this covers hand-added images
        img = cover_crop(img)
    base = np.asarray(img)
    return VideoClip(lambda t: zoom_frame(base, zoom_scale(t, zoom_seconds)), duration=duration)
