"""Fast preview extraction and EXIF timestamp reading for RAW (ARW) and JPEG files."""

from __future__ import annotations

import hashlib
import io
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import exifread
import rawpy
from PIL import Image, ImageOps

SUPPORTED_RAW_EXTS = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".orf", ".raf", ".rw2"}
SUPPORTED_IMG_EXTS = {".jpg", ".jpeg", ".png"}
SUPPORTED_EXTS = SUPPORTED_RAW_EXTS | SUPPORTED_IMG_EXTS


def get_preview_cache_dir(base_cache: Path, folder: Path) -> Path:
    digest = hashlib.sha1(str(folder.resolve()).lower().encode("utf-8")).hexdigest()[:12]
    target = base_cache / digest
    target.mkdir(parents=True, exist_ok=True)
    return target


def read_capture_timestamp(path: Path) -> float:
    """Read EXIF DateTimeOriginal (+ SubSec) quickly, falling back to file mtime."""
    try:
        with path.open("rb") as fh:
            tags = exifread.process_file(fh, details=False, stop_tag="EXIF SubSecTimeOriginal")
        dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
        if dt_tag:
            dt_str = str(dt_tag).strip()
            dt = datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
            subsec_tag = tags.get("EXIF SubSecTimeOriginal")
            subsec = 0.0
            if subsec_tag:
                digits = "".join(ch for ch in str(subsec_tag) if ch.isdigit())
                if digits:
                    subsec = float(f"0.{digits}")
            return dt.timestamp() + subsec
    except Exception:
        pass
    return path.stat().st_mtime


def extract_preview_bytes(path: Path) -> bytes:
    """Extract embedded JPEG preview from RAW files or read JPEG directly."""
    ext = path.suffix.lower()
    if ext in SUPPORTED_IMG_EXTS:
        if ext == ".png":
            with Image.open(path) as img:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG", quality=92)
                return buf.getvalue()
        return path.read_bytes()

    with path.open("rb") as fh:
        with rawpy.imread(fh) as raw:
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    return bytes(thumb.data)
                if thumb.format == rawpy.ThumbFormat.BITMAP:
                    img = Image.fromarray(thumb.data)
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=92)
                    return buf.getvalue()
            except rawpy.LibRawNoThumbnailError:
                pass
            rgb = raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=False)
            img = Image.fromarray(rgb)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=90)
            return buf.getvalue()


def load_oriented_preview(path: Path, cache_dir: Optional[Path] = None) -> Image.Image:
    """Load preview image with EXIF orientation applied, caching extracted JPEG on disk."""
    cached_jpeg: Optional[Path] = None
    if cache_dir is not None:
        stat = path.stat()
        key = f"{path.stem}_{stat.st_size}_{int(stat.st_mtime)}.jpg"
        cached_jpeg = cache_dir / key
        if cached_jpeg.is_file():
            with Image.open(cached_jpeg) as im:
                return im.convert("RGB")

    raw_bytes = extract_preview_bytes(path)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        oriented = ImageOps.exif_transpose(im).convert("RGB")

    if cached_jpeg is not None:
        tmp = cached_jpeg.with_suffix(".tmp")
        oriented.save(tmp, format="JPEG", quality=90)
        os.replace(tmp, cached_jpeg)

    return oriented
