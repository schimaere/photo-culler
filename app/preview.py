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


def _orient_point(sx: float, sy: float, orient_val: int) -> tuple[float, float]:
    """Transform normalized sensor coordinates into post-EXIF-orientation coordinates."""
    if orient_val == 2:
        return (1.0 - sx, sy)
    if orient_val == 3:
        return (1.0 - sx, 1.0 - sy)
    if orient_val == 4:
        return (sx, 1.0 - sy)
    if orient_val == 5:
        return (sy, sx)
    if orient_val == 6:  # Rotated 90 CW
        return (1.0 - sy, sx)
    if orient_val == 7:
        return (1.0 - sy, 1.0 - sx)
    if orient_val == 8:  # Rotated 90 CCW
        return (sy, 1.0 - sx)
    return (sx, sy)


def read_exif_info(path: Path) -> tuple[float, Optional[tuple[float, float]]]:
    """Read EXIF capture timestamp and optional Sony AF focus point in one pass."""
    timestamp: Optional[float] = None
    af_point: Optional[tuple[float, float]] = None
    try:
        with path.open("rb") as fh:
            tags = exifread.process_file(fh, details=True)
        dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
        if dt_tag:
            dt = datetime.strptime(str(dt_tag).strip(), "%Y:%m:%d %H:%M:%S")
            subsec_tag = tags.get("EXIF SubSecTimeOriginal")
            subsec = 0.0
            if subsec_tag:
                digits = "".join(ch for ch in str(subsec_tag) if ch.isdigit())
                if digits:
                    subsec = float(f"0.{digits}")
            timestamp = dt.timestamp() + subsec

        focus_tag = tags.get("MakerNote Tag 0x2027")
        if focus_tag and getattr(focus_tag, "values", None) and len(focus_tag.values) >= 4:
            fw, fh_raw, fx, fy = (int(v) for v in focus_tag.values[:4])
            if fw > 0 and fh_raw > 0 and 0 <= fx <= fw and 0 <= fy <= fh_raw:
                orient_tag = tags.get("Image Orientation")
                orient_val = 1
                if orient_tag and getattr(orient_tag, "values", None):
                    orient_val = int(orient_tag.values[0])
                ox, oy = _orient_point(fx / fw, fy / fh_raw, orient_val)
                af_point = (round(max(0.0, min(1.0, ox)), 4), round(max(0.0, min(1.0, oy)), 4))
    except Exception:
        pass
    if timestamp is None:
        timestamp = path.stat().st_mtime
    return timestamp, af_point


def read_capture_timestamp(path: Path) -> float:
    """Read EXIF DateTimeOriginal (+ SubSec) quickly, falling back to file mtime."""
    ts, _ = read_exif_info(path)
    return ts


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
