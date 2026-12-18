"""Fast preview extraction, Sony AF reading, and on-demand full 24MP RAW decoding."""

from __future__ import annotations

import hashlib
import io
import os
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Optional

import exifread
import rawpy
from PIL import Image, ImageOps

SUPPORTED_RAW_EXTS = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".orf", ".raf", ".rw2"}
SUPPORTED_IMG_EXTS = {".jpg", ".jpeg", ".png"}
SUPPORTED_EXTS = SUPPORTED_RAW_EXTS | SUPPORTED_IMG_EXTS

_full_raw_lock = threading.Lock()
_full_raw_cache: OrderedDict[tuple[str, int, int], Image.Image] = OrderedDict()
_FULL_RAW_CACHE_MAX = 10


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


def read_exif_and_preview_loc(
    path: Path,
) -> tuple[float, Optional[tuple[float, float]], Optional[tuple[int, int]], int]:
    """Read EXIF timestamp, Sony AF point, embedded JPEG offset/length, and orientation."""
    timestamp: Optional[float] = None
    af_point: Optional[tuple[float, float]] = None
    jpeg_loc: Optional[tuple[int, int]] = None
    orient_val = 1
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

        orient_tag = tags.get("Image Orientation")
        if orient_tag and getattr(orient_tag, "values", None):
            orient_val = int(orient_tag.values[0])

        focus_tag = tags.get("MakerNote Tag 0x2027")
        if focus_tag and getattr(focus_tag, "values", None) and len(focus_tag.values) >= 4:
            fw, fh_raw, fx, fy = (int(v) for v in focus_tag.values[:4])
            if fw > 0 and fh_raw > 0 and 0 <= fx <= fw and 0 <= fy <= fh_raw:
                ox, oy = _orient_point(fx / fw, fy / fh_raw, orient_val)
                af_point = (round(max(0.0, min(1.0, ox)), 4), round(max(0.0, min(1.0, oy)), 4))

        off_tag = tags.get("Image JPEGInterchangeFormat")
        len_tag = tags.get("Image JPEGInterchangeFormatLength")
        if off_tag and len_tag and getattr(off_tag, "values", None) and getattr(len_tag, "values", None):
            off_val = int(off_tag.values[0])
            len_val = int(len_tag.values[0])
            if off_val > 0 and len_val > 10_000:
                jpeg_loc = (off_val, len_val)
    except Exception:
        pass
    if timestamp is None:
        timestamp = path.stat().st_mtime
    return timestamp, af_point, jpeg_loc, orient_val


def read_exif_info(path: Path) -> tuple[float, Optional[tuple[float, float]]]:
    """Read EXIF capture timestamp and optional Sony AF focus point."""
    ts, af, _, _ = read_exif_and_preview_loc(path)
    return ts, af


def read_capture_timestamp(path: Path) -> float:
    """Read EXIF DateTimeOriginal (+ SubSec) quickly, falling back to file mtime."""
    ts, _, _, _ = read_exif_and_preview_loc(path)
    return ts


def extract_preview_bytes(
    path: Path,
    jpeg_loc: Optional[tuple[int, int]] = None,
) -> bytes:
    """Extract embedded JPEG preview fast via TIFF offset, falling back to rawpy."""
    ext = path.suffix.lower()
    if ext in SUPPORTED_IMG_EXTS:
        if ext == ".png":
            with Image.open(path) as img:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG", quality=92)
                return buf.getvalue()
        return path.read_bytes()

    if jpeg_loc is None:
        _, _, jpeg_loc, _ = read_exif_and_preview_loc(path)

    if jpeg_loc is not None:
        off, length = jpeg_loc
        try:
            with path.open("rb") as fh:
                fh.seek(off)
                data = fh.read(length)
            if len(data) == length and data[:2] == b"\xff\xd8":
                return data
        except Exception:
            pass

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


_ORIENT_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def load_oriented_preview(
    path: Path,
    cache_dir: Optional[Path] = None,
    jpeg_loc: Optional[tuple[int, int]] = None,
    orientation: Optional[int] = None,
) -> Image.Image:
    """Load preview image with EXIF orientation applied, caching extracted JPEG on disk."""
    cached_jpeg: Optional[Path] = None
    if cache_dir is not None:
        stat = path.stat()
        key = f"{path.stem}_{stat.st_size}_{int(stat.st_mtime)}_v2.jpg"
        cached_jpeg = cache_dir / key
        if cached_jpeg.is_file():
            with Image.open(cached_jpeg) as im:
                return im.convert("RGB")

    if path.suffix.lower() in SUPPORTED_RAW_EXTS and (jpeg_loc is None or orientation is None):
        _, _, detected_loc, detected_orient = read_exif_and_preview_loc(path)
        if jpeg_loc is None:
            jpeg_loc = detected_loc
        if orientation is None:
            orientation = detected_orient

    raw_bytes = extract_preview_bytes(path, jpeg_loc=jpeg_loc)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        inner_orient = im.getexif().get(274)
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        if inner_orient is None and orientation in _ORIENT_TRANSPOSE:
            oriented = oriented.transpose(_ORIENT_TRANSPOSE[orientation])

    if cached_jpeg is not None:
        tmp = cached_jpeg.with_suffix(".tmp")
        oriented.save(tmp, format="JPEG", quality=90)
        os.replace(tmp, cached_jpeg)

    return oriented


def load_full_raw_image(path: Path) -> Image.Image:
    """Decode full-resolution RAW (e.g. 24MP) on demand with a small LRU RAM cache."""
    ext = path.suffix.lower()
    if ext in SUPPORTED_IMG_EXTS:
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")

    stat = path.stat()
    key = (str(path), stat.st_size, int(stat.st_mtime))
    with _full_raw_lock:
        cached = _full_raw_cache.get(key)
        if cached is not None:
            _full_raw_cache.move_to_end(key)
            return cached

    with path.open("rb") as fh:
        with rawpy.imread(fh) as raw:
            rgb = raw.postprocess(half_size=False, use_camera_wb=True, no_auto_bright=False)
    img = Image.fromarray(rgb)

    with _full_raw_lock:
        _full_raw_cache[key] = img
        while len(_full_raw_cache) > _FULL_RAW_CACHE_MAX:
            _full_raw_cache.popitem(last=False)
    return img
