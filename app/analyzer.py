"""Image sharpness, face-focus analysis, perceptual hashing, and burst grouping."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from app.preview import load_oriented_preview, read_capture_timestamp

_thread_local = threading.local()


def _load_cascade(filename: str) -> Optional[Any]:
    cls = getattr(cv2, "CascadeClassifier", None)
    data = getattr(cv2, "data", None)
    if cls is None or data is None or not hasattr(data, "haarcascades"):
        return None
    cascade = cls(data.haarcascades + filename)
    return None if cascade.empty() else cascade


def _get_cascades() -> tuple[Optional[Any], Optional[Any]]:
    """Return thread-local CascadeClassifier instances (OpenCV cascades are not thread-safe)."""
    cascades = getattr(_thread_local, "cascades", None)
    if cascades is None:
        cascades = (
            _load_cascade("haarcascade_frontalface_default.xml"),
            _load_cascade("haarcascade_profileface.xml"),
        )
        _thread_local.cascades = cascades
    return cascades


@dataclass
class PhotoMetrics:
    path: str
    filename: str
    timestamp: float
    width: int
    height: int
    sharpness: float
    subject_sharpness: float
    face_count: int
    face_sharpness: Optional[float]
    face_box: Optional[list[float]]
    focus_x: float
    focus_y: float
    is_night: bool
    misfocus: bool
    blurry: bool
    dhash: int


def _compute_dhash(gray: np.ndarray) -> int:
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _tenengrad_and_laplacian(gray_region: np.ndarray) -> float:
    if gray_region.size < 64:
        return 0.0
    gx = cv2.Sobel(gray_region, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_region, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    lap = cv2.Laplacian(gray_region, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(lap))
    # Scaled so denoised 1200px previews stay in an intuitive ~0-400 range
    return float(np.sqrt(tenengrad) * 1.35 + np.sqrt(lap_var) * 2.6)


def _tile_sharpness_map(
    gray: np.ndarray,
    grid: int = 8,
    is_night: bool = False,
) -> tuple[float, float, float, float]:
    """Divide image into grid x grid tiles, ignoring flat background tiles."""
    h, w = gray.shape
    th = max(16, h // grid)
    tw = max(16, w // grid)
    min_std = 3.0 if is_night else 6.0

    tiles: list[tuple[float, float, float]] = []
    for r in range(grid):
        for c in range(grid):
            y0 = r * th
            x0 = c * tw
            y1 = h if r == grid - 1 else (r + 1) * th
            x1 = w if c == grid - 1 else (c + 1) * tw
            patch = gray[y0:y1, x0:x1]
            # Skip near-uniform sky/dark patches so they don't dilute sharpness
            if float(np.std(patch)) < min_std:
                score = 0.0
            else:
                score = _tenengrad_and_laplacian(patch)
            cx = ((x0 + x1) / 2.0) / w
            cy = ((y0 + y1) / 2.0) / h
            tiles.append((score, cx, cy))

    tiles.sort(key=lambda t: t[0], reverse=True)
    peak_score, peak_x, peak_y = tiles[0]
    top_k = max(1, len(tiles) // 6)
    active_scores = [t[0] for t in tiles[:top_k] if t[0] > 0]
    top_mean = float(np.mean(active_scores)) if active_scores else 0.0
    return top_mean, peak_score, peak_x, peak_y


def _detect_faces(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    frontal, profile = _get_cascades()
    if frontal is None and profile is None:
        return []
    h, w = gray.shape
    min_dim = max(36, int(min(h, w) * 0.045))
    faces: Any = ()
    try:
        if frontal is not None:
            faces = frontal.detectMultiScale(
                gray, scaleFactor=1.12, minNeighbors=5, minSize=(min_dim, min_dim)
            )
        if len(faces) == 0 and profile is not None:
            faces = profile.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(min_dim, min_dim)
            )
    except cv2.error:
        return []
    if len(faces) == 0:
        return []
    return [(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in faces]


def analyze_image(
    path: Path,
    cache_dir: Optional[Path] = None,
    blur_threshold: float = 82.0,
) -> PhotoMetrics:
    """Analyze a single RAW or JPEG image for sharpness, face focus, and dHash."""
    timestamp = read_capture_timestamp(path)
    img: Image.Image = load_oriented_preview(path, cache_dir=cache_dir)
    orig_w, orig_h = img.size

    # Standardize working size to max edge 1200px for fair scoring
    max_edge = max(orig_w, orig_h)
    if max_edge > 1200:
        scale = 1200.0 / max_edge
        work_w = max(1, int(round(orig_w * scale)))
        work_h = max(1, int(round(orig_h * scale)))
        work_img = img.resize((work_w, work_h), Image.Resampling.BILINEAR)
    else:
        work_img = img

    gray = cv2.cvtColor(np.asarray(work_img), cv2.COLOR_RGB2GRAY)
    wh, ww = gray.shape

    # Gentle Gaussian smoothing on sharpness copy suppresses high-ISO sensor noise
    meas_gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    is_night = float(np.percentile(gray, 75)) < 48.0

    dhash = _compute_dhash(gray)
    top_mean, peak_score, peak_x, peak_y = _tile_sharpness_map(
        meas_gray, grid=8, is_night=is_night
    )

    faces = _detect_faces(gray)
    face_count = len(faces)
    face_sharpness: Optional[float] = None
    face_box: Optional[list[float]] = None
    misfocus = False
    focus_x, focus_y = peak_x, peak_y

    effective_threshold = blur_threshold * (0.55 if is_night else 1.0)

    if faces:
        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        face_patch = meas_gray[fy : fy + fh, fx : fx + fw]
        face_sharpness = round(_tenengrad_and_laplacian(face_patch), 1)
        focus_x = round((fx + fw / 2.0) / ww, 4)
        focus_y = round((fy + fh / 2.0) / wh, 4)
        face_box = [
            round(fx / ww, 4),
            round(fy / wh, 4),
            round(fw / ww, 4),
            round(fh / wh, 4),
        ]
        if face_sharpness < peak_score * 0.42 and face_sharpness < (effective_threshold * 1.35):
            misfocus = True
        subject_sharpness = face_sharpness
    else:
        subject_sharpness = top_mean

    blurry = (top_mean < effective_threshold) or (
        face_sharpness is not None and face_sharpness < (effective_threshold * 0.85)
    )

    return PhotoMetrics(
        path=str(path),
        filename=path.name,
        timestamp=timestamp,
        width=orig_w,
        height=orig_h,
        sharpness=round(top_mean, 1),
        subject_sharpness=round(subject_sharpness, 1),
        face_count=face_count,
        face_sharpness=face_sharpness,
        face_box=face_box,
        focus_x=round(focus_x, 4),
        focus_y=round(focus_y, 4),
        is_night=is_night,
        misfocus=misfocus,
        blurry=blurry,
        dhash=dhash,
    )


def group_and_suggest(
    items: list[PhotoMetrics],
    burst_gap_sec: float = 2.5,
    hash_threshold: int = 18,
    group_static_dups: bool = False,
    blur_threshold: float = 82.0,
) -> list[dict[str, Any]]:
    """Group chronologically sorted photos into bursts and assign culling suggestions."""
    ordered = sorted(items, key=lambda m: (m.timestamp, m.filename.lower()))
    if not ordered:
        return []

    groups: list[list[PhotoMetrics]] = [[ordered[0]]]
    for cur in ordered[1:]:
        prev = groups[-1][-1]
        dt = abs(cur.timestamp - prev.timestamp)
        dist = hamming_distance(cur.dhash, prev.dhash)
        same_rapid_burst = dt <= min(1.2, burst_gap_sec) and dist <= 26
        same_scene_burst = dt <= burst_gap_sec and dist <= hash_threshold
        near_identical_dup = group_static_dups and (dt <= 25.0 and dist <= 10)
        if same_rapid_burst or same_scene_burst or near_identical_dup:
            groups[-1].append(cur)
        else:
            groups.append([cur])

    results: list[dict[str, Any]] = []
    burst_counter = 0
    for grp in groups:
        is_burst = len(grp) >= 2
        burst_id: Optional[str] = None
        best_path: Optional[str] = None
        best_score = 0.0
        if is_burst:
            burst_counter += 1
            burst_id = f"B{burst_counter:03d}"
            has_faces = any(m.face_count > 0 for m in grp)
            if has_faces:
                winner = max(
                    grp,
                    key=lambda m: (
                        0 if m.misfocus else 1,
                        m.face_sharpness if m.face_sharpness is not None else m.sharpness * 0.6,
                    ),
                )
            else:
                winner = max(grp, key=lambda m: m.subject_sharpness)
            best_path = winner.path
            best_score = winner.subject_sharpness

        for m in grp:
            eff_thresh = blur_threshold * (0.55 if m.is_night else 1.0)
            rel_blur = (
                is_burst
                and (m.path != best_path)
                and (best_score > 0)
                and (m.subject_sharpness < best_score * 0.4)
                and (m.subject_sharpness < eff_thresh * 1.5)
            )
            is_blur = m.blurry or rel_blur
            if is_burst:
                if m.path == best_path:
                    suggestion = "reject" if (m.blurry and m.misfocus) else "best"
                elif is_blur or m.misfocus:
                    suggestion = "reject"
                else:
                    suggestion = "duplicate"
            else:
                suggestion = "reject" if (is_blur or m.misfocus) else "ok"

            results.append(
                {
                    "path": m.path,
                    "filename": m.filename,
                    "timestamp": m.timestamp,
                    "width": m.width,
                    "height": m.height,
                    "sharpness": m.sharpness,
                    "subject_sharpness": m.subject_sharpness,
                    "face_count": m.face_count,
                    "face_sharpness": m.face_sharpness,
                    "face_box": m.face_box,
                    "focus_x": m.focus_x,
                    "focus_y": m.focus_y,
                    "is_night": m.is_night,
                    "misfocus": m.misfocus,
                    "blurry": is_blur,
                    "burst_id": burst_id,
                    "burst_size": len(grp),
                    "is_burst_best": (m.path == best_path),
                    "suggestion": suggestion,
                    "decision": suggestion,
                    "reviewed": False,
                }
            )

    return results
