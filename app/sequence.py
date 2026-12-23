"""Burst sequence / stroboscope composite generator (auto-aligned motion phases)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from app.preview import load_oriented_preview


def _align_to_reference(ref_gray: np.ndarray, img_rgb: np.ndarray) -> np.ndarray:
    """Align img_rgb to ref_gray using fast ORB homography/affine fallback."""
    h, w = ref_gray.shape[:2]
    scale = min(1.0, 640.0 / max(w, h))
    small_w = max(64, int(round(w * scale)))
    small_h = max(64, int(round(h * scale)))

    ref_s = cv2.resize(ref_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    cur_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    cur_s = cv2.resize(cur_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    orb = cv2.ORB_create(nfeatures=600)
    kp1, des1 = orb.detectAndCompute(ref_s, None)
    kp2, des2 = orb.detectAndCompute(cur_s, None)
    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return img_rgb

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des2, des1), key=lambda m: m.distance)[:80]
    if len(matches) < 10:
        return img_rgb

    src_pts = np.float32([kp2[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2) / scale
    dst_pts = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2) / scale
    mat, inliers = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=4.0
    )
    if mat is None or inliers is None or int(np.sum(inliers)) < 8:
        return img_rgb

    return cv2.warpAffine(
        img_rgb,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def build_sequence_composite(
    paths: list[Path],
    cache_dir: Optional[Path] = None,
    max_frames: int = 10,
) -> Image.Image:
    """Create a stroboscope action composite from a burst of photos."""
    if len(paths) < 2:
        raise ValueError("Mindestens 2 Bilder für ein Sequenz-Bild nötig")

    selected = paths[:max_frames]
    frames: list[np.ndarray] = []
    ref_size: Optional[tuple[int, int]] = None
    ref_gray: Optional[np.ndarray] = None

    for p in selected:
        im = load_oriented_preview(p, cache_dir=cache_dir)
        if ref_size is None:
            ref_size = im.size
            arr = np.asarray(im, dtype=np.uint8)
            ref_gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            frames.append(arr)
        else:
            if im.size != ref_size:
                im = im.resize(ref_size, Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)
            assert ref_gray is not None
            frames.append(_align_to_reference(ref_gray, arr))

    stack = np.stack(frames, axis=0)  # (N, H, W, 3)
    median_bg = np.median(stack, axis=0).astype(np.float32)

    # For each pixel, find how strongly each frame deviates from the static median background
    diffs = np.linalg.norm(stack.astype(np.float32) - median_bg[None, :, :, :], axis=3)  # (N, H, W)
    # Smooth diff maps to keep subjects solid and suppress sensor noise
    smooth_diffs = np.empty_like(diffs)
    for i in range(len(frames)):
        smooth_diffs[i] = cv2.GaussianBlur(diffs[i], (11, 11), 3.0)

    best_idx = np.argmax(smooth_diffs, axis=0)  # (H, W)
    best_diff = np.max(smooth_diffs, axis=0)  # (H, W)

    # Adaptive motion threshold so only truly moving subjects are composited onto the clean background
    p85 = float(np.percentile(best_diff, 85.0))
    motion_thresh = max(24.0, min(55.0, p85 * 1.15))
    alpha = np.clip((best_diff - motion_thresh * 0.7) / max(12.0, motion_thresh * 0.6), 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (7, 7), 1.5)

    # Gather pixels from the winning motion frame at each (y, x)
    h, w = best_idx.shape
    ys, xs = np.indices((h, w))
    moving_rgb = stack[best_idx, ys, xs].astype(np.float32)

    composite = median_bg * (1.0 - alpha[:, :, None]) + moving_rgb * alpha[:, :, None]
    return Image.fromarray(np.clip(composite, 0, 255).astype(np.uint8))


def build_sequence_jpeg_bytes(
    paths: list[Path],
    cache_dir: Optional[Path] = None,
    max_frames: int = 10,
) -> bytes:
    im = build_sequence_composite(paths, cache_dir=cache_dir, max_frames=max_frames)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return buf.getvalue()
