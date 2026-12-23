"""Image sharpness, AI person/face detection, Sony AF focus, and burst ranking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from app.preview import load_oriented_preview, read_exif_full
from app.vision import SubjectDetection, detect_subjects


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
    person_count: int
    animal_count: int
    face_sharpness: Optional[float]
    face_visibility: float
    face_box: Optional[list[float]]
    person_box: Optional[list[float]]
    animal_box: Optional[list[float]]
    animal_label: Optional[str]
    focus_source: str  # face | person | animal | camera_af | sharpness_map
    focus_x: float
    focus_y: float
    is_night: bool
    misfocus: bool
    blurry: bool
    dhash: int
    shutter_speed: Optional[str] = None
    aperture: Optional[str] = None
    iso: Optional[int] = None
    focal_length: Optional[str] = None
    exposure_bias: Optional[str] = None
    capture_time: Optional[str] = None
    eyes_open: Optional[bool] = None
    hist: Optional[list[int]] = None
    clip_high_pct: float = 0.0
    clip_low_pct: float = 0.0


def _compute_dhash(gray: np.ndarray) -> int:
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_histogram_and_clipping(gray: np.ndarray) -> tuple[list[int], float, float]:
    """Compute a 32-bin normalized luminance histogram (0..100) and highlight/shadow clipping %."""
    if gray.size == 0:
        return ([0] * 32, 0.0, 0.0)
    counts, _ = np.histogram(gray, bins=32, range=(0, 256))
    peak = int(np.max(counts))
    hist = [int(round((int(c) / peak) * 100)) for c in counts] if peak > 0 else [0] * 32
    clip_high = round(float(np.mean(gray >= 250)) * 100.0, 1)
    clip_low = round(float(np.mean(gray <= 5)) * 100.0, 1)
    return hist, clip_high, clip_low


def _tenengrad_and_laplacian(gray_region: np.ndarray) -> float:
    if gray_region.size < 64:
        return 0.0
    gx = cv2.Sobel(gray_region, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_region, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    lap = cv2.Laplacian(gray_region, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(lap))
    return float(np.sqrt(tenengrad) * 1.35 + np.sqrt(lap_var) * 2.6)


def _crop_box(gray: np.ndarray, box: list[float]) -> np.ndarray:
    h, w = gray.shape
    x0 = max(0, min(w - 1, int(round(box[0] * w))))
    y0 = max(0, min(h - 1, int(round(box[1] * h))))
    x1 = max(x0 + 1, min(w, int(round((box[0] + box[2]) * w))))
    y1 = max(y0 + 1, min(h, int(round((box[1] + box[3]) * h))))
    return gray[y0:y1, x0:x1]


def _box_sharpness(meas_gray: np.ndarray, box: list[float]) -> float:
    patch = _crop_box(meas_gray, box)
    if patch.size < 64:
        return 0.0
    # When a box is tall (full person), check top-half tiles so dark trousers don't dilute head sharpness
    ph, pw = patch.shape
    if ph >= 96 and pw >= 96:
        mid_y, mid_x = ph // 2, pw // 2
        quads = [
            _tenengrad_and_laplacian(patch[:mid_y, :mid_x]),
            _tenengrad_and_laplacian(patch[:mid_y, mid_x:]),
            _tenengrad_and_laplacian(patch[mid_y:, :mid_x]),
            _tenengrad_and_laplacian(patch[mid_y:, mid_x:]),
        ]
        quads.sort(reverse=True)
        return float(np.mean(quads[:2]))
    return _tenengrad_and_laplacian(patch)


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


def _point_in_box(pt: Optional[tuple[float, float]], box: list[float]) -> bool:
    if pt is None:
        return False
    ax, ay = pt
    return box[0] <= ax <= box[0] + box[2] and box[1] <= ay <= box[1] + box[3]


def _pick_main_subject(
    subjects: list[SubjectDetection],
    af_point: Optional[tuple[float, float]],
) -> SubjectDetection:
    if af_point is not None:
        inside = [s for s in subjects if _point_in_box(af_point, s.box)]
        if inside:
            return max(inside, key=lambda s: s.box[2] * s.box[3])
    return max(subjects, key=lambda s: (s.box[2] * s.box[3]) * (0.7 + 0.3 * s.confidence))


def analyze_image(
    path: Path,
    cache_dir: Optional[Path] = None,
    blur_threshold: float = 82.0,
) -> PhotoMetrics:
    """Analyze a single RAW or JPEG image for sharpness, person/face focus, and dHash."""
    timestamp, af_point, jpeg_loc, orientation, exposure = read_exif_full(path)
    img: Image.Image = load_oriented_preview(
        path, cache_dir=cache_dir, jpeg_loc=jpeg_loc, orientation=orientation
    )
    orig_w, orig_h = img.size

    max_edge = max(orig_w, orig_h)
    if max_edge > 1200:
        scale = 1200.0 / max_edge
        work_w = max(1, int(round(orig_w * scale)))
        work_h = max(1, int(round(orig_h * scale)))
        work_img = img.resize((work_w, work_h), Image.Resampling.BILINEAR)
    else:
        work_img = img

    rgb = np.asarray(work_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Gentle Gaussian smoothing on sharpness copy suppresses high-ISO sensor noise
    meas_gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    is_night = float(np.percentile(gray, 75)) < 48.0
    hist, clip_high_pct, clip_low_pct = compute_histogram_and_clipping(gray)

    dhash = _compute_dhash(gray)
    top_mean, peak_score, peak_x, peak_y = _tile_sharpness_map(
        meas_gray, grid=8, is_night=is_night
    )

    faces, persons, animals = detect_subjects(rgb)
    face_count = len(faces)
    person_count = len(persons)
    animal_count = len(animals)
    face_sharpness: Optional[float] = None
    face_visibility = 0.0
    face_box: Optional[list[float]] = None
    person_box: Optional[list[float]] = None
    animal_box: Optional[list[float]] = None
    animal_label: Optional[str] = None
    eyes_open: Optional[bool] = None
    focus_source = "sharpness_map"
    misfocus = False
    focus_x, focus_y = peak_x, peak_y
    subject_sharpness = top_mean

    effective_threshold = blur_threshold * (0.55 if is_night else 1.0)
    af_on_animal = any(_point_in_box(af_point, a.box) for a in animals)
    af_on_person = any(_point_in_box(af_point, p.box) for p in persons)

    if faces:
        best_face = max(faces, key=lambda f: f.box[2] * f.box[3] * f.confidence)
        face_box = best_face.box
        face_visibility = best_face.face_visibility
        eyes_open = best_face.eyes_open
        face_sharpness = round(_box_sharpness(meas_gray, best_face.box), 1)
        focus_x = round(best_face.box[0] + best_face.box[2] / 2.0, 4)
        focus_y = round(best_face.box[1] + best_face.box[3] / 2.0, 4)
        focus_source = "face"
        subject_sharpness = face_sharpness
        if persons:
            main_p = _pick_main_subject(persons, (focus_x, focus_y))
            person_box = main_p.box
            face_visibility = max(face_visibility, main_p.face_visibility)
        if face_sharpness < peak_score * 0.42 and face_sharpness < (effective_threshold * 1.35):
            misfocus = True
    elif animals and (not persons or (af_on_animal and not af_on_person)):
        main_a = _pick_main_subject(animals, af_point)
        animal_box = main_a.box
        animal_label = main_a.label or "Tier"
        upper_box = main_a.head_box or main_a.box
        upper_sharp = _box_sharpness(meas_gray, upper_box)
        body_sharp = _box_sharpness(meas_gray, main_a.box)
        if _point_in_box(af_point, main_a.box):
            ax, ay = af_point  # type: ignore[misc]
            af_box = [max(0.0, ax - 0.09), max(0.0, ay - 0.09), 0.18, 0.18]
            af_sharp = _box_sharpness(meas_gray, af_box)
            focus_x, focus_y = ax, ay
            subject_sharpness = round(max(af_sharp, upper_sharp, body_sharp), 1)
        else:
            focus_x = round(upper_box[0] + upper_box[2] / 2.0, 4)
            focus_y = round(upper_box[1] + upper_box[3] / 2.0, 4)
            subject_sharpness = round(max(upper_sharp, body_sharp), 1)
        focus_source = "animal"
        if subject_sharpness < (effective_threshold * 0.85) and peak_score > subject_sharpness * 2.2:
            misfocus = True
    elif persons:
        main_p = _pick_main_subject(persons, af_point)
        person_box = main_p.box
        face_visibility = main_p.face_visibility
        head_or_body = main_p.head_box or main_p.box
        head_sharp = _box_sharpness(meas_gray, head_or_body)
        body_sharp = _box_sharpness(meas_gray, main_p.box)
        subject_sharpness = round(max(head_sharp, body_sharp), 1)
        if face_visibility >= 0.35:
            face_sharpness = round(head_sharp, 1)
        focus_x = round(head_or_body[0] + head_or_body[2] / 2.0, 4)
        focus_y = round(head_or_body[1] + head_or_body[3] / 2.0, 4)
        focus_source = "person"
        if subject_sharpness < (effective_threshold * 0.85) and peak_score > subject_sharpness * 2.2:
            misfocus = True
    elif af_point is not None:
        ax, ay = af_point
        af_box = [max(0.0, ax - 0.11), max(0.0, ay - 0.11), 0.22, 0.22]
        af_sharp = round(_box_sharpness(meas_gray, af_box), 1)
        focus_x, focus_y = ax, ay
        focus_source = "camera_af"
        subject_sharpness = af_sharp if af_sharp > 0 else top_mean
        if af_sharp < (effective_threshold * 0.75) and peak_score > af_sharp * 2.6:
            misfocus = True

    blurry = (subject_sharpness < effective_threshold and top_mean < effective_threshold) or (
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
        person_count=person_count,
        animal_count=animal_count,
        face_sharpness=face_sharpness,
        face_visibility=round(face_visibility, 3),
        face_box=face_box,
        person_box=person_box,
        animal_box=animal_box,
        animal_label=animal_label,
        focus_source=focus_source,
        focus_x=round(focus_x, 4),
        focus_y=round(focus_y, 4),
        is_night=is_night,
        misfocus=misfocus,
        blurry=blurry,
        dhash=dhash,
        shutter_speed=exposure.get("shutter_speed"),
        aperture=exposure.get("aperture"),
        iso=exposure.get("iso"),
        focal_length=exposure.get("focal_length"),
        exposure_bias=exposure.get("exposure_bias"),
        capture_time=exposure.get("capture_time"),
        eyes_open=eyes_open,
        hist=hist,
        clip_high_pct=clip_high_pct,
        clip_low_pct=clip_low_pct,
    )


def _is_base_blurry(item: dict[str, Any], blur_threshold: float) -> bool:
    eff_thresh = blur_threshold * (0.55 if item.get("is_night") else 1.0)
    face_sharp = item.get("face_sharpness")
    if face_sharp is not None and face_sharp < (eff_thresh * 0.85):
        return True
    return bool(item.get("subject_sharpness", 0.0) < eff_thresh and item.get("sharpness", 0.0) < eff_thresh)


def _apply_group_ranking(
    group_dicts: list[dict[str, Any]],
    burst_id: Optional[str],
    blur_threshold: float = 82.0,
    preserve_reviewed_decision: bool = False,
    reset_reviewed: bool = False,
) -> None:
    """Rank items inside a single burst (or standalone photo) in-place."""
    is_burst = len(group_dicts) >= 2 and burst_id is not None
    best_path: Optional[str] = None
    best_score = 0.0

    if is_burst:
        sharp_candidates = [
            d for d in group_dicts if not (_is_base_blurry(d, blur_threshold) or d.get("misfocus"))
        ]
        sharp_peak = max((d.get("subject_sharpness", 0.0) for d in sharp_candidates), default=0.0)

        def _burst_rank(d: dict[str, Any]) -> tuple[int, int, int, float, float]:
            base_blur = _is_base_blurry(d, blur_threshold)
            is_clean = 0 if (base_blur or d.get("misfocus")) else 1
            subj_sharp = float(d.get("subject_sharpness", 0.0))
            is_near_peak = 1 if (sharp_peak > 0 and subj_sharp >= sharp_peak * 0.72) else 0
            eyes_ok = 0 if (d.get("eyes_open") is False and is_clean and is_near_peak) else 1
            vis_val = float(d.get("face_visibility", 0.0))
            has_face_hint = 1 if (vis_val >= 0.35 and is_clean and is_near_peak) else 0
            vis = vis_val if (is_clean and is_near_peak) else 0.0
            return (is_clean, eyes_ok, has_face_hint, round(vis, 2), subj_sharp)

        winner = max(group_dicts, key=_burst_rank)
        best_path = winner["path"]
        best_score = float(winner.get("subject_sharpness", 0.0))

    for d in group_dicts:
        eff_thresh = blur_threshold * (0.55 if d.get("is_night") else 1.0)
        base_blur = _is_base_blurry(d, blur_threshold)
        subj_sharp = float(d.get("subject_sharpness", 0.0))
        rel_blur = (
            is_burst
            and (d["path"] != best_path)
            and (best_score > 0)
            and (subj_sharp < best_score * 0.4)
            and (subj_sharp < eff_thresh * 1.5)
        )
        is_blur = base_blur or rel_blur
        if is_burst:
            if d["path"] == best_path:
                suggestion = "reject" if (base_blur and d.get("misfocus")) else "best"
            elif is_blur or d.get("misfocus"):
                suggestion = "reject"
            else:
                suggestion = "duplicate"
        else:
            suggestion = "reject" if (is_blur or d.get("misfocus")) else "ok"

        d["blurry"] = is_blur
        d["burst_id"] = burst_id if is_burst else None
        d["burst_size"] = len(group_dicts) if is_burst else 1
        d["is_burst_best"] = (d["path"] == best_path) if is_burst else False
        d["suggestion"] = suggestion
        if reset_reviewed:
            d["reviewed"] = False
            if d.get("decision") != "reject":
                d["decision"] = suggestion
        elif not preserve_reviewed_decision or not d.get("reviewed"):
            d["decision"] = suggestion
        elif not is_burst and d.get("decision") == "duplicate":
            d["decision"] = suggestion


def group_and_suggest(
    items: list[PhotoMetrics],
    burst_gap_sec: float = 2.5,
    hash_threshold: int = 18,
    group_static_dups: bool = False,
    blur_threshold: float = 82.0,
) -> list[dict[str, Any]]:
    """Group chronologically sorted photos into bursts and rank sharpest + visible face first."""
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
        if is_burst:
            burst_counter += 1
            burst_id = f"B{burst_counter:03d}"

        grp_dicts = [
            {
                "path": m.path,
                "filename": m.filename,
                "timestamp": m.timestamp,
                "width": m.width,
                "height": m.height,
                "sharpness": m.sharpness,
                "subject_sharpness": m.subject_sharpness,
                "face_count": m.face_count,
                "person_count": m.person_count,
                "animal_count": m.animal_count,
                "face_sharpness": m.face_sharpness,
                "face_visibility": m.face_visibility,
                "face_box": m.face_box,
                "person_box": m.person_box,
                "animal_box": m.animal_box,
                "animal_label": m.animal_label,
                "focus_source": m.focus_source,
                "focus_x": m.focus_x,
                "focus_y": m.focus_y,
                "is_night": m.is_night,
                "misfocus": m.misfocus,
                "blurry": m.blurry,
                "shutter_speed": m.shutter_speed,
                "aperture": m.aperture,
                "iso": m.iso,
                "focal_length": m.focal_length,
                "exposure_bias": m.exposure_bias,
                "capture_time": m.capture_time,
                "eyes_open": m.eyes_open,
                "hist": m.hist,
                "clip_high_pct": m.clip_high_pct,
                "clip_low_pct": m.clip_low_pct,
                "reviewed": False,
            }
            for m in grp
        ]
        _apply_group_ranking(grp_dicts, burst_id, blur_threshold=blur_threshold)
        results.extend(grp_dicts)

    return results


def split_burst_items(
    items: list[dict[str, Any]],
    burst_id: str,
    split_path: str,
    blur_threshold: float = 82.0,
) -> list[dict[str, Any]]:
    """Split a burst group starting at split_path so split_path and all following items form a new group."""
    burst_indices = [idx for idx, it in enumerate(items) if it.get("burst_id") == burst_id]
    if len(burst_indices) < 2:
        raise ValueError("Serie nicht gefunden oder hat weniger als 2 Bilder")

    split_pos: Optional[int] = None
    for pos, idx in enumerate(burst_indices):
        if items[idx].get("path") == split_path:
            split_pos = pos
            break
    if split_pos is None:
        raise ValueError("Bild nicht in dieser Serie gefunden")
    if split_pos == 0:
        raise ValueError("Teilen ab dem ersten Bild der Serie nicht möglich")

    head_items = [items[i] for i in burst_indices[:split_pos]]
    tail_items = [items[i] for i in burst_indices[split_pos:]]

    existing_ids = {str(it.get("burst_id")) for it in items if it.get("burst_id")}
    base_id = re.sub(r"-\d+$", "", burst_id)
    suffix = 2
    while f"{base_id}-{suffix}" in existing_ids:
        suffix += 1
    next_id = f"{base_id}-{suffix}"

    if len(head_items) == 1:
        head_bid: Optional[str] = None
        tail_bid: Optional[str] = burst_id if len(tail_items) >= 2 else None
    else:
        head_bid = burst_id
        tail_bid = next_id if len(tail_items) >= 2 else None

    _apply_group_ranking(
        head_items,
        head_bid,
        blur_threshold=blur_threshold,
        preserve_reviewed_decision=True,
    )
    _apply_group_ranking(
        tail_items,
        tail_bid,
        blur_threshold=blur_threshold,
        reset_reviewed=True,
    )
    return items


def merge_burst_with_previous(
    items: list[dict[str, Any]],
    target_path: str,
    blur_threshold: float = 82.0,
) -> tuple[list[dict[str, Any]], str]:
    """Merge the photo or burst at target_path with the immediately preceding photo or burst."""
    target_idx = next((i for i, it in enumerate(items) if it.get("path") == target_path), None)
    if target_idx is None:
        raise ValueError("Bild nicht im aktuellen Scan gefunden")

    cur_bid = items[target_idx].get("burst_id")
    if cur_bid:
        cur_indices = [i for i, it in enumerate(items) if it.get("burst_id") == cur_bid]
    else:
        cur_indices = [target_idx]

    first_cur_idx = cur_indices[0]
    if first_cur_idx == 0:
        raise ValueError("Kein vorheriges Bild zum Verbinden vorhanden")

    prev_item = items[first_cur_idx - 1]
    prev_bid = prev_item.get("burst_id")
    if prev_bid:
        prev_indices = [i for i, it in enumerate(items) if it.get("burst_id") == prev_bid]
    else:
        prev_indices = [first_cur_idx - 1]

    if prev_bid and cur_bid and prev_bid == cur_bid:
        raise ValueError("Bilder gehören bereits zur selben Serie")

    merged_bid = prev_bid or cur_bid
    if not merged_bid:
        existing_nums = []
        for it in items:
            bid = str(it.get("burst_id") or "")
            m = re.match(r"^B(\d+)", bid)
            if m:
                existing_nums.append(int(m.group(1)))
        next_num = (max(existing_nums) + 1) if existing_nums else 1
        merged_bid = f"B{next_num:03d}"

    combined = [items[i] for i in sorted(set(prev_indices + cur_indices))]
    _apply_group_ranking(
        combined,
        merged_bid,
        blur_threshold=blur_threshold,
        reset_reviewed=True,
    )
    return items, str(merged_bid)
