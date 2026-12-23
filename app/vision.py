"""Local thread-safe AI person, pose, and face detection using OpenCV ONNX."""

from __future__ import annotations

import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.paths import get_models_dir

MODELS_DIR = get_models_dir()
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YOLO_POSE_PATH = MODELS_DIR / "yolov8n-pose.onnx"
YOLO_OBJ_PATH = MODELS_DIR / "yolov8n.onnx"

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YOLO_POSE_URL = (
    "https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8n-pose.onnx"
)
YOLO_OBJ_URL = (
    "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
)

ANIMAL_CLASSES = {
    14: "Vogel",
    15: "Katze",
    16: "Hund",
    17: "Pferd",
    18: "Schaf",
    19: "Kuh",
    20: "Elefant",
    21: "Bär",
}

_download_lock = threading.Lock()
_models_ready = False
_thread_local = threading.local()


@dataclass
class SubjectDetection:
    kind: str  # "face" | "person" | "animal"
    box: list[float]  # [x, y, w, h] normalized 0..1
    head_box: Optional[list[float]]  # [x, y, w, h] normalized 0..1
    confidence: float
    face_visibility: float  # 0.0 (back of head) .. 1.0 (clear frontal face)
    label: Optional[str] = None
    eyes_open: Optional[bool] = None


def ensure_models() -> tuple[bool, bool, bool]:
    """Download YuNet, YOLOv8n-pose, and YOLOv8n ONNX models once if missing."""
    global _models_ready
    if _models_ready:
        return True, True, True
    with _download_lock:
        if _models_ready:
            return True, True, True
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for path, url in (
            (YUNET_PATH, YUNET_URL),
            (YOLO_POSE_PATH, YOLO_POSE_URL),
            (YOLO_OBJ_PATH, YOLO_OBJ_URL),
        ):
            if not path.is_file() or path.stat().st_size < 10_000:
                try:
                    tmp = path.with_suffix(".tmp")
                    urllib.request.urlretrieve(url, tmp)
                    tmp.replace(path)
                except Exception:
                    pass
        ready = (YUNET_PATH.is_file(), YOLO_POSE_PATH.is_file(), YOLO_OBJ_PATH.is_file())
        if all(ready):
            _models_ready = True
        return ready


def _get_yolo_net() -> Optional[cv2.dnn.Net]:
    net = getattr(_thread_local, "yolo_net", None)
    if net is None and YOLO_POSE_PATH.is_file():
        net = cv2.dnn.readNetFromONNX(str(YOLO_POSE_PATH))
        _thread_local.yolo_net = net
    return net


def _get_yolo_obj_net() -> Optional[cv2.dnn.Net]:
    net = getattr(_thread_local, "yolo_obj_net", None)
    if net is None and YOLO_OBJ_PATH.is_file():
        net = cv2.dnn.readNetFromONNX(str(YOLO_OBJ_PATH))
        _thread_local.yolo_obj_net = net
    return net


def _get_yunet() -> Optional[cv2.FaceDetectorYN]:
    det = getattr(_thread_local, "yunet", None)
    if det is None and YUNET_PATH.is_file():
        det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), 0.55, 0.3, 15)
        _thread_local.yunet = det
    return det


def _get_eye_cascade() -> Optional[cv2.CascadeClassifier]:
    cas = getattr(_thread_local, "eye_cascade", None)
    if cas is None:
        xml_path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
        if xml_path.is_file():
            loaded = cv2.CascadeClassifier(str(xml_path))
            if not loaded.empty():
                cas = loaded
                _thread_local.eye_cascade = cas
    return cas


def _estimate_eyes_open(
    bgr: np.ndarray,
    fx: float,
    fy: float,
    fw: float,
    fh: float,
    re_x: float,
    re_y: float,
    le_x: float,
    le_y: float,
    score: float,
) -> Optional[bool]:
    """Conservative blink check on large frontal faces using Haar eye cascade + landmark contrast."""
    if fw < 72 or fh < 72 or score < 0.72:
        return None
    h, w = bgr.shape[:2]
    x0 = max(0, int(round(fx)))
    y0 = max(0, int(round(fy)))
    x1 = min(w, int(round(fx + fw)))
    y1 = min(h, int(round(fy + fh * 0.6)))
    if x1 - x0 < 48 or y1 - y0 < 32:
        return None

    upper_gray = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cas = _get_eye_cascade()
    if cas is not None:
        min_w = max(12, int(fw * 0.12))
        min_h = max(8, int(fh * 0.08))
        eyes = cas.detectMultiScale(upper_gray, scaleFactor=1.1, minNeighbors=3, minSize=(min_w, min_h))
        if len(eyes) >= 1:
            return True

    # Fallback: check vertical contrast right on YuNet's two eye landmarks
    stds: list[float] = []
    pw = max(6, int(fw * 0.11))
    ph = max(4, int(fh * 0.06))
    full_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    for ex, ey in ((re_x, re_y), (le_x, le_y)):
        ex0 = max(0, int(round(ex)) - pw)
        ey0 = max(0, int(round(ey)) - ph)
        ex1 = min(w, int(round(ex)) + pw)
        ey1 = min(h, int(round(ey)) + ph)
        patch = full_gray[ey0:ey1, ex0:ex1]
        if patch.size >= 36:
            stds.append(float(np.std(patch)))
    if len(stds) == 2 and max(stds) < 14.0:
        return False
    return None


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _detect_faces_yunet(bgr: np.ndarray) -> list[tuple[list[float], float, Optional[bool]]]:
    det = _get_yunet()
    if det is None:
        return []
    h, w = bgr.shape[:2]
    try:
        det.setInputSize((w, h))
        _, raw = det.detect(bgr)
    except cv2.error:
        return []
    if raw is None or len(raw) == 0:
        return []

    out: list[tuple[list[float], float, Optional[bool]]] = []
    for row in raw:
        fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        score = float(row[14])
        nx = max(0.0, min(1.0, fx / w))
        ny = max(0.0, min(1.0, fy / h))
        nw = max(0.01, min(1.0 - nx, fw / w))
        nh = max(0.01, min(1.0 - ny, fh / h))
        eyes_open = _estimate_eyes_open(
            bgr, fx, fy, fw, fh,
            float(row[4]), float(row[5]), float(row[6]), float(row[7]),
            score,
        )
        out.append(([nx, ny, nw, nh], score, eyes_open))
    return out


def _letterbox_blob(bgr: np.ndarray) -> tuple[np.ndarray, float, int, int, int, int]:
    h, w = bgr.shape[:2]
    scale = min(640.0 / w, 640.0 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (640 - nw) // 2, (640 - nh) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (640, 640), swapRB=True, crop=False)
    return blob, scale, pad_x, pad_y, w, h


def _detect_persons_yolo_pose(
    bgr: np.ndarray,
    conf_thresh: float = 0.42,
    blob_info: Optional[tuple[np.ndarray, float, int, int, int, int]] = None,
) -> list[SubjectDetection]:
    net = _get_yolo_net()
    if net is None:
        return []
    blob, scale, pad_x, pad_y, w, h = blob_info if blob_info is not None else _letterbox_blob(bgr)

    try:
        net.setInput(blob)
        out = net.forward()  # (1, 56, 8400)
    except cv2.error:
        return []

    preds = out[0].T
    confs = preds[:, 4]
    mask = confs >= conf_thresh
    if not np.any(mask):
        return []

    cand = preds[mask]
    boxes_xywh = []
    scores = []
    for row in cand:
        cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        boxes_xywh.append([cx - bw / 2.0, cy - bh / 2.0, bw, bh])
        scores.append(float(row[4]))

    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, 0.45)
    if len(indices) == 0:
        return []

    results: list[SubjectDetection] = []
    for idx_arr in indices:
        idx = int(idx_arr[0] if isinstance(idx_arr, (list, tuple, np.ndarray)) else idx_arr)
        row = cand[idx]
        bx, by, bw, bh = boxes_xywh[idx]

        # Unpad and normalize to 0..1 in original image
        nx = max(0.0, min(1.0, (bx - pad_x) / (scale * w)))
        ny = max(0.0, min(1.0, (by - pad_y) / (scale * h)))
        nw_norm = max(0.02, min(1.0 - nx, bw / (scale * w)))
        nh_norm = max(0.02, min(1.0 - ny, bh / (scale * h)))
        p_box = [round(nx, 4), round(ny, 4), round(nw_norm, 4), round(nh_norm, 4)]

        # COCO keypoints: 0=nose, 1=l_eye, 2=r_eye, 3=l_ear, 4=r_ear, 5=l_shoulder, 6=r_shoulder
        kpts = row[5:].reshape(17, 3)
        nose_c = float(kpts[0, 2])
        eye_c = max(float(kpts[1, 2]), float(kpts[2, 2]))
        both_eyes_c = min(float(kpts[1, 2]), float(kpts[2, 2]))
        ear_c = max(float(kpts[3, 2]), float(kpts[4, 2]))

        # Face visibility: nose + eyes indicate frontal/profile face; ears alone = side/back
        face_vis = 0.0
        if nose_c >= 0.45 or eye_c >= 0.45:
            face_vis = min(0.85, 0.35 * nose_c + 0.35 * eye_c + 0.15 * both_eyes_c)
        elif ear_c >= 0.55:
            face_vis = 0.15

        # Estimate head box from visible head keypoints (0..4), fallback to top 28% of person box
        vis_head_pts = []
        for k in range(5):
            if float(kpts[k, 2]) >= 0.35:
                kx = max(0.0, min(1.0, (float(kpts[k, 0]) - pad_x) / (scale * w)))
                ky = max(0.0, min(1.0, (float(kpts[k, 1]) - pad_y) / (scale * h)))
                vis_head_pts.append((kx, ky))

        if vis_head_pts:
            xs = [p[0] for p in vis_head_pts]
            ys = [p[1] for p in vis_head_pts]
            pad_h = max(0.035, min(nw_norm, nh_norm) * 0.22)
            hx1 = max(nx, min(xs) - pad_h)
            hy1 = max(ny, min(ys) - pad_h)
            hx2 = min(nx + nw_norm, max(xs) + pad_h)
            hy2 = min(ny + nh_norm, max(ys) + pad_h)
            head_box = [
                round(hx1, 4),
                round(hy1, 4),
                round(max(0.04, hx2 - hx1), 4),
                round(max(0.04, hy2 - hy1), 4),
            ]
        else:
            head_box = [
                round(nx + nw_norm * 0.15, 4),
                round(ny, 4),
                round(max(0.04, nw_norm * 0.7), 4),
                round(max(0.04, nh_norm * 0.28), 4),
            ]

        results.append(
            SubjectDetection(
                kind="person",
                box=p_box,
                head_box=head_box,
                confidence=round(float(row[4]), 3),
                face_visibility=round(face_vis, 3),
            )
        )
    return results


def _detect_animals_yolo(
    bgr: np.ndarray,
    conf_thresh: float = 0.40,
    blob_info: Optional[tuple[np.ndarray, float, int, int, int, int]] = None,
) -> list[SubjectDetection]:
    net = _get_yolo_obj_net()
    if net is None:
        return []
    blob, scale, pad_x, pad_y, w, h = blob_info if blob_info is not None else _letterbox_blob(bgr)
    try:
        net.setInput(blob)
        out = net.forward()  # (1, 84, 8400)
    except cv2.error:
        return []

    preds = out[0].T
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(preds)), cls_ids]
    animal_mask = np.isin(cls_ids, list(ANIMAL_CLASSES.keys())) & (confs >= conf_thresh)
    if not np.any(animal_mask):
        return []

    cand = preds[animal_mask]
    cand_cls = cls_ids[animal_mask]
    cand_conf = confs[animal_mask]
    boxes_xywh = []
    scores = []
    for row, sc in zip(cand, cand_conf):
        cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        boxes_xywh.append([cx - bw / 2.0, cy - bh / 2.0, bw, bh])
        scores.append(float(sc))

    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, 0.45)
    if len(indices) == 0:
        return []

    results: list[SubjectDetection] = []
    for idx_arr in indices:
        idx = int(idx_arr[0] if isinstance(idx_arr, (list, tuple, np.ndarray)) else idx_arr)
        bx, by, bw, bh = boxes_xywh[idx]
        nx = max(0.0, min(1.0, (bx - pad_x) / (scale * w)))
        ny = max(0.0, min(1.0, (by - pad_y) / (scale * h)))
        nw_norm = max(0.02, min(1.0 - nx, bw / (scale * w)))
        nh_norm = max(0.02, min(1.0 - ny, bh / (scale * h)))
        cls_id = int(cand_cls[idx])
        results.append(
            SubjectDetection(
                kind="animal",
                box=[round(nx, 4), round(ny, 4), round(nw_norm, 4), round(nh_norm, 4)],
                head_box=[
                    round(nx, 4),
                    round(ny, 4),
                    round(nw_norm, 4),
                    round(max(0.04, nh_norm * 0.55), 4),
                ],
                confidence=round(float(scores[idx]), 3),
                face_visibility=0.0,
                label=ANIMAL_CLASSES.get(cls_id, "Tier"),
            )
        )
    return results


def _box_matches_subject(inner: list[float], outer: list[float]) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    icx, icy = ix + iw / 2.0, iy + ih / 2.0
    return (ox <= icx <= ox + ow and oy <= icy <= oy + oh) or _iou(outer, inner) > 0.05


def detect_subjects(
    rgb_img: np.ndarray,
) -> tuple[list[SubjectDetection], list[SubjectDetection], list[SubjectDetection]]:
    """Return (faces, persons, animals) detected in an RGB numpy image."""
    ensure_models()
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)

    raw_faces = _detect_faces_yunet(bgr)
    faces = [
        SubjectDetection(
            kind="face",
            box=[round(v, 4) for v in fbox],
            head_box=[round(v, 4) for v in fbox],
            confidence=round(score, 3),
            face_visibility=round(min(1.0, 0.70 + 0.30 * score), 3),
            eyes_open=eyes_open,
        )
        for fbox, score, eyes_open in raw_faces
    ]

    blob_info = _letterbox_blob(bgr)
    persons = _detect_persons_yolo_pose(bgr, blob_info=blob_info)
    matched_face_indices: set[int] = set()
    for person in persons:
        for f_idx, f in enumerate(faces):
            if _box_matches_subject(f.box, person.box):
                matched_face_indices.add(f_idx)
                person.face_visibility = max(person.face_visibility, f.face_visibility)
                person.head_box = f.box

    has_unmatched_faces = len(matched_face_indices) < len(faces)
    animals = _detect_animals_yolo(bgr, blob_info=blob_info) if (not faces or has_unmatched_faces) else []

    if animals and has_unmatched_faces:
        filtered_faces: list[SubjectDetection] = []
        for f_idx, f in enumerate(faces):
            if f_idx in matched_face_indices:
                filtered_faces.append(f)
                continue
            matched_animal = next((a for a in animals if _box_matches_subject(f.box, a.box)), None)
            if matched_animal is not None:
                matched_animal.head_box = f.box
            else:
                filtered_faces.append(f)
        faces = filtered_faces

    return faces, persons, animals
