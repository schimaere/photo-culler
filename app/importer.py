"""SD card / folder import helper: auto-detection, day grouping, duplicate check, and safe copying."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Optional

import exifread

from app.preview import SUPPORTED_EXTS

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mts", ".m2ts", ".avi"}
ALL_MEDIA_EXTS = SUPPORTED_EXTS | VIDEO_EXTS
IGNORED_INDEX_DIRS = {
    ".culler_cache",
    ".culler_models",
    ".gallery",
    "_archiv_alt_kataloge",
    "cache",
    "system volume information",
    "$recycle.bin",
}
DEFAULT_VIDEOS_ROOT = Path(os.environ.get("PHOTO_CULLER_VIDEOS_ROOT", r"E:\Videos"))


def _get_volume_label(root_path: str) -> str:
    if os.name != "nt":
        return ""
    try:
        buf = ctypes.create_unicode_buffer(261)
        ok = ctypes.windll.kernel32.GetVolumeInformationW(
            ctypes.c_wchar_p(root_path),
            buf,
            len(buf),
            None,
            None,
            None,
            None,
            0,
        )
        return buf.value.strip() if ok else ""
    except Exception:
        return ""


def detect_import_sources(exclude_drives: Optional[set[str]] = None) -> list[dict[str, Any]]:
    """Detect connected SD cards / removable drives or drives containing a DCIM folder."""
    sources: list[dict[str, Any]] = []
    if os.name != "nt":
        return sources

    excluded = {d.upper().rstrip("\\/") for d in (exclude_drives or set())}
    excluded.add("C:")

    for code in range(ord("D"), ord("Z") + 1):
        drive = f"{chr(code)}:"
        root_str = f"{drive}\\"
        root = Path(root_str)
        if not root.exists():
            continue
        try:
            drive_type = int(ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root_str)))
        except Exception:
            drive_type = 0
        is_removable = drive_type == 2  # DRIVE_REMOVABLE
        has_dcim = (root / "DCIM").is_dir()
        has_sony_video = (root / "PRIVATE" / "M4ROOT" / "CLIP").is_dir()
        if drive in excluded and not (is_removable or has_dcim):
            continue
        if not (is_removable or has_dcim or has_sony_video):
            continue

        vol_label = _get_volume_label(root_str)
        display_label = f"{vol_label} ({drive})" if vol_label else f"Wechseldatenträger ({drive})"
        sources.append(
            {
                "path": root_str,
                "label": display_label,
                "removable": is_removable,
                "has_dcim": has_dcim,
                "has_sony_video": has_sony_video,
            }
        )
    return sources


def browse_for_folder(
    initial_dir: Optional[str] = None,
    title: str = "Quellordner / SD-Karte wählen",
) -> Optional[str]:
    """Open a native Windows folder browser dialog via an isolated tkinter subprocess."""
    script = (
        "import sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        "init_dir = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None\n"
        "title = sys.argv[2] if len(sys.argv) > 2 else 'Ordner wählen'\n"
        "chosen = filedialog.askdirectory(initialdir=init_dir, title=title, mustexist=True)\n"
        "print(chosen or '')\n"
    )
    init_arg = initial_dir if initial_dir and Path(initial_dir).is_dir() else ""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, init_arg, title],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    chosen = (proc.stdout or "").strip()
    return chosen or None


def build_imported_index(roots: list[Path]) -> dict[tuple[str, int], str]:
    """Index existing media files under target roots as (lowercase_name, size) -> folder."""
    index: dict[tuple[str, int], str] = {}
    for root in roots:
        if not root.is_dir():
            continue
        stack = [str(root)]
        while stack:
            cur_dir = stack.pop()
            try:
                with os.scandir(cur_dir) as it:
                    entries = list(it)
            except Exception:
                continue
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        low = entry.name.lower()
                        if entry.name.startswith(".") or low in IGNORED_INDEX_DIRS:
                            continue
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext not in ALL_MEDIA_EXTS:
                            continue
                        size = entry.stat().st_size
                        key = (entry.name.lower(), size)
                        cur_path = Path(cur_dir)
                        folder_str = (
                            str(cur_path.parent)
                            if cur_path.name.lower() == "_aussortiert"
                            else cur_dir
                        )
                        if key not in index or cur_path.name.lower() != "_aussortiert":
                            index[key] = folder_str
                except Exception:
                    continue
    return index


def read_fast_capture_timestamp(path: Path) -> float:
    """Quickly read EXIF DateTimeOriginal for photos, falling back to mtime."""
    ext = path.suffix.lower()
    if ext in SUPPORTED_EXTS:
        try:
            with path.open("rb") as fh:
                tags = exifread.process_file(
                    fh, details=False, stop_tag="DateTimeOriginal"
                )
            dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
            if dt_tag:
                dt = datetime.strptime(str(dt_tag).strip(), "%Y:%m:%d %H:%M:%S")
                return dt.timestamp()
        except Exception:
            pass
    try:
        return path.stat().st_mtime
    except Exception:
        return 0.0


def _scan_dir_media(root: Path, allowed_exts: set[str]) -> list[Path]:
    found: list[Path] = []
    if not root.is_dir():
        return found
    stack = [str(root)]
    while stack:
        cur_dir = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                entries = list(it)
        except Exception:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    low = entry.name.lower()
                    if entry.name.startswith(".") or low in IGNORED_INDEX_DIRS:
                        continue
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext in allowed_exts:
                        found.append(Path(entry.path))
            except Exception:
                continue
    return found


def collect_source_media(source_path: Path) -> list[Path]:
    """Collect photos and videos from a camera card (DCIM + Sony CLIP) or arbitrary folder."""
    dcim = source_path / "DCIM"
    sony_clip = source_path / "PRIVATE" / "M4ROOT" / "CLIP"
    if dcim.is_dir() or sony_clip.is_dir():
        files: list[Path] = []
        if dcim.is_dir():
            files.extend(_scan_dir_media(dcim, ALL_MEDIA_EXTS))
        if sony_clip.is_dir():
            files.extend(_scan_dir_media(sony_clip, VIDEO_EXTS))
        return sorted(files, key=lambda p: str(p).lower())
    return sorted(_scan_dir_media(source_path, ALL_MEDIA_EXTS), key=lambda p: str(p).lower())


def _inspect_media_file(
    path: Path,
    imported_index: dict[tuple[str, int], str],
) -> dict[str, Any]:
    size = path.stat().st_size
    ts = read_fast_capture_timestamp(path)
    day_str = datetime.fromtimestamp(ts).date().isoformat()
    is_video = path.suffix.lower() in VIDEO_EXTS
    matched_folder = imported_index.get((path.name.lower(), size))
    return {
        "path": str(path),
        "filename": path.name,
        "size": size,
        "timestamp": ts,
        "date": day_str,
        "kind": "video" if is_video else "photo",
        "already_imported": matched_folder is not None,
        "imported_in": matched_folder,
    }


def sanitize_folder_name(name: str, fallback: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', " ", name).strip(" .")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or fallback


def scan_import_source(
    source_path: Path,
    pictures_root: Path,
    videos_root: Path,
    max_day_gap: int = 2,
) -> dict[str, Any]:
    """Scan a card or folder, detect already-imported files, and cluster nearby days."""
    if not source_path.is_dir():
        raise ValueError(f"Quellordner nicht gefunden: {source_path}")

    media_files = collect_source_media(source_path)
    if not media_files:
        return {
            "source": str(source_path),
            "total_files": 0,
            "groups": [],
        }

    imported_index = build_imported_index([pictures_root, videos_root])
    workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inspected = list(
            pool.map(lambda p: _inspect_media_file(p, imported_index), media_files)
        )

    inspected.sort(key=lambda it: (it["timestamp"], it["filename"].lower()))

    # Cluster consecutive/nearby calendar dates
    day_buckets: dict[str, list[dict[str, Any]]] = {}
    for item in inspected:
        day_buckets.setdefault(item["date"], []).append(item)

    sorted_days = sorted(day_buckets.keys())
    clusters: list[list[str]] = [[sorted_days[0]]]
    for cur_day_str in sorted_days[1:]:
        prev_d = date.fromisoformat(clusters[-1][-1])
        cur_d = date.fromisoformat(cur_day_str)
        if (cur_d - prev_d).days <= max_day_gap:
            clusters[-1].append(cur_day_str)
        else:
            clusters.append([cur_day_str])

    pics_root_resolved = pictures_root.resolve()
    groups: list[dict[str, Any]] = []
    for idx, day_list in enumerate(clusters, start=1):
        group_files: list[dict[str, Any]] = []
        for d in day_list:
            group_files.extend(day_buckets[d])

        photos = [f for f in group_files if f["kind"] == "photo"]
        videos = [f for f in group_files if f["kind"] == "video"]
        new_photos = [f for f in photos if not f["already_imported"]]
        new_videos = [f for f in videos if not f["already_imported"]]

        existing_photo_folders: Counter[str] = Counter()
        for f in photos:
            if f["imported_in"]:
                existing_photo_folders[f["imported_in"]] += 1

        matched_photo_folder: Optional[str] = None
        if existing_photo_folders:
            matched_photo_folder = existing_photo_folders.most_common(1)[0][0]

        start_date = day_list[0]
        end_date = day_list[-1]
        year = start_date[:4]
        month_prefix = start_date[:7]

        suggested_name = f"{month_prefix} "
        if matched_photo_folder:
            mp = Path(matched_photo_folder)
            try:
                rel = mp.resolve().relative_to(pics_root_resolved)
                if len(rel.parts) >= 2 and rel.parts[0].isdigit():
                    year = rel.parts[0]
                    suggested_name = rel.parts[1]
                elif len(rel.parts) >= 1:
                    suggested_name = rel.parts[-1]
            except Exception:
                suggested_name = mp.name

        groups.append(
            {
                "group_id": f"G{idx:03d}",
                "start_date": start_date,
                "end_date": end_date,
                "year": year,
                "suggested_name": suggested_name,
                "matched_folder": matched_photo_folder,
                "photo_count": len(photos),
                "video_count": len(videos),
                "new_photo_count": len(new_photos),
                "new_video_count": len(new_videos),
                "imported_photo_count": len(photos) - len(new_photos),
                "imported_video_count": len(videos) - len(new_videos),
                "all_imported": (len(new_photos) + len(new_videos)) == 0,
                "total_bytes": sum(f["size"] for f in group_files),
                "files": group_files,
            }
        )

    return {
        "source": str(source_path),
        "total_files": len(inspected),
        "groups": groups,
    }


def copy_file_safe(src: Path, dst_dir: Path) -> tuple[str, Path]:
    """Safely copy src into dst_dir without overwriting different files."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    candidate = dst_dir / src.name
    src_size = src.stat().st_size

    if candidate.is_file():
        if candidate.stat().st_size == src_size:
            return ("skipped", candidate)
        stem, suffix = src.stem, src.suffix
        counter = 1
        while True:
            alt = dst_dir / f"{stem}_{counter}{suffix}"
            if not alt.exists():
                candidate = alt
                break
            if alt.is_file() and alt.stat().st_size == src_size:
                return ("skipped", alt)
            counter += 1

    tmp = candidate.with_name(f".{candidate.name}.part")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, candidate)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
        raise
    return ("copied", candidate)


def execute_import_selections(
    selections: list[dict[str, Any]],
    pictures_root: Path,
    videos_root: Path,
    split_videos: bool = True,
    capture_one_mode: bool = True,
    skip_imported: bool = True,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, Any]:
    """Copy selected day-groups into target photo/video folders."""
    plan: list[tuple[Path, Path, str]] = []
    created_photo_folders: list[str] = []
    created_video_folders: list[str] = []

    for sel in selections:
        year = sanitize_folder_name(str(sel.get("year") or ""), datetime.now().strftime("%Y"))
        fallback_name = f"{sel.get('start_date', 'Import')}"
        folder_name = sanitize_folder_name(str(sel.get("folder_name") or ""), fallback_name)
        video_folder_name = sanitize_folder_name(
            str(sel.get("video_folder_name") or folder_name), folder_name
        )

        photo_dir = pictures_root / year / folder_name
        video_dir = (videos_root / video_folder_name) if split_videos else photo_dir

        files = sel.get("files") or []
        has_photos = False
        has_videos = False
        for f in files:
            if skip_imported and f.get("already_imported"):
                continue
            src = Path(f["path"])
            if not src.is_file():
                continue
            kind = f.get("kind") or ("video" if src.suffix.lower() in VIDEO_EXTS else "photo")
            target_dir = video_dir if (kind == "video" and split_videos) else photo_dir
            plan.append((src, target_dir, kind))
            if kind == "video":
                has_videos = True
            else:
                has_photos = True

        if has_photos or (not split_videos and has_videos):
            photo_dir.mkdir(parents=True, exist_ok=True)
            if capture_one_mode:
                (photo_dir / "Bearbeitet").mkdir(exist_ok=True)
            if str(photo_dir) not in created_photo_folders:
                created_photo_folders.append(str(photo_dir))
        if split_videos and has_videos:
            video_dir.mkdir(parents=True, exist_ok=True)
            if str(video_dir) not in created_video_folders:
                created_video_folders.append(str(video_dir))

    total = len(plan)
    copied_photos = 0
    copied_videos = 0
    skipped = 0

    for idx, (src, target_dir, kind) in enumerate(plan, start=1):
        status, _ = copy_file_safe(src, target_dir)
        if status == "skipped":
            skipped += 1
        elif kind == "video":
            copied_videos += 1
        else:
            copied_photos += 1
        if on_progress:
            on_progress(idx, total, src.name)

    return {
        "total": total,
        "copied_photos": copied_photos,
        "copied_videos": copied_videos,
        "skipped": skipped,
        "photo_folders": created_photo_folders,
        "video_folders": created_video_folders,
    }
