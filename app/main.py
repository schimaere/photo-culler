"""FastAPI backend and local server for Photo Culler."""

from __future__ import annotations

import io
import json
import multiprocessing
import os
import re
import shutil
import sys
import threading
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel

from app.analyzer import (
    analyze_image,
    compute_histogram_and_clipping,
    group_and_suggest,
    merge_burst_with_previous,
    split_burst_items,
)
from app.importer import (
    browse_for_folder,
    detect_import_sources,
    execute_import_selections,
    scan_import_source,
)
from app.paths import (
    APP_STATIC_DIR,
    APP_VERSION,
    CACHE_BASE as DEFAULT_CACHE_BASE,
    GITHUB_REPO,
    get_pictures_root,
    get_videos_root,
    save_config,
)
from app.preview import (
    SUPPORTED_EXTS,
    apply_focus_peaking,
    get_preview_cache_dir,
    load_full_raw_image,
    load_oriented_preview,
    read_exif_exposure,
)
from app.sequence import build_sequence_jpeg_bytes
from app.vision import ensure_models
from app.xmp import read_xmp_decision, sidecar_path_for, write_xmp_decision

CACHE_BASE = DEFAULT_CACHE_BASE
DEFAULT_PICTURES_ROOT = get_pictures_root()

app = FastAPI(title="Photo Culler")

_state_lock = threading.Lock()
_scan_state: dict[str, Any] = {
    "status": "idle",  # idle | scanning | done | error
    "folder": "",
    "total": 0,
    "done": 0,
    "current_file": "",
    "error": "",
    "items": [],
}
_undo_stack: list[list[dict[str, Any]]] = []
_UNDO_MAX = 25
_update_check_cache: Optional[dict[str, Any]] = None


def _push_undo_snapshot_locked() -> None:
    """Save a deep copy of current items onto the undo stack (caller holds _state_lock)."""
    if not _scan_state["items"]:
        return
    snap = [dict(it) for it in _scan_state["items"]]
    _undo_stack.append(snap)
    while len(_undo_stack) > _UNDO_MAX:
        _undo_stack.pop(0)

_import_lock = threading.Lock()
_import_state: dict[str, Any] = {
    "status": "idle",  # idle | copying | done | error
    "total": 0,
    "done": 0,
    "current_file": "",
    "error": "",
    "result": None,
    "scanned_groups": {},
}


class ScanRequest(BaseModel):
    folder: str
    blur_threshold: float = 82.0
    burst_gap_sec: float = 2.5
    group_static_dups: bool = False
    force_rescan: bool = False
    only_cached: bool = False


class DecisionRequest(BaseModel):
    path: str
    decision: str  # best | ok | duplicate | reject


class BurstBestRequest(BaseModel):
    burst_id: str
    best_path: str
    reject_others: bool = False


class SplitBurstRequest(BaseModel):
    burst_id: str
    split_path: str
    blur_threshold: float = 82.0


class MergeBurstRequest(BaseModel):
    target_path: str
    blur_threshold: float = 82.0


class MarkReviewedRequest(BaseModel):
    path: Optional[str] = None
    burst_id: Optional[str] = None
    reviewed: bool = True


class FolderDoneRequest(BaseModel):
    folder: str
    done: bool = True


class ExportRequest(BaseModel):
    folder: str


class BrowseRequest(BaseModel):
    initial_dir: Optional[str] = None
    title: str = "Quellordner / SD-Karte wählen"


class ImportScanRequest(BaseModel):
    source: str
    pictures_root: Optional[str] = None
    videos_root: Optional[str] = None
    max_day_gap: int = 2


class ImportGroupChoice(BaseModel):
    group_id: str
    year: str
    folder_name: str
    video_folder_name: Optional[str] = None


class ImportExecuteRequest(BaseModel):
    groups: list[ImportGroupChoice]
    pictures_root: Optional[str] = None
    videos_root: Optional[str] = None
    split_videos: bool = True
    capture_one_mode: bool = True
    skip_imported: bool = True


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(APP_STATIC_DIR / "index.html")


def _load_folder_meta(folder: Path) -> dict[str, Any]:
    cache_dir = get_preview_cache_dir(CACHE_BASE, folder)
    meta_file = cache_dir / "meta.json"
    if meta_file.is_file():
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {"folder_done": bool(data.get("folder_done")), "xmp_exported": bool(data.get("xmp_exported"))}
        except Exception:
            pass
    return {"folder_done": False, "xmp_exported": False}


def _save_folder_meta(folder: Path, updates: dict[str, Any]) -> dict[str, Any]:
    meta = _load_folder_meta(folder)
    meta.update(updates)
    cache_dir = get_preview_cache_dir(CACHE_BASE, folder)
    meta_file = cache_dir / "meta.json"
    tmp = meta_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, meta_file)
    return meta


def _summarize_cached_state(folder: Path) -> dict[str, int]:
    cache_dir = get_preview_cache_dir(CACHE_BASE, folder)
    state_file = cache_dir / "state.json"
    if not state_file.is_file():
        return {"scanned_count": 0, "bursts_total": 0, "bursts_done": 0}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return {"scanned_count": 0, "bursts_total": 0, "bursts_done": 0}
        bursts: dict[str, bool] = {}
        for it in data:
            bid = it.get("burst_id")
            if bid:
                bursts[bid] = bursts.get(bid, True) and bool(it.get("reviewed", False))
        return {
            "scanned_count": len(data),
            "bursts_total": len(bursts),
            "bursts_done": sum(1 for v in bursts.values() if v),
        }
    except Exception:
        return {"scanned_count": 0, "bursts_total": 0, "bursts_done": 0}


def _project_sort_key(proj_dir: Path, fallback_year: int = 0) -> tuple[int, int, str]:
    name = proj_dir.name
    if len(name) >= 7 and name[:4].isdigit() and name[4] == "-" and name[5:7].isdigit():
        return (-int(name[:4]), -int(name[5:7]), name.lower())
    return (-fallback_year, 0, name.lower())


@app.get("/api/folders")
def list_folders() -> dict[str, Any]:
    """List candidate project folders under the configured pictures root."""
    pics_root = get_pictures_root()
    results: list[dict[str, Any]] = []
    if not pics_root.is_dir():
        return {"root": str(pics_root), "folders": results}

    for entry in sorted(pics_root.iterdir(), key=lambda p: p.name.lower(), reverse=True):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if entry.name.isdigit() and int(entry.name) >= 2020:
            year_int = int(entry.name)
            for proj_dir in sorted(
                entry.iterdir(),
                key=lambda p: _project_sort_key(p, fallback_year=year_int),
            ):
                if not proj_dir.is_dir() or proj_dir.name.startswith("."):
                    continue
                bear = proj_dir / "Bearbeitet"
                is_open = bear.is_dir() and not any(bear.iterdir())
                meta = _load_folder_meta(proj_dir)
                summary = _summarize_cached_state(proj_dir)
                results.append(
                    {
                        "path": str(proj_dir),
                        "year": entry.name,
                        "name": proj_dir.name,
                        "is_open": is_open,
                        "folder_done": meta["folder_done"],
                        "xmp_exported": meta["xmp_exported"],
                        **summary,
                    }
                )
        elif not entry.name.isdigit():
            bear = entry / "Bearbeitet"
            is_open = bear.is_dir() and not any(bear.iterdir())
            meta = _load_folder_meta(entry)
            summary = _summarize_cached_state(entry)
            if summary["scanned_count"] > 0 or is_open or any(
                f.is_file() and f.suffix.lower() in SUPPORTED_EXTS for f in entry.iterdir()
            ):
                results.append(
                    {
                        "path": str(entry),
                        "year": "",
                        "name": entry.name,
                        "is_open": is_open,
                        "folder_done": meta["folder_done"],
                        "xmp_exported": meta["xmp_exported"],
                        **summary,
                    }
                )
    return {"root": str(pics_root), "folders": results}


def _save_state_to_cache(folder: Path, items: list[dict[str, Any]]) -> None:
    cache_dir = get_preview_cache_dir(CACHE_BASE, folder)
    state_file = cache_dir / "state.json"
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, state_file)


def _load_state_from_cache(folder: Path) -> Optional[list[dict[str, Any]]]:
    cache_dir = get_preview_cache_dir(CACHE_BASE, folder)
    state_file = cache_dir / "state.json"
    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return None
        existing = [it for it in data if isinstance(it, dict) and Path(it.get("path", "")).is_file()]
        if data and not existing:
            return None
        if len(existing) < len(data):
            burst_counts: dict[str, int] = {}
            for it in existing:
                bid = it.get("burst_id")
                if bid:
                    burst_counts[bid] = burst_counts.get(bid, 0) + 1
            for it in existing:
                bid = it.get("burst_id")
                if bid:
                    cnt = burst_counts.get(bid, 0)
                    if cnt < 2:
                        it["burst_id"] = None
                        it["burst_size"] = 1
                        it["is_burst_best"] = False
                    else:
                        it["burst_size"] = cnt
            _save_state_to_cache(folder, existing)
        return existing
    except Exception:
        return None


def _run_scan_worker(req: ScanRequest) -> None:
    folder = Path(req.folder)
    try:
        files = sorted(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        )
        with _state_lock:
            _scan_state["total"] = len(files)
            _scan_state["done"] = 0
            _scan_state["current_file"] = ""
        print(f"[Scan] Gestartet: {folder} ({len(files)} Dateien)", flush=True)

        if not files:
            with _state_lock:
                _scan_state["status"] = "done"
                _scan_state["items"] = []
            return

        ensure_models()
        cv2.setNumThreads(2)
        cache_dir = get_preview_cache_dir(CACHE_BASE, folder)
        metrics_list = []
        cpu_total = os.cpu_count() or 4
        workers = max(2, min(14, cpu_total - 2 if cpu_total > 4 else cpu_total))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(analyze_image, p, cache_dir, req.blur_threshold): p
                for p in files
            }
            for fut in as_completed(futures):
                src_path = futures[fut]
                try:
                    m = fut.result()
                    metrics_list.append(m)
                    cur_name = m.filename
                except Exception as img_exc:
                    cur_name = src_path.name
                    print(f"[Scan] Übersprungen ({src_path.name}): {img_exc}", flush=True)
                with _state_lock:
                    _scan_state["done"] += 1
                    _scan_state["current_file"] = cur_name
                    done_now = _scan_state["done"]
                    total_now = _scan_state["total"]
                if done_now % 25 == 0 or done_now == total_now:
                    print(f"[Scan] {done_now}/{total_now} ({folder.name})", flush=True)

        grouped = group_and_suggest(
            metrics_list,
            burst_gap_sec=req.burst_gap_sec,
            group_static_dups=req.group_static_dups,
            blur_threshold=req.blur_threshold,
        )

        # Preserve existing XMP decisions if present
        for item in grouped:
            xmp_dec = read_xmp_decision(Path(item["path"]))
            if xmp_dec is not None:
                item["decision"] = xmp_dec

        _save_state_to_cache(folder, grouped)
        with _state_lock:
            _scan_state["items"] = grouped
            _scan_state["status"] = "done"
    except Exception as exc:
        with _state_lock:
            _scan_state["status"] = "error"
            _scan_state["error"] = str(exc)


@app.post("/api/scan")
def start_scan(req: ScanRequest) -> dict[str, Any]:
    folder = Path(req.folder)
    if not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Ordner nicht gefunden: {req.folder}")

    if not req.force_rescan:
        cached = _load_state_from_cache(folder)
        if cached is not None:
            with _state_lock:
                _scan_state["status"] = "done"
                _scan_state["folder"] = str(folder)
                _scan_state["total"] = len(cached)
                _scan_state["done"] = len(cached)
                _scan_state["error"] = ""
                _scan_state["items"] = cached
                _undo_stack.clear()
            return {"started": False, "cached": True, "count": len(cached)}
        if req.only_cached:
            return {"started": False, "cached": False, "count": 0}

    with _state_lock:
        if _scan_state["status"] == "scanning":
            raise HTTPException(status_code=409, detail="Ein Scan läuft bereits.")
        _scan_state["status"] = "scanning"
        _scan_state["folder"] = str(folder)
        _scan_state["total"] = 0
        _scan_state["done"] = 0
        _scan_state["current_file"] = ""
        _scan_state["error"] = ""
        _scan_state["items"] = []
        _undo_stack.clear()

    threading.Thread(target=_run_scan_worker, args=(req,), daemon=True).start()
    return {"started": True, "cached": False}


@app.get("/api/scan-status")
def get_scan_status() -> dict[str, Any]:
    with _state_lock:
        folder_str = _scan_state["folder"]
        meta = _load_folder_meta(Path(folder_str)) if folder_str else {"folder_done": False, "xmp_exported": False}
        return {
            "status": _scan_state["status"],
            "folder": folder_str,
            "total": _scan_state["total"],
            "done": _scan_state["done"],
            "current_file": _scan_state["current_file"],
            "error": _scan_state["error"],
            "folder_done": meta["folder_done"],
            "xmp_exported": meta["xmp_exported"],
            "undo_count": len(_undo_stack),
            "items": _scan_state["items"] if _scan_state["status"] == "done" else [],
        }


@app.post("/api/decision")
def update_decision(req: DecisionRequest) -> dict[str, Any]:
    if req.decision not in {"best", "ok", "duplicate", "reject"}:
        raise HTTPException(status_code=400, detail="Ungültige Entscheidung")

    with _state_lock:
        folder = Path(_scan_state["folder"]) if _scan_state["folder"] else None
        _push_undo_snapshot_locked()
        updated = False
        for item in _scan_state["items"]:
            if item["path"] == req.path:
                item["decision"] = req.decision
                item["reviewed"] = True
                updated = True
                break
        if not updated:
            if _undo_stack:
                _undo_stack.pop()
            raise HTTPException(status_code=404, detail="Bild nicht im aktuellen Scan")
        items_copy = list(_scan_state["items"])

    if folder:
        _save_state_to_cache(folder, items_copy)
    return {"ok": True, "undo_count": len(_undo_stack)}


@app.post("/api/burst-best")
def set_burst_best(req: BurstBestRequest) -> dict[str, Any]:
    with _state_lock:
        folder = Path(_scan_state["folder"]) if _scan_state["folder"] else None
        _push_undo_snapshot_locked()
        found = False
        for item in _scan_state["items"]:
            if item.get("burst_id") == req.burst_id:
                found = True
                item["reviewed"] = True
                if item["path"] == req.best_path:
                    item["decision"] = "best"
                elif req.reject_others:
                    item["decision"] = "reject"
                else:
                    item["decision"] = "duplicate"
        if not found:
            if _undo_stack:
                _undo_stack.pop()
            raise HTTPException(status_code=404, detail="Serie nicht gefunden")
        items_copy = list(_scan_state["items"])

    if folder:
        _save_state_to_cache(folder, items_copy)
    return {"ok": True, "undo_count": len(_undo_stack)}


@app.post("/api/split-burst")
def split_burst(req: SplitBurstRequest) -> dict[str, Any]:
    with _state_lock:
        folder = Path(_scan_state["folder"]) if _scan_state["folder"] else None
        items_copy = [dict(it) for it in _scan_state["items"]]
        try:
            split_burst_items(
                items_copy,
                req.burst_id,
                req.split_path,
                blur_threshold=req.blur_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _push_undo_snapshot_locked()
        _scan_state["items"] = items_copy

    if folder:
        _save_state_to_cache(folder, items_copy)
    return {"ok": True, "items": items_copy, "undo_count": len(_undo_stack)}


@app.post("/api/merge-burst")
def merge_burst(req: MergeBurstRequest) -> dict[str, Any]:
    with _state_lock:
        folder = Path(_scan_state["folder"]) if _scan_state["folder"] else None
        items_copy = [dict(it) for it in _scan_state["items"]]
        try:
            _, merged_bid = merge_burst_with_previous(
                items_copy,
                req.target_path,
                blur_threshold=req.blur_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _push_undo_snapshot_locked()
        _scan_state["items"] = items_copy

    if folder:
        _save_state_to_cache(folder, items_copy)
    return {"ok": True, "items": items_copy, "burst_id": merged_bid, "undo_count": len(_undo_stack)}


@app.post("/api/mark-reviewed")
def mark_reviewed(req: MarkReviewedRequest) -> dict[str, Any]:
    with _state_lock:
        folder = Path(_scan_state["folder"]) if _scan_state["folder"] else None
        _push_undo_snapshot_locked()
        found = False
        for item in _scan_state["items"]:
            if req.burst_id and item.get("burst_id") == req.burst_id:
                item["reviewed"] = req.reviewed
                found = True
            elif req.path and item["path"] == req.path:
                item["reviewed"] = req.reviewed
                found = True
        if not found:
            if _undo_stack:
                _undo_stack.pop()
            raise HTTPException(status_code=404, detail="Eintrag nicht gefunden")
        items_copy = list(_scan_state["items"])

    if folder:
        _save_state_to_cache(folder, items_copy)
    return {"ok": True, "undo_count": len(_undo_stack)}


@app.post("/api/undo")
def undo_last_action() -> dict[str, Any]:
    with _state_lock:
        if not _undo_stack:
            raise HTTPException(status_code=400, detail="Nichts zum Rückgängigmachen vorhanden")
        folder = Path(_scan_state["folder"]) if _scan_state["folder"] else None
        prev_items = _undo_stack.pop()
        _scan_state["items"] = prev_items
        remaining = len(_undo_stack)
        items_copy = list(prev_items)

    if folder:
        _save_state_to_cache(folder, items_copy)
    return {"ok": True, "items": items_copy, "undo_count": remaining}


@app.post("/api/folder-done")
def set_folder_done(req: FolderDoneRequest) -> dict[str, Any]:
    folder = Path(req.folder)
    if not folder.is_dir():
        raise HTTPException(status_code=400, detail="Ordner nicht gefunden")
    meta = _save_folder_meta(folder, {"folder_done": req.done})
    return {"ok": True, **meta}


@app.post("/api/export-xmp")
def export_xmp(req: ExportRequest) -> dict[str, Any]:
    with _state_lock:
        if _scan_state["folder"] != req.folder:
            raise HTTPException(status_code=400, detail="Aktueller Scan passt nicht zum Ordner")
        items = list(_scan_state["items"])

    written = 0
    for item in items:
        p = Path(item["path"])
        if p.is_file():
            res = write_xmp_decision(p, item["decision"])
            if res is not None:
                written += 1
    _save_folder_meta(Path(req.folder), {"xmp_exported": True})
    return {"ok": True, "written": written}


@app.post("/api/move-rejected")
def move_rejected(req: ExportRequest) -> dict[str, Any]:
    """Safely move rejected files (and any sidecar) into _Aussortiert subfolder."""
    folder = Path(req.folder)
    with _state_lock:
        if _scan_state["folder"] != req.folder:
            raise HTTPException(status_code=400, detail="Aktueller Scan passt nicht zum Ordner")
        items = list(_scan_state["items"])

    trash_dir = folder / "_Aussortiert"
    moved = 0
    remaining: list[dict[str, Any]] = []

    for item in items:
        p = Path(item["path"])
        if item["decision"] == "reject" and p.is_file():
            trash_dir.mkdir(exist_ok=True)
            shutil.move(str(p), str(trash_dir / p.name))
            xmp = sidecar_path_for(p)
            if xmp.is_file():
                shutil.move(str(xmp), str(trash_dir / xmp.name))
            moved += 1
        else:
            remaining.append(item)

    with _state_lock:
        _scan_state["items"] = remaining
    _save_state_to_cache(folder, remaining)
    return {"ok": True, "moved": moved, "trash_dir": str(trash_dir)}


@app.get("/api/import/sources")
def get_import_sources() -> dict[str, Any]:
    pics_root = get_pictures_root()
    vids_root = get_videos_root()
    exclude = {pics_root.drive, vids_root.drive}
    return {
        "sources": detect_import_sources(exclude_drives=exclude),
        "pictures_root": str(pics_root),
        "videos_root": str(vids_root),
    }


@app.post("/api/import/browse")
def import_browse_folder(req: BrowseRequest) -> dict[str, Any]:
    chosen = browse_for_folder(initial_dir=req.initial_dir, title=req.title)
    return {"path": chosen}


@app.post("/api/import/scan-source")
def import_scan_source(req: ImportScanRequest) -> dict[str, Any]:
    pic_root = Path(req.pictures_root) if req.pictures_root else get_pictures_root()
    vid_root = Path(req.videos_root) if req.videos_root else get_videos_root()
    try:
        scanned = scan_import_source(
            Path(req.source),
            pictures_root=pic_root,
            videos_root=vid_root,
            max_day_gap=max(0, min(14, req.max_day_gap)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    groups_map = {g["group_id"]: g for g in scanned["groups"]}
    with _import_lock:
        _import_state["scanned_groups"] = groups_map

    summary_groups = [
        {k: v for k, v in g.items() if k != "files"} for g in scanned["groups"]
    ]
    return {
        "source": scanned["source"],
        "total_files": scanned["total_files"],
        "groups": summary_groups,
    }


def _run_import_worker(
    selections: list[dict[str, Any]],
    pictures_root: Path,
    videos_root: Path,
    split_videos: bool,
    capture_one_mode: bool,
    skip_imported: bool,
) -> None:
    try:
        def _progress(done: int, total: int, cur_name: str) -> None:
            with _import_lock:
                _import_state["done"] = done
                _import_state["total"] = total
                _import_state["current_file"] = cur_name

        res = execute_import_selections(
            selections=selections,
            pictures_root=pictures_root,
            videos_root=videos_root,
            split_videos=split_videos,
            capture_one_mode=capture_one_mode,
            skip_imported=skip_imported,
            on_progress=_progress,
        )
        with _import_lock:
            _import_state["result"] = res
            _import_state["status"] = "done"
    except Exception as exc:
        with _import_lock:
            _import_state["status"] = "error"
            _import_state["error"] = str(exc)


@app.post("/api/import/execute")
def import_execute(req: ImportExecuteRequest) -> dict[str, Any]:
    if not req.groups:
        raise HTTPException(status_code=400, detail="Keine Tagesgruppen zum Import ausgewählt.")
    pic_root = Path(req.pictures_root) if req.pictures_root else get_pictures_root()
    vid_root = Path(req.videos_root) if req.videos_root else get_videos_root()
    if req.pictures_root or req.videos_root:
        updates: dict[str, Any] = {}
        if req.pictures_root:
            updates["pictures_root"] = str(pic_root)
        if req.videos_root:
            updates["videos_root"] = str(vid_root)
        save_config(updates)

    with _import_lock:
        if _import_state["status"] == "copying":
            raise HTTPException(status_code=409, detail="Ein Import läuft bereits.")
        scanned_map = _import_state.get("scanned_groups") or {}
        selections: list[dict[str, Any]] = []
        for choice in req.groups:
            src_group = scanned_map.get(choice.group_id)
            if not src_group:
                raise HTTPException(status_code=400, detail=f"Gruppe nicht gefunden: {choice.group_id}")
            selections.append(
                {
                    "group_id": choice.group_id,
                    "start_date": src_group["start_date"],
                    "year": choice.year,
                    "folder_name": choice.folder_name,
                    "video_folder_name": choice.video_folder_name or choice.folder_name,
                    "files": src_group["files"],
                }
            )
        _import_state["status"] = "copying"
        _import_state["total"] = 0
        _import_state["done"] = 0
        _import_state["current_file"] = ""
        _import_state["error"] = ""
        _import_state["result"] = None

    threading.Thread(
        target=_run_import_worker,
        args=(
            selections,
            pic_root,
            vid_root,
            req.split_videos,
            req.capture_one_mode,
            req.skip_imported,
        ),
        daemon=True,
    ).start()
    return {"started": True}


@app.get("/api/import/status")
def get_import_status() -> dict[str, Any]:
    with _import_lock:
        return {
            "status": _import_state["status"],
            "total": _import_state["total"],
            "done": _import_state["done"],
            "current_file": _import_state["current_file"],
            "error": _import_state["error"],
            "result": _import_state["result"],
        }


def _parse_semver(tag: str) -> Optional[tuple[int, int, int]]:
    m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)$", tag.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


@app.get("/api/check-update")
def check_update() -> dict[str, Any]:
    global _update_check_cache
    if _update_check_cache is not None:
        return _update_check_cache

    result: dict[str, Any] = {
        "current": APP_VERSION,
        "latest": APP_VERSION,
        "update_available": False,
        "url": f"https://github.com/{GITHUB_REPO}/releases/latest",
    }
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest",
            headers={"User-Agent": f"PhotoCuller/{APP_VERSION}"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latest_tag = str(data.get("tag_name") or "").strip()
        cur_v = _parse_semver(APP_VERSION)
        lat_v = _parse_semver(latest_tag)
        if cur_v and lat_v:
            result["latest"] = latest_tag.lstrip("v")
            result["update_available"] = lat_v > cur_v
            if data.get("html_url"):
                result["url"] = str(data["html_url"])
    except Exception:
        pass
    _update_check_cache = result
    return result


@app.get("/api/cache/info")
def get_cache_info() -> dict[str, Any]:
    total_bytes = 0
    file_count = 0
    if CACHE_BASE.is_dir():
        for p in CACHE_BASE.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".tmp"}:
                try:
                    total_bytes += p.stat().st_size
                    file_count += 1
                except Exception:
                    pass
    return {
        "preview_files": file_count,
        "size_mb": round(total_bytes / (1024 * 1024), 1),
    }


@app.post("/api/cache/clear-previews")
def clear_preview_cache() -> dict[str, Any]:
    freed_bytes = 0
    deleted = 0
    if CACHE_BASE.is_dir():
        for p in list(CACHE_BASE.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".tmp"}:
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    freed_bytes += sz
                    deleted += 1
                except Exception:
                    pass
    return {
        "ok": True,
        "deleted": deleted,
        "freed_mb": round(freed_bytes / (1024 * 1024), 1),
    }


@app.get("/api/exif")
def get_exif_exposure(path: str = Query(...)) -> dict[str, Any]:
    img_path = Path(path)
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="Bild nicht gefunden")
    exposure = read_exif_exposure(img_path)
    try:
        cache_dir = get_preview_cache_dir(CACHE_BASE, img_path.parent)
        img = load_oriented_preview(img_path, cache_dir=cache_dir)
        small = img.copy()
        small.thumbnail((256, 256), Image.Resampling.BILINEAR)
        gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
        hist, clip_high, clip_low = compute_histogram_and_clipping(gray)
        exposure["hist"] = hist
        exposure["clip_high_pct"] = clip_high
        exposure["clip_low_pct"] = clip_low
    except Exception:
        pass
    with _state_lock:
        for item in _scan_state["items"]:
            if item.get("path") == path:
                item.update(exposure)
                break
    return exposure


@app.get("/api/thumb")
def get_thumbnail(
    path: str = Query(...),
    size: int = Query(900, ge=150, le=2000),
    peaking: bool = Query(False),
) -> Response:
    img_path = Path(path)
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="Bild nicht gefunden")

    cache_dir = get_preview_cache_dir(CACHE_BASE, img_path.parent)
    img = load_oriented_preview(img_path, cache_dir=cache_dir)
    if max(img.size) > size:
        img.thumbnail((size, size), Image.Resampling.LANCZOS)
    if peaking:
        img = apply_focus_peaking(img)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=86)
    return Response(
        content=buf.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/crop")
def get_focus_crop(
    path: str = Query(...),
    x: float = Query(0.5, ge=0.0, le=1.0),
    y: float = Query(0.5, ge=0.0, le=1.0),
    size: int = Query(480, ge=150, le=1200),
    raw: bool = Query(False),
    peaking: bool = Query(False),
) -> Response:
    """Return a 1:1 pixel crop centered on the normalized focus coordinate."""
    img_path = Path(path)
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="Bild nicht gefunden")

    if raw:
        img = load_full_raw_image(img_path)
    else:
        cache_dir = get_preview_cache_dir(CACHE_BASE, img_path.parent)
        img = load_oriented_preview(img_path, cache_dir=cache_dir)
    w, h = img.size
    half = size // 2
    cx = int(round(x * w))
    cy = int(round(y * h))

    left = max(0, min(w - size, cx - half))
    top = max(0, min(h - size, cy - half))
    right = min(w, left + size)
    bottom = min(h, top + size)

    crop = img.crop((left, top, right, bottom))
    if peaking:
        crop = apply_focus_peaking(crop)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=92)
    return Response(
        content=buf.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


def _get_burst_paths(burst_id: str) -> tuple[Path, list[Path]]:
    with _state_lock:
        folder_str = _scan_state["folder"]
        members = [
            Path(it["path"])
            for it in _scan_state["items"]
            if it.get("burst_id") == burst_id and Path(it["path"]).is_file()
        ]
    if not folder_str or len(members) < 2:
        raise HTTPException(status_code=400, detail="Serie nicht gefunden oder hat weniger als 2 Bilder")
    return Path(folder_str), members


@app.get("/api/burst-sequence")
def get_burst_sequence(burst_id: str = Query(...)) -> Response:
    """Render a stroboscope action composite JPEG for a burst on demand."""
    folder, members = _get_burst_paths(burst_id)
    cache_dir = get_preview_cache_dir(CACHE_BASE, folder)
    try:
        jpeg_bytes = build_sequence_jpeg_bytes(members, cache_dir=cache_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(content=jpeg_bytes, media_type="image/jpeg")


class SequenceSaveRequest(BaseModel):
    burst_id: str


@app.post("/api/burst-sequence/save")
def save_burst_sequence(req: SequenceSaveRequest) -> dict[str, Any]:
    """Generate and save a stroboscope composite JPEG into the current project folder."""
    folder, members = _get_burst_paths(req.burst_id)
    cache_dir = get_preview_cache_dir(CACHE_BASE, folder)
    jpeg_bytes = build_sequence_jpeg_bytes(members, cache_dir=cache_dir)
    safe_bid = re.sub(r"[^A-Za-z0-9_-]+", "_", req.burst_id)
    out_path = folder / f"Sequenz_{safe_bid}.jpg"
    tmp = out_path.with_suffix(".jpg.tmp")
    tmp.write_bytes(jpeg_bytes)
    os.replace(tmp, out_path)
    return {"ok": True, "saved_path": str(out_path), "filename": out_path.name}


def _run_browse_dialog_cli() -> None:
    import tkinter as tk
    from tkinter import filedialog

    init_dir = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None
    title = sys.argv[3] if len(sys.argv) > 3 else "Ordner wählen"
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    chosen = filedialog.askdirectory(initialdir=init_dir, title=title, mustexist=True)
    print(chosen or "")


def main() -> None:
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == "--browse-folder":
        _run_browse_dialog_cli()
        return
    port = int(os.environ.get("PHOTO_CULLER_PORT", "8765"))
    if "--no-browser" not in sys.argv:
        url = f"http://127.0.0.1:{port}"
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
