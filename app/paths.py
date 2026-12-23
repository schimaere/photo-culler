"""Portable and frozen (PyInstaller) path resolution and local configuration."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

APP_VERSION = "1.0.3"
GITHUB_REPO = "schimaere/photo-culler"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_resource_root() -> Path:
    """Return directory containing bundled read-only assets (static HTML, bundled models)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except Exception:
        return False


def get_data_root() -> Path:
    """Return writable directory for cache, downloaded models, and config.json."""
    if not is_frozen():
        return Path(__file__).resolve().parent.parent
    exe_dir = Path(sys.executable).resolve().parent
    if _is_dir_writable(exe_dir):
        return exe_dir
    local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    fallback = local_app / "PhotoCuller"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


RESOURCE_ROOT = get_resource_root()
DATA_ROOT = get_data_root()
APP_STATIC_DIR = (RESOURCE_ROOT / "app" / "static") if is_frozen() else (Path(__file__).resolve().parent / "static")
CACHE_BASE = DATA_ROOT / ".culler_cache"
CONFIG_FILE = DATA_ROOT / "config.json"


def get_models_dir() -> Path:
    bundled = RESOURCE_ROOT / ".culler_models"
    if bundled.is_dir() and any(bundled.glob("*.onnx")):
        return bundled
    return DATA_ROOT / ".culler_models"


def load_config() -> dict[str, Any]:
    if CONFIG_FILE.is_file():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_config(updates: dict[str, Any]) -> dict[str, Any]:
    cfg = load_config()
    cfg.update(updates)
    tmp = CONFIG_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, CONFIG_FILE)
    return cfg


def get_pictures_root() -> Path:
    env = os.environ.get("PHOTO_CULLER_ROOT")
    if env:
        return Path(env)
    cfg_val = load_config().get("pictures_root")
    if cfg_val:
        return Path(str(cfg_val))
    legacy = Path(r"E:\Bilder")
    if legacy.is_dir():
        return legacy
    return Path.home() / "Pictures"


def get_videos_root() -> Path:
    env = os.environ.get("PHOTO_CULLER_VIDEOS_ROOT")
    if env:
        return Path(env)
    cfg_val = load_config().get("videos_root")
    if cfg_val:
        return Path(str(cfg_val))
    legacy = Path(r"E:\Videos")
    if legacy.is_dir():
        return legacy
    return Path.home() / "Videos"
