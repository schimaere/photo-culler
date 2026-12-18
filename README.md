# Photo Culler

Fast, offline desktop tool for importing and culling RAW and JPEG photos on Windows (optimized for Sony `.ARW`, also supports `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.ORF`, `.RAF`, `.RW2`, `.JPG`, `.PNG`).

## Features

- **SD Card & Folder Import (`+ Import`):** Automatically detects connected SD cards (`DCIM` and Sony `PRIVATE\M4ROOT\CLIP`), clusters consecutive shooting days into event groups, detects already-imported files to prevent duplicates, optionally separates videos (`.MP4`, `.MOV`, etc.) into a dedicated video folder, and safely copies files without modifying the card.
- **Automatic Burst Grouping & Manual Split:** Groups burst shots and near-duplicates by EXIF timestamp and visual similarity, and lets you split any group at a chosen image (`Split from here`).
- **Local AI Focus & Sharpness Analysis:** Detects faces, people, animals (dogs, cats, birds, etc.), and Sony camera AF points, measures sharpness directly on the subject, and flags misfocus (e.g. sharp background while subject is soft).
- **100% Focus Crop & 24 MP RAW Zoom (`Q`):** Instant 100% detail crop with **Shutter Speed**, **Aperture**, and **ISO** right below the crop, plus click-and-drag panning.
- **Non-Destructive Export:** Writes standard `.xmp` sidecar files (`Rating` and `Label`) compatible with Capture One, Lightroom, and Bridge, or safely moves rejected shots into a `_Aussortiert` subfolder.

---

## Quick Start (Windows Portable — No Python Required)

1. Download **`PhotoCuller-Portable.zip`** from **[Releases](https://github.com/schimaere/photo-culler/releases/latest)** and extract it (e.g. to `Downloads\PhotoCuller`).
2. Double-click **`PhotoCuller.exe`** inside the extracted folder.
   > **Windows SmartScreen / Smart App Control Note:** Because the executable is not commercially code-signed:
   > - On **Windows SmartScreen** (*"Windows protected your PC"*): click **More info** → **Run anyway**.
   > - If **Windows 11 Smart App Control** is enabled and blocks unsigned `.exe` files: use the [Install from Source](#install-from-source-smart-app-control-fallback) method below instead.
3. Wait a couple of seconds until `http://127.0.0.1:8765` opens automatically in your browser. Keep the console window open while using the app (close it to exit).
4. **Import or open a folder:**
   - Click **`+ Import`** to copy photos/videos from an SD card or folder. You can customize target folders and uncheck **`Capture One Modus`** if you do not use Capture One.
   - Or click **`Ordner…`** in the top bar to pick any existing photo folder and click **`Scannen`**.

---

## Install from Source (Smart App Control Fallback)

If Windows 11 Smart App Control blocks unsigned executables, running via officially signed Python works without issues:

1. Download this repository via **Code → Download ZIP** and extract it (or `git clone https://github.com/schimaere/photo-culler.git`).
2. Double-click **`setup_windows.bat`** — this automatically installs Python 3.12 (via `winget` if missing), sets up `.venv`, installs dependencies, downloads the local AI models (~26 MB), and launches Photo Culler.
3. On subsequent runs, double-click **`start_culler.bat`**.

---

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `←` / `→` | Previous / next photo (or burst) |
| `3` | Green (Best / 5★) |
| `2` | Yellow (Duplicate / 3★) |
| `1` | Red (Reject / 1★) |
| `0` | Neutral |
| `Space` | Toggle 100% focus crop in main view |
| `Q` | Toggle full 24 MP RAW zoom |
| `Click / Drag` | Set custom focus point / pan while zoomed |
| `R` | Reset to auto-detected focus point |
| `E` | Mark photo / burst as done (`✓`) |

---

## Development & Building the Portable Package

### Run in Development Mode

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.main
```

### Run Unit Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Build Portable Executable & ZIP

```powershell
.\build_exe.ps1
```

Creates `dist\PhotoCuller\` (with pre-bundled ONNX models from `.culler_models\`) and `dist\PhotoCuller-Portable.zip`.
