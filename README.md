# Photo Culler

Fast, offline desktop tool for importing and culling RAW and JPEG photos on Windows (optimized for Sony `.ARW`, also supports `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.ORF`, `.RAF`, `.RW2`, `.JPG`, `.PNG`).

> **Language:** The web interface supports **German (`DE`)** and **English (`EN`)** via the toggle button in the top-right header.

---

## Features Overview

- **Smart SD Card & Folder Import (`+ Import`):** Detects connected SD cards (`DCIM` and Sony `PRIVATE\M4ROOT\CLIP`), ignores video thumbnail clutter (`THMBNL`), clusters consecutive shooting days into event groups, flags already-imported files to avoid duplicates, optionally separates videos (`.MP4`, `.MOV`, etc.) into your video folder, and safely copies without deleting anything from the card.
- **Automatic Burst Grouping & Manual Split (`✂ Ab hier teilen`):** Groups burst shots and near-duplicates by EXIF timestamp and visual similarity, highlights bursts in the sidebar, and lets you split any group starting at any image.
- **Local AI Subject & Focus Analysis:** Detects faces, people, animals (dogs, cats, birds, horses, etc.), and Sony camera AF points, measures sharpness right on the subject, and detects misfocus (sharp background, soft subject).
- **100% Focus Crop, EXIF & 24 MP RAW Zoom (`Q`):** Displays an instant 100% detail crop centered on the detected subject (or any clicked point) together with **Shutter Speed**, **Aperture**, and **ISO**, plus click-and-drag panning.
- **Non-Destructive Rating & Export:** Saves your culling state locally, writes standard `.xmp` sidecar files (`Rating` + `Label`) for Capture One / Lightroom / Bridge, or safely moves rejected shots into a `_Aussortiert` subfolder.

---

## How It Works

### Typical Workflow

1. **Import (`+ Import`):** Connect your SD card (or pick a folder), review the auto-grouped shooting days, enter a project name, and copy new photos (and separated videos) to your disk.
2. **Scan (`Scannen`):** Select a folder via the dropdown or **`Ordner…`** and run a scan. Progress and results are cached locally so switching folders or reloading the browser keeps your work intact.
3. **Review Bursts & Issues:**
   - Use **`Serien / Doppelte`** to compare burst shots side-by-side and pick the winner (**`Beste (Rest Gelb)`** or **`Beste (Rest Rot)`**), or split a burst into two groups (**`✂ Ab hier teilen`**).
   - Use **`Unscharf / Fehlfokus`** to quickly inspect flagged blurry or misfocused shots.
   - Click anywhere on an image to inspect a 100% crop at that spot, press **`Q`** for full 24 MP RAW decoding, and press **`E`** to mark a photo/burst as done (`✓`).
4. **Export / Clean Up:**
   - Click **`XMP für Capture One schreiben`** (or **`XMP-Bewertungen schreiben`** when Capture One mode is off) to write `.xmp` sidecars (`5★ Green` = Best, `3★ Yellow` = Duplicate, `1★ Red` = Reject).
   - Optionally click **`Rote nach _Aussortiert verschieben`** to move red-flagged rejects out of the main folder into `_Aussortiert/`.

### Under the Hood

- **Fast Preview Extraction:** Reads the embedded JPEG preview directly out of RAW headers (`exifread` offset with `rawpy` fallback) instead of slow full-sensor demosaicing, keeping folder scans fast across all CPU cores. Full RAW decoding via `rawpy` happens only on demand when **RAW Zoom (`Q`)** is active.
- **Subject & Sharpness Scoring:** Runs three lightweight, offline OpenCV ONNX models (`YuNet` for faces, `YOLOv8n-pose` for people/head orientation, and `YOLOv8n` for animals when no face is found) combined with Sony `MakerNote` AF point coordinates, then computes Tenengrad + Laplacian sharpness on the subject box and compares it against the sharpest background tile.
- **Burst Clustering & Ranking:** Groups chronologically sorted shots using capture timestamp deltas (`Burst (s)`) and 64-bit perceptual `dHash` distance, preferring clean, sharp shots with visible faces over blurry or back-of-head shots.

---

## Quick Start (Windows Portable — No Python Required)

1. Download **`PhotoCuller-Portable.zip`** from **[Releases](https://github.com/schimaere/photo-culler/releases/latest)** and extract it (e.g. to `Downloads\PhotoCuller`).
2. Double-click **`PhotoCuller.exe`** inside the extracted folder.
   > **Windows SmartScreen / Smart App Control Note:** Because the executable is not commercially code-signed:
   > - On **Windows SmartScreen** (*"Windows protected your PC"*): click **More info** → **Run anyway**.
   > - If **Windows 11 Smart App Control** is enabled and blocks unsigned `.exe` files: use the [Install from Source](#install-from-source-smart-app-control-fallback) method below instead.
3. Wait a couple of seconds until `http://127.0.0.1:8765` opens automatically in your browser. Keep the console window open while using the app (close it to exit).
4. **Customize Import Options:** Inside **`+ Import`**, you can set your photo/video root directories and toggle **`Capture One Modus`** (creates `Bearbeitet/` subfolder and shows Capture One XMP load hints).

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
| `Shift+3` | Pick current shot as Best in burst (rest Yellow) |
| `Shift+1` | Pick current shot as Best in burst (rest Red) |
| `Space` | Toggle 100% focus crop in main view |
| `Q` | Toggle full 24 MP RAW zoom |
| `F` | Toggle Sony-style Focus Peaking overlay |
| `Click / Drag` | Set custom focus point / pan while zoomed |
| `R` | Reset to auto-detected focus point |
| `E` | Mark photo / burst as done (`✓`) |
| `P` / `V` | Pin Photo A / toggle free A/B side-by-side comparison |
| `Ctrl+Z` | Undo last rating, split, or merge action |

---

## Development & Releases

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

### Build Portable Executable & ZIP Locally

```powershell
.\build_exe.ps1
```

Creates `dist\PhotoCuller\` (with pre-bundled ONNX models from `.culler_models\`) and `dist\PhotoCuller-Portable.zip`. Every push to `main` (or version tag `v*`) automatically runs tests, builds the portable ZIP, and publishes a new GitHub Release via GitHub Actions.
