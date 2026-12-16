# Photo Culler (für Capture One 20)

Lokales Culling-Tool für Sony `.ARW` (und `.JPG`) Dateien auf Windows:

- **Schnelle Vorschau:** Liest eingebettete JPEG-Previews aus `.ARW`-Dateien ohne langsames Demosaicing.
- **Automatische Serien-Erkennung:** Gruppiert Serienaufnahmen / Duplikate anhand von EXIF-Zeitstempeln und Bildähnlichkeit.
- **Schärfe- & Fehlfokus-Analyse:** Bewertet globale Schärfe sowie gezielt die Schärfe auf erkannten Gesichtern (erkennt z. B. scharfen Hintergrund bei unscharfem Motiv) und schlägt automatisch das beste Bild je Serie vor.
- **Tastatur-Review im Browser:** Seiten-an-Seiten-Vergleich für Serien + automatischer 100%-Fokus-Zoom.
- **Sichere Übergabe an Capture One 20:** Schreibt Standard-`.xmp`-Sidecar-Dateien (`Rating` + `Label`), ohne Originale zu löschen.

## Einrichtung

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Start

```powershell
python -m app.main
```

Danach im Browser `http://127.0.0.1:8765` öffnen.
