# Photo Culler

Schnelles, lokales Tool zum Importieren und Aussortieren von RAW- und JPEG-Fotos (optimiert für Sony `.ARW`, unterstützt auch `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.ORF`, `.RAF`, `.RW2`, `.JPG`, `.PNG`). Läuft komplett offline auf deinem PC.

## Funktionen

- **SD-Karten & Ordner-Import (`+ Import`):** Erkennt angeschlossene SD-Karten automatisch, fasst zusammenliegende Aufnahmetage zu Gruppen zusammen, erkennt bereits importierte Dateien, trennt Videos (`.MP4` etc.) auf Wunsch in einen separaten Video-Ordner und kopiert sicher ohne Löschen der Karte.
- **Automatische Serien-Erkennung & manuelles Teilen (`✂ Ab hier teilen`):** Gruppiert Serienaufnahmen / Duplikate nach Zeitstempel und Bildähnlichkeit und lässt sich per Klick an jedem Bild in eigene Gruppen aufteilen.
- **KI-Fokus- & Schärfe-Analyse (inkl. Tier-Erkennung):** Erkennt Personen, Gesichter, Hunde/Tiere und Sony-Kamera-AF-Punkte, misst die Schärfe direkt am Motiv und erkennt Fehlfokus (z. B. scharfer Hintergrund bei unscharfer Person).
- **100%-Fokus-Crop & echter 24-MP-RAW-Zoom (`Q`):** Sofortiger 100%-Ausschnitt inkl. **Shutter Speed**, **Aperture** und **ISO** unter dem Fokus-Crop; im Zoom frei verschiebbar.
- **Sichere Markierung & Export:** Schreibt Standard-`.xmp`-Sidecar-Dateien (`Rating` + `Label`) für Capture One / Lightroom / Bridge oder verschiebt rot markierte Bilder sicher in den Unterordner `_Aussortiert`.

---

## Nutzung für Freunde (ohne Python / ohne Installation)

1. Unter **[Releases](https://github.com/schimaere/photo-culler/releases/latest)** die Datei **`PhotoCuller-Portable.zip`** herunterladen und entpacken (z. B. in `Downloads\PhotoCuller`).
2. Im entpackten Ordner **`PhotoCuller.exe`** doppelklicken.
   > **Hinweis zu Windows SmartScreen / Smart App Control:** Da die `.exe` nicht kostenpflichtig digital signiert ist:
   > - Bei **Windows SmartScreen** (*"Windows protected your PC"*): Auf **More info** → **Run anyway** klicken.
   > - Falls ein neuer Windows-11-PC **Smart App Control** aktiv hat und die `.exe` komplett blockiert: Stattdessen oben auf dieser GitHub-Seite auf **Code → Download ZIP** klicken, entpacken und **`setup_windows.bat`** doppelklicken – das richtet automatisch signiertes Python + alle Abhängigkeiten mit einem Klick ein (danach Start über **`start_culler.bat`**).
3. Kurz warten (~2–3 Sekunden), bis sich automatisch `http://127.0.0.1:8765` im Browser öffnet. Das schwarze **Console Window** während der Nutzung einfach offen lassen (zum Beenden schließen).
4. **Ordner wählen oder importieren:**
   - Über **`+ Import`** direkt von SD-Karte importieren (Zielordner für Bilder/Videos lassen sich im Dialog einstellen; wer **kein Capture One** nutzt, deaktiviert einfach den Haken **`Capture One Modus`**).
   - Oder oben über **`Ordner…`** einen bestehenden Bilder-Ordner wählen und auf **`Scannen`** klicken.

### Wichtigste Tastenkürzel

| Taste | Aktion |
| :--- | :--- |
| `←` / `→` | Vorheriges / nächstes Bild (bzw. Serie) |
| `3` | Grün (Top / 5★) |
| `2` | Gelb (Duplikat / 3★) |
| `1` | Rot (Aussortieren / 1★) |
| `0` | Neutral |
| `Space` | 100%-Fokus-Crop im Hauptbild umschalten |
| `Q` | Echten 24-MP-RAW-Zoom ein-/ausschalten |
| `Klick / Ziehen` | Fokus-Punkt neu setzen bzw. im Zoom verschieben |
| `R` | Auf automatisch erkannten Fokus zurücksetzen |
| `E` | Bild / Serie als erledigt abhaken (`✓`) |

---

## Entwicklung & eigene `.exe` bauen

### Voraussetzungen & Dev-Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.main
```

### Portable `.exe` + ZIP erstellen

```powershell
.\build_exe.ps1
```

Erzeugt unter `dist\PhotoCuller\` das komplette Portable-Paket (inkl. vorinstallierter KI-Modelle aus `.culler_models\`) sowie `dist\PhotoCuller-Portable.zip` zum Weitergeben.
