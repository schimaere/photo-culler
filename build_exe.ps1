# Build portable Windows executable and ZIP archive for sharing
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location $PSScriptRoot

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Virtual environment not found at $py"
}

Write-Host "Ensuring AI models are downloaded..."
& $py -c "from app.vision import ensure_models; res = ensure_models(); print('Models ready:', res); assert all(res), f'Model download incomplete: {res}'"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$hasPyInstaller = & $py -m pip show pyinstaller 2>$null
if (-not $hasPyInstaller) {
    Write-Host "Installing PyInstaller in .venv..."
    & $py -m pip install pyinstaller
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (Test-Path "dist\PhotoCuller") { Remove-Item -Recurse -Force "dist\PhotoCuller" }
if (Test-Path "build") { Remove-Item -Recurse -Force "build" }

Write-Host "Building PhotoCuller.exe (--onedir)..."
& $py -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --name PhotoCuller `
    --add-data "app/static;app/static" `
    --add-data ".culler_models;.culler_models" `
    --hidden-import uvicorn.logging `
    --hidden-import uvicorn.loops.auto `
    --hidden-import uvicorn.protocols.http.auto `
    --hidden-import uvicorn.lifespan.on `
    --hidden-import tkinter `
    --hidden-import tkinter.filedialog `
    app/main.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Copy-Item "README.md" "dist\PhotoCuller\README.md" -Force

$zipPath = Join-Path (Get-Location) "dist\PhotoCuller-Portable.zip"
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Write-Host "Creating $zipPath..."
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    (Join-Path (Get-Location) "dist\PhotoCuller"),
    $zipPath,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $true
)

Write-Host "Build complete:"
Get-Item $zipPath | Select-Object FullName, @{Name="SizeMB";Expression={[math]::Round($_.Length / 1MB, 1)}}
