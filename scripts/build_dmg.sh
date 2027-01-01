#!/usr/bin/env bash
set -euo pipefail

# Builds a standalone Apple Silicon Keeper.app bundle (via PyInstaller) and wraps it in dist/Keeper.dmg.
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python3"
fi

echo "==> Ensuring PyInstaller is available..."
"$PYTHON" -m pip install --quiet pyinstaller

echo "==> Generating Keeper.icns..."
"$PYTHON" scripts/build_icon.py
ICNS_PATH="${ROOT_DIR}/Keeper.app/Contents/Resources/Keeper.icns"

echo "==> Building standalone Keeper.app with PyInstaller..."
rm -rf build dist/Keeper dist/Keeper.app dist/Keeper.dmg

"$PYTHON" -m PyInstaller \
  --noconfirm \
  --clean \
  --windowed \
  --name "Keeper" \
  --osx-bundle-identifier "local.keeper.app" \
  --icon "$ICNS_PATH" \
  --paths "src" \
  --add-data "src/photodeclutter/web/static:photodeclutter/web/static" \
  --collect-all "osxphotos" \
  --collect-all "bitstring" \
  --collect-all "bitarray" \
  --collect-all "photoscript" \
  --collect-all "makelive" \
  --collect-all "utitools" \
  --collect-all "osxmetadata" \
  --collect-all "cgmetadata" \
  --collect-all "pillow_heif" \
  --collect-all "webview" \
  --collect-data "certifi" \
  --collect-data "tzdata" \
  --collect-data "textx" \
  --collect-data "transformers" \
  --collect-all "kernels" \
  --collect-submodules "photodeclutter" \
  --hidden-import "PIL._tkinter_finder" \
  --hidden-import "pillow_heif" \
  --hidden-import "Vision" \
  --hidden-import "Photos" \
  --hidden-import "Quartz" \
  --hidden-import "Foundation" \
  --hidden-import "AppKit" \
  --hidden-import "WebKit" \
  --hidden-import "safetensors" \
  --hidden-import "safetensors.torch" \
  --hidden-import "transformers.models.dinov2" \
  --hidden-import "transformers.models.dinov2.modeling_dinov2" \
  --hidden-import "transformers.models.dinov2.image_processing_dinov2" \
  --hidden-import "uvicorn.logging" \
  --hidden-import "uvicorn.loops.auto" \
  --hidden-import "uvicorn.protocols.http.auto" \
  --hidden-import "uvicorn.protocols.websockets.auto" \
  --hidden-import "uvicorn.lifespan.on" \
  src/photodeclutter/desktop.py

PLIST="dist/Keeper.app/Contents/Info.plist"
VERSION="$("$PYTHON" -c "import sys; sys.path.insert(0,'src'); from photodeclutter import __version__; print(__version__)")"

echo "==> Updating Info.plist (v${VERSION} + Photos usage description)..."
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${VERSION}" "$PLIST" || \
  /usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string ${VERSION}" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${VERSION}" "$PLIST" || \
  /usr/libexec/PlistBuddy -c "Add :CFBundleVersion string ${VERSION}" "$PLIST"
/usr/libexec/PlistBuddy -c "Add :NSPhotoLibraryUsageDescription string Keeper reads and safely moves selected duplicate photos to Recently Deleted." "$PLIST" 2>/dev/null || \
  /usr/libexec/PlistBuddy -c "Set :NSPhotoLibraryUsageDescription Keeper reads and safely moves selected duplicate photos to Recently Deleted." "$PLIST"
/usr/libexec/PlistBuddy -c "Add :NSAppleEventsUsageDescription string Keeper uses Finder to let you pick a photo library or folder." "$PLIST" 2>/dev/null || \
  /usr/libexec/PlistBuddy -c "Set :NSAppleEventsUsageDescription Keeper uses Finder to let you pick a photo library or folder." "$PLIST"

echo "==> Ad-hoc signing Keeper.app (required on Apple Silicon)..."
codesign --force --deep --sign - "dist/Keeper.app"

echo "==> Packaging dist/Keeper.dmg..."
STAGE_DIR="$(mktemp -d)"
cp -R "dist/Keeper.app" "${STAGE_DIR}/Keeper.app"
ln -s /Applications "${STAGE_DIR}/Applications"

hdiutil create \
  -volname "Keeper" \
  -srcfolder "$STAGE_DIR" \
  -ov \
  -format UDZO \
  "dist/Keeper.dmg"

rm -rf "$STAGE_DIR"
echo "==> Done! Built dist/Keeper.dmg (v${VERSION})"
