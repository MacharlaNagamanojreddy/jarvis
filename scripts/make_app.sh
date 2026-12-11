#!/bin/bash
# Build the local launcher and a drag-to-Applications DMG on macOS.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
APP="$HOME/Applications/JARVIS.app"
APP_SUPPORT="$HOME/Library/Application Support/JARVIS"
RUNTIME="$APP_SUPPORT/runtime"
DATA_DIR="$APP_SUPPORT/data"
RUNTIME_STAGE="$APP_SUPPORT/runtime.next.$$"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$HOME/Applications"
if [[ ! -x "$HERE/.venv/bin/python" ]]; then
  echo "Create .venv and install requirements.txt, requirements-app.txt, and requirements-voice.txt first." >&2
  exit 1
fi
mkdir -p "$APP_SUPPORT"
if [[ ! -d "$DATA_DIR" && -d "$HERE/data" ]]; then
  cp -cR "$HERE/data" "$DATA_DIR"
fi
rm -rf "$RUNTIME_STAGE"
mkdir -p "$RUNTIME_STAGE"
cp -cR "$HERE/." "$RUNTIME_STAGE/"
rm -rf "$RUNTIME_STAGE/data" "$RUNTIME_STAGE/.git"
rm -f "$RUNTIME_STAGE"/*.dmg
# "Run my tests" and "git status" should mean your project folder, not the app's private copy.
if ! grep -qs '^JARVIS_PROJECT_DIR=' "$RUNTIME_STAGE/.env"; then
  printf '\nJARVIS_PROJECT_DIR=%s\n' "$HERE" >> "$RUNTIME_STAGE/.env"
fi
if [[ -e "$RUNTIME" ]]; then
  rm -rf "$APP_SUPPORT/runtime.previous"
  mv "$RUNTIME" "$APP_SUPPORT/runtime.previous"
fi
mv "$RUNTIME_STAGE" "$RUNTIME"
rm -rf "$APP_SUPPORT/runtime.previous"
rm -rf "$APP"
# The app finds its runner inside itself, so a copy dragged to /Applications works on its own.
osacompile -o "$APP" \
  -e 'set runner to POSIX path of (path to resource "app_runner.sh")' \
  -e "do shell script \"nohup /bin/bash \" & quoted form of runner & \" '$RUNTIME' '$DATA_DIR' >> '$DATA_DIR/app.log' 2>&1 &\""
cp "$HERE/scripts/app_runner.sh" "$APP/Contents/Resources/app_runner.sh"
/usr/libexec/PlistBuddy -c 'Set :CFBundleName JARVIS' "$APP/Contents/Info.plist"
ICONSET="$STAGE/JARVIS.iconset"
mkdir -p "$ICONSET"
for size in 16 32 128 256 512; do
  sips -s format png -z "$size" "$size" "$HERE/jarvis_core/dashboard/m8c-logo.png" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
  if [[ "$size" -lt 512 ]]; then
    double=$((size * 2))
    sips -s format png -z "$double" "$double" "$HERE/jarvis_core/dashboard/m8c-logo.png" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
  fi
done
iconutil --convert icns --output "$APP/Contents/Resources/JARVIS.icns" "$ICONSET"
/usr/libexec/PlistBuddy -c 'Delete :CFBundleIconFile' "$APP/Contents/Info.plist" 2>/dev/null || true
/usr/libexec/PlistBuddy -c 'Add :CFBundleIconFile string JARVIS.icns' "$APP/Contents/Info.plist"
codesign --force --deep --sign - "$APP"
cp -R "$APP" "$STAGE/JARVIS.app"
ln -s /Applications "$STAGE/Applications"
DMG="$HERE/JARVIS-v1.1.dmg"
rm -f "$DMG"
hdiutil create -volname JARVIS -srcfolder "$STAGE" -ov -format UDZO "$DMG" >/dev/null
echo "Built $APP and $DMG. Drag JARVIS.app to Applications, then open it."
