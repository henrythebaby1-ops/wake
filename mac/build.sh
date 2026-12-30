#!/bin/bash
# Build Wake.app and Wake.dmg. Needs uv and Apple's command line tools.  Usage: mac/build.sh [output folder]
set -e
cd "$(dirname "$0")/.."; ROOT="$PWD"; OUT="${1:-$ROOT/dist}"; APP="$OUT/Wake.app"; R="$APP/Contents/Resources"; VERSION=$(grep '^version' pyproject.toml | cut -d'"' -f2)
rm -rf build "$APP" "$OUT/disk" "$OUT/Wake.dmg"; mkdir -p "$APP/Contents/MacOS" "$R"
PY=$(dirname "$(dirname "$(uv python find --system --managed-python 3.12 --no-project)")"); PY=$(cd "$PY" && pwd -P); cp -R "$PY" "$R/python"; P="$R/python/bin/python3.12"; [ ! -e "$R/python/pyvenv.cfg" ] && [ ! -L "$P" ] || { echo "that is not a standalone Python"; exit 1; }; find "$R/python" -name EXTERNALLY-MANAGED -delete
uv pip install -q -p "$P" --link-mode copy "$ROOT"
SITE=$("$P" -c 'import site;print(site.getsitepackages()[0])')
install_name_tool -id @rpath/libpython3.12.dylib "$R/python/lib/libpython3.12.dylib" 2>/dev/null
LC_ALL=C sed -i '' "s|$PY|/opt/wake/python|g" "$R"/python/lib/python3.12/_sysconfigdata*.py
# parts Wake never uses
( cd "$R/python"; rm -rf include share lib/tcl* lib/tk* lib/itcl* lib/thread* lib/pkgconfig lib/python3.12/{test,idlelib,tkinter,ensurepip,turtledemo,lib2to3} lib/python3.12/lib-dynload/_tkinter*; find . -name __pycache__ -type d -prune -exec rm -rf {} + ; find . -name '*.a' -delete; find lib/python3.12/site-packages -type d -name tests -prune -exec rm -rf {} + )
rm -rf "$SITE"/pip "$SITE"/pip-*; "$P" -I -m compileall -q -j 4 -s "$R" "$R/python/lib/python3.12" >/dev/null || true
# links must stay inside the app, and nothing may name the Mac it was built on
ln -sf python3.12 "$R/python/bin/python"; ln -sf python3.12 "$R/python/bin/python3"; rm -f "$SITE"/*/direct_url.json "$SITE"/*/uv_cache.json "$SITE"/*/RECORD
find "$R/python/bin" -type f ! -name python3.12 -delete
swiftc -O -target arm64-apple-macos14.0 -o "$APP/Contents/MacOS/Wake" mac/Wake.swift
SET="$OUT/Wake.iconset"; mkdir -p "$SET"; for n in 16 32 128 256 512; do sips -z $n $n wake/web/icons/512.png --out "$SET/icon_${n}x$n.png" >/dev/null; m=$((n * 2)); [ $m -le 512 ] && sips -z $m $m wake/web/icons/512.png --out "$SET/icon_${n}x$n@2x.png" >/dev/null; done; iconutil -c icns "$SET" -o "$R/Wake.icns"; rm -rf "$SET"
cat > "$APP/Contents/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Wake</string><key>CFBundleIdentifier</key><string>io.github.wake-view.wake</string><key>CFBundleExecutable</key><string>Wake</string><key>CFBundleIconFile</key><string>Wake</string>
<key>CFBundlePackageType</key><string>APPL</string><key>CFBundleShortVersionString</key><string>$VERSION</string><key>CFBundleVersion</key><string>$VERSION</string><key>LSMinimumSystemVersion</key><string>14.0</string><key>NSHighResolutionCapable</key><true/>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict><key>NSLocalNetworkUsageDescription</key><string>Your phone sends its camera pictures to this Mac over your own Wi-Fi.</string>
</dict></plist>
P
find "$R/python" -type f \( -name '*.so' -o -name '*.dylib' -o -perm -u+x \) -print0 | xargs -0 -n 40 codesign -f -s - 2>/dev/null || true
find "$R/python" -type l ! -exec test -e {} \; -delete
if grep -rlF "$HOME" "$APP"; then echo "the files above contain your home folder path; stopping"; exit 1; fi
codesign -f -s - "$APP"; codesign --verify --strict "$APP"; echo "signed for this Mac only (not notarized)"
mkdir "$OUT/disk"; mv "$APP" "$OUT/disk/"; ln -s /Applications "$OUT/disk/Applications"; hdiutil create -quiet -volname Wake -srcfolder "$OUT/disk" -fs HFS+ -format ULMO "$OUT/Wake.dmg"; mv "$OUT/disk/Wake.app" "$OUT/"; rm -rf "$OUT/disk"; du -sh "$APP" "$OUT/Wake.dmg"
