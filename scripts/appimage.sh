#!/usr/bin/env bash
# Builds build/appimage/foxscan-linux-<version>-x86_64.AppImage from the current build (fox-studio + Open3D + Qt).
# Usage: scripts/appimage.sh [version]   (default version: today's date, YYYYMMDD)
# Tools (linuxdeploy + its Qt plugin) are downloaded once into third_party/appimage-tools and checked by sha256.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${1:-$(date +%Y%m%d)}"
BUILD="${JM_BUILD_DIR:-$ROOT/build}"
TOOLS="$ROOT/third_party/appimage-tools"
OUT="$BUILD/appimage"
APPDIR="$OUT/AppDir"

LD_TAG="1-alpha-20251107-1"
LD_SHA="c20cd71e3a4e3b80c3483cef793cda3f4e990aca14014d23c544ca3ce1270b4d"
QT_TAG="1-alpha-20250213-1"
QT_SHA="15106be885c1c48a021198e7e1e9a48ce9d02a86dd0a1848f00bdbf3c1c92724"

fetch() {  # url file sha256
  if [[ ! -f "$2" ]]; then curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; fi
  echo "$3  $2" | sha256sum -c --quiet || { echo "sha256 mismatch: $2" >&2; exit 1; }
  chmod +x "$2"
}
mkdir -p "$TOOLS"
fetch "https://github.com/linuxdeploy/linuxdeploy/releases/download/$LD_TAG/linuxdeploy-x86_64.AppImage" "$TOOLS/linuxdeploy-x86_64.AppImage" "$LD_SHA"
fetch "https://github.com/linuxdeploy/linuxdeploy-plugin-qt/releases/download/$QT_TAG/linuxdeploy-plugin-qt-x86_64.AppImage" "$TOOLS/linuxdeploy-plugin-qt-x86_64.AppImage" "$QT_SHA"

EXE="$BUILD/apps/fox-studio/fox-studio"
[[ -x "$EXE" ]] || { echo "missing $EXE: run scripts/build.sh first" >&2; exit 1; }

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/share/foxscan-linux"
cp -r "$ROOT/i18n" "$APPDIR/usr/share/foxscan-linux/i18n"

export PATH="$TOOLS:$PATH"
export APPIMAGE_EXTRACT_AND_RUN=1
export QMAKE="${QMAKE:-$(command -v qmake6 || command -v qmake)}"
export LD_LIBRARY_PATH="$ROOT/third_party/open3d/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LINUXDEPLOY_OUTPUT_VERSION="$VERSION"
export LDAI_OUTPUT="$OUT/foxscan-linux-$VERSION-x86_64.AppImage"
rm -f "$LDAI_OUTPUT"
cd "$OUT"
"$TOOLS/linuxdeploy-x86_64.AppImage" --appdir "$APPDIR" \
  --executable "$EXE" \
  --desktop-file "$ROOT/packaging/appimage/foxscan-linux.desktop" \
  --icon-file "$ROOT/packaging/appimage/foxscan-linux.svg" \
  --plugin qt --output appimage
ls -la "$LDAI_OUTPUT"
