# foxscan-linux

A native Linux client for the 3DMakerPro **Fox** 3D scanner, which officially supports only Windows and macOS.
`fox-studio` scans with the Fox on Linux: live capture and depth, real-time fusion with a live 3D view, hand and turntable
scanning, multi-scan alignment, meshing, processing and export (PLY / STL / OBJ / ASC). Interface languages: English and
Hungarian.

This is an independent project, not affiliated with or endorsed by the scanner's manufacturer. Work in progress.

## Download and run
Get the AppImage from [Releases](../../releases), then:

```sh
chmod +x foxscan-linux-<version>-x86_64.AppImage
./foxscan-linux-<version>-x86_64.AppImage
```

- Settings: `~/.config/foxscan-linux/settings.json`, logs: `~/.local/state/foxscan-linux/logs`.
- Every scanner needs its own factory calibration file (`calib_<serial number>.txt`). The app asks for it on the first
  connection (Device > Calibration...): import the `calib.txt` of a project made with the official software.
- Built and tested on Ubuntu 24.04 (x86_64). The scanner must be accessible for your user (USB video device).

## Building from source
Ubuntu 24.04: CMake, Ninja, a C++20 compiler, Qt 6 (Widgets, OpenGLWidgets), Eigen, libusb, libcurl, libturbojpeg.
`scripts/third_party.sh` downloads and builds the pinned dependencies (OpenCV, Open3D, GoogleTest, nlohmann/json) into
`third_party/`; then `scripts/build.sh && ctest --test-dir build`. `scripts/appimage.sh [version]` packs the AppImage.

## License
GPL-3.0-or-later, see [LICENSE](LICENSE). The AppImage bundles Qt 6 (LGPL-3.0), Open3D (MIT) and oneTBB (Apache-2.0)
with their own licenses.
