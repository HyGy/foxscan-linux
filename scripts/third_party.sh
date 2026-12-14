#!/usr/bin/env bash
# Fetch and build the third-party libraries into third_party/ (OpenCV built locally, Open3D prebuilt, GoogleTest source).
# Versions come from the top-level CMakeLists.txt (single place). Heavy steps run under a memory cap.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$ROOT/third_party"
ver() { sed -n "s/^set(JM_$1_VERSION *\"\(.*\)\").*/\1/p" "$ROOT/CMakeLists.txt"; }
OPENCV="$(ver OPENCV)"; OPEN3D="$(ver OPEN3D)"; GTEST="$(ver GTEST)"
JOBS="${JM_JOBS:-6}"
CAP="${JM_MEMCAP:-10G}"

# SHA-256 of the downloaded archives, recorded on first download (the upstream projects publish none for these).
declare -A SHA=(
  ["opencv-$OPENCV.tar.gz"]="ee8fb9b30eb60850431b4656447080e3737b56e45719c92b67f245950609f86e"
  ["googletest-$GTEST.tar.gz"]="6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5"
  ["open3d-devel-linux-x86_64-cxx11-abi-cuda-$OPEN3D.tar.xz"]="1aa3d05a710373495967a78b1000dc82281cd526e0681cbc9afed489414316ca"
)
URL_OPENCV="https://github.com/opencv/opencv/archive/refs/tags/$OPENCV.tar.gz"
URL_GTEST="https://github.com/google/googletest/archive/refs/tags/v$GTEST.tar.gz"
URL_OPEN3D="https://github.com/isl-org/Open3D/releases/download/v$OPEN3D/open3d-devel-linux-x86_64-cxx11-abi-cuda-$OPEN3D.tar.xz"

mkdir -p "$TP/dl"
fetch() {  # name url
  [[ -f "$TP/dl/$1" ]] || curl -fL -o "$TP/dl/$1" "$2"
  echo "${SHA[$1]}  $TP/dl/$1" | sha256sum -c -
}

fetch "opencv-$OPENCV.tar.gz" "$URL_OPENCV"
fetch "googletest-$GTEST.tar.gz" "$URL_GTEST"
fetch "open3d-devel-linux-x86_64-cxx11-abi-cuda-$OPEN3D.tar.xz" "$URL_OPEN3D"

[[ -d "$TP/src-opencv" ]] || { mkdir -p "$TP/src-opencv"; tar xzf "$TP/dl/opencv-$OPENCV.tar.gz" -C "$TP/src-opencv" --strip-components=1; }
[[ -d "$TP/src-gtest" ]] || { mkdir -p "$TP/src-gtest"; tar xzf "$TP/dl/googletest-$GTEST.tar.gz" -C "$TP/src-gtest" --strip-components=1; }
[[ -d "$TP/open3d" ]] || { mkdir -p "$TP/open3d"; tar xJf "$TP/dl/open3d-devel-linux-x86_64-cxx11-abi-cuda-$OPEN3D.tar.xz" -C "$TP/open3d" --strip-components=1; }

if [[ ! -f "$TP/opencv/lib/cmake/opencv4/OpenCVConfig.cmake" ]]; then
  systemd-run --user --scope -p "MemoryMax=$CAP" -- bash -c "
    cmake -S '$TP/src-opencv' -B '$TP/build-opencv' -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX='$TP/opencv' -DBUILD_LIST=core,imgproc,calib3d,imgcodecs \
      -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_V4L=OFF -DWITH_CUDA=OFF \
      -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_TBB=OFF -DWITH_OPENEXR=OFF -DWITH_TIFF=OFF \
      -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF \
      -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
      -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python3=OFF \
      -DBUILD_opencv_python2=OFF -DBUILD_opencv_java=OFF -DBUILD_opencv_js=OFF -DBUILD_JAVA=OFF -DBUILD_PROTOBUF=OFF -DWITH_ADE=OFF -DWITH_PROTOBUF=OFF &&
    cmake --build '$TP/build-opencv' -j$JOBS && cmake --install '$TP/build-opencv'"
fi
# nlohmann/json: single header (json.hpp) from the official release; used by src/settings.
NLOHMANN="$(ver NLOHMANN_JSON)"
NLOHMANN_SHA="aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63"
mkdir -p "$TP/nlohmann"
[[ -f "$TP/nlohmann/json.hpp" ]] || curl -fL -o "$TP/nlohmann/json.hpp" "https://github.com/nlohmann/json/releases/download/v$NLOHMANN/json.hpp"
echo "$NLOHMANN_SHA  $TP/nlohmann/json.hpp" | sha256sum -c -

echo "third_party ready: OpenCV $OPENCV, Open3D $OPEN3D, GoogleTest $GTEST"
