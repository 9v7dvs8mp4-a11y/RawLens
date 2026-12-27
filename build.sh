#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export PATH="$PWD/tools/w64devkit/bin:$PATH"
CXX=g++
# Both dependency archives are compiled locally from the vendored sources.
sh third_party/build-libraw.sh
(
  cd third_party/zlib-1.3.1
  mkdir -p object
  cd object
  gcc -O3 -I.. -c ../*.c
  ar rcs ../libz.a ./*.o
)
OUT=${1:-build/RawLens.exe}
mkdir -p build
windres src/version.rc -O coff -o build/version.o
$CXX -std=c++17 -O3 -march=x86-64 -ffp-contract=fast -municode -mwindows -s -Wl,--subsystem,windows -fopenmp -static -static-libgcc -static-libstdc++ \
  -DNDEBUG -DWIN32_LEAN_AND_MEAN -DNOMINMAX \
  -Ithird_party/LibRaw-0.22.3 \
  -Ithird_party/zlib-1.3.1 \
  build/version.o src/main.cpp src/app.cpp src/render.cpp src/raw_engine.cpp src/workers.cpp \
  src/crx_gpu.cpp src/dx_decode.cpp src/cuda_decode.cpp src/common.cpp src/config.cpp src/tags.cpp \
  third_party/LibRaw-0.22.3/lib/libraw.a \
  third_party/zlib-1.3.1/libz.a \
  -o "$OUT" \
  -ld3d11 -ldxgi -ld2d1 -ldwrite -lwindowscodecs -lole32 -loleaut32 -lshell32 -lshlwapi \
  -ldwmapi -luuid -lgdi32 -luser32 -ladvapi32 -lcomdlg32 -lws2_32 \
  -Wl,--gc-sections -ffunction-sections -fdata-sections
echo "built: $OUT"
ls -lh "$OUT"
