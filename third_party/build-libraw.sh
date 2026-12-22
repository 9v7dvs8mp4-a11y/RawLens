#!/usr/bin/env bash
# Rebuild LibRaw 0.22.3 static library with the exact RawLens flags.
set -eu
cd "$(dirname "$0")/LibRaw-0.22.3"

mkdir -p object lib
make -B -f Makefile.mingw library -j"${JOBS:-16}" \
  CFLAGS="-O3 -fopenmp -DLIBRAW_FORCE_OPENMP -march=x86-64 -ffp-contract=fast -I. -w"
ls -lh lib/libraw.a
