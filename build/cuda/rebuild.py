#!/usr/bin/env python3
"""Rebuild RawLens CUDA kernels -> PTX/CUBIN -> src/cuda_ptx.h.

Layout variants supported:
  * handover package: build/cuda/toolchain/{nvrtc,bin}
  * dev tree:         build/cuda/{nvrtc/runtime, tk/cuda/bin}
"""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "kernels")
CU = os.path.join(KDIR, "cuda_decode.cu")

EXPECTED_CUBIN_MD5 = "7e69f6fcb908de3fd7a47928713f85ab"


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def find_toolchain():
    nvrtc = first_existing(
        os.path.join(HERE, "toolchain", "nvrtc"),
        os.path.join(HERE, "nvrtc", "runtime"),
    )
    ptxas = first_existing(
        os.path.join(HERE, "toolchain", "bin", "ptxas.exe"),
        os.path.join(HERE, "tk", "cuda", "bin", "ptxas.exe"),
        os.path.join(HERE, "tk", "cuda_nvcc", "nvcc", "bin", "ptxas.exe"),
    )
    mknvrtc = first_existing(os.path.join(HERE, "nvrtc", "mknvrtc.exe"))
    missing = [name for name, p in (("nvrtc dir", nvrtc), ("ptxas.exe", ptxas),
                                    ("mknvrtc.exe", mknvrtc)) if not p]
    if missing:
        sys.exit("missing: " + ", ".join(missing))
    return nvrtc, ptxas, mknvrtc


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def build_ptx(mknvrtc, nvrtc_dir, arch, out_path):
    run([mknvrtc, os.path.abspath(nvrtc_dir), CU, out_path, arch])
    data = open(out_path, "rb").read()
    trimmed = data.rstrip(b"\x00")
    if trimmed != data:
        open(out_path, "wb").write(trimmed)
        print("  trimmed %d trailing NUL byte(s)" % (len(data) - len(trimmed)))
    print("  %s: %d bytes" % (os.path.basename(out_path), len(trimmed)))


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def main():
    nvrtc_dir, ptxas, mknvrtc = find_toolchain()
    print("nvrtc   :", nvrtc_dir)
    print("ptxas   :", ptxas)
    print("mknvrtc :", mknvrtc)
    print("kernel  :", CU)

    sm120_ptx = os.path.join(KDIR, "cuda_decode_sm120.ptx")
    c86_ptx = os.path.join(KDIR, "cuda_decode_c86.ptx")
    sm120_cubin = os.path.join(KDIR, "cuda_decode_sm120.cubin")

    build_ptx(mknvrtc, nvrtc_dir, "sm_120", sm120_ptx)
    build_ptx(mknvrtc, nvrtc_dir, "sm_86", c86_ptx)
    run([ptxas, "-arch=sm_120", sm120_ptx, "-o", sm120_cubin])

    digest = md5(sm120_cubin)
    print("cubin md5:", digest)
    if os.path.getsize(CU) and digest != EXPECTED_CUBIN_MD5:
        print("note: differs from the verified v1.9.15 cubin (%s)." % EXPECTED_CUBIN_MD5)
        print("      expected if cuda_decode.cu changed; otherwise check tool versions.")

    run([sys.executable, os.path.join(HERE, "gen_ptx_header.py")])
    header = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src", "cuda_ptx.h")
    print("header md5:", md5(header), header)


if __name__ == "__main__":
    main()
