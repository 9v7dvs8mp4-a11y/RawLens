/* mknvrtc: build-time CUDA -> PTX compiler using NVRTC.
 * Usage: mknvrtc <nvrtc-dll-dir> <input.cu> <output.ptx> [arch]
 * Loads nvrtc64_*.dll dynamically so no import lib / MSVC is needed. */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int nvrtcResult;
typedef void *nvrtcProgram;

typedef nvrtcResult (*PFN_CREATE)(nvrtcProgram *, const char *, const char *, int,
                                  const char *const *, const char *const *);
typedef nvrtcResult (*PFN_COMPILE)(nvrtcProgram, int, const char *const *);
typedef nvrtcResult (*PFN_LOG_SIZE)(nvrtcProgram, size_t *);
typedef nvrtcResult (*PFN_LOG)(nvrtcProgram, char *);
typedef nvrtcResult (*PFN_PTX_SIZE)(nvrtcProgram, size_t *);
typedef nvrtcResult (*PFN_PTX)(nvrtcProgram, char *);
typedef const char *(*PFN_ERRSTR)(nvrtcResult);

static char *ReadWholeFile(const char *path, size_t *outLen) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = 0;
    if (outLen) *outLen = got;
    return buf;
}

static int Fail(const char *msg, nvrtcResult rc, PFN_ERRSTR errStr) {
    fprintf(stderr, "mknvrtc: %s (code %d: %s)\n", msg, (int)rc,
            errStr ? errStr(rc) : "?");
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: mknvrtc <nvrtc-dll-dir> <input.cu> <output.ptx> [arch]\n");
        return 2;
    }
    const char *dllDir = argv[1];
    const char *inPath = argv[2];
    const char *outPath = argv[3];
    const char *arch = argc > 4 ? argv[4] : "sm_120";

    SetDllDirectoryA(dllDir);
    char dllPath[MAX_PATH];
    snprintf(dllPath, sizeof dllPath, "%s\\nvrtc64_130_0.dll", dllDir);
    HMODULE nvrtc = LoadLibraryA(dllPath);
    if (!nvrtc) {
        /* try any nvrtc64_*.dll in the directory */
        char pattern[MAX_PATH];
        snprintf(pattern, sizeof pattern, "%s\\nvrtc64_*.dll", dllDir);
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA(pattern, &fd);
        if (h != INVALID_HANDLE_VALUE) {
            snprintf(dllPath, sizeof dllPath, "%s\\%s", dllDir, fd.cFileName);
            FindClose(h);
            nvrtc = LoadLibraryA(dllPath);
        }
    }
    if (!nvrtc) {
        fprintf(stderr, "mknvrtc: cannot load nvrtc dll in %s (err %lu)\n", dllDir,
                GetLastError());
        return 1;
    }

    PFN_CREATE pCreate = (PFN_CREATE)GetProcAddress(nvrtc, "nvrtcCreateProgram");
    PFN_COMPILE pCompile = (PFN_COMPILE)GetProcAddress(nvrtc, "nvrtcCompileProgram");
    PFN_LOG_SIZE pLogSize = (PFN_LOG_SIZE)GetProcAddress(nvrtc, "nvrtcGetProgramLogSize");
    PFN_LOG pLog = (PFN_LOG)GetProcAddress(nvrtc, "nvrtcGetProgramLog");
    PFN_PTX_SIZE pPtxSize = (PFN_PTX_SIZE)GetProcAddress(nvrtc, "nvrtcGetPTXSize");
    PFN_PTX pPtx = (PFN_PTX)GetProcAddress(nvrtc, "nvrtcGetPTX");
    PFN_ERRSTR pErrStr = (PFN_ERRSTR)GetProcAddress(nvrtc, "nvrtcGetErrorString");
    if (!pCreate || !pCompile || !pPtxSize || !pPtx) {
        fprintf(stderr, "mknvrtc: missing nvrtc entry points\n");
        return 1;
    }

    size_t srcLen = 0;
    char *src = ReadWholeFile(inPath, &srcLen);
    if (!src) {
        fprintf(stderr, "mknvrtc: cannot read %s\n", inPath);
        return 1;
    }

    nvrtcProgram prog = NULL;
    nvrtcResult rc = pCreate(&prog, src, inPath, 0, NULL, NULL);
    if (rc != 0) return Fail("nvrtcCreateProgram", rc, pErrStr);

    char optArch[64];
    snprintf(optArch, sizeof optArch, "--gpu-architecture=%s", arch);
    /* LibRaw is built with -ffp-contract=fast, so its CPU arithmetic uses
     * FMA. Keep NVRTC's default fmad=true; k_rgb_lab spells out the exact
     * __fmaf_rn chain needed to match cielab bit-for-bit. */
    const char *useOpts[] = {optArch, "--std=c++17", "--fmad=true"};
    rc = pCompile(prog, 3, useOpts);

    size_t logSize = 0;
    if (pLogSize && pLog && pLogSize(prog, &logSize) == 0 && logSize > 1) {
        char *log = (char *)malloc(logSize + 1);
        if (log) {
            pLog(prog, log);
            log[logSize] = 0;
            fputs(log, stderr);
            free(log);
        }
    }
    if (rc != 0) return Fail("nvrtcCompileProgram", rc, pErrStr);

    size_t ptxSize = 0;
    rc = pPtxSize(prog, &ptxSize);
    if (rc != 0) return Fail("nvrtcGetPTXSize", rc, pErrStr);
    char *ptx = (char *)malloc(ptxSize + 1);
    if (!ptx) return 1;
    rc = pPtx(prog, ptx);
    if (rc != 0) return Fail("nvrtcGetPTX", rc, pErrStr);

    FILE *out = fopen(outPath, "wb");
    if (!out) {
        fprintf(stderr, "mknvrtc: cannot write %s\n", outPath);
        return 1;
    }
    fwrite(ptx, 1, ptxSize, out);
    fclose(out);
    printf("mknvrtc: wrote %s (%zu bytes PTX, arch %s)\n", outPath, ptxSize, arch);
    free(ptx);
    free(src);
    return 0;
}
