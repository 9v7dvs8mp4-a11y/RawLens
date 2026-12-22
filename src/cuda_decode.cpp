#include "dx_decode.h"
#include "cuda_decode.h"
#include <d3d11.h>
#include "cuda_ptx.h"
#include "raw_engine.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "libraw/libraw.h"
#include "dcp.h"

// ---------------------------------------------------------------------------
// CUDA driver API（动态加载 nvcuda.dll，构建期不需要 CUDA SDK）
// ---------------------------------------------------------------------------
namespace {

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;

const int kCudaSuccess = 0;
const int kAttrCcMajor = 75;
const int kAttrCcMinor = 76;

typedef CUresult(__stdcall *PFN_cuInit)(unsigned int);
typedef CUresult(__stdcall *PFN_cuDeviceGetCount)(int *);
typedef CUresult(__stdcall *PFN_cuDeviceGet)(CUdevice *, int);
typedef CUresult(__stdcall *PFN_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult(__stdcall *PFN_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult(__stdcall *PFN_cuDeviceTotalMem)(size_t *, CUdevice);
typedef CUresult(__stdcall *PFN_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult(__stdcall *PFN_cuCtxDestroy)(CUcontext);
typedef CUresult(__stdcall *PFN_cuCtxSetCurrent)(CUcontext);
typedef CUresult(__stdcall *PFN_cuCtxSynchronize)(void);
typedef CUresult(__stdcall *PFN_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult(__stdcall *PFN_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult(__stdcall *PFN_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult(__stdcall *PFN_cuMemFree)(CUdeviceptr);
typedef CUresult(__stdcall *PFN_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult(__stdcall *PFN_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult(__stdcall *PFN_cuMemcpy2D)(const void *);
typedef CUresult(__stdcall *PFN_cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
typedef CUresult(__stdcall *PFN_cuLaunchKernel)(CUfunction, unsigned int, unsigned int,
                                                unsigned int, unsigned int, unsigned int,
                                                unsigned int, unsigned int, CUstream,
                                                void **, void **);
typedef CUresult(__stdcall *PFN_cuGetErrorName)(CUresult, const char **);

struct DriverApi {
    HMODULE dll = nullptr;
    bool coreReady = false;
    PFN_cuInit cuInit = nullptr;
    PFN_cuDeviceGetCount cuDeviceGetCount = nullptr;
    PFN_cuDeviceGet cuDeviceGet = nullptr;
    PFN_cuDeviceGetName cuDeviceGetName = nullptr;
    PFN_cuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
    PFN_cuDeviceTotalMem cuDeviceTotalMem = nullptr;
    PFN_cuCtxCreate cuCtxCreate = nullptr;
    PFN_cuCtxDestroy cuCtxDestroy = nullptr;
    PFN_cuCtxSetCurrent cuCtxSetCurrent = nullptr;
    PFN_cuCtxSynchronize cuCtxSynchronize = nullptr;
    PFN_cuModuleLoadData cuModuleLoadData = nullptr;
    PFN_cuModuleGetFunction cuModuleGetFunction = nullptr;
    PFN_cuMemAlloc cuMemAlloc = nullptr;
    PFN_cuMemFree cuMemFree = nullptr;
    PFN_cuMemcpyHtoD cuMemcpyHtoD = nullptr;
    PFN_cuMemcpyDtoH cuMemcpyDtoH = nullptr;
    PFN_cuMemcpy2D cuMemcpy2D = nullptr;
    PFN_cuMemsetD32 cuMemsetD32 = nullptr;
    PFN_cuLaunchKernel cuLaunchKernel = nullptr;
    PFN_cuGetErrorName cuGetErrorName = nullptr;
};

template <typename T>
bool LoadFn(HMODULE dll, const char *name, T &out) {
    out = (T)GetProcAddress(dll, name);
    return out != nullptr;
}

std::wstring CuErrorText(const DriverApi &api, const std::wstring &what, CUresult rc) {
    const char *nm = nullptr;
    if (api.cuGetErrorName) api.cuGetErrorName(rc, &nm);
    std::wstring msg = what;
    wchar_t tail[128];
    if (nm) {
        std::wstring wn = WidenUtf8(nm);
        swprintf(tail, 128, L"（CUDA 错误 %d: %s）", (int)rc, wn.c_str());
    } else {
        swprintf(tail, 128, L"（CUDA 错误 %d）", (int)rc);
    }
    return msg + tail;
}
std::wstring CuErrorText(const DriverApi &api, const char *what, CUresult rc) {
    return CuErrorText(api, WidenUtf8(what), rc);
}

std::mutex g_probeMu;
bool g_probeDone = false;
CudaInfo g_info;
DriverApi g_api;

// 解码侧状态（只由解码线程使用，g_decMu 串行化）
std::mutex g_decMu;
// 正在等待/执行 CUDA 的主图任务数。预取任务看到它非零就让路，保证主图
// 不会被一串预取内核挡在后面。
std::atomic<int> g_mainWait{0};
bool g_engTried = false;
bool g_engReady = false;
CUcontext g_ctx = nullptr;
CUmodule g_mod = nullptr;
std::wstring g_modKind;

struct Kernels {
    CUfunction dcp=nullptr,xtGreen=nullptr, xtRgb=nullptr, rgba=nullptr;
    CUfunction sampleCfa=nullptr;
    CUfunction sub = nullptr;
    CUfunction scale = nullptr;
    CUfunction cfa = nullptr;
    CUfunction green = nullptr;
    CUfunction rgbLab = nullptr;
    CUfunction homo = nullptr;
    CUfunction border = nullptr;
    CUfunction finish = nullptr;
    CUfunction tone = nullptr;
    CUfunction display = nullptr;
    CUfunction cfaStats = nullptr;
    CUfunction dhtInit = nullptr;
    CUfunction dhtHots = nullptr;
    CUfunction dhtHotsApply = nullptr;
    CUfunction dhtHvDirs = nullptr;
    CUfunction dhtRefineHv = nullptr;
    CUfunction dhtRefineIhv = nullptr;
    CUfunction dhtGreens = nullptr;
    CUfunction dhtDiagDirs = nullptr;
    CUfunction dhtRefineIdiag = nullptr;
    CUfunction dhtRbDiag = nullptr;
    CUfunction dhtRbHv = nullptr;
    CUfunction dhtFinish = nullptr;
    CUfunction rcdLpf = nullptr;
    CUfunction rcdDir = nullptr;
    CUfunction rcdGreen = nullptr;
    CUfunction rcdDebiasH = nullptr;
    CUfunction rcdDebiasV = nullptr;
    CUfunction rcdRbPrepare = nullptr;
    CUfunction rcdRbStats = nullptr;
    CUfunction rcdRbCoef = nullptr;
    CUfunction rcdRbAverage = nullptr;
    CUfunction rcdRbTentative = nullptr;
    CUfunction rcdRbResidual = nullptr;
    CUfunction rcdRbSmooth = nullptr;
    CUfunction rcdRbOut = nullptr;
    CUfunction chromaDown = nullptr;
    CUfunction chromaH = nullptr;
    CUfunction chromaV = nullptr;
    CUfunction chromaUp = nullptr;

    CUfunction sharpen = nullptr;
    CUfunction hist = nullptr;
    CUfunction sceneHist = nullptr;
};
Kernels g_k;

struct Arena {
    CUdeviceptr base = 0;
    size_t cap = 0;
};
Arena g_arena;

bool EnsureEngine(std::wstring &err) {
    if (g_engReady) return true;
    if (g_engTried) {
        err = L"CUDA 引擎初始化失败";
        return false;
    }
    g_engTried = true;
    if (!g_info.available || !g_api.coreReady) {
        err = L"CUDA 不可用";
        return false;
    }
    DriverApi &a = g_api;
    CUresult rc = a.cuCtxCreate(&g_ctx, 0, 0);
    if (rc != kCudaSuccess || !g_ctx) {
        err = CuErrorText(a, L"创建 CUDA 上下文失败", rc);
        return false;
    }
    rc = a.cuCtxSetCurrent(g_ctx);
    if (rc != kCudaSuccess) {
        err = CuErrorText(a, L"激活 CUDA 上下文失败", rc);
        return false;
    }

    int ver = g_info.major * 10 + g_info.minor;
    bool loaded = false;
    if (g_info.major >= 12) {
        rc = a.cuModuleLoadData(&g_mod, (const void *)kCudaCubinSm120);
        if (rc == kCudaSuccess && g_mod) {
            g_modKind = L"sm_" + std::to_wstring(ver) + L" cubin";
            loaded = true;
        }
    }
    if (!loaded) {
        const char *ptx = (g_info.major >= 12) ? kCudaPtxSm120 : kCudaPtxSm86;
        rc = a.cuModuleLoadData(&g_mod, (const void *)ptx);
        if (rc == kCudaSuccess && g_mod) {
            g_modKind = L"PTX JIT";
            loaded = true;
        }
    }
    if (!loaded || !g_mod) {
        err = CuErrorText(a, L"加载 CUDA 解码内核失败", rc);
        return false;
    }

    struct {
        const char *name;
        CUfunction *fn;
    } fns[] = {
        {"k_dcp",&g_k.dcp},{"k_xt_green",&g_k.xtGreen},{"k_xt_rgb",&g_k.xtRgb},{"k_rgba",&g_k.rgba},
        {"k_sample_cfa",&g_k.sampleCfa},
        {"k_sub", &g_k.sub},
        {"k_scale", &g_k.scale},
        {"k_cfa", &g_k.cfa},
        {"k_green", &g_k.green},
        {"k_rgb_lab", &g_k.rgbLab},
        {"k_homo", &g_k.homo},
        {"k_border", &g_k.border},
        {"k_finish", &g_k.finish},
        {"k_tone", &g_k.tone},
        {"k_display", &g_k.display},
        {"k_cfa_stats", &g_k.cfaStats},
        {"k_dht_init", &g_k.dhtInit},
        {"k_dht_hots", &g_k.dhtHots},
        {"k_dht_hots_apply", &g_k.dhtHotsApply},
        {"k_dht_hv_dirs", &g_k.dhtHvDirs},
        {"k_dht_refine_hv", &g_k.dhtRefineHv},
        {"k_dht_refine_ihv", &g_k.dhtRefineIhv},
        {"k_dht_greens", &g_k.dhtGreens},
        {"k_dht_diag_dirs", &g_k.dhtDiagDirs},
        {"k_dht_refine_idiag", &g_k.dhtRefineIdiag},
        {"k_dht_rbdiag", &g_k.dhtRbDiag},
        {"k_dht_rbhv", &g_k.dhtRbHv},
        {"k_dht_finish", &g_k.dhtFinish},
        {"k_rcd_lpf", &g_k.rcdLpf},
        {"k_rcd_dir", &g_k.rcdDir},
        {"k_rcd_green", &g_k.rcdGreen},
        {"k_rcd_debias_h", &g_k.rcdDebiasH},
        {"k_rcd_debias_v", &g_k.rcdDebiasV},
        {"k_rcd_rb_prepare", &g_k.rcdRbPrepare},
        {"k_rcd_rb_stats", &g_k.rcdRbStats},
        {"k_rcd_rb_coef", &g_k.rcdRbCoef},
        {"k_rcd_rb_average", &g_k.rcdRbAverage},
        {"k_rcd_rb_tentative", &g_k.rcdRbTentative},
        {"k_rcd_rb_residual", &g_k.rcdRbResidual},
        {"k_rcd_rb_smooth", &g_k.rcdRbSmooth},
        {"k_rcd_rb_out", &g_k.rcdRbOut},
        {"k_chroma_down", &g_k.chromaDown},
        {"k_chroma_h", &g_k.chromaH},
        {"k_chroma_v", &g_k.chromaV},
        {"k_chroma_up", &g_k.chromaUp},

        {"k_sharpen", &g_k.sharpen},
        {"k_hist", &g_k.hist},
        {"k_scene_hist", &g_k.sceneHist},
    };
    for (auto &f : fns) {
        rc = a.cuModuleGetFunction(f.fn, g_mod, f.name);
        if (rc != kCudaSuccess || !*f.fn) {
            err = CuErrorText(a, f.name, rc);
            return false;
        }
    }
    g_engReady = true;
    return true;
}

bool EnsureArena(size_t need, std::wstring &err) {
    if (g_arena.cap >= need) return true;
    DriverApi &a = g_api;
    if (g_arena.base) {
        a.cuMemFree(g_arena.base);
        g_arena.base = 0;
        g_arena.cap = 0;
    }
    size_t alloc = (need + (64u << 20) - 1) & ~((size_t)(64u << 20) - 1);
    CUdeviceptr p = 0;
    CUresult rc = a.cuMemAlloc(&p, alloc);
    if (rc != kCudaSuccess || !p) {
        err = CuErrorText(a, L"显存分配失败", rc);
        return false;
    }
    g_arena.base = p;
    g_arena.cap = alloc;
    return true;
}

inline int FcOf(uint32_t filters, int r, int c) {
    int shift = ((((r << 1) & 14) | (c & 1)) << 1);
    return (int)((filters >> shift) & 3u);
}

inline double NowMs() {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
}

struct CudaMemcpy2D {
    size_t srcXInBytes;
    size_t srcY;
    int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void *srcArray;
    size_t srcPitch;
    size_t dstXInBytes;
    size_t dstY;
    int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    void *dstArray;
    size_t dstPitch;
    size_t WidthInBytes;
    size_t Height;
};

const int kMemHost = 1;
const int kMemDevice = 2;

bool ImportCrx(ID3D11Texture2D*texture,CUdeviceptr dst,int left,int top,int w,int h){
    auto &a=g_api;
    using Resource=void*;
    int (WINAPI *reg)(Resource*,ID3D11Resource*,unsigned)=nullptr;
    int (WINAPI *unreg)(Resource)=nullptr;
    int (WINAPI *map)(unsigned,Resource*,void*)=nullptr;
    decltype(map) unmap=nullptr;
    int (WINAPI *array)(void**,Resource,unsigned,unsigned)=nullptr;
    if(!LoadFn(a.dll,"cuGraphicsD3D11RegisterResource",reg) ||
       !LoadFn(a.dll,"cuGraphicsUnregisterResource",unreg) ||
       !LoadFn(a.dll,"cuGraphicsMapResources",map) ||
       !LoadFn(a.dll,"cuGraphicsUnmapResources",unmap) ||
       !LoadFn(a.dll,"cuGraphicsSubResourceGetMappedArray",array))return {};
    GraphicsLock lock(GraphicsGate());
    Resource res=nullptr;
    if(reg(&res,texture,0))return false;
    bool ok=false;
    if(!map(1,&res,nullptr)){
        CudaMemcpy2D m{};
        m.srcMemoryType=3;m.srcXInBytes=size_t(left)*2;m.srcY=top;
        m.dstMemoryType=kMemDevice;m.dstDevice=dst;m.dstPitch=m.WidthInBytes=size_t(w)*2;m.Height=h;
        ok=!array(&m.srcArray,res,0,0)&&!a.cuMemcpy2D(&m);
        if(unmap(1,&res,nullptr))ok=false;
    }
    return !unreg(res)&&ok;
}

// Use a fresh, immutable-for-display texture. Only the decoder thread registers
// and maps it. The UI never sees a CUDA-owned resource.
std::atomic<size_t> textureBytes{0};
std::shared_ptr<ID3D11Texture2D> ShareFrame(ID3D11Device *device, int w,int h,
                                          CUdeviceptr src,CUdeviceptr scratch) {
    auto &a=g_api;
    const size_t bytes=size_t(w)*h*4;
    const size_t budget=std::min<size_t>(1536ull<<20,(g_info.vramMB<<20)/5);
    if(!device || bytes+textureBytes.load()>budget)return {};
    using Resource=void*;
    int (WINAPI *reg)(Resource*,ID3D11Resource*,unsigned)=nullptr;
    int (WINAPI *unreg)(Resource)=nullptr;
    int (WINAPI *map)(unsigned,Resource*,void*)=nullptr;
    decltype(map) unmap=nullptr;
    int (WINAPI *array)(void**,Resource,unsigned,unsigned)=nullptr;
    if(!LoadFn(a.dll,"cuGraphicsD3D11RegisterResource",reg) ||
       !LoadFn(a.dll,"cuGraphicsUnregisterResource",unreg) ||
       !LoadFn(a.dll,"cuGraphicsMapResources",map) ||
       !LoadFn(a.dll,"cuGraphicsUnmapResources",unmap) ||
       !LoadFn(a.dll,"cuGraphicsSubResourceGetMappedArray",array))return {};
    GraphicsLock displayLock(GraphicsGate());
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width=w;desc.Height=h;desc.MipLevels=desc.ArraySize=desc.SampleDesc.Count=1;
    desc.Format=DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
    ID3D11Texture2D *texture=nullptr;
    if(FAILED(device->CreateTexture2D(&desc,nullptr,&texture)))return {};
    textureBytes+=bytes;
    std::shared_ptr<ID3D11Texture2D> hold(texture,[bytes](ID3D11Texture2D*p){p->Release();textureBytes-=bytes;});
    Resource res=nullptr;
    if(reg(&res,texture,0))return {};
    bool ok=false;
    if(!map(1,&res,nullptr)){
        CudaMemcpy2D m{};
        m.srcMemoryType=kMemDevice;
        m.srcDevice=scratch;m.srcPitch=m.WidthInBytes=size_t(w)*4;
        m.Height=h;m.dstMemoryType=3;
        void*args[]={&src,&scratch,&w,&h};
        ok=!array(&m.dstArray,res,0,0) &&
           !a.cuLaunchKernel(g_k.rgba,(w+31)/32,(h+7)/8,1,32,8,1,0,nullptr,args,nullptr) &&
           !a.cuMemcpy2D(&m);
        if(unmap(1,&res,nullptr))ok=false;
    }
    if(unreg(res))ok=false;
    if(!ok)return {};
    return hold;
}

} // namespace

// ---------------------------------------------------------------------------
// 设备探测
// ---------------------------------------------------------------------------
const CudaInfo &GetCudaInfo() {
    std::lock_guard<std::mutex> lk(g_probeMu);
    if (g_probeDone) return g_info;
    g_probeDone = true;
    DriverApi &a = g_api;
    a.dll = LoadLibraryA("nvcuda.dll");
    if (!a.dll) return g_info;

    bool ok = true;
    ok &= LoadFn(a.dll, "cuInit", a.cuInit);
    ok &= LoadFn(a.dll, "cuDeviceGetCount", a.cuDeviceGetCount);
    ok &= LoadFn(a.dll, "cuDeviceGet", a.cuDeviceGet);
    ok &= LoadFn(a.dll, "cuDeviceGetName", a.cuDeviceGetName);
    ok &= LoadFn(a.dll, "cuDeviceGetAttribute", a.cuDeviceGetAttribute);
    ok &= LoadFn(a.dll, "cuDeviceTotalMem_v2", a.cuDeviceTotalMem) ||
          LoadFn(a.dll, "cuDeviceTotalMem", a.cuDeviceTotalMem);
    ok &= LoadFn(a.dll, "cuCtxCreate_v2", a.cuCtxCreate) ||
          LoadFn(a.dll, "cuCtxCreate", a.cuCtxCreate);
    LoadFn(a.dll, "cuCtxDestroy_v2", a.cuCtxDestroy) ||
        LoadFn(a.dll, "cuCtxDestroy", a.cuCtxDestroy);
    ok &= LoadFn(a.dll, "cuCtxSetCurrent", a.cuCtxSetCurrent);
    ok &= LoadFn(a.dll, "cuCtxSynchronize", a.cuCtxSynchronize);
    ok &= LoadFn(a.dll, "cuModuleLoadData", a.cuModuleLoadData);
    ok &= LoadFn(a.dll, "cuModuleGetFunction", a.cuModuleGetFunction);
    ok &= LoadFn(a.dll, "cuMemAlloc_v2", a.cuMemAlloc) ||
          LoadFn(a.dll, "cuMemAlloc", a.cuMemAlloc);
    ok &= LoadFn(a.dll, "cuMemFree_v2", a.cuMemFree) ||
          LoadFn(a.dll, "cuMemFree", a.cuMemFree);
    ok &= LoadFn(a.dll, "cuMemcpyHtoD_v2", a.cuMemcpyHtoD) ||
          LoadFn(a.dll, "cuMemcpyHtoD", a.cuMemcpyHtoD);
    ok &= LoadFn(a.dll, "cuMemcpyDtoH_v2", a.cuMemcpyDtoH) ||
          LoadFn(a.dll, "cuMemcpyDtoH", a.cuMemcpyDtoH);
    ok &= LoadFn(a.dll, "cuMemcpy2D_v2", a.cuMemcpy2D) ||
          LoadFn(a.dll, "cuMemcpy2D", a.cuMemcpy2D);
    ok &= LoadFn(a.dll, "cuMemsetD32_v2", a.cuMemsetD32) ||
          LoadFn(a.dll, "cuMemsetD32", a.cuMemsetD32);
    ok &= LoadFn(a.dll, "cuLaunchKernel", a.cuLaunchKernel);
    LoadFn(a.dll, "cuGetErrorName", a.cuGetErrorName);
    a.coreReady = ok;
    if (!ok) return g_info;

    if (a.cuInit(0) != kCudaSuccess) return g_info;
    int count = 0;
    if (a.cuDeviceGetCount(&count) != kCudaSuccess || count <= 0) return g_info;
    CUdevice dev = 0;
    if (a.cuDeviceGet(&dev, 0) != kCudaSuccess) return g_info;
    int major = 0, minor = 0;
    a.cuDeviceGetAttribute(&major, kAttrCcMajor, dev);
    a.cuDeviceGetAttribute(&minor, kAttrCcMinor, dev);
    if (major * 10 + minor < 86) return g_info; // 需要至少 compute 8.6
    char name[256] = {};
    if (a.cuDeviceGetName(name, sizeof name - 1, dev) != kCudaSuccess) std::strcpy(name, "NVIDIA GPU");
    size_t mem = 0;
    a.cuDeviceTotalMem(&mem, dev);
    g_info.available = true;
    g_info.major = major;
    g_info.minor = minor;
    g_info.vramMB = (unsigned long long)(mem >> 20);
    g_info.name = WidenUtf8(name);
    return g_info;
}

// ---------------------------------------------------------------------------
// GPU 解码
// ---------------------------------------------------------------------------
bool CudaDecodeRaw(LibRaw &raw, const DecodeOptions &opt,
                   const std::atomic<int> *cancelGen, int myGen,
                   std::shared_ptr<ImageData> &out, std::wstring &err,
                   double &processMs, double &displayMs,
                   std::vector<uint16_t> *debugRGB, bool lowPriority,const profile::Correction *correction) {
    processMs = displayMs = 0;
    if (!GetCudaInfo().available) {
        err = L"CUDA 不可用";
        return false;
    }
    const auto &S = raw.imgdata.sizes;
    const auto &C = raw.imgdata.color;
    const auto &I = raw.imgdata.idata;
    const auto &P = raw.imgdata.params;

    // 只接管：Bayer、三色、AHD/DHT/RCD、无降噪、无裁剪/坏点/暗场、无 Fuji 旋转。
    if (!opt.demosaic ||
        (opt.quality != 3 && opt.quality != 11 && opt.quality != 13) ||
        opt.noiseReduction) {
        err = L"当前解码选项由 CPU 处理";
        return false;
    }
    const bool xt = I.filters==9 && opt.xtrans;
    unsigned char pattern[36]{};
    if(xt){
        int counts[3]{};
        for(int i=0;i<36;i++){
            int ch=raw.COLOR(i/6,i%6);
            if(ch<0||ch>2)return false;
            pattern[i]=(unsigned char)ch;
            counts[ch]++;
        }
        if(counts[0]!=8||counts[1]!=20||counts[2]!=8)return false;
    }
    bool useDht = !xt && opt.quality == 11;
    bool useRcd = !xt && opt.quality == 13;
    bool usePlanes = useDht || useRcd;
    if (!xt) {
        // pre_interpolate 会把 G2 并入 G1，RCD/DHT 支持的是合并后的 2x2 模式。
        const uint32_t f = (uint32_t)I.filters;
        const uint32_t f2 = f & ~((f & 0x55555555u) << 1);
        if (f2 != 0x16161616u && f2 != 0x61616161u && f2 != 0x49494949u &&
            f2 != 0x94949494u) {
            wchar_t fb[96];
            swprintf(fb, 96, L"该 Bayer 排列暂不支持 CUDA (0x%08X)", f2);
            err = fb;
            return false;
        }
    }
    if (!raw.imgdata.rawdata.raw_image || I.colors != 3 || (!xt && I.filters <= 1000)) {
        err = L"该传感器格式暂不支持 CUDA 路径";
        return false;
    }
    if (raw.imgdata.rawdata.ioparams.zero_is_bad ||
        raw.imgdata.rawdata.ioparams.fuji_width) {
        err = L"该机型需要额外的 RAW 预处理";
        return false;
    }
    const unsigned rows = C.cblack[4], cols = C.cblack[5];
    if ((xt && (rows>1 || cols>1)) || rows > 2 || cols > 2 || (!rows != !cols)) {
        err = L"该机型使用二维黑电平模式";
        return false;
    }
    if (P.bad_pixels || P.dark_frame) {
        err = L"启用了坏点/暗场校正";
        return false;
    }
    if (S.pixel_aspect != 1.0) {
        err = L"该机型需要非方形像素拉伸";
        return false;
    }
    int W = (int)S.width, H = (int)S.height;
    int left = (int)S.left_margin, top = (int)S.top_margin;
    if (W < 32 || H < 32 || S.raw_pitch < (size_t)S.raw_width * 2) {
        err = L"RAW 尺寸异常";
        return false;
    }
    if (left + W > (int)S.raw_width || top + H > (int)S.raw_height) {
        err = L"RAW 裁切范围异常";
        return false;
    }
    size_t pitch2 = S.raw_pitch / 2;

    // 预取任务给主图让路：主图一旦进入 CUDA 阶段，预取最多等它这一轮
    // 结束，而不是继续抢占 g_decMu。等待有上限，避免异常状态下卡死。
    if (lowPriority) {
        for (int spin = 0; spin < 3000 && g_mainWait.load() > 0; ++spin) Sleep(1);
    }
    struct MainWaitGuard {
        bool active;
        explicit MainWaitGuard(bool a) : active(a) {
            if (active) g_mainWait.fetch_add(1);
        }
        ~MainWaitGuard() {
            if (active) g_mainWait.fetch_sub(1);
        }
    } waitGuard(!lowPriority);
    std::lock_guard<std::mutex> decLock(g_decMu);
    if(cancelGen && cancelGen->load()!=myGen){err=L"cancelled";return false;}
    if (!g_engReady) {
        std::wstring e;
        if (!EnsureEngine(e)) {
            err = e;
            return false;
        }
    }
    DriverApi &a = g_api;
    CUresult rc = a.cuCtxSetCurrent(g_ctx);
    if (rc != kCudaSuccess) {
        err = CuErrorText(a, L"激活 CUDA 上下文失败", rc);
        return false;
    }
    auto cancelled = [&]() {
        return cancelGen && cancelGen->load() != myGen;
    };

    const uint32_t filters = (uint32_t)I.filters;
    const uint32_t filters2 = filters & ~((filters & 0x55555555u) << 1);

    // 黑电平：adjust_bl() 后 cblack[c] = black + 原始 cblack[c]
    int cb[4];
    for (int c = 0; c < 4; ++c) cb[c] = (int)C.black + (int)C.cblack[c];
    // Fold a periodic black tile into k_sub's four channel offsets.
    // Require a unique phase per channel, leaving complex patterns to LibRaw.
    if (xt && rows) {
        for(int &c:cb)c+=int(C.cblack[6]);
    } else if (rows) {
        unsigned seen = 0;
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 2; ++x) {
                int c = FcOf(filters, y, x);
                auto offset = C.cblack[6 + (y % rows)*cols + x % cols];
                if (offset > 65535 || (seen & (1u << c) &&
                    cb[c] != int(C.black + C.cblack[c] + offset))) {
                    err = L"黑电平与 Bayer 相位不匹配";
                    return false;
                }
                cb[c] = int(C.black + C.cblack[c] + offset);
                seen |= 1u << c;
            }
        if (seen != 15) { err = L"需要独立的双绿通道"; return false; }
    }
    int maxAdj = (int)C.maximum - *std::min_element(cb, cb + 4);
    if (maxAdj <= 0) {
        err = L"黑电平参数异常";
        return false;
    }

    // 白平衡 pre_mul：复刻 scale_colors()
    float pm[4] = {1, 1, 1, 1};
    {
        bool got = false;
        if (C.as_shot_wb_applied) {
            pm[0] = pm[1] = pm[2] = pm[3] = 1.0f;
            got = true;
        } else {
            double sum[4] = {0, 0, 0, 0};
            int cnt[4] = {0, 0, 0, 0};
            for (int r = 0; r < 8; ++r)
                for (int cc = 0; cc < 8; ++cc) {
                    int c = xt ? pattern[(r%6)*6+cc%6] : FcOf(filters, r, cc);
                    if (c > 3) c = 3;
                    int v = (int)C.white[r][cc];
                    if (v > 0) sum[c] += v;
                    ++cnt[c];
                }
            if (sum[0] && sum[1] && sum[2] && sum[3]) {
                for (int c = 0; c < 4; ++c) pm[c] = (float)((double)cnt[c] / sum[c]);
                got = true;
            } else if (C.cam_mul[0] > 0.00001f && C.cam_mul[2] > 0.00001f) {
                std::memcpy(pm, C.cam_mul, sizeof pm);
                got = true;
            }
        }
        if (!got) {
            err = L"无法确定白平衡系数";
            return false;
        }
        if (pm[1] == 0) pm[1] = 1;
        if (pm[3] == 0) pm[3] = pm[1];
        for (float gain : pm)
            if (!std::isfinite(gain) || gain <= 0) {
                err = L"白平衡系数异常";
                return false;
            }
    }

    // 色彩矩阵：output_color=1 时 out_cam 就是 rgb_cam。
    // 注意 d65 在 LibRaw 中是 float 常量，这里必须用 float 字面量，
    // 否则与 CPU 的 xyz_cam 在某些矩阵元素上差 1 ulp，AHD 均匀性会翻转。
    static const double kXyzRgb[3][3] = {{0.4124564, 0.3575761, 0.1804375},
                                         {0.2126729, 0.7151522, 0.0721750},
                                         {0.0193339, 0.1191920, 0.9503041}};
    static const float kD65f[3] = {0.95047f, 1.0f, 1.08883f};
    float xyzCam[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float acc = 0;
            for (int k = 0; k < 3; ++k)
                acc += (float)(kXyzRgb[i][k] * (double)C.rgb_cam[k][j] /
                               (double)kD65f[i]);
            xyzCam[i][j] = acc;
        }

    int flip = (int)(S.flip & 7);
    int ow = (flip & 4) ? H : W;
    int oh = (flip & 4) ? W : H;
    size_t N = (size_t)W * H;
    size_t outBytes = (size_t)ow * oh * 4;

    // 高 ISO 色度净化参数，与 CPU CleanChromaHalf 保持一致。
    const float iso = raw.imgdata.other.iso_speed;
    const bool chromaStrong = iso > 3200.0f;
    const bool doChroma = iso >= 800.0f && W >= 16 && H >= 16;
    int chromaR = chromaStrong ? 6 : 4;
    float chromaSs = chromaStrong ? 3.2f : 2.4f;
    float chromaSy = chromaStrong ? 8.0f : 6.0f;
    float chromaSc = chromaStrong ? 14.0f : 10.0f;
    float chromaInv2y = 1.0f / (2.0f * chromaSy * chromaSy);
    float chromaInv2c = 1.0f / (2.0f * chromaSc * chromaSc);
    int HW = (W + 1) / 2, HH = (H + 1) / 2;

    // ---- 显存布局 ----
    size_t off = 0;
    auto take = [&](size_t bytes) -> size_t {
        off = (off + 255) & ~(size_t)255;
        size_t r = off;
        off += bytes;
        return r;
    };
    size_t mapBytes=correction?correction->table.size()*sizeof(float):0;
    size_t oDcp=take(mapBytes);
    size_t oBayer = take(N * 2);
    // CFA 结构降噪的源缓冲：内核从源读、写到 bayer，避免原地滤波时同色
    // 邻点被并发改写。只在可能启用滤波的高 ISO 下预留。
    const bool cfaCapable = !xt && iso >= 400.0f;
    size_t oCfaSrc = cfaCapable ? take(N * 2) : 0;
    size_t oOut = take(outBytes);
    size_t oShare = opt.interop ? take(outBytes) : 0;
    size_t oLut = take(65536 * 2);
    size_t oAgxY = 0, oAgxO = 0, oSceneHist = 0;
    if (opt.tone == 1) {
        oAgxY = take(65536 * 4);   // float yLut（按场景增益构建）
        oAgxO = take(65536 * 2);   // uint16 oetf
        oSceneHist = take(256 * 4); // 场景线性亮度直方图
    }
    size_t oGHist = take(1024 * 4);
    size_t oDmax = take(4);

    // 行宽按 32 个 float 对齐，保证 DHT 浮点平面每行都落在 128B 边界上。
    int PW = (W + 8 + 31) & ~31, PH = H + 8;
    size_t oGH = 0, oGV = 0;
    size_t oHR = 0, oHG = 0, oHB = 0;
    size_t oVR = 0, oVG = 0, oVB = 0;
    size_t oLH0 = 0, oLH1 = 0, oLH2 = 0;
    size_t oLV0 = 0, oLV1 = 0, oLV2 = 0;
    size_t oCbrt = 0;
    size_t oDR = 0, oDG = 0, oDB = 0;
    size_t oNdir = 0, oNdir2 = 0, oHot = 0, oStats = 0;
    size_t oLpf = 0, oDir = 0;
    size_t oRbScr = 0;
    int rbCore = 0, rbSH = 0;
    if(xt){
        oDG=take(N*2);
        oLH0=take(N*2); oLH1=take(N*2); oLH2=take(N*2);
    } else if (usePlanes) {
        size_t NP = (size_t)PW * PH;
        oDR = take(NP * 4);
        oDG = take(NP * 4);
        oDB = take(NP * 4);
        oNdir = take(NP);
        if (useDht) oNdir2 = take(NP);
        oHot = take(N * 4);
        oLH0 = take(N * 2);
        oLH1 = take(N * 2);
        oLH2 = take(N * 2);
        if (useDht) oStats = take(8 * 4);
        if (useRcd) {
            // 低通 + 去棋盘（水平结果、电平）共用同一块浮点缓冲。
            oLpf = take(NP * 8);
            oDir = take(NP * 4);
            // R/B 条带 scratch：10 个 vec4 平面。预算取显存的 1/8，
            // 上限 768MB、下限 256MB，按行宽带宽计算条带高度。
            size_t rowBytes = (size_t)10 * 16 * W;
            unsigned long long vram = g_info.vramMB;
            size_t budget = (size_t)std::min<unsigned long long>(
                768ull << 20,
                std::max<unsigned long long>(256ull << 20, (vram << 20) / 8));
            int maxSH = (int)(budget / rowBytes);
            int core = maxSH - 80;
            if (core < 64) core = 64;
            if (core > 1024) core = 1024;
            if (core > H) core = H;
            rbCore = core;
            rbSH = std::min(H, core + 80);
            oRbScr = take((size_t)10 * rbSH * W * 16);
        }
    } else {
        oGH = take(N * 2);
        oGV = take(N * 2);
        oHR = take(N * 2);
        oHG = take(N * 2);
        oHB = take(N * 2);
        oVR = take(N * 2);
        oVG = take(N * 2);
        oVB = take(N * 2);
        oLH0 = take(N * 2);
        oLH1 = take(N * 2);
        oLH2 = take(N * 2);
        oLV0 = take(N * 2);
        oLV1 = take(N * 2);
        oLV2 = take(N * 2);
        oCbrt = take(65536 * 4);
    }
    // 色度净化临时平面：半分辨率的 Y / Cb / Cr 及水平结果
    size_t oChromaY = 0, oChromaCb = 0, oChromaCr = 0;
    size_t oChromaTb = 0, oChromaTr = 0;
    if (doChroma) {
        size_t HN = (size_t)HW * HH;
        oChromaY = take(HN * 2);
        oChromaCb = take(HN * 2);
        oChromaCr = take(HN * 2);
        oChromaTb = take(HN * 2);
        oChromaTr = take(HN * 2);
    }
    size_t total = off;
    {
        std::wstring e;
        if (!EnsureArena(total, e)) {
            err = e;
            return false;
        }
    }
    CUdeviceptr base = g_arena.base;
    CUdeviceptr pBayer = base + oBayer, pOut = base + oOut;
    CUdeviceptr pCfaSrc = cfaCapable ? base + oCfaSrc : 0;
    CUdeviceptr pLut = base + oLut;
    CUdeviceptr pAgxY = opt.tone == 1 ? base + oAgxY : 0;
    CUdeviceptr pAgxO = opt.tone == 1 ? base + oAgxO : 0;
    CUdeviceptr pSceneHist = opt.tone == 1 ? base + oSceneHist : 0;
    CUdeviceptr pGHist = base + oGHist, pDmax = base + oDmax;
    CUdeviceptr pLH0 = base + oLH0, pLH1 = base + oLH1, pLH2 = base + oLH2;
    CUdeviceptr pGH = 0, pGV = 0, pHR = 0, pHG = 0, pHB = 0;
    CUdeviceptr pVR = 0, pVG = 0, pVB = 0, pLV0 = 0, pLV1 = 0, pLV2 = 0;
    CUdeviceptr pCbrt = 0, pHomo = 0;
    CUdeviceptr pDR = 0, pDG = 0, pDB = 0, pNdir = 0, pNdir2 = 0;
    CUdeviceptr pHot = 0, pStats = 0;
    CUdeviceptr pLpf = 0, pDir = 0, pRbScr = 0;
    CUdeviceptr pChromaY = 0, pChromaCb = 0, pChromaCr = 0;
    CUdeviceptr pChromaTb = 0, pChromaTr = 0;
    if (doChroma) {
        pChromaY = base + oChromaY;
        pChromaCb = base + oChromaCb;
        pChromaCr = base + oChromaCr;
        pChromaTb = base + oChromaTb;
        pChromaTr = base + oChromaTr;
    }
    if(xt) pDG=base+oDG;
    else if (usePlanes) {
        pDR = base + oDR;
        pDG = base + oDG;
        pDB = base + oDB;
        pNdir = base + oNdir;
        if (useDht) pNdir2 = base + oNdir2;
        pHot = base + oHot;
        if (useDht) pStats = base + oStats;
        if (useRcd) {
            pLpf = base + oLpf;
            pDir = base + oDir;
            pRbScr = base + oRbScr;
        }
    } else {
        pGH = base + oGH;
        pGV = base + oGV;
        pHR = base + oHR;
        pHG = base + oHG;
        pHB = base + oHB;
        pVR = base + oVR;
        pVG = base + oVG;
        pVB = base + oVB;
        pLV0 = base + oLV0;
        pLV1 = base + oLV1;
        pLV2 = base + oLV2;
        pCbrt = base + oCbrt;
        pHomo = pGH;
    }

    auto launch2d = [&](CUfunction fn, void **args, int w, int h) {
        unsigned gx = (unsigned)((w + 31) / 32);
        unsigned gy = (unsigned)((h + 7) / 8);
        return a.cuLaunchKernel(fn, gx, gy, 1, 32, 8, 1, 0, nullptr, args, nullptr);
    };
    auto failLaunch = [&](const char *what, CUresult r) {
        err = CuErrorText(a, what, r);
        return false;
    };

    double tStart = NowMs();

    // 可选逐段计时：设置 RAWLENS_CUDA_PROF=1 后向 stderr 打印每段 GPU 耗时。
    const bool gpuProf = std::getenv("RAWLENS_CUDA_PROF") != nullptr;
    double tProf = tStart;
    std::vector<std::pair<const char *, double>> profRows;
    auto profMark = [&](const char *name) {
        if (!gpuProf) return;
        a.cuCtxSynchronize();
        double t = NowMs();
        profRows.emplace_back(name, t - tProf);
        tProf = t;
    };
    struct ProfDump {
        const std::vector<std::pair<const char *, double>> *rows;
        ~ProfDump() {
            if (!rows) return;
            for (const auto &r : *rows)
                std::fprintf(stderr, "  %-16s %7.1f ms\n", r.first, r.second);
        }
    } profDump{&profRows};
    if (!gpuProf) profDump.rows = nullptr;

    // Match the CPU sampling grid before black subtraction.
    uint32_t sensorHist[1024]={};
    if(CrxSensor()){
        if(!ImportCrx(CrxSensor(),pBayer,left,top,W,H))return false;
        if(cfaCapable){
            if(a.cuMemsetD32(pGHist,0,1024))return false;
            void* args[]={&pBayer,&W,&H,(void*)&filters,&pGHist};
            if(launch2d(g_k.sampleCfa,args,(W+7)/8,(H+10)/11)||
               a.cuMemcpyDtoH(sensorHist,pGHist,sizeof sensorHist))return false;
        }
    }else{
        CudaMemcpy2D m{};
        m.srcMemoryType = kMemHost;
        m.srcHost = raw.imgdata.rawdata.raw_image + (size_t)top * pitch2 + left;
        m.srcPitch = S.raw_pitch;
        m.dstMemoryType = kMemDevice;
        m.dstDevice = pBayer;
        m.dstPitch = (size_t)W * 2;
        m.WidthInBytes = (size_t)W * 2;
        m.Height = (size_t)H;
        rc = a.cuMemcpy2D(&m);
        if (rc != kCudaSuccess) return failLaunch("上传 RAW 数据失败", rc);
    }
    profMark("upload");
    if (cancelled()) {
        err = L"cancelled";
        return false;
    }

    // ---- 黑电平 + data_maximum ----
    {
        rc = a.cuMemsetD32(pDmax, 0, 1);
        if (rc != kCudaSuccess) return failLaunch("清空 dmax 失败", rc);
        int pitch = W, zero = 0;
        void *args[] = {&pBayer, &pitch, &zero, &zero, &W, &H,
                        (void *)&filters, &cb[0], &cb[1], &cb[2], &cb[3],
                        &pBayer, &pDmax,pattern};
        rc = launch2d(g_k.sub, args, W, H);
        if (rc != kCudaSuccess) return failLaunch("k_sub", rc);
        unsigned dmax = 0;
        rc = a.cuMemcpyDtoH(&dmax, pDmax, 4);
        if (rc != kCudaSuccess) return failLaunch("读取 data_maximum 失败", rc);
        profMark("k_sub+dmax");
        libraw_decoder_info_t decoder{};
        if (raw.get_decoder_info(&decoder) == LIBRAW_SUCCESS &&
            !(decoder.decoder_flags & LIBRAW_DECODER_FIXEDMAXC) &&
            dmax > 0 && dmax < (unsigned)maxAdj &&
            (float)dmax > (float)maxAdj * 0.75f) {
            maxAdj = (int)dmax;
        }
    }
    if (cancelled()) {
        err = L"cancelled";
        return false;
    }

    // ---- 白平衡缩放 + 归一化系数 ----
    float dmaxPm = std::max(std::max(pm[0], pm[1]), std::max(pm[2], pm[3]));
    if (!(dmaxPm > 0.00001f)) {
        err = L"白平衡系数异常";
        return false;
    }
    float sm[4];
    int clip = 0x7fffffff;
    for (int c = 0; c < 4; ++c) {
        float p = pm[c] / dmaxPm;
        sm[c] = p * 65535.0f / (float)maxAdj;
        if (c < 3) {
            int ci = (int)(65535.0f * p);
            if (ci < clip) clip = ci;
        }
    }

    // ---- CFA 噪声估计（按通道） ----
    // 取 G 位点同色（横向 +2）邻点差的中位偏下分位：|N(0,σd)| 的 25% 分位是
    // 0.3186σd，σd=√2σ，所以 σ≈p25/0.4506。用 p25 而不是中位数，画面里
    // 真实纹理越多估计越保守，滤波也就越轻。R/B 的 sigma 按白平衡增益
    // sm[c]/sm[1] 缩放（放大倍数越高的通道噪声越大），比值限制在 0.5~2.5。
    float cfaSigR = 0.0f, cfaSigG = 0.0f, cfaSigB = 0.0f;
    {
        const unsigned short *buf = raw.imgdata.rawdata.raw_image;
        uint32_t hist[1024] = {0};
        int ns = 0;
        if(CrxSensor()){
            memcpy(hist,sensorHist,sizeof hist);
            for(auto n:hist)ns+=n;
        }else if (buf && cfaCapable) {
            for (int y = 1; y < H - 2; y += 11) {
                const unsigned short *row =
                    buf + (size_t)(y + top) * pitch2 + left;
                int take = 0;
                for (int x = 2; x < W - 3; x += 2) {
                    int c0 = FcOf(filters, y, x);
                    if (c0 != 1 && c0 != 3) continue;
                    int c1 = FcOf(filters, y, x + 2);
                    if (c1 != 1 && c1 != 3) continue;
                    if ((take++ & 3) != 0) continue;
                    int d = (int)row[x + 2] - (int)row[x];
                    if (d < 0) d = -d;
                    if (d > 1023) d = 1023;
                    ++hist[d];
                    ++ns;
                }
            }
        }
        if (ns > 4096) {
            uint32_t target = (uint32_t)(ns / 4), acc = 0;
            int d25 = 0;
            for (int i = 0; i < 1024; ++i) {
                acc += hist[i];
                if (acc >= target) {
                    d25 = i;
                    break;
                }
            }
            float sig16 = ((float)d25 / 0.4506f) * sm[1];
            if (sig16 >= 8.0f && sig16 <= 700.0f) {
                cfaSigG = sig16;
                float rR = sm[0] / sm[1], rB = sm[2] / sm[1];
                rR = rR < 0.5f ? 0.5f : (rR > 2.5f ? 2.5f : rR);
                rB = rB < 0.5f ? 0.5f : (rB > 2.5f ? 2.5f : rB);
                cfaSigR = sig16 * rR;
                cfaSigB = sig16 * rB;
            }
        }
        if (gpuProf && cfaSigG > 0.0f)
            std::fprintf(stderr, "  cfa noise sigma R=%.1f G=%.1f B=%.1f dn16\n",
                         cfaSigR, cfaSigG, cfaSigB);
    }
    float cfaAlpha = 0.80f;
    if (const char *e = std::getenv("RAWLENS_CFAG_ALPHA")) {
        float v = (float)std::atof(e);
        if (v >= 0.0f && v <= 1.0f) cfaAlpha = v;
    }
    if (const char *e = std::getenv("RAWLENS_CFA_ALPHA")) {
        float v = (float)std::atof(e);
        if (v >= 0.0f && v <= 1.0f) cfaAlpha = v;
    }
    const bool doCfa = cfaSigG > 0.0f && cfaAlpha > 0.001f && iso >= 400.0f;

    {
        void *args[] = {&pBayer, &W, &H, (void *)&filters,
                        &sm[0], &sm[1], &sm[2], &sm[3],pattern};
        rc = launch2d(g_k.scale, args, W, H);
        if (rc != kCudaSuccess) return failLaunch("k_scale", rc);
    }
    profMark("scale");
    if (doCfa) {
        float s0 = cfaSigR, s1 = cfaSigG, s2 = cfaSigB, alpha = cfaAlpha;
        void *args[] = {&pBayer, &pCfaSrc, &W, &H, (void *)&filters,
                        &s0, &s1, &s2, &alpha};
        rc = launch2d(g_k.cfa, args, W, H);
        if (rc != kCudaSuccess) return failLaunch("k_cfa", rc);
        pBayer = pCfaSrc;   // 后续去马赛克直接使用滤波结果
        profMark("cfa");
    }
    if (cancelled()) {
        err = L"cancelled";
        return false;
    }

    float p0 = pm[0] / dmaxPm, p1 = pm[1] / dmaxPm, p2 = pm[2] / dmaxPm;
    float m00 = C.rgb_cam[0][0], m01 = C.rgb_cam[0][1], m02 = C.rgb_cam[0][2];
    float m10 = C.rgb_cam[1][0], m11 = C.rgb_cam[1][1], m12 = C.rgb_cam[1][2];
    float m20 = C.rgb_cam[2][0], m21 = C.rgb_cam[2][1], m22 = C.rgb_cam[2][2];

    if(opt.tone==1){
        // Same Rec.2020 transform as LibRaw output_color=8. Keep the original
        // sRGB camera matrix above for AHD's XYZ edge decisions.
        const double wide[3][3]={{.627452,.329249,.043299},{.069109,.919531,.011360},{.016398,.088030,.895572}};
        float* dest[]={&m00,&m01,&m02,&m10,&m11,&m12,&m20,&m21,&m22};
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            float v=0;
            for(int k=0;k<3;k++)v+=float(wide[i][k]*C.rgb_cam[k][j]);
            *dest[3*i+j]=v;
        }
    }
    if(xt){
        void *greenArgs[]={&pBayer,&W,&H,pattern,&pDG};
        rc=launch2d(g_k.xtGreen,greenArgs,W,H);
        if(rc) return failLaunch("k_xt_green",rc);
        void *rgbArgs[]={&pBayer,&pDG,&W,&H,pattern,&clip,&p0,&p1,&p2,
            &m00,&m01,&m02,&m10,&m11,&m12,&m20,&m21,&m22,&pLH0,&pLH1,&pLH2};
        rc=launch2d(g_k.xtRgb,rgbArgs,W,H);
        if(rc) return failLaunch("k_xt_rgb",rc);
    } else if (useRcd) {
        // 方向图必须每帧清零：arena 跨解码复用，k_dht_hots 用 |=64 标记
        // 热点。残留位会让 k_dht_finish 回填上一帧的 Bayer 值。
        {
            size_t np = (size_t)PW * PH;
            rc = a.cuMemsetD32(pNdir, 0, (np + 3) / 4);
            if (rc != kCudaSuccess) return failLaunch("清空 RCD 热点图失败", rc);
        }
        // ---- RCD：初始化 padded 平面 ----
        {
            void *args[] = {&pBayer, &W, &H, (void *)&filters2, &PW,
                            &pDR,    &pDG, &pDB};
            rc = launch2d(g_k.dhtInit, args, PW, PH);
            if (rc != kCudaSuccess) return failLaunch("k_dht_init(rcd)", rc);
        }
        profMark("rcd_init");
        // ---- RCD：热点检测 + 应用 ----
        {
            void *args[] = {&pDR, &pDG, &pDB, &W, &H, (void *)&filters2, &PW,
                            &pNdir, &pHot};
            rc = launch2d(g_k.dhtHots, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_hots(rcd)", rc);
            void *argsA[] = {&pHot, &pNdir, &W, &H, (void *)&filters2, &PW,
                             &pDR,  &pDG,   &pDB};
            rc = launch2d(g_k.dhtHotsApply, argsA, W, H);
            if (rc != kCudaSuccess)
                return failLaunch("k_dht_hots_apply(rcd)", rc);
        }
        profMark("rcd_hots");
        // ---- RCD：3x3 低通 ----
        {
            void *args[] = {&pDR, &pDG, &pDB, &W, &H, (void *)&filters2, &PW,
                            &pLpf};
            rc = launch2d(g_k.rcdLpf, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_rcd_lpf", rc);
        }
        profMark("rcd_lpf");
        // ---- RCD：垂直/水平方向 ----
        {
            void *args[] = {&pDR, &pDG, &pDB, &W, &H, (void *)&filters2, &PW,
                            &pDir};
            rc = launch2d(g_k.rcdDir, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_rcd_dir", rc);
        }
        profMark("rcd_dir");
        // ---- RCD：绿色插值 ----
        {
            void *args[] = {&pDR, &pDG, &pDB, &W, &H, (void *)&filters2, &PW,
                            &pLpf, &pDir};
            rc = launch2d(g_k.rcdGreen, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_rcd_green", rc);
        }
        profMark("rcd_green");
        // ---- RCD：绿色去棋盘 ----
        {
            void *args[] = {&pDG, &W, &H, (void *)&filters2, &PW, &pLpf};
            rc = launch2d(g_k.rcdDebiasH, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_rcd_debias_h", rc);
            void *argsV[] = {&pDG, &W, &H, (void *)&filters2, &PW, &pLpf};
            rc = launch2d(g_k.rcdDebiasV, argsV, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_rcd_debias_v", rc);
        }
        profMark("rcd_debias");
        if (cancelled()) {
            err = L"cancelled";
            return false;
        }
        // ---- RCD：R/B 条带重建 ----
        // 每条带带 40 行上下边距，10 个 vec4 scratch 平面跨条带复用。
        {
            const int margin = 40;
            int ps = rbSH * W;
            for (int cy0 = 0; cy0 < H; cy0 += rbCore) {
                int cy1 = std::min(H, cy0 + rbCore);
                int ty0 = std::max(0, cy0 - margin);
                int ty1 = std::min(H, cy1 + margin);
                int rows = ty1 - ty0;
                {
                    void *args[] = {&pDR, &pDG, &pDB, (void *)&filters2,
                                    &W, &H, &PW, &pRbScr, &ps, &ty0, &ty1};
                    rc = launch2d(g_k.rcdRbPrepare, args, W, rows);
                    if (rc != kCudaSuccess)
                        return failLaunch("k_rcd_rb_prepare", rc);
                }
                {
                    void *args[] = {(void *)&filters2, &W, &H,
                                    &pRbScr, &ps, &ty0, &ty1};
                    rc = launch2d(g_k.rcdRbStats, args, W, rows);
                    if (rc != kCudaSuccess)
                        return failLaunch("k_rcd_rb_stats", rc);
                }
                {
                    void *args[] = {&W, &H, &pRbScr, &ps, &ty0, &ty1};
                    rc = launch2d(g_k.rcdRbCoef, args, W, (rows + 1) / 2);
                    if (rc != kCudaSuccess)
                        return failLaunch("k_rcd_rb_coef", rc);
                }
                {
                    void *args[] = {&W, &H, &pRbScr, &ps, &ty0, &ty1};
                    rc = launch2d(g_k.rcdRbAverage, args, W, rows);
                    if (rc != kCudaSuccess)
                        return failLaunch("k_rcd_rb_average", rc);
                }
                {
                    void *args[] = {&pDG, &W, &H, &PW,
                                    &pRbScr, &ps, &ty0, &ty1};
                    rc = launch2d(g_k.rcdRbTentative, args, W, (rows + 3) / 4);
                    if (rc != kCudaSuccess)
                        return failLaunch("k_rcd_rb_tentative", rc);
                }
                {
                    void *args[] = {&pDR, &pDG, &pDB, (void *)&filters2,
                                    &W, &H, &PW, &pRbScr, &ps, &ty0, &ty1};
                    rc = launch2d(g_k.rcdRbResidual, args, W, rows);
                    if (rc != kCudaSuccess)
                        return failLaunch("k_rcd_rb_residual", rc);
                }
                {
                    void *args[] = {&W, &H, &pRbScr, &ps, &ty0, &ty1};
                    rc = launch2d(g_k.rcdRbSmooth, args, W, rows);
                    if (rc != kCudaSuccess)
                        return failLaunch("k_rcd_rb_smooth", rc);
                }
                {
                    void *args[] = {&pDR, &pDG, &pDB, (void *)&filters2,
                                    &W, &H, &PW, &pRbScr, &ps,
                                    &ty0, &ty1, &cy0, &cy1};
                    rc = launch2d(g_k.rcdRbOut, args, W, (rows + 3) / 4);
                    if (rc != kCudaSuccess)
                        return failLaunch("k_rcd_rb_out", rc);
                }
                if (cancelled()) {
                    err = L"cancelled";
                    return false;
                }
            }
        }
        profMark("rcd_rb");
        // ---- RCD：恢复热点 + 高光混合 + 色彩矩阵 ----
        {
            void *args[] = {&pDR,    &pDG,    &pDB,    &pBayer, &pNdir,
                            &W,      &H,      (void *)&filters2, &PW,
                            &p0,     &p1,     &p2,     &clip,
                            &m00,    &m01,    &m02,    &m10,
                            &m11,    &m12,    &m20,    &m21,
                            &m22,    &pLH0,   &pLH1,   &pLH2};
            rc = launch2d(g_k.dhtFinish, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_finish(rcd)", rc);
            void *argsB[] = {&pBayer, &W, &H, (void *)&filters2,
                             &p0, &p1, &p2, &clip,
                             &m00, &m01, &m02, &m10, &m11, &m12, &m20, &m21,
                             &m22, &pLH0, &pLH1, &pLH2};
            rc = launch2d(g_k.border, argsB, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_border(rcd)", rc);
        }
        profMark("rcd_finish");
    } else if (useDht) {
        // 方向图必须每帧清零：arena 跨解码复用，且 k_dht_hots 用 |=64 标记
        // 热点、方向内核用 |= 累积。上帧残留的 bit64/方向位会把上一张
        // （或不同尺寸）的热点当成当前帧热点，k_dht_finish 直接回填原始
        // Bayer 值，导致 2x2 马赛克与散落黑点。显存布局随 W/H 变化，
        // 只有显式清零才能保证干净起点。
        {
            size_t np = (size_t)PW * PH;
            rc = a.cuMemsetD32(pNdir, 0, (np + 3) / 4);
            if (rc != kCudaSuccess) return failLaunch("清空 DHT 方向图失败", rc);
            rc = a.cuMemsetD32(pNdir2, 0, (np + 3) / 4);
            if (rc != kCudaSuccess) return failLaunch("清空 DHT 方向图2失败", rc);
        }
        // ---- DHT：CFA 通道最大/最小值 ----
        {
            unsigned int init[8] = {0, 0, 0, 0, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                    0xFFFFFFFFu, 0xFFFFFFFFu};
            rc = a.cuMemcpyHtoD(pStats, init, sizeof init);
            if (rc != kCudaSuccess) return failLaunch("初始化 CFA 统计失败", rc);
            void *args[] = {&pBayer, &W, &H, (void *)&filters2, &pStats};
            rc = launch2d(g_k.cfaStats, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_cfa_stats", rc);
        }
        unsigned int stats[8] = {};
        rc = a.cuMemcpyDtoH(stats, pStats, sizeof stats);
        if (rc != kCudaSuccess) return failLaunch("读取 CFA 统计失败", rc);
        // LibRaw seeds minima from image[0] before ignoring zero samples.
        // k_cfa_stats only reports positive minima. Preserve a zero seed.
        uint16_t first = 0;
        rc = a.cuMemcpyDtoH(&first, pBayer, sizeof first);
        if (rc != kCudaSuccess) return failLaunch("DHT first pixel", rc);
        profMark("cfa_stats");
        int c00 = FcOf(filters2, 0, 0);
        if (c00 == 3) c00 = 1;
        float chmax[3], chmin[3];
        for (int c = 0; c < 3; ++c) {
            chmax[c] = (float)stats[c];
            chmin[c] = (c == c00 && first && stats[4 + c] != 0xFFFFFFFFu)
                           ? (float)stats[4 + c] + 0.5f
                           : 0.5f;
        }

        // ---- DHT：初始化 padded nraw ----
        {
            void *args[] = {&pBayer, &W, &H, (void *)&filters2, &PW,
                            &pDR,    &pDG, &pDB};
            rc = launch2d(g_k.dhtInit, args, PW, PH);
            if (rc != kCudaSuccess) return failLaunch("k_dht_init", rc);
        }
        profMark("dht_init");
        // ---- DHT：热点检测 + 应用 ----
        {
            void *args[] = {&pDR, &pDG, &pDB, &W, &H, (void *)&filters2, &PW,
                            &pNdir, &pHot};
            rc = launch2d(g_k.dhtHots, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_hots", rc);
            void *argsA[] = {&pHot, &pNdir, &W, &H, (void *)&filters2, &PW,
                             &pDR,  &pDG,   &pDB};
            rc = launch2d(g_k.dhtHotsApply, argsA, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_hots_apply", rc);
        }
        profMark("dht_hots");
        // ---- DHT：水平/垂直方向图 ----
        {
            void *args[] = {&pDR, &pDG, &pDB, &W, &H, (void *)&filters2, &PW,
                            &pNdir};
            rc = launch2d(g_k.dhtHvDirs, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_hv_dirs", rc);
        }
        profMark("hv_dirs");
        {
            int pass0 = 0, pass1 = 1;
            void *args0[] = {&pNdir, &W, &H, &PW, &pass0};
            rc = launch2d(g_k.dhtRefineHv, args0, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_refine_hv(0)", rc);
            void *args1[] = {&pNdir, &W, &H, &PW, &pass1};
            rc = launch2d(g_k.dhtRefineHv, args1, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_refine_hv(1)", rc);
        }
        profMark("refine_hv");
        {
            void *args[] = {&pNdir, &pNdir2, &W, &H, &PW};
            rc = launch2d(g_k.dhtRefineIhv, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_refine_ihv", rc);
            std::swap(pNdir, pNdir2);
        }
        profMark("refine_ihv");
        // Confidence scale in white-balanced 16-bit green units.
        float floorG=iso>=400.f?std::clamp(std::max(3.5f*cfaSigG,5.f*std::sqrt(iso)),48.f,1050.f):0.f;
        // ---- DHT：缺失绿色 ----
        {
            void *args[] = {&pDR,   &pDG,   &pDB,     &W,       &H,
                            (void *)&filters2, &PW, &pNdir, &chmin[1], &chmax[1], &floorG};
            rc = launch2d(g_k.dhtGreens, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_greens", rc);
        }
        profMark("greens");
        // ---- DHT：对角方向图 + 细化 ----
        {
            void *args[] = {&pDR, &pDG, &pDB, &W, &H, (void *)&filters2, &PW,
                            &pNdir};
            rc = launch2d(g_k.dhtDiagDirs, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_diag_dirs", rc);
            void *argsR[] = {&pNdir, &pNdir2, &W, &H, &PW};
            rc = launch2d(g_k.dhtRefineIdiag, argsR, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_refine_idiag", rc);
            std::swap(pNdir, pNdir2);
        }
        profMark("diag_dirs");
        // ---- DHT：红蓝插值 ----
        {
            void *args[] = {&pDR,   &pDG,   &pDB,     &W,       &H,
                            (void *)&filters2, &PW, &pNdir,
                            &chmin[0], &chmax[0], &chmin[2], &chmax[2], &floorG};
            rc = launch2d(g_k.dhtRbDiag, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_rbdiag", rc);
            void *argsH[] = {&pDR,   &pDG,   &pDB,     &W,       &H,
                             (void *)&filters2, &PW, &pNdir,
                             &chmin[0], &chmax[0], &chmin[2], &chmax[2], &floorG};
            rc = launch2d(g_k.dhtRbHv, argsH, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_rbhv", rc);
        }
        profMark("rb");
        if (cancelled()) {
            err = L"cancelled";
            return false;
        }
        // ---- DHT：恢复热点 + 高光混合 + 色彩矩阵 ----
        {
            void *args[] = {&pDR,    &pDG,    &pDB,    &pBayer, &pNdir,
                            &W,      &H,      (void *)&filters2, &PW,
                            &p0,     &p1,     &p2,     &clip,
                            &m00,    &m01,    &m02,    &m10,
                            &m11,    &m12,    &m20,    &m21,
                            &m22,    &pLH0,   &pLH1,   &pLH2};
            rc = launch2d(g_k.dhtFinish, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_dht_finish", rc);
            void *argsB[] = {&pBayer, &W, &H, (void *)&filters2,
                             &p0, &p1, &p2, &clip,
                             &m00, &m01, &m02, &m10, &m11, &m12, &m20, &m21,
                             &m22, &pLH0, &pLH1, &pLH2};
            rc = launch2d(g_k.border, argsB, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_border", rc);
        }
        profMark("finish");
    } else {
        // ---- cbrt LUT ----
        {
            std::vector<float> cbrt(65536);
            for (int i = 0; i < 65536; ++i) {
                float r = (float)i / 65535.0f;
                cbrt[i] = r > 0.008856f ? std::pow(r, 1.f / 3.0f)
                                        : 7.787f * r + 16.f / 116.0f;
            }
            rc = a.cuMemcpyHtoD(pCbrt, cbrt.data(), cbrt.size() * sizeof(float));
            if (rc != kCudaSuccess) return failLaunch("上传 cbrt LUT 失败", rc);
        }

        // ---- AHD：绿色方向图 ----
        {
            void *args[] = {&pBayer, &W, &H, (void *)&filters2, &pGH, &pGV};
            rc = launch2d(g_k.green, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_green", rc);
        }
        // ---- AHD：R/B 插值 + CIELAB ----
        {
            float *x = &xyzCam[0][0];
            void *argsH[] = {&pBayer, &pGH, &pHR, &pHG, &pHB, &pLH0, &pLH1,
                             &pLH2,   &W,   &H,   (void *)&filters2,
                             &x[0], &x[1], &x[2], &x[3], &x[4], &x[5], &x[6],
                             &x[7], &x[8], &pCbrt};
            rc = launch2d(g_k.rgbLab, argsH, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_rgb_lab", rc);
            void *argsV[] = {&pBayer, &pGV, &pVR, &pVG, &pVB, &pLV0, &pLV1,
                             &pLV2,   &W,   &H,   (void *)&filters2,
                             &x[0], &x[1], &x[2], &x[3], &x[4], &x[5], &x[6],
                             &x[7], &x[8], &pCbrt};
            rc = launch2d(g_k.rgbLab, argsV, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_rgb_lab(V)", rc);
        }
        // ---- 均匀性图 ----
        {
            void *args[] = {&pLH0, &pLH1, &pLH2, &pLV0, &pLV1, &pLV2,
                            &W,     &H,     &pHomo};
            rc = launch2d(g_k.homo, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_homo", rc);
        }
        if (cancelled()) {
            err = L"cancelled";
            return false;
        }
        // ---- 合成 + 高光混合 + 色彩矩阵（复用 labH 平面存最终 RGB） ----
        {
            void *args[] = {&pHR, &pHG, &pHB, &pVR, &pVG, &pVB, &pHomo, &W, &H,
                            &p0, &p1, &p2, &clip,
                            &m00, &m01, &m02, &m10, &m11, &m12, &m20, &m21,
                            &m22, &pLH0, &pLH1, &pLH2};
            rc = launch2d(g_k.finish, args, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_finish", rc);
            void *argsB[] = {&pBayer, &W, &H, (void *)&filters2,
                             &p0, &p1, &p2, &clip,
                             &m00, &m01, &m02, &m10, &m11, &m12, &m20, &m21,
                             &m22, &pLH0, &pLH1, &pLH2};
            rc = launch2d(g_k.border, argsB, W, H);
            if (rc != kCudaSuccess) return failLaunch("k_border", rc);
        }
    }

    // ---- 色度净化：只处理 Cb/Cr，亮度 Y 全分辨率保留（高 ISO 彩色脏点） ----
    if (doChroma) {
        void *argsD[] = {&pLH0, &pLH1,     &pLH2,     &W,         &H,
                         &HW,   &HH,       &pChromaY, &pChromaCb, &pChromaCr};
        rc = launch2d(g_k.chromaDown, argsD, HW, HH);
        if (rc != kCudaSuccess) return failLaunch("k_chroma_down", rc);
        void *argsH[] = {&pChromaY, &pChromaCb, &pChromaCr,     &HW,
                         &HH,       &chromaR,   &chromaSs,      &chromaInv2y,
                         &chromaInv2c, &pChromaTb, &pChromaTr};
        rc = launch2d(g_k.chromaH, argsH, HW, HH);
        if (rc != kCudaSuccess) return failLaunch("k_chroma_h", rc);
        void *argsV[] = {&pChromaY, &pChromaTb, &pChromaTr, &HW, &HH, &chromaR,
                         &chromaSs, &chromaInv2y, &chromaInv2c, &pChromaCb,
                         &pChromaCr};
        rc = launch2d(g_k.chromaV, argsV, HW, HH);
        if (rc != kCudaSuccess) return failLaunch("k_chroma_v", rc);
        void *argsU[] = {&pChromaCb, &pChromaCr, &HW, &HH, &W, &H,
                         &pLH0,      &pLH1,      &pLH2};
        rc = launch2d(g_k.chromaUp, argsU, W, H);
        if (rc != kCudaSuccess) return failLaunch("k_chroma_up", rc);
        profMark("chroma");
    }
    if(mapBytes){
        CUdeviceptr map=base+oDcp;
        int nh=correction->hues,ns=correction->sats;
        rc=a.cuMemcpyHtoD(map,correction->table.data(),mapBytes);
        if(rc)return failLaunch("DCP map",rc);
        void* args[]={&pLH0,&pLH1,&pLH2,&W,&H,&map,&nh,&ns};
        rc=launch2d(g_k.dcp,args,W,H);
        if(rc)return failLaunch("DCP correction",rc);
    }
    rc = a.cuCtxSynchronize();
    if (rc != kCudaSuccess) return failLaunch("等待 CUDA 解码完成失败", rc);
    processMs = NowMs() - tStart;
    if (cancelled()) {
        err = L"cancelled";
        return false;
    }

    // ---- 调试输出：最终 16-bit RGB ----
    if (debugRGB) {
        std::vector<uint16_t> tmp(N);
        debugRGB->resize(N * 3);
        CUdeviceptr planes[3] = {pLH0, pLH1, pLH2};
        for (int c = 0; c < 3; ++c) {
            rc = a.cuMemcpyDtoH(tmp.data(), planes[c], N * 2);
            if (rc != kCudaSuccess) return failLaunch("下载调试 RGB 失败", rc);
            for (size_t i = 0; i < N; ++i) (*debugRGB)[i * 3 + c] = tmp[i];
        }
    }

    // ---- 显示映射（与 CPU 路径同一套表：curve 1D LUT 或 AgX 两张表） ----
    double tDisp = NowMs();
    int tone = opt.tone;
    float sceneGain = 1.0f;
    int sceneP50Bin = -1;
    if (tone == 1) {
        // 先在场景线性平面（去马赛克+色度净化之后）测亮度中位数。
        // 采样网格与整数公式与 CPU ComputeSceneHistogram 完全相同。
        rc = a.cuMemsetD32(pSceneHist, 0, 256);
        if (rc != kCudaSuccess) return failLaunch("清零场景直方图失败", rc);
        const int SW = (W + 3) / 4, SH = (H + 3) / 4;
        const size_t sceneSamples = (size_t)SW * SH;
        {
            unsigned threads = 256;
            unsigned blocks = (unsigned)std::min<size_t>(
                (sceneSamples + threads - 1) / threads, 2048);
            if (blocks == 0) blocks = 1;
            void *argsH[] = {&pLH0, &pLH1, &pLH2, &W, &H, &pSceneHist};
            rc = a.cuLaunchKernel(g_k.sceneHist, blocks, 1, 1, threads, 1, 1, 0,
                                  nullptr, argsH, nullptr);
            if (rc != kCudaSuccess) return failLaunch("k_scene_hist", rc);
        }
        uint32_t sceneHist[256] = {};
        rc = a.cuMemcpyDtoH(sceneHist, pSceneHist, sizeof sceneHist);
        if (rc != kCudaSuccess) return failLaunch("下载场景直方图失败", rc);
        profMark("agx_hist");
        sceneGain = opt.lockedGain ? opt.lockedGain/1024.f : SceneGainFromHistogram(sceneHist, sceneSamples, &sceneP50Bin);
        // yLut 按本图增益构建：中灰 -> 0.18；满量程仍低于 AgX 场景白。
        std::vector<float> yLut;
        BuildAgxYLut(sceneGain, yLut);
        profMark("agx_lut");
        rc = a.cuMemcpyHtoD(pAgxY, yLut.data(), yLut.size() * sizeof(float));
        if (rc != kCudaSuccess) return failLaunch("上传 AgX yLut 失败", rc);
        const std::vector<uint16_t> &oetf = GetAgxOetf();
        rc = a.cuMemcpyHtoD(pAgxO, oetf.data(), oetf.size() * sizeof(uint16_t));
        if (rc != kCudaSuccess) return failLaunch("上传 AgX oetf 失败", rc);
        profMark("agx_upload");
    } else {
        std::vector<uint16_t> lut;
        BuildDisplayLut(lut);
        rc = a.cuMemcpyHtoD(pLut, lut.data(), lut.size() * 2);
        if (rc != kCudaSuccess) return failLaunch("上传色调 LUT 失败", rc);
    }

    rc = a.cuMemsetD32(pGHist, 0, 1024);
    if (rc != kCudaSuccess) return failLaunch("清零输出直方图失败", rc);

    auto img = std::make_shared<ImageData>();
    img->w = ow;
    img->h = oh;
    img->sceneGain = sceneGain;
    img->sceneP50Bin = sceneP50Bin;

    {
        // Bayer scratch is dead after demosaicing. Write luma while encoding
        // BGRA, then compute a single histogram from the final pixels.
        CUdeviceptr pLum=(opt.sharpen && opt.sharpenAmount>0)?pBayer:0;
        void *args[] = {&pLH0, &pLH1, &pLH2, &W, &H, &pLut, &tone,
                        &pAgxY, &pAgxO, &flip, &pOut, &ow, &oh, &pLum};
        size_t totalPix = (size_t)ow * oh;
        unsigned threads = 256;
        unsigned blocks = (unsigned)std::min<size_t>((totalPix + threads - 1) / threads, 4096);
        if (blocks == 0) blocks = 1;
        rc = a.cuLaunchKernel(g_k.display, blocks, 1, 1, threads, 1, 1, 0, nullptr,
                              args, nullptr);
        if (rc != kCudaSuccess) return failLaunch("k_display", rc);
        if(pLum){
            int amt=opt.sharpenAmount,th=SharpenThreshold(iso);
            void *argsS[]={&pOut,&pLum,&ow,&oh,&amt,&th};
            rc=launch2d(g_k.sharpen,argsS,ow,oh);
            if(rc!=kCudaSuccess)return failLaunch("k_sharpen",rc);
            profMark("k_sharpen");
        }
        {
            void *argsH[] = {&pOut, &ow, &oh, &pGHist};
            size_t totalPix = (size_t)ow * oh;
            unsigned hb = (unsigned)std::min<size_t>((totalPix + 255) / 256, 4096);
            if (hb == 0) hb = 1;
            rc = a.cuLaunchKernel(g_k.hist, hb, 1, 1, 256, 1, 1, 0, nullptr,
                                  argsH, nullptr);
            if (rc != kCudaSuccess) return failLaunch("k_hist", rc);
            profMark("k_hist");
        }
        rc = a.cuCtxSynchronize();
        if (rc != kCudaSuccess) return failLaunch("k_display 同步", rc);
    }
    if (cancelled()){err=L"cancelled";return false;}
    // Reuse the released working planes via dedicated scratch allocated in
    // the arena. Never overwrite pOut: a failed registration can still download.
    if(opt.interop) img->texture=ShareFrame(opt.interop.get(),ow,oh,pOut,base+oShare);
    if(!img->texture){
        try { img->bgra.resize(outBytes); }
        catch (...) {err=L"无法分配全尺寸图像";return false;}
        rc = a.cuMemcpyDtoH(img->bgra.data(), pOut, outBytes);
        if (rc != kCudaSuccess) return failLaunch("下载 BGRA 输出失败", rc);
    }
    uint32_t ghist[1024] = {};
    rc = a.cuMemcpyDtoH(ghist, pGHist, sizeof ghist);
    if (rc != kCudaSuccess) return failLaunch("下载输出直方图失败", rc);
    std::memcpy(img->histR, ghist, 256 * 4);
    std::memcpy(img->histG, ghist + 256, 256 * 4);
    std::memcpy(img->histB, ghist + 512, 256 * 4);
    std::memcpy(img->histL, ghist + 768, 256 * 4);
    displayMs = NowMs() - tDisp;
    img->processMs = processMs;
    img->convertMs = displayMs;
    out = std::move(img);
    return true;
}
