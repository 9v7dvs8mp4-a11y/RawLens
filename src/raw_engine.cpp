#include "internal/rawlens_job.h"
#include "focus.h"
#include "distance_meta.h"
#include "raw_engine.h"
#include "dcp.h"
#include "cuda_decode.h"
#include "dx_decode.h"
#include "libraw/libraw.h"

#include <omp.h>
#include <wincodec.h>
#include <cwchar>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <mutex>
#include <array>
#include <atomic>
#include <vector>

using namespace std::chrono;

static double NowMs() {
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::wstring DecodeOptions::KeySuffix() const {
    wchar_t buf[160];
    swprintf(buf, 160, L"d%d-q%d-n%d-t%d-s%d-a%d-c%d-x%d-g%d-l%d-f%d-i%d-p%d", demosaic ? 1 : 0, quality,
             noiseReduction ? 1 : 0, nrThreshold, sharpen ? 1 : 0, sharpenAmount, colorMode,
             tone, cuda ? 1 : 0, lockedGain, xtrans, interop ? 1 : 0, dcp);
    return std::wstring(buf)+(crxGpu?L"-crxgpu":L"");
}

std::wstring CacheKeyFor(const std::wstring &path, const DecodeOptions &opt) {
    return path + L"|" + opt.KeySuffix();
}

static int MeteringName(int v) {
    switch (v) {
    case 0: return 0;
    case 1: return 1; // average
    case 2: return 2; // center weighted
    case 3: return 3; // spot
    case 4: return 4; // multi spot
    case 5: return 5; // pattern
    case 6: return 6; // partial
    default: return -1;
    }
}

static std::wstring MeteringText(int v) {
    switch (MeteringName(v)) {
    case 1: return L"平均测光";
    case 2: return L"中央重点测光";
    case 3: return L"点测光";
    case 4: return L"多点测光";
    case 5: return L"评价测光";
    case 6: return L"局部测光";
    default: return L"";
    }
}

static std::wstring ProgramText(int v) {
    switch (v) {
    case 1: return L"手动 (M)";
    case 2: return L"程序自动 (P)";
    case 3: return L"光圈优先 (A)";
    case 4: return L"快门优先 (S)";
    case 5: return L"创意程序";
    case 6: return L"运动程序";
    case 7: return L"人像程序";
    case 8: return L"风景程序";
    case 9: return L"B 门";
    default: return L"";
    }
}

static std::wstring ColorSpaceText(int cs) {
    if (cs == 1) return L"sRGB";
    if (cs == 2) return L"Adobe RGB";
    if (cs == 0xFFFF) return L"未校准";
    return L"";
}

static std::wstring GpsText(const libraw_gps_info_t &g) {
    if (!g.gpsparsed) return L"";
    auto fmt = [](const float (&d)[3], char ref, wchar_t pos) -> std::wstring {
        wchar_t hemi = ref ? (wchar_t)ref : pos;
        wchar_t buf[128];
        swprintf(buf, 128, L"%.0f°%.0f'%.1f\"%c", d[0], d[1], d[2], hemi);
        return buf;
    };
    std::wstring s;
    if (g.latitude[0] != 0 || g.latitude[1] != 0 || g.latitude[2] != 0) {
        s += fmt(g.latitude, g.latref, L'N');
    }
    if (g.longitude[0] != 0 || g.longitude[1] != 0 || g.longitude[2] != 0) {
        if (!s.empty()) s += L"  ";
        s += fmt(g.longitude, g.longref, L'E');
    }
    if (g.altitude != 0.0f) {
        wchar_t buf[64];
        swprintf(buf, 64, L"  %.0f m", g.altitude);
        s += buf;
    }
    return s;
}

static void AddRow(ExifInfo &e, const std::wstring &label, const std::wstring &value) {
    if (!value.empty()) e.rows.emplace_back(label, value);
}

static std::wstring JoinNonEmpty(const std::wstring &a, const std::wstring &b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    return a + L" " + b;
}

static void ExtractExif(LibRaw &raw, const std::wstring &path, ExifInfo &e,const FocusExtras& extra={}) {
    const auto &I = raw.imgdata.idata;
    const auto &O = raw.imgdata.other;
    const auto &C = raw.imgdata.color;
    const auto &S = raw.imgdata.sizes;
    const auto &L = raw.imgdata.lens;
    const auto &SI = raw.imgdata.shootinginfo;

    ReadFocus(raw.imgdata,e,path,extra);
    e.focusDistance=distance_meta::read(raw.imgdata);
    e.fileName = FileNameOf(path);
    e.folder = ParentDir(path);
    e.ext = LowerExt(path);
    for (auto &c : e.ext) c = (wchar_t)towupper(c);
    if (!e.ext.empty() && e.ext[0] == L'.') e.ext.erase(e.ext.begin());
    e.format = e.ext;
    e.camera = TrimWs(JoinNonEmpty(ExifText(I.make, sizeof(I.make)), ExifText(I.model, sizeof(I.model))));
    if (e.camera.empty()) e.camera = ExifText(I.normalized_model, sizeof(I.normalized_model));

    e.lens = TrimWs(ExifText(L.Lens, sizeof(L.Lens)));
    if (e.lens.empty()) e.lens = TrimWs(ExifText(L.LensMake, sizeof(L.LensMake)));
    if (e.lens.empty()) e.lens = e.camera.size() ? L"" : L"";

    e.date = FormatTimestamp(O.timestamp);
    e.focal = FormatFocal(O.focal_len);
    e.aperture = FormatAperture(O.aperture);
    e.shutter = FormatShutter(O.shutter);
    float iso = O.iso_speed;
    if (!(iso > 0.0f)) iso = raw.imgdata.makernotes.common.real_ISO;
    if (iso > 0.0f) {
        wchar_t buf[32];
        swprintf(buf, 32, L"%.0f", iso);
        e.iso = buf;
    }
    float f35 = (float)L.FocalLengthIn35mmFormat;
    if (f35 <= 0.0f) f35 = L.makernotes.FocalLengthIn35mmFormat;
    if (f35 > 0.0f) {
        wchar_t buf[32];
        swprintf(buf, 32, L"%.0f mm", f35);
        e.focal35 = buf;
    }

    e.width = S.width;
    e.height = S.height;
    e.rawWidth = S.raw_width;
    e.rawHeight = S.raw_height;
    e.bits = C.raw_bps;
    if (e.bits <= 0) e.bits = 14;

    e.compression.clear();
    std::wstring makeLower = ExifText(I.make, sizeof(I.make));
    for (auto &c : makeLower) c = (wchar_t)towlower(c);

    if (makeLower.find(L"sony") != std::wstring::npos) {
        int t = raw.imgdata.makernotes.sony.SonyRawFileType;
        if (raw.imgdata.makernotes.sony.RAWFileType == 0 && t == 0xFFFF) t = 0;
        switch (t) {
        case 0: e.compression = L"未压缩 14-bit"; break;
        case 1: e.compression = L"未压缩 12-bit"; break;
        case 2: e.compression = L"压缩 RAW"; e.compressed = true; break;
        case 3: e.compression = L"无损压缩"; e.compressed = true; break;
        case 4: e.compression = L"无损压缩 v2"; e.compressed = true; break;
        default: break;
        }
    } else if (makeLower.find(L"nikon") != std::wstring::npos) {
        int t = raw.imgdata.makernotes.nikon.NEFCompression;
        switch (t) {
        case 1: e.compression = L"有损压缩 (type 1)"; e.compressed = true; break;
        case 2: e.compression = L"未压缩"; break;
        case 3: e.compression = L"无损压缩"; e.compressed = true; break;
        case 4: e.compression = L"有损压缩 (type 2)"; e.compressed = true; break;
        case 5: e.compression = L"压缩 12-bit"; e.compressed = true; break;
        case 6: e.compression = L"未压缩 14→12-bit"; break;
        case 7: e.compression = L"未压缩 12-bit"; break;
        case 8: e.compression = L"Small RAW"; e.compressed = true; break;
        case 9: e.compression = L"压缩 12-bit"; e.compressed = true; break;
        case 10: e.compression = L"压缩 14-bit"; e.compressed = true; break;
        case 13: e.compression = L"高效压缩 (HE)"; e.compressed = true; break;
        case 14: e.compression = L"高效压缩* (HE*)"; e.compressed = true; break;
        default: break;
        }
    } else if (makeLower.find(L"canon") != std::wstring::npos) {
        int q = raw.imgdata.makernotes.canon.Quality;
        if (q == 7) { e.compression = L"CRAW 压缩"; e.compressed = true; }
        else if (q == 4 || q == 3) { e.compression = L"RAW"; }
    }
    if (e.compression.empty()) {
        // 通用启发式：按每像素文件体积粗略提示，不作为精确结论
        double bpp = (S.width && S.height)
                         ? (double)FileSizeOnDisk(path) * 8.0 / ((double)S.width * S.height)
                         : 0.0;
        if (bpp > 0.0 && bpp < (double)e.bits * 0.72) {
            e.compression = L"压缩 RAW";
            e.compressed = true;
        }
    }

    double mp = (double)S.width * (double)S.height / 1e6;
    wchar_t buf[128];
    swprintf(buf, 128, L"%.1f MP", mp);
    std::wstring mpText = buf;
    swprintf(buf, 128, L"%u × %u", (unsigned)S.width, (unsigned)S.height);
    std::wstring resText = buf;
    swprintf(buf, 128, L"%u × %u", (unsigned)S.raw_width, (unsigned)S.raw_height);
    std::wstring rawResText = buf;

    AddRow(e, L"文件", e.fileName);
    AddRow(e, L"文件夹", e.folder);
    AddRow(e, L"大小", FormatBytes(FileSizeOnDisk(path)));
    AddRow(e, L"格式", e.format + L" RAW");
    AddRow(e, L"输出尺寸", resText + L"  (" + mpText + L")");
    AddRow(e, L"传感器尺寸", rawResText);
    AddRow(e, L"位深", std::to_wstring(e.bits) + L" bit");
    AddRow(e, L"压缩", e.compression);
    AddRow(e, L"相机", e.camera);
    AddRow(e, L"镜头", e.lens);
    AddRow(e, L"拍摄时间", e.date);
    AddRow(e, L"焦距", e.focal);
    AddRow(e, L"35mm 等效", e.focal35);
    AddRow(e, L"光圈", e.aperture);
    AddRow(e, L"快门", e.shutter);
    AddRow(e, L"ISO", e.iso);
    AddRow(e, L"曝光模式", ProgramText(SI.ExposureProgram));
    AddRow(e, L"测光模式", MeteringText(SI.MeteringMode));
    AddRow(e, L"色彩空间", ColorSpaceText(C.ExifColorSpace));
    AddRow(e, L"机身序列", ExifText(SI.BodySerial, sizeof(SI.BodySerial)));
    AddRow(e, L"镜头序列", ExifText(L.LensSerial, sizeof(L.LensSerial)));
    AddRow(e, L"软件", ExifText(I.software, sizeof(I.software)));
    AddRow(e, L"作者", ExifText(O.artist, sizeof(O.artist)));
    AddRow(e, L"版权", ExifText(O.desc, sizeof(O.desc)));
    AddRow(e, L"GPS", GpsText(O.parsed_gps));
    if (I.dng_version) {
        swprintf(buf, 128, L"%u.%u.%u.%u", (I.dng_version >> 24) & 255,
                 (I.dng_version >> 16) & 255, (I.dng_version >> 8) & 255,
                 I.dng_version & 255);
        AddRow(e, L"DNG 版本", buf);
    }
    AddRow(e, L"原始文件名", ExifText(C.OriginalRawFileName, sizeof(C.OriginalRawFileName)));
}

static bool WicDecodeMemory(const uint8_t *data, size_t len, std::vector<uint32_t> &out,
                            int &w, int &h, std::wstring &err, int divisor = 1, int expectedW = 0, int expectedH = 0) {
    if (!data || len == 0) return false;
    IWICImagingFactory *factory = nullptr;
    IWICStream *stream = nullptr;
    IWICBitmapDecoder *decoder = nullptr;
    IWICBitmapFrameDecode *frame = nullptr;
    IWICFormatConverter *conv = nullptr;
    IWICBitmapScaler *scaler = nullptr;
    UINT ww = 0, hh = 0;
    bool ok = false;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&factory));
    if (FAILED(hr)) { err = L"WIC 初始化失败"; goto done; }
    hr = factory->CreateStream(&stream);
    if (FAILED(hr)) { err = L"WIC stream 失败"; goto done; }
    hr = stream->InitializeFromMemory((BYTE *)data, (DWORD)len);
    if (FAILED(hr)) { err = L"WIC 内存流失败"; goto done; }
    hr = factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder);
    if (FAILED(hr)) { err = L"缩略图解码器不可用"; goto done; }
    hr = decoder->GetFrame(0, &frame);
    if (FAILED(hr)) { err = L"缩略图帧读取失败"; goto done; }
    hr = factory->CreateFormatConverter(&conv);
    if (FAILED(hr)) { err = L"WIC 转换器失败"; goto done; }
    if (divisor > 1) {
        if (FAILED(frame->GetSize(&ww, &hh)) || ww != UINT(expectedW) || hh != UINT(expectedH) ||
            FAILED(factory->CreateBitmapScaler(&scaler)) ||
            FAILED(scaler->Initialize(frame, (ww + divisor - 1) / divisor,
                (hh + divisor - 1) / divisor, WICBitmapInterpolationModeFant))) goto done;
    }
    hr = conv->Initialize(scaler ? static_cast<IWICBitmapSource*>(scaler) : frame, GUID_WICPixelFormat32bppPBGRA, WICBitmapDitherTypeNone, nullptr, 0.0,
                          WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) { err = L"缩略图像素格式转换失败"; goto done; }
    conv->GetSize(&ww, &hh);
    if (!ww || !hh || ww > 20000 || hh > 20000) { err = L"缩略图尺寸异常"; goto done; }
    out.resize((size_t)ww * hh);
    hr = conv->CopyPixels(nullptr, ww * 4, (UINT)(out.size() * 4), (BYTE *)out.data());
    if (FAILED(hr)) { err = L"缩略图像素读取失败"; goto done; }
    w = (int)ww;
    h = (int)hh;
    for (auto &px : out) px |= 0xFF000000u;
    ok = true;

done:
    SafeRelease(conv);
    SafeRelease(scaler);
    SafeRelease(frame);
    SafeRelease(decoder);
    SafeRelease(stream);
    SafeRelease(factory);
    return ok;
}

void ApplyFlipBGRA(std::vector<uint8_t> &pixels, int &w, int &h, int flip) {
    flip &= 7;
    if (!flip || w <= 0 || h <= 0) return;
    int sw = w, sh = h;
    int ow = (flip & 4) ? sh : sw;
    int oh = (flip & 4) ? sw : sh;
    std::vector<uint8_t> dst((size_t)ow * oh * 4);
    for (int oy = 0; oy < oh; ++oy) {
        for (int ox = 0; ox < ow; ++ox) {
            int r = oy, c = ox;
            if (flip & 4) std::swap(r, c);
            if (flip & 2) r = sh - 1 - r;
            if (flip & 1) c = sw - 1 - c;
            if (r < 0 || r >= sh || c < 0 || c >= sw) continue;
            size_t si = ((size_t)r * sw + c) * 4;
            size_t di = ((size_t)oy * ow + ox) * 4;
            dst[di + 0] = pixels[si + 0];
            dst[di + 1] = pixels[si + 1];
            dst[di + 2] = pixels[si + 2];
            dst[di + 3] = pixels[si + 3];
        }
    }
    pixels.swap(dst);
    w = ow;
    h = oh;
}

void ApplyFlipThumb(std::vector<uint32_t> &pixels, int &w, int &h, int flip) {
    flip &= 7;
    if (!flip || w <= 0 || h <= 0) return;
    int sw = w, sh = h;
    int ow = (flip & 4) ? sh : sw;
    int oh = (flip & 4) ? sw : sh;
    std::vector<uint32_t> dst((size_t)ow * oh);
    for (int oy = 0; oy < oh; ++oy) {
        for (int ox = 0; ox < ow; ++ox) {
            int r = oy, c = ox;
            if (flip & 4) std::swap(r, c);
            if (flip & 2) r = sh - 1 - r;
            if (flip & 1) c = sw - 1 - c;
            if (r < 0 || r >= sh || c < 0 || c >= sw) continue;
            dst[(size_t)oy * ow + ox] = pixels[(size_t)r * sw + c];
        }
    }
    pixels.swap(dst);
    w = ow;
    h = oh;
}

static void BuildHistogram(const uint8_t *bgra, int w, int h, ImageData &img) {
    std::memset(img.histR, 0, sizeof(img.histR));
    std::memset(img.histG, 0, sizeof(img.histG));
    std::memset(img.histB, 0, sizeof(img.histB));
    std::memset(img.histL, 0, sizeof(img.histL));
    const int nthreads = std::max(1, std::min(32, omp_get_max_threads()));
    std::vector<std::vector<uint32_t>> local((size_t)nthreads, std::vector<uint32_t>(1024, 0));
#pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num();
        uint32_t *hr = local[tid].data();
        uint32_t *hg = hr + 256;
        uint32_t *hb = hg + 256;
        uint32_t *hl = hb + 256;
#pragma omp for schedule(static)
        for (int y = 0; y < h; ++y) {
            const uint8_t *p = bgra + (size_t)y * w * 4;
            for (int x = 0; x < w; ++x, p += 4) {
                uint32_t b = p[0], g = p[1], r = p[2];
                uint32_t l = (r * 77u + g * 150u + b * 29u) >> 8;
                ++hr[r];
                ++hg[g];
                ++hb[b];
                ++hl[l];
            }
        }
    }
    for (int t = 0; t < nthreads; ++t) {
        const uint32_t *hr = local[t].data();
        for (int i = 0; i < 256; ++i) {
            img.histR[i] += hr[i];
            img.histG[i] += hr[256 + i];
            img.histB[i] += hr[512 + i];
            img.histL[i] += hr[768 + i];
        }
    }
}

// ---------------------------------------------------------------------------
// 显示映射：场景线性（白平衡后、按传感器饱和值归一化，白点 = 65535）-> sRGB。
// 不做整幅“降曝光”：x = v / 65535 直接把场景白点对齐到输出白点，0.18 中灰
// 仍落在 0.18。输出曲线全部 C1、单调、非负：
//   0    ~ 0.05  gamma 2.2 暗部 toe（局部 gamma≈2.2，0 处斜率为 0，无负值）
//   0.05 ~ 0.18  三次 Hermite，中灰 0.18 处斜率 1.18（轻微 S，对比度 1.18）
//   0.18 ~ 0.60  三次 Hermite，0.60 处斜率回到 1，与肩部平滑衔接
//   0.60 ~ 1.00  幂函数肩部 y = 0.6 + 0.395*(1-(1-t)^p)，t=(x-0.6)/0.4，
//                p = 0.4/0.395 保证膝点一阶导连续；y(1)=0.995、端点斜率 0。
//                饱和高光被压到 252~254（配合抖动不会出现死白 255）。
// ---------------------------------------------------------------------------
static inline double SmoothStep01(double t) {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

static inline double HermiteSeg(double x, double x0, double y0, double m0,
                                double x1, double y1, double m1) {
    const double d = x1 - x0;
    const double t = (x - x0) / d;
    const double t2 = t * t, t3 = t2 * t;
    const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const double h10 = t3 - 2.0 * t2 + t;
    const double h01 = -2.0 * t3 + 3.0 * t2;
    const double h11 = t3 - t2;
    return h00 * y0 + h10 * d * m0 + h01 * y1 + h11 * d * m1;
}

static double ToneCurveSceneLinear(double x) {
    const double toe = 0.05, pivot = 0.18, knee = 0.60;
    const double midSlope = 1.18;   // 中灰附近对比度
    const double white = 0.995;     // 肩部终点，留 0.5% 不碰纯白
    if (x <= 0.0) return 0.0;
    if (x <= toe) {
        const double u = x / toe;
        const double w = SmoothStep01(1.0 - u);
        const double g = std::pow(u, 1.2);   // 与线性混合后 0 附近局部 gamma ≈ 2.2
        return x * (w * g + (1.0 - w));
    }
    if (x <= pivot) return HermiteSeg(x, toe, toe, 1.0, pivot, pivot, midSlope);
    if (x <= knee) return HermiteSeg(x, pivot, pivot, midSlope, knee, knee, 1.0);
    if (x <= 1.0) {
        const double t = (x - knee) / (1.0 - knee);
        const double p = (1.0 - knee) / (white - knee);   // 膝点斜率 = 1
        return knee + (white - knee) * (1.0 - std::pow(1.0 - t, p));
    }
    // 白点以上的余量：当前 16-bit 输入到不了这里（k_scale/LibRaw 已在白点截断），
    // 保留连续软尾部，将来接浮点管线时也不会把过曝值硬裁成纯白。
    return white + (0.999 - white) * (1.0 - std::exp(-(x - 1.0) * 4.0));
}

static inline double SrgbEncode01(double y) {
    if (y <= 0.0) return 0.0;
    if (y >= 1.0) return 1.0;
    return (y <= 0.0031308) ? 12.92 * y : 1.055 * std::pow(y, 1.0 / 2.4) - 0.055;
}

void BuildDisplayLut(std::vector<uint16_t> &lut) {
    lut.resize(65536);
    for (int i = 0; i < 65536; ++i) {
        double y = ToneCurveSceneLinear((double)i / 65535.0);
        double g = SrgbEncode01(y);
        int q = (int)(g * 255.0 * 64.0 + 0.5);
        if (q < 0) q = 0;
        if (q > 65535) q = 65535;
        lut[i] = (uint16_t)q;
    }
}

// ---------------------------------------------------------------------------
// AgX Base Rec.2020（Blender / EaryChow 的公开数学，独立实现）
//
// 线性 Rec.2020 -> inset 矩阵 -> log2(-10..+6.5 EV, 中灰 0.18)
// -> tunable sigmoid（pivot 0.18，slope 3.0，toe/shoulder power 1.5）
// -> 2.4 线性化 -> 高光轻抬 -> HSV 色相保留
// -> outset -> Rec.2020->sRGB。
//
// 矩阵均按列向量约定（out = M * in），中性灰严格保持中性。
// baseline exposure +0.7EV 折进 yLut；曝光增益由中灰 10% + 99.9 百分位
// 高光保护共同决定，使逆光画面保持深绿中灰、亮部仍能到白。
// ---------------------------------------------------------------------------
static constexpr double kAgxInset[3][3] = {
    {0.856627153315983, 0.0951212405381588, 0.0482516061458583},
    {0.137318972929847, 0.761241990602591, 0.101439036467562},
    {0.11189821299995, 0.0767994186031903, 0.811302368396859}};
static constexpr double kAgxOutset[3][3] = {
    {1.1271005818144368, -0.11060664309660322, -0.016493938717834569},
    {-0.14132976349843829, 1.1578237022162718, -0.016493938717834257},
    {-0.14132976349843826, -0.11060664309660294, 1.2519364065950402}};
static constexpr double kRec2020ToSrgb[3][3] = {
    {1.6604791627936868, -0.58765040781722511, -0.072839026818062785},
    {-0.12454958647566472, 1.132917766674125, -0.0083481806180548471},
    {-0.018150633939810694, -0.10058048446720549, 1.1185632490257986}};

static double AgxSigmoid(double x) {
    const double px = 10.0 / 16.5;
    const double py = 0.4894370895738783;   // 0.18^(1/2.4)
    const double power = 1.5;
    const double slope = 3.0;              // 对比度：2.4 -> 3.0（v1.9.9；v1.9.10 不变）
    // shoulder scale（toe scale 取负）：Jed Smith tunable sigmoid
    static const double scale = [] {
        const double px = 10.0 / 16.5;
        const double py = 0.4894370895738783;
        const double power = 1.5;
        const double slope = 3.0;
        const double a = std::pow(slope * (1.0 - px), -power);
        const double b = std::pow(slope * (1.0 - px) / (1.0 - py), power) - 1.0;
        return std::pow(a * b, -1.0 / power);
    }();
    const double sgn = (x < px) ? -1.0 : 1.0;
    const double t = slope * (x - px) / (sgn * scale);
    const double e = t / std::pow(1.0 + std::pow(t, power), 1.0 / power);
    return sgn * scale * e + py;
}

void BuildAgxYLut(float sceneGain, std::vector<float> &yLut) {
    if (!(sceneGain > 0.0f)) sceneGain = 1.0f;
    // Curve depends only on the exact gain. Bound host storage to 8.5 MiB.
    struct Entry {float gain=0; std::vector<float> values;};
    static std::array<Entry,32> cache;
    static size_t victim=0;
    static std::mutex mu;
    {
        std::lock_guard<std::mutex> guard(mu);
        for(const auto &e:cache)if(e.gain==sceneGain){
            yLut=e.values;
            return;
        }
    }
    yLut.resize(69632);
    // 场景曝光增益与 +0.7EV baseline exposure 一起折进 log2 输入：
    // 增益作用在 AgX 场景线性域，而不是先裁到 0..1 再放大。
    const double exposure = std::exp2(0.7) * (double)sceneGain;
    auto compute = [&](int i) {
        const double v = i<65536 ? double(i)/65535.0 : 1.0+(i-65535)/1024.0;
        // yLut：线性通道 -> log2 -> sigmoid -> 2.4 线性化
        double xn = 0.0;
        const double x = v * exposure;
        if (x > 0.0) {
            xn = (std::log2(x / 0.18) + 10.0) / 16.5;
            if (xn < 0.0) xn = 0.0;
            if (xn > 1.0) xn = 1.0;   // AgX 自己的场景白边界
        }
        double ys = AgxSigmoid(xn);
        if (ys < 0.0) ys = 0.0;   // 参考实现把负值/NaN 当 0
        double y = std::pow(ys, 2.4);
        // Bounded highlight lift. The old cubic overshot white and clipped
        // the shoulder. This ratio is monotone and fixes both endpoints.
        double lift = 2.0 * y * y * y;
        y = (y + lift) / (1.0 + lift);
        if (y < 0.0) y = 0.0;
        if (y > 1.0) y = 1.0;
        yLut[i] = (float)y;
    };
    // Keep CRX OpenMP teams intact. The GPU has a short dependency on this
    // CPU table. Share independent ranges with the Windows pool and let the
    // caller drain any work that has not started.
    int lanes=std::clamp(std::min(omp_get_max_threads(),omp_get_num_procs()/4),1,4);
    if(lanes==4 && omp_get_num_procs()>=24){
        std::atomic<int> next{0};
        auto drain = [&]{
            constexpr int chunk=512;
            static_assert(69632%chunk==0);
            for(int i=next.fetch_add(chunk);i<69632;i=next.fetch_add(chunk))
                for(int j=i;j<i+chunk;++j)compute(j);
        };
        auto work=CreateThreadpoolWork([](PTP_CALLBACK_INSTANCE,void *arg,PTP_WORK){
            (*static_cast<decltype(drain)*>(arg))();
        },&drain,nullptr);
        if(work){
            for(int i=1;i<12;++i)SubmitThreadpoolWork(work);
            drain();
            WaitForThreadpoolWorkCallbacks(work,TRUE);
            CloseThreadpoolWork(work);
        }else drain();
    }else{
#pragma omp parallel for schedule(static) num_threads(lanes) if(lanes>1)
        for(int i=0;i<69632;++i)compute(i);
    }
    std::lock_guard<std::mutex> guard(mu);
    auto &slot=cache[victim++%cache.size()];
    slot.values=yLut;
    slot.gain=sceneGain;
}

const std::vector<uint16_t> &GetAgxOetf() {
    static const std::vector<uint16_t> oetf = [] {
        std::vector<uint16_t> t(65536);
        for (int i = 0; i < 65536; ++i) {
            const double v = (double)i / 65535.0;
            // oetf：线性 sRGB -> 8bit 定点（g*255*64）
            int q = (int)(SrgbEncode01(v) * 255.0 * 64.0 + 0.5);
            if (q < 0) q = 0;
            if (q > 65535) q = 65535;
            t[i] = (uint16_t)q;
        }
        return t;
    }();
    return oetf;
}

void ComputeSceneHistogram(const unsigned short (*src)[4], int w, int h,
                           int colors, uint32_t hist[256], uint64_t &count) {
    std::memset(hist, 0, 256 * sizeof(uint32_t));
    count = 0;
    if (!src || w <= 0 || h <= 0) return;
    const int SW = (w + 3) / 4, SH = (h + 3) / 4;
    const int nthreads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<uint32_t>> local((size_t)nthreads, std::vector<uint32_t>(256, 0));
    std::vector<uint64_t> localCount((size_t)nthreads, 0);
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        uint32_t *lh = local[tid].data();
        uint64_t c = 0;
#pragma omp for schedule(static)
        for (int sy = 0; sy < SH; ++sy) {
            const unsigned short (*row)[4] = src + (size_t)sy * 4 * w;
            for (int sx = 0; sx < SW; ++sx) {
                const unsigned short *p = row[sx * 4];
                unsigned int r, g, b;
                if (colors == 1) {
                    r = g = b = p[0];
                } else {
                    r = p[0];
                    g = p[1];
                    b = p[2];
                }
                // Rec.2020 亮度，整数系数和为 65536；与 CUDA k_scene_hist 完全一致。
                const unsigned int lum = (r * 17216u + g * 44433u + b * 3887u) >> 16;
                ++lh[lum >> 8];
                ++c;
            }
        }
        localCount[tid] = c;
    }
    for (int t = 0; t < nthreads; ++t) {
        const uint32_t *lh = local[t].data();
        for (int i = 0; i < 256; ++i) hist[i] += lh[i];
        count += localCount[t];
    }
}

float SceneGainFromHistogram(const uint32_t hist[256], uint64_t count,
                             int *p50Bin) {
    if (!hist || count == 0) {
        if (p50Bin) *p50Bin = -1;
        return 1.0f;
    }
    const uint64_t target = (count + 1) / 2;
    uint64_t acc = 0;
    int bin = 255;
    for (int i = 0; i < 256; ++i) {
        acc += hist[i];
        if (acc >= target) {
            bin = i;
            break;
        }
    }
    if (p50Bin) *p50Bin = bin;
    // Interpolate the quantile within its bin. Dark bursts otherwise jump
    // in exposure when the median crosses one of the lowest bin boundaries.
    const double fraction = hist[bin] && acc >= target
        ? (double(target) - double(acc - hist[bin])) / hist[bin] : 0.5;
    const double p50 = std::max(0.5, bin + fraction) / 256.0;
    // 高光保护测光：中灰目标给出基础增益，再用 99.9 百分位限制逆光场景的
    // 抬升幅度。两者取较小值，既不会把逆光树叶推成灰雾，也不会让平均亮度
    // 正常的高调画面被压暗。
    double p999 = 1.0;
    const uint64_t target999 = (uint64_t)std::ceil((double)count * 0.999);
    uint64_t acc999 = 0;
    for (int i = 0; i < 256; ++i) {
        acc999 += hist[i];
        if (acc999 >= target999) {
            const double sub = double(target999 - (acc999 - hist[i])) / hist[i];
            p999 = std::max(0.5, i + sub) / 256.0;
            break;
        }
    }
    const double exposure = std::exp2(0.7);
    double gainMid = 0.10 / p50;
    double gainHigh = 1.30 / (p999 * exposure);
    double gain = std::min(gainMid, gainHigh);
    // RAWLENS_AGX_MID 仅用于现场调参对比，保留原中灰锚点语义。
    if (const char *e = std::getenv("RAWLENS_AGX_MID")) {
        const double v = std::atof(e);
        if (v > 0.0) gain = v / p50;
    }
    if (gain < 1.0) gain = 1.0;  // Do not lower the captured exposure.
    if (gain > 8.0) gain = 8.0;   // 1.0 * 8 * 2^0.7 = 13.0 < AgX 场景白 16.29
    // 量化到 1/1024，避免 CPU/GPU 浮点末位差异导致表内容不同。
    gain = std::floor(gain * 1024.0 + 0.5) / 1024.0;
    return (float)gain;
}

static void ReduceBgraHistogram(const std::vector<std::vector<uint32_t>> &local, int nthreads,
                                ImageData &img) {
    std::memset(img.histR, 0, sizeof(img.histR));
    std::memset(img.histG, 0, sizeof(img.histG));
    std::memset(img.histB, 0, sizeof(img.histB));
    std::memset(img.histL, 0, sizeof(img.histL));
    for (int t = 0; t < nthreads; ++t) {
        const uint32_t *hr = local[t].data();
        for (int i = 0; i < 256; ++i) {
            img.histR[i] += hr[i];
            img.histG[i] += hr[256 + i];
            img.histB[i] += hr[512 + i];
            img.histL[i] += hr[768 + i];
        }
    }
}

// 三角抖动（TPDF）：每个像素、每个通道独立，峰峰值 ±0.5 LSB。
// 返回以 1/64 LSB 为单位的整数，直接加到 LUT 定点值上再 >>6。
static inline uint64_t DitherHash(int x, int y) {
    uint64_t h = (uint64_t)(uint32_t)x * 0x9E3779B97F4A7C15ull +
                 (uint64_t)(uint32_t)y * 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

static inline int TriDither(uint64_t h, int shift) {
    int a = (int)((h >> shift) & 63ull);
    int b = (int)((h >> (shift + 6)) & 63ull);
    return (a - b) >> 1;
}

static inline float ClampF01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static inline void RgbToHsvF(float r, float g, float b, float &h, float &s, float &v) {
    v = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const float mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    const float d = v - mn;
    if (d <= 0.0f) {
        h = 0.0f;
        s = 0.0f;
        return;
    }
    s = d / v;
    if (v == r)
        h = (g - b) / d;
    else if (v == g)
        h = (b - r) / d + 2.0f;
    else
        h = (r - g) / d + 4.0f;
    h *= (1.0f / 6.0f);
    if (h < 0.0f) h += 1.0f;
    else if (h >= 1.0f) h -= 1.0f;
}

static inline void HsvToRgbF(float h, float s, float v, float &r, float &g, float &b) {
    float hh = h * 6.0f;
    if (hh >= 6.0f) hh = 0.0f;
    int i = (int)hh;
    float f = hh - (float)i;
    float p = v * (1.0f - s);
    float q = v * (1.0f - f * s);
    float t = v * (1.0f - (1.0f - f) * s);
    switch (i) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break;
    }
}

// 单个像素的 AgX Base Rec.2020 映射。CPU 与 CUDA 内核保持相同的 float 运算顺序。
static inline void correctDcp(float &r,float &g,float &b,
                const float* table,int hues,int sats){
    // Linear Rec.2020 -> ProPhoto RGB, hue in turns.
    float a=.83518868f*r+.04882602f*g+.11598230f*b;
    float c=.05401351f*r+.92892942f*g+.01705908f*b;
    float d=fmaxf(0.f,-.00234574f*r+.03631857f*g+.96602617f*b);
    float h,s,v;
    RgbToHsvF(std::max(0.f,a),std::max(0.f,c),d,h,s,v);
    if(v<=0.f || s<1e-5f)return;
    float x=(h-floorf(h))*hues,y=fminf(1.f,s)*(sats-1);
    int x0=int(x)%hues,x1=(x0+1)%hues,y0=int(y);
    if(y0>=sats-1)y0=sats-2;
    float dx=x-floorf(x),dy=y-y0;
    float vals[3];
    for(int i=0;i<3;i++){
        int p=3*(x0*sats+y0)+i,q=3*(x1*sats+y0)+i;
        float left=table[p]+dy*(table[p+3]-table[p]);
        float right=table[q]+dy*(table[q+3]-table[q]);
        vals[i]=left+dx*(right-left);
    }
    h+=vals[0]/360.f;h-=floorf(h);
    s=fminf(1.f,fmaxf(0.f,s*vals[1]));
    v=fmaxf(0.f,v*vals[2]);
    HsvToRgbF(h,s,v,a,c,d);
    r=1.20065165f*a-.05751195f*c-.14313612f*d;
    g=-.06991487f*a+1.08060077f*c-.01068829f*d;
    b=.00554397f*a-.04076575f*c+1.03522291f*d;
}

static inline void AgxMapPixel(float r16, float g16, float b16, uint64_t h,
                               const float *yLut, const uint16_t *oetf,
                               int &rr, int &gg, int &bb) {
    const float inv = 1.0f / 65535.0f;
    const float r = (float)r16 * inv, g = (float)g16 * inv, b = (float)b16 * inv;

    float R=r, G=g, B=b; // already in linear Rec.2020
    // inset：记录 log 前的色相
    float ir = (float)kAgxInset[0][0] * R + (float)kAgxInset[0][1] * G +
               (float)kAgxInset[0][2] * B;
    float ig = (float)kAgxInset[1][0] * R + (float)kAgxInset[1][1] * G +
               (float)kAgxInset[1][2] * B;
    float ib = (float)kAgxInset[2][0] * R + (float)kAgxInset[2][1] * G +
               (float)kAgxInset[2][2] * B;
    float mn=std::min(ir,std::min(ig,ib));
    if(mn<0.f){
        float l=std::max(0.f,.2627f*r+.678f*g+.0593f*b);
        float k=l/(l-mn);
        ir=l+(ir-l)*k; ig=l+(ig-l)*k; ib=l+(ib-l)*k;
    }
    float hPre,sPre,vPre;
    RgbToHsvF(ir,ig,ib,hPre,sPre,vPre);
    auto index=[](float x){
        return int(std::clamp(std::min(x,1.f)*65535.f+std::max(0.f,x-1.f)*1024.f,0.f,69631.f)+.5f);
    };
    int i0=index(ir),i1=index(ig),i2=index(ib);
    const float y0 = yLut[i0], y1 = yLut[i1], y2 = yLut[i2];

    // 从曲线结果提取明度和彩度，沿用曲线前的色相
    float hPost, sPost, vPost;
    RgbToHsvF(y0, y1, y2, hPost, sPost, vPost);
    // Keep the scene hue. Taper the chroma lift toward saturated colors
    // and specular white so the weakest channel cannot be driven to zero.
    sPost += 1.55f * vPost * (1.f - vPost) * sPost * (1.f - sPost);
    float hMix = hPre;

    float fr, fg, fb;
    HsvToRgbF(hMix, sPost, vPost, fr, fg, fb);

    // outset -> Rec.2020 -> 线性 sRGB
    float qr = (float)kAgxOutset[0][0] * fr + (float)kAgxOutset[0][1] * fg +
               (float)kAgxOutset[0][2] * fb;
    float qg = (float)kAgxOutset[1][0] * fr + (float)kAgxOutset[1][1] * fg +
               (float)kAgxOutset[1][2] * fb;
    float qb = (float)kAgxOutset[2][0] * fr + (float)kAgxOutset[2][1] * fg +
               (float)kAgxOutset[2][2] * fb;
    float sr = (float)kRec2020ToSrgb[0][0] * qr + (float)kRec2020ToSrgb[0][1] * qg +
               (float)kRec2020ToSrgb[0][2] * qb;
    float sg = (float)kRec2020ToSrgb[1][0] * qr + (float)kRec2020ToSrgb[1][1] * qg +
               (float)kRec2020ToSrgb[1][2] * qb;
    float sb = (float)kRec2020ToSrgb[2][0] * qr + (float)kRec2020ToSrgb[2][1] * qg +
               (float)kRec2020ToSrgb[2][2] * qb;

    // Fit out-of-gamut RGB along the constant-luminance line to neutral.
    float lo = fminf(sr, fminf(sg, sb)), hi = fmaxf(sr, fmaxf(sg, sb));
    float luma = fminf(1.f, fmaxf(0.f, 0.2126f*sr + 0.7152f*sg + 0.0722f*sb));
    // Smoothly compress the last 35% of the distance to the lower
    // gamut boundary. Keep neutral and moderately saturated pixels intact.
    if (lo < 0.35f*luma || hi > 1.f) {
        float scale = 1.f;
        if (lo < 0.35f*luma) {
            float excess = 0.35f*luma - lo;
            float compressed = 0.65f*luma + 0.35f*luma * (excess / (0.35f*luma + excess));
            scale = compressed / (luma - lo);
        }
        if (hi > 1.f) scale = fminf(scale, (1.f - luma) / (hi - luma));
        sr = luma + scale * (sr - luma);
        sg = luma + scale * (sg - luma);
        sb = luma + scale * (sb - luma);
    }
    int o0 = (int)(ClampF01(sr) * 65535.0f + 0.5f);
    int o1 = (int)(ClampF01(sg) * 65535.0f + 0.5f);
    int o2 = (int)(ClampF01(sb) * 65535.0f + 0.5f);
    rr = ((int)oetf[o0] + TriDither(h, 0)) >> 6;
    gg = ((int)oetf[o1] + TriDither(h, 12)) >> 6;
    bb = ((int)oetf[o2] + TriDither(h, 24)) >> 6;
    rr = ClampI(rr, 0, 255);
    gg = ClampI(gg, 0, 255);
    bb = ClampI(bb, 0, 255);
}

static inline void MapDisplayPixel(int r, int g, int b, uint64_t h, bool agx,
                                   const uint16_t *lut, const float *yLut,
                                   const uint16_t *oetf, int &rr, int &gg, int &bb) {
    if (agx) {
        AgxMapPixel(r, g, b, h, yLut, oetf, rr, gg, bb);
        return;
    }
    rr = (int)(lut[r] + TriDither(h, 0)) >> 6;
    gg = (int)(lut[g] + TriDither(h, 12)) >> 6;
    bb = (int)(lut[b] + TriDither(h, 24)) >> 6;
    rr = ClampI(rr, 0, 255);
    gg = ClampI(gg, 0, 255);
    bb = ClampI(bb, 0, 255);
}

// RAWLENS_AGX_DEBUG=1：校验 AgX 前的线性数据没有管线引入的通道截断。
// 打印每通道满量程计数、inset 后的最大值，以及增益后是否越过 AgX 场景白。
static void DebugAgxScene(const ushort (*src)[4], int w, int h, int colors,
                          float gain, int p50bin, const uint32_t hist[256],
                          uint64_t count) {
    if (!std::getenv("RAWLENS_AGX_DEBUG")) return;
    const int SW = (w + 3) / 4, SH = (h + 3) / 4;
    uint64_t ch[3][256] = {};
    uint64_t atWhite[3] = {0, 0, 0};
    uint64_t overInset[3] = {0, 0, 0};
    uint64_t overAgx = 0;
    unsigned int maxIn[3] = {0, 0, 0};
    double insetMax[3] = {0.0, 0.0, 0.0};
    const float inv = 1.0f / 65535.0f;
    const double agxWhite = 0.18 * std::exp2(6.5);   // 16.292，xn=1
    const float sceneScale = gain * (float)std::exp2(0.7);
    uint64_t samples = 0;
    for (int sy = 0; sy < SH; ++sy) {
        const ushort (*row)[4] = src + (size_t)sy * 4 * w;
        for (int sx = 0; sx < SW; ++sx) {
            const ushort *p = row[sx * 4];
            int r, g, b;
            if (colors == 1) {
                r = g = b = p[0];
            } else {
                r = p[0];
                g = p[1];
                b = p[2];
            }
            const int in[3] = {r, g, b};
            for (int c = 0; c < 3; ++c) {
                if ((unsigned int)in[c] > maxIn[c]) maxIn[c] = (unsigned int)in[c];
                if (in[c] >= 65535) ++atWhite[c];
                ++ch[c][in[c] >> 8];
            }
            const float fr = (float)r * inv, fg = (float)g * inv, fb = (float)b * inv;
            float R=fr, G=fg, B=fb;
            const float inset[3] = {
                (float)kAgxInset[0][0] * R + (float)kAgxInset[0][1] * G +
                    (float)kAgxInset[0][2] * B,
                (float)kAgxInset[1][0] * R + (float)kAgxInset[1][1] * G +
                    (float)kAgxInset[1][2] * B,
                (float)kAgxInset[2][0] * R + (float)kAgxInset[2][1] * G +
                    (float)kAgxInset[2][2] * B};
            bool over = false;
            for (int c = 0; c < 3; ++c) {
                if (inset[c] > 1.0f) ++overInset[c];
                if ((double)inset[c] > insetMax[c]) insetMax[c] = (double)inset[c];
                if ((double)inset[c] * sceneScale > agxWhite) over = true;
            }
            if (over) ++overAgx;
            ++samples;
        }
    }
    auto pct = [&](int c, double f) {
        if (!samples) return 0;
        const uint64_t goal = (uint64_t)((double)samples * f);
        uint64_t acc = 0;
        for (int i = 0; i < 256; ++i) {
            acc += ch[c][i];
            if (acc >= goal) return i;
        }
        return 255;
    };
    auto frac = [&](uint64_t v) {
        return samples ? 100.0 * (double)v / (double)samples : 0.0;
    };
    auto scenePct = [&](double f) {
        const uint64_t goal = (uint64_t)((double)count * f);
        uint64_t acc = 0;
        for (int i = 0; i < 256; ++i) {
            acc += hist[i];
            if (acc >= goal) return (i + 0.5) / 256.0;
        }
        return 1.0;
    };
    double mean = 0.0;
    for (int i = 0; i < 256; ++i)
        mean += (double)hist[i] * ((i + 0.5) / 256.0);
    mean = count ? mean / (double)count : 0.0;
    std::fprintf(stderr,
                 "[AGX] %dx%d samples=%llu p50bin=%d gain=%.4f sceneScale=%.4f\n",
                 w, h, (unsigned long long)samples, p50bin, (double)gain,
                 (double)sceneScale);
    std::fprintf(stderr,
                 "[AGX] scene luma mean=%.4f p25=%.4f p50=%.4f p75=%.4f "
                 "p90=%.4f p95=%.4f p99=%.4f p99.5=%.4f p99.9=%.4f\n",
                 mean, scenePct(0.25), scenePct(0.50), scenePct(0.75),
                 scenePct(0.90), scenePct(0.95), scenePct(0.99),
                 scenePct(0.995), scenePct(0.999));
    for (int c = 0; c < 3; ++c) {
        std::fprintf(stderr,
                     "[AGX] in.%c max=%u atWhite=%llu (%.4f%%) p50=%d p99=%d\n",
                     "RGB"[c], maxIn[c], (unsigned long long)atWhite[c],
                     frac(atWhite[c]), pct(c, 0.50), pct(c, 0.99));
    }
    std::fprintf(stderr,
                 "[AGX] inset max=%.6f/%.6f/%.6f >1.0=%llu/%llu/%llu\n",
                 insetMax[0], insetMax[1], insetMax[2],
                 (unsigned long long)overInset[0],
                 (unsigned long long)overInset[1],
                 (unsigned long long)overInset[2]);
    std::fprintf(stderr,
                 "[AGX] scene max(cm)=%.3f/%.3f/%.3f AgXwhite=%.3f overWhite=%llu\n",
                 insetMax[0] * sceneScale, insetMax[1] * sceneScale,
                 insetMax[2] * sceneScale, agxWhite,
                 (unsigned long long)overAgx);
}

// 色度净化：只处理 Cb/Cr，亮度 Y 逐像素保留。
// 在半分辨率、近似感知（sqrt）空间做亮度引导双边滤波，专门压掉高感下成片的
// 彩色脏点/色度噪声；亮度纹理（羽毛、文字、织物）不会被磨平。
struct ChromaGuide {
    int hw=0,hh=0;
    std::vector<float> Cb,Cr;
    template<class Transform>
    void prepare(const ushort (*src)[4],int w,int h,int colors,float iso,Transform transform) {
    if (colors < 3 || iso < 800.0f || w < 16 || h < 16) return;
    const bool strong = iso > 3200.0f;
    const int R = strong ? 6 : 4;
    const float ss = strong ? 3.2f : 2.4f;
    const float sy = strong ? 8.0f : 6.0f;
    const float sc = strong ? 14.0f : 10.0f;
    hw = (w + 1) / 2; hh = (h + 1) / 2;
    const size_t HN = (size_t)hw * hh;
    std::vector<float> Y(HN), tCb(HN), tCr(HN);
    Cb.resize(HN); Cr.resize(HN);

    const float inv65535 = 1.0f / 65535.0f;

#pragma omp parallel for schedule(static)
    for (int hy = 0; hy < hh; ++hy) {
        const int y0 = hy * 2, y1 = std::min(y0 + 2, h);
        for (int hx = 0; hx < hw; ++hx) {
            const int x0 = hx * 2, x1 = std::min(x0 + 2, w);
            double sr = 0, sg = 0, sb = 0;
            int n = 0;
            for (int y = y0; y < y1; ++y) {
                const ushort (*row)[4] = src + (size_t)y * w;
                for (int x = x0; x < x1; ++x, ++n) {
                    float r=row[x][0],g=row[x][1],b=row[x][2];
                    transform(r,g,b);
                    sr+=r;sg+=g;sb+=b;
                }
            }
            if (!n) continue;
            // sqrt 近似 gamma 2.0，让噪声幅度接近人眼感知尺度。
            const float rr = std::sqrt(std::max(0.f,float(sr / n)*inv65535)) * 255.0f;
            const float gg = std::sqrt(std::max(0.f,float(sg / n)*inv65535)) * 255.0f;
            const float bb = std::sqrt(std::max(0.f,float(sb / n)*inv65535)) * 255.0f;
            const size_t i = (size_t)hy * hw + hx;
            Y[i] = 0.299f * rr + 0.587f * gg + 0.114f * bb;
            Cb[i] = -0.168736f * rr - 0.331264f * gg + 0.5f * bb + 128.0f;
            Cr[i] = 0.5f * rr - 0.418688f * gg - 0.081312f * bb + 128.0f;
        }
    }

    std::vector<float> spW((size_t)(2 * R + 1));
    for (int d = -R; d <= R; ++d)
        spW[(size_t)(d + R)] = std::exp(-(float)(d * d) / (2.0f * ss * ss));
    const float inv2y = 1.0f / (2.0f * sy * sy);
    const float inv2c = 1.0f / (2.0f * sc * sc);

#pragma omp parallel for schedule(static)
    for (int y = 0; y < hh; ++y) {
        for (int x = 0; x < hw; ++x) {
            const size_t i = (size_t)y * hw + x;
            float sw = 0, sb = 0, sr = 0;
            const int x0 = std::max(0, x - R), x1 = std::min(hw - 1, x + R);
            for (int xx = x0; xx <= x1; ++xx) {
                const size_t j = (size_t)y * hw + xx;
                const float dy = Y[j] - Y[i];
                const float db = Cb[j] - Cb[i];
                const float dr = Cr[j] - Cr[i];
                const float wgt = spW[(size_t)(xx - x + R)] *
                                  std::exp(-(dy * dy * inv2y +
                                             (db * db + dr * dr) * inv2c));
                sw += wgt;
                sb += wgt * Cb[j];
                sr += wgt * Cr[j];
            }
            tCb[i] = sb / sw;
            tCr[i] = sr / sw;
        }
    }

#pragma omp parallel for schedule(static)
    for (int y = 0; y < hh; ++y) {
        const int y0 = std::max(0, y - R), y1 = std::min(hh - 1, y + R);
        for (int x = 0; x < hw; ++x) {
            const size_t i = (size_t)y * hw + x;
            float sw = 0, sb = 0, sr = 0;
            for (int yy = y0; yy <= y1; ++yy) {
                const size_t j = (size_t)yy * hw + x;
                const float dy = Y[j] - Y[i];
                const float db = tCb[j] - tCb[i];
                const float dr = tCr[j] - tCr[i];
                const float wgt = spW[(size_t)(yy - y + R)] *
                                  std::exp(-(dy * dy * inv2y +
                                             (db * db + dr * dr) * inv2c));
                sw += wgt;
                sb += wgt * tCb[j];
                sr += wgt * tCr[j];
            }
            Cb[i] = sb / sw;
            Cr[i] = sr / sw;
        }
    }
    }
    void apply(int x,int y,float &red,float &green,float &blue) const {
        if(Cb.empty() || std::min({red,green,blue})<0.f || std::max({red,green,blue})>65535.f)return;
        constexpr float inv65535=1.f/65535.f;
        float fy = ((float)y - 0.5f) * 0.5f;
        int hy0 = (int)std::floor(fy);
        float ay = fy - (float)hy0;
        if (hy0 < 0) { hy0 = 0; ay = 0.0f; }
        if (hy0 > hh - 1) { hy0 = hh - 1; ay = 0.0f; }
        const int hy1 = std::min(hy0 + 1, hh - 1);
            float fx = ((float)x - 0.5f) * 0.5f;
            int hx0 = (int)std::floor(fx);
            float ax = fx - (float)hx0;
            if (hx0 < 0) { hx0 = 0; ax = 0.0f; }
            if (hx0 > hw - 1) { hx0 = hw - 1; ax = 0.0f; }
            const int hx1 = std::min(hx0 + 1, hw - 1);
            const size_t i00 = (size_t)hy0 * hw + hx0;
            const size_t i10 = (size_t)hy0 * hw + hx1;
            const size_t i01 = (size_t)hy1 * hw + hx0;
            const size_t i11 = (size_t)hy1 * hw + hx1;
            const float cbTop = Cb[i00] + (Cb[i10] - Cb[i00]) * ax;
            const float cbBot = Cb[i01] + (Cb[i11] - Cb[i01]) * ax;
            const float crTop = Cr[i00] + (Cr[i10] - Cr[i00]) * ax;
            const float crBot = Cr[i01] + (Cr[i11] - Cr[i01]) * ax;
            const float cb = cbTop + (cbBot - cbTop) * ay;
            const float cr = crTop + (crBot - crTop) * ay;

            const float rr = std::sqrt(red * inv65535) * 255.0f;
            const float gg = std::sqrt(green * inv65535) * 255.0f;
            const float bb = std::sqrt(blue * inv65535) * 255.0f;
            const float yy = 0.299f * rr + 0.587f * gg + 0.114f * bb;
            const float r = yy + 1.402f * (cr - 128.0f);
            const float g = yy - 0.344136f * (cb - 128.0f) - 0.714136f * (cr - 128.0f);
            const float b = yy + 1.772f * (cb - 128.0f);
            red=r*std::abs(r)*(65535.f/65025.f);
            green=g*std::abs(g)*(65535.f/65025.f);
            blue=b*std::abs(b)*(65535.f/65025.f);
    }
};

static bool BuildDisplayDirect(LibRaw &raw, int sharpenAmount, int tone, int locked,const profile::Correction &map,
                               std::shared_ptr<ImageData> &img, std::wstring &err) {
    const auto &S = raw.imgdata.sizes;
    ushort(*src)[4] = raw.imgdata.image;
    int sw = (int)S.width;
    int sh = (int)S.height;
    if (!src || sw <= 0 || sh <= 0) {
        err = L"解码输出为空";
        return false;
    }
    int colors = raw.imgdata.idata.colors;
    if (colors < 1) colors = 3;
    int flip = S.flip & 7;
    int ow = (flip & 4) ? sh : sw;
    int oh = (flip & 4) ? sw : sh;
    try {
        img->bgra.resize((size_t)ow * oh * 4);
    } catch (...) {
        err = L"内存不足，无法分配全尺寸图像";
        return false;
    }
    img->w = ow;
    img->h = oh;

    // LibRaw emits camera samples for the 3-channel AgX path. Fuse the
    // matrix into metering and display without a full-frame float buffer.
    float m[3][3]={{1,0,0},{0,1,0},{0,0,1}};
    if(raw.imgdata.params.output_color==0 && tone==1 && colors==3){
        constexpr float wide[3][3]={{.627452f,.329249f,.043299f},{.069109f,.919531f,.011360f},{.016398f,.088030f,.895572f}};
        auto &cam=raw.imgdata.color.rgb_cam;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)
            m[i][j]=wide[i][0]*cam[0][j]+wide[i][1]*cam[1][j]+wide[i][2]*cam[2][j];
    }
    auto transform=[&](float &r,float &g,float &b){
        float in[3]={r,g,b};
        auto channel=[&](int i){return m[i][0]*in[0]+m[i][1]*in[1]+m[i][2]*in[2];};
        r=channel(0);g=channel(1);b=channel(2);
    };
    ChromaGuide guide;
    guide.prepare(src,sw,sh,colors,raw.imgdata.other.iso_speed,transform);
    auto scene=[&](int x,int y,float &r,float &g,float &b){
        transform(r,g,b);
        guide.apply(x,y,r,g,b);
        if(!map.table.empty()&&colors==3)correctDcp(r,g,b,map.table.data(),map.hues,map.sats);
    };

    // 显示映射：LibRaw 的 scale_colors 已扣黑电平，并把传感器满量程归一到
    // 65535（白点不是场景白）。tone=0 为 RawLens 场景曲线，tone=1 为 AgX。
    // AgX 前不做白点裁切，而是先测场景线性中灰，把曝光增益折进 yLut：
    // 中灰目标 0.10（另加 0.7 EV），满量程仍落在 AgX 的 log 域内走原生 rolloff。
    std::vector<uint16_t> lut;
    BuildDisplayLut(lut);
    const bool agx = (tone == 1);
    std::vector<float> agxYStorage;
    const float *agxY = nullptr;
    const uint16_t *agxOetf = nullptr;
    if (agx) {
        uint32_t sceneHist[256] = {};
        uint64_t sceneCount = 0;
        int p50bin = -1;
        for(int y=0;y<sh;y+=4)for(int x=0;x<sw;x+=4){
            auto p=src[size_t(y)*sw+x];
            float r=p[0],g=colors==1?r:p[1],b=colors==1?r:p[2];
            scene(x,y,r,g,b);
            int lum=ClampI(int(.2627f*r+.678f*g+.0593f*b+.5f),0,65535);
            ++sceneHist[lum>>8]; ++sceneCount;
        }
        const float gain = locked ? locked / 1024.f : SceneGainFromHistogram(sceneHist, sceneCount, &p50bin);
        BuildAgxYLut(gain, agxYStorage);
        agxY = agxYStorage.data();
        agxOetf = GetAgxOetf().data();
        img->sceneGain = gain;
        img->sceneP50Bin = p50bin;
        if(raw.imgdata.params.output_color!=0) DebugAgxScene(src, sw, sh, colors, gain, p50bin, sceneHist, sceneCount);
    }

    const int nthreads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<uint32_t>> local((size_t)nthreads, std::vector<uint32_t>(1024, 0));
    uint8_t *dst = img->bgra.data();

    if (flip == 0) {
#pragma omp parallel num_threads(nthreads)
        {
            int tid = omp_get_thread_num();
            uint32_t *hr = local[tid].data();
            uint32_t *hg = hr + 256;
            uint32_t *hb = hg + 256;
            uint32_t *hl = hb + 256;
#pragma omp for schedule(static)
            for (int y = 0; y < sh; ++y) {
                const ushort (*s)[4] = src + (size_t)y * sw;
                uint8_t *d = dst + (size_t)y * sw * 4;
                for (int x = 0; x < sw; ++x, ++s, d += 4) {
                    int r, g, b;
                    if (colors == 1) {
                        r = g = b = s[0][0];
                    } else {
                        r = s[0][0];
                        g = s[0][1];
                        b = s[0][2];
                    }
                    uint64_t h = DitherHash(x, y);
                    int rr, gg, bb;
                    if(agx){
                        float fr=r,fg=g,fb=b;
                        scene(x,y,fr,fg,fb);
                        AgxMapPixel(fr,fg,fb,h,agxY,agxOetf,rr,gg,bb);
                    }else {
                        float fr=r,fg=g,fb=b;
                        guide.apply(x,y,fr,fg,fb);
                        MapDisplayPixel(ClampI(int(fr+.5f),0,65535),ClampI(int(fg+.5f),0,65535),
                                        ClampI(int(fb+.5f),0,65535),h,false,lut.data(),agxY,agxOetf,rr,gg,bb);
                    }
                    d[0] = (uint8_t)bb;
                    d[1] = (uint8_t)gg;
                    d[2] = (uint8_t)rr;
                    d[3] = 255;
                    ++hr[rr];
                    ++hg[gg];
                    ++hb[bb];
                    ++hl[(rr * 77 + gg * 150 + bb * 29) >> 8];
                }
            }
        }
    } else {
#pragma omp parallel num_threads(nthreads)
        {
            int tid = omp_get_thread_num();
            uint32_t *hr = local[tid].data();
            uint32_t *hg = hr + 256;
            uint32_t *hb = hg + 256;
            uint32_t *hl = hb + 256;
#pragma omp for schedule(static)
            for (int oy = 0; oy < oh; ++oy) {
                uint8_t *d = dst + (size_t)oy * ow * 4;
                for (int ox = 0; ox < ow; ++ox, d += 4) {
                    int sr = oy, sc = ox;
                    if (flip & 4) std::swap(sr, sc);
                    if (flip & 2) sr = sh - 1 - sr;
                    if (flip & 1) sc = sw - 1 - sc;
                    if (sr < 0 || sr >= sh || sc < 0 || sc >= sw) continue;
                    const ushort *p = src[(size_t)sr * sw + sc];
                    int r, g, b;
                    if (colors == 1) {
                        r = g = b = p[0];
                    } else {
                        r = p[0];
                        g = p[1];
                        b = p[2];
                    }
                    uint64_t h = DitherHash(ox, oy);
                    int rr, gg, bb;
                    if(agx){
                        float fr=r,fg=g,fb=b;
                        scene(sc,sr,fr,fg,fb);
                        AgxMapPixel(fr,fg,fb,h,agxY,agxOetf,rr,gg,bb);
                    }else {
                        float fr=r,fg=g,fb=b;
                        guide.apply(sc,sr,fr,fg,fb);
                        MapDisplayPixel(ClampI(int(fr+.5f),0,65535),ClampI(int(fg+.5f),0,65535),
                                        ClampI(int(fb+.5f),0,65535),h,false,lut.data(),agxY,agxOetf,rr,gg,bb);
                    }
                    d[0] = (uint8_t)bb;
                    d[1] = (uint8_t)gg;
                    d[2] = (uint8_t)rr;
                    d[3] = 255;
                    ++hr[rr];
                    ++hg[gg];
                    ++hb[bb];
                    ++hl[(rr * 77 + gg * 150 + bb * 29) >> 8];
                }
            }
        }
    }
    ReduceBgraHistogram(local, nthreads, *img);
    if (sharpenAmount > 0) SharpenBgra(img->bgra, img->w, img->h, sharpenAmount,SharpenThreshold(raw.imgdata.other.iso_speed));
    return true;
}

// 亮度通道 3x3 高通锐化：阈值以下不处理，避免把平坦区噪声一起放大。
void SharpenBgra(std::vector<uint8_t> &bgra, int w, int h, int amountPct,int threshold) {
    if (amountPct <= 0 || w < 3 || h < 3) return;
    if (bgra.size() < (size_t)w * h * 4) return;
    std::vector<uint8_t> y((size_t)w * h);
    const int nthreads = std::max(1, omp_get_max_threads());
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int row = 0; row < h; ++row) {
        const uint8_t *p = bgra.data() + (size_t)row * w * 4;
        uint8_t *dy = y.data() + (size_t)row * w;
        for (int x = 0; x < w; ++x, p += 4)
            dy[x] = (uint8_t)((p[2] * 77 + p[1] * 150 + p[0] * 29) >> 8);
    }
    const int amt = amountPct;
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int row = 1; row < h - 1; ++row) {
        const uint8_t *yc = y.data() + (size_t)row * w;
        const uint8_t *yu = yc - w;
        const uint8_t *yd = yc + w;
        uint8_t *p = bgra.data() + ((size_t)row * w + 1) * 4;
        for (int x = 1; x < w - 1; ++x, p += 4) {
            int hp = 4 * yc[x] - yu[x] - yd[x] - yc[x - 1] - yc[x + 1];
            const int th=std::max(3,threshold-std::abs(yc[x-1]-yc[x+1])-std::abs(yu[x]-yd[x]));
            if (hp > th) hp -= th;
            else if (hp < -th) hp += th;
            else continue;
            int d = (hp * amt + (hp > 0 ? 200 : -200)) / 400;
            if (!d) continue;
            p[0] = (uint8_t)ClampI((int)p[0] + d, 0, 255);
            p[1] = (uint8_t)ClampI((int)p[1] + d, 0, 255);
            p[2] = (uint8_t)ClampI((int)p[2] + d, 0, 255);
        }
    }
}

// 面积平均缩小代理：适应窗口时避免双线性跳采样造成的噪点和摩尔纹。
bool BuildFitPreview(ImageData &img, int maxDim) {
    if (img.previewReady) return img.previewW > 0;
    if (img.w <= 0 || img.h <= 0 || maxDim <= 0) return false;
    if (img.bgra.size() < (size_t)img.w * img.h * 4) return false;
    int longSide = std::max(img.w, img.h);
    if (longSide <= maxDim) {
        img.previewReady = true; // 原图已经足够小，直接用全尺寸
        img.previewW = img.previewH = 0;
        return false;
    }
    double s = (double)maxDim / (double)longSide;
    int dw = std::max(1, (int)std::lround(img.w * s));
    int dh = std::max(1, (int)std::lround(img.h * s));
    try {
        img.preview.resize((size_t)dw * dh * 4);
    } catch (...) {
        return false;
    }
    const int nthreads = std::max(1, omp_get_max_threads());
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int y = 0; y < dh; ++y) {
        int sy0 = (int)((long long)y * img.h / dh);
        int sy1 = std::max(sy0 + 1, (int)((long long)(y + 1) * img.h / dh));
        if (sy1 > img.h) sy1 = img.h;
        for (int x = 0; x < dw; ++x) {
            int sx0 = (int)((long long)x * img.w / dw);
            int sx1 = std::max(sx0 + 1, (int)((long long)(x + 1) * img.w / dw));
            if (sx1 > img.w) sx1 = img.w;
            uint64_t sb = 0, sg = 0, sr = 0, n = 0;
            for (int sy = sy0; sy < sy1; ++sy) {
                const uint8_t *row = img.bgra.data() + ((size_t)sy * img.w + sx0) * 4;
                for (int sx = sx0; sx < sx1; ++sx, row += 4) {
                    sb += row[0];
                    sg += row[1];
                    sr += row[2];
                    ++n;
                }
            }
            uint8_t *d = img.preview.data() + ((size_t)y * dw + x) * 4;
            d[0] = (uint8_t)(sb / n);
            d[1] = (uint8_t)(sg / n);
            d[2] = (uint8_t)(sr / n);
            d[3] = 255;
        }
    }
    img.previewW = dw;
    img.previewH = dh;
    img.previewReady = true;
    return true;
}

static bool BuildCfaView(LibRaw &raw, const std::wstring &path, const DecodeOptions &opt,
                         std::shared_ptr<ImageData> &out, std::wstring &err) {
    (void)opt;
    const auto &S = raw.imgdata.sizes;
    const auto &C = raw.imgdata.color;
    ushort *r16 = raw.imgdata.rawdata.raw_image;
    if (!r16) {
        auto *c4 = raw.imgdata.rawdata.color4_image;
        if (c4) {
            err = L"四色 CFA 传感器暂不支持“关闭去马赛克”视图";
            return false;
        }
        err = L"无法获取 RAW 传感器数据";
        return false;
    }
    int sw = (int)S.width;
    int sh = (int)S.height;
    int x0 = (int)S.left_margin;
    int y0 = (int)S.top_margin;
    if (sw <= 0 || sh <= 0) { err = L"RAW 尺寸无效"; return false; }
    if (x0 + sw > (int)S.raw_width) sw = (int)S.raw_width - x0;
    if (y0 + sh > (int)S.raw_height) sh = (int)S.raw_height - y0;
    if (sw <= 0 || sh <= 0) { err = L"RAW 裁切无效"; return false; }
    size_t stride = S.raw_pitch ? (S.raw_pitch / 2) : (size_t)S.raw_width;
    if (stride < (size_t)S.raw_width) stride = S.raw_width;

    uint16_t maxv = (uint16_t)C.maximum;
    if (!maxv) maxv = 65535;
    uint8_t lut[65536];
    double scale = maxv > 1 ? 255.0 / (double)maxv : 1.0;
    for (int i = 0; i < 65536; ++i) {
        double v = (double)i * scale;
        v = std::pow(v / 255.0, 1.0 / 2.2) * 255.0;
        lut[i] = (uint8_t)ClampI((int)(v + 0.5), 0, 255);
    }

    auto img = std::make_shared<ImageData>();
    img->w = sw;
    img->h = sh;
    img->cfa = true;
    img->quality = 0;
    try {
        img->bgra.resize((size_t)sw * sh * 4);
    } catch (...) {
        err = L"内存不足，无法分配 CFA 视图";
        return false;
    }

    int baseBlack = (int)C.black;
#pragma omp parallel for schedule(static)
    for (int y = 0; y < sh; ++y) {
        const ushort *srow = r16 + (size_t)(y + y0) * stride + x0;
        uint8_t *drow = img->bgra.data() + (size_t)y * sw * 4;
        for (int x = 0; x < sw; ++x) {
            int color = raw.COLOR(y, x);
            int black = baseBlack;
            if (color >= 0 && color < 4) black += (int)C.cblack[color];
            if (C.cblack[4] && C.cblack[5] &&
                uint64_t(C.cblack[4])*C.cblack[5] <= LIBRAW_CBLACK_SIZE-6)
                black += C.cblack[6 + (y % C.cblack[4])*C.cblack[5] + x % C.cblack[5]];
            int v = (int)srow[x] - black;
            if (v < 0) v = 0;
            if (v > maxv) v = maxv;
            uint8_t g = lut[v];
            drow[x * 4 + 0] = g;
            drow[x * 4 + 1] = g;
            drow[x * 4 + 2] = g;
            drow[x * 4 + 3] = 255;
        }
    }
    ApplyFlipBGRA(img->bgra, img->w, img->h, raw.imgdata.sizes.flip);
    BuildHistogram(img->bgra.data(), img->w, img->h, *img);
    ExtractExif(raw, path, img->exif);
    img->exif.width = img->w;
    img->exif.height = img->h;
    for (auto &row : img->exif.rows) {
        if (row.first == L"输出尺寸") {
            wchar_t buf[128];
            swprintf(buf, 128, L"%d × %d  (%.1f MP)", img->w, img->h,
                     (double)img->w * (double)img->h / 1e6);
            row.second = buf;
            break;
        }
    }
    out = std::move(img);
    return true;
}

// 去马赛克之前的 CFA 结构滤波（CPU 回退路径，与 CUDA k_cfa 算法一致）。
// 每个位点用上下左右 4 个同色邻点（间隔 2 的 Bayer 同色网格）做加权平均：
// 差值在噪声带内时近似等权平均，明显超出噪声时权重衰减并用 5 点散布门控
// 关闭混合。只改解码输入，不做显示层降噪；为保持结果确定，源数据先拷贝，
// 滤波从拷贝读、写回原缓冲，避免同色邻点被并发改写。
static void ApplyCfaFilter(LibRaw &raw) {
    const auto &S = raw.imgdata.sizes;
    const uint32_t filters = raw.imgdata.idata.filters;
    ushort *rawbuf = raw.imgdata.rawdata.raw_image;
    // filters<=9 表示 X-Trans 等非 Bayer CFA（LibRaw 用 9 标记），
    // 间隔 2 的同色邻点假设不成立，直接跳过。
    if (!rawbuf || filters <= 9u) return;
    if (raw.imgdata.rawdata.color4_image) return;
    const float iso = raw.imgdata.other.iso_speed;
    if (!(iso >= 400.0f)) return;
    int W = (int)S.width, H = (int)S.height;
    if (W < 32 || H < 32) return;
    const int left = (int)S.left_margin, top = (int)S.top_margin;
    if (left + W > (int)S.raw_width || top + H > (int)S.raw_height) return;
    size_t pitch2 = S.raw_pitch ? (S.raw_pitch / 2) : (size_t)S.raw_width;
    if (pitch2 < (size_t)S.raw_width) pitch2 = S.raw_width;

    float alpha = 0.80f;
    if (const char *e = std::getenv("RAWLENS_CFA_ALPHA")) {
        float v = (float)std::atof(e);
        if (v >= 0.0f && v <= 1.0f) alpha = v;
    }
    if (const char *e = std::getenv("RAWLENS_CFAG_ALPHA")) {
        float v = (float)std::atof(e);
        if (v >= 0.0f && v <= 1.0f) alpha = v;
    }
    if (alpha <= 0.001f) return;

    auto fc = [&](int y, int x) -> int {
        int shift = ((((y << 1) & 14) | (x & 1)) << 1);
        return (int)((filters >> shift) & 3u);
    };

    // ---- 按通道估计噪声 sigma ----
    // 同色横向 +2 邻点差 d~N(0,σ√2)，|d| 的 25% 分位是 0.4506σ，用 p25
    // 使估计对真实纹理偏保守。R/B 各自统计；G1/G2 合并。
    uint32_t hist[3][1024] = {};
    int ns[3] = {0, 0, 0};
    for (int y = 1; y < H - 2; y += 11) {
        const ushort *row = rawbuf + (size_t)(y + top) * pitch2 + left;
        int take = 0;
        for (int x = 2; x < W - 3; x += 2) {
            int c0 = fc(y, x);
            int c1 = fc(y, x + 2);
            if (c0 != c1) continue;
            if ((take++ & 3) != 0) continue;
            int ch = (c0 == 0) ? 0 : (c0 == 2 ? 2 : 1);
            int d = (int)row[x + 2] - (int)row[x];
            if (d < 0) d = -d;
            if (d > 1023) d = 1023;
            ++hist[ch][d];
            ++ns[ch];
        }
    }
    float sig[3] = {0.0f, 0.0f, 0.0f};
    for (int ch = 0; ch < 3; ++ch) {
        if (ns[ch] <= 2048) continue;
        uint32_t target = (uint32_t)(ns[ch] / 4), acc = 0;
        int d25 = 0;
        for (int i = 0; i < 1024; ++i) {
            acc += hist[ch][i];
            if (acc >= target) { d25 = i; break; }
        }
        float s = (float)d25 / 0.4506f;
        if (s >= 4.0f && s <= 900.0f) sig[ch] = s;
    }
    if (sig[1] < 8.0f) return;
    if (sig[0] <= 0.0f) sig[0] = sig[1];
    if (sig[2] <= 0.0f) sig[2] = sig[1];

    std::vector<ushort> src;
    try {
        src.resize((size_t)W * H);
    } catch (...) {
        return;
    }
    for (int y = 0; y < H; ++y) {
        const ushort *r = rawbuf + (size_t)(y + top) * pitch2 + left;
        std::memcpy(src.data() + (size_t)y * W, r, (size_t)W * 2);
    }

    const int nthreads = std::max(1, omp_get_max_threads());
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int y = 2; y < H - 2; ++y) {
        const ushort *s0 = src.data() + (size_t)(y - 2) * W;
        const ushort *s1 = src.data() + (size_t)y * W;
        const ushort *s2 = src.data() + (size_t)(y + 2) * W;
        ushort *drow = rawbuf + (size_t)(y + top) * pitch2 + left;
        for (int x = 2; x < W - 2; ++x) {
            int c = fc(y, x);
            const float sg = sig[c == 0 ? 0 : (c == 2 ? 2 : 1)];
            float v0 = (float)s1[x];
            if (v0 >= 65000.0f) continue;
            int hot = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const ushort *rr = s1 + (size_t)dy * W;
                for (int dx = -1; dx <= 1; ++dx)
                    if (dx | dy) hot += (rr[x + dx] >= 65000);
            }
            if (hot) continue;
            const ushort *qs[4] = {&s1[x - 2], &s1[x + 2], &s0[x], &s2[x]};
            if (qs[0][0] >= 65000 || qs[1][0] >= 65000 || qs[2][0] >= 65000 ||
                qs[3][0] >= 65000)
                continue;
            const float inv = 1.0f / (2.0f * sg * sg);
            float sw = 1.0f, sv = v0, mn = v0, mx = v0;
            for (int i = 0; i < 4; ++i) {
                float v = (float)qs[i][0];
                float d = v - v0;
                float w = std::exp(-d * d * inv);
                sw += w;
                sv += w * v;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            float ds = std::max((mx - mn) - 3.2f * sg, 0.0f);
            float gate = std::exp(-ds * ds / (2.0f * sg * sg));
            float outv = v0 + alpha * gate * (sv / sw - v0);
            int iv = (int)(outv + 0.5f);
            drow[x] = (ushort)(iv < 0 ? 0 : (iv > 65535 ? 65535 : iv));
        }
    }
}

static bool DecodeAttempt(bool allowResident,const std::wstring &path, const DecodeOptions &opt,
                   const std::atomic<int> *cancelGen, int myGen,
                   std::shared_ptr<ImageData> &out, std::wstring &err,
                   bool lowPriority) {
    err.clear();
    out.reset();
    FocusExtras extra;
    auto raw = std::make_unique<LibRaw>();
    if(path.size()>4 && !_wcsicmp(path.c_str()+path.size()-4,L".arw"))
        raw->set_makernotes_handler(FocusExtras::note,&extra);
    auto &P = raw->imgdata.params;
    P.output_bps = 16;
    P.output_color = opt.tone == 1 ? 8 : 1; // linear Rec.2020 before AgX
    P.use_camera_wb = 1;
    // With use_camera_wb=1 both LibRaw masks 1 and 3 prefer cmatrix.
    P.use_camera_matrix = opt.colorMode == 1 ? 1 : 0;
    // LibRaw 没有 RCD；CPU 回退时用同级别高质量 AAHD，而不是被 LibRaw
    // 静默降级为 AHD。实际生效的算法记录在 ImageData::quality。
    P.user_qual = (opt.quality == 13) ? 12 : opt.quality==14 ? 11 : opt.quality;
    P.no_auto_bright = 1;   // 白点由自定义百分位色调映射决定
    P.highlight = 2;        // 高光通道混合，保留高光色彩而不是硬裁切
    P.threshold = opt.noiseReduction ? (float)opt.nrThreshold : 0.0f;
    P.med_passes = 0;
    P.user_flip = -1;

    double t0 = NowMs();
    int r = raw->open_file(path.c_str());
    double t1 = NowMs();
    if (r != LIBRAW_SUCCESS) {
        err = std::wstring(path.size()>4 && !_wcsicmp(path.c_str()+path.size()-4,L".nef") ? L"无法打开 NEF，请检查文件是否完整或已下载到本机。详情 " : L"无法打开 RAW: ") + WidenUtf8(libraw_strerror(r));
        return false;
    }
    if (cancelGen && cancelGen->load() != myGen) { err = L"cancelled"; return false; }

    // Unknown bodies may have only an embedded transform. Restore LibRaw's
    // embedded selection before unpack snapshots the color and output state.
    auto &io = raw->get_internal_data_pointer()->internal_output_params;
    auto &color = raw->imgdata.color;
    if (!P.use_camera_matrix && io.raw_color && color.cmatrix[0][0] > 0.125f) {
        std::memcpy(color.rgb_cam, color.cmatrix, sizeof color.rgb_cam);
        io.raw_color = 0;
    }
    const bool dual = opt.colorMode == 1 && profile::dual(*raw);
    // Four plane workers. The foreground C-RAW decoder may also read independent subbands ahead.
    int priorThreads = omp_get_max_threads();
    if (path.size()>=4 && !_wcsicmp(path.c_str()+path.size()-4,L".cr3")) omp_set_num_threads(std::min(4, priorThreads));
    const char* backend=std::getenv("RAWLENS_CRX");
    bool crx=opt.cuda && (opt.crxGpu || (backend && !_stricmp(backend,"gpu"))) && path.size()>=4 && !_wcsicmp(path.c_str()+path.size()-4,L".cr3");
    bool direct=allowResident&&crx&&opt.demosaic&&!opt.noiseReduction&&
        (opt.quality==11||(PreferCuda()&&(opt.quality==3||opt.quality==13)));
    struct CrxGuard{~CrxGuard(){ReleaseCrxSensor();}} sensorGuard;
    // crop_masked_pixels needs the two optical-black side strips. Nonstandard
    // masks and unusual pitch take the materialized path.
    auto& sz=raw->imgdata.sizes;
    // CRX uses relative side offsets before unpack (e.g. 128 and -2).
    // Only accept masks whose eventual rectangles stay inside the side strips.
    if(sz.mask[0][3]>0){
        // Explicit rectangles, including the empty mask in EOS R5 files.
        for(const auto& m:sz.mask)
            if(m[2]>m[0]&&m[3]>m[1]&&m[3]>sz.left_margin&&m[1]<sz.left_margin+sz.width)direct=false;
    }else{
        if(sz.mask[1][1]<0||sz.mask[1][3]>0)direct=false;
        for(int k=2;k<8;k++)for(auto value:sz.mask[k])if(value)direct=false;
    }
    if(sz.left_margin+sz.width>sz.raw_width||sz.width==sz.raw_width||
       (sz.raw_pitch&&sz.raw_pitch!=2*sz.raw_width))direct=false;
    EnableCrx(allowResident&&crx,direct?raw.get():nullptr);
    try {rawlens_job::Scope scope(cancelGen,myGen,lowPriority);r = raw->unpack();}catch(...){EndCrx();omp_set_num_threads(priorThreads);throw;}
    EndCrx();
    omp_set_num_threads(priorThreads);
    if (cancelGen && cancelGen->load()!=myGen) {err=L"cancelled";return false;}
    double t2 = NowMs();
    // Unsupported or damaged Nikon streams can still contain a full size JPEG.
    // unpack() recycles metadata on failure, so open the container again.
    if((r==LIBRAW_FILE_UNSUPPORTED || r==LIBRAW_DATA_ERROR || r==LIBRAW_IO_ERROR) && path.size()>4 && !_wcsicmp(path.c_str()+path.size()-4,L".nef") && (!cancelGen || cancelGen->load()==myGen)){
        auto preview=std::make_unique<LibRaw>();
        if(!preview->open_file(path.c_str()) && !preview->unpack_thumb()){
            auto &t=preview->imgdata.thumbnail;
            int w=0,h=0;
            std::vector<uint32_t> pixels;
            if(t.tformat==LIBRAW_THUMBNAIL_JPEG && WicDecodeMemory(
                    (const uint8_t*)t.thumb,t.tlength,pixels,w,h,err)){
                ApplyFlipThumb(pixels,w,h,preview->imgdata.sizes.flip);
                auto frame=std::make_shared<ImageData>();
                ExtractExif(*preview,path,frame->exif);
                frame->exif.embeddedPreview=true;
                frame->w=frame->exif.width=w;frame->h=frame->exif.height=h;
                frame->bgra.resize(pixels.size()*4);
                memcpy(frame->bgra.data(),pixels.data(),frame->bgra.size());
                BuildHistogram(frame->bgra.data(),w,h,*frame);
                frame->totalMs=NowMs()-t0;
                if(cancelGen && cancelGen->load()!=myGen){err=L"cancelled";return false;}
                out=std::move(frame);
                return true;
            }
        }
    }
    if (r != LIBRAW_SUCCESS) {
        err = std::wstring(L"RAW 解包失败: ") + WidenUtf8(libraw_strerror(r));
        return false;
    }
    if (cancelGen && cancelGen->load() != myGen) { err = L"cancelled"; return false; }

    profile::Correction correction;
    bool external=false;
    if(opt.dcp && opt.tone==1 && opt.demosaic){
        try{external=profile::external(*raw,correction);}catch(...){external=false;}
        if(external){
            auto &snapshot=raw->imgdata.rawdata;
            memcpy(snapshot.color.rgb_cam,color.rgb_cam,sizeof color.rgb_cam);
            snapshot.ioparams.raw_color=0;
        }
    }
    auto img = std::make_shared<ImageData>();
    img->dualProfile = dual;
    img->externalDcp=external;
    img->openMs = t1 - t0;
    img->unpackMs = t2 - t1; img->crxGpu=CrxGpuUsed(); img->residentBayer=CrxSensor()!=nullptr;
    const int sharpenAmount = opt.sharpen ? opt.sharpenAmount : 0;

    if (!opt.demosaic) {
        double tc = NowMs();
        bool ok = BuildCfaView(*raw, path, opt, img, err);
        if (!ok) return false;
        img->convertMs = NowMs() - tc;
        img->processMs = 0;
        img->totalMs = NowMs() - t0;
        out = std::move(img);
        return true;
    }

    // GPU 路径：黑电平/白平衡/AHD 或 DHT 去马赛克/高光混合/色彩矩阵/色调映射全部在 CUDA 上完成。
    // 不支持的传感器、选项或任何 CUDA 错误都静默回退到 CPU。
    if (opt.cuda && (opt.quality == 3 || opt.quality == 11 || opt.quality == 14 || opt.quality == 13) &&
        !opt.noiseReduction) {
        double gpuProc = 0, gpuDisp = 0;
        std::wstring gpuErr;
        bool cudaOk=PreferCuda() && CudaDecodeRaw(*raw,opt,cancelGen,myGen,img,gpuErr,
                                                  gpuProc,gpuDisp,nullptr,lowPriority,&correction);
        if(CrxSensor()&&PreferCuda()&&!cudaOk){
            ReleaseCrxSensor();raw.reset();
            return DecodeAttempt(false,path,opt,cancelGen,myGen,out,err,lowPriority);
        }
        bool allowCompute=opt.quality==14 || opt.quality==11 || opt.quality==13 || (opt.xtrans && raw->imgdata.idata.filters==9);
        if(cudaOk || (allowCompute && ComputeDecodeRaw(*raw,opt,cancelGen,myGen,correction,img,gpuProc,gpuDisp))) {
            double tEnd = NowMs();
            // CudaDecodeRaw 会用自己的 ImageData 替换 img，这里补回解析/解包耗时。
            img->openMs = t1 - t0;
            img->unpackMs = t2 - t1; img->crxGpu=CrxGpuUsed(); img->residentBayer=CrxSensor()!=nullptr;
            ExtractExif(*raw, path, img->exif,extra);
            img->exif.width = img->w;
            img->exif.height = img->h;
            img->dualProfile = dual;
            img->externalDcp=external;
            img->cuda = cudaOk;
            if(cudaOk)img->quality = raw->imgdata.idata.filters == 9 ? 90 : opt.quality;
            img->processMs = gpuProc;
            img->convertMs = gpuDisp;
            img->totalMs = tEnd - t0;
            out = std::move(img);
            return true;
        }
        if (cancelGen && cancelGen->load() != myGen) {
            err = L"cancelled";
            return false;
        }
        if (std::getenv("RAWLENS_CUDA_DEBUG"))
            std::fprintf(stderr, "CUDA fallback: %s\n", NarrowUtf8(gpuErr).c_str());
        err.clear();
        img = std::make_shared<ImageData>();
        img->openMs = t1 - t0;
        img->unpackMs = t2 - t1; img->crxGpu=CrxGpuUsed(); img->residentBayer=CrxSensor()!=nullptr;
    }

    if(CrxSensor()){
        ReleaseCrxSensor();raw.reset();
        return DecodeAttempt(false,path,opt,cancelGen,myGen,out,err,lowPriority);
    }
    // CPU 路径：去马赛克前做与 CUDA k_cfa 一致的 CFA 结构滤波。
    // 用户显式开启 LibRaw 小波降噪（noiseReduction）时不叠加，避免双重平滑。
    if (!opt.noiseReduction) ApplyCfaFilter(*raw);
    if (cancelGen && cancelGen->load() != myGen) { err = L"cancelled"; return false; }

    img->dualProfile = dual;
    img->externalDcp=external;
    if(opt.tone==1 && raw->imgdata.idata.colors==3 && !io.raw_color)
        P.output_color=0;
    r = raw->dcraw_process();
    double t3 = NowMs();
    if (r != LIBRAW_SUCCESS) {
        err = std::wstring(L"RAW 去马赛克失败: ") + WidenUtf8(libraw_strerror(r));
        return false;
    }
    if (cancelGen && cancelGen->load() != myGen) { err = L"cancelled"; return false; }

    // 首选：直接在 16-bit 线性数据上做显示映射，省掉一次全图拷贝，
    // 并用百分位白点 + 柔性高光肩部避免溢出。
    if (BuildDisplayDirect(*raw, sharpenAmount, opt.tone, opt.lockedGain, correction, img, err)) {
        double t4 = NowMs();
        ExtractExif(*raw, path, img->exif,extra);
        img->exif.width = img->w;
        img->exif.height = img->h;
        img->quality = P.user_qual;
        img->processMs = t3 - t2;
        img->convertMs = t4 - t3;
        img->totalMs = NowMs() - t0;
        out = std::move(img);
        return true;
    }
    err.clear();

    // Never display a Rec.2020 memory image as untagged sRGB.
    if(opt.tone==1)return false;
    int memErr = 0;
    libraw_processed_image_t *mem = raw->dcraw_make_mem_image(&memErr);
    double t4 = NowMs();
    if (!mem) {
        err = L"无法生成输出图像";
        return false;
    }
    int w = (int)mem->width, h = (int)mem->height;
    int colors = mem->colors;
    int bits = mem->bits;
    if (w <= 0 || h <= 0 || colors < 3) {
        LibRaw::dcraw_clear_mem(mem);
        err = L"输出图像尺寸或通道异常";
        return false;
    }
    img->w = w;
    img->h = h;
    try {
        img->bgra.resize((size_t)w * h * 4);
    } catch (...) {
        LibRaw::dcraw_clear_mem(mem);
        err = L"内存不足，无法分配全尺寸图像";
        return false;
    }
    if (bits == 16) {
        const uint16_t *src = (const uint16_t *)mem->data;
#pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            const uint16_t *s = src + (size_t)y * w * colors;
            uint8_t *d = img->bgra.data() + (size_t)y * w * 4;
            for (int x = 0; x < w; ++x, s += colors, d += 4) {
                d[0] = (uint8_t)(s[2] >> 8);
                d[1] = (uint8_t)(s[1] >> 8);
                d[2] = (uint8_t)(s[0] >> 8);
                d[3] = 255;
            }
        }
    } else {
        const uint8_t *src = mem->data;
#pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            const uint8_t *s = src + (size_t)y * w * colors;
            uint8_t *d = img->bgra.data() + (size_t)y * w * 4;
            for (int x = 0; x < w; ++x, s += colors, d += 4) {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = 255;
            }
        }
    }
    double t5 = NowMs();
    LibRaw::dcraw_clear_mem(mem);
    if (sharpenAmount > 0) SharpenBgra(img->bgra, w, h, sharpenAmount,SharpenThreshold(raw->imgdata.other.iso_speed));
    BuildHistogram(img->bgra.data(), w, h, *img);
    ExtractExif(*raw, path, img->exif,extra);
    img->exif.width = w;
    img->exif.height = h;
    img->quality = P.user_qual;
    img->processMs = t3 - t2;
    img->convertMs = t5 - t4;
    img->totalMs = NowMs() - t0;
    out = std::move(img);
    return true;
}

static bool ResizeThumb(const uint32_t *src, int sw, int sh, int maxW, int maxH,
                        std::vector<uint32_t> &dst, int &dw, int &dh) {
    if (sw <= 0 || sh <= 0) return false;
    double s = std::min({1.0, (double)maxW / sw, (double)maxH / sh});
    dw = std::max(1, (int)std::lround(sw * s));
    dh = std::max(1, (int)std::lround(sh * s));
    dst.resize((size_t)dw * dh);
    if (dw == sw && dh == sh) {
        std::memcpy(dst.data(), src, (size_t)sw * sh * 4);
        return true;
    }
    double xr = (double)sw / dw;
    double yr = (double)sh / dh;
    bool down = xr > 1.25 || yr > 1.25;
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            if (down) {
                int sx0 = (int)(x * xr), sx1 = std::max(sx0 + 1, (int)((x + 1) * xr));
                int sy0 = (int)(y * yr), sy1 = std::max(sy0 + 1, (int)((y + 1) * yr));
                sx1 = std::min(sx1, sw);
                sy1 = std::min(sy1, sh);
                uint64_t r = 0, g = 0, b = 0, cnt = 0;
                for (int sy = sy0; sy < sy1; ++sy) {
                    const uint32_t *row = src + (size_t)sy * sw;
                    for (int sx = sx0; sx < sx1; ++sx) {
                        uint32_t p = row[sx];
                        b += p & 255u;
                        g += (p >> 8) & 255u;
                        r += (p >> 16) & 255u;
                        ++cnt;
                    }
                }
                uint32_t bb = (uint32_t)(b / cnt), gg = (uint32_t)(g / cnt), rr = (uint32_t)(r / cnt);
                dst[(size_t)y * dw + x] = 0xFF000000u | (rr << 16) | (gg << 8) | bb;
            } else {
                double fx = (x + 0.5) * xr - 0.5;
                double fy = (y + 0.5) * yr - 0.5;
                int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy);
                double ax = fx - x0, ay = fy - y0;
                int x1 = std::min(x0 + 1, sw - 1), y1 = std::min(y0 + 1, sh - 1);
                x0 = ClampI(x0, 0, sw - 1);
                y0 = ClampI(y0, 0, sh - 1);
                auto mix = [&](uint32_t p00, uint32_t p10, uint32_t p01, uint32_t p11, int shift) {
                    double c00 = (p00 >> shift) & 255u, c10 = (p10 >> shift) & 255u;
                    double c01 = (p01 >> shift) & 255u, c11 = (p11 >> shift) & 255u;
                    double top = c00 + (c10 - c00) * ax;
                    double bot = c01 + (c11 - c01) * ax;
                    return (uint32_t)(top + (bot - top) * ay + 0.5);
                };
                uint32_t p00 = src[(size_t)y0 * sw + x0], p10 = src[(size_t)y0 * sw + x1];
                uint32_t p01 = src[(size_t)y1 * sw + x0], p11 = src[(size_t)y1 * sw + x1];
                uint32_t rr = mix(p00, p10, p01, p11, 16);
                uint32_t gg = mix(p00, p10, p01, p11, 8);
                uint32_t bb = mix(p00, p10, p01, p11, 0);
                dst[(size_t)y * dw + x] = 0xFF000000u | (rr << 16) | (gg << 8) | bb;
            }
        }
    }
    return true;
}

std::shared_ptr<ThumbData> DecodeRawThumb(const std::wstring &path, std::wstring &err, int maxW, int maxH) {
    err.clear();
    auto thumb = std::make_shared<ThumbData>();
    std::vector<uint32_t> rawPixels;
    int tw = 0, th = 0;
    int flip = 0;
    bool got = false;

    {
        auto raw = std::make_unique<LibRaw>();
        int r = raw->open_file(path.c_str());
        if (r != LIBRAW_SUCCESS) {
            err = L"无法打开 RAW";
            return nullptr;
        }
        thumb->rawPixels = uint64_t(raw->imgdata.sizes.width)*raw->imgdata.sizes.height;
        flip = raw->imgdata.sizes.flip;
        // Restrict the alternate preview to tested CR3 containers. Never scale a main-image fallback.
        if (LowerExt(path) == L".cr3" && maxW > 0 && maxH > 0) {
            const auto &list = raw->imgdata.thumbs_list;
            const auto &sz = raw->imgdata.sizes;
            int pick = -1, area = INT_MAX;
            for (int i = 0; i < list.thumbcount; ++i) {
                const auto &t = list.thumblist[i];
                int w = t.twidth, h = t.theight;
                if (t.tformat != LIBRAW_INTERNAL_THUMBNAIL_JPEG || !t.tlength ||
                    w < 2 * maxW || h < 2 * maxH || w > 4096 || h > 4096 ||
                    !sz.height || !sz.width || std::abs(double(w)*sz.height - double(h)*sz.width)
                        > 0.01 * h * sz.width) continue;
                if (w*h < area) { pick = i; area = w*h; }
            }
            if (pick >= 0) {
                const auto meta = list.thumblist[pick];
                int div = 2;
                while (div < 8 && meta.twidth >= div*3*maxW && meta.theight >= div*3*maxH)
                    div *= 2;
                if (raw->unpack_thumb_ex(pick) == LIBRAW_SUCCESS) {
                    const auto &t = raw->imgdata.thumbnail;
                    if (t.tformat == LIBRAW_THUMBNAIL_JPEG)
                        got = WicDecodeMemory(reinterpret_cast<const uint8_t*>(t.thumb), t.tlength,
                                              rawPixels, tw, th, err, div, meta.twidth, meta.theight);
                }
                if (!got) {
                    // unpack_thumb_ex changes the active thumbnail and may recycle the decoder.
                    err.clear();
                    raw = std::make_unique<LibRaw>();
                    if (raw->open_file(path.c_str()) != LIBRAW_SUCCESS) {
                        err = L"无法打开 RAW";
                        return nullptr;
                    }
                }
            }
        }
        if (!got && raw->unpack_thumb() == LIBRAW_SUCCESS) {
            int tf = (int)raw->imgdata.thumbnail.tformat;
            if (tf == LIBRAW_THUMBNAIL_JPEG) {
                int m = 0;
                libraw_processed_image_t *tm = raw->dcraw_make_mem_thumb(&m);
                if (tm && tm->type == LIBRAW_IMAGE_JPEG) {
                    got = WicDecodeMemory(tm->data, tm->data_size, rawPixels, tw, th, err);
                }
                if (tm) LibRaw::dcraw_clear_mem(tm);
            } else if (tf == LIBRAW_THUMBNAIL_BITMAP) {
                tw = raw->imgdata.thumbnail.twidth;
                th = raw->imgdata.thumbnail.theight;
                int tc = raw->imgdata.thumbnail.tcolors;
                if (tc < 3) tc = 3;
                const uint8_t *p = (const uint8_t *)raw->imgdata.thumbnail.thumb;
                if (tw > 0 && th > 0 && p) {
                    rawPixels.resize((size_t)tw * th);
                    for (int i = 0; i < tw * th; ++i) {
                        uint8_t b = p[i * tc + 2], g = p[i * tc + 1], rr = p[i * tc + 0];
                        rawPixels[i] = 0xFF000000u | (rr << 16) | (g << 8) | b;
                    }
                    got = true;
                }
            }
        }
    }

    if (got && !rawPixels.empty()) {
        ApplyFlipThumb(rawPixels, tw, th, flip);
    } else {
        // 无可用内嵌 JPEG/Bitmap（例如 Canon CR3 的 H.265 预览）：半尺寸全解码
        auto raw = std::make_unique<LibRaw>();
        auto &P = raw->imgdata.params;
        P.half_size = 1;
        P.user_qual = 0;
        P.output_bps = 8;
        P.output_color = 1;
        P.use_camera_wb = 1;
        P.use_camera_matrix = 3;
        P.no_auto_bright = 0;
        P.highlight = 0;
        int r = raw->open_file(path.c_str());
        if (r != LIBRAW_SUCCESS) { err = L"无法打开 RAW"; return nullptr; }
        r = raw->unpack();
        if (r != LIBRAW_SUCCESS) { err = L"缩略图解包失败"; return nullptr; }
        r = raw->dcraw_process();
        if (r != LIBRAW_SUCCESS) { err = L"缩略图解码失败"; return nullptr; }
        int m = 0;
        libraw_processed_image_t *mem = raw->dcraw_make_mem_image(&m);
        if (!mem) { err = L"缩略图生成失败"; return nullptr; }
        int w = mem->width, h = mem->height, colors = mem->colors, bits = mem->bits;
        if (w > 0 && h > 0) {
            rawPixels.resize((size_t)w * h);
            if (bits == 16) {
                const uint16_t *s = (const uint16_t *)mem->data;
                for (size_t i = 0; i < (size_t)w * h; ++i) {
                    uint8_t b = (uint8_t)(s[i * colors + 2] >> 8);
                    uint8_t g = (uint8_t)(s[i * colors + 1] >> 8);
                    uint8_t rr = (uint8_t)(s[i * colors + 0] >> 8);
                    rawPixels[i] = 0xFF000000u | (rr << 16) | (g << 8) | b;
                }
            } else {
                const uint8_t *s = mem->data;
                for (size_t i = 0; i < (size_t)w * h; ++i) {
                    uint8_t b = s[i * colors + 2], g = s[i * colors + 1], rr = s[i * colors + 0];
                    rawPixels[i] = 0xFF000000u | (rr << 16) | (g << 8) | b;
                }
            }
            tw = w;
            th = h;
            got = true;
        }
        LibRaw::dcraw_clear_mem(mem);
    }

    if (!got || rawPixels.empty()) {
        if (err.empty()) err = L"无可用缩略图";
        return nullptr;
    }
    int dw = 0, dh = 0;
    if (!ResizeThumb(rawPixels.data(), tw, th, maxW, maxH, thumb->bgra, dw, dh)) {
        err = L"缩略图缩放失败";
        return nullptr;
    }
    thumb->w = dw;
    thumb->h = dh;
    return thumb;
}


bool DecodeFullRaw(const std::wstring &path,const DecodeOptions &opt,const std::atomic<int>*gen,int id,
                   std::shared_ptr<ImageData>&out,std::wstring&err,bool lowPriority){
    return DecodeAttempt(true,path,opt,gen,id,out,err,lowPriority);
}
