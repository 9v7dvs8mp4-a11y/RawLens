#pragma once
#include <array>
#include "common.h"

struct Config {
    int cacheMB = 0;           // 0 = 按物理内存自动（约 20%，2–8 GB）
    int demosaicQuality = 11;  // 0=bilinear, 2=PPG, 3=AHD, 4=DCB, 11=DHT（默认）, 12=AAHD
    bool demosaic = true;
    bool noiseReduction = false;
    int nrThreshold = 100;
    bool sharpen = true;       // 解码后捕获锐化（非降噪）
    int sharpenAmount = 60;    // 0-150，100 为基准
    int colorMode = 0;         // 0=built-in camera matrix, 1=embedded profile (if any)
    int tone = 1;              // 0=RawLens 场景曲线, 1=AgX（默认）
    bool cuda = true;          // Legacy INI key controls CUDA and DirectCompute
    bool autoHardware = true;
    bool icc = true, dcp = false, crx = false, xtrans = false;
    bool showFocus=false,followFocus=false;
    static constexpr uint64_t defaults=(7ull<<31)|16;
    uint64_t hiddenExif=defaults;
    bool visible(int i)const{return !(hiddenExif&(1ull<<i));}
    int exposureCount()const{return visible(0)+visible(1)+visible(2)+visible(3);}
    int zoomKey='Z';
    std::array<int,48> bindings = []{ std::array<int,48> a; a.fill(-1); return a; }();
    int keepKey = 'Q';
    static bool ValidKeepKey(int key);
    static std::wstring KeyLabel(int key);
    bool histogram = true;
    bool prefetch = true;
    int prefetchAhead = 3;     // 向前预取张数
    int prefetchBehind = 1;    // 向后预取张数
    int thumbThreads = 4;
    int windowX = -1, windowY = -1;
    int windowW = 1500, windowH = 920;
    std::wstring lastFolder;
    int gpuBitmapCache = 5;

    int EffectiveCacheMB() const;
    void Load(const std::wstring &path);
    void Save(const std::wstring &path) const;
    std::wstring path;
};
