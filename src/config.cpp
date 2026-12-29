#include "config.h"

static int ReadInt(const wchar_t *sec, const wchar_t *key, int def, const std::wstring &path) {
    return (int)GetPrivateProfileIntW(sec, key, def, path.c_str());
}

static std::wstring ReadStr(const wchar_t *sec, const wchar_t *key, const std::wstring &def,
                            const std::wstring &path) {
    wchar_t buf[2048];
    GetPrivateProfileStringW(sec, key, def.c_str(), buf, 2048, path.c_str());
    return buf;
}

static int AutoCacheMB() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return 4096;
    uint64_t totalMB = ms.ullTotalPhys >> 20;
    uint64_t availMB = ms.ullAvailPhys >> 20;
    // 约占总内存 20%，同时不超过当前可用内存的一半，避免挤占系统与其他程序。
    uint64_t mb = std::min<uint64_t>(totalMB / 5, availMB / 2);
    return ClampI((int)mb, 256, 8192);
}

int Config::EffectiveCacheMB() const {
    return cacheMB > 0 ? cacheMB : AutoCacheMB();
}

bool Config::ValidKeepKey(int key) {
    if (key >= 'A' && key <= 'Z') return !wcschr(L"CDFILNOPSTUXZ", key);
    return (key >= '6' && key <= '9') ||
           (key >= VK_F1 && key <= VK_F12 && key != VK_F10);
}

std::wstring Config::KeyLabel(int key) {
    if(!key)return L"未分配";
    std::wstring name;
    if(key&256)name+=L"Ctrl+";
    if(key&512)name+=L"Shift+";
    if(key&1024)name+=L"Alt+";
    int vk=key&255;
    LONG code=MapVirtualKeyW(vk,MAPVK_VK_TO_VSC)<<16;
    if((vk>=VK_PRIOR&&vk<=VK_DOWN)||vk==VK_INSERT||vk==VK_DELETE||vk==VK_DIVIDE)code|=1<<24;
    wchar_t buf[64]{};
    if(code && GetKeyNameTextW(code,buf,64))return name+buf;
    return name+L"VK "+std::to_wstring(vk);
}

void Config::Load(const std::wstring &p) {
    path = p;
    keepKey = ReadInt(L"shortcuts", L"keep", 'Q', p);
    if (!ValidKeepKey(keepKey)) keepKey = 'Q';
    int cacheVersion = ReadInt(L"cache", L"version", 1, p);
    cacheMB = ReadInt(L"cache", L"limitMB", cacheMB, p);
    if (cacheMB < 0) cacheMB = 0;
    if (cacheMB > 0 && cacheMB < 256) cacheMB = 256;
    if (cacheMB > 32768) cacheMB = 32768;
    demosaicQuality = ReadInt(L"decode", L"demosaicQuality", demosaicQuality, p);
    if (demosaicQuality != 0 && demosaicQuality != 2 && demosaicQuality != 3 &&
        demosaicQuality != 4 && demosaicQuality != 11 && demosaicQuality != 12 &&
        demosaicQuality != 13 && demosaicQuality != 14)
        demosaicQuality = 11;
    demosaic = ReadInt(L"decode", L"demosaic", demosaic ? 1 : 0, p) != 0;
    noiseReduction = ReadInt(L"decode", L"noiseReduction", noiseReduction ? 1 : 0, p) != 0;
    nrThreshold = ReadInt(L"decode", L"nrThreshold", nrThreshold, p);
    if (nrThreshold < 1) nrThreshold = 1;
    if (nrThreshold > 1000) nrThreshold = 1000;
    sharpen = ReadInt(L"decode", L"sharpen", sharpen ? 1 : 0, p) != 0;
    sharpenAmount = ReadInt(L"decode", L"sharpenAmount", sharpenAmount, p);
    if (sharpenAmount < 0) sharpenAmount = 0;
    if (sharpenAmount > 150) sharpenAmount = 150;
    // v1.5 及更早的配置默认 AHD；v1.6 起默认 DHT + 捕获锐化，避免老 ini 把画质锁在旧路径。
    int decodeVersion = ReadInt(L"decode", L"version", 1, p);
    if (decodeVersion < 2) {
        demosaicQuality = 11;
        sharpen = true;
    }
    colorMode = ReadInt(L"decode", L"colorMode", colorMode, p);
    if (colorMode < 0 || colorMode > 1) colorMode = 0;
    tone = ReadInt(L"decode", L"tone", tone, p);
    if (tone < 0 || tone > 1) tone = 1;
    cuda = ReadInt(L"decode", L"cuda", cuda ? 1 : 0, p) != 0;
    autoHardware = ReadInt(L"decode", L"autoHardware", cuda ? 1 : 0, p) != 0;
    for(size_t i=0;i<bindings.size();++i){
        int k=ReadInt(L"bindings",std::to_wstring(i).c_str(),-1,p);
        bindings[i]=(k>=0&&k<2048)?k:-1;
    }
    showFocus=ReadInt(L"ui",L"showFocus",0,p)!=0;
    hiddenExif=(ReadInt(L"ui",L"hiddenExifLo",showFocus?0:16,p)&65535) |
        (uint64_t(ReadInt(L"ui",L"hiddenExifHi",int(defaults>>16),p)&524287)<<16);
    followFocus=ReadInt(L"ui",L"followFocus",0,p)!=0;
    zoomKey=ReadInt(L"shortcuts",L"focusZoom",'Z',p);
    if(!ValidKeepKey(zoomKey)||zoomKey==keepKey)zoomKey='Z';
    icc = ReadInt(L"ui", L"icc", 1, p) != 0;
    dcp = ReadInt(L"decode", L"dcp", 0, p) != 0;
    crx = ReadInt(L"decode", L"crx", 0, p) != 0;
    xtrans = ReadInt(L"decode", L"xtrans", 0, p) != 0;
    histogram = ReadInt(L"ui", L"histogram", histogram ? 1 : 0, p) != 0;
    prefetch = ReadInt(L"cache", L"prefetch", prefetch ? 1 : 0, p) != 0;
    prefetchAhead = ReadInt(L"cache", L"prefetchAhead", prefetchAhead, p);
    prefetchAhead = ClampI(prefetchAhead, 0, 6);
    prefetchBehind = ReadInt(L"cache", L"prefetchBehind", prefetchBehind, p);
    prefetchBehind = ClampI(prefetchBehind, 0, 3);
    thumbThreads = ReadInt(L"cache", L"thumbThreads", thumbThreads, p);
    if (thumbThreads < 1) thumbThreads = 1;
    if (thumbThreads > 6) thumbThreads = 6;
    windowX = ReadInt(L"window", L"x", windowX, p);
    windowY = ReadInt(L"window", L"y", windowY, p);
    windowW = ReadInt(L"window", L"w", windowW, p);
    windowH = ReadInt(L"window", L"h", windowH, p);
    if (windowW < 960) windowW = 960;
    if (windowH < 600) windowH = 600;
    gpuBitmapCache = ReadInt(L"cache", L"gpuBitmaps", gpuBitmapCache, p);
    if (gpuBitmapCache < 1) gpuBitmapCache = 1;
    if (gpuBitmapCache > 6) gpuBitmapCache = 6;
    // v1.8：更大的默认缓存、向前/向后预取。旧配置若仍是 v1.7 默认值，则一次性升级。
    if (cacheVersion < 2) {
        if (cacheMB == 1536) cacheMB = 0;
        if (gpuBitmapCache == 2) gpuBitmapCache = 5;
    }
    // v1.9.15：胶片条默认 2 线程 → 4 线程，翻页后可见窗口出图更快。
    if (cacheVersion < 3 && thumbThreads == 2) thumbThreads = 4;
    lastFolder = ReadStr(L"ui", L"lastFolder", L"", p);
}

static void WriteInt(const wchar_t *sec, const wchar_t *key, int v, const std::wstring &path) {
    wchar_t buf[32];
    swprintf(buf, 32, L"%d", v);
    WritePrivateProfileStringW(sec, key, buf, path.c_str());
}

void Config::Save(const std::wstring &p) const {
    for(size_t i=0;i<bindings.size();++i){
        auto id=std::to_wstring(i);
        if(ReadInt(L"bindings",id.c_str(),-1,p)!=bindings[i])
            WriteInt(L"bindings",id.c_str(),bindings[i],p);
    }
    WriteInt(L"shortcuts", L"keep", keepKey, p);
    WriteInt(L"cache", L"limitMB", cacheMB, p);
    WriteInt(L"cache", L"version", 3, p);
    WriteInt(L"decode", L"demosaicQuality", demosaicQuality, p);
    WriteInt(L"decode", L"demosaic", demosaic ? 1 : 0, p);
    WriteInt(L"decode", L"noiseReduction", noiseReduction ? 1 : 0, p);
    WriteInt(L"decode", L"nrThreshold", nrThreshold, p);
    WriteInt(L"decode", L"sharpen", sharpen ? 1 : 0, p);
    WriteInt(L"decode", L"sharpenAmount", sharpenAmount, p);
    WriteInt(L"decode", L"version", 2, p);
    WriteInt(L"decode", L"colorMode", colorMode, p);
    WriteInt(L"decode", L"tone", tone, p);
    WriteInt(L"decode", L"cuda", cuda ? 1 : 0, p);
    WriteInt(L"decode", L"autoHardware", autoHardware, p);
    WriteInt(L"ui",L"showFocus",showFocus,p);
    WriteInt(L"ui",L"hiddenExifLo",int(hiddenExif&65535),p);
    WriteInt(L"ui",L"hiddenExifHi",int(hiddenExif>>16),p);
    WriteInt(L"ui",L"followFocus",followFocus,p);
    WriteInt(L"shortcuts",L"focusZoom",zoomKey,p);
    WriteInt(L"ui", L"icc", icc, p);
    WriteInt(L"decode", L"dcp", dcp, p);
    WriteInt(L"decode", L"crx", crx, p);
    WriteInt(L"decode", L"xtrans", xtrans, p);
    WriteInt(L"ui", L"histogram", histogram ? 1 : 0, p);
    WriteInt(L"cache", L"prefetch", prefetch ? 1 : 0, p);
    WriteInt(L"cache", L"prefetchAhead", prefetchAhead, p);
    WriteInt(L"cache", L"prefetchBehind", prefetchBehind, p);
    WriteInt(L"cache", L"thumbThreads", thumbThreads, p);
    WriteInt(L"cache", L"gpuBitmaps", gpuBitmapCache, p);
    WriteInt(L"window", L"x", windowX, p);
    WriteInt(L"window", L"y", windowY, p);
    WriteInt(L"window", L"w", windowW, p);
    WriteInt(L"window", L"h", windowH, p);
    WritePrivateProfileStringW(L"ui", L"lastFolder", lastFolder.c_str(), p.c_str());
}
