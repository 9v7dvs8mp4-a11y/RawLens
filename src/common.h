#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif

#include <windows.h>
#include <d2d1.h>
#include <d2d1helper.h>
#include <dwrite.h>
#include <wincodec.h>
#include <shobjidl.h>
#include <shellapi.h>
#include <dwmapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#pragma comment(lib, "d2d1") // ignored by MinGW, kept for MSVC readers

template <class T>
static inline void SafeRelease(T *&p) {
    if (p) { p->Release(); p = nullptr; }
}

static inline float ClampF(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
static inline int ClampI(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

std::wstring WidenUtf8(const std::string &s);
std::string NarrowUtf8(const std::wstring &s);
std::wstring WidenAnsi(const std::string &s);
std::wstring ExeDir();
std::wstring JoinPath(const std::wstring &a, const std::wstring &b);
std::wstring FileNameOf(const std::wstring &path);
std::wstring FileStemOf(const std::wstring &path);
std::wstring ExtOf(const std::wstring &path);
std::wstring ParentDir(const std::wstring &path);
std::wstring LowerExt(const std::wstring &path);
bool IsRawExt(const std::wstring &path);
uint64_t FileSizeOnDisk(const std::wstring &path);
std::wstring FormatBytes(uint64_t n);
std::wstring FormatInt(long long n);
std::wstring FormatDouble(double v, int decimals);
std::wstring FormatShutter(float seconds);
std::wstring FormatAperture(float fnum);
std::wstring FormatFocal(float mm);
std::wstring FormatTimestamp(time_t t);
std::wstring TrimWs(const std::wstring &s);
std::wstring TruncateText(const std::wstring &s, size_t maxChars);
std::wstring ExifText(const char *s, size_t cap);
std::wstring AppDataDir();
bool EnsureDir(const std::wstring &dir);
std::wstring MakeLongPath(const std::wstring &path);

std::wstring GetConfigDir(const wchar_t *fileName);
int PhysicalCoreCount();

// CUDA D3D registration/map may issue commands on the D3D11 immediate context.
// Serialize just this hand-off with D2D draw/present, never RAW unpack or CUDA processing.
inline std::recursive_mutex &GraphicsGate(){
    static std::recursive_mutex gate;
    return gate;
}
using GraphicsLock=std::lock_guard<std::recursive_mutex>;
