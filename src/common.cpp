#include "common.h"

std::wstring WidenUtf8(const std::string &s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int)s.size(), nullptr, 0);
    if (n <= 0)
        n = MultiByteToWideChar(CP_ACP, 0, s.data(), (int)s.size(), nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring out((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &out[0], n);
    return out;
}

std::string NarrowUtf8(const std::wstring &s) {
    if (s.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return std::string();
    std::string out((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.c_str(), (int)s.size(), &out[0], n, nullptr, nullptr);
    return out;
}

std::wstring WidenAnsi(const std::string &s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_ACP, 0, s.data(), (int)s.size(), nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring out((size_t)n, L'\0');
    MultiByteToWideChar(CP_ACP, 0, s.data(), (int)s.size(), &out[0], n);
    return out;
}

std::wstring ExeDir() {
    wchar_t buf[MAX_PATH * 2];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    if (!n) return L".";
    std::wstring p(buf, n);
    size_t pos = p.find_last_of(L"\\/");
    if (pos == std::wstring::npos) return L".";
    return p.substr(0, pos);
}

std::wstring JoinPath(const std::wstring &a, const std::wstring &b) {
    if (a.empty()) return b;
    wchar_t last = a.back();
    if (last == L'\\' || last == L'/') return a + b;
    return a + L"\\" + b;
}

std::wstring FileNameOf(const std::wstring &path) {
    size_t pos = path.find_last_of(L"\\/");
    return pos == std::wstring::npos ? path : path.substr(pos + 1);
}

std::wstring FileStemOf(const std::wstring &path) {
    std::wstring name = FileNameOf(path);
    size_t pos = name.find_last_of(L'.');
    return pos == std::wstring::npos ? name : name.substr(0, pos);
}

std::wstring ExtOf(const std::wstring &path) {
    std::wstring name = FileNameOf(path);
    size_t pos = name.find_last_of(L'.');
    return pos == std::wstring::npos ? std::wstring() : name.substr(pos);
}

std::wstring ParentDir(const std::wstring &path) {
    size_t pos = path.find_last_of(L"\\/");
    if (pos == std::wstring::npos) return L"";
    if (pos == 2 && path.size() >= 3 && path[1] == L':') return path.substr(0, 3);
    return path.substr(0, pos);
}

std::wstring LowerExt(const std::wstring &path) {
    std::wstring e = ExtOf(path);
    for (auto &c : e) c = (wchar_t)towlower(c);
    return e;
}

bool IsRawExt(const std::wstring &path) {
    static const wchar_t *kExts[] = {
        L".cr3", L".cr2", L".crw", L".arw", L".srf", L".sr2", L".nef", L".nrw",
        L".raf", L".rw2", L".raw", L".rwl", L".orf", L".ori", L".pef", L".dng", L".3fr",
        L".fff", L".iiq", L".mos", L".mrw", L".x3f", L".erf", L".kdc", L".dcr",
        L".srw", L".rwz", L".mef", L".srw", L".gpr", L".braw", L".ari", L".r3d"
    };
    std::wstring e = LowerExt(path);
    for (auto *x : kExts)
        if (e == x) return true;
    return false;
}

uint64_t FileSizeOnDisk(const std::wstring &path) {
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fad)) return 0;
    return ((uint64_t)fad.nFileSizeHigh << 32) | fad.nFileSizeLow;
}

std::wstring FormatBytes(uint64_t n) {
    wchar_t buf[64];
    if (n >= (uint64_t)1 << 30)
        swprintf(buf, 64, L"%.2f GB", (double)n / (double)((uint64_t)1 << 30));
    else if (n >= (uint64_t)1 << 20)
        swprintf(buf, 64, L"%.1f MB", (double)n / (double)((uint64_t)1 << 20));
    else if (n >= 1024)
        swprintf(buf, 64, L"%.0f KB", (double)n / 1024.0);
    else
        swprintf(buf, 64, L"%llu B", (unsigned long long)n);
    return buf;
}

std::wstring FormatInt(long long n) {
    wchar_t buf[64];
    swprintf(buf, 64, L"%lld", n);
    return buf;
}

std::wstring FormatDouble(double v, int decimals) {
    wchar_t fmt[16], buf[64];
    swprintf(fmt, 16, L"%%.%df", decimals);
    swprintf(buf, 64, fmt, v);
    return buf;
}

std::wstring FormatShutter(float s) {
    wchar_t buf[64];
    if (!(s > 0.0f)) return L"—";
    if (s >= 1.0f) {
        if (s >= 10.0f) swprintf(buf, 64, L"%.0f s", s);
        else swprintf(buf, 64, L"%.1f s", s);
    } else {
        double inv = 1.0 / (double)s;
        if (inv > 0.5) {
            long long r = (long long)llround(inv);
            if (r <= 1) swprintf(buf, 64, L"%.2f s", s);
            else swprintf(buf, 64, L"1/%lld s", r);
        } else {
            swprintf(buf, 64, L"%.2f s", s);
        }
    }
    return buf;
}

std::wstring FormatAperture(float a) {
    wchar_t buf[64];
    if (!(a > 0.0f)) return L"—";
    double r = round((double)a);
    if (fabs((double)a - r) < 0.05) swprintf(buf, 64, L"f/%.0f", r);
    else swprintf(buf, 64, L"f/%.1f", (double)a);
    return buf;
}

std::wstring FormatFocal(float mm) {
    wchar_t buf[64];
    if (!(mm > 0.0f)) return L"—";
    swprintf(buf, 64, L"%.0f mm", (double)mm);
    return buf;
}

std::wstring FormatTimestamp(time_t t) {
    if (t <= 0) return L"";
    struct tm tmv;
#if defined(_WIN32)
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    wchar_t buf[64];
    wcsftime(buf, 64, L"%Y-%m-%d %H:%M:%S", &tmv);
    return buf;
}

std::wstring TrimWs(const std::wstring &s) {
    size_t a = 0, b = s.size();
    while (a < b && iswspace(s[a])) ++a;
    while (b > a && iswspace(s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::wstring TruncateText(const std::wstring &s, size_t maxChars) {
    if (s.size() <= maxChars) return s;
    if (maxChars <= 1) return L"…";
    return s.substr(0, maxChars - 1) + L"…";
}

std::wstring ExifText(const char *s, size_t cap) {
    if (!s) return L"";
    size_t n = 0;
    while (n < cap && s[n]) ++n;
    std::string v(s, n);
    std::wstring w = TrimWs(WidenUtf8(v));
    return w;
}

std::wstring AppDataDir() {
    wchar_t buf[MAX_PATH * 2];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    if (!n) return ExeDir();
    return JoinPath(buf, L"RawLens");
}

bool EnsureDir(const std::wstring &dir) {
    if (dir.empty()) return false;
    DWORD attr = GetFileAttributesW(dir.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) return true;
    return CreateDirectoryW(dir.c_str(), nullptr) != 0;
}

std::wstring MakeLongPath(const std::wstring &path) {
    if (path.size() < 240) return path;
    if (path.rfind(L"\\\\?\\", 0) == 0) return path;
    if (path.size() >= 2 && path[1] == L':') return L"\\\\?\\" + path;
    return path;
}

// 物理核心数（不含 SMT 超线程）。RAW 去马赛克是访存密集型，
// 用物理核数可避免超线程争抢缓存反而变慢。
int PhysicalCoreCount() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
            int cores = 0;
            DWORD off = 0;
            while (off < len) {
                auto *p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
                if (p->Relationship == RelationProcessorCore) ++cores;
                if (p->Size == 0) break;
                off += p->Size;
            }
            if (cores > 0) return cores;
        }
    }
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return std::max(1, (int)si.dwNumberOfProcessors / 2);
}

std::wstring GetConfigDir(const wchar_t *fileName) {
    std::wstring local = JoinPath(ExeDir(), fileName);
    DWORD attr = GetFileAttributesW(local.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES) return local;
    std::wstring appDir = AppDataDir();
    std::wstring alt = JoinPath(appDir, fileName);
    if (GetFileAttributesW(alt.c_str()) != INVALID_FILE_ATTRIBUTES) return alt;
    // 可移植优先：尝试写在 exe 同目录
    HANDLE h = CreateFileW(local.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        CloseHandle(h);
        DeleteFileW(local.c_str());
        return local;
    }
    EnsureDir(appDir);
    return alt;
}
