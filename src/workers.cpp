#include "workers.h"
#include <omp.h>
#include <shlwapi.h>
#include <cstdlib>

void DecodeWorker::Start(HWND hwnd, UINT msg, bool prefetch, int ompThreads, int slot) {
    Stop();
    hwnd_ = hwnd;
    msg_ = msg;
    prefetch_ = prefetch;
    ompThreads_ = ompThreads;
    slot_ = slot;
    quit_ = false;
    th_ = std::thread(&DecodeWorker::Run, this);
}

void DecodeWorker::Stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
        hasJob_ = false;
    }
    currentGen_.store(-1);
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void DecodeWorker::Request(const std::wstring &path, const DecodeOptions &opts, int gen, bool prefetch) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_.path = path;
        job_.opts = opts;
        job_.gen = gen;
        job_.prefetch = prefetch;
        hasJob_ = true;
        currentGen_.store(gen);
    }
    cv_.notify_one();
}

void DecodeWorker::Cancel() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        hasJob_ = false;
    }
    currentGen_.store(-1);
}

void DecodeWorker::Run() {
    int threads = ompThreads_ > 0 ? ompThreads_ : PhysicalCoreCount();
    threads = ClampI(threads, 1, 64);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    SetThreadPriority(GetCurrentThread(),
                      prefetch_ ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_ABOVE_NORMAL);
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || hasJob_; });
            if (quit_) break;
            job = job_;
            hasJob_ = false;
        }
        auto img = std::make_shared<ImageData>();
        std::wstring err;
        bool ok = DecodeFullRaw(job.path, job.opts, &currentGen_, job.gen, img, err,
                                prefetch_);
        if (!ok && err == L"cancelled") continue;
        auto *msg = new DecodeMsg();
        msg->ok = ok;
        msg->prefetch = prefetch_;
        msg->gen = job.gen;
        msg->slot = slot_;
        msg->path = job.path;
        msg->opts = job.opts;
        msg->error = err;
        if (ok) msg->image = std::move(img);
        if (!hwnd_ || !PostMessageW(hwnd_, msg_, 0, (LPARAM)msg)) delete msg;
    }
}

void ThumbWorker::Start(HWND hwnd, int threads) {
    Stop();
    hwnd_ = hwnd;
    threadCount_ = ClampI(threads, 1, 6);
    quit_ = false;
    for (int i = 0; i < threadCount_; ++i) threads_.emplace_back(&ThumbWorker::Run, this);
}

void ThumbWorker::Stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    for (auto &t : threads_)
        if (t.joinable()) t.join();
    threads_.clear();
    std::lock_guard<std::mutex> lk(mu_);
    queue_.clear();
}

void ThumbWorker::Request(const std::wstring &path, int index, int cls) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (quit_) return;
        if (queue_.count(path)) return;
        queue_[path] = ThumbJob{index, cls, ++seq_};
    }
    cv_.notify_one();
}

std::vector<std::wstring> ThumbWorker::SetFocus(int index, int visFirst, int visLast) {
    std::vector<std::wstring> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        focus_ = index;
        visFirst_ = visFirst;
        visLast_ = visLast;
        // 可见条（cls 0）只在窗口附近有效；翻到几百张之外后，旧窗口的
        // 请求已经没有价值，必须清掉，否则会排在当前窗口之前消耗线程。
        // 附近预取（cls 1）仍按选中位置裁剪。
        for (auto it = queue_.begin(); it != queue_.end();) {
            const ThumbJob &j = it->second;
            bool drop;
            if (j.cls == 0) {
                drop = (j.index < visFirst - 32 || j.index > visLast + 32);
            } else {
                long long d = (long long)j.index - index;
                drop = (d > 128 || d < -128);
            }
            if (drop) {
                dropped.push_back(it->first);
                it = queue_.erase(it);
            } else {
                ++it;
            }
        }
    }
    cv_.notify_all();
    return dropped;
}

void ThumbWorker::Run() {
    HRESULT comHr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    bool coInit = SUCCEEDED(comHr);
    omp_set_num_threads(4);
    for (;;) {
        std::wstring path;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || !queue_.empty(); });
            if (quit_) break;
            if (queue_.empty()) continue;
            // 先按类别（可见条优先），同类按距离：cls 0 窗口内按离选中多远
            // 排序（选中最先出图，两侧依次展开），窗口外排在所有可见项之后；
            // cls 1 按离当前选中多远。距离相同按入队先后。
            auto distOf = [&](const ThumbJob &j) -> long long {
                if (j.cls == 0) {
                    if (j.index >= visFirst_ && j.index <= visLast_)
                        return std::llabs((long long)j.index - focus_);
                    long long out = j.index < visFirst_ ? (long long)visFirst_ - j.index
                                                        : (long long)j.index - visLast_;
                    return 1000 + out;
                }
                return std::llabs((long long)j.index - focus_);
            };
            auto best = queue_.begin();
            long long bestDist = distOf(best->second);
            for (auto it = std::next(queue_.begin()); it != queue_.end(); ++it) {
                long long d = distOf(it->second);
                if (it->second.cls < best->second.cls ||
                    (it->second.cls == best->second.cls &&
                     (d < bestDist || (d == bestDist && it->second.seq < best->second.seq)))) {
                    best = it;
                    bestDist = d;
                }
            }
            path = best->first;
            queue_.erase(best);
        }
        std::wstring err;
        auto thumb = DecodeRawThumb(path, err, 260, 180);
        auto *msg = new ThumbMsg();
        msg->path = path;
        msg->thumb = std::move(thumb);
        msg->error = err;
        if (hwnd_) PostMessageW(hwnd_, WM_APP_THUMB_DONE, 0, (LPARAM)msg);
        else delete msg;
    }
    if (coInit) CoUninitialize();
}

void FolderScanner::Start(const std::wstring &root, const std::wstring &target, HWND hwnd, int gen) {
    Stop();
    cancel_ = false;
    root_ = root;
    target_ = target;
    hwnd_ = hwnd;
    gen_ = gen;
    th_ = std::thread(&FolderScanner::Run, this);
}

void FolderScanner::Stop() {
    cancel_ = true;
    if (th_.joinable()) th_.join();
}

// 相机卡上的 DCIM 目录常带隐藏/系统属性，不能按普通隐藏项跳过；
// 这里只排除会导致重复遍历或明显无关的目录。
static bool IsIgnoredSystemDir(const wchar_t *name) {
    return _wcsicmp(name, L"$RECYCLE.BIN") == 0 ||
           _wcsicmp(name, L"System Volume Information") == 0 ||
           _wcsicmp(name, L"$WinREAgent") == 0;
}

static void ScanDirRecursive(const std::wstring &dir, std::atomic<bool> &cancel,
                             std::vector<RawFile> &files) {
    if (cancel.load()) return;
    std::wstring pattern = dir;
    if (!pattern.empty() && pattern.back() != L'\\' && pattern.back() != L'/') pattern += L'\\';
    pattern += L'*';
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileExW(pattern.c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr,
                                FIND_FIRST_EX_LARGE_FETCH);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (cancel.load()) break;
        if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
        std::wstring full = dir;
        if (!full.empty() && full.back() != L'\\' && full.back() != L'/') full += L'\\';
        full += fd.cFileName;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
            if (IsIgnoredSystemDir(fd.cFileName)) continue;
            ScanDirRecursive(full, cancel, files);
        } else if (IsRawExt(fd.cFileName)) {
            // 隐藏/系统属性也接受：部分相机卡会把照片标记为系统文件。
            RawFile rf;
            rf.path = full;
            rf.name = fd.cFileName;
            rf.size = ((uint64_t)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
            files.push_back(std::move(rf));
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
}

void FolderScanner::Run() {
    std::vector<RawFile> files;
    DWORD attr = GetFileAttributesW(root_.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        auto *msg = new ScanMsg();
        msg->gen = gen_;
        msg->root = root_;
        msg->error = L"文件夹不存在或无法访问";
        if (hwnd_) PostMessageW(hwnd_, WM_APP_SCAN_DONE, 0, (LPARAM)msg);
        return;
    }
    ScanDirRecursive(root_, cancel_, files);
    if (cancel_.load()) return;
    std::sort(files.begin(), files.end(), [](const RawFile &a, const RawFile &b) {
        return StrCmpLogicalW(a.path.c_str(), b.path.c_str()) < 0;
    });
    auto *msg = new ScanMsg();
    msg->gen = gen_;
    msg->root = root_;
    msg->target = target_;
    msg->files = std::move(files);
    if (hwnd_) PostMessageW(hwnd_, WM_APP_SCAN_DONE, 0, (LPARAM)msg);
    else delete msg;
}
