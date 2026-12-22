#pragma once
#include "common.h"
#include "raw_engine.h"

struct RawFile {
    std::wstring path;
    std::wstring name;
    uint64_t size = 0;
};

enum : UINT {
    WM_APP_DECODE_DONE = WM_APP + 11,
    WM_APP_THUMB_DONE = WM_APP + 12,
    WM_APP_SCAN_DONE = WM_APP + 13,
};

struct DecodeMsg {
    bool ok = false;
    bool prefetch = false;
    int gen = 0;
    int slot = 0;   // 预取线程编号，主线程用 -1
    std::wstring path;
    DecodeOptions opts;
    std::shared_ptr<ImageData> image;
    std::wstring error;
};

struct ThumbMsg {
    std::wstring path;
    std::shared_ptr<ThumbData> thumb;
    std::wstring error;
};

struct ScanMsg {
    int gen = 0;
    std::wstring root;
    std::wstring target;
    std::vector<RawFile> files;
    std::wstring error;
};

class DecodeWorker {
public:
    ~DecodeWorker() { Stop(); }
    void Start(HWND hwnd, UINT msg, bool prefetch, int ompThreads, int slot = -1);
    void Stop();
    void Request(const std::wstring &path, const DecodeOptions &opts, int gen, bool prefetch);
    void Cancel();
    void SetCurrentGen(int gen) { currentGen_.store(gen); }

private:
    void Run();
    HWND hwnd_ = nullptr;
    UINT msg_ = 0;
    bool prefetch_ = false;
    int ompThreads_ = 0;
    int slot_ = -1;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    struct Job {
        std::wstring path;
        DecodeOptions opts;
        int gen = 0;
        bool prefetch = false;
    };
    Job job_;
    bool hasJob_ = false;
    bool quit_ = false;
    std::atomic<int> currentGen_{0};
};

class ThumbWorker {
public:
    ~ThumbWorker() { Stop(); }
    void Start(HWND hwnd, int threads);
    void Stop();
    // cls 0 = 当前可见胶片条，必须最先出图；cls 1 = 选中位置附近的预取。
    // index 为文件在列表中的下标；cls 0 按“离可视窗口多远”排序，cls 1 按
    // “离当前选中多远”排序。
    void Request(const std::wstring &path, int index, int cls);
    // 返回被丢弃的路径，调用方需要把这些路径从自己的 pending 集合里移除，
    // 否则它们会永远停在“等待中”，再也不会被请求。
    std::vector<std::wstring> SetFocus(int index, int visFirst, int visLast);

private:
    void Run();
    struct ThumbJob {
        int index = 0;
        int cls = 1;
        uint64_t seq = 0;
    };
    HWND hwnd_ = nullptr;
    int threadCount_ = 2;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::map<std::wstring, ThumbJob> queue_;
    int focus_ = 0;
    int visFirst_ = 0;
    int visLast_ = -1;
    uint64_t seq_ = 0;
    bool quit_ = false;
};

class FolderScanner {
public:
    ~FolderScanner() { Stop(); }
    void Start(const std::wstring &root, const std::wstring &target, HWND hwnd, int gen);
    void Stop();

private:
    void Run();
    std::thread th_;
    std::atomic<bool> cancel_{false};
    HWND hwnd_ = nullptr;
    std::wstring root_;
    std::wstring target_;
    int gen_ = 0;
};
