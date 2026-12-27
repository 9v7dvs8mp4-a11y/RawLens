#pragma once
#include "common.h"
#include "config.h"
#include "tags.h"
#include "cache.h"
#include "render.h"
#include "workers.h"
#include <deque>
#include "prefetch_policy.h"

class App {
public:
    App();
    ~App();

    bool Init(HWND hwnd, const std::wstring &initialArg);
    LRESULT HandleMessage(UINT msg, WPARAM wp, LPARAM lp);
    void OnPaint();
    bool IsCaptionArea(int px, int py) const;
    void ClearHover();

private:
    friend struct MenuTest;
    struct Layout {
        D2D1_RECT_F client{};
        D2D1_RECT_F top{};
        D2D1_RECT_F viewport{};
        D2D1_RECT_F panel{};
        D2D1_RECT_F strip{};
        D2D1_RECT_F histCard{};
        D2D1_RECT_F exposureCard{};
        D2D1_RECT_F metaCard{}, metaArea{};
        D2D1_RECT_F actions{}, keep{}, remove{}, bulk{};
        D2D1_RECT_F chevL{}, chevR{};
        D2D1_RECT_F menus[6]{};
        D2D1_RECT_F btnMin{}, btnMax{}, btnClose{};
        D2D1_RECT_F zoomPill{};
        D2D1_RECT_F rating[5]{};
        int thumbFirst = 0;
        int thumbCount = 0;
        std::vector<D2D1_RECT_F> frames;
        float thumbH = 64.0f;
        float thumbGap = 8.0f;
        float pad = 14.0f;
        D2D1_RECT_F ThumbRect(int k) const;
    };

    enum Hot {
        HOT_NONE = 0,
        HOT_THUMB,
        HOT_KEEP, HOT_DELETE, HOT_BULK,
        HOT_CHEV_L, HOT_CHEV_R,
        HOT_IMAGE,
        HOT_OPEN,
        HOT_MIN,
        HOT_MAX,
        HOT_CLOSE,
        HOT_MENU
    };

    enum Command { GPU=300, BULK, HIST, AUTO_HW, RESET, INFO, PREFETCH, EXIT_APP,
                   AGX, CURVE, CAMERA, EMBEDDED, KEEP_PHOTO, CYCLE_QUALITY, SHOW_AF, FOLLOW_AF, OPEN_MENUS, RESET_KEYS, QUALITY=400, CAPTURE_KEY=1000 };
    // Append only. Slot numbers are persisted in the INI file.
    struct Binding {int command; int initial; const wchar_t* name; int group;};
    static constexpr int Ctrl=256, Shift=512, Alt=1024;
    static constexpr Binding shortcuts[]={
     {KEEP_PHOTO,'Q',L"保留 / 取消保留",1},{'Z','Z',L"100% / 适应窗口",0},
     {VK_LEFT,VK_LEFT,L"上一张",0},{VK_LEFT,VK_UP,L"上一张 · 备用 1",0},{VK_LEFT,VK_PRIOR,L"上一张 · 备用 2",0},
     {VK_RIGHT,VK_RIGHT,L"下一张",0},{VK_RIGHT,VK_DOWN,L"下一张 · 备用 1",0},{VK_RIGHT,VK_NEXT,L"下一张 · 备用 2",0},
     {'F','F',L"适应窗口",0},{VK_ADD,VK_OEM_PLUS,L"放大",0},{VK_SUBTRACT,VK_OEM_MINUS,L"缩小",0},
     {VK_ADD,VK_ADD,L"放大 · 备用",0},{VK_SUBTRACT,VK_SUBTRACT,L"缩小 · 备用",0},
     {KEEP_PHOTO,VK_SPACE,L"保留 · 备用",1},{VK_DELETE,VK_DELETE,L"移入回收站",1},
     {'0','0',L"清除评分",1},{'1','1',L"1 星",1},{'2','2',L"2 星",1},{'3','3',L"3 星",1},{'4','4',L"4 星",1},{'5','5',L"5 星",1},
     {'D','D',L"去马赛克",2},{'S','S',L"捕获锐化",2},{'S','N',L"锐化 · 备用",2},
     {CYCLE_QUALITY,Ctrl|'Q',L"切换算法",2},{'U','U',L"CR3 显存直连",2},{'X','X',L"X-Trans GPU",2},
     {'I','I',L"显示器 ICC",2},{'P','P',L"相机 DCP",2},{'L','L',L"锁定 AgX 增益",2},
     {'C','C',L"切换相机矩阵",2},{'T','T',L"切换色调",2},
     {'O','O',L"打开文件夹",3},{OPEN_MENUS,VK_F10,L"打开菜单",3},{EXIT_APP,Alt|VK_F4,L"退出",3},
     {GPU,0,L"GPU 解码",2},{SHOW_AF,0,L"显示对焦点",0},{FOLLOW_AF,0,L"焦点跟随",0},
     {HIST,0,L"显示直方图",0},{PREFETCH,0,L"预取相邻照片",3},{BULK,0,L"删除全部未保留（两次确认）",1}
    };
    static constexpr int countKeys=sizeof(shortcuts)/sizeof(shortcuts[0]);
    int captureSlot_=-1;
    int KeyAt(int i) const;
    std::wstring ShortcutText(int cmd,bool first=false) const;
    bool HandleShortcut(int key,bool repeat);
    void CancelBinding();
    static_assert(countKeys<=48);
    void ConfigureHardware();
    void RestoreSettings(bool all);
    void ShowHardware();
    HMENU BuildMenu(int group);
    void ShowMenu(int group);
    void Execute(int command);
    void SetQuality(int next);
    int menuOpen_=-1;
    int cores_=1, ramMB_=0, vramMB_=0;

    void UpdateLayout();
    void PaintTop();
    void PaintViewport();
    void PaintPanel(int unkept);
    void PaintStrip(int keepCount);
    void PaintEmpty();
    void PaintLoadingOverlay();
    void PaintToast();
    void PaintImage();
    void PaintPanelMeta();
    D2D1_COLOR_F PreviewTint(int index, UINT32 fallback) const;
    void PaintPanelGlass(D2D1_RECT_F bounds, D2D1_COLOR_F tint, bool plot=false);
    void DrawPill(const D2D1_RECT_F &r, const std::wstring &label, const D2D1_COLOR_F &bg,
                  const D2D1_COLOR_F &fg);

    void OpenPath(const std::wstring &path);
    void OpenFolderDialog();
    void OnScanDone(ScanMsg *m);
    void OnDecodeDone(DecodeMsg *m);
    void OnThumbDone(ThumbMsg *m);
    void SelectFile(int index, bool force = false);
    void RequestCurrent();
    void ReloadCurrent();
    void SetImage(const std::shared_ptr<ImageData> &img, const std::wstring &path,
                  const std::wstring &key);
    void SchedulePrefetch();
    void ResetPrefetch();
    // 翻页时使用：不作废在途的预取任务，只让它们的结果继续填缓存。
    void TrimPrefetch(const DecodeOptions &opts);
    void RequestVisibleThumbs();
    int FindFileIndex(const std::wstring &path) const;
    void FireDebouncedDecode();

    std::wstring CurrentPath() const;
    std::wstring CurrentCacheKey() const;
    DecodeOptions Options() const;
    ExifInfo CurrentExif() const;
    std::vector<std::pair<std::wstring, std::wstring>> BuildBasicRows() const;

    void FitView();
    void ActualSize();
    void ZoomAt(float sx, float sy, float factor);
    void ClampView();
    float FitZoom() const;

    void ToggleDemosaic();
    void ToggleSharpen();
    void ToggleColorMode();
    void ToggleTone();
    void CycleQuality();
    void ToggleGpu();
    void DoKeep();
    void DoDelete();
    void DoDeleteAll();
    int UnkeptCount() const;
    void DisarmBulkDelete();
    void SetRating(int r);
    void Toast(const std::wstring &s, int ms = 2200);
    void SaveConfig();

    ID2D1Bitmap *EnsureCurrentBitmap();
    bool EnsurePreviewBitmap();
    ID2D1Bitmap *GetThumbBitmap(const std::wstring &path);
    void ReleaseGpuBitmaps();
    void BuildHistPaths();
    void ReleaseHistPaths();

    float ViewportCx() const;
    float ViewportCy() const;
    bool PointIn(const D2D1_RECT_F &r, float x, float y) const;
    int ThumbAt(float x, float y) const;
    int HitTest(float x, float y) const;
    void ActivateHot(int hot);
    void EnsureCurrentThumbVisible();
    void ArrangeStrip(bool follow);
    bool stripBrowsing_=false;
    void SetCursorFor(int hot);
    std::wstring TooltipAt(float x, float y) const;

    void StartLoadingAnimation();
    void StopLoadingAnimation();

    HWND hwnd_ = nullptr;
    Renderer ren_;
    int lockedGain_=0;

    Config cfg_;
    TagStore tags_;
    std::wstring configPath_;
    std::wstring tagPath_;

    std::vector<RawFile> files_;
    int current_ = -1;
    std::wstring root_;
    std::wstring pendingTarget_;
    bool scanning_ = false;
    int scanGen_ = 0;
    FolderScanner scanner_;

    std::shared_ptr<ImageData> image_;
    std::wstring imagePath_;
    std::wstring imageKey_;
    bool loading_ = false;
    bool preserveView_ = false;
    std::wstring loadError_;
    std::wstring pendingPath_;

    ImageCache cache_;
    DecodeWorker decodeWorker_;
    int maxSlots=0;
    std::deque<DecodeWorker> prefetchWorkers_;
    ThumbWorker thumbWorker_;
    std::atomic<int> decodeGen_{0};
    std::atomic<int> prefetchEpoch_{0};
    std::set<std::wstring> prefetchPending_;
    std::set<std::wstring> prefetchFailed_;
    std::vector<unsigned char> prefetchBusy_;
    std::vector<int> prefetchSlotGen_;
    ULONGLONG lastNavTick_ = 0;
    ULONGLONG decodeDebounceUntil_ = 0;
    bool decodeDebounce_ = false;
    int navDir_ = 1;
    PrefetchPolicy feedback_;
    int streak_ = 0;
    int overdue_ = 0;
    ULONGLONG lastStep_ = 0;
    std::vector<std::wstring> slotKey_;

    std::map<std::wstring, std::shared_ptr<ThumbData>> thumbs_;
    std::map<std::wstring, std::wstring> thumbErrors_;
    std::set<std::wstring> thumbPending_;
    std::map<std::wstring, uint64_t> thumbUse_;
    std::map<std::wstring, ID2D1Bitmap *> thumbBmps_;
    std::deque<std::wstring> thumbBmpLru_;

    struct GpuEntry {
        std::shared_ptr<ID3D11Texture2D> lease;
        ID2D1Bitmap *bmp = nullptr;
        uint64_t use = 0;
    };
    std::map<std::wstring, GpuEntry> gpuBmps_;
    uint64_t useCounter_ = 0;
    ID2D1Bitmap *previewBmp_ = nullptr;
    std::wstring previewBmpKey_;

    Layout layout_;
    ID2D1PathGeometry *histGeo_[4] = {};

    float zoom_ = 1.0f;
    bool fit_ = true;
    float cx_ = 0, cy_ = 0;
    bool dragging_ = false;
    bool dragMoved_ = false;
    bool mouseDown_ = false;
    int pressedHot_ = HOT_NONE;
    int pressedThumb_ = -1;
    D2D1_POINT_2F dragStart_{};
    float dragCx_ = 0, dragCy_ = 0;
    float panelScroll_ = 0;

    std::wstring histKey_;
    int hot_ = HOT_NONE;
    int hotThumb_ = -1;
    D2D1_POINT_2F mouse_{};
    bool mouseInside_ = false;

    mutable int cachedUnkept_=-1;
    bool bulkArmed_ = false;
    std::vector<std::wstring> bulkTargets_;
    ULONGLONG bulkDeadline_ = 0;

    std::wstring toast_;
    ULONGLONG toastUntil_ = 0;
    bool animTimer_ = false;
    bool toastTimer_ = false;
    ULONGLONG lastPaintTick_ = 0;
};
