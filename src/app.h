#pragma once
#include "common.h"
#include "config.h"
#include "tags.h"
#include "cache.h"
#include "render.h"
#include "workers.h"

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
                   AGX, CURVE, CAMERA, EMBEDDED, KEEP_PHOTO, CYCLE_QUALITY, SHOW_AF, FOLLOW_AF, QUALITY=400, BIND_KEEP=500, BIND_ZOOM=800 };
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
    void SoftResetPrefetch();
    bool PrefetchPendingInWindow();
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
    DecodeWorker prefetchWorker_;
    DecodeWorker prefetchWorker2_;
    DecodeWorker prefetchWorker3_;
    ThumbWorker thumbWorker_;
    std::atomic<int> decodeGen_{0};
    std::atomic<int> prefetchEpoch_{0};
    std::set<std::wstring> prefetchPending_;
    std::set<std::wstring> prefetchFailed_;
    bool prefetchBusy_[3] = {false, false, false};
    int prefetchSlotGen_[3] = {-1, -1, -1};
    ULONGLONG lastNavTick_ = 0;
    ULONGLONG decodeDebounceUntil_ = 0;
    bool decodeDebounce_ = false;
    int navDir_ = 1;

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
