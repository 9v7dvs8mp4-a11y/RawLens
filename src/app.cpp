#include <unordered_set>
#include "app.h"
#include "menu_skin.h"
#include "cuda_decode.h"
#include "dx_decode.h"
#include <windowsx.h>
#include <functional>
#include <dxgi1_4.h>
#include <shlobj.h>
#include <cwctype>
#include <cstdarg>
#include <cstdlib>

#ifndef FOFX_RECYCLEONDELETE
#define FOFX_RECYCLEONDELETE 0x00080000
#endif

namespace {

// Stable IDs for saved EXIF visibility.
constexpr const wchar_t* fields[]={
    L"焦距",L"光圈",L"快门",L"ISO",L"对焦记录",L"解码引擎",L"RAW 解包 · U",
    L"显卡",L"显示路径",L"颜色配置",L"AgX 增益",
        L"相机", L"镜头", L"拍摄时间", L"输出尺寸", L"传感器尺寸", L"位深",
        L"压缩", L"色彩空间", L"曝光模式", L"测光模式", L"大小", L"格式",
        L"文件夹", L"机身序列", L"镜头序列", L"软件", L"GPS", L"DNG 版本",
        L"原始文件名", L"文件",L"35mm 等效",L"作者",L"版权",L"对焦距离"};
static_assert(sizeof(fields)/sizeof(fields[0])==35);
constexpr float kPanelW = 340.0f;
constexpr float kTopH = 52.0f;
constexpr float kStripH = 88.0f;
constexpr float kStripLead=86.f, kStripTail=14.f;

const Theme theme;

void PfLog(const wchar_t *fmt, ...) {
    if (!std::getenv("RAWLENS_PREFETCH_DEBUG")) return;
    wchar_t buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vswprintf(buf, 1024, fmt, ap);
    va_end(ap);
    // 前缀进程内毫秒数，便于测量“最后一次翻页 -> 主图显示”的延迟。
    static LARGE_INTEGER freq = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f;
    }();
    static LARGE_INTEGER start = [] {
        LARGE_INTEGER t;
        QueryPerformanceCounter(&t);
        return t;
    }();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    double ms = (double)(now.QuadPart - start.QuadPart) * 1000.0 / (double)freq.QuadPart;
    std::string line = NarrowUtf8(buf);
    FILE *f = fopen("rawlens_prefetch.log", "ab");
    if (!f) return;
    char pre[32];
    int n = snprintf(pre, sizeof pre, "[%9.1f] ", ms);
    fwrite(pre, 1, n, f);
    fwrite(line.data(), 1, line.size(), f);
    fputc('\n', f);
    fclose(f);
}

float RW(const D2D1_RECT_F &r) { return r.right - r.left; }
float RH(const D2D1_RECT_F &r) { return r.bottom - r.top; }

D2D1_COLOR_F Alpha(const D2D1_COLOR_F &c, float a) {
    D2D1_COLOR_F d = c;
    d.a = a;
    return d;
}

std::wstring FitText(Renderer &ren, const std::wstring &s, int font, float maxW) {
    if (s.empty() || maxW <= 4.0f) return L"";
    if (ren.Measure(s, font) <= maxW) return s;
    size_t lo = 0, hi = s.size();
    while (lo < hi) {
        size_t mid = (lo + hi + 1) / 2;
        std::wstring t = s.substr(0, mid) + L"…";
        if (ren.Measure(t, font) <= maxW)
            lo = mid;
        else
            hi = mid - 1;
    }
    return s.substr(0, lo) + L"…";
}

std::wstring ZoomPercent(float zoom, UINT dpi) {
    float actual = dpi ? (float)dpi / 96.0f : 1.0f;
    // zoom 的单位是“图像像素 -> DIP”；100% 表示 1 图像像素对应 1 物理像素。
    double pct = (double)zoom * actual * 100.0;
    wchar_t buf[32];
    if (pct >= 1000.0) swprintf(buf, 32, L"%.0f%%", pct);
    else if (pct >= 10.0) swprintf(buf, 32, L"%.0f%%", pct);
    else swprintf(buf, 32, L"%.1f%%", pct);
    return buf;
}

std::wstring UpperExt(const std::wstring &path) {
    std::wstring e = LowerExt(path);
    if (!e.empty() && e[0] == L'.') e.erase(e.begin());
    for (auto &c : e) c = (wchar_t)towupper(c);
    return e;
}

std::wstring QualityName(int q) {
    switch (q) {
    case 0: return L"Bilinear";
    case 2: return L"PPG";
    case 3: return L"AHD";
    case 4: return L"DCB";
    case 11: return L"DHT";
    case 12: return L"AAHD";
    case 13: return L"RCD";
    case 14: return L"边缘导向  (DirectCompute 快速)";
    default: return L"DHT";
    }
}

std::wstring U64Text(uint64_t v) {
    wchar_t buf[32];
    swprintf(buf, 32, L"%llu", (unsigned long long)v);
    return buf;
}

// 窗口几何在配置中按 DIP 保存，避免高 DPI 下跨启动漂移。
void SaveWindowGeometry(Config &cfg, HWND hwnd) {
    RECT r;
    if (!hwnd) return;
    // 最大化/最小化时保存还原后的窗口几何，避免下次启动铺满屏幕。
    WINDOWPLACEMENT wp{};
    wp.length = sizeof(wp);
    if (GetWindowPlacement(hwnd, &wp)) {
        r = wp.rcNormalPosition;
    } else if (!GetWindowRect(hwnd, &r)) {
        return;
    }
    UINT dpi = GetDpiForWindow(hwnd);
    if (!dpi) dpi = 96;
    cfg.windowX = MulDiv(r.left, 96, (int)dpi);
    cfg.windowY = MulDiv(r.top, 96, (int)dpi);
    cfg.windowW = MulDiv(r.right - r.left, 96, (int)dpi);
    cfg.windowH = MulDiv(r.bottom - r.top, 96, (int)dpi);
}

} // namespace

App::App() {
    configPath_ = GetConfigDir(L"rawlens.ini");
    tagPath_ = GetConfigDir(L"rawlens_tags.tsv");
    cfg_.Load(configPath_);
    ConfigureHardware();
    tags_.Load(tagPath_);
    cache_.SetLimit((size_t)std::max(256, cfg_.EffectiveCacheMB()) << 20);
    PfLog(L"start cache=%dMB prefetch=%d ahead=%d behind=%d gpu=%d",
          cfg_.EffectiveCacheMB(), cfg_.prefetch ? 1 : 0, cfg_.prefetchAhead,
          cfg_.prefetchBehind, cfg_.gpuBitmapCache);
}

App::~App() {
    scanner_.Stop();
    thumbWorker_.Stop();
    for(auto &worker:prefetchWorkers_)worker.Stop();
    decodeWorker_.Stop();
    ReleaseCudaFrames();
    ReleaseHistPaths();
    ReleaseGpuBitmaps();
    for (auto &kv : thumbBmps_) SafeRelease(kv.second);
    thumbBmps_.clear();
    thumbBmpLru_.clear();
    if (!configPath_.empty()) cfg_.Save(configPath_);
    ren_.Shutdown();
}

bool App::Init(HWND hwnd, const std::wstring &initialArg) {
    hwnd_ = hwnd;
    if (!ren_.Init(hwnd_)) return false;
    ren_.SetDpi(GetDpiForWindow(hwnd_));
    ren_.EnsureTarget();
    if (!cfg_.icc) ren_.ToggleProfile();
    UpdateLayout();

    decodeWorker_.Start(hwnd_, WM_APP_DECODE_DONE, false, 0);
    // Half the physical cores form the worker pool. Each CRX job already
    // fans out to four planes. Limit the actual queue separately below.
    maxSlots=std::max(1,cores_/2);
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    int perJob=ClampI(int(si.dwNumberOfProcessors)/std::min(maxSlots,6),1,4);
    prefetchWorkers_.resize(maxSlots);
    prefetchSlotGen_.assign(maxSlots,-1);
    prefetchBusy_.assign(maxSlots,0);
    slotKey_.resize(maxSlots);
    for(int slot=0;slot<maxSlots;slot++)
        prefetchWorkers_[slot].Start(hwnd_, WM_APP_DECODE_DONE, true, perJob, slot);
    thumbWorker_.Start(hwnd_, cfg_.thumbThreads);

    std::wstring start = initialArg;
    if (start.empty()) start = cfg_.lastFolder;
    if (!start.empty()) OpenPath(start);
    return true;
}

LRESULT App::HandleMessage(UINT msg, WPARAM wp, LPARAM lp) {
    if (!hwnd_) return DefWindowProcW(hwnd_, msg, wp, lp);
    switch (msg) {
    case WM_MEASUREITEM:
        if(menuOpen_>=0 && lp && MenuSkin::measure(*reinterpret_cast<MEASUREITEMSTRUCT*>(lp)))return TRUE;
        break;
    case WM_DRAWITEM:
        if(menuOpen_>=0 && lp && MenuSkin::draw(*reinterpret_cast<DRAWITEMSTRUCT*>(lp)))return TRUE;
        break;
    case WM_MOVE:
    case WM_DISPLAYCHANGE:
    case WM_SETTINGCHANGE:
        ren_.UpdateProfile(msg!=WM_MOVE);
        InvalidateRect(hwnd_,nullptr,FALSE);
        break;
    case WM_SIZE: {
        if (wp == SIZE_MINIMIZED) return 0;
        UINT dpi = GetDpiForWindow(hwnd_);
        ren_.OnResize(LOWORD(lp), HIWORD(lp), dpi);
        ReleaseHistPaths();
        UpdateLayout();
        if (fit_) FitView();
        else ClampView();
        EnsureCurrentThumbVisible();
        RequestVisibleThumbs();
        InvalidateRect(hwnd_, nullptr, FALSE);
        return 0;
    }
    case WM_DPICHANGED: {
        UINT dpi = HIWORD(wp);
        ren_.SetDpi(dpi);
        RECT *sug = (RECT *)lp;
        if (sug) {
            int w = sug->right - sug->left;
            int h = sug->bottom - sug->top;
            MONITORINFO mi{};
            mi.cbSize = sizeof(mi);
            if (GetMonitorInfoW(MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST), &mi)) {
                int workW = mi.rcWork.right - mi.rcWork.left;
                int workH = mi.rcWork.bottom - mi.rcWork.top;
                if (w > workW - 16) w = workW - 16;
                if (h > workH - 16) h = workH - 16;
            }
            SetWindowPos(hwnd_, nullptr, sug->left, sug->top, w, h,
                         SWP_NOZORDER | SWP_NOACTIVATE);
        }
        UpdateLayout();
        if (fit_) FitView();
        else ClampView();
        InvalidateRect(hwnd_, nullptr, FALSE);
        return 0;
    }
    case WM_ERASEBKGND:
        return 1;
    case WM_TIMER: {
        if(wp==8){
            KillTimer(hwnd_,8);
            if(feedback_.history){
                SetCudaHistoryBudget(false);
                feedback_.history=false;
                if(image_ && image_->cuda){
                    cache_.ReserveShared(CudaShareLimit(),size_t(image_->w)*image_->h*4,{imageKey_});
                    ReleaseCudaFrames(true);
                }
            }
            return 0;
        }
        if(wp==7){
            KillTimer(hwnd_,7);
            if(loading_&&!decodeDebounce_&&cfg_.cuda)SchedulePrefetch();
            return 0;
        }
        if (wp == 1) {
            if (!loading_ && !scanning_) {
                KillTimer(hwnd_, 1);
                animTimer_ = false;
            } else if(!scanning_) {
                SetTimer(hwnd_,1,33,nullptr);
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        if (wp == 2) {
            if (GetTickCount64() >= toastUntil_) {
                CancelBinding();
                toast_.clear();
                KillTimer(hwnd_, 2);
                toastTimer_ = false;
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        if (wp == 3) {
            if (bulkArmed_ && GetTickCount64() >= bulkDeadline_) {
                bulkArmed_ = false;
                bulkTargets_.clear();
                KillTimer(hwnd_, 3);
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        if (wp == 4) {
            if (!decodeDebounce_) {
                KillTimer(hwnd_, 4);
                return 0;
            }
            if (GetTickCount64() < decodeDebounceUntil_) return 0;
            FireDebouncedDecode();
            return 0;
        }
        return 0;
    }
    case WM_MOUSEMOVE: {
        mouse_.x = (float)GET_X_LPARAM(lp) * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        mouse_.y = (float)GET_Y_LPARAM(lp) * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        if (!mouseInside_) {
            mouseInside_ = true;
            TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, hwnd_, 0};
            TrackMouseEvent(&tme);
        }
        if (dragging_ && mouseDown_) {
            float dx = mouse_.x - dragStart_.x;
            float dy = mouse_.y - dragStart_.y;
            if (std::fabs(dx) + std::fabs(dy) > 2.5f) dragMoved_ = true;
            if (dragMoved_ && image_) {
                fit_ = false;
                cx_ = dragCx_ - dx / zoom_;
                cy_ = dragCy_ - dy / zoom_;
                ClampView();
                SetCursor(LoadCursorW(nullptr, IDC_SIZEALL));
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        hotThumb_ = ThumbAt(mouse_.x, mouse_.y);
        int h = HitTest(mouse_.x, mouse_.y);
        if (h != hot_) {
            hot_ = h;
            InvalidateRect(hwnd_, nullptr, FALSE);
        }
        SetCursorFor(hot_);
        return 0;
    }
    case WM_MOUSELEAVE:
        mouseInside_ = false;
        if (!dragging_) {
            hot_ = HOT_NONE;
            hotThumb_ = -1;
            InvalidateRect(hwnd_, nullptr, FALSE);
        }
        return 0;
    case WM_SETCURSOR:
        if (LOWORD(lp) == HTCLIENT) {
            SetCursorFor(hot_);
            return TRUE;
        }
        break;
    case WM_LBUTTONDOWN: {
        CancelBinding();
        mouse_.x = (float)GET_X_LPARAM(lp) * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        mouse_.y = (float)GET_Y_LPARAM(lp) * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        SetFocus(hwnd_);
        SetCapture(hwnd_);
        mouseDown_ = true;
        pressedHot_ = HitTest(mouse_.x, mouse_.y);
        pressedThumb_ = ThumbAt(mouse_.x, mouse_.y);
        if (pressedHot_ == HOT_IMAGE && image_) {
            dragging_ = true;
            dragMoved_ = false;
            dragStart_ = mouse_;
            dragCx_ = cx_;
            dragCy_ = cy_;
        }
        return 0;
    }
    case WM_LBUTTONUP: {
        mouse_.x = (float)GET_X_LPARAM(lp) * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        mouse_.y = (float)GET_Y_LPARAM(lp) * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        bool wasDrag = dragging_;
        dragging_ = false;
        mouseDown_ = false;
        ReleaseCapture();
        if (!wasDrag) {
            int h = HitTest(mouse_.x, mouse_.y);
            if (h != HOT_NONE && h == pressedHot_) {
                if (h == HOT_THUMB) {
                    if (pressedThumb_ >= 0 && pressedThumb_ == ThumbAt(mouse_.x, mouse_.y))
                        ActivateHot(h);
                } else {
                    ActivateHot(h);
                }
            }
        }
        InvalidateRect(hwnd_, nullptr, FALSE);
        return 0;
    }
    case WM_LBUTTONDBLCLK: {
        mouse_.x = (float)GET_X_LPARAM(lp) * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        mouse_.y = (float)GET_Y_LPARAM(lp) * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        int h = HitTest(mouse_.x, mouse_.y);
        // A double click replaces the second button-down. Consume its up event too.
        if (h == HOT_CHEV_L || h == HOT_CHEV_R ||
            pressedHot_ == HOT_CHEV_L || pressedHot_ == HOT_CHEV_R) {
            ActivateHot(h == HOT_CHEV_L || h == HOT_CHEV_R ? h : pressedHot_);
            pressedHot_ = HOT_NONE;
            dragging_ = mouseDown_ = false;
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        if (h != HOT_IMAGE || !image_) {
            // 双击落在按钮、缩略图、面板或空白处：不缩放画面，也不重复触发控件。
            pressedHot_ = HOT_NONE;
            dragging_ = false;
            mouseDown_ = false;
            return 0;
        }
        if (PointIn(layout_.viewport, mouse_.x, mouse_.y) && image_) {
            if (fit_) {
                float vx = layout_.viewport.left + RW(layout_.viewport) * 0.5f;
                float vy = layout_.viewport.top + RH(layout_.viewport) * 0.5f;
                float ix = cx_ + (mouse_.x - vx) / zoom_;
                float iy = cy_ + (mouse_.y - vy) / zoom_;
                zoom_ = 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
                fit_ = false;
                cx_ = ix;
                cy_ = iy;
                ClampView();
            } else {
                FitView();
            }
            // 双击后的第二次抬起不再触发单击逻辑。
            pressedHot_ = HOT_NONE;
            dragging_ = false;
            mouseDown_ = false;
            InvalidateRect(hwnd_, nullptr, FALSE);
        }
        return 0;
    }
    case WM_CAPTURECHANGED:
        dragging_ = false;
        mouseDown_ = false;
        return 0;
    case WM_MOUSEWHEEL: {
        POINT p{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
        ScreenToClient(hwnd_, &p);
        float x = (float)p.x * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        float y = (float)p.y * 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
        int delta = GET_WHEEL_DELTA_WPARAM(wp);
        if (PointIn(layout_.panel, x, y) && current_ >= 0) {
            auto rows = BuildBasicRows();
            float content = rows.size() * 38.0f;
            float maxScroll = std::max(0.0f, content - RH(layout_.metaArea));
            panelScroll_ = ClampF(panelScroll_ - (float)delta / 120.0f * 54.0f, 0.0f, maxScroll);
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        if (PointIn(layout_.strip, x, y) && !files_.empty()) {
            int step = delta > 0 ? -3 : 3;
            stripBrowsing_=true;
            layout_.thumbFirst=ClampI(layout_.thumbFirst+step,0,int(files_.size())-1);
            ArrangeStrip(false);
            hotThumb_=ThumbAt(x,y);
            RequestVisibleThumbs();
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        if (PointIn(layout_.viewport, x, y) && image_) {
            float factor = std::pow(1.22f, (float)delta / 120.0f);
            ZoomAt(x - layout_.viewport.left, y - layout_.viewport.top, factor);
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        return 0;
    }
    case WM_KILLFOCUS: CancelBinding(); break;
    case WM_SYSKEYDOWN:
    case WM_KEYDOWN:
        if(HandleShortcut(int(wp),(lp&(1L<<30))!=0))return 0;
        break;
    case WM_DROPFILES: {
        HDROP drop = (HDROP)wp;
        UINT n = DragQueryFileW(drop, 0xFFFFFFFF, nullptr, 0);
        if (n > 0) {
            wchar_t buf[4096];
            if (DragQueryFileW(drop, 0, buf, 4096)) OpenPath(buf);
        }
        DragFinish(drop);
        return 0;
    }
    case WM_APP_DECODE_DONE: {
        auto *m = (DecodeMsg *)lp;
        OnDecodeDone(m);
        delete m;
        InvalidateRect(hwnd_, nullptr, FALSE);
        return 0;
    }
    case WM_APP_THUMB_DONE: {
        auto *m = (ThumbMsg *)lp;
        OnThumbDone(m);
        delete m;
        return 0;
    }
    case WM_APP_SCAN_DONE: {
        auto *m = (ScanMsg *)lp;
        OnScanDone(m);
        delete m;
        InvalidateRect(hwnd_, nullptr, FALSE);
        return 0;
    }
    case WM_CLOSE: {
        SaveWindowGeometry(cfg_, hwnd_);
        cfg_.lastFolder = root_;
        cfg_.Save(configPath_);
        DestroyWindow(hwnd_);
        return 0;
    }
    case WM_DESTROY:
        scanning_ = false;
        ++scanGen_;
        scanner_.Stop();
        thumbWorker_.Stop();
        for(auto &worker:prefetchWorkers_)worker.Stop();
        decodeWorker_.Stop();
        KillTimer(hwnd_, 1);
        KillTimer(hwnd_, 2);
        KillTimer(hwnd_, 3);
        KillTimer(hwnd_, 4);
        KillTimer(hwnd_, 7);
        KillTimer(hwnd_, 8);
        PostQuitMessage(0);
        return 0;
    default:
        break;
    }
    return DefWindowProcW(hwnd_, msg, wp, lp);
}

void App::OnPaint() {
    GraphicsLock displayLock(GraphicsGate());
    PAINTSTRUCT ps;
    BeginPaint(hwnd_, &ps);
    if (!ren_.BeginDraw()) {
        EndPaint(hwnd_, &ps);
        return;
    }
    UpdateLayout();
    ren_.Fill(layout_.client, theme.bg);
    PaintViewport();
    PaintTop();
    const int unkept = UnkeptCount();
    PaintPanel(unkept);
    PaintStrip(int(files_.size()) - unkept);
    HRESULT hr = ren_.EndDraw();
    EndPaint(hwnd_, &ps);
    if (hr == D2DERR_RECREATE_TARGET) {
        ReleaseHistPaths();
        ReleaseGpuBitmaps();
        if(image_ && image_->texture){
            image_.reset(); cache_.Clear();ReloadCurrent();
        }
        for (auto &kv : thumbBmps_) SafeRelease(kv.second);
        thumbBmps_.clear();
        thumbBmpLru_.clear();
        InvalidateRect(hwnd_, nullptr, FALSE);
    }
}

void App::UpdateLayout() {
    D2D1_SIZE_F sz = ren_.Size();
    if (sz.width <= 1.0f || sz.height <= 1.0f) {
        RECT rc{};
        GetClientRect(hwnd_, &rc);
        float dpi = (float)std::max<UINT>(96, ren_.Dpi());
        sz = D2D1::SizeF((float)(rc.right - rc.left) * 96.0f / dpi,
                         (float)(rc.bottom - rc.top) * 96.0f / dpi);
    }
    float w = std::max(640.0f, sz.width);
    float h = std::max(480.0f, sz.height);
    Layout &L = layout_;
    int keepFirst = L.thumbFirst;
    auto frames=std::move(L.frames);
    L = Layout{};
    L.frames=std::move(frames);
    L.thumbFirst = keepFirst;
    L.client = D2D1::RectF(0, 0, w, h);
    L.top = D2D1::RectF(0, 0, w, kTopH);
    float panelW = std::min(kPanelW, std::max(300.0f, w * 0.30f));
    L.panel = D2D1::RectF(w - panelW, kTopH, w, h);
    float stripTop = h - 8.0f - kStripH;
    L.strip = D2D1::RectF(8.0f, stripTop, w - panelW - 8.0f, h - 8.0f);
    L.viewport = D2D1::RectF(0, kTopH, w - panelW, stripTop - 2.0f);
    L.pad = 14.0f;

    L.thumbH = 64.0f;
    L.thumbGap = 10.0f;

    L.btnClose = D2D1::RectF(10, 14, 30, 38);
    L.btnMin = D2D1::RectF(30, 14, 50, 38);
    L.btnMax = D2D1::RectF(50, 14, 70, 38);
    L.zoomPill = D2D1::RectF(w-78, 13, w-16, 39);
    for(int i=0;i<6;++i){
        float x=162.f+i*50.f;
        L.menus[i]=D2D1::RectF(x,11,x+48,41);
    }

    float px0 = L.panel.left + 16.0f;
    float px1 = L.panel.right - 16.0f;
    float bottom = L.panel.bottom - 12.0f;
    const float buttonMid = (px0 + px1) * 0.5f;
    L.keep = D2D1::RectF(px0, bottom - 36, buttonMid - 4, bottom);
    L.remove = D2D1::RectF(buttonMid + 4, bottom - 36, px1, bottom);
    L.bulk = D2D1::RectF(px0, bottom - 76, px1, bottom - 44);
    float starTop = L.bulk.top - 32;
    L.actions = D2D1::RectF(px0, starTop, px1, bottom);
    for (int i = 0; i < 5; ++i) {
        L.rating[i] = D2D1::RectF(px0 + 38.0f + i * 28.0f, starTop + 1.0f,
                                  px0 + 38.0f + i * 28.0f + 24.0f, starTop + 23.0f);
    }

    L.histCard = D2D1::RectF(px0, L.panel.top + 68.0f, px1, L.panel.top + 216.0f);
    L.exposureCard = D2D1::RectF(px0, L.histCard.bottom + 38.0f, px1,
                                 L.histCard.bottom + (cfg_.exposureCount()>2?142.f:cfg_.exposureCount()?90.f:0.f));
    L.metaCard = D2D1::RectF(px0, L.exposureCard.bottom + 34, px1, starTop - 12);
    L.metaArea = D2D1::RectF(px0+13,L.metaCard.top+8,px1-13,L.metaCard.bottom-8);

    ArrangeStrip(!stripBrowsing_);
    float mid = (L.viewport.top + L.viewport.bottom) * 0.5f;
    L.chevL = D2D1::RectF(L.viewport.left + 14, mid - 18, L.viewport.left + 50, mid + 18);
    L.chevR = D2D1::RectF(L.viewport.right - 50, mid - 18, L.viewport.right - 14, mid + 18);
}

D2D1_RECT_F App::Layout::ThumbRect(int k) const {
    return frames[k];
}

// One geometry list drives rendering, mouse hits, scrolling and prefetch.
// Unknown sizes use 3:2 until the oriented embedded preview is available.
void App::ArrangeStrip(bool follow) {
    auto& l=layout_;
    auto& frames=l.frames;
    frames.clear();
    const int n=int(files_.size());
    const float gap=l.thumbGap;
    const float cx=(l.viewport.left+l.viewport.right)*.5f;
    const float cy=(l.strip.top+l.strip.bottom)*.5f;
    l.strip.left=l.viewport.left+8;
    l.strip.right=l.viewport.right-8;
    if(!n){
        l.thumbFirst=l.thumbCount=0;
        l.strip.left=cx-93; l.strip.right=cx+93;
        return;
    }
    const float left=l.strip.left+kStripLead, right=l.strip.right-kStripTail;
    const float budget=std::max(1.f,right-left);
    const float maxWidth=std::max(1.f,2*(cx-left));
    auto size=[&](int i){
        const auto it=thumbs_.find(files_[i].path);
        float aspect=1.5f;
        if(it!=thumbs_.end() && it->second && it->second->w>0 && it->second->h>0)
            aspect=float(it->second->w)/it->second->h;
        const float w=std::min(maxWidth,aspect*l.thumbH);
        return D2D1::SizeF(w,w/aspect);
    };
    auto append=[&](float x,D2D1_SIZE_F sz){
        frames.push_back(D2D1::RectF(x,cy-sz.height*.5f,x+sz.width,cy+sz.height*.5f));
    };
    // Anchor to the main image axis, not the midpoint of the asymmetric
    // lane. Only measure neighbours which can reach the visible strip.
    const bool center=follow && current_>=0 && current_<n;
    const int anchor=center?current_:ClampI(l.thumbFirst,0,n-1);
    const auto selected=size(anchor);
    const float origin=center?std::max(left,cx-selected.width*.5f):left;
    int first=anchor, end=anchor+1;
    append(origin,selected);
    auto fillLeft=[&](){
        while(first>0 && frames.back().left-gap>left){
            auto prev=size(first-1);
            float x=frames.back().left-gap-prev.width;
            if(!center && x<left-.001f)break;
            append(x,prev);
            --first;
        }
        std::reverse(frames.begin(),frames.end());
    };
    fillLeft();
    // At the start, pin the first image instead of reserving empty slots.
    if(first==0 && frames.front().left>left){
        const float offset=frames.front().left-left;
        for(auto& r:frames){r.left-=offset;r.right-=offset;}
    }
    while(end<n && frames.back().right+gap<right){
        auto next=size(end);
        float x=frames.back().right+gap;
        if(!center && x+next.width>right+.001f)break;
        append(x,next);
        ++end;
    }
    // At the end, pin the last image and fill backwards. Keep the same
    // ordering for drawing, hit tests and requests.
    if(end==n && frames.back().right<right){
        const float offset=right-frames.back().right;
        for(auto& r:frames){r.left+=offset;r.right+=offset;}
        std::reverse(frames.begin(),frames.end());
        fillLeft();
    }
    // Leave the selection fixed. Fit whole thumbnails on each side using
    // 6..14 DIP gaps. Only the outermost candidate can cross each limit.
    const bool compact=first==0 && end==n && frames.back().right-frames.front().left<=budget;
    if(center && !compact){
        const int pivot=anchor-first;
        auto fit=[&](int dir,int count,float bound){
            if(!count)return false;
            auto slack=[&](){
                const auto& edge=frames[pivot+dir*count];
                return dir<0 ? edge.left-bound : bound-edge.right;
            };
            const bool drop=slack() < -4.f*count;
            if(drop)--count;
            if(count){
                const float adjust=std::min(4.f,slack()/count);
                for(int i=1;i<=count;++i){
                    auto& box=frames[pivot+i*dir];
                    box.left+=dir*i*adjust;
                    box.right+=dir*i*adjust;
                }
            }
            return drop;
        };
        if(fit(1,end-anchor-1,right))frames.pop_back();
        if(fit(-1,pivot,left)){
            frames.erase(frames.begin());
            ++first;
        }
    }
    // Keep the glass compact for small folders and free wheel browsing.
    if(!center || compact){
        const float used=frames.back().right-frames.front().left;
        const float inset=std::max(0.f,(budget-used)*.5f);
        l.strip.left+=inset;
        l.strip.right-=inset;
        const float offset=l.strip.left+kStripLead-frames.front().left;
        for(auto& r:frames){r.left+=offset;r.right+=offset;}
    }
    l.thumbFirst=first;
    l.thumbCount=int(frames.size());
}

void App::DrawPill(const D2D1_RECT_F &r, const std::wstring &label, const D2D1_COLOR_F &bg,
                   const D2D1_COLOR_F &fg) {
    ren_.FillRound(r, 9.0f, bg);
    ren_.StrokeRound(r,9,D2D1::ColorF(0xffffff,.08f));
    ren_.TextCenter(r, FitText(ren_, label, Renderer::F10, RW(r) - 8.0f), Renderer::F10, fg);
}


void App::ConfigureHardware() {
    cores_=PhysicalCoreCount();
    MEMORYSTATUSEX m{}; m.dwLength=sizeof m;
    ramMB_=GlobalMemoryStatusEx(&m)?int(m.ullTotalPhys>>20):0;
    vramMB_=0;
    if(PreferCuda())vramMB_=int(GetCudaInfo().vramMB);
    else if(auto dev=ComputeDevice()){
        IDXGIDevice *dx=nullptr;
        IDXGIAdapter *adapter=nullptr;
        DXGI_ADAPTER_DESC desc{};
        if(SUCCEEDED(dev->QueryInterface(IID_PPV_ARGS(&dx))) &&
           SUCCEEDED(dx->GetAdapter(&adapter)) && SUCCEEDED(adapter->GetDesc(&desc)))
            vramMB_=int(desc.DedicatedVideoMemory>>20);
        SafeRelease(adapter);
        SafeRelease(dx);
    }
    if(!cfg_.autoHardware)return;
    cfg_.cuda=GpuAvailable();
    int budget=cfg_.EffectiveCacheMB();
    bool small=cores_<6 || ramMB_<12000 || budget<2048 || !cfg_.cuda || vramMB_<2048;
    bool large=!small && cores_>=10 && ramMB_>=24000 && vramMB_>=6000 && budget>=4096;
    cfg_.gpuBitmapCache=small?2:large?5:3;
    cfg_.thumbThreads=ClampI(cores_/3,1,large?4:small?2:3);
    cfg_.prefetchAhead=small?1:large?3:2;
    cfg_.prefetchBehind=small?0:1;
    cfg_.prefetch=budget>=768 && cores_>=4;
}

void App::ShowHardware(){
    auto number=[](int n){return std::to_wstring(n);};
    std::wstring gpu=PreferCuda()?GetCudaInfo().name:ComputeDevice()?ComputeName():L"未检测到可用的 GPU 后端";
    std::wstring backend=!cfg_.cuda||!GpuAvailable()?L"CPU":PreferCuda()?L"CUDA":L"DirectCompute";
    std::wstring msg=L"物理核心   "+number(cores_)+L" 核       系统内存   "+number(ramMB_)+L" MB\n"+
        L"显卡   "+gpu+L"\n专用显存   "+(vramMB_?number(vramMB_)+L" MB":L"共享或未知")+
        L"\n\n首选解码   "+backend+L"    "+(cfg_.autoHardware?L"自动":L"手动")+
        L"\n内存缓存   "+number(int(cache_.Limit()>>20))+L" MB       显示缓存   "+number(cfg_.gpuBitmapCache)+L" 张"+
        L"\n缩略图   "+number(cfg_.thumbThreads)+L" 线程       预取   "+
        (cfg_.prefetch?number(maxSlots)+L" 线程池 · 基础前 "+number(cfg_.prefetchAhead)+L" / 后 "+number(cfg_.prefetchBehind):L"关闭")+
        L"\n\n实际解码引擎随格式和算法变化，详见照片信息。";
    MessageBoxW(hwnd_,msg.c_str(),L"本机硬件与当前设置",MB_OK);
}

void App::RestoreSettings(bool all){
    int oldThreads=cfg_.thumbThreads;
    if(all){
        DisarmBulkDelete();
        if(!cfg_.icc)ren_.ToggleProfile();
        cfg_=Config{};
        cfg_.path=configPath_;
        lockedGain_=0;
        panelScroll_=0;
        FitView();
        BuildHistPaths();
    }
    cfg_.autoHardware=true;
    cfg_.cacheMB=0;
    cfg_.crx=false;
    cfg_.xtrans=false;
    ConfigureHardware();
    ResetPrefetch();
    cache_.SetLimit(size_t(cfg_.EffectiveCacheMB())<<20);
    ReleaseGpuBitmaps();
    if(oldThreads!=cfg_.thumbThreads){
        thumbWorker_.Start(hwnd_,cfg_.thumbThreads);
        thumbPending_.clear();
        RequestVisibleThumbs();
    }
    SaveConfig();
    ReloadCurrent();
    Toast(all?L"已恢复初始设置，评分和保留标记不变":L"已应用本机推荐设置");
}

HMENU App::BuildMenu(int group){
    HMENU menu=CreatePopupMenu();
    if(!menu)return nullptr;
    auto add=[&](int id,const std::wstring& label,bool checked=false,bool enabled=true){
        auto text=label;
        auto hot=ShortcutText(id);
        if(!hot.empty())text+=L"\t"+hot;
        AppendMenuW(menu,MF_STRING|(checked?MF_CHECKED:0)|(enabled?0:MF_GRAYED),id,text.c_str());
    };
    auto line=[&](){AppendMenuW(menu,MF_SEPARATOR,0,nullptr);};
    bool file=current_>=0 && current_<(int)files_.size();
    bool ready=file && image_ && imagePath_==CurrentPath() && !loading_;
    bool gpu=cfg_.cuda && GpuAvailable();
    switch(group){
    case 0:
        add('O',L"打开文件夹…");
        line();
        add(EXIT_APP,L"退出");
        break;
    case 1:
        add(VK_LEFT,L"上一张",false,current_>0);
        add(VK_RIGHT,L"下一张",false,file&&current_+1<(int)files_.size());
        line();
        add('Z',L"100% / 适应窗口",image_&&!fit_,!!image_);
        add(VK_ADD,L"放大",false,!!image_);
        add(VK_SUBTRACT,L"缩小",false,!!image_);
        line();
        add(HIST,L"显示直方图",cfg_.histogram);
        add(0,L"双击切换缩放 · 滚轮缩放 · 拖动平移",false,false);
        break;
    case 2:{
        TagInfo tag=file?tags_.Get(CurrentPath()):TagInfo{};
        add(KEEP_PHOTO,L"保留当前照片",tag.keep,file);
        line();
        for(int i=5;i>=1;--i)add('0'+i,std::to_wstring(i)+L" 星",tag.rating==i,file);
        add('0',L"清除评分",false,file&&tag.rating>0);
        line();
        add(VK_DELETE,L"当前照片移入回收站",false,file);
        int count=UnkeptCount();
        bool armed=bulkArmed_ && GetTickCount64()<bulkDeadline_ && !bulkTargets_.empty();
        add(BULK,(armed?L"再次确认移入回收站  ":L"未保留照片移入回收站…  ")+
            std::to_wstring(armed?bulkTargets_.size():count)+L" 张",false,armed||count>0);
        break;
    }
    case 3:{
        add(GPU,L"GPU 解码",gpu,GpuAvailable()||cfg_.cuda);
        add('D',L"去马赛克",cfg_.demosaic);
        add('S',L"捕获锐化",cfg_.sharpen);
        line();
        add(CYCLE_QUALITY,L"切换去马赛克算法",false,cfg_.demosaic);
        for(int q:{11,13,14,12,4,3,2,0}){
            if(q==14&&(!gpu||PreferCuda()))continue;
            std::wstring name=QualityName(q);
            if((q==11||q==13)&&gpu)name+=PreferCuda()?L"  (CUDA)":L"  (DirectCompute)";
            add(QUALITY+q,name,cfg_.demosaicQuality==q,cfg_.demosaic&&(q!=13||gpu));
        }
        line();
        add('U',L"CR3 显存直连（实验）",gpu&&cfg_.crx,gpu&&bool(ComputeDevice()));
        add('X',L"X-Trans GPU（实验）",gpu&&cfg_.xtrans,gpu);
        break;
    }
    case 4:
        add(AGX,L"AgX",cfg_.tone==1);
        add(CURVE,L"RawLens 曲线",cfg_.tone==0);
        add('T',L"切换色调映射");
        add('L',L"锁定当前 AgX 增益",lockedGain_!=0,lockedGain_||(ready&&cfg_.tone==1&&!image_->cfa));
        line();
        add(CAMERA,L"内置相机矩阵",cfg_.colorMode==0);
        add(EMBEDDED,L"优先嵌入矩阵",cfg_.colorMode==1);
        add('C',L"切换相机矩阵");
        add('P',L"优先本机 Adobe Standard DCP",cfg_.dcp,cfg_.tone==1);
        line();
        add('I',L"使用显示器 ICC 配置",cfg_.icc);
        break;
    case 5:
        {
            HMENU keys=CreatePopupMenu();
            const wchar_t* groups[]={L"查看与翻图",L"筛选与评分",L"解码与色彩",L"文件与菜单"};
            for(int g=0;g<4;g++){
                HMENU sub=CreatePopupMenu();
                for(int i=0;i<countKeys;i++)if(shortcuts[i].group==g){
                    auto label=std::wstring(shortcuts[i].name)+L"\t"+Config::KeyLabel(KeyAt(i));
                    AppendMenuW(sub,MF_STRING,CAPTURE_KEY+i,label.c_str());
                }
                AppendMenuW(keys,MF_POPUP,UINT_PTR(sub),groups[g]);
            }
            AppendMenuW(keys,MF_SEPARATOR,0,nullptr);
            AppendMenuW(keys,MF_STRING,RESET_KEYS,L"恢复默认快捷键");
            AppendMenuW(menu,MF_POPUP,UINT_PTR(keys),L"自定义快捷键");
        }
        add(2038,L"自定义 EXIF 信息…");
        add(SHOW_AF,L"显示对焦点",cfg_.showFocus);
        add(FOLLOW_AF,L"放大后翻图跟随对焦点（100%）",cfg_.followFocus);
        line();
        add(INFO,L"本机硬件与当前设置…");
        add(AUTO_HW,L"应用本机推荐性能设置",cfg_.autoHardware);
        add(PREFETCH,L"预取相邻照片",cfg_.prefetch);
        line();
        add(RESET,L"一键恢复初始设置");
        break;
    }
    return menu;
}

static const wchar_t* menuNames[]={L"文件",L"查看",L"筛选",L"解码",L"色彩",L"设置"};

namespace {
thread_local HMENU activeSettings;
thread_local std::function<int(int)> toggleSetting;
int settingAt(HMENU menu,POINT pt){
    for(int i=0;i<GetMenuItemCount(menu);++i){
        if(auto sub=GetSubMenu(menu,i)){
            int id=settingAt(sub,pt);
            if(id)return id;
        }else{
            RECT r{};
            if(GetMenuItemRect(nullptr,menu,i,&r)&&PtInRect(&r,pt))
                return GetMenuItemID(menu,i);
        }
    }
    return 0;
}
void refreshChecks(HMENU menu){
    for(int i=0;i<GetMenuItemCount(menu);++i){
        if(auto sub=GetSubMenu(menu,i))refreshChecks(sub);
        else{
            int id=GetMenuItemID(menu,i);
            int on=toggleSetting(-id);
            if(on>=0)CheckMenuItem(menu,i,MF_BYPOSITION|(on?MF_CHECKED:MF_UNCHECKED));
        }
    }
}
LRESULT CALLBACK settingsFilter(int code,WPARAM w,LPARAM l){
    auto msg=reinterpret_cast<MSG*>(l);
    if(code==MSGF_MENU && activeSettings && msg->message==WM_LBUTTONUP){
        int id=settingAt(activeSettings,msg->pt);
        if(id>0&&toggleSetting(id)>=0){
            refreshChecks(activeSettings);
            auto popup=WindowFromPoint(msg->pt);
            if(popup)InvalidateRect(popup,nullptr,FALSE);
            return TRUE;
        }
    }
    return CallNextHookEx(nullptr,code,w,l);
}
}
void App::ShowMenu(int group){
    if(menuOpen_!=-1)return;
    HMENU menu=group==6?CreatePopupMenu():BuildMenu(group);
    if(!menu)return;
    if(group==6)for(int i=0;i<6;++i)
        AppendMenuW(menu,MF_POPUP,UINT_PTR(BuildMenu(i)),menuNames[i]);
    MenuSkin skin(ren_.Dpi());
    skin.apply(menu);
    menuOpen_=group;
    InvalidateRect(hwnd_,nullptr,FALSE);
    UpdateWindow(hwnd_);
    auto r=layout_.menus[group==6?0:group];
    float scale=ren_.Dpi()/96.f;
    POINT pt{LONG(r.left*scale),LONG((r.bottom+5)*scale)};
    ClientToScreen(hwnd_,&pt);
    auto original=CurrentPath();
    HHOOK hook=nullptr;
    if(group==5||group==6){
        activeSettings=group==5?menu:GetSubMenu(menu,5);
        toggleSetting=[this](int action)->int{
            int id=abs(action);
            if((id<2000||id>2037)&&id!=SHOW_AF&&id!=FOLLOW_AF&&id!=PREFETCH)return -1;
            if(action>0){Execute(id);return 1;}
            if(id==SHOW_AF)return cfg_.showFocus;
            if(id==FOLLOW_AF)return cfg_.followFocus;
            if(id==PREFETCH)return cfg_.prefetch;
            return id<2035?int(cfg_.visible(id-2000)):-1;
        };
        hook=SetWindowsHookExW(WH_MSGFILTER,settingsFilter,nullptr,GetCurrentThreadId());
    }
    int cmd=TrackPopupMenuEx(menu,TPM_RETURNCMD|TPM_NONOTIFY|TPM_LEFTALIGN,pt.x,pt.y,hwnd_,nullptr);
    if(hook)UnhookWindowsHookEx(hook);
    activeSettings=nullptr;toggleSetting={};
    DestroyMenu(menu);
    menuOpen_=-1;
    ClearHover();
    InvalidateRect(hwnd_,nullptr,FALSE);
    if(cmd && original==CurrentPath())Execute(cmd);
}

int App::KeyAt(int i)const{
    if(cfg_.bindings[i]>=0)return cfg_.bindings[i];
    return i==0?cfg_.keepKey:i==1?cfg_.zoomKey:shortcuts[i].initial;
}
std::wstring App::ShortcutText(int cmd,bool first)const{
    std::wstring names;
    for(int i=0;i<countKeys;i++)if(shortcuts[i].command==cmd && KeyAt(i)){
        if(!names.empty())names+=L" / ";
        names+=Config::KeyLabel(KeyAt(i));
        if(first)break;
    }
    return names;
}
void App::CancelBinding(){
    if(captureSlot_<0)return;
    captureSlot_=-1;
    toastUntil_=0;
    InvalidateRect(hwnd_,nullptr,FALSE);
}
bool App::HandleShortcut(int key,bool repeat){
    if(key==VK_SHIFT||key==VK_CONTROL||key==VK_MENU||key==VK_LWIN||key==VK_RWIN)
        return captureSlot_>=0;
    if(GetKeyState(VK_LWIN)<0 || GetKeyState(VK_RWIN)<0)return false;
    int chord=key|(GetKeyState(VK_CONTROL)<0?Ctrl:0)|(GetKeyState(VK_SHIFT)<0?Shift:0)|(GetKeyState(VK_MENU)<0?Alt:0);
    if(captureSlot_>=0){
        if(repeat)return true;
        int slot=captureSlot_;
        CancelBinding();
        if(key==VK_ESCAPE){Toast(L"已取消设置");return true;}
        if(key==VK_PROCESSKEY || key==VK_PACKET || key<=0 || key>254){Toast(L"该按键不可用");return true;}
        for(int i=0;i<countKeys;i++)if(slot!=i && KeyAt(i)==chord){
            auto msg=Config::KeyLabel(chord)+L" 已用于「"+shortcuts[i].name+L"」。是否交换两个功能的快捷键？";
            if(MessageBoxW(hwnd_,msg.c_str(),L"快捷键冲突",MB_YESNO|MB_DEFBUTTON2|MB_ICONQUESTION)!=IDYES)return true;
            cfg_.bindings[i]=KeyAt(slot);
            break;
        }
        cfg_.bindings[slot]=chord;
        SaveConfig();
        Toast(std::wstring(shortcuts[slot].name)+L"    "+Config::KeyLabel(chord));
        return true;
    }
    for(int i=0;i<countKeys;i++)if(KeyAt(i)==chord){
        auto cmd=shortcuts[i].command;
        if(!repeat||cmd==VK_LEFT||cmd==VK_RIGHT||cmd==VK_ADD||cmd==VK_SUBTRACT)Execute(cmd);
        return true;
    }
    // A physical + often requires Shift on the main keyboard.
    if(chord==(Shift|VK_OEM_PLUS) && KeyAt(9)==VK_OEM_PLUS){Execute(VK_ADD);return true;}
    // Handle the system default even when Exit was reassigned.
    return chord==(Alt|VK_F4);
}

static void drawPanelGlass(Renderer& ren_,D2D1_RECT_F r,D2D1_COLOR_F tint,bool plot){
    using D2D1::ColorF;
    constexpr float radius=19.f;
    auto inset=[&](float d,float dy=0.f){
        return D2D1::RectF(r.left+d,r.top+d+dy,r.right-d,r.bottom-d+dy);
    };
    ren_.FillRound(inset(-2,3),radius+2,ColorF(0,.09f));
    ren_.FillRound(inset(-.5f,1.5f),radius+.5f,ColorF(0,.21f));
    ren_.FillRound(r,radius,ColorF(0x10131b,.72f));
    ren_.Gradient(plot?Renderer::GlassPlot:Renderer::GlassTint,r,radius,{
        {0,Alpha(tint,plot?.27f:.49f)},{.26f,ColorF(0x374458,plot?.17f:.36f)},
        {.56f,ColorF(0x212635,.41f)},{.84f,Alpha(tint,plot?.16f:.33f)},
        {1,ColorF(0x4d4960,plot?.12f:.24f)}},true);
    ren_.Reflection(Renderer::Sky,r,radius);
    ren_.Reflection(Renderer::Violet,r,radius);
    ren_.Gradient(Renderer::GlassSheen,r,radius,{
        {0,ColorF(0xf3faff,.06f)},{.18f,ColorF(0xdceaff,.018f)},
        {.64f,ColorF(0,.065f)},{.91f,ColorF(0,.11f)},
        {1,ColorF(0xa4caff,.05f)}});
    ren_.Reflection(Renderer::Pearl,r,radius);
    ren_.Gradient(Renderer::InnerEdge,inset(1),radius-1,{
        {0,ColorF(0xcbecff,.24f)},{.22f,ColorF(0xffffff,.02f)},
        {.53f,ColorF(0,.17f)},{.83f,ColorF(0x9ebaff,.05f)},
        {1,ColorF(0xe2dfff,.2f)}},false,true);
    ren_.Gradient(Renderer::GlassEdge,r,radius,{
        {0,ColorF(0xf9fdff,.79f)},{.16f,ColorF(0xc7eaff,.32f)},
        {.38f,ColorF(0xe9f0ff,.09f)},{.64f,ColorF(0xffffff,.12f)},
        {.89f,ColorF(0xb7baf9,.30f)},{1,ColorF(0xf4ebff,.63f)}},false,true);
}

#include "exif_panel.h"

void App::Execute(int cmd){
    if(cmd==2038){
        auto r=layout_.menus[5];
        float scale=ren_.Dpi()/96.f;
        POINT pt{LONG(r.left*scale),LONG((r.bottom+5)*scale)};
        ClientToScreen(hwnd_,&pt);
        ExifPanel::open(hwnd_,pt,ren_.Dpi(),PreviewTint(current_,0x3c475f),[this](int id){
            if(id)Execute(id);
            return cfg_.hiddenExif;
        });
        return;
    }
    if(cmd>=2000 && cmd<=2037){
        if(cmd<2035)cfg_.hiddenExif^=1ull<<(cmd-2000);
        else if(cmd==2035)cfg_.hiddenExif=0;
        else if(cmd==2036)cfg_.hiddenExif=(1ull<<35)-1;
        else cfg_.hiddenExif=Config::defaults^(cfg_.showFocus?16ull:0ull);
        panelScroll_=0;
        SaveConfig();
        UpdateLayout();
        InvalidateRect(hwnd_,nullptr,FALSE);
        return;
    }
    if(cmd>=CAPTURE_KEY && cmd<CAPTURE_KEY+countKeys){
        Toast(std::wstring(L"请按下新快捷键 · ")+shortcuts[cmd-CAPTURE_KEY].name+L"  （Esc 取消）",30000);
        captureSlot_=cmd-CAPTURE_KEY;
        return;
    }
    if(cmd==RESET_KEYS){
        cfg_.bindings.fill(-1);cfg_.keepKey='Q';cfg_.zoomKey='Z';
        SaveConfig();Toast(L"已恢复默认快捷键");return;
    }
    if(cmd==OPEN_MENUS){ShowMenu(6);return;}
    if(cmd>=QUALITY && cmd<=QUALITY+14){SetQuality(cmd-QUALITY);return;}
    switch(cmd){
    case SHOW_AF:
        cfg_.showFocus=!cfg_.showFocus;SaveConfig();
        if(cfg_.showFocus && image_ && image_->exif.focus.empty())Toast(L"未记录可用的对焦位置");
        InvalidateRect(hwnd_,nullptr,FALSE);return;
    case FOLLOW_AF:
        cfg_.followFocus=!cfg_.followFocus;SaveConfig();return;
    case EXIT_APP: PostMessageW(hwnd_,WM_CLOSE,0,0);return;
    case KEEP_PHOTO: DoKeep();return;
    case CYCLE_QUALITY: CycleQuality();return;
    case GPU: ToggleGpu();return;
    case BULK: DoDeleteAll();return;
    case AUTO_HW: RestoreSettings(false);return;
    case RESET: RestoreSettings(true);return;
    case INFO: ShowHardware();return;
    case PREFETCH:
        cfg_.autoHardware=false;
        cfg_.prefetch=!cfg_.prefetch;
        if(loading_ && prefetchPending_.count(CacheKeyFor(CurrentPath(),Options()))){
            // The current image may have been delegated to a prefetch slot.
            ResetPrefetch();
            FireDebouncedDecode();
        }else{
            ResetPrefetch();
            SchedulePrefetch();
        }
        SaveConfig();return;
    case HIST:
        cfg_.histogram=!cfg_.histogram;
        BuildHistPaths();SaveConfig();InvalidateRect(hwnd_,nullptr,FALSE);return;
    case AGX: case CURVE: if(cfg_.tone!=(cmd==AGX))ToggleTone();return;
    case CAMERA: case EMBEDDED: if(cfg_.colorMode!=(cmd==EMBEDDED))ToggleColorMode();return;
    }
    // Keyboard and menu selections share the same action handlers.
    WPARAM wp=cmd;
    if (wp == VK_UP || wp == VK_LEFT || wp == VK_PRIOR) {
        if (current_ > 0) SelectFile(current_ - 1);
        return;
    }
    if (wp == VK_DOWN || wp == VK_RIGHT || wp == VK_NEXT) {
        if (current_ >= 0 && current_ + 1 < (int)files_.size()) SelectFile(current_ + 1);
        return;
    }
    if (wp == VK_DELETE) { DoDelete(); return; }
    if (wp >= '0' && wp <= '5') { SetRating((int)(wp - '0')); return; }
    if (wp == 'F') { FitView(); InvalidateRect(hwnd_, nullptr, FALSE); return; }
    if (wp == 'Z') {
        if(!fit_) FitView(); else ActualSize();
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    if (wp == VK_OEM_PLUS || wp == VK_ADD) { ZoomAt(RW(layout_.viewport) * 0.5f, RH(layout_.viewport) * 0.5f, 1.25f); InvalidateRect(hwnd_, nullptr, FALSE); return; }
    if (wp == VK_OEM_MINUS || wp == VK_SUBTRACT) { ZoomAt(RW(layout_.viewport) * 0.5f, RH(layout_.viewport) * 0.5f, 0.8f); InvalidateRect(hwnd_, nullptr, FALSE); return; }
    if(wp=='U'){

            if(!cfg_.crx && (!cfg_.cuda || !ComputeDevice())){Toast(L"请先开启 GPU 解码并检查显卡驱动");return;}
            cfg_.crx=!cfg_.crx; SaveConfig();
            Toast(cfg_.crx?L"CR3 显存直连实验模式 · 不支持时回退 CPU":L"CPU 解包");
            ReloadCurrent();return;
        }
    if (wp=='L' || wp=='X' || wp=='I'||wp=='P') {

        if(wp=='I'){
            ren_.ToggleProfile(); cfg_.icc=!cfg_.icc; SaveConfig();
            Toast(ren_.Managed()?L"显示器 ICC 已启用":L"显示使用 sRGB");
            InvalidateRect(hwnd_,nullptr,FALSE);
            return;
        }
        if(wp=='P'){
            if(cfg_.tone!=1){Toast(L"请先在色彩菜单中选择 AgX");return;}
            cfg_.dcp=!cfg_.dcp; SaveConfig();
            Toast(cfg_.dcp?L"优先本机 Adobe Standard，实际配置见右栏":L"关闭外部 DCP");
        }else if(wp=='X'){
            if(!cfg_.cuda||!GpuAvailable()){Toast(L"请先开启 GPU 解码");return;}
            cfg_.xtrans=!cfg_.xtrans; SaveConfig();
            Toast(cfg_.xtrans?L"X-Trans GPU 实验模式":L"X-Trans 使用 LibRaw");
        }else if(lockedGain_){
            lockedGain_=0; Toast(L"AgX 自动测光");
        }else{
            if(loading_||!image_||image_->cfa||cfg_.tone!=1||imagePath_!=CurrentPath()){
                Toast(L"请等待 AgX 主图解码完成");return;
            }
            lockedGain_=ClampI(int(image_->sceneGain*1024+.5f),1024,8192);
            Toast(L"已锁定 AgX 增益，再按 "+ShortcutText('L')+L" 解锁");
        }
        ReloadCurrent();return;
    }
    if (wp == 'D') { ToggleDemosaic(); return; }
    if (wp == 'N' || wp == 'S') { ToggleSharpen(); return; }
    if (wp == 'C') { ToggleColorMode(); return; }
    if (wp == 'T') { ToggleTone(); return; }
    if (wp == 'O') { OpenFolderDialog(); return; }
}

void App::PaintTop() {
    using D2D1::ColorF;
    using D2D1::RectF;
    ren_.Gradient(Renderer::Bar,layout_.top,0,{{0,ColorF(0x303034)},{1,ColorF(0x242427)}});
    ren_.Line(0,.5f,layout_.top.right,.5f,ColorF(0xffffff,.12f));
    ren_.Line(0,kTopH-.5f,layout_.top.right,kTopH-.5f,ColorF(0,.65f));
    bool controls=hot_==HOT_CLOSE||hot_==HOT_MIN||hot_==HOT_MAX;
    auto dot=[&](D2D1_RECT_F r,int id,UINT32 color){
        float x=(r.left+r.right)*.5f,y=26;
        ren_.Circle(x,y+.6f,6.8f,ColorF(0,.38f));
        ren_.Circle(x,y,6.4f,ColorF(color));
        ren_.Circle(x,y,6,ColorF(0xffffff,.14f),false,.7f);
        if(!controls)return;
        auto ink=ColorF(0,.66f);
        if(id==HOT_CLOSE){
            ren_.Line(x-2.6f,y-2.6f,x+2.6f,y+2.6f,ink,1.4f);
            ren_.Line(x-2.6f,y+2.6f,x+2.6f,y-2.6f,ink,1.4f);
        }else if(id==HOT_MIN)ren_.Line(x-3.6f,y,x+3.6f,y,ink,1.4f);
        else{
            ren_.Line(x-3,y,x+3,y,ink,1.4f);
            ren_.Line(x,y-3,x,y+3,ink,1.4f);
        }
    };
    dot(layout_.btnClose,HOT_CLOSE,0xff5f57);
    dot(layout_.btnMin,HOT_MIN,0xfebc2e);
    dot(layout_.btnMax,HOT_MAX,0x28c840);
    ren_.TextCenter(RectF(75,0,153,kTopH),L"RawLens",Renderer::F13,theme.text);
    ren_.Line(156,17,156,35,ColorF(0xffffff,.14f));
    for(int i=0;i<6;++i){
        bool active=menuOpen_==i, hover=hot_==HOT_MENU+i;
        if(active||hover)ren_.FillRound(layout_.menus[i],8,ColorF(0xffffff,active?.21f:.11f));
        ren_.TextCenter(layout_.menus[i],menuNames[i],Renderer::F12,theme.text);
    }
    float end=layout_.zoomPill.left-12;
    if(end>530){
        std::wstring name=L"未打开文件夹",sub=L"文件 › 打开文件夹";
        if(current_>=0 && current_<int(files_.size())){
            name=files_[current_].name;
            sub=FormatInt(current_+1)+L" / "+FormatInt(files_.size())+L"    ·    "+
                UpperExt(name)+L" RAW    ·    "+FormatBytes(files_[current_].size);
        }else if(scanning_){name=L"正在扫描文件夹…";sub=root_;}
        float cx=std::max(std::min(605.f,(475.f+end)*.5f),layout_.top.right*.5f);
        cx=std::min(cx,(475.f+end)*.5f);
        float span=std::min(cx-475,end-cx);
        ren_.TextCenter(RectF(cx-span,5,cx+span,28),FitText(ren_,name,Renderer::F13,span*2),Renderer::F13,theme.text);
        ren_.TextCenter(RectF(cx-span,26,cx+span,46),FitText(ren_,sub,Renderer::F10,span*2),Renderer::F10,theme.dim);
    }
    ren_.FillRound(layout_.zoomPill,13,ColorF(0xffffff,.08f));
    ren_.StrokeRound(layout_.zoomPill,13,ColorF(0xffffff,.13f));
    ren_.TextCenter(layout_.zoomPill,image_?ZoomPercent(zoom_,ren_.Dpi()):L"—",Renderer::F11,theme.text);
}

void App::PaintViewport() {
    ren_.Fill(layout_.viewport, D2D1::ColorF(0x07080A));
    if (image_) {
        PaintImage();
    } else {
        PaintEmpty();
    }
    if (!loadError_.empty()) {
        float w = std::min(520.0f, RW(layout_.viewport) - 80.0f);
        D2D1_RECT_F card = D2D1::RectF(
            layout_.viewport.left + (RW(layout_.viewport) - w) * 0.5f,
            layout_.viewport.top + 80.0f,
            layout_.viewport.left + (RW(layout_.viewport) + w) * 0.5f,
            layout_.viewport.top + 178.0f);
        ren_.FillRound(card, 10.0f, D2D1::ColorF(0x241417, 0.96f));
        ren_.StrokeRound(card, 10.0f, Alpha(theme.red, 0.55f));
        ren_.Text(D2D1::RectF(card.left + 16, card.top + 12, card.right - 16, card.top + 34),
                  L"解码失败", Renderer::F13, theme.red);
        ren_.Text(D2D1::RectF(card.left + 16, card.top + 38, card.right - 16, card.bottom - 10),
                  loadError_, Renderer::F11, theme.dim);
    }
    if (loading_) PaintLoadingOverlay();
    if (current_ >= 0 && files_.size() > 1) {
        auto drawChev = [&](const D2D1_RECT_F &r, bool right, bool hover) {
            float cx = (r.left + r.right) * 0.5f;
            float cy = (r.top + r.bottom) * 0.5f;
            ren_.Circle(cx, cy, 17.0f, hover ? D2D1::ColorF(0x454548,.90f) : D2D1::ColorF(0x17171b, 0.60f),
                        true);
            ren_.Circle(cx, cy, 17.0f, D2D1::ColorF(0xffffff,hover?.65f:.30f), false, 1.0f);
            float d = right ? 1.0f : -1.0f;
            ren_.Line(cx - 3.0f * d, cy - 6.0f, cx + 3.0f * d, cy, theme.text,
                      1.7f);
            ren_.Line(cx + 3.0f * d, cy, cx - 3.0f * d, cy + 6.0f, theme.text,
                      1.7f);
        };
        drawChev(layout_.chevL, false, hot_ == HOT_CHEV_L);
        drawChev(layout_.chevR, true, hot_ == HOT_CHEV_R);
    }
    PaintToast();
}

void App::PaintImage() {
    ID2D1Bitmap *bmp = EnsureCurrentBitmap();
    if (!bmp || !image_) return;
    float dpiScale = (float)std::max<UINT>(96, ren_.Dpi()) / 96.0f;
    float effective = zoom_ * dpiScale;
    bool usePreview = effective < 0.45f && EnsurePreviewBitmap();
    float vx = layout_.viewport.left + RW(layout_.viewport) * 0.5f;
    float vy = layout_.viewport.top + RH(layout_.viewport) * 0.5f;
    float dw = image_->w * zoom_;
    float dh = image_->h * zoom_;
    D2D1_RECT_F dst = D2D1::RectF(vx - cx_ * zoom_, vy - cy_ * zoom_,
                                  vx - cx_ * zoom_ + dw, vy - cy_ * zoom_ + dh);
    D2D1_RECT_F src;
    D2D1_BITMAP_INTERPOLATION_MODE mode = D2D1_BITMAP_INTERPOLATION_MODE_LINEAR;
    if (usePreview && previewBmp_) {
        bmp = previewBmp_;
        src = D2D1::RectF(0, 0, (float)image_->previewW, (float)image_->previewH);
    } else {
        src = D2D1::RectF(0, 0, (float)image_->w, (float)image_->h);
        // 物理 1:1 时用最近邻并吸附到像素网格，避免双线性造成整幅发虚。
        if (std::fabs(effective - 1.0f) < 0.01f) {
            mode = D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR;
            float left = std::round(dst.left * dpiScale) / dpiScale;
            float top = std::round(dst.top * dpiScale) / dpiScale;
            dst = D2D1::RectF(left, top, left + (float)image_->w / dpiScale,
                              top + (float)image_->h / dpiScale);
        }
    }
    ren_.PushClip(layout_.viewport);
    ren_.DrawBitmap(bmp, dst, src, 1.0f, mode);
    if(cfg_.showFocus && imagePath_==CurrentPath()){
        ren_.PushClip(dst);
        for(auto &f:image_->exif.focus){
            float x=dst.left+dw*f.x,y=dst.top+dh*f.y;
            float u=std::max(6.f,f.w*dw*.5f),v=std::max(6.f,f.h*dh*.5f);
            auto rect=D2D1::RectF(x-u,y-v,x+u,y+v);
            ren_.StrokeRound(rect,3,D2D1::ColorF(0x000000,.58f),3);
            auto color=D2D1::ColorF(f.confirmed?0x45ef94:0xffc34b);
            ren_.StrokeRound(rect,3,color,1.5f);
            if(&f==&image_->exif.focus.front() && (u>90 || v>90)){
                ren_.Circle(x,y,6.f,D2D1::ColorF(0x000000,.58f),false,3.f);
                ren_.Circle(x,y,6.f,color,false,1.5f);
            }
        }
        ren_.PopClip();
    }

    ren_.PopClip();
}

bool App::EnsurePreviewBitmap() {
    if (!image_ || image_->w <= 0 || image_->h <= 0) return false;
    if (!image_->previewReady) {
        if (!BuildFitPreview(*image_, 3072)) return false;
    }
    if (image_->previewW <= 0 || image_->previewH <= 0) return false;
    if (previewBmp_ && previewBmpKey_ == imageKey_) return true;
    SafeRelease(previewBmp_);
    previewBmp_ = ren_.CreateBitmap(image_->preview.data(), image_->previewW, image_->previewH);
    previewBmpKey_ = previewBmp_ ? imageKey_ : L"";
    return previewBmp_ != nullptr;
}

void App::PaintEmpty() {
    float cx = layout_.viewport.left + RW(layout_.viewport) * 0.5f;
    float cy = layout_.viewport.top + RH(layout_.viewport) * 0.42f;
    bool busy = scanning_ || loading_;
    if (busy) {
        ULONGLONG tick = GetTickCount64();
        int dots = (int)((tick / 320) % 4);
        std::wstring text = scanning_ ? L"正在扫描 RAW 文件" : L"正在解码 RAW";
        text.append((size_t)dots, L'.');
        ren_.TextCenter(D2D1::RectF(cx - 220, cy - 20, cx + 220, cy + 20), text, Renderer::F16,
                        theme.text);
        ren_.TextCenter(D2D1::RectF(cx - 260, cy + 24, cx + 260, cy + 48),
                        scanning_ ? root_ : L"全尺寸解码，请稍候", Renderer::F10, theme.dim2);
        return;
    }

    D2D1_RECT_F icon = D2D1::RectF(cx - 38, cy - 92, cx + 38, cy - 16);
    ren_.FillRound(D2D1::RectF(cx-33,cy-98,cx+43,cy-22),18,D2D1::ColorF(0x9667ef,.32f));
    ren_.FillRound(D2D1::RectF(cx-43,cy-87,cx+33,cy-11),18,D2D1::ColorF(0x388dfc,.34f));
    ren_.Gradient(Renderer::Icon,icon,18,{{0,D2D1::ColorF(0x93c9ff,.68f)},
        {.45f,D2D1::ColorF(0x4e79c6,.9f)},{1,D2D1::ColorF(0x293467,.96f)}});
    ren_.StrokeRound(icon,18,D2D1::ColorF(0xffffff,.45f));
    ren_.Circle(cx + 18, cy - 70, 7, Alpha(theme.amber, 0.9f), false, 1.6f);
    ren_.Line(cx - 24, cy - 32, cx - 6, cy - 54, Alpha(theme.text, 0.9f), 1.8f);
    ren_.Line(cx - 6, cy - 54, cx + 10, cy - 36, Alpha(theme.text, 0.9f), 1.8f);
    ren_.Line(cx + 10, cy - 36, cx + 26, cy - 46, Alpha(theme.text, 0.9f), 1.8f);
    ren_.Line(cx - 24, cy - 32, cx + 26, cy - 32, Alpha(theme.text, 0.55f), 1.2f);

    ren_.TextCenter(D2D1::RectF(cx - 300, cy - 4, cx + 300, cy + 26),
                    L"拖入 RAW 文件夹开始筛选", Renderer::F20, theme.text);
    ren_.TextCenter(D2D1::RectF(cx - 300, cy + 32, cx + 300, cy + 56),
                    L"或点击这里选择文件夹    ·    全尺寸解码、本地离线、无上传", Renderer::F11,
                    theme.dim);
    ren_.TextCenter(D2D1::RectF(cx - 340, cy + 74, cx + 340, cy + 98),
                    L"CR3 · ARW · NEF · RAF · RW2 · ORF · PEF · DNG · CR2 · SRW · 3FR · IIQ",
                    Renderer::F10, theme.dim2);
}

void App::PaintLoadingOverlay() {
    if (!image_) return;
    float cx = layout_.viewport.left + RW(layout_.viewport) * 0.5f;
    D2D1_RECT_F pill = D2D1::RectF(cx - 100.0f, layout_.viewport.top + 14.0f,
                                   cx + 100.0f, layout_.viewport.top + 48.0f);
    ren_.FillRound(pill, 17.0f, D2D1::ColorF(0x131924, 0.96f));
    ren_.StrokeRound(pill, 17.0f, Alpha(theme.accent, 0.62f));
    ULONGLONG tick = GetTickCount64();
    int dots = (int)((tick / 300) % 4);
    std::wstring text = imagePath_!=CurrentPath()?L"仍显示上一张，正在解码":L"正在解码 RAW";
    text.append((size_t)dots, L'.');
    ren_.TextCenter(pill, text, Renderer::F11, theme.text);
    ren_.PushClip(pill);
    float phase = (float)(tick % 1100) / 1100.0f;
    float bw = RW(pill) * 0.32f;
    float bx = pill.left - bw + (RW(pill) + bw) * phase;
    ren_.Fill(D2D1::RectF(bx, pill.bottom - 2.5f, bx + bw, pill.bottom), Alpha(theme.accent, 0.75f));
    ren_.PopClip();
}

void App::PaintToast() {
    if (toast_.empty()) return;
    ULONGLONG now = GetTickCount64();
    if (now >= toastUntil_) return;
    float alpha = 1.0f;
    ULONGLONG left = toastUntil_ - now;
    if (left < 260) alpha = (float)left / 260.0f;
    float w = ren_.Measure(toast_, Renderer::F11) + 34.0f;
    float cx = layout_.viewport.left + RW(layout_.viewport) * 0.5f;
    float y = layout_.viewport.bottom - 54.0f;
    D2D1_RECT_F r = D2D1::RectF(cx - w * 0.5f, y, cx + w * 0.5f, y + 32.0f);
    ren_.FillRound(r, 16.0f, D2D1::ColorF(0x1A1C22, 0.97f * alpha));
    ren_.StrokeRound(r, 16.0f, Alpha(theme.border, alpha));
    ren_.TextCenter(r, toast_, Renderer::F11, Alpha(theme.text, alpha));
}

D2D1_COLOR_F App::PreviewTint(int idx,UINT32 fallback) const {
    using D2D1::ColorF;
    if(idx<0 || idx>=int(files_.size()))return ColorF(fallback);
    auto it=thumbs_.find(files_[idx].path);
    if(it==thumbs_.end()||!it->second)return ColorF(fallback);
    const auto& t=*it->second;
    if(t.w<1||t.h<1||t.bgra.size()<size_t(t.w)*t.h)return ColorF(fallback);
    int r=0,g=0,b=0;
    for(int y=1;y<8;y+=2)for(int x=1;x<8;x+=2){
        auto pixel=t.bgra[size_t(y*t.h/8)*t.w+x*t.w/8];
        r+=(pixel>>16)&255; g+=(pixel>>8)&255; b+=pixel&255;
    }
    float avg=(r+g+b)/3.f;
    auto channel=[&](float c,float base){
        return ClampF(base+(avg*.23f+(c-avg)*.85f)/4080.f,.11f,.52f);
    };
    return ColorF(channel(r,.105f),channel(g,.133f),channel(b,.186f),.94f);
}

void App::PaintPanelGlass(D2D1_RECT_F r,D2D1_COLOR_F tint,bool plot){
    drawPanelGlass(ren_,r,tint,plot);
}

void App::PaintPanel(int unkept) {
    auto tint=PreviewTint(current_,0x3c475f);
    ren_.Gradient(Renderer::Sidebar,layout_.panel,0,{{0,D2D1::ColorF(0x1f222a)},
        {.34f,Alpha(tint,.30f)},{.74f,D2D1::ColorF(0x1a1c22)},{1,D2D1::ColorF(0x17181d)}});
    ren_.Line(layout_.panel.left + 0.5f, layout_.panel.top, layout_.panel.left + 0.5f,
              layout_.panel.bottom, theme.border);
    ExifInfo ex = CurrentExif();
    float px0 = layout_.panel.left + 16.0f;
    float px1 = layout_.panel.right - 16.0f;

    std::wstring name = ex.fileName;
    if (name.empty()) {
        if (current_ >= 0 && current_ < (int)files_.size()) name = files_[current_].name;
        else name = L"RAW Lens";
    }
    ren_.Text(D2D1::RectF(px0, layout_.panel.top + 13, px1, layout_.panel.top + 35),
              FitText(ren_, name, Renderer::F13, px1 - px0), Renderer::F13, theme.text);

    float bx = px0;
    float by = layout_.panel.top + 42.0f;
    auto pill = [&](const std::wstring &label, const D2D1_COLOR_F &bg, const D2D1_COLOR_F &fg) {
        float w = ren_.Measure(label, Renderer::F10) + 16.0f;
        if (bx + w > px1) return;
        DrawPill(D2D1::RectF(bx, by, bx + w, by + 18.0f), label, bg, fg);
        bx += w + 6.0f;
    };
    std::wstring fmt = ex.format.empty() ? L"RAW" : ex.format + L" RAW";
    pill(fmt, theme.accentSoft, theme.accent);
    if (ex.compressed) pill(L"压缩 RAW", Alpha(theme.amber, 0.14f), theme.amber);
    if(image_ && image_->exif.embeddedPreview)pill(L"机内预览",theme.accentSoft,theme.accent);
    if (image_ && image_->cfa) pill(L"CFA 视图", Alpha(theme.green, 0.13f), theme.green);
    if (image_ && (image_->cuda||image_->directCompute)) pill(L"GPU", Alpha(theme.green, 0.13f), theme.green);
    if (ex.bits > 0) pill(std::to_wstring(ex.bits) + L"-bit", theme.card2, theme.dim);
    if (current_ >= 0 && current_ < (int)files_.size())
        pill(FormatBytes(files_[current_].size), theme.card2, theme.dim);

    // 直方图
    PaintPanelGlass(layout_.histCard,tint,true);
    D2D1_RECT_F hi = D2D1::RectF(layout_.histCard.left + 8, layout_.histCard.top + 8,
                                 layout_.histCard.right - 8, layout_.histCard.bottom - 22);
    for (int i = 1; i < 4; ++i) {
        float x = hi.left + RW(hi) * i / 4.0f;
        ren_.Line(x, hi.top, x, hi.bottom, D2D1::ColorF(0xffffff,.09f), 1.0f);
    }
    if (image_ && cfg_.histogram) {
        if (histKey_ != imageKey_) BuildHistPaths();
        if (histGeo_[0]) {
            ren_.PushClip(hi);
            ren_.FillGeometry(histGeo_[0], Alpha(theme.histR, 0.30f));
            ren_.FillGeometry(histGeo_[1], Alpha(theme.histG, 0.24f));
            ren_.FillGeometry(histGeo_[2], Alpha(theme.histB, 0.32f));
            ren_.StrokeGeometry(histGeo_[3], Alpha(theme.histL, 0.65f), 1.0f);
            ren_.PopClip();
        }
        ren_.Text(D2D1::RectF(layout_.histCard.left + 12, layout_.histCard.bottom - 19,
                             layout_.histCard.right - 100, layout_.histCard.bottom - 4),
                  L"RGB + 亮度", Renderer::F10, theme.dim);
        ren_.Text(D2D1::RectF(layout_.histCard.right - 100, layout_.histCard.bottom - 19,
                             layout_.histCard.right - 12, layout_.histCard.bottom - 4),
                  L"全尺寸", Renderer::F10, theme.dim, DWRITE_TEXT_ALIGNMENT_TRAILING);
    } else {
        ren_.TextCenter(hi, cfg_.histogram ? L"等待解码" : L"直方图已关闭", Renderer::F11,
                        theme.dim2);
    }

    if(int count=cfg_.exposureCount()){
    // 曝光
    ren_.Text(D2D1::RectF(px0, layout_.exposureCard.top - 26, px1, layout_.exposureCard.top - 2),
              L"曝光", Renderer::F12, theme.dim);
    const auto& exposure=layout_.exposureCard;
    PaintPanelGlass(exposure,tint);
    float mx=(px0+px1)/2,my=(exposure.top+exposure.bottom)/2;
    if(count>1)ren_.Line(mx,exposure.top+10,mx,count==3?my:exposure.bottom-10,D2D1::ColorF(0xffffff,.11f));
    if(count>2)ren_.Line(px0+12,my,px1-12,my,D2D1::ColorF(0xffffff,.11f));
    // Draw the four exposure symbols as small vector strokes at device-independent sizes.
    auto expCard = [&](int symbol,const D2D1_RECT_F &r, const std::wstring &label, const std::wstring &val) {

        float x=r.left+20,y=(r.top+r.bottom)*.5f;
        auto c=D2D1::ColorF(0xd7e6fa,.92f);
        if(symbol==0){
            ren_.Circle(x-1.5f,y-1.5f,6,c,false,1.4f);
            ren_.Line(x+3,y+3,x+8,y+8,c,2);
            ren_.Circle(x-1.5f,y-1.5f,2,c);
        }else if(symbol==1){
            ren_.Circle(x,y,8,c,false,1.25f);
            static constexpr float v[][2]={{1,0},{.5f,.866f},{-.5f,.866f},{-1,0},{-.5f,-.866f},{.5f,-.866f}};
            for(auto& t:v)ren_.Line(x+8*t[0],y+8*t[1],x+3.4f*t[1],y-3.4f*t[0],c,1.1f);
        }else if(symbol==2){
            ren_.Circle(x,y+1,7,c,false,1.4f);
            ren_.Line(x-2.4f,y-9,x+2.4f,y-9,c,1.5f);
            ren_.Line(x,y-8,x,y-6,c,1.5f);
            ren_.Line(x,y+1,x+3.5f,y-2.5f,c,1.5f);
            ren_.Circle(x,y+1,1.4f,c);
        }else{
            for(int k=0;k<4;++k)ren_.FillRound(D2D1::RectF(x-8+k*4.5f,y+3-k*3.5f,
                x-5+k*4.5f,y+7),1.5f,c);
        }

        ren_.Text(D2D1::RectF(r.left+37,r.top+6,r.right-6,r.top+22),label,Renderer::F10,theme.dim);
        ren_.Text(D2D1::RectF(r.left+37,r.top+22,r.right-6,r.bottom-3),
                  FitText(ren_,val.empty()?L"—":val,Renderer::F13,RW(r)-43),Renderer::F13,theme.text);
    };
    const std::wstring* vals[]={&ex.focal,&ex.aperture,&ex.shutter,&ex.iso};
    int slot=0;
    for(int i=0;i<4;i++)if(cfg_.visible(i)){
        bool half=slot/2*2+1<count;
        expCard(i,D2D1::RectF(slot%2?mx:px0,slot<2?exposure.top:my,
            half && !(slot%2)?mx:px1,slot<2 && count>2?my:exposure.bottom),fields[i],*vals[i]);
        ++slot;
    }
    }
    if((cfg_.hiddenExif|15)!=((1ull<<35)-1)){
    PaintPanelGlass(layout_.metaCard,tint);
    PaintPanelMeta();
    }


    TagInfo tag;
    if (current_ >= 0) tag = tags_.Get(CurrentPath());
    ren_.Text(D2D1::RectF(layout_.actions.left, layout_.rating[0].top, layout_.actions.left + 34,
                         layout_.rating[0].bottom),
              L"评分", Renderer::F10, theme.dim, DWRITE_TEXT_ALIGNMENT_LEADING,
              DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
    for (int i = 0; i < 5; ++i) {
        bool on = i < tag.rating;
        ren_.TextCenter(layout_.rating[i], L"★", Renderer::F16, on ? theme.amber : theme.dim2);
    }
    auto action = [&](D2D1_RECT_F r, int id, const std::wstring& label,
                      D2D1_COLOR_F ink, bool enabled, bool active) {
        bool hover = enabled && hot_ == id;
        bool keep=id==HOT_KEEP;
        auto fill=active?ink:keep?D2D1::ColorF(0x1877ed):
            id==HOT_DELETE?theme.card2:D2D1::ColorF(0xffffff,.045f);
        float radius=RH(r)*.5f;
        ren_.FillRound(r,radius,enabled?fill:theme.card);
        if(hover)ren_.FillRound(r,radius,D2D1::ColorF(0xffffff,.12f));
        ren_.StrokeRound(r,radius,D2D1::ColorF(0xffffff,enabled?.14f:.04f));
        ren_.TextCenter(r,label,Renderer::F11,!enabled?theme.dim2:active?D2D1::ColorF(0x19191c):
            keep?D2D1::ColorF(0xffffff):ink);
    };
    bool armed = bulkArmed_ && GetTickCount64() < bulkDeadline_ && !bulkTargets_.empty();
    std::wstring bulkLabel = armed ? L"确认移入回收站" : L"删除全部未保留";
    bulkLabel += L"（" + FormatInt(armed ? int(bulkTargets_.size()) : unkept) + L" 张）";
    action(layout_.bulk, HOT_BULK, bulkLabel, theme.red, unkept > 0, armed);
    action(layout_.keep, HOT_KEEP, (tag.keep ? L"取消保留  " : L"保留图片  ") + ShortcutText(KEEP_PHOTO,true),
           theme.green, current_ >= 0, tag.keep);
    action(layout_.remove, HOT_DELETE, L"删除照片  "+ShortcutText(VK_DELETE,true), theme.red, current_ >= 0, false);
}

void App::PaintPanelMeta() {
    float px0 = layout_.metaArea.left;
    float px1 = layout_.metaArea.right;
    ren_.Text(D2D1::RectF(layout_.metaCard.left,layout_.metaCard.top-24,px1,layout_.metaCard.top-2),
              L"拍摄参数", Renderer::F12, theme.dim);
    auto rows = BuildBasicRows();
    float contentH = rows.size() * 38.0f;
    float maxScroll = std::max(0.0f, contentH - RH(layout_.metaArea));
    panelScroll_ = ClampF(panelScroll_, 0.0f, maxScroll);
    if (rows.empty()) {
        ren_.Text(D2D1::RectF(px0, layout_.metaArea.top + 4, px1, layout_.metaArea.top + 24),
                  loading_ ? L"正在读取 EXIF…" : L"没有可显示的已选信息", Renderer::F11, theme.dim2);
        return;
    }
    ren_.PushClip(layout_.metaArea);
    float y = layout_.metaArea.top - panelScroll_;
    for (auto &kv : rows) {
        if (y + 38.0f >= layout_.metaArea.top && y <= layout_.metaArea.bottom) {
            if(ren_.Measure(kv.second, Renderer::F12)<=px1-px0-94 &&
               ren_.Measure(kv.first, Renderer::F11)<=88){
                ren_.Text(D2D1::RectF(px0,y,px0+90,y+37),kv.first,Renderer::F11,theme.dim2,
                          DWRITE_TEXT_ALIGNMENT_LEADING,DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
                ren_.Text(D2D1::RectF(px0+92,y,px1,y+37),kv.second,Renderer::F12,theme.text,
                          DWRITE_TEXT_ALIGNMENT_TRAILING,DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            }else{
                ren_.Text(D2D1::RectF(px0,y+2,px1,y+17),kv.first,Renderer::F10,theme.dim2);
                ren_.Text(D2D1::RectF(px0,y+17,px1,y+35),
                          FitText(ren_,kv.second,Renderer::F12,px1-px0),Renderer::F12,theme.text);
            }
            ren_.Line(px0, y + 37.0f, px1, y + 37.0f, D2D1::ColorF(0xffffff,.095f));
        }
        y += 38.0f;
    }
    ren_.PopClip();
}

void App::PaintStrip(int keepCount) {
    using D2D1::ColorF;
    using D2D1::RectF;
    auto dock=layout_.strip;
    // Only sample the in-memory thumbnails. Never read back the image surface.
    auto tint=[&](int slot, UINT32 fallback)->D2D1_COLOR_F{
        int count=std::min(layout_.thumbCount,int(files_.size())-layout_.thumbFirst);
        if(count<1)return ColorF(fallback);
        int idx=layout_.thumbFirst+slot*(count-1)/4;
        return PreviewTint(idx,fallback);
    };
    ren_.FillRound(RectF(dock.left-2,dock.top+2,dock.right+2,dock.bottom+5),25,ColorF(0,.38f));
    ren_.Gradient(Renderer::Film,dock,23,{{0,tint(0,0x343948)},{.25f,tint(1,0x353745)},
        {.5f,tint(2,0x262b37)},{.75f,tint(3,0x383648)},{1,tint(4,0x303849)}},true);
    ren_.Reflection(Renderer::Sky,dock,23);
    ren_.Reflection(Renderer::Violet,dock,23);
    ren_.Gradient(Renderer::Sheen,dock,23,{{0,ColorF(0xffffff,.085f)},
        {.15f,ColorF(0xe8f4ff,.045f)},{.5f,ColorF(0xffffff,.005f)},
        {.85f,ColorF(0,.14f)},{1,ColorF(0xa9c5ff,.085f)}});
    ren_.Reflection(Renderer::Pearl,dock,23);
    ren_.Gradient(Renderer::Rim,dock,23,{{0,ColorF(0xffffff,.72f)},
        {.21f,ColorF(0xb4e4ff,.24f)},{.49f,ColorF(0xffffff,.10f)},
        {.82f,ColorF(0xbcb9ff,.21f)},{1,ColorF(0xe9e5ff,.65f)}},false,true);
    if(files_.empty()){
        ren_.TextCenter(dock,L"全部  0 张     ·     保留  0",Renderer::F11,theme.dim);
        return;
    }
    const float first=dock.left+kStripLead;

    ren_.Line(first-10,dock.top+18,first-10,dock.bottom-18,ColorF(0xffffff,.2f));
    ren_.Text(D2D1::RectF(layout_.strip.left + 14, layout_.strip.top + 15,
                         layout_.strip.left + 74, layout_.strip.top + 34),
              L"全部", Renderer::F10, theme.dim);
    ren_.Text(D2D1::RectF(layout_.strip.left + 14, layout_.strip.top + 32,
                         layout_.strip.left + 76, layout_.strip.top + 54),
              files_.empty() ? L"0" : U64Text(files_.size()) + L" 张", Renderer::F13, theme.text);

    ren_.Text(D2D1::RectF(layout_.strip.left + 14, layout_.strip.top + 56,
                         layout_.strip.left + 78, layout_.strip.top + 74),
              L"保留 " + FormatInt(keepCount), Renderer::F10,
              keepCount ? theme.green : theme.dim);

    for (int k = 0; k < layout_.thumbCount; ++k) {
        int idx = layout_.thumbFirst + k;
        if (idx < 0 || idx >= (int)files_.size()) break;
        D2D1_RECT_F r = layout_.ThumbRect(k);
        bool cur = idx == current_;
        bool hover = idx == hotThumb_ && hot_ == HOT_THUMB;
        if(cur){
            auto ring=RectF(r.left-4,r.top-4,r.right+4,r.bottom+4);
            ren_.Gradient(Renderer::Selection,ring,14,{{0,ColorF(0xb0e2ff,.98f)},
                {.4f,ColorF(0x338aff,.98f)},{1,ColorF(0x569fff,.98f)}});
        }
        ID2D1Bitmap *bmp=GetThumbBitmap(files_[idx].path);
        if(bmp){
            ren_.DrawThumb(bmp,r,cur,hover);
        }else{
            auto e = thumbErrors_.find(files_[idx].path);
            ren_.TextCenter(r, e != thumbErrors_.end() ? L"!" : L"…", Renderer::F13,
                            e != thumbErrors_.end() ? theme.red : theme.dim2);
        }

        TagInfo t = tags_.Get(files_[idx].path);
        if (t.rating > 0) {
            std::wstring s = FormatInt(t.rating);
            D2D1_RECT_F pillR = D2D1::RectF(r.left + 4, r.top + 4, r.left + 18, r.top + 18);
            ren_.FillRound(pillR, 7.0f, D2D1::ColorF(0x000000, 0.55f));
            ren_.TextCenter(pillR, s, Renderer::F10, theme.amber);
        }
        if (t.keep) {
            ren_.Circle(r.right - 8, r.top + 8, 4.0f, theme.green, true);
        }
    }
}

std::wstring App::CurrentPath() const {
    if (current_ >= 0 && current_ < (int)files_.size()) return files_[current_].path;
    return L"";
}

std::wstring App::CurrentCacheKey() const {
    std::wstring p = CurrentPath();
    if (p.empty()) return L"";
    return CacheKeyFor(p, Options());
}

DecodeOptions App::Options() const {
    DecodeOptions o;
    o.demosaic = cfg_.demosaic;
    o.quality = cfg_.demosaicQuality;
    if(o.quality==14 && (!cfg_.cuda || PreferCuda() || !ComputeDevice()))o.quality=11;
    o.noiseReduction = cfg_.noiseReduction;
    o.nrThreshold = cfg_.nrThreshold;
    o.sharpen = cfg_.sharpen;
    o.sharpenAmount = cfg_.sharpenAmount;
    o.colorMode = cfg_.colorMode;
    o.tone = cfg_.tone;
    o.cuda = cfg_.cuda;
    o.crxGpu=cfg_.cuda && cfg_.crx;
    o.xtrans=cfg_.cuda && cfg_.xtrans;
    o.dcp=cfg_.dcp && cfg_.tone==1;
    if(o.cuda)o.interop=ren_.Device();
    if(o.tone==1)o.lockedGain=lockedGain_;
    return o;
}

ExifInfo App::CurrentExif() const {
    std::wstring p = CurrentPath();
    if (image_ && !p.empty() && _wcsicmp(imagePath_.c_str(), p.c_str()) == 0) return image_->exif;
    ExifInfo e;
    if (!p.empty()) {
        e.fileName = FileNameOf(p);
        e.folder = ParentDir(p);
        e.ext = UpperExt(p);
        e.format = e.ext;
    }
    return e;
}

std::vector<std::pair<std::wstring, std::wstring>> App::BuildBasicRows() const {
    std::vector<std::pair<std::wstring, std::wstring>> out;
    std::map<std::wstring, std::wstring> m;
    if (image_ && !CurrentPath().empty() &&
        _wcsicmp(imagePath_.c_str(), CurrentPath().c_str()) == 0) {
        for (auto &r : image_->exif.rows) m[r.first] = r.second;
    } else if (current_ >= 0 && current_ < (int)files_.size()) {
        const RawFile &f = files_[current_];
        m[L"文件"] = f.name;
        m[L"大小"] = FormatBytes(f.size);
        m[L"格式"] = UpperExt(f.path) + L" RAW";
        m[L"文件夹"] = root_;
    }
    if (image_ && !CurrentPath().empty() &&
        _wcsicmp(imagePath_.c_str(), CurrentPath().c_str()) == 0) {
        if(cfg_.visible(34))m[L"对焦距离"]=image_->exif.focusDistance.empty()?L"未记录":image_->exif.focusDistance;
        auto &af=image_->exif.focus;
        if(cfg_.visible(4))out.emplace_back(L"对焦记录",af.empty()?L"无可用位置":(af.front().confirmed?L"合焦区域 × ":L"参考位置 × ")+std::to_wstring(af.size()));
        if(image_->exif.embeddedPreview){
            out.emplace_back(L"解码引擎",L"机内 JPEG 预览 · NEF 解包失败，请检查原片完整性");
        }else{
        int usedQ = image_->quality >= 0 ? image_->quality : cfg_.demosaicQuality;
        std::wstring qn = usedQ==90 ? L"X-Trans" : usedQ==91?L"边缘导向":QualityName(usedQ);
        if (cfg_.demosaicQuality == 13 && usedQ == 12) qn += L"（RCD 已回退）";
        std::wstring engine = image_->directCompute ? L"DirectCompute · "+qn : image_->cuda
                                  ? (L"CUDA · " + GetCudaInfo().name + L" · " + qn)
                                  : (L"CPU · OpenMP " + qn);
        out.emplace_back(L"解码引擎", engine);
        out.emplace_back(L"RAW 解包 · U",image_->residentBayer?L"GPU 重建 · 显存直连":image_->crxGpu?L"GPU 重建 · 回传":L"CPU");
        if(image_->directCompute)out.emplace_back(L"显卡",ComputeName());
        out.emplace_back(L"显示路径",std::wstring(image_->texture?L"DXGI 共享":L"内存上传")+
                         (ren_.Managed()?L" · ICC":L" · sRGB"));
        if(image_->externalDcp)out.emplace_back(L"颜色配置",L"Adobe Standard 双光源");
        else if(image_->dualProfile)out.emplace_back(L"颜色配置",L"DNG 双光源");
        else if(cfg_.dcp&&cfg_.tone==1)out.emplace_back(L"颜色配置",L"DCP 未匹配，使用原矩阵");
        if(cfg_.tone==1&&!image_->cfa){
            wchar_t gain[64];swprintf(gain,64,L"%.3f× %ls",image_->sceneGain,lockedGain_?L"已锁定":L"自动");
            out.emplace_back(L"AgX 增益",gain);
        }
    }
        }
    for(auto &r:out)m[r.first]=r.second;
    out.clear();
    for(int index=4;index<35;index++){
        int i=index==13?34:index>13?index-1:index;
        if(!cfg_.visible(i))continue;
        auto it=m.find(fields[i]);
        if(it!=m.end()&&!it->second.empty())out.emplace_back(*it);
    }
    return out;
}

void App::OpenPath(const std::wstring &rawPath) {
    std::wstring path = TrimWs(rawPath);
    if (path.size() >= 2 && path.front() == L'"' && path.back() == L'"')
        path = path.substr(1, path.size() - 2);
    if (path.empty()) return;
    // 统一转绝对路径：Shell 回收站操作、标签与缓存键都依赖绝对路径。
    {
        std::wstring src = MakeLongPath(path);
        wchar_t full[2048];
        DWORD n = GetFullPathNameW(src.c_str(), 2048, full, nullptr);
        if (n > 0 && n < 2048) path = full;
    }
    DWORD attr = GetFileAttributesW(MakeLongPath(path).c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) {
        Toast(L"路径不存在或无法访问");
        return;
    }
    std::wstring root;
    std::wstring target;
    if (attr & FILE_ATTRIBUTE_DIRECTORY) {
        root = path;
    } else {
        root = ParentDir(path);
        target = path;
    }
    if (root.empty()) return;

    scanner_.Stop();
    ++scanGen_;
    scanning_ = true;
    pendingTarget_ = target;
    root_ = root;
    cfg_.lastFolder = root;
    DisarmBulkDelete();
    cachedUnkept_=-1;
    files_.clear();
    current_ = -1;
    ++decodeGen_;
    ResetPrefetch();
    prefetchFailed_.clear();
    loading_ = false;
    loadError_.clear();
    image_.reset();
    imagePath_.clear();
    imageKey_.clear();
    cache_.Clear();
    ReleaseGpuBitmaps();
    ReleaseCudaFrames(true);
    ReleaseHistPaths();
    for (auto &kv : thumbBmps_) SafeRelease(kv.second);
    thumbBmps_.clear();
    thumbBmpLru_.clear();
    thumbs_.clear();
    thumbErrors_.clear();
    thumbPending_.clear();
    thumbUse_.clear();
    thumbWorker_.Stop();
    thumbWorker_.Start(hwnd_, cfg_.thumbThreads);
    layout_.thumbFirst = 0;
    panelScroll_ = 0;
    fit_ = true;
    SetWindowTextW(hwnd_, L"RAW Lens");
    lockedGain_=0;
    scanner_.Start(root_, target, hwnd_, scanGen_);
    StartLoadingAnimation();
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::OpenFolderDialog() {
    IFileOpenDialog *dlg = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&dlg));
    if (FAILED(hr) || !dlg) {
        Toast(L"无法打开文件夹选择器");
        return;
    }
    DWORD opts = 0;
    dlg->GetOptions(&opts);
    dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
    dlg->SetTitle(L"选择包含 RAW 文件的文件夹");
    hr = dlg->Show(hwnd_);
    if (SUCCEEDED(hr)) {
        IShellItem *item = nullptr;
        if (SUCCEEDED(dlg->GetResult(&item)) && item) {
            PWSTR p = nullptr;
            if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &p)) && p) {
                OpenPath(p);
                CoTaskMemFree(p);
            }
            item->Release();
        }
    }
    dlg->Release();
}

void App::OnScanDone(ScanMsg *m) {
    if (!m || m->gen != scanGen_) return;
    scanning_ = false;
    cachedUnkept_=-1;
    files_ = std::move(m->files);
    current_ = -1;
    layout_.thumbFirst = 0;
    if (!m->error.empty()) {
        loadError_ = m->error;
        Toast(m->error);
        StopLoadingAnimation();
        return;
    }
    if (files_.empty()) {
        loadError_.clear();
        StopLoadingAnimation();
        SetWindowTextW(hwnd_, L"RAW Lens");
        Toast(L"该文件夹中未找到 RAW 文件");
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    int idx = 0;
    std::wstring target = pendingTarget_;
    if (!target.empty()) {
        for (int i = 0; i < (int)files_.size(); ++i) {
            if (_wcsicmp(files_[i].path.c_str(), target.c_str()) == 0) {
                idx = i;
                break;
            }
        }
    }
    pendingTarget_.clear();
    SelectFile(idx, true);
    RequestVisibleThumbs();
    if (!loading_) StopLoadingAnimation();
}

void App::OnDecodeDone(DecodeMsg *m) {
    if (!m) return;
    if (m->prefetch) {
        if(m->slot<0||m->slot>=maxSlots||m->gen!=prefetchSlotGen_[m->slot])return;
        prefetchBusy_[m->slot]=false;
        std::wstring key = CacheKeyFor(m->path, m->opts);
        prefetchPending_.erase(key);
        bool underRoot =
            root_.empty() || _wcsnicmp(m->path.c_str(), root_.c_str(), root_.size()) == 0;
        if (underRoot && m->ok && m->image) {
            int idx = FindFileIndex(m->path);
            // 翻到几十张以外后完成的旧预取结果没有保留价值，不挤占缓存。
            bool useful = (idx < 0 || current_ < 0 || std::abs(idx - current_) <= 96);
            bool isCurrent = (idx >= 0 && idx == current_);
            if (isCurrent || useful) {
                if (!cache_.Contains(key)) cache_.Put(key, m->image);
            }
            prefetchFailed_.erase(key);
            // 用户正停在这张图上等主解码时，预取先完成就直接出图。
            if (isCurrent && loading_ && idx >= 0 && m->opts==Options()) {
                ++decodeGen_;   // 让重复的主解码结果失效
                decodeDebounce_ = false;
                KillTimer(hwnd_, 4);
                cache_.Pin(key);
                preserveView_ = false;
                SetImage(m->image, m->path, key);
                PfLog(L"prefetch displayed %ls", m->path.c_str());
            }
            PfLog(L"done ok slot=%d bytes=%llu/%llu %ls", m->slot,
                  (unsigned long long)cache_.Bytes(), (unsigned long long)cache_.Limit(),
                  m->path.c_str());
        } else if (underRoot && !m->error.empty() && m->error != L"cancelled") {
            // 记住失败项，避免预取反复重试同一张坏文件。
            prefetchFailed_.insert(key);
            if(loading_ && m->path==CurrentPath() && m->opts==Options()){
                ++decodeGen_;
                decodeWorker_.Request(m->path,Options(),decodeGen_.load(),false);
            }
            PfLog(L"done fail %ls : %ls", m->path.c_str(), m->error.c_str());
        }
        SchedulePrefetch();
        return;
    }
    if (m->gen != decodeGen_.load()) {
        // 已经翻过去的图仍然可能马上翻回来；结果有效就先放缓存。
        if (m->ok && m->image) {
            int idx = FindFileIndex(m->path);
            if (idx >= 0 && current_ >= 0 && std::abs(idx - current_) <= 64 &&
                (root_.empty() ||
                 _wcsnicmp(m->path.c_str(), root_.c_str(), root_.size()) == 0)) {
                std::wstring k = CacheKeyFor(m->path, m->opts);
                if (!cache_.Contains(k)) cache_.Put(k, m->image);
            }
        }
        return;
    }
    std::wstring cur = CurrentPath();
    if (cur.empty() || _wcsicmp(m->path.c_str(), cur.c_str()) != 0) return;
    if (!m->ok) {
        if (m->error == L"cancelled") return;
        loading_ = false;
        loadError_ = m->error;
        StopLoadingAnimation();
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    std::wstring key = CacheKeyFor(m->path, m->opts);
    cache_.Put(key, m->image);
    SetImage(m->image, m->path, key);
    PfLog(L"main done %ls", m->path.c_str());
    SchedulePrefetch();
}

void App::OnThumbDone(ThumbMsg *m) {
    if (!m) return;
    thumbPending_.erase(m->path);
    if (!root_.empty() && _wcsnicmp(m->path.c_str(), root_.c_str(), root_.size()) != 0) return;
    if (m->thumb) {
        thumbs_[m->path] = m->thumb;
        thumbErrors_.erase(m->path);
        thumbUse_[m->path] = ++useCounter_;
    } else if (!m->error.empty()) {
        thumbErrors_[m->path] = m->error;
    }
    // One neighbouring frame may become visible once its aspect ratio is known.
    const int first = layout_.thumbFirst, end = first + layout_.thumbCount;
    bool affectsLayout = false;
    for (int i = std::max(0, first - 1); i <= end && i < int(files_.size()); ++i)
        if (files_[i].path == m->path) { affectsLayout = true; break; }
    while (thumbs_.size() > 512) {
        std::unordered_set<std::wstring> visiblePaths;
        for (int i = std::max(0, first); i < end && i < int(files_.size()); ++i)
            visiblePaths.insert(files_[i].path);
        auto worst = thumbs_.end();
        uint64_t best = UINT64_MAX;
        for (auto it = thumbs_.begin(); it != thumbs_.end(); ++it) {
            if (visiblePaths.count(it->first)) continue;

            uint64_t use = thumbUse_[it->first];
            if (use < best) {
                best = use;
                worst = it;
            }
        }
        if (worst == thumbs_.end()) break;
        thumbUse_.erase(worst->first);
        thumbs_.erase(worst);
    }
    if (!affectsLayout) return;
    int before=layout_.thumbFirst,count=layout_.thumbCount;
    ArrangeStrip(!stripBrowsing_);
    if(before!=layout_.thumbFirst || count!=layout_.thumbCount)RequestVisibleThumbs();
    hotThumb_=ThumbAt(mouse_.x,mouse_.y);
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::SelectFile(int index, bool force) {
    if (files_.empty()) return;
    index = ClampI(index, 0, (int)files_.size() - 1);
    if (!force && index == current_) {
        if(stripBrowsing_){
            EnsureCurrentThumbVisible();
            RequestVisibleThumbs();
            InvalidateRect(hwnd_,nullptr,FALSE);
        }
        return;
    }
    int oldIndex = current_;
    current_ = index;
    const auto nowStep = GetTickCount64();
    const int dir = index > oldIndex ? 1 : -1;
    const bool turn = oldIndex >= 0 && index != oldIndex && dir != navDir_;
    const auto elapsed = nowStep-lastStep_;
    // When navigation outruns rendering, reserve capacity for the target, not history.
    if(loading_ && oldIndex>=0 && elapsed<160){
        feedback_.lastSkip=nowStep;
        feedback_.lastTurn=0;
        if(feedback_.history)feedback_.nextProbe=0;
    }
    if(turn && std::abs(index-oldIndex)==1 && cfg_.autoHardware && image_ && image_->cuda &&
       (!feedback_.lastSkip || nowStep-feedback_.lastSkip>4000)){
        feedback_.nextProbe=0;
        feedback_.lastTurn=nowStep;
        SetTimer(hwnd_,8,4100,nullptr);
    }
    if (oldIndex >= 0 && index != oldIndex) {
        streak_ = std::abs(index-oldIndex)==1 && nowStep-lastStep_<450 && dir==navDir_
            ? std::min(6,streak_+1) : 0;
        navDir_ = dir;
    }
    lastStep_ = nowStep;
    // A sustained backlog is distinct from fast stepping through ready frames.
    const bool chasing = oldIndex >= 0 && loading_ && !force && elapsed < 100 &&
        std::abs(index-oldIndex)==1 && cfg_.autoHardware && LowerExt(files_[index].path)==L".cr3";
    overdue_ = chasing ? std::min(3,overdue_+1) : 0;
    loadError_.clear();
    if(!cfg_.followFocus)fit_=true;
    std::wstring path = files_[index].path;
    DecodeOptions opts = Options();
    TrimPrefetch(opts);
    std::wstring key = CacheKeyFor(path, opts);
    cache_.Pin(key);
    auto ready = cache_.Get(key);
    if(ready) overdue_=0;
    if(cfg_.autoHardware)feedback_.step(elapsed,streak_>0,bool(ready));
    if (auto img = ready) {
        ++decodeGen_;
        decodeWorker_.Cancel();
        decodeDebounce_ = false;
        KillTimer(hwnd_, 4);
        preserveView_ = false;
        SetImage(img, path, key);
        loading_ = false;
        StopLoadingAnimation();
        PfLog(L"select idx=%d hit %ls", index, path.c_str());
        SchedulePrefetch();
    } else {
        loading_ = true;
        preserveView_ = false;
        pendingPath_ = path;
        ++decodeGen_;
        ULONGLONG now = GetTickCount64();
        bool rapid = (now - lastNavTick_) < 130;
        lastNavTick_ = now;
        // Replacing the generation interrupts a running CRX unpack. Skip
        // the navigation delay at a turn, a direct jump or the end of a run.
        const bool crx = LowerExt(path)==L".cr3";
        const bool priority = crx && (turn || std::abs(index-oldIndex)>1 ||
                                     !index || index+1==int(files_.size()));
        if(overdue_ >= 2 && image_ && image_->cuda && opts.interop) {
            const size_t frame = size_t(image_->w)*image_->h*4;
            size_t budget = CudaShareLimit();
            if(frame && budget/frame >= 5)
                cache_.ReserveShared(budget-2*frame,frame,{imageKey_,key});
        }
        if(prefetchPending_.count(key)){
            // A worker already owns this exact file and options. Accept its result.
            decodeDebounce_=false; KillTimer(hwnd_,4);
            decodeWorker_.Cancel();
            SchedulePrefetch();
        } else if (rapid && !priority) {
            // Coalesce repeated steps while the main decoder drops the stale image.
            decodeWorker_.Cancel();
            decodeDebounce_ = true;
            const UINT delay = crx ? 10 : 18;
            decodeDebounceUntil_ = now + delay;
            SetTimer(hwnd_, 4, delay, nullptr);
            PfLog(L"select idx=%d miss deferred %ls", index, path.c_str());
        } else {
            decodeDebounce_ = false;
            KillTimer(hwnd_, 4);
            decodeWorker_.Request(path, opts, decodeGen_.load(), false);
            SetTimer(hwnd_,7,12,nullptr);
            PfLog(L"select idx=%d miss %ls", index, path.c_str());
        }
        // Do not repaint the previous 45 MP image for a brief prefetch miss.
        // A completed frame invalidates immediately. A single bounded timer
        // restores the overlay even if navigation continues before it fires.
        if(image_ && !animTimer_ && streak_>0 && elapsed<160 && prefetchPending_.count(key))
            animTimer_=SetTimer(hwnd_,1,65,nullptr)!=0;
        StartLoadingAnimation();
    }
    EnsureCurrentThumbVisible();
    RequestVisibleThumbs();
    if(!loading_ || !image_ || !animTimer_ || !streak_ || elapsed>=160 || !prefetchPending_.count(key))
        InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::FireDebouncedDecode() {
    decodeDebounce_ = false;
    KillTimer(hwnd_, 4);
    if (!loading_ || files_.empty() || current_ < 0 || current_ >= (int)files_.size()) return;
    const std::wstring path = files_[current_].path;
    // 停稳前预取可能已经把这张图解好了，直接出图，不再重复解码。
    DecodeOptions opts = Options();
    std::wstring key = CacheKeyFor(path, opts);
    if (auto img = cache_.Get(key)) {
        cache_.Pin(key);
        preserveView_ = false;
        SetImage(img, path, key);
        loading_ = false;
        StopLoadingAnimation();
        PfLog(L"debounce hit %ls", path.c_str());
        SchedulePrefetch();
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    pendingPath_ = path;
    if(prefetchPending_.count(key))return;
    TrimPrefetch(opts);
    ++decodeGen_;
    decodeWorker_.Request(path, opts, decodeGen_.load(), false);
    SetTimer(hwnd_,7,12,nullptr);
    PfLog(L"debounce fire %ls", path.c_str());
}

void App::RequestCurrent() {
    if (files_.empty() || current_ < 0) return;
    ReloadCurrent();
}

void App::ReloadCurrent() {
    if (current_ < 0) return;
    std::wstring path = CurrentPath();
    if (path.empty()) return;
    DecodeOptions opts = Options();
    std::wstring key = CacheKeyFor(path, opts);
    cache_.Pin(key);
    ResetPrefetch();
    decodeDebounce_=false;
    KillTimer(hwnd_,4);
    if (auto img = cache_.Get(key)) {
        ++decodeGen_;
        decodeWorker_.Cancel();
        SetImage(img, path, key);
        SchedulePrefetch();
        return;
    }
    loading_ = true;
    preserveView_ = image_ != nullptr;
    pendingPath_ = path;
    ++decodeGen_;
    decodeWorker_.Request(path, opts, decodeGen_.load(), false);
    SetTimer(hwnd_,7,12,nullptr);
    StartLoadingAnimation();
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::SetImage(const std::shared_ptr<ImageData> &img, const std::wstring &path,
                   const std::wstring &key) {
    if (!img) return;
    if(cfg_.autoHardware && (img->cuda||img->directCompute))
        feedback_.decoded(img->unpackMs,img->processMs+img->convertMs);
    int oldW = image_ ? image_->w : 0;
    int oldH = image_ ? image_->h : 0;
    bool keepView = preserveView_ && oldW == img->w && oldH == img->h;
    preserveView_ = false;
    image_ = img;
    imagePath_ = path;
    imageKey_ = key;
    loading_ = false;
    loadError_.clear();
    ReleaseHistPaths();
    if(!keepView && !fit_ && cfg_.followFocus){
        ActualSize();
    }else if (!keepView) {
        fit_ = true;
        FitView();
    } else {
        ClampView();
    }
    cache_.Pin(key);
    SetWindowTextW(hwnd_, (FileNameOf(path) + L"  ·  RAW Lens").c_str());
    StopLoadingAnimation();
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::ResetPrefetch() {
    feedback_={};
    KillTimer(hwnd_,8);
    SetCudaHistoryBudget(false);
    if (!prefetchPending_.empty()) PfLog(L"reset pending=%d", (int)prefetchPending_.size());
    for(auto &worker:prefetchWorkers_)worker.Cancel();
    ++prefetchEpoch_;
    prefetchPending_.clear();
    for(int slot=0;slot<maxSlots;slot++){
        prefetchBusy_[slot]=false;
        prefetchSlotGen_[slot]=-1;
    }
}

void App::TrimPrefetch(const DecodeOptions &opts) {
    if (prefetchPending_.empty()) return;
    // Keep useful work on a reversal, including the frame we just selected.
    // Compare full keys so folder edits and option changes cannot reuse stale indices.
    int ahead=std::max(std::min(maxSlots,8),cfg_.prefetchAhead)+2, behind=std::max(1,cfg_.prefetchBehind);
    if(overdue_ >= 2) { ahead = std::min(ahead, 2); behind = 0; }
    for(int slot=0;slot<maxSlots;slot++) {
        if(!prefetchBusy_[slot])continue;
        bool keep=false;
        for(int d=-behind;d<=ahead;d++){
            int idx=current_+d*navDir_;
            if(idx>=0 && idx<int(files_.size()) && CacheKeyFor(files_[idx].path,opts)==slotKey_[slot]){
                keep=true;
                break;
            }
        }
        if(keep)continue;
        prefetchWorkers_[slot].Cancel();
        prefetchPending_.erase(slotKey_[slot]);
        prefetchBusy_[slot]=false;
        prefetchSlotGen_[slot]=-1;
    }
}

int App::FindFileIndex(const std::wstring &path) const {
    for (int i = 0; i < (int)files_.size(); ++i)
        if (_wcsicmp(files_[i].path.c_str(), path.c_str()) == 0) return i;
    return -1;
}

void App::SchedulePrefetch() {
    if (!cfg_.prefetch || current_ < 0 || files_.empty() || decodeDebounce_) return;
    const DecodeOptions opts = Options();
    const bool foreground = loading_ && image_ && cfg_.autoHardware && !streak_ &&
        LowerExt(CurrentPath())==L".cr3" && !prefetchPending_.count(CacheKeyFor(CurrentPath(),opts));
    auto freeSlot = [&]() -> int {
        for(int i=0;i<maxSlots;i++)if(!prefetchBusy_[i])return i;
        return -1;
    };
    auto tryIndex = [&](int idx) -> bool {
        if (idx < 0 || idx >= (int)files_.size()) return false;
        int slot = freeSlot();
        if (slot < 0) return false;
        const std::wstring &p = files_[idx].path;
        std::wstring key = CacheKeyFor(p, opts);
        if (cache_.Contains(key) || prefetchFailed_.count(key) ||
            prefetchPending_.count(key))
            return false;
        int gen = ++prefetchEpoch_;
        prefetchPending_.insert(key);
        slotKey_[slot] = key;
        prefetchBusy_[slot] = true;
        prefetchSlotGen_[slot] = gen;
        prefetchWorkers_[slot].Request(p, opts, gen, true);
        PfLog(L"request slot=%d dir=%d idx=%d bytes=%llu/%llu %ls", slot, navDir_, idx,
              (unsigned long long)cache_.Bytes(), (unsigned long long)cache_.Limit(),
              p.c_str());
        return true;
    };
    // 只有确实很小的缓存（<2GB）才在接近上限时收窄预取，避免反复淘汰/重解；
    // 留出当前帧和反方向缓存，避免共享纹理不足而退回内存。
    bool tight = cache_.Limit() < (size_t)(2048u << 20) &&
                 cache_.Bytes() + (size_t)(300u << 20) >= cache_.Limit();
    int ahead = tight ? std::min(1, cfg_.prefetchAhead) : cfg_.prefetchAhead;
    int behind = tight ? 0 : cfg_.prefetchBehind;

    if(opts.interop && image_ && (image_->cuda||image_->directCompute)){
        size_t frame=size_t(image_->w)*image_->h*4;
        size_t budget=image_->cuda?CudaShareLimit():ComputeShareLimit();
        // Only expand for steady navigation. Budget two extra frames for
        // display and replacement, and leave room for the reverse direction.
        if(frame && !tight && cfg_.autoHardware && streak_>=2 && ahead>=3 &&
           GetTickCount64()-lastStep_<450 && budget/frame>=8){
            int capacity=int(budget/frame)-behind-2;
            bool canon=LowerExt(CurrentPath())==L".cr3" && !opts.crxGpu;
            int desired=canon?std::min(8,maxSlots):std::min(5,maxSlots);
            // Bound concurrent CR3 starts now that entropy decoding can outrun display.
            if(canon) desired=std::min(desired,ahead+1);
            ahead=std::max(ahead,std::min(desired,capacity));
        }
        if(cfg_.autoHardware && frame){
            auto now=GetTickCount64();
            if(now>=feedback_.nextProbe){
                feedback_.nextProbe=now+1000;
                MEMORYSTATUSEX mem{}; mem.dwLength=sizeof mem;
                GlobalMemoryStatusEx(&mem);
                DXGI_QUERY_VIDEO_MEMORY_INFO v{};
                IDXGIDevice *dx=nullptr;
                IDXGIAdapter *adapter=nullptr;
                IDXGIAdapter3 *a3=nullptr;
                if(SUCCEEDED(opts.interop->QueryInterface(IID_PPV_ARGS(&dx))) &&
                   SUCCEEDED(dx->GetAdapter(&adapter)) &&
                   SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(&a3))))
                    a3->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&v);
                SafeRelease(a3); SafeRelease(adapter); SafeRelease(dx);
                feedback_.memory(mem.ullAvailPhys,v.Budget,v.CurrentUsage,frame);
                // Allow a deeper reverse history only after an actual turn, with DXGI headroom.
                const size_t free = v.Budget>v.CurrentUsage ? v.Budget-v.CurrentUsage : 0;
                bool deep = image_->cuda && feedback_.lastTurn && now-feedback_.lastTurn<4000 &&
                    (!feedback_.lastSkip || now-feedback_.lastSkip>4000) &&
                    !feedback_.pressure && !tight && GetCudaInfo().vramMB>=7680 &&
                    free >= (feedback_.history ? 1024ull : 2048ull)*1024*1024;
                SetCudaHistoryBudget(deep);
                feedback_.history=deep;
                if(image_->cuda)budget=CudaShareLimit();
            }
            if(feedback_.pressure)behind=0;
            int capacity=std::max(1,int(budget/frame)-behind-2);
            ahead=feedback_.depth(std::min(ahead,capacity));
            PfLog(L"policy ahead=%d unpack=%.1f gpu=%.1f step=%.1f hit=%.2f pressure=%d",
                  ahead,feedback_.unpack,feedback_.gpu,feedback_.interval,feedback_.hits,int(feedback_.pressure));
        }
        // A cancelled frame may still be leased by the renderer during a jump.
        if(foreground && frame && budget/frame>=5)budget-=frame;
        if(frame && cache_.Bytes()+2*frame>budget){
            std::vector<std::wstring> keep;
            if(foreground)keep.push_back(imageKey_);
            for(int n=-behind;n<=ahead;n++){
                int i=current_+n*(navDir_>=0?1:-1);
                if(i>=0&&i<int(files_.size()))keep.push_back(CacheKeyFor(files_[i].path,opts));
            }
            cache_.ReserveShared(budget,frame,keep);
        }
    }
    // Do not put new speculative decodes in front of a foreground miss.
    // OnDecodeDone fills the window as soon as the requested frame arrives.
    if(foreground)return;
    if (loading_ && overdue_ >= 2) { behind = 0; ahead = std::min(ahead, 2); }
    // 优先按当前翻页方向铺开，再补反方向与近邻。
    int dir = navDir_ >= 0 ? 1 : -1;
    for (int d = 1; d <= ahead; ++d) {
        if (tryIndex(current_ + d * dir) && freeSlot() < 0) return;
    }
    // A much larger next burst needs more unpack time. Use already decoded metadata,
    // never open files on the UI thread or increase the number of worker slots.
    if (cfg_.autoHardware && image_ && image_->cuda && !feedback_.pressure && !tight &&
        (!feedback_.lastSkip || GetTickCount64()-feedback_.lastSkip>1000) && streak_>=3 && maxSlots>=6 && ahead>=2 && GetCudaInfo().vramMB>=6000) {
        const uint64_t pixels=uint64_t(image_->w)*image_->h;
        for(int d=1;d<=std::min(8,maxSlots);++d){
            const int i=current_+d*dir;
            if(i<0 || i>=int(files_.size()))break;
            const auto it=thumbs_.find(files_[i].path);
            if(it==thumbs_.end() || !it->second)continue;
            const auto next=it->second->rawPixels;
            if(next>pixels*2 && LowerExt(files_[i].path)==L".cr3"){
                if(d>ahead && next*4<=CudaShareLimit()/6)tryIndex(i);
                break;
            }
        }
    }
    for (int d = 1; d <= behind; ++d) {
        if (tryIndex(current_ - d * dir) && freeSlot() < 0) return;
    }
}

void App::RequestVisibleThumbs() {
    if (files_.empty()) return;
    if (layout_.thumbCount <= 0) return;
    const int anchor = stripBrowsing_ ? layout_.thumbFirst + layout_.thumbCount / 2 : current_;
    if (current_ >= 0) {
        for (const std::wstring &dropped : thumbWorker_.SetFocus(
                 anchor, layout_.thumbFirst,
                 layout_.thumbFirst + layout_.thumbCount - 1))
            thumbPending_.erase(dropped);
    }
    int first = std::max(0, layout_.thumbFirst - 2);
    int last = std::min((int)files_.size() - 1, layout_.thumbFirst + layout_.thumbCount + 3);
    // 可视窗口优先：cls 0 的任务按“离窗口多远”排序，窗口内最先出图，
    // 翻页后不会先看到一排黑色占位。
    for (int i = first; i <= last; ++i) {
        const std::wstring &p = files_[i].path;
        thumbUse_[p] = ++useCounter_;
        if (thumbs_.count(p) || thumbErrors_.count(p)) continue;
        if (thumbPending_.insert(p).second) thumbWorker_.Request(p, i, 0);
    }
    if (current_ >= 0) {
        const std::wstring &p = files_[current_].path;
        thumbUse_[p] = ++useCounter_;
        if (!thumbs_.count(p) && !thumbErrors_.count(p) && thumbPending_.insert(p).second)
            thumbWorker_.Request(p, current_, 0);
        // 浏览中心前后各 32 张作为附近预取。翻页时先保证当前窗口出图，
        // 这一圈随后补齐，所以往后翻几百张也不会出现“条带空着等解码”。
        const int radius = 32;
        int lo = std::max(0, anchor - radius);
        int hi = std::min((int)files_.size() - 1, anchor + radius);
        for (int i = lo; i <= hi; ++i) {
            const std::wstring &q = files_[i].path;
            if (thumbs_.count(q) || thumbErrors_.count(q)) continue;
            if (thumbPending_.insert(q).second) thumbWorker_.Request(q, i, 1);
        }
    }
}

void App::EnsureCurrentThumbVisible() {
    stripBrowsing_=false;
    ArrangeStrip(true);
    hotThumb_=ThumbAt(mouse_.x,mouse_.y);
}

void App::FitView() {
    if (!image_) return;
    zoom_ = FitZoom();
    fit_ = true;
    cx_ = image_->w * 0.5f;
    cy_ = image_->h * 0.5f;
}

void App::ActualSize() {
    if (!image_) return;
    auto &af=image_->exif.focus;
    cx_=image_->w*(af.empty()?.5f:af.front().x);
    cy_=image_->h*(af.empty()?.5f:af.front().y);
    zoom_ = 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
    fit_ = false;
    ClampView();
}

float App::FitZoom() const {
    if (!image_ || image_->w <= 0 || image_->h <= 0) return 1.0f;
    float actual = 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
    float vw = std::max(40.0f, RW(layout_.viewport));
    float vh = std::max(40.0f, RH(layout_.viewport));
    float s = std::min(vw / (float)image_->w, vh / (float)image_->h);
    s = std::min(s, actual);
    return std::max(0.01f, s);
}

void App::ZoomAt(float sx, float sy, float factor) {
    if (!image_) return;
    float actual = 96.0f / (float)std::max<UINT>(96, ren_.Dpi());
    float minZoom = FitZoom() * 0.5f;
    float maxZoom = actual * 12.0f;
    float vw = std::max(1.0f, RW(layout_.viewport));
    float vh = std::max(1.0f, RH(layout_.viewport));
    float ix = cx_ + (sx - vw * 0.5f) / zoom_;
    float iy = cy_ + (sy - vh * 0.5f) / zoom_;
    float nz = ClampF(zoom_ * factor, minZoom, maxZoom);
    if (std::fabs(nz - zoom_) < 0.00001f) return;
    zoom_ = nz;
    fit_ = false;
    cx_ = ix - (sx - vw * 0.5f) / zoom_;
    cy_ = iy - (sy - vh * 0.5f) / zoom_;
    ClampView();
}

void App::ClampView() {
    if (!image_) return;
    float vw = std::max(1.0f, RW(layout_.viewport));
    float vh = std::max(1.0f, RH(layout_.viewport));
    float hw = vw * 0.5f / zoom_;
    float hh = vh * 0.5f / zoom_;
    if (image_->w * zoom_ <= vw) cx_ = image_->w * 0.5f;
    else cx_ = ClampF(cx_, hw, image_->w - hw);
    if (image_->h * zoom_ <= vh) cy_ = image_->h * 0.5f;
    else cy_ = ClampF(cy_, hh, image_->h - hh);
}

void App::ToggleDemosaic() {
    cfg_.demosaic = !cfg_.demosaic;
    cfg_.Save(configPath_);
    Toast(cfg_.demosaic ? L"去马赛克：开（全分辨率 RGB）" : L"去马赛克：关（CFA 原始视图）");
    ReloadCurrent();
}

void App::ToggleSharpen() {
    cfg_.sharpen = !cfg_.sharpen;
    cfg_.Save(configPath_);
    Toast(cfg_.sharpen ? L"捕获锐化：开（仅亮度细节，不降噪）" : L"捕获锐化：关");
    ReloadCurrent();
}

void App::ToggleColorMode() {
    cfg_.colorMode = cfg_.colorMode == 0 ? 1 : 0;
    cfg_.Save(configPath_);
    Toast(cfg_.colorMode == 1 ? L"色彩：优先使用相机嵌入矩阵" : L"色彩：优先使用内置相机矩阵");
    ReloadCurrent();
}

void App::ToggleTone() {
    cfg_.tone = cfg_.tone == 1 ? 0 : 1;
    cfg_.Save(configPath_);
    Toast(cfg_.tone == 1 ? L"色调：AgX（高光滚降，中间调提亮）"
                         : L"色调：RawLens 场景曲线（C1 式肩部）");
    ReloadCurrent();
}

void App::CycleQuality() {
    static const int seq[] = {11, 13, 12, 4, 3, 2, 0};
    int cur = cfg_.demosaicQuality;
    int next = 11;
    for (int i = 0; i < 7; ++i) {
        if (seq[i] == cur) {
            next = seq[(i + 1) % 7];
            break;
        }
    }
    if((!cfg_.cuda || !GpuAvailable()) && next==13)next=12;
    SetQuality(next);
}

void App::SetQuality(int next) {
    cfg_.demosaicQuality = next;
    cfg_.Save(configPath_);
    if (next == 13 && (!cfg_.cuda || !GpuAvailable()))
        Toast(L"RCD 需要 GPU，当前 CPU 将使用 AAHD（重解码当前图）");
    else
        Toast(std::wstring(L"去马赛克算法：") + QualityName(next) + L"（重解码当前图）");
    ReloadCurrent();
}

void App::ToggleGpu() {
    if (!cfg_.cuda && !GpuAvailable()){
        Toast(L"未检测到支持 GPU 解码的设备，请检查显卡驱动");
        return;
    }
    cfg_.autoHardware=false;
    cfg_.cuda=!cfg_.cuda;
    cfg_.Save(configPath_);
    if(!cfg_.cuda)Toast(L"GPU 解码已关闭，使用 CPU");
    else if(!cfg_.demosaic||cfg_.noiseReduction||
            (cfg_.demosaicQuality!=14&&cfg_.demosaicQuality!=11&&cfg_.demosaicQuality!=13&&
             (!PreferCuda()||cfg_.demosaicQuality!=3)))
        Toast(L"GPU 解码已启用，当前选项使用 CPU，可在解码菜单切换算法");
    else Toast(L"GPU 解码已启用 · "+(PreferCuda()?GetCudaInfo().name:ComputeName()));
    ReloadCurrent();
}

void App::DoKeep() {
    std::wstring p = CurrentPath();
    if (p.empty()) return;
    DisarmBulkDelete();
    cachedUnkept_=-1;
    bool keep = tags_.ToggleKeep(p);
    Toast(keep ? L"已标记保留" : L"已取消保留");
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::DoDelete() {
    std::wstring p = CurrentPath();
    if (p.empty()) return;
    DisarmBulkDelete();
    std::wstring name = FileNameOf(p);
    IFileOperation *op = nullptr;
    IShellItem *item = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_FileOperation, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&op));
    if (SUCCEEDED(hr) && op) {
        op->SetOperationFlags(FOF_ALLOWUNDO | FOFX_RECYCLEONDELETE | FOF_NOCONFIRMATION |
                              FOF_SILENT | FOF_NOERRORUI);
        hr = SHCreateItemFromParsingName(p.c_str(), nullptr, IID_PPV_ARGS(&item));
        if (SUCCEEDED(hr) && item) {
            hr = op->DeleteItem(item, nullptr);
            if (SUCCEEDED(hr)) {
                hr = op->PerformOperations();
                BOOL aborted = FALSE;
                if (SUCCEEDED(hr)) op->GetAnyOperationsAborted(&aborted);
                if (aborted) hr = E_ABORT;
            }
        }
    }
    SafeRelease(item);
    SafeRelease(op);
    if (FAILED(hr)) {
        Toast(L"删除失败：文件可能被占用或回收站不可用");
        return;
    }

    thumbs_.erase(p);
    thumbErrors_.erase(p);
    thumbUse_.erase(p);
    thumbPending_.erase(p);
    auto itb = thumbBmps_.find(p);
    if (itb != thumbBmps_.end()) {
        SafeRelease(itb->second);
        thumbBmps_.erase(itb);
    }
    if (imageKey_ == CurrentCacheKey()) {
        auto itg = gpuBmps_.find(imageKey_);
        if (itg != gpuBmps_.end()) {
            SafeRelease(itg->second.bmp);
            gpuBmps_.erase(itg);
        }
    }
    for (auto o : {0, 2, 3, 11}) {
        DecodeOptions opt = Options();
        opt.quality = o;
        cache_.Erase(CacheKeyFor(p, opt));
    }
    int idx = current_;
    image_.reset();
    imagePath_.clear();
    imageKey_.clear();
    ReleaseHistPaths();
    cachedUnkept_=-1;
    files_.erase(files_.begin() + idx);
    current_ = -1;
    if (files_.empty()) {
        layout_.thumbFirst = 0;
        SetWindowTextW(hwnd_, L"RAW Lens");
        Toast(L"已移入回收站：" + name);
    } else {
        int next = std::min(idx, (int)files_.size() - 1);
        Toast(L"已移入回收站：" + name);
        SelectFile(next, true);
    }
    InvalidateRect(hwnd_, nullptr, FALSE);
}

int App::UnkeptCount() const {
    if(cachedUnkept_>=0)return cachedUnkept_;
    int n = 0;
    for (const auto &f : files_)
        if (!tags_.Get(f.path).keep) ++n;
    return cachedUnkept_=n;
}

void App::DisarmBulkDelete() {
    if (!bulkArmed_ && bulkTargets_.empty()) return;
    bulkArmed_ = false;
    bulkTargets_.clear();
    KillTimer(hwnd_, 3);
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::DoDeleteAll() {
    if (files_.empty()) return;
    ULONGLONG now = GetTickCount64();
    if (!bulkArmed_ || now >= bulkDeadline_ || bulkTargets_.empty()) {
        std::vector<std::wstring> targets;
        targets.reserve(files_.size());
        for (const auto &f : files_)
            if (!tags_.Get(f.path).keep) targets.push_back(f.path);
        if (targets.empty()) {
            Toast(L"全部图片已标记保留，没有可删除的文件");
            return;
        }
        bulkTargets_ = std::move(targets);
        bulkArmed_ = true;
        bulkDeadline_ = now + 5000;
        SetTimer(hwnd_, 3, 120, nullptr);
        Toast(L"再次点击确认：将 " + FormatInt((int)bulkTargets_.size()) +
                  L" 张未保留图片移入回收站", 5200);
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }

    // 确认后删除的是第一次点击时锁定的列表，避免确认期间标记变化导致误删。
    std::vector<std::wstring> targets;
    targets.swap(bulkTargets_);
    bulkArmed_ = false;
    KillTimer(hwnd_, 3);

    std::wstring currentPath = CurrentPath();
    int oldCurrent = current_;
    int total = (int)files_.size();

    IFileOperation *op = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_FileOperation, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&op));
    int queued = 0;
    if (SUCCEEDED(hr) && op) {
        op->SetOperationFlags(FOF_ALLOWUNDO | FOFX_RECYCLEONDELETE | FOF_NOCONFIRMATION |
                              FOF_SILENT | FOF_NOERRORUI);
        for (const auto &p : targets) {
            IShellItem *item = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(p.c_str(), nullptr, IID_PPV_ARGS(&item))) &&
                item) {
                if (SUCCEEDED(op->DeleteItem(item, nullptr))) ++queued;
            }
            SafeRelease(item);
        }
        if (queued > 0) {
            hr = op->PerformOperations();
            BOOL aborted = FALSE;
            if (SUCCEEDED(hr)) op->GetAnyOperationsAborted(&aborted);
            if (aborted) hr = E_ABORT;
        } else {
            hr = E_FAIL;
        }
    }
    SafeRelease(op);

    struct WLess {
        bool operator()(const std::wstring &a, const std::wstring &b) const {
            return _wcsicmp(a.c_str(), b.c_str()) < 0;
        }
    };
    std::set<std::wstring, WLess> removed;
    for (const auto &p : targets) {
        SetLastError(ERROR_SUCCESS);
        DWORD attr = GetFileAttributesW(MakeLongPath(p).c_str());
        if (attr == INVALID_FILE_ATTRIBUTES) {
            DWORD err = GetLastError();
            if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) removed.insert(p);
        }
    }
    if (removed.empty()) {
        Toast(FAILED(hr) ? L"批量删除失败：文件可能被占用或回收站不可用"
                         : L"没有文件被移入回收站");
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }

    int removedBefore = 0;
    for (int i = 0; i < oldCurrent && i < total; ++i)
        if (removed.count(files_[i].path)) ++removedBefore;
    bool currentRemoved = !currentPath.empty() && removed.count(currentPath) > 0;

    DecodeOptions optBase = Options();
    for (const auto &p : removed) {
        thumbs_.erase(p);
        thumbErrors_.erase(p);
        thumbUse_.erase(p);
        thumbPending_.erase(p);
        auto itb = thumbBmps_.find(p);
        if (itb != thumbBmps_.end()) {
            SafeRelease(itb->second);
            thumbBmps_.erase(itb);
        }
        std::wstring prefix = p + L"|";
        for (auto itg = gpuBmps_.begin(); itg != gpuBmps_.end();) {
            if (_wcsnicmp(itg->first.c_str(), prefix.c_str(), prefix.size()) == 0) {
                SafeRelease(itg->second.bmp);
                itg = gpuBmps_.erase(itg);
            } else {
                ++itg;
            }
        }
        for (auto o : {0, 2, 3, 11}) {
            DecodeOptions opt = optBase;
            opt.quality = o;
            cache_.Erase(CacheKeyFor(p, opt));
        }
    }

    std::vector<RawFile> kept;
    kept.reserve(files_.size() - removed.size());
    for (auto &f : files_) {
        if (removed.count(f.path)) continue;
        kept.push_back(std::move(f));
    }
    cachedUnkept_=-1;
    files_ = std::move(kept);

    if (currentRemoved) {
        image_.reset();
        imagePath_.clear();
        imageKey_.clear();
        ReleaseHistPaths();
        current_ = -1;
        if (files_.empty()) {
            layout_.thumbFirst = 0;
            SetWindowTextW(hwnd_, L"RAW Lens");
        } else {
            int next = std::min(oldCurrent - removedBefore, (int)files_.size() - 1);
            if (next < 0) next = 0;
            SelectFile(next, true);
        }
    } else if (!currentPath.empty()) {
        current_ = -1;
        for (int i = 0; i < (int)files_.size(); ++i) {
            if (_wcsicmp(files_[i].path.c_str(), currentPath.c_str()) == 0) {
                current_ = i;
                break;
            }
        }
    }

    int failed = (int)targets.size() - (int)removed.size();
    if (failed > 0)
        Toast(L"已移入回收站 " + FormatInt((int)removed.size()) + L" 张，" +
                  FormatInt(failed) + L" 张失败");
    else
        Toast(L"已移入回收站 " + FormatInt((int)removed.size()) + L" 张，保留 " +
                  FormatInt((int)files_.size()) + L" 张");
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::SetRating(int r) {
    std::wstring p = CurrentPath();
    if (p.empty()) return;
    TagInfo t = tags_.Get(p);
    int nr = r;
    if (r > 0 && t.rating == r) nr = 0;
    tags_.SetRating(p, nr);
    if (nr > 0) Toast(L"评分：" + FormatInt(nr) + L" 星");
    else Toast(L"已清除评分");
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::Toast(const std::wstring &s, int ms) {
    if(captureSlot_>=0)return;
    toast_ = s;
    toastUntil_ = GetTickCount64() + (ULONGLONG)std::max(300, ms);
    if (!toastTimer_) {
        SetTimer(hwnd_, 2, 120, nullptr);
        toastTimer_ = true;
    }
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void App::SaveConfig() {
    SaveWindowGeometry(cfg_, hwnd_);
    if (!root_.empty()) cfg_.lastFolder = root_;
    cfg_.Save(configPath_);
}

ID2D1Bitmap *App::EnsureCurrentBitmap() {
    if (!image_ || imageKey_.empty()) return nullptr;
    auto it = gpuBmps_.find(imageKey_);
    if (it != gpuBmps_.end() && it->second.bmp) {
        it->second.use = ++useCounter_;
        return it->second.bmp;
    }
    ID2D1Bitmap *bmp = image_->texture ? ren_.SharedBitmap(image_->texture.get()) :
        ren_.CreateBitmap(image_->bgra.data(), image_->w, image_->h);
    if(!bmp && image_->texture){
        ren_.DisableSharing();
        image_.reset();
        cache_.Clear();
        ReloadCurrent();
        return nullptr;
    }
    if (!bmp) {
        for (auto &kv : gpuBmps_) {
            if (kv.first != imageKey_) {
                SafeRelease(kv.second.bmp);
            }
        }
        for (auto it2 = gpuBmps_.begin(); it2 != gpuBmps_.end();) {
            if (!it2->second.bmp) it2 = gpuBmps_.erase(it2);
            else ++it2;
        }
        bmp = ren_.CreateBitmap(image_->bgra.data(), image_->w, image_->h);
    }
    if (!bmp) return nullptr;
    GpuEntry &e = gpuBmps_[imageKey_];
    SafeRelease(e.bmp);
    e.bmp = bmp;
    e.lease = image_->texture;
    e.use = ++useCounter_;
    int limit = ClampI(cfg_.gpuBitmapCache, 1, 6);
    while ((int)gpuBmps_.size() > limit) {
        auto victim = gpuBmps_.end();
        uint64_t best = UINT64_MAX;
        for (auto i2 = gpuBmps_.begin(); i2 != gpuBmps_.end(); ++i2) {
            if (i2->first == imageKey_) continue;
            if (i2->second.use < best) {
                best = i2->second.use;
                victim = i2;
            }
        }
        if (victim == gpuBmps_.end()) break;
        SafeRelease(victim->second.bmp);
        gpuBmps_.erase(victim);
    }
    return bmp;
}

ID2D1Bitmap *App::GetThumbBitmap(const std::wstring &path) {
    auto it = thumbBmps_.find(path);
    if (it != thumbBmps_.end() && it->second) {
        auto li = std::find(thumbBmpLru_.begin(), thumbBmpLru_.end(), path);
        if (li != thumbBmpLru_.end()) thumbBmpLru_.erase(li);
        thumbBmpLru_.push_front(path);
        return it->second;
    }
    auto th = thumbs_.find(path);
    if (th == thumbs_.end() || !th->second) return nullptr;
    ID2D1Bitmap *bmp =
        ren_.CreateBitmap((const uint8_t *)th->second->bgra.data(), th->second->w, th->second->h);
    if (!bmp) return nullptr;
    thumbBmps_[path] = bmp;
    thumbBmpLru_.push_front(path);
    while (thumbBmpLru_.size() > 512) {
        std::wstring victim = thumbBmpLru_.back();
        thumbBmpLru_.pop_back();
        auto vi = thumbBmps_.find(victim);
        if (vi != thumbBmps_.end()) {
            SafeRelease(vi->second);
            thumbBmps_.erase(vi);
        }
    }
    return bmp;
}

void App::ReleaseGpuBitmaps() {
    for (auto &kv : gpuBmps_) SafeRelease(kv.second.bmp);
    gpuBmps_.clear();
    SafeRelease(previewBmp_);
    previewBmpKey_.clear();
}

void App::BuildHistPaths() {
    ReleaseHistPaths();
    if (!image_ || !cfg_.histogram) return;
    D2D1_RECT_F hi = D2D1::RectF(layout_.histCard.left + 8, layout_.histCard.top + 8,
                                 layout_.histCard.right - 8, layout_.histCard.bottom - 22);
    histGeo_[0] = ren_.BuildHistPath(image_->histR, hi);
    histGeo_[1] = ren_.BuildHistPath(image_->histG, hi);
    histGeo_[2] = ren_.BuildHistPath(image_->histB, hi);
    histGeo_[3] = ren_.BuildHistPath(image_->histL, hi);
    histKey_ = imageKey_;
}

void App::ReleaseHistPaths() {
    for (auto &g : histGeo_) SafeRelease(g);
    histKey_.clear();
}

float App::ViewportCx() const {
    return layout_.viewport.left + RW(layout_.viewport) * 0.5f;
}

float App::ViewportCy() const {
    return layout_.viewport.top + RH(layout_.viewport) * 0.5f;
}

bool App::PointIn(const D2D1_RECT_F &r, float x, float y) const {
    return x >= r.left && x < r.right && y >= r.top && y < r.bottom;
}

int App::ThumbAt(float x, float y) const {
    if (files_.empty()) return -1;
    for (int k = 0; k < layout_.thumbCount; ++k) {
        int idx = layout_.thumbFirst + k;
        if (idx >= (int)files_.size()) break;
        if (PointIn(layout_.ThumbRect(k), x, y)) return idx;
    }
    return -1;
}

int App::HitTest(float x, float y) const {
    if (current_ >= 0) {
        if (PointIn(layout_.keep, x, y)) return HOT_KEEP;
        if (PointIn(layout_.remove, x, y)) return HOT_DELETE;
    }
    if (PointIn(layout_.bulk, x, y) && UnkeptCount() > 0) return HOT_BULK;
    if (PointIn(layout_.btnMin, x, y)) return HOT_MIN;
    if (PointIn(layout_.btnMax, x, y)) return HOT_MAX;
    if (PointIn(layout_.btnClose, x, y)) return HOT_CLOSE;
    for(int i=0;i<6;++i)if(PointIn(layout_.menus[i],x,y))return HOT_MENU+i;
    if (PointIn(layout_.strip, x, y)) {
        if (ThumbAt(x, y) >= 0) return HOT_THUMB;
        return HOT_NONE;
    }
    if (current_ >= 0 && files_.size() > 1) {
        if (PointIn(layout_.chevL, x, y)) return HOT_CHEV_L;
        if (PointIn(layout_.chevR, x, y)) return HOT_CHEV_R;
    }
    if (PointIn(layout_.viewport, x, y)) return image_ ? HOT_IMAGE : HOT_OPEN;
    return HOT_NONE;
}

bool App::IsCaptionArea(int px, int py) const {
    float dpi = (float)std::max<UINT>(96, ren_.Dpi());
    float x = (float)px * 96.0f / dpi;
    float y = (float)py * 96.0f / dpi;
    if (x < 0 || y < 0 || y >= kTopH) return false;
    if (x >= layout_.top.right) return false;
    return HitTest(x, y) == HOT_NONE;
}

void App::ClearHover() {
    if (hot_ != HOT_NONE) {
        hot_ = HOT_NONE;
        hotThumb_ = -1;
        InvalidateRect(hwnd_, nullptr, FALSE);
    }
}

void App::ActivateHot(int hot) {
    switch (hot) {
    case HOT_KEEP: Execute(KEEP_PHOTO); break;
    case HOT_DELETE: Execute(VK_DELETE); break;
    case HOT_BULK: Execute(BULK); break;
    case HOT_CHEV_L: Execute(VK_LEFT); break;
    case HOT_CHEV_R: Execute(VK_RIGHT); break;
    case HOT_OPEN: OpenFolderDialog(); break;
    case HOT_THUMB:
        if (pressedThumb_ >= 0 && pressedThumb_ < (int)files_.size())
            SelectFile(pressedThumb_);
        break;
    case HOT_IMAGE:
        // 左键在图片区域只用于拖动，单击不触发任何操作。
        break;
    case HOT_MIN: ShowWindow(hwnd_, SW_MINIMIZE); break;
    case HOT_MAX: ShowWindow(hwnd_, IsZoomed(hwnd_) ? SW_RESTORE : SW_MAXIMIZE); break;
    case HOT_CLOSE: PostMessageW(hwnd_, WM_CLOSE, 0, 0); break;
    default:
        if(hot>=HOT_MENU && hot<HOT_MENU+6)ShowMenu(hot-HOT_MENU);
        break;
    }
}

void App::SetCursorFor(int hot) {
    LPCWSTR cur = IDC_ARROW;
    if (hot == HOT_IMAGE) cur = dragging_ ? IDC_SIZEALL : IDC_HAND;
    else if (hot == HOT_MIN || hot == HOT_MAX || hot == HOT_CLOSE) cur = IDC_ARROW;
    else if (hot != HOT_NONE) cur = IDC_HAND;
    SetCursor(LoadCursorW(nullptr, cur));
}

std::wstring App::TooltipAt(float x, float y) const {
    (void)x;
    (void)y;
    return L"";
}

void App::StartLoadingAnimation() {
    if (!animTimer_) {
        SetTimer(hwnd_, 1, 33, nullptr);
        animTimer_ = true;
    }
}

void App::StopLoadingAnimation() {
    if (animTimer_) {
        KillTimer(hwnd_, 1);
        animTimer_ = false;
    }
}
