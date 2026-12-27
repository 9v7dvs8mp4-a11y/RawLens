#include "app.h"
#include <windowsx.h>

static App *g_app = nullptr;

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_NCCREATE) {
        auto *cs = (CREATESTRUCTW *)lp;
        g_app = (App *)cs->lpCreateParams;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR)g_app);
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    App *app = (App *)GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    if (!app) app = g_app;
    if (msg == WM_NCCALCSIZE && wp == TRUE) {
        // 去掉系统标题栏/边框，客户区覆盖整个窗口；缩放热区由 WM_NCHITTEST 提供。
        auto *p = (NCCALCSIZE_PARAMS *)lp;
        if (p) {
            RECT &r = p->rgrc[0];
            MONITORINFO mi{};
            mi.cbSize = sizeof(mi);
            if (GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mi)) {
                // 最大化时把客户区收进工作区，避免盖住任务栏。
                if (r.left <= mi.rcMonitor.left && r.top <= mi.rcMonitor.top &&
                    r.right >= mi.rcMonitor.right && r.bottom >= mi.rcMonitor.bottom)
                    r = mi.rcWork;
            }
        }
        return 0;
    }
    if (msg == WM_NCHITTEST) {
        // 无标题栏窗口：自己提供 8 个方向的缩放热区，顶部栏空白区作为拖动区。
        POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
        RECT wr{};
        GetWindowRect(hwnd, &wr);
        UINT dpi = GetDpiForWindow(hwnd);
        if (!dpi) dpi = 96;
        int border = MulDiv(7, dpi, 96);
        bool canResize = !IsZoomed(hwnd);
        if (canResize && pt.x >= wr.left && pt.x < wr.right &&
            pt.y >= wr.top && pt.y < wr.bottom) {
            bool left = pt.x < wr.left + border;
            bool right = pt.x >= wr.right - border;
            bool top = pt.y < wr.top + border;
            bool bottom = pt.y >= wr.bottom - border;
            if (top && left) return HTTOPLEFT;
            if (top && right) return HTTOPRIGHT;
            if (bottom && left) return HTBOTTOMLEFT;
            if (bottom && right) return HTBOTTOMRIGHT;
            if (left) return HTLEFT;
            if (right) return HTRIGHT;
            if (top) return HTTOP;
            if (bottom) return HTBOTTOM;
        }
        POINT cp = pt;
        ScreenToClient(hwnd, &cp);
        if (app && app->IsCaptionArea(cp.x, cp.y)) return HTCAPTION;
        return HTCLIENT;
    }
    if (msg == WM_NCMOUSEMOVE) {
        if (app) app->ClearHover();
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    if (msg == WM_PAINT) {
        if (app) {
            app->OnPaint();
            return 0;
        }
        PAINTSTRUCT ps;
        BeginPaint(hwnd, &ps);
        EndPaint(hwnd, &ps);
        return 0;
    }
    if (msg == WM_ERASEBKGND) return 1;
    if (msg == WM_GETMINMAXINFO) {
        auto *mm = (MINMAXINFO *)lp;
        // 先让系统填入工作区/最大化默认值，再覆盖最小尺寸。
        DefWindowProcW(hwnd, msg, wp, lp);
        UINT dpi = hwnd ? GetDpiForWindow(hwnd) : 96;
        if (!dpi) dpi = 96;
        // 顶部栏需要同时容纳功能按钮和窗口控制按钮。
        mm->ptMinTrackSize.x = MulDiv(960, dpi, 96);
        mm->ptMinTrackSize.y = MulDiv(680, dpi, 96);
        return 0;
    }
    if (app) return app->HandleMessage(msg, wp, lp);
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void EnableDpiAwareness() {
    HMODULE user32 = GetModuleHandleW(L"user32.dll");
    if (user32) {
        using SetDpiCtxFn = BOOL(WINAPI *)(HANDLE);
        auto fn = (SetDpiCtxFn)GetProcAddress(user32, "SetProcessDpiAwarenessContext");
        if (fn) {
            // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            if (fn((HANDLE)(INT_PTR)-4)) return;
        }
        using SetDpiAwareFn = BOOL(WINAPI *)();
        auto old = (SetDpiAwareFn)GetProcAddress(user32, "SetProcessDPIAware");
        if (old) {
            old();
            return;
        }
    }
}

static void ApplyDarkTitleBar(HWND hwnd) {
    BOOL dark = TRUE;
    if (FAILED(DwmSetWindowAttribute(hwnd, 20, &dark, sizeof(dark))))
        DwmSetWindowAttribute(hwnd, 19, &dark, sizeof(dark));
    // Windows 11：把可缩放边框染成与界面一致的深色（失败则忽略）。
    COLORREF border = RGB(11, 12, 15);
    DwmSetWindowAttribute(hwnd, 34, &border, sizeof(border));
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR cmdLine, int) {
    EnableDpiAwareness();
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    Config bootCfg;
    bootCfg.Load(GetConfigDir(L"rawlens.ini"));

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW | CS_DBLCLKS;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    auto appIcon = [hInst](int size) {
        return static_cast<HICON>(LoadImageW(hInst, MAKEINTRESOURCEW(101), IMAGE_ICON,
                                             size, size, LR_DEFAULTCOLOR));
    };
    wc.hIcon = appIcon(GetSystemMetrics(SM_CXICON));
    wc.hIconSm = appIcon(GetSystemMetrics(SM_CXSMICON));
    wc.hbrBackground = CreateSolidBrush(RGB(11, 12, 15));
    wc.lpszClassName = L"RawLensWindow";
    if (!RegisterClassExW(&wc)) return 1;

    int winW = bootCfg.windowW > 0 ? bootCfg.windowW : 1500;
    int winH = bootCfg.windowH > 0 ? bootCfg.windowH : 920;
    if (winW < 960) winW = 960;
    if (winH < 680) winH = 680;
    // 配置中窗口几何按 DIP（96 DPI 逻辑像素）保存，创建前换算为物理像素。
    UINT dpi = 96;
    HDC screenDc = GetDC(nullptr);
    if (screenDc) {
        dpi = (UINT)GetDeviceCaps(screenDc, LOGPIXELSX);
        ReleaseDC(nullptr, screenDc);
    }
    if (dpi < 72) dpi = 96;
    int pxW = MulDiv(winW, dpi, 96);
    int pxH = MulDiv(winH, dpi, 96);
    // 可缩放的无标题栏窗口：WM_NCCALCSIZE 去掉系统边框，
    // 客户区就是完整窗口；缩放热区与拖动区由 WM_NCHITTEST 提供。
    DWORD style = WS_OVERLAPPED | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU;

    // 物理像素坐标：限制在目标显示器工作区内。
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    POINT anchor{MulDiv(bootCfg.windowX, dpi, 96), MulDiv(bootCfg.windowY, dpi, 96)};
    if (bootCfg.windowX < 0 || bootCfg.windowY < 0) anchor = POINT{0, 0};
    RECT work{0, 0, 1707, 1067};
    if (GetMonitorInfoW(MonitorFromPoint(anchor, MONITOR_DEFAULTTONEAREST), &mi)) work = mi.rcWork;
    int workW = work.right - work.left;
    int workH = work.bottom - work.top;
    if (pxW > workW - 16) pxW = workW - 16;
    if (pxH > workH - 16) pxH = workH - 16;

    int x = anchor.x;
    int y = anchor.y;
    bool center = bootCfg.windowX < 0 || bootCfg.windowY < 0 ||
                  x + pxW > work.right || y + pxH > work.bottom ||
                  x < work.left - 200 || y < work.top - 200;
    if (center) {
        x = work.left + (workW - pxW) / 2;
        y = work.top + (workH - pxH) / 2;
    }

    auto *app = new App();
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"RAW Lens", style, x, y, pxW, pxH,
                                nullptr, nullptr, hInst, app);
    if (!hwnd) {
        delete app;
        CoUninitialize();
        return 1;
    }
    if (!app->Init(hwnd, cmdLine ? cmdLine : L"")) {
        DestroyWindow(hwnd);
        delete app;
        CoUninitialize();
        return 1;
    }
    ApplyDarkTitleBar(hwnd);
    DragAcceptFiles(hwnd, TRUE);
    ShowWindow(hwnd, SW_SHOWNORMAL);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        HWND popup=GetActiveWindow();
        if(popup && msg.message>=WM_KEYFIRST && msg.message<=WM_KEYLAST){
            wchar_t cls[64]{};
            GetClassNameW(popup,cls,64);
            if(!wcscmp(cls,L"RawLensExifPanel")&&IsDialogMessageW(popup,&msg))continue;
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    g_app = nullptr;
    delete app;
    CoUninitialize();
    return (int)msg.wParam;
}
