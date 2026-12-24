#include "app.h"
#include "menu_skin.h"
#include <chrono>
static double NowMs(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static App* instance;
struct MenuTest {
    static int index(App&a){return a.current_;}
    static int count(App&a){return int(a.files_.size());}
    static void configure(App&a){
        if(!a.cfg_.showFocus)a.Execute(App::SHOW_AF);
        if(!a.cfg_.followFocus)a.Execute(App::FOLLOW_AF);
        a.Execute(App::CAPTURE_KEY+1);SendMessageW(a.hwnd_,WM_KEYDOWN,'V',0);
    }
    static bool fit(App&a){return a.fit_;}
    static void disable(App&a){a.Execute(App::FOLLOW_AF);}
    static bool actual(App&a){
        if(a.fit_ || fabs(a.zoom_*a.ren_.Dpi()/96.f-1)>.001)return false;
        auto &af=a.image_->exif.focus;
        float x=a.image_->w*(af.empty()?.5f:af.front().x);
        float y=a.image_->h*(af.empty()?.5f:af.front().y);
        return fabs(a.cx_-x)<1 && fabs(a.cy_-y)<1;
    }
    static bool ready(App& a){return a.image_ && !a.loading_ && a.imagePath_==a.CurrentPath();}
};
static LRESULT CALLBACK proc(HWND h,UINT m,WPARAM w,LPARAM l){
    if(!instance)return DefWindowProcW(h,m,w,l);
    if(m==WM_PAINT){instance->OnPaint();return 0;}
    return instance->HandleMessage(m,w,l);
}
int wmain(int argc,wchar_t**argv){
    if(argc<2 || !GetEnvironmentVariableW(L"RAWLENS_TEST_COPIES",nullptr,0))return 1;
    for(auto f:{L"rawlens.ini",L"rawlens_tags.tsv"})
        if(GetFileAttributesW(JoinPath(ExeDir(),f).c_str())==INVALID_FILE_ATTRIBUTES)return 1;
    CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED);
    WNDCLASSW wc{}; wc.hInstance=GetModuleHandleW(nullptr);wc.lpszClassName=L"RawLensSmoke";
    wc.lpfnWndProc=proc;RegisterClassW(&wc);
    HWND h=CreateWindowExW(0,wc.lpszClassName,L"Test",WS_POPUP,0,0,1300,800,nullptr,nullptr,wc.hInstance,nullptr);
    App app;

    if(!h||!app.Init(h,argv[1]))return 2;
    instance=&app;
    auto wait=[&](int i){
        double start=NowMs();
        do{
            MSG msg;
            while(PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)){
                if(msg.message==WM_QUIT)return false;
                DispatchMessageW(&msg);
                if(MenuTest::index(app)==i && MenuTest::ready(app))break;
            }
            if(MenuTest::index(app)==i && MenuTest::ready(app)){
                SendMessageW(h,WM_PAINT,0,0);
                return true;
            }
            MsgWaitForMultipleObjects(0,nullptr,FALSE,10,QS_ALLINPUT);
        }while(NowMs()-start<15000);
        return false;
    };
    if(!wait(0))return 3;
    int n=MenuTest::count(app);
    if(n<3)return 4;
    MenuTest::configure(app);
    auto key=[&](int k){SendMessageW(h,WM_KEYDOWN,k,0);};
    key('V');if(!MenuTest::actual(app))return 6;
    for(int i=1;i<n;++i){
        key(VK_RIGHT);if(!wait(i)||!MenuTest::actual(app))return 10+i;
    }
    key(VK_LEFT);if(!wait(n-2)||!MenuTest::actual(app))return 30;
    key('V');if(!MenuTest::fit(app))return 31;
    key('V');MenuTest::disable(app);key(VK_RIGHT);
    if(!wait(n-1)||!MenuTest::fit(app))return 32;
    printf("focus follow, previous, fit toggle, disabled: OK (%d files)\n",n);
    DestroyWindow(h);instance=nullptr;
    return 0;
}
