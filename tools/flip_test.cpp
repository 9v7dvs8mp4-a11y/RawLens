#include "app.h"
#include "menu_skin.h"
#include <chrono>
static double NowMs(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static App* instance;
struct MenuTest {
    static void select(App&a,int i){a.SelectFile(i);}
    static int index(App&a){return a.current_;}
    static int count(App&a){return int(a.files_.size());}
    static bool shared(App&a){return bool(a.image_->texture);}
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
    double paintMs=0;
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
                double paintStart=NowMs();
                SendMessageW(h,WM_PAINT,0,0);
                paintMs=NowMs()-paintStart;
                return true;
            }
            MsgWaitForMultipleObjects(0,nullptr,FALSE,10,QS_ALLINPUT);
        }while(NowMs()-start<15000);
        return false;
    };
    if(!wait(0))return 3;
    int n=MenuTest::count(app);
    if(n<3)return 4;
    if(getenv("RAWLENS_TEST_REVERSE")){
        if(n<45)return 9;
        // Jump across the folder. Keep the real message loop active
        // before reversing to a distant target. Cache hits count as usual.
        auto pump=[](int ms){
            double end=NowMs()+ms;
            while(NowMs()<end){
                MSG m;
                if(PeekMessageW(&m,nullptr,0,0,PM_REMOVE)){
                    if(m.message==WM_QUIT)return false;
                    DispatchMessageW(&m);
                }else MsgWaitForMultipleObjects(0,nullptr,FALSE,1,QS_ALLINPUT);
            }
            return true;
        };
        printf("via,target,lead_ms,ms,shared\n");
        for(auto pair : {std::pair<int,int>{42,12},{2,32},{40,21},{6,36},
                         {43,15},{1,27},{39,8},{3,34}}){
            if(!pump(160))return 10;
            double start=NowMs();
            MenuTest::select(app,pair.first);
            if(!pump(35))return 11;
            double turn=NowMs();
            MenuTest::select(app,pair.second);
            if(!wait(pair.second))return 12;
            printf("%d,%d,%.3f,%.3f,%d\n",pair.first,pair.second,turn-start,
                   NowMs()-turn,int(MenuTest::shared(app)));fflush(stdout);
        }
        DestroyWindow(h);instance=nullptr;return 0;
    }
    if(getenv("RAWLENS_TEST_SEEK")){
        // Hammer both directions without waiting for a frame in between.
        for(int target:{n-1,1,n-2,0,n/2,2,n-1,0}){
            while(MenuTest::index(app)!=target){
                int before=MenuTest::index(app);
                SendMessageW(h,WM_KEYDOWN,before<target?VK_RIGHT:VK_LEFT,0);
                if(MenuTest::index(app)==before)return 6;
                Sleep(3);
            }
            double start=NowMs();
            if(!wait(target))return 7;
            printf("target=%d settled=%.2f ms\n",target,NowMs()-start);
        }
        DestroyWindow(h);instance=nullptr;return 0;
    }
    printf("frame,ms,shared,paint_ms\n");
    const bool paced=getenv("RAWLENS_TEST_PACED")!=nullptr;
    for(int i=1;i<n;i++){
        if(paced){
            double until=NowMs()+300;
            while(NowMs()<until){
                MSG m;
                while(PeekMessageW(&m,nullptr,0,0,PM_REMOVE)){
                    if(m.message==WM_QUIT)return 8;
                    DispatchMessageW(&m);
                }
                Sleep(2);
            }
        }
        double start=NowMs();
        SendMessageW(h,WM_KEYDOWN,VK_RIGHT,0);
        if(!wait(i))return 5;
        printf("%d,%.3f,%d,%.3f\n",i,NowMs()-start,int(MenuTest::shared(app)),paintMs);fflush(stdout);
    }
    DestroyWindow(h);instance=nullptr;
    return 0;
}
