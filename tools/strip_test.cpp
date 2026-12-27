#include "app.h"
#include "menu_skin.h"
#include <chrono>
static double NowMs(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static App* instance;
static int done=0,off=0;
static double work=0;
struct MenuTest {
 static bool visible(App&a,const std::wstring& path){
    auto& l=a.layout_;for(int j=0;j<l.thumbCount;j++)if(a.files_[l.thumbFirst+j].path==path)return true;return false;
 }
 static void wheel(App&a,HWND h,int dir){
    auto r=a.layout_.strip;float k=a.ren_.Dpi()/96.f;
    POINT p{LONG((r.left+30)*k),LONG((r.top+20)*k)};ClientToScreen(h,&p);
    SendMessageW(h,WM_MOUSEWHEEL,MAKEWPARAM(0,-120*dir),MAKELPARAM(p.x,p.y));
 }
 static int gaps(App&a){
    int gaps=0;auto& l=a.layout_;for(int j=0;j<l.thumbCount;j++)gaps+=!a.thumbs_.count(a.files_[l.thumbFirst+j].path);return gaps;
 }
 static bool centered(App& a){
    const auto& l=a.layout_;
    int k=a.current_-l.thumbFirst;
    if(a.stripBrowsing_ || k<0 || k>=l.thumbCount)return false;
    auto r=l.ThumbRect(k);
    const float x=(r.left+r.right)*.5f;
    if(a.ThumbAt(x,(r.top+r.bottom)*.5f)!=a.current_)return false;
    if(a.current_==0)return std::abs(r.left-l.strip.left-86)<.01f;
    if(a.current_+1==int(a.files_.size()))return std::abs(r.right-l.strip.right+14)<.01f;
    return std::abs(x-(l.viewport.left+l.viewport.right)*.5f)<.01f;
 }
 static int click(App& a,HWND h,int k){
    auto& l=a.layout_;
    if(k<0 || k>=l.thumbCount)return -1;
    auto r=l.ThumbRect(k);
    auto index=l.thumbFirst+k;
    float scale=a.ren_.Dpi()/96.f;
    auto pos=MAKELPARAM(int((r.left+r.right)*.5f*scale),int((r.top+r.bottom)*.5f*scale));
    SendMessageW(h,WM_LBUTTONDOWN,MK_LBUTTON,pos);
    SendMessageW(h,WM_LBUTTONUP,0,pos);
    return index;
 }
 static int currentSlot(App& a){return a.current_-a.layout_.thumbFirst;}
 static void log(App&a,int idx,double ms,double draw,double start){
   auto& l=a.layout_;auto i=a.image_;
   printf("%d,%.1f,%.3f,%.3f,%d,%d,%d,%d,%d,%zu,%zu,%zu,%d,%d,%.3f,%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%d,%zu,%zu\n",idx,NowMs()-start,ms,draw,a.current_,ready(a),l.thumbFirst,l.thumbCount,gaps(a),a.thumbPending_.size(),a.thumbs_.size(),a.thumbBmps_.size(),done,off,work,int(i->texture!=nullptr),i->w<i->h,i->openMs,i->unpackMs,i->processMs+i->convertMs,i->totalMs,i->w,i->h,a.cache_.Bytes(),a.thumbErrors_.size());fflush(stdout);
 }

    static void select(App&a,int i){a.SelectFile(i);}
    static int index(App&a){return a.current_;}
    static int count(App&a){return int(a.files_.size());}
    static bool shared(App&a){return bool(a.image_->texture);}
    static bool ready(App& a){return a.image_ && !a.loading_ && a.imagePath_==a.CurrentPath();}
};
static LRESULT CALLBACK proc(HWND h,UINT m,WPARAM w,LPARAM l){
    if(!instance)return DefWindowProcW(h,m,w,l);
    if(m==WM_PAINT){instance->OnPaint();return 0;}
    if(m==WM_APP_THUMB_DONE){
       done++;if(!MenuTest::visible(*instance,((ThumbMsg*)l)->path))off++;
       double t=NowMs();auto r=instance->HandleMessage(m,w,l);work+=NowMs()-t;return r;
    }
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

 if(n!=600)return 7;
 double start=NowMs();
 puts("step,time,ms,draw,index,ready,first,count,gaps,pending,cache,bitmaps,done,offscreen,uiwork,shared,portrait,open,unpack,gpu,total,w,h,bytes,errors");
 auto pump=[&](double until){
   MSG m;
   while(NowMs()<until){
     if(PeekMessageW(&m,nullptr,0,0,PM_REMOVE))DispatchMessageW(&m);
     else MsgWaitForMultipleObjects(0,nullptr,FALSE,1,QS_ALLINPUT);
   }
 };
 int mode=argc>2?_wtoi(argv[2]):0;
 if(mode==5){
    // A wheel browse must not change the main image. Click both an already
    // selected thumbnail and a different one, then resume keyboard navigation.
    for(int i:{0,45,152,210,540,599}){
        MenuTest::select(app,i);
        if(!wait(i))return 9;
        pump(NowMs()+240);
        if(!MenuTest::centered(app))return 10;
        if(i==0 || i==599)continue;
        MenuTest::wheel(app,h,-1);
        if(MenuTest::index(app)!=i)return 11;
        if(MenuTest::click(app,h,MenuTest::currentSlot(app))!=i || !MenuTest::centered(app))return 12;
        MenuTest::wheel(app,h,1);
        int target=MenuTest::click(app,h,3);
        if(target<0 || target==i || !wait(target) || !MenuTest::centered(app))return 13;
        SendMessageW(h,WM_KEYDOWN,VK_LEFT,0);
        if(!wait(target-1) || !MenuTest::centered(app))return 14;
        SendMessageW(h,WM_KEYDOWN,VK_RIGHT,0);
        if(!wait(target) || !MenuTest::centered(app))return 15;
    }
    puts("strip interaction OK");
    DestroyWindow(h);instance=nullptr;return 0;
 }
 // Modes 3 and 4 cross resolution and orientation boundaries in both directions.
 if(mode==3 || mode==4){
   MenuTest::select(app,135);
   if(!wait(135))return 6;
   pump(NowMs()+600);
   start=NowMs();
   int target=135,step=0;
   auto move=[&](int dir,int count){
     for(int k=0;k<count;++k){
       double t=NowMs();target+=dir;
       SendMessageW(h,WM_KEYDOWN,dir>0?VK_RIGHT:VK_LEFT,0);
       if(mode==3 || k+1==count){
         if(!wait(target))return false;
       }else{
         pump(t+33);
         double q=NowMs();SendMessageW(h,WM_PAINT,0,0);paintMs=NowMs()-q;
       }
       MenuTest::log(app,++step,NowMs()-t,paintMs,start);
     }
     return true;
   };
   for(int group=0;group<12;++group)
     if(!move(1,24) || !move(-1,11))return 8;
 }else if(mode==0){
   for(int i=1;i<n;i++){
     double t=NowMs();SendMessageW(h,WM_KEYDOWN,VK_RIGHT,0);
     if(!wait(i))return 5;
     MenuTest::log(app,i,NowMs()-t,paintMs,start);
   }
 }else{
   pump(NowMs()+1500);
   for(int j=0;j<(mode==1?180:540);j++){
     double t=NowMs();
     if(mode==1)MenuTest::wheel(app,h,1);
     else SendMessageW(h,WM_KEYDOWN,VK_RIGHT,0);
     double q=NowMs();SendMessageW(h,WM_PAINT,0,0);
     MenuTest::log(app,j,NowMs()-t,NowMs()-q,start);
     pump(t+(mode==1?50:33));
   }
   for(int j=0;j<150;j++){
      double t=NowMs();pump(t+15);double q=NowMs();SendMessageW(h,WM_PAINT,0,0);
      MenuTest::log(app,1000+j,NowMs()-t,NowMs()-q,start);
      if(!MenuTest::gaps(app)&&MenuTest::ready(app))break;
   }
 }
 DestroyWindow(h);instance=nullptr;return 0;}
