#include "app.h"
#include "menu_skin.h"
static App* instance;
struct MenuTest {
    static void report(App& a){
        auto i=a.image_;
        printf("%s %dx%d %s ",NarrowUtf8(FileNameOf(a.imagePath_)).c_str(),i->w,i->h,i->exif.embeddedPreview?"PREVIEW":"RAW");
    }
    static std::wstring distance(App& a){
        for(auto &r:a.BuildBasicRows())if(r.first==L"对焦距离" && r.second!=L"等待读取…")return r.second;
        return L"";
    }
    static int exif(App& a){
        auto img=a.image_;
        int generation=a.decodeGen_.load();
        a.Execute(2036);
        if(!a.BuildBasicRows().empty() || a.cfg_.exposureCount())return 81;
        for(int i=0;i<35;i++){
            a.Execute(2000+i);
            if(!a.cfg_.visible(i))return 82;
            Config saved;saved.Load(a.configPath_);
            if(saved.hiddenExif!=a.cfg_.hiddenExif||!saved.visible(i))return 83;
            if(i==11 && a.BuildBasicRows().size()!=1)return 84;
            a.Execute(2000+i);
        }
        a.Execute(2035);
        if(a.cfg_.hiddenExif||a.BuildBasicRows().empty())return 85;
        a.Execute(2037);
        if(img!=a.image_||generation!=a.decodeGen_.load())return 86;
        puts("35 EXIF menu items, persistence and no redecode OK");
        return 0;
    }
    static int sticky(App& a){
        POINT old{};GetCursorPos(&old);
        ShowWindow(a.hwnd_,SW_SHOW);SetForegroundWindow(a.hwnd_);
        SetTimer(a.hwnd_,772,250,[](HWND h,UINT,UINT_PTR id,DWORD){
            KillTimer(h,id);
            HWND win=nullptr;
            while((win=FindWindowExW(nullptr,win,L"#32768",nullptr))){
                if(GetWindowThreadProcessId(win,nullptr)!=GetCurrentThreadId())continue;
                HMENU m=(HMENU)SendMessageW(win,MN_GETHMENU,0,0);
                RECT r{};
                if(GetMenuItemID(m,1)!=2038||!GetMenuItemRect(nullptr,m,1,&r))break;
                if(click(win,{r.left+16,r.top+6}))return;
            }
            EndMenu();
        });
        a.ShowMenu(5);
        HWND panel=GetActiveWindow();
        if(!GetDlgItem(panel,2034))return 91;
        auto before=a.cfg_.hiddenExif;
        auto gen=a.decodeGen_.load();
        auto pump=[](){
            auto stop=GetTickCount64()+140;
            do{MSG m;while(PeekMessageW(&m,nullptr,0,0,PM_REMOVE)){
                TranslateMessage(&m);DispatchMessageW(&m);
            } Sleep(5);}while(GetTickCount64()<stop);
        };
        pump();
        auto capture=[&](const char* name){
            if(!getenv("RAWLENS_CAPTURE_PANEL"))return;
            RECT r;GetClientRect(panel,&r);
            HDC src=GetDC(panel),dc=CreateCompatibleDC(src);
            BITMAPINFO bi{};bi.bmiHeader={sizeof(BITMAPINFOHEADER),r.right,-r.bottom,1,32,BI_RGB};
            void* pixels=nullptr;
            auto bm=CreateDIBSection(src,&bi,DIB_RGB_COLORS,&pixels,nullptr,0);
            auto prev=SelectObject(dc,bm);
            BitBlt(dc,0,0,r.right,r.bottom,src,0,0,SRCCOPY);GdiFlush();
            if(auto f=fopen(name,"wb")){
                fwrite(&r,sizeof(r),1,f);fwrite(pixels,4,r.right*r.bottom,f);fclose(f);
            }
            SelectObject(dc,prev);DeleteObject(bm);DeleteDC(dc);ReleaseDC(panel,src);
        };
        for(int i:{34,31,34,31}){
            HWND ctrl=GetDlgItem(panel,2000+i);
            RECT r{};GetWindowRect(ctrl,&r);
            bool on=a.cfg_.visible(i);
            POINT pos{r.left+8,r.top+8};
            if(WindowFromPoint(pos)!=ctrl||!(GetWindowLongW(ctrl,GWL_STYLE)&BS_OWNERDRAW))return 92;
            SetCursorPos(pos.x,pos.y);
            INPUT in{};in.mi.dwFlags=MOUSEEVENTF_LEFTDOWN;
            SendInput(1,&in,sizeof(in));pump();
            capture("build/pressed.raw");
            in.mi.dwFlags=MOUSEEVENTF_LEFTUP;
            SendInput(1,&in,sizeof(in));
            pump();
            printf("id=%d was=%d now=%d checked=%u active=%d\n",i,on,a.cfg_.visible(i),IsDlgButtonChecked(panel,2000+i),GetActiveWindow()==panel);
            if(!IsWindow(panel)||a.cfg_.visible(i)==on||!!IsDlgButtonChecked(panel,2000+i)==on)return 93;
        }
        puts("4 consecutive clicks OK");
        capture("build/panel.raw");
        for(int i=0;i<35;i++){
            auto ctrl=GetDlgItem(panel,2000+i);
            if(!ctrl)return 94;
            SendMessageW(ctrl,BM_CLICK,0,0);
            Config saved;saved.Load(a.configPath_);
            if(saved.hiddenExif!=a.cfg_.hiddenExif||!!IsDlgButtonChecked(panel,2000+i)!=saved.visible(i))return 95;
            SendMessageW(ctrl,BM_CLICK,0,0);
        }
        POINT pt{20,620};ClientToScreen(a.hwnd_,&pt);
        if(!click(a.hwnd_,pt))return 96;
        pump();SetCursorPos(old.x,old.y);
        printf("closed %d mask restored %d generation stable %d\n",!IsWindow(panel),a.cfg_.hiddenExif==before,gen==a.decodeGen_.load());
        return !IsWindow(panel)&&before==a.cfg_.hiddenExif&&gen==a.decodeGen_.load()?0:97;
    }
    static bool click(HWND h,POINT pt){
        if(!h||WindowFromPoint(pt)!=h)return false;
        SetCursorPos(pt.x,pt.y);
        INPUT in[2]{};
        in[0].mi.dwFlags=MOUSEEVENTF_LEFTDOWN;in[1].mi.dwFlags=MOUSEEVENTF_LEFTUP;
        return SendInput(2,in,sizeof(INPUT))==2;
    }
    static int detect(App& a){
        printf("cores=%d RAM=%d VRAM=%d GPU=%d prefetch=%d/%d thumbs=%d\n",
          a.cores_,a.ramMB_,a.vramMB_,a.cfg_.cuda,a.cfg_.prefetchAhead,a.cfg_.prefetchBehind,a.cfg_.thumbThreads);
        return 0;
    }
    static bool ready(App& a){return a.image_ && !a.loading_ && a.imagePath_==a.CurrentPath();}
    static int strip(App& a){
        if(a.files_.size()!=6)return 0;
        auto& l=a.layout_;
        auto original=l.viewport;
        l.viewport.right=660;
        a.ArrangeStrip(true);
        if(l.thumbCount<1||l.thumbFirst!=0)return 40;
        auto wheel=[&](int delta){
            POINT p{LONG((l.strip.left+40)*a.ren_.Dpi()/96.f),LONG((l.strip.top+30)*a.ren_.Dpi()/96.f)};
            ClientToScreen(a.hwnd_,&p);
            SendMessageW(a.hwnd_,WM_MOUSEWHEEL,MAKEWPARAM(0,delta),MAKELPARAM(p.x,p.y));
        };
        wheel(-120);
        if(l.thumbFirst+l.thumbCount!=6)return 41;
        float right=l.strip.left;
        for(int i=0;i<l.thumbCount;++i){
            auto r=l.ThumbRect(i);
            int idx=l.thumbFirst+i;
            auto it=a.thumbs_.find(a.files_[idx].path);
            if(it!=a.thumbs_.end()){
                auto& t=*it->second;
                if(std::abs((r.right-r.left)/(r.bottom-r.top)-float(t.w)/t.h)>.001f)return 42;
            }
            if(r.left<right||r.right>l.strip.right||a.ThumbAt((r.left+r.right)/2,(r.top+r.bottom)/2)!=idx)return 43;
            right=r.right;
        }
        wheel(120);
        if(l.thumbFirst!=0)return 44;
        l.viewport=original;
        a.EnsureCurrentThumbVisible();
        return 0;
    }
    static int arrows(App& a){
        if(a.current_!=0 || a.files_.size()<3)return 17;
        auto click=[&](D2D1_RECT_F r, bool twice=false){
            float scale=a.ren_.Dpi()/96.f;
            LPARAM pt=MAKELPARAM(int((r.left+18)*scale),int((r.top+18)*scale));
            SendMessageW(a.hwnd_,twice?WM_LBUTTONDBLCLK:WM_LBUTTONDOWN,MK_LBUTTON,pt);
            SendMessageW(a.hwnd_,WM_LBUTTONUP,0,pt);
        };
        click(a.layout_.chevL);
        if(a.current_!=0)return 18;
        click(a.layout_.chevR);
        if(a.current_!=1)return 19;
        click(a.layout_.chevR,true);
        if(a.current_!=2 || !a.fit_)return 20;
        click(a.layout_.chevL);
        if(a.current_!=1)return 21;
        click(a.layout_.chevL,true);
        if(a.current_!=0 || !a.fit_)return 22;
        return 0;
    }
    static int run(App& a){
        if(a.current_<0||!a.image_)return 10;
        auto view=a.layout_.viewport;
        float w=view.right-view.left,h=view.bottom-view.top;
        float dw=a.image_->w*a.zoom_,dh=a.image_->h*a.zoom_;
        if(!a.fit_ || dw>w+.01f || dh>h+.01f)return 47;
        if(a.zoom_<96.f/a.ren_.Dpi() && w-dw>.01f && h-dh>.01f)return 48;
        auto path=a.CurrentPath();
        auto panelWheel=[&](int d){
            auto r=a.layout_.metaArea;
            POINT p{LONG((r.left+30)*a.ren_.Dpi()/96.f),LONG((r.top+10)*a.ren_.Dpi()/96.f)};
            ClientToScreen(a.hwnd_,&p);
            SendMessageW(a.hwnd_,WM_MOUSEWHEEL,MAKEWPARAM(0,d),MAKELPARAM(p.x,p.y));
            SendMessageW(a.hwnd_,WM_PAINT,0,0);
        };
        panelWheel(-12000);
        auto& box=a.layout_.metaArea;
        float limit=std::max(0.f,float(a.BuildBasicRows().size())*38-(box.bottom-box.top));
        if(std::fabs(a.panelScroll_-limit)>.01f||a.layout_.metaCard.bottom>=a.layout_.actions.top)return 45;
        panelWheel(12000);
        if(a.panelScroll_!=0)return 46;
        for(int i=0;i<6;++i){
            auto r=a.layout_.menus[i];
            if(a.HitTest(r.left+12,r.top+12)!=App::HOT_MENU+i)return 11;
            HMENU menu=a.BuildMenu(i);
            if(!menu||GetMenuItemCount(menu)<3)return 12;
            MenuSkin skin(a.ren_.Dpi());
            skin.apply(menu);
            if(skin.font){
                HDC dc=CreateCompatibleDC(nullptr);
                HBITMAP b=CreateBitmap(1600,128,1,32,nullptr);
                auto old=SelectObject(dc,b);
                a.menuOpen_=i;
                for(int n=0;n<GetMenuItemCount(menu);++n){
                    MENUITEMINFOW info{sizeof info};info.fMask=MIIM_DATA|MIIM_FTYPE;
                    if(!GetMenuItemInfoW(menu,n,TRUE,&info)||!(info.fType&MFT_OWNERDRAW))return 37;
                    MEASUREITEMSTRUCT m{};m.CtlType=ODT_MENU;m.itemData=info.dwItemData;
                    if(!SendMessageW(a.hwnd_,WM_MEASUREITEM,0,LPARAM(&m))||!m.itemWidth||!m.itemHeight)return 38;
                    DRAWITEMSTRUCT d{};d.CtlType=ODT_MENU;d.itemData=m.itemData;d.hDC=dc;
                    d.rcItem={0,0,LONG(m.itemWidth),LONG(m.itemHeight)};d.itemState=ODS_SELECTED|ODS_CHECKED;
                    if(!SendMessageW(a.hwnd_,WM_DRAWITEM,0,LPARAM(&d)))return 39;
                }
                a.menuOpen_=-1;
                SelectObject(dc,old);DeleteObject(b);DeleteDC(dc);
            }
            DestroyMenu(menu);
        }
        auto& c=a.cfg_;
        if(!c.autoHardware||a.cores_<1||a.ramMB_<=0)return 13;
        printf("cores=%d RAM=%d VRAM=%d cache=%zu GPU=%d prefetch=%d/%d thumbs=%d\n",
            a.cores_,a.ramMB_,a.vramMB_,a.cache_.Limit()>>20,c.cuda,c.prefetchAhead,c.prefetchBehind,c.thumbThreads);
        auto hit=[&](D2D1_RECT_F r){return a.HitTest((r.left+r.right)/2,(r.top+r.bottom)/2);};
        if(hit(a.layout_.keep)!=App::HOT_KEEP || hit(a.layout_.remove)!=App::HOT_DELETE ||
           hit(a.layout_.bulk)!=App::HOT_BULK || a.layout_.metaArea.bottom>=a.layout_.bulk.top)return 27;
        a.ActivateHot(App::HOT_KEEP);
        if(!a.tags_.Get(path).keep || a.bulkArmed_)return 28;
        a.ActivateHot(App::HOT_BULK);
        if(!a.bulkArmed_ || a.bulkTargets_.size()+1!=a.files_.size())return 29;
        for(const auto& target:a.bulkTargets_)if(target==path)return 30;
        a.DisarmBulkDelete();
        a.ActivateHot(App::HOT_KEEP);
        if(a.tags_.Get(path).keep)return 31;
        auto key=[&](int k, LPARAM flags=0){SendMessageW(a.hwnd_,WM_KEYDOWN,k,flags);};
        int quality=c.demosaicQuality;
        key('Q');key('Q',1L<<30);
        if(!a.tags_.Get(path).keep||c.demosaicQuality!=quality)return 32;
        key('Q');
        HMENU settings=a.BuildMenu(5);
        HMENU keys=GetSubMenu(settings,0);
        if(!keys||!GetSubMenu(keys,0))return 33;
        DestroyMenu(settings);
        for(int i=0;i<App::countKeys;i++){
            a.Execute(App::CAPTURE_KEY+i);key(VK_F12);
            if(a.KeyAt(i)!=VK_F12||a.captureSlot_>=0)return 39;
            a.Execute(App::RESET_KEYS);
            if(a.KeyAt(i)!=App::shortcuts[i].initial)return 40;
        }
        BYTE keysBefore[256],withCtrl[256];
        GetKeyboardState(keysBefore);memcpy(withCtrl,keysBefore,sizeof withCtrl);
        withCtrl[VK_CONTROL]=0x80;SetKeyboardState(withCtrl);
        a.Execute(App::CAPTURE_KEY+2);key(VK_CONTROL);key('B');
        SetKeyboardState(keysBefore);
        if(a.KeyAt(2)!=(App::Ctrl|'B'))return 41;
        a.Execute(App::RESET_KEYS);
        a.Execute(App::CAPTURE_KEY+2);key(VK_ESCAPE);
        if(a.KeyAt(2)!=VK_LEFT||a.captureSlot_>=0)return 37;
        a.Execute(App::CAPTURE_KEY+2);key('J');
        if(a.KeyAt(2)!='J')return 38;
        a.Execute(App::CAPTURE_KEY);key('K');
        Config loaded;loaded.Load(a.configPath_);
        key('Q');
        if(loaded.bindings[0]!='K'||a.tags_.Get(path).keep||c.demosaicQuality!=quality)return 34;
        key('K');key(VK_SPACE);
        if(a.tags_.Get(path).keep)return 35;
        a.Execute(App::CAPTURE_KEY);key(VK_F8);
        key(VK_F8);
        if(!a.tags_.Get(path).keep)return 36;
        a.Execute('4');a.Execute(App::HIST);
        a.Execute(App::PREFETCH);a.Execute('I');
        a.Execute(App::CURVE);a.Execute(App::EMBEDDED);
        Config saved;saved.Load(a.configPath_);
        if(saved.icc||saved.histogram||saved.autoHardware||saved.tone!=0||saved.colorMode!=1)return 14;
        a.Execute(App::RESET);
        Config reset;reset.Load(a.configPath_);
        if(reset.keepKey!='Q'||!reset.autoHardware||!reset.icc||!reset.histogram||reset.tone!=1||
            reset.colorMode!=0||!reset.sharpen||reset.demosaicQuality!=11||
            reset.dcp||reset.crx||reset.xtrans||a.lockedGain_||a.CurrentPath()!=path)return 15;
        TagStore tags;tags.Load(a.tagPath_);
        auto t=tags.Get(path);
        if(!t.keep||t.rating!=4)return 16;
        return 0;
    }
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
    if(getenv("RAWLENS_TEST_STICKY"))SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED);
    WNDCLASSW wc{}; wc.hInstance=GetModuleHandleW(nullptr);wc.lpszClassName=L"RawLensSmoke";
    wc.lpfnWndProc=proc;RegisterClassW(&wc);
    HWND h=CreateWindowExW(0,wc.lpszClassName,L"Test",WS_POPUP,0,0,1300,800,nullptr,nullptr,wc.hInstance,nullptr);
    App app;
    if(argc>2&&!getenv("RAWLENS_TEST_DISTANCE"))return MenuTest::detect(app);
    if(!h||!app.Init(h,argv[1]))return 2;
    instance=&app;
    auto pump=[&](int ms){
        auto stop=GetTickCount64()+ms;
        do{
            MSG msg;
            while(GetTickCount64()<stop&&PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)){
                if(msg.message==WM_QUIT)return;
                DispatchMessageW(&msg);
            }
            SendMessageW(h,WM_PAINT,0,0);Sleep(20);
        }while(GetTickCount64()<stop);
    };
    auto waitImage=[&](){
        pump(100);
        for(int i=0;i<100 && !MenuTest::ready(app);++i)pump(100);
        return MenuTest::ready(app);
    };
    if(!waitImage())return 23;
    if(getenv("RAWLENS_TEST_STICKY")){int rc=MenuTest::sticky(app);DestroyWindow(h);instance=nullptr;return rc;}
    if(getenv("RAWLENS_TEST_DISTANCE")){
        for(int i=0;i<(argc>2?_wtoi(argv[2]):3);i++){
            if(i)SendMessageW(h,WM_KEYDOWN,VK_RIGHT,0);
            if(!waitImage())return 85;
            for(int n=0;n<90&&MenuTest::distance(app).empty();n++)pump(100);
            MenuTest::report(app);auto val=MenuTest::distance(app);
            printf("%s\n",NarrowUtf8(val).c_str());
            if(val.empty())return 87;
        }
        DestroyWindow(h);instance=nullptr;return 0;
    }
    pump(800);
    if(int err=MenuTest::exif(app))return err;
    if(int err=MenuTest::strip(app))return err;
    if(int err=MenuTest::arrows(app))return err;
    if(!waitImage())return 24;
    if(int err=MenuTest::run(app))return err;
    if(!waitImage())return 26;
    auto title=[&](){wchar_t s[256]{};GetWindowTextW(h,s,256);return std::wstring(s);};
    SendMessageW(h,WM_KEYDOWN,'U',0);if(!waitImage())return 26;
    SendMessageW(h,WM_KEYDOWN,'U',0);if(!waitImage())return 26;
    auto first=title();
    if(first.find(FileNameOf(argv[1]))==std::wstring::npos)return 3;
    SendMessageW(h,WM_KEYDOWN,'L',0);if(!waitImage())return 26;
    SendMessageW(h,WM_KEYDOWN,VK_RIGHT,0);if(!waitImage())return 26;
    if(first==title())return 4;
    SendMessageW(h,WM_KEYDOWN,'Z',0);pump(120);
    SendMessageW(h,WM_KEYDOWN,'F',0);pump(120);
    SendMessageW(h,WM_KEYDOWN,VK_LEFT,0);if(!waitImage())return 26;
    if(first!=title())return 5;
    SendMessageW(h,WM_KEYDOWN,'L',0);if(!waitImage())return 26;
    SendMessageW(h,WM_KEYDOWN,'P',0);if(!waitImage())return 26;
    for(int i=0;i<8;i++){SendMessageW(h,WM_KEYDOWN,VK_RIGHT,0);pump(55);}
    if(!waitImage())return 25;
    if(first==title())return 6;
    SendMessageW(h,WM_KEYDOWN,'P',0);if(!waitImage())return 26;
    DestroyWindow(h);instance=nullptr;
    return 0;
}
