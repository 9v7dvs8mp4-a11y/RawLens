#pragma once
// Owned, modeless window. Checking a field does not end a Windows menu loop.
struct ExifPanel {
    using Change=std::function<uint64_t(int)>;
    Change change;
    Renderer ren;
    D2D1_COLOR_F tint{};
    HWND hot=nullptr;
    bool keyboardFocus=false;
    WNDPROC buttonProc{};
    uint64_t mask=0;
    struct Row{int id;const wchar_t* text;D2D1_RECT_F box;HWND ctrl;};
    std::vector<Row> rows;
    ~ExifPanel(){ren.Shutdown();}
    void sync(HWND h,int id){
        mask=change(id);
        InvalidateRect(h,nullptr,FALSE);
    }
    static LRESULT CALLBACK button(HWND h,UINT msg,WPARAM w,LPARAM l){
        HWND parent=GetParent(h);
        auto p=(ExifPanel*)GetWindowLongPtrW(parent,GWLP_USERDATA);
        // Native controls dispatch input only. The panel owns all visible state.
        if(msg==BM_GETCHECK){
            int i=GetDlgCtrlID(h)-2000;
            return i>=0&&i<35&&!(p->mask&(1ull<<i))?BST_CHECKED:BST_UNCHECKED;
        }
        if(msg==WM_LBUTTONDOWN)p->keyboardFocus=false;
        if(msg==WM_SETFOCUS)p->keyboardFocus=GetKeyState(VK_TAB)<0;
        if(msg==WM_PAINT){ValidateRect(h,nullptr);return 0;}
        if(msg==WM_ERASEBKGND)return 1;
        if(msg==WM_MOUSEMOVE&&p->hot!=h){
            TRACKMOUSEEVENT t{sizeof t,TME_LEAVE,h,0};TrackMouseEvent(&t);
            p->hot=h;InvalidateRect(parent,nullptr,FALSE);
        }
        if(msg==WM_MOUSELEAVE&&p->hot==h){p->hot=nullptr;InvalidateRect(parent,nullptr,FALSE);}
        if(msg==WM_SETFOCUS||msg==WM_KILLFOCUS||msg==WM_LBUTTONDOWN||msg==WM_LBUTTONUP)
            InvalidateRect(parent,nullptr,FALSE);
        return CallWindowProcW(p->buttonProc,h,msg,w,l);
    }
    void paint(){
        using namespace D2D1;
        if(!ren.BeginDraw())return;
        auto white=ColorF(0xf7f9ff);
        auto label=[&](D2D1_RECT_F box,const std::wstring& text,int font,D2D1_COLOR_F ink){
            ren.Text(box,text,font,ink,DWRITE_TEXT_ALIGNMENT_LEADING,DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
        };
        auto full=RectF(0,0,800,594);
        ren.RT()->Clear(ColorF(0x141722));
        ren.Gradient(Renderer::Sidebar,full,0,{{0,ColorF(0x303a50)},{.39f,ColorF(0x191e29)},{1,ColorF(0x191921)}});
        ren.Reflection(Renderer::Sky,full,0);
        ren.Reflection(Renderer::Violet,full,0);
        label(RectF(29,14,380,60),L"自定义 EXIF 信息",Renderer::F20,white);
        auto count=35-__builtin_popcountll(mask&((1ull<<35)-1));
        ren.Text(RectF(480,14,771,60),L"已显示  "+std::to_wstring(count)+L" / 35",Renderer::F12,
            ColorF(0xd1dbea),DWRITE_TEXT_ALIGNMENT_TRAILING,DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
        for(auto& row:rows){
            auto r=row.box;
            float x=r.left,y=(r.top+r.bottom)/2;
            if(!row.ctrl){
                drawPanelGlass(ren,r,tint,false);
                label(RectF(x+19,r.top+6,r.right,r.top+42),row.text,Renderer::F16,white);
                ren.Line(x+18,r.top+43,r.right-18,r.top+43,ColorF(0xffffff,.12f));
                continue;
            }
            bool hover=hot==row.ctrl,press=GetCapture()==row.ctrl;
            bool field=row.id>=2000&&row.id<2035;
            if(field){
                bool on=!(mask&(1ull<<(row.id-2000)));
                if(hover)ren.FillRound(r,9,ColorF(0xffffff,press?.16f:.085f));
                auto check=RectF(x+8,y-8.5f,x+25,y+8.5f);
                ren.FillRound(check,5,ColorF(on?0x238afc:0x101523,on?1.f:.4f));
                ren.StrokeRound(check,5,ColorF(on?0x88ceff:0xd5e6ff,on?.85f:.43f));
                if(on){
                    ren.Line(x+12,y,x+15.4f,y+3.4f,white,1.9f);
                    ren.Line(x+15,y+3.4f,x+21.5f,y-3.4f,white,1.9f);
                }
                label(RectF(x+35,r.top,r.right,r.bottom),row.text,Renderer::F12,on?white:ColorF(0xbcc6d6));
            }else{
                if(row.id==IDCANCEL)
                    ren.Gradient(Renderer::Selection,r,18,{{0,ColorF(0x429fff)},{1,ColorF(0x0865e9)}});
                else ren.FillRound(r,18,ColorF(0xffffff,.075f));
                if(hover)ren.FillRound(r,18,ColorF(0xffffff,press?.05f:.14f));
                ren.StrokeRound(r,18,ColorF(0xffffff,.21f));
                ren.TextCenter(r,row.text,Renderer::F13,white);
            }
            if(keyboardFocus&&GetFocus()==row.ctrl)ren.StrokeRound(r,field?9:18,ColorF(0x75bfff),1.5f);
        }
        ren.StrokeRound(RectF(.6f,.6f,799.4f,593.4f),14,ColorF(0xffffff,.23f));
        ren.EndDraw();
    }
    static LRESULT CALLBACK proc(HWND h,UINT msg,WPARAM w,LPARAM l){
        auto p=(ExifPanel*)GetWindowLongPtrW(h,GWLP_USERDATA);
        if(msg==WM_CREATE){
            auto init=(Change*)((CREATESTRUCTW*)l)->lpCreateParams;
            p=new ExifPanel{*init};
            SetWindowLongPtrW(h,GWLP_USERDATA,(LONG_PTR)p);
        }
        if(p)switch(msg){
        case WM_ACTIVATE:
            if(LOWORD(w)==WA_INACTIVE)PostMessageW(h,WM_CLOSE,0,0);
            break;
        case WM_DRAWITEM:
            // BS_OWNERDRAW also sends synchronous notifications on focus and press.
            // Do not let the system draw into the Direct2D surface.
            return TRUE;
        case WM_COMMAND:
            if(LOWORD(w)==IDCANCEL){DestroyWindow(h);return 0;}
            if(HIWORD(w)==BN_CLICKED&&LOWORD(w)>=2000&&LOWORD(w)<=2037){
                p->sync(h,LOWORD(w));return 0;
            }
            break;
        case WM_PAINT:{
            PAINTSTRUCT ps{};BeginPaint(h,&ps);p->paint();EndPaint(h,&ps);return 0;
        }
        case WM_ERASEBKGND:return 1;
        case WM_NCDESTROY:
            SetWindowLongPtrW(h,GWLP_USERDATA,0);delete p;break;
        }
        return DefWindowProcW(h,msg,w,l);
    }
    static void open(HWND owner,POINT pt,UINT dpi,D2D1_COLOR_F tint,Change change){
        WNDCLASSW wc{};
        wc.hInstance=GetModuleHandleW(nullptr);wc.lpfnWndProc=proc;
        wc.lpszClassName=L"RawLensExifPanel";wc.hCursor=LoadCursorW(nullptr,IDC_ARROW);
        wc.style=CS_DROPSHADOW;
        RegisterClassW(&wc);
        MONITORINFO mi{sizeof(mi)};
        GetMonitorInfoW(MonitorFromWindow(owner,MONITOR_DEFAULTTONEAREST),&mi);
        RECT r=mi.rcWork;
        double k=std::min({dpi/96.,(r.right-r.left)/800.,(r.bottom-r.top)/594.});
        k=std::floor(k*96)/96.;
        auto px=[k](int d){return int(k*d+.5);};
        int x=std::clamp<int>(pt.x,r.left,r.right-px(800));
        int y=std::clamp<int>(pt.y,r.top,r.bottom-px(594));
        HWND h=CreateWindowExW(WS_EX_TOOLWINDOW|WS_EX_CONTROLPARENT,wc.lpszClassName,
            L"自定义 EXIF 信息",WS_POPUP,x,y,px(800),px(594),owner,nullptr,wc.hInstance,&change);
        if(!h)return;
        auto p=(ExifPanel*)GetWindowLongPtrW(h,GWLP_USERDATA);
        p->tint=tint;
        p->ren.UseWindowTarget();
        if(!p->ren.Init(h)){DestroyWindow(h);return;}
        p->ren.SetDpi(UINT(k*96+.5));
        auto region=CreateRoundRectRgn(0,0,px(800)+1,px(594)+1,px(28),px(28));
        if(!SetWindowRgn(h,region,FALSE))DeleteObject(region);
        auto control=[&](int id,const wchar_t* label,int left,int top,int width,int height){
            HWND ctrl=CreateWindowExW(WS_EX_TRANSPARENT,L"BUTTON",label,WS_VISIBLE|WS_CHILD|WS_TABSTOP|BS_OWNERDRAW,
                px(left),px(top),px(width),px(height),h,(HMENU)(INT_PTR)id,wc.hInstance,nullptr);
            if(!ctrl)return;
            p->buttonProc=(WNDPROC)SetWindowLongPtrW(ctrl,GWLP_WNDPROC,(LONG_PTR)button);
            p->rows.push_back({id,label,D2D1::RectF(left,top,left+width,top+height),ctrl});
        };
        auto group=[&](int x,int y,int height,const wchar_t* name,std::initializer_list<int> ids){
            p->rows.push_back({0,name,D2D1::RectF(x,y,x+370,y+height),nullptr});
            int j=0;
            int pitch=(height-62)/int((ids.size()+1)/2);
            for(int i:ids){
                control(2000+i,fields[i],x+12+j%2*175,y+50+j/2*pitch,171,pitch-1);
                ++j;
            }
        };
        group(24,70,158,L"曝光卡片",{0,1,2,3});
        group(406,70,158,L"解码与显示",{5,6,7,8,9,10});
        group(24,240,286,L"相机与拍摄",{11,12,13,31,34,4,19,20,24,25,27});
        group(406,240,286,L"图像与文件",{14,15,16,17,18,21,22,23,26,28,29,30,32,33});
        control(2035,L"全部显示",24,542,106,36);
        control(2036,L"全部隐藏",140,542,106,36);
        control(2037,L"恢复默认显示",256,542,134,36);
        control(IDCANCEL,L"完成",666,542,110,36);
        p->sync(h,0);
        ShowWindow(h,SW_SHOW);
        SetFocus(GetDlgItem(h,2000));
    }
};
