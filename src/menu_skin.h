#pragma once
#include "common.h"

// Keep the system menu loop, submenu tracking, keyboard handling and command IDs.
// These resources live only while TrackPopupMenuEx runs.
struct MenuSkin {
    struct Row {
        MenuSkin* skin;
        std::wstring title, keys;
        bool divider, nested;
        int width;
    };
    std::deque<Row> rows;
    HFONT font=nullptr;
    HBRUSH background=nullptr;
    UINT dpi;
    int px(int dip)const{return MulDiv(dip,dpi,96);}
    explicit MenuSkin(UINT scale):dpi(scale?scale:96){
        HIGHCONTRASTW hc{sizeof hc};
        if(SystemParametersInfoW(SPI_GETHIGHCONTRAST,sizeof hc,&hc,0) &&
            (hc.dwFlags&HCF_HIGHCONTRASTON))return;
        background=CreateSolidBrush(RGB(43,43,47));
        font=CreateFontW(-px(13),0,0,0,FW_NORMAL,FALSE,FALSE,FALSE,DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS,CLIP_DEFAULT_PRECIS,CLEARTYPE_QUALITY,DEFAULT_PITCH,L"Microsoft YaHei UI");
    }
    ~MenuSkin(){
        if(font)DeleteObject(font);
        if(background)DeleteObject(background);
    }
    void apply(HMENU menu){
        if(!menu||!font||!background)return;
        HDC dc=CreateCompatibleDC(nullptr);
        if(!dc)return;
        auto old=SelectObject(dc,font);
        MENUINFO mi{sizeof mi};
        mi.fMask=MIM_BACKGROUND;
        mi.hbrBack=background;
        SetMenuInfo(menu,&mi);
        int width=px(96);
        std::vector<Row*> siblings;
        for(int i=0;i<GetMenuItemCount(menu);++i){
            wchar_t text[512]{};
            MENUITEMINFOW item{sizeof item};
            item.fMask=MIIM_FTYPE|MIIM_STRING|MIIM_SUBMENU;
            item.dwTypeData=text;item.cch=511;
            if(!GetMenuItemInfoW(menu,i,TRUE,&item))continue;
            if(item.hSubMenu)apply(item.hSubMenu);
            rows.push_back({this,text,L"",bool(item.fType&MFT_SEPARATOR),!!item.hSubMenu,0});
            auto& row=rows.back();
            auto tab=row.title.find(L'\t');
            if(tab!=std::wstring::npos){
                row.keys=row.title.substr(tab+1);
                row.title.resize(tab);
            }
            SIZE label{},shortcut{};
            GetTextExtentPoint32W(dc,row.title.c_str(),int(row.title.size()),&label);
            GetTextExtentPoint32W(dc,row.keys.c_str(),int(row.keys.size()),&shortcut);
            width=std::max(width,int(label.cx+shortcut.cx)+px(row.keys.empty()?54:84));
            siblings.push_back(&row);
            item.fMask=MIIM_FTYPE|MIIM_DATA;
            item.fType|=MFT_OWNERDRAW;
            item.dwItemData=reinterpret_cast<ULONG_PTR>(&row);
            SetMenuItemInfoW(menu,i,TRUE,&item);
        }
        for(auto row:siblings)row->width=width;
        SelectObject(dc,old);
        DeleteDC(dc);
    }
    static bool measure(MEASUREITEMSTRUCT& m){
        if(m.CtlType!=ODT_MENU||!m.itemData)return false;
        auto& row=*reinterpret_cast<Row*>(m.itemData);
        m.itemWidth=row.width;
        m.itemHeight=row.skin->px(row.divider?9:28);
        return true;
    }
    static bool draw(DRAWITEMSTRUCT& item){
        if(item.CtlType!=ODT_MENU||!item.itemData)return false;
        auto& row=*reinterpret_cast<Row*>(item.itemData);
        auto& skin=*row.skin;
        auto d=[&](int n){return skin.px(n);};
        HDC dc=item.hDC;
        int saved=SaveDC(dc);
        RECT r=item.rcItem;
        int mid=(r.top+r.bottom)/2;
        bool disabled=item.itemState&(ODS_DISABLED|ODS_GRAYED);
        bool active=!disabled&&(item.itemState&ODS_SELECTED);
        FillRect(dc,&r,skin.background);
        SelectObject(dc,GetStockObject(DC_BRUSH));
        SelectObject(dc,GetStockObject(NULL_PEN));
        if(row.divider){
            SetDCBrushColor(dc,RGB(75,75,80));
            Rectangle(dc,r.left+d(12),mid,r.right-d(12),mid+1);
        }else{
            if(active){
                SetDCBrushColor(dc,RGB(19,112,235));
                RoundRect(dc,r.left+d(4),r.top+d(1),r.right-d(4),r.bottom-d(1),d(12),d(12));
            }
            SetBkMode(dc,TRANSPARENT);
            SelectObject(dc,skin.font);
            auto ink=disabled?RGB(143,143,150):RGB(250,250,252);
            SetTextColor(dc,ink);
            RECT text{r.left+d(28),r.top,r.right-d(19),r.bottom};
            UINT fmt=DT_SINGLELINE|DT_VCENTER|DT_NOPREFIX;
            DrawTextW(dc,row.title.c_str(),-1,&text,fmt|DT_LEFT);
            if(!row.keys.empty()){
                if(!active&&!disabled)SetTextColor(dc,RGB(184,184,193));
                DrawTextW(dc,row.keys.c_str(),-1,&text,fmt|DT_RIGHT);
            }
            if(item.itemState&ODS_CHECKED){
                auto pen=CreatePen(PS_SOLID,d(2),ink);
                auto prev=SelectObject(dc,pen);
                MoveToEx(dc,r.left+d(11),mid,nullptr);
                LineTo(dc,r.left+d(14),mid+d(3));
                LineTo(dc,r.left+d(21),mid-d(4));
                SelectObject(dc,prev);DeleteObject(pen);
            }
            if(row.nested){
                SelectObject(dc,GetStockObject(DC_PEN));
                SetDCPenColor(dc,ink);
                MoveToEx(dc,r.right-d(18),mid-d(4),nullptr);
                LineTo(dc,r.right-d(14),mid);
                LineTo(dc,r.right-d(18),mid+d(4));
            }
        }
        RestoreDC(dc,saved);
        return true;
    }
};
