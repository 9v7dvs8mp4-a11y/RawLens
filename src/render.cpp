#include "render.h"
#include "dx_decode.h"
#include <wrl/client.h>
#include <d3d10.h>
using Microsoft::WRL::ComPtr;

bool Renderer::AttachBackBuffer(){
    ComPtr<IDXGISurface> surface;
    ComPtr<ID2D1Bitmap1> target;
    D2D1_BITMAP_PROPERTIES1 desc{};
    desc.pixelFormat={DXGI_FORMAT_B8G8R8A8_UNORM,D2D1_ALPHA_MODE_IGNORE};
    desc.dpiX=desc.dpiY=float(dpi_);
    desc.bitmapOptions=D2D1_BITMAP_OPTIONS_TARGET|D2D1_BITMAP_OPTIONS_CANNOT_DRAW;
    if(FAILED(chain_->GetBuffer(0,IID_PPV_ARGS(&surface))) ||
       FAILED(dc_->CreateBitmapFromDxgiSurface(surface.Get(),&desc,&target)))return false;
    dc_->SetTarget(target.Get());
    dc_->SetDpi(float(dpi_),float(dpi_));
    size_=dc_->GetSize();
    return true;
}
bool Renderer::Modern(UINT w, UINT h){
    ComPtr<IDXGIFactory1> dx;
    if(FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&dx))))return false;
    auto compute=ComputeDevice();
    ComPtr<ID3D11Device> dev=compute.get();
    ComPtr<IDXGIDevice> dg;
    ComPtr<ID2D1Factory1> factory;
    ComPtr<ID2D1Device> d2;
    ComPtr<ID2D1DeviceContext> dc;
    ComPtr<IDXGISwapChain> chain;
    if((!dev && FAILED(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_HARDWARE,
            nullptr,D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,&dev,nullptr,nullptr))) ||
       FAILED(dev.As(&dg)) || FAILED(factory_->QueryInterface(IID_PPV_ARGS(&factory))) ||
       FAILED(factory->CreateDevice(dg.Get(),&d2)) ||
       FAILED(d2->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE,&dc)))return false;
    DXGI_SWAP_CHAIN_DESC desc{};
    desc.BufferDesc.Width=w;desc.BufferDesc.Height=h;
    desc.BufferDesc.Format=DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.SampleDesc.Count=1;desc.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT;
    desc.BufferCount=2;desc.OutputWindow=hwnd_;desc.Windowed=TRUE;
    desc.SwapEffect=DXGI_SWAP_EFFECT_DISCARD;
    ComPtr<ID3D10Multithread> mt;
    if(SUCCEEDED(dev.As(&mt)))mt->SetMultithreadProtected(TRUE);
    if(FAILED(dx->CreateSwapChain(dev.Get(),&desc,&chain)))return false;
    dx->MakeWindowAssociation(hwnd_,DXGI_MWA_NO_ALT_ENTER);
    chain_=chain.Detach();dc_=dc.Detach();rt_=dc_;
    if(!AttachBackBuffer()||FAILED(rt_->CreateSolidColorBrush(D2D1::ColorF(0xffffff),&brush_))){
        DiscardDeviceResources();return false;
    }
    if(compute && !std::getenv("RAWLENS_NO_INTEROP"))device_=compute;
    UpdateProfile(true);
    return true;
}
ID2D1Bitmap* Renderer::SharedBitmap(ID3D11Texture2D* tex){
    if(!dc_||!tex)return nullptr;
    ComPtr<IDXGISurface> s;
    ID2D1Bitmap1* bmp=nullptr;
    D2D1_BITMAP_PROPERTIES1 p{};
    p.dpiX=p.dpiY=96;
    p.pixelFormat={DXGI_FORMAT_R8G8B8A8_UNORM,D2D1_ALPHA_MODE_IGNORE};
    if(FAILED(tex->QueryInterface(IID_PPV_ARGS(&s)))||
       FAILED(dc_->CreateBitmapFromDxgiSurface(s.Get(),&p,&bmp)))return nullptr;
    return bmp;
}
void Renderer::UpdateProfile(bool force){
    GraphicsLock displayLock(GraphicsGate());
    if(!dc_)return;
    HMONITOR mon=MonitorFromWindow(hwnd_,MONITOR_DEFAULTTONEAREST);
    if(!force && mon==monitor_)return;
    monitor_=mon;
    SafeRelease(icc_);
    if(!useIcc_)return;
    MONITORINFOEXW info{};info.cbSize=sizeof info;
    if(!GetMonitorInfoW(mon,&info))return;
    HDC h=CreateDCW(L"DISPLAY",info.szDevice,nullptr,nullptr);
    if(!h)return;
    wchar_t path[2048]{};DWORD len=2048;
    BOOL found=GetICMProfileW(h,&len,path);
    DeleteDC(h);
    wchar_t custom[2048]{};
    DWORD n=GetEnvironmentVariableW(L"RAWLENS_ICC",custom,2048);
    if(n && n<2048){wcscpy(path,custom);found=TRUE;}
    if(std::getenv("RAWLENS_TRACE_ICC"))fprintf(stderr,"ICC path=%ls found=%d\n",path,found);
    if(!found||!path[0])return;
    auto name=wcsrchr(path,L'\\');
    if(!n && name && !_wcsicmp(name+1,L"sRGB Color Space Profile.icm"))return;
    ComPtr<ID2D1ColorContext> src,dst;
    ComPtr<ID2D1Effect> fx;
    static const GUID colorMgmt={0x1a28524c,0xfdd6,0x4aa4,{0xae,0x8f,0x83,0x7e,0xb8,0x26,0x7b,0x37}};
    HRESULT hr=dc_->CreateColorContext(D2D1_COLOR_SPACE_SRGB,nullptr,0,&src);
    if(SUCCEEDED(hr))hr=dc_->CreateColorContextFromFilename(path,&dst);
    if(SUCCEEDED(hr))hr=dc_->CreateEffect(colorMgmt,&fx);
    if(std::getenv("RAWLENS_TRACE_ICC"))fprintf(stderr,"contexts %lx\n",hr);
    if(FAILED(hr))return;
    IUnknown* a=src.Get();IUnknown* b=dst.Get();
    hr=fx->SetValue(0,D2D1_PROPERTY_TYPE_COLOR_CONTEXT,(BYTE*)&a,sizeof a);
    if(SUCCEEDED(hr))hr=fx->SetValue(2,D2D1_PROPERTY_TYPE_COLOR_CONTEXT,(BYTE*)&b,sizeof b);
    if(std::getenv("RAWLENS_TRACE_ICC"))fprintf(stderr,"props %lx types %d %d\n",hr,fx->GetType(0),fx->GetType(2));
    if(SUCCEEDED(hr))icc_=fx.Detach();
}


bool Renderer::Init(HWND hwnd) {
    hwnd_ = hwnd;
    HRESULT hr = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, &factory_);
    if (FAILED(hr)) return false;
    hr = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
                             reinterpret_cast<IUnknown **>(&dwrite_));
    if (FAILED(hr)) return false;

    const wchar_t* family=L"Segoe UI";
    ComPtr<IDWriteFontCollection> system;
    if(SUCCEEDED(dwrite_->GetSystemFontCollection(&system))){
        for(auto face:{L"Segoe UI Variable Text",L"Segoe UI Variable"}){
            UINT index=0; BOOL exists=FALSE;
            if(SUCCEEDED(system->FindFamilyName(face,&index,&exists))&&exists){family=face;break;}
        }
    }
    const float sizes[kFontCount] = {11.5f, 12.5f, 13.5f, 14.5f, 16.0f, 21.f, 34.0f};
    for (int i = 0; i < kFontCount; ++i) {
        DWRITE_FONT_WEIGHT weight = (i >= 3) ? DWRITE_FONT_WEIGHT_SEMI_BOLD : DWRITE_FONT_WEIGHT_NORMAL;
        hr = dwrite_->CreateTextFormat(family, nullptr, weight, DWRITE_FONT_STYLE_NORMAL,
                                       DWRITE_FONT_STRETCH_NORMAL, sizes[i], L"zh-cn", &fonts_[i]);
        if (FAILED(hr)) {
            hr = dwrite_->CreateTextFormat(L"Segoe UI", nullptr, weight, DWRITE_FONT_STYLE_NORMAL,
                                           DWRITE_FONT_STRETCH_NORMAL, sizes[i], L"zh-cn", &fonts_[i]);
            if (FAILED(hr)) return false;
        }
        fonts_[i]->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
    }
    dpi_ = GetDpiForWindow(hwnd);
    if (!dpi_) dpi_ = 96;
    return true;
}

void Renderer::Shutdown() {
    DiscardDeviceResources();
    for(auto& item:thumbMasks_)SafeRelease(item.second);
    thumbMasks_.clear();
    for(auto& l:labels_)SafeRelease(l.layout);
    for (auto &f : fonts_) SafeRelease(f);
    SafeRelease(dwrite_);
    SafeRelease(factory_);
}

void Renderer::DiscardDeviceResources() {
    GraphicsLock displayLock(GraphicsGate());
    device_.reset();
    SafeRelease(icc_);
    if(dc_)dc_->SetTarget(nullptr);
    dc_=nullptr; // alias of rt_
    SafeRelease(thumbLayer_);
    SafeRelease(chain_);
    for(auto& light:lights_)SafeRelease(light);
    for(auto& g:gradients_)SafeRelease(g.brush);
    SafeRelease(brush_);
    SafeRelease(rt_);
    size_ = D2D1::SizeF(0, 0);
}

bool Renderer::EnsureTarget() {
    if (rt_) return true;
    if (!factory_ || !hwnd_) return false;
    RECT rc;
    GetClientRect(hwnd_, &rc);
    UINT pw = (UINT)std::max<LONG>(1, rc.right - rc.left);
    UINT ph = (UINT)std::max<LONG>(1, rc.bottom - rc.top);
    if(!legacy_ && !std::getenv("RAWLENS_LEGACY") && Modern(pw,ph))return true;
    D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
        D2D1_RENDER_TARGET_TYPE_DEFAULT,
        D2D1::PixelFormat(DXGI_FORMAT_UNKNOWN, D2D1_ALPHA_MODE_UNKNOWN), (float)dpi_, (float)dpi_);
    D2D1_HWND_RENDER_TARGET_PROPERTIES hp =
        D2D1::HwndRenderTargetProperties(hwnd_, D2D1::SizeU(pw, ph), D2D1_PRESENT_OPTIONS_IMMEDIATELY);
    ID2D1HwndRenderTarget* hwndRT=nullptr;
    HRESULT hr = factory_->CreateHwndRenderTarget(props, hp, &hwndRT);
    rt_=hwndRT;
    if (FAILED(hr)) return false;
    rt_->SetDpi((float)dpi_, (float)dpi_);
    rt_->SetAntialiasMode(D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
    hr = rt_->CreateSolidColorBrush(D2D1::ColorF(0xFFFFFF), &brush_);
    if (FAILED(hr)) return false;
    size_ = rt_->GetSize();
    return true;
}

void Renderer::OnResize(UINT w, UINT h, UINT dpi) {
    GraphicsLock displayLock(GraphicsGate());
    if (dpi) {
        dpi_ = dpi;
        if (rt_) rt_->SetDpi((float)dpi_, (float)dpi_);
    }
    if(!rt_){EnsureTarget();return;}
    w=std::max(1u,w);h=std::max(1u,h);
    if(chain_){
        dc_->SetTarget(nullptr);
        resizeFailed_=FAILED(chain_->ResizeBuffers(0,w,h,DXGI_FORMAT_UNKNOWN,0)) || !AttachBackBuffer();
    }else static_cast<ID2D1HwndRenderTarget*>(rt_)->Resize(D2D1::SizeU(w,h));
    size_=rt_->GetSize();
}

void Renderer::SetDpi(UINT dpi) {
    GraphicsLock displayLock(GraphicsGate());
    if (!dpi) return;
    dpi_ = dpi;
    if (rt_) rt_->SetDpi((float)dpi_, (float)dpi_);
}

bool Renderer::BeginDraw() {
    if (!EnsureTarget()) return false;
    rt_->BeginDraw();
    return true;
}

HRESULT Renderer::EndDraw() {
    if (!rt_) return E_FAIL;
    HRESULT hr = rt_->EndDraw();
    if(chain_ && SUCCEEDED(hr))hr=chain_->Present(0,0);
    if (FAILED(hr)||resizeFailed_) {
        legacy_=true;
        resizeFailed_=false;
        hr=D2DERR_RECREATE_TARGET;
        DiscardDeviceResources();
    }
    return hr;
}

ID2D1Bitmap *Renderer::CreateBitmap(const uint8_t *bgra, int w, int h) {
    if (!rt_ || !bgra || w <= 0 || h <= 0) return nullptr;
    D2D1_BITMAP_PROPERTIES props = D2D1::BitmapProperties(
        D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_IGNORE), 96.0f, 96.0f);
    ID2D1Bitmap *bmp = nullptr;
    HRESULT hr = rt_->CreateBitmap(D2D1::SizeU((UINT32)w, (UINT32)h), bgra, (UINT32)w * 4, props, &bmp);
    if (FAILED(hr)) return nullptr;
    return bmp;
}

ID2D1PathGeometry *Renderer::BuildHistPath(const uint32_t bins[256], const D2D1_RECT_F &r) {
    if (!factory_) return nullptr;
    uint32_t mx = 1;
    for (int i = 1; i < 256; ++i) mx = std::max(mx, bins[i]);
    ID2D1PathGeometry *geo = nullptr;
    if (FAILED(factory_->CreatePathGeometry(&geo)) || !geo) return nullptr;
    ID2D1GeometrySink *sink = nullptr;
    if (FAILED(geo->Open(&sink)) || !sink) { SafeRelease(geo); return nullptr; }
    sink->SetFillMode(D2D1_FILL_MODE_WINDING);
    sink->BeginFigure(D2D1::Point2F(r.left, r.bottom), D2D1_FIGURE_BEGIN_FILLED);
    for (int i = 0; i < 256; ++i) {
        float x = r.left + (r.right - r.left) * ((float)i / 255.0f);
        float v = (float)bins[i] / (float)mx;
        if (v > 1.0f) v = 1.0f;
        float y = r.bottom - (r.bottom - r.top) * v;
        sink->AddLine(D2D1::Point2F(x, y));
    }
    sink->AddLine(D2D1::Point2F(r.right, r.bottom));
    sink->EndFigure(D2D1_FIGURE_END_CLOSED);
    sink->Close();
    SafeRelease(sink);
    return geo;
}

void Renderer::Fill(const D2D1_RECT_F &r, const D2D1_COLOR_F &c) {
    if (!rt_ || !brush_) return;
    brush_->SetColor(c);
    rt_->FillRectangle(r, brush_);
}

// Brushes are local to the UI target. Repositioning them never copies the image surface.
// Fixed light stops, positioned in card space without a blur pass or temporary surfaces.
void Renderer::Reflection(Light slot,D2D1_RECT_F r,float radius){
    auto& brush=lights_[slot];
    float w=r.right-r.left,h=r.bottom-r.top;
    if(w<=0||h<=0)return;
    const bool pearl=slot==Pearl, sky=slot==Sky;
    if(!brush){
        UINT32 rgb=pearl?0xffffff:sky?0x86caff:0xb29cff;
        float a=pearl?.19f:sky?.155f:.115f;
        D2D1_GRADIENT_STOP stops[]={{0,D2D1::ColorF(rgb,a)},
            {.32f,D2D1::ColorF(rgb,a*.68f)},{.7f,D2D1::ColorF(rgb,a*.17f)},
            {1,D2D1::ColorF(rgb,0.f)}};
        ComPtr<ID2D1GradientStopCollection> table;
        if(FAILED(rt_->CreateGradientStopCollection(stops,4,&table)) ||
           FAILED(rt_->CreateRadialGradientBrush(D2D1::RadialGradientBrushProperties(
               {0,0},{0,0},1,1),table.Get(),&brush)))return;
    }
    brush->SetCenter({r.left+w*(pearl?.2f:sky?.025f:.98f),
                      pearl?r.top-3:sky?r.top+h*.1f:r.bottom-h*.08f});
    brush->SetRadiusX(w*(pearl?.39f:sky?.75f:.57f));
    brush->SetRadiusY(pearl?std::min(37.f,h*.27f):std::min(185.f,h*1.05f));
    rt_->FillRoundedRectangle(D2D1::RoundedRect(r,radius,radius),brush);
}

void Renderer::Gradient(Surface slot,D2D1_RECT_F r,float radius,
        std::initializer_list<D2D1_GRADIENT_STOP> stops,bool horizontal,bool stroke){
    auto& g=gradients_[slot];
    if(!g.brush || g.stops.size()!=stops.size() ||
       std::memcmp(g.stops.data(),stops.begin(),stops.size()*sizeof(D2D1_GRADIENT_STOP))){
        SafeRelease(g.brush);
        ComPtr<ID2D1GradientStopCollection> table;
        if(FAILED(rt_->CreateGradientStopCollection(stops.begin(),UINT(stops.size()),&table)) ||
           FAILED(rt_->CreateLinearGradientBrush(D2D1::LinearGradientBrushProperties(
               D2D1::Point2F(),D2D1::Point2F(1,1)),table.Get(),&g.brush))){
            if(!stroke)FillRound(r,radius,stops.begin()->color);
            return;
        }
        g.stops.assign(stops);
    }
    g.brush->SetStartPoint({r.left,r.top});
    g.brush->SetEndPoint(horizontal?D2D1::Point2F(r.right,r.top):D2D1::Point2F(r.left,r.bottom));
    if(slot==GlassEdge || slot==Rim || slot==InnerEdge){
        // Opposite glints at the upper left and lower right, dim along the other edges.
        g.brush->SetEndPoint({r.right,r.bottom});
    }
    auto shape=D2D1::RoundedRect(r,radius,radius);
    if(stroke)rt_->DrawRoundedRectangle(shape,g.brush,1.f);
    else rt_->FillRoundedRectangle(shape,g.brush);
}

void Renderer::FillRound(const D2D1_RECT_F &r, float radius, const D2D1_COLOR_F &c) {
    if (!rt_ || !brush_) return;
    brush_->SetColor(c);
    rt_->FillRoundedRectangle(D2D1::RoundedRect(r, radius, radius), brush_);
}

void Renderer::StrokeRound(const D2D1_RECT_F &r, float radius, const D2D1_COLOR_F &c, float width) {
    if (!rt_ || !brush_) return;
    brush_->SetColor(c);
    rt_->DrawRoundedRectangle(D2D1::RoundedRect(r, radius, radius), brush_, width);
}

void Renderer::Stroke(const D2D1_RECT_F &r, const D2D1_COLOR_F &c, float width) {
    if (!rt_ || !brush_) return;
    brush_->SetColor(c);
    rt_->DrawRectangle(r, brush_, width);
}

void Renderer::Line(float x0, float y0, float x1, float y1, const D2D1_COLOR_F &c, float width) {
    if (!rt_ || !brush_) return;
    brush_->SetColor(c);
    rt_->DrawLine(D2D1::Point2F(x0, y0), D2D1::Point2F(x1, y1), brush_, width);
}

void Renderer::Circle(float x, float y, float rad, const D2D1_COLOR_F &c, bool fill, float stroke) {
    if (!rt_ || !brush_) return;
    brush_->SetColor(c);
    if (fill) rt_->FillEllipse(D2D1::Ellipse(D2D1::Point2F(x, y), rad, rad), brush_);
    else rt_->DrawEllipse(D2D1::Ellipse(D2D1::Point2F(x, y), rad, rad), brush_, stroke);
}

void Renderer::FillGeometry(ID2D1Geometry *g, const D2D1_COLOR_F &c) {
    if (!rt_ || !brush_ || !g) return;
    brush_->SetColor(c);
    rt_->FillGeometry(g, brush_);
}

void Renderer::StrokeGeometry(ID2D1Geometry *g, const D2D1_COLOR_F &c, float width) {
    if (!rt_ || !brush_ || !g) return;
    brush_->SetColor(c);
    rt_->DrawGeometry(g, brush_, width);
}

void Renderer::DrawBitmap(ID2D1Bitmap *bmp, const D2D1_RECT_F &dst, const D2D1_RECT_F &src,
                          float opacity, D2D1_BITMAP_INTERPOLATION_MODE mode) {
    if (!rt_ || !bmp) return;
    if(dc_ && icc_ && opacity==1.f){
        D2D1_MATRIX_3X2_F save;
        dc_->GetTransform(&save);
        dc_->SetTransform(D2D1::Matrix3x2F::Scale((dst.right-dst.left)/(src.right-src.left),
            (dst.bottom-dst.top)/(src.bottom-src.top))*D2D1::Matrix3x2F::Translation(dst.left,dst.top));
        icc_->SetInput(0,bmp);
        dc_->DrawImage(icc_,nullptr,&src,mode==D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR?
                       D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR:D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC);
        dc_->SetTransform(save);
    }else if(dc_ && mode==D2D1_BITMAP_INTERPOLATION_MODE_LINEAR){
        dc_->DrawBitmap(bmp,&dst,opacity,D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC,&src,nullptr);
    }else rt_->DrawBitmap(bmp, &dst, opacity, mode, &src);
}

// Use the same bitmap interpolation and display ICC transform as the normal preview.
// Each cached mask is local to the photo, so scrolling changes only its translation.
void Renderer::DrawThumb(ID2D1Bitmap* bmp,D2D1_RECT_F dst,bool selected,bool hover){
    const float w=dst.right-dst.left,h=dst.bottom-dst.top;
    if(!bmp||w<=0||h<=0)return;
    auto sz=bmp->GetPixelSize();
    auto src=D2D1::RectF(0,0,float(sz.width),float(sz.height));
    auto key=std::make_pair(int(w*64+.5f),int(h*64+.5f));
    auto it=thumbMasks_.find(key);
    if(it==thumbMasks_.end()){
        ComPtr<ID2D1PathGeometry> path;
        ComPtr<ID2D1GeometrySink> sink;
        if(SUCCEEDED(factory_->CreatePathGeometry(&path)) && SUCCEEDED(path->Open(&sink))){
            // Elongated cubic shoulders soften the transition from straight edge to corner.
            float r=std::min(13.f,std::min(w,h)*.32f),k=r*.32f;
            sink->BeginFigure({r,0},D2D1_FIGURE_BEGIN_FILLED);
            sink->AddLine({w-r,0});
            sink->AddBezier(D2D1::BezierSegment({w-k,0},{w,k},{w,r}));
            sink->AddLine({w,h-r});
            sink->AddBezier(D2D1::BezierSegment({w,h-k},{w-k,h},{w-r,h}));
            sink->AddLine({r,h});
            sink->AddBezier(D2D1::BezierSegment({k,h},{0,h-k},{0,h-r}));
            sink->AddLine({0,r});
            sink->AddBezier(D2D1::BezierSegment({0,k},{k,0},{r,0}));
            sink->EndFigure(D2D1_FIGURE_END_CLOSED);
            if(SUCCEEDED(sink->Close())){
                if(thumbMasks_.size()>=48){
                    SafeRelease(thumbMasks_.begin()->second);
                    thumbMasks_.erase(thumbMasks_.begin());
                }
                it=thumbMasks_.emplace(key,path.Detach()).first;
            }
        }
    }
    if(!thumbLayer_)rt_->CreateLayer(nullptr,&thumbLayer_);
    if(it==thumbMasks_.end()||!thumbLayer_){DrawBitmap(bmp,dst,src);return;}
    auto move=D2D1::Matrix3x2F::Translation(dst.left,dst.top);
    auto mask=it->second;
    auto params=D2D1::LayerParameters(dst,mask,D2D1_ANTIALIAS_MODE_PER_PRIMITIVE,move);
    rt_->PushLayer(params,thumbLayer_);
    DrawBitmap(bmp,dst,src);
    rt_->PopLayer();
    D2D1_MATRIX_3X2_F previous;
    rt_->GetTransform(&previous);
    rt_->SetTransform(move);
    StrokeGeometry(mask,D2D1::ColorF(0xffffff,selected?.96f:hover?.74f:.22f),selected?1.6f:1.f);
    rt_->SetTransform(previous);
}

void Renderer::PushClip(const D2D1_RECT_F &r) {
    if (rt_) rt_->PushAxisAlignedClip(r, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
}

void Renderer::PopClip() {
    if (rt_) rt_->PopAxisAlignedClip();
}

// DirectWrite uses the same type runs when measuring and painting mixed-language labels.
static void SetCjkRuns(IDWriteTextLayout* layout,const std::wstring& s){
    for(UINT32 i=0;i<s.size();){
        auto chinese=[](wchar_t c){
            return (c>=0x3000 && c<=0x9fff)||(c>=0xff01 && c<=0xffef);
        };
        if(!chinese(s[i])){++i;continue;}
        UINT32 first=i++;
        while(i<s.size() && chinese(s[i]))++i;
        layout->SetFontFamilyName(L"Microsoft YaHei UI",{first,i-first});
    }
}

void Renderer::Text(const D2D1_RECT_F &r, const std::wstring &s, int font, const D2D1_COLOR_F &c,
                    DWRITE_TEXT_ALIGNMENT ha, DWRITE_PARAGRAPH_ALIGNMENT va, bool clip) {
    if (!rt_ || !brush_ || s.empty()) return;
    IDWriteTextFormat *f = Font(font);
    if (!f) return;

    brush_->SetColor(c);
    D2D1_DRAW_TEXT_OPTIONS opt = clip ? D2D1_DRAW_TEXT_OPTIONS_CLIP : D2D1_DRAW_TEXT_OPTIONS_NONE;
    float w=r.right-r.left,h=r.bottom-r.top;
    if(w<=0 || h<=0)return;
    int style=font*64+int(ha)*8+int(va);
    auto& cell=labels_[(std::hash<std::wstring>{}(s)+style)%192];
    if(!cell.layout||cell.style!=style||w!=cell.w||h!=cell.h||cell.text!=s){
        f->SetTextAlignment(ha);
        f->SetParagraphAlignment(va);
        SafeRelease(cell.layout);
        if(FAILED(dwrite_->CreateTextLayout(s.c_str(),UINT32(s.size()),f,w,h,&cell.layout))){
            rt_->DrawTextW(s.c_str(),UINT32(s.size()),f,r,brush_,opt);
            return;
        }
        SetCjkRuns(cell.layout,s);
        cell.style=style;cell.w=w;cell.h=h;cell.text=s;
    }
    rt_->DrawTextLayout({r.left,r.top},cell.layout,brush_,opt);
}

void Renderer::TextCenter(const D2D1_RECT_F &r, const std::wstring &s, int font,
                          const D2D1_COLOR_F &c) {
    Text(r, s, font, c, DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
}

float Renderer::Measure(const std::wstring &s, int font) const {
    if (!dwrite_ || s.empty()) return 0.0f;
    IDWriteTextFormat *f = fonts_[ClampI(font, 0, kFontCount - 1)];
    auto& widths=widths_[ClampI(font,0,kFontCount-1)];
    auto it=widths.find(s);
    if(it!=widths.end())return it->second;
    IDWriteTextLayout *layout = nullptr;
    if (FAILED(dwrite_->CreateTextLayout(s.c_str(), (UINT32)s.size(), f, 10000.0f, 1000.0f,
                                         &layout)) ||
        !layout)
        return 0.0f;
    SetCjkRuns(layout,s);
    DWRITE_TEXT_METRICS m{};
    layout->GetMetrics(&m);
    layout->Release();
    if(widths.size()>=128)widths.clear();
    if(s.size()<=256)widths.emplace(s,m.widthIncludingTrailingWhitespace);
    return m.widthIncludingTrailingWhitespace;
}
