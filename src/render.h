#pragma once
#include "common.h"
#include <d3d11.h>
#include <d2d1_1.h>

struct Theme {
    D2D1_COLOR_F bg = D2D1::ColorF(0x101013);
    D2D1_COLOR_F panel = D2D1::ColorF(0x202023);
    D2D1_COLOR_F card = D2D1::ColorF(0x29292D);
    D2D1_COLOR_F card2 = D2D1::ColorF(0x333338);
    D2D1_COLOR_F border = D2D1::ColorF(0x404046);
    D2D1_COLOR_F text = D2D1::ColorF(0xF5F5F7);
    D2D1_COLOR_F dim = D2D1::ColorF(0xC4C4CC);
    D2D1_COLOR_F dim2 = D2D1::ColorF(0x9E9EA9);
    D2D1_COLOR_F accent = D2D1::ColorF(0x65B4FF);
    D2D1_COLOR_F accentSoft = D2D1::ColorF(0x203F60);
    D2D1_COLOR_F green = D2D1::ColorF(0x48DB81);
    D2D1_COLOR_F red = D2D1::ColorF(0xFF706B);
    D2D1_COLOR_F amber = D2D1::ColorF(0xFFD059);
    D2D1_COLOR_F histR = D2D1::ColorF(0xFF5D5D);
    D2D1_COLOR_F histG = D2D1::ColorF(0x51E08A);
    D2D1_COLOR_F histB = D2D1::ColorF(0x5AA7FF);
    D2D1_COLOR_F histL = D2D1::ColorF(0xD8DBE2);
};

class Renderer {
public:
    bool Init(HWND hwnd);
    void UseWindowTarget(){legacy_=true;}
    void Shutdown();
    bool EnsureTarget();
    void DiscardDeviceResources();
    void OnResize(UINT w, UINT h, UINT dpi);
    void SetDpi(UINT dpi);

    bool BeginDraw();
    HRESULT EndDraw();
    std::shared_ptr<ID3D11Device> Device()const{return device_;}
    void DisableSharing(){device_.reset();}
    ID2D1Bitmap* SharedBitmap(ID3D11Texture2D*);
    void UpdateProfile(bool force=false);
    bool Managed() const {return icc_!=nullptr;}
    void ToggleProfile(){useIcc_=!useIcc_;UpdateProfile(true);}
    ID2D1RenderTarget *RT() { return rt_; }
    ID2D1Factory *Factory() { return factory_; }
    IDWriteFactory *DWrite() { return dwrite_; }

    ID2D1Bitmap *CreateBitmap(const uint8_t *bgra, int w, int h);
    void ReleaseBitmap(ID2D1Bitmap *&bmp) { SafeRelease(bmp); }
    ID2D1PathGeometry *BuildHistPath(const uint32_t bins[256], const D2D1_RECT_F &r);

    IDWriteTextFormat *Font(int idx) { return fonts_[ClampI(idx, 0, kFontCount - 1)]; }
    enum FontId { F10 = 0, F11, F12, F13, F16, F20, F34, kFontCount };

    enum Surface { Bar, Sidebar, Film, Sheen, Rim, Icon, Selection, GlassTint, GlassPlot, GlassSheen, GlassEdge, InnerEdge, SurfaceCount };
    enum Light { Sky, Pearl, Violet, LightCount };
    void Reflection(Light slot,D2D1_RECT_F r,float radius);
    void Gradient(Surface slot, D2D1_RECT_F bounds, float radius,
                  std::initializer_list<D2D1_GRADIENT_STOP> stops,
                  bool horizontal=false, bool stroke=false);
    void Fill(const D2D1_RECT_F &r, const D2D1_COLOR_F &c);
    void FillRound(const D2D1_RECT_F &r, float radius, const D2D1_COLOR_F &c);
    void StrokeRound(const D2D1_RECT_F &r, float radius, const D2D1_COLOR_F &c, float width = 1.0f);
    void Stroke(const D2D1_RECT_F &r, const D2D1_COLOR_F &c, float width = 1.0f);
    void Line(float x0, float y0, float x1, float y1, const D2D1_COLOR_F &c, float width = 1.0f);
    void Circle(float x, float y, float rad, const D2D1_COLOR_F &c, bool fill = true, float stroke = 1.0f);
    void FillGeometry(ID2D1Geometry *g, const D2D1_COLOR_F &c);
    void StrokeGeometry(ID2D1Geometry *g, const D2D1_COLOR_F &c, float width = 1.0f);
    void DrawThumb(ID2D1Bitmap*,D2D1_RECT_F,bool selected,bool hover);
    void DrawBitmap(ID2D1Bitmap *bmp, const D2D1_RECT_F &dst, const D2D1_RECT_F &src,
                    float opacity = 1.0f, D2D1_BITMAP_INTERPOLATION_MODE mode =
                        D2D1_BITMAP_INTERPOLATION_MODE_LINEAR);
    void PushClip(const D2D1_RECT_F &r);
    void PopClip();
    void Text(const D2D1_RECT_F &r, const std::wstring &s, int font,
              const D2D1_COLOR_F &c, DWRITE_TEXT_ALIGNMENT ha = DWRITE_TEXT_ALIGNMENT_LEADING,
              DWRITE_PARAGRAPH_ALIGNMENT va = DWRITE_PARAGRAPH_ALIGNMENT_NEAR,
              bool clip = true);
    void TextCenter(const D2D1_RECT_F &r, const std::wstring &s, int font, const D2D1_COLOR_F &c);
    float Measure(const std::wstring &s, int font) const;
    D2D1_SIZE_F Size() const { return size_; }
    UINT Dpi() const { return dpi_; }

private:
    ID2D1RadialGradientBrush* lights_[LightCount]={};
    struct GradientCache {
        ID2D1LinearGradientBrush* brush=nullptr;
        std::vector<D2D1_GRADIENT_STOP> stops;
    } gradients_[SurfaceCount];
    // Fixed-size, direct-mapped layout cache. A collision only causes a fresh layout.
    struct Label {
        std::wstring text;
        float w=0,h=0;
        int style=-1;
        IDWriteTextLayout* layout=nullptr;
    } labels_[192];
    mutable std::unordered_map<std::wstring,float> widths_[kFontCount];
    HWND hwnd_ = nullptr;
    ID2D1Factory *factory_ = nullptr;
    IDWriteFactory *dwrite_ = nullptr;
    bool Modern(UINT,UINT);
    bool AttachBackBuffer();
    bool useIcc_=true,legacy_=false,resizeFailed_=false;
    HMONITOR monitor_=nullptr;
    std::shared_ptr<ID3D11Device> device_;
    IDXGISwapChain *chain_=nullptr;
    ID2D1DeviceContext *dc_=nullptr;
    ID2D1Effect *icc_=nullptr;
    ID2D1RenderTarget *rt_ = nullptr;
    ID2D1Layer* thumbLayer_=nullptr;
    std::map<std::pair<int,int>,ID2D1PathGeometry*> thumbMasks_;
    ID2D1SolidColorBrush *brush_ = nullptr;
    IDWriteTextFormat *fonts_[kFontCount] = {};
    D2D1_SIZE_F size_ = D2D1::SizeF(0, 0);
    UINT dpi_ = 96;
};
