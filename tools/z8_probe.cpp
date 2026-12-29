// Console test. Arguments: mode (0 unpack, 1 CPU, 2 interop, 3 memory),
// quality (11 DHT, 13 RCD, 14 fast DirectCompute), then one or more file names.
// Set RAWLENS_GPU=directcompute or auto before starting the process.
#include <io.h>
#include <fcntl.h>
#include <wrl/client.h>
#include "raw_engine.h"
#include "cuda_decode.h"
#include "render.h"
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <cstring>
// Test-only path. Read back the actual display texture and undo the
// BGRA/RGBA byte swap before comparing to the baseline file.
static bool readFrame(ImageData &a, ID3D11Device *dev){
 if(!a.texture )return false;
 D3D11_TEXTURE2D_DESC d{};
 a.texture->GetDesc(&d);
 if(d.Format!=DXGI_FORMAT_R8G8B8A8_UNORM || d.Width!=UINT(a.w) || d.Height!=UINT(a.h))return false;
 d.Usage=D3D11_USAGE_STAGING;
 d.BindFlags=0;
 d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
 Microsoft::WRL::ComPtr<ID3D11Texture2D> staging;
 if(FAILED(dev->CreateTexture2D(&d,nullptr,staging.GetAddressOf())))return false;
 Microsoft::WRL::ComPtr<ID3D11DeviceContext> dc;
 dev->GetImmediateContext(dc.GetAddressOf());
 dc->CopyResource(staging.Get(),a.texture.get());
 D3D11_MAPPED_SUBRESOURCE m{};
 a.bgra.resize(size_t(a.w)*a.h*4);
 if(FAILED(dc->Map(staging.Get(),0,D3D11_MAP_READ,0,&m)))return false;
 for(int y=0;y<a.h;y++){
  auto src=static_cast<const uint8_t*>(m.pData)+size_t(y)*m.RowPitch;
  auto dst=a.bgra.data()+size_t(y)*a.w*4;
  for(int x=0;x<a.w;++x,src+=4,dst+=4){
   dst[0]=src[2]; dst[1]=src[1]; dst[2]=src[0]; dst[3]=src[3];
  }
 }
 dc->Unmap(staging.Get(),0);
 return true;
}
#include "libraw/libraw.h"
#include <zlib.h>
int wmain(int n,wchar_t**v){
 if(n<4)return 2;
 CoInitializeEx(nullptr,COINIT_MULTITHREADED);omp_set_num_threads(6);
 Renderer ren;DecodeOptions o;int mode=_wtoi(v[1]);o.quality=_wtoi(v[2]);
 // Set RAWLENS_PROBE_XTRANS=1 to exercise the optional X-Trans path.
 const char *xt=std::getenv("RAWLENS_PROBE_XTRANS");
 o.xtrans=xt && !std::strcmp(xt,"1");
 if(mode==1)o.cuda=false;
 if(mode==2){HWND h=CreateWindowExW(0,L"STATIC",L"test",WS_POPUP,0,0,800,600,nullptr,nullptr,GetModuleHandleW(nullptr),nullptr);
 if(!ren.Init(h)||!ren.EnsureTarget())return 6;o.interop=ren.Device();}
 for(int i=3;i<n;i++){
 std::wstring e;
 if(!mode){LibRaw r;int rc=r.open_file(v[i]);auto t=DecodeRawThumb(v[i],e,260,180);
 printf("%ls %s comp=%d thumb=%dx%d open=%d ",v[i],r.imgdata.idata.model,r.imgdata.makernotes.nikon.NEFCompression,t?t->w:0,t?t->h:0,rc);
 printf("unpack=%d\n",rc?rc:r.unpack());continue;}
 std::shared_ptr<ImageData>a;
 if(!DecodeFullRaw(v[i],o,nullptr,0,a,e,false)||!a){printf("%ls fail\n",v[i]);continue;}
 printf("%.2f %.2f %.2f ",a->unpackMs,a->processMs+a->convertMs,a->totalMs);
 bool sh=!!a->texture;if(sh&&!readFrame(*a,o.interop.get()))return 8;
 unsigned long long r=0,g=0,b=0;
 for(size_t k=0;k<a->bgra.size();k+=4){b+=a->bgra[k];g+=a->bgra[k+1];r+=a->bgra[k+2];}
 double m=double(a->w)*a->h;
 printf("%ls %s %dx%d q%d shared%d %08lx %.1f %.1f %.1f\n",v[i],a->exif.embeddedPreview?"JPEG":a->cuda?"CUDA":a->directCompute?"DX":"CPU",a->w,a->h,a->quality,sh,crc32(0,a->bgra.data(),a->bgra.size()),r/m,g/m,b/m);fflush(stdout);}
 if(mode==2){ReleaseCudaFrames();ren.Shutdown();}return 0;}
