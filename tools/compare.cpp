#include <wrl/client.h>
#include "raw_engine.h"
#include "cuda_decode.h"
#include "render.h"
#include <cstdio>
#include <omp.h>
#include <cstring>
// Test-only path. Read back the actual display texture and undo the
// BGRA/RGBA byte swap before comparing to the baseline file.
static bool readFrame(ImageData &a, ID3D11Device *dev){
 if(!a.texture || !a.cuda)return false;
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
int wmain(int argc,wchar_t**argv){
 if(argc<5)return 1;
 omp_set_num_threads(4);CoInitializeEx(nullptr,COINIT_MULTITHREADED);
 DecodeOptions o;o.quality=_wtoi(argv[1]);o.sharpen=!getenv("NO_SHARP");
 o.tone=!getenv("ALT_CURVE");o.crxGpu=getenv("TEST_CRX")!=nullptr;
 Renderer ren;
 HWND window=nullptr;
 if(getenv("RAWLENS_CHECK_TEXTURE")){
  window=CreateWindowExW(0,L"STATIC",L"Check",WS_POPUP,0,0,800,600,nullptr,nullptr,GetModuleHandleW(nullptr),nullptr);
  if(!window||!ren.Init(window)||!ren.EnsureTarget())return 7;
  o.interop=ren.Device();
  if(!o.interop)return 8;
 }
 bool save=!wcscmp(argv[2],L"save");
 for(int i=4;i<argc;i++){
  std::shared_ptr<ImageData>a;std::wstring e;
  const bool prefetch=getenv("RAWLENS_CHECK_STAGE") && !save && i>4;
  if(!DecodeFullRaw(argv[i],o,nullptr,0,a,e,prefetch)||!a)return 2;
  if(prefetch && !a->stagedUpload)return 10;
  if(window && !readFrame(*a,o.interop.get()))return 9;
  if(a->bgra.empty())return 2;
  auto path=std::wstring(argv[3])+std::to_wstring(i-4)+L".bin";
  if(save && GetFileAttributesW(path.c_str())!=INVALID_FILE_ATTRIBUTES)return 6;
  FILE*f=_wfopen(path.c_str(),save?L"wb":L"rb");if(!f)return 3;
  auto match=[&](const void *p,size_t n){
   if(save)return fwrite(p,1,n,f)==n;
   std::vector<unsigned char> b(1<<20);
   for(size_t k=0;k<n;k+=b.size()){
    size_t len=std::min(n-k,b.size());
    if(fread(b.data(),1,len,f)!=len||memcmp(b.data(),(const unsigned char*)p+k,len))return false;
   }
   return true;
  };
  int meta[]={a->w,a->h,a->quality,int(a->cuda),int(a->directCompute),int(a->residentBayer)};
  if(!match(meta,sizeof meta)||!match(&a->sceneGain,sizeof(float))||
     !match(a->histR,sizeof a->histR)||!match(a->histG,sizeof a->histG)||!match(a->histB,sizeof a->histB)||
     !match(a->histL,sizeof a->histL)||!match(a->bgra.data(),a->bgra.size())||(!save&&fgetc(f)!=EOF))return 4;
  if(fclose(f))return 5;
  printf("%d q=%d cuda=%d dx=%d bytes=%zu OK\n",i-4,a->quality,a->cuda,a->directCompute,a->bgra.size());fflush(stdout);
 }
 if(window){ReleaseCudaFrames();ren.Shutdown();DestroyWindow(window);}
 return 0;
}
