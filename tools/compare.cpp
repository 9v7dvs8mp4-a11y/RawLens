#include "raw_engine.h"
#include <cstdio>
#include <omp.h>
#include <cstring>
int wmain(int argc,wchar_t**argv){
 if(argc<5)return 1;
 omp_set_num_threads(4);CoInitializeEx(nullptr,COINIT_MULTITHREADED);
 DecodeOptions o;o.quality=_wtoi(argv[1]);o.sharpen=!getenv("NO_SHARP");
 o.tone=!getenv("ALT_CURVE");o.crxGpu=getenv("TEST_CRX")!=nullptr;
 bool save=!wcscmp(argv[2],L"save");
 for(int i=4;i<argc;i++){
  std::shared_ptr<ImageData>a;std::wstring e;
  if(!DecodeFullRaw(argv[i],o,nullptr,0,a,e)||!a||a->bgra.empty())return 2;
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
 return 0;
}
