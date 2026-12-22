#include "dx_decode.h"
#include <cstdio>
#include <omp.h>
int wmain(int argc,wchar_t**argv){
 CoInitializeEx(nullptr,COINIT_MULTITHREADED);
 omp_set_num_threads(4);
 for(int i=1;i<argc;i++){
    std::wstring err;
    DecodeOptions o; if(auto q=getenv("RAWLENS_TEST_QUALITY"))o.quality=atoi(q);
    std::shared_ptr<ImageData> a,b;
    if(!DecodeFullRaw(argv[i],o,nullptr,0,a,err))return 1;
    o.crxGpu=true;
    if(!DecodeFullRaw(argv[i],o,nullptr,0,b,err))return 2;
    if(a->bgra.size()!=b->bgra.size()||a->bgra.empty())return 3;
    size_t diff=0;
    for(size_t j=0;j<a->bgra.size();j++)diff+=a->bgra[j]!=b->bgra[j];
    printf("frame=%d cuda=%d dx=%d resident=%d bytes=%zu differences=%zu gain=%f/%f ms=%.1f/%.1f\n",i,b->cuda,b->directCompute,b->residentBayer,b->bgra.size(),diff,a->sceneGain,b->sceneGain,a->totalMs,b->totalMs);
    fflush(stdout);
    if(!b->residentBayer||a->crxGpu||!b->crxGpu||a->cuda!=b->cuda||a->directCompute!=b->directCompute||diff||a->sceneGain!=b->sceneGain)return 4;
 }
 return 0;
}
