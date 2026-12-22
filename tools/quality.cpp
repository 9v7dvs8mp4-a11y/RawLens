#include "raw_engine.h"
#include <omp.h>
#include <cstdio>
int wmain(int argc,wchar_t**argv){
 if(argc<4)return 3;
 CoInitializeEx(nullptr,COINIT_MULTITHREADED);omp_set_num_threads(4);
 DecodeOptions o;o.lockedGain=1024;if(getenv("TEST_CURVE"))o.tone=0;o.quality=_wtoi(argv[1]); if(!o.quality){o.quality=11;o.cuda=false;}
 for(int i=3;i<argc;i++){
 std::shared_ptr<ImageData>a;std::wstring e;
 if(!DecodeFullRaw(argv[i],o,nullptr,0,a,e)||a->bgra.empty())return 1;
 printf("%d %dx%d cuda%d dx%d q%d gain%.3f\n",i-3,a->w,a->h,a->cuda,a->directCompute,a->quality,a->sceneGain);
 auto path=std::wstring(argv[2])+std::to_wstring(i-3)+L".bin";
 auto f=_wfopen(path.c_str(),L"wb");if(!f)return 2;
 int w=std::min(1024,a->w),h=std::min(1024,a->h);
 for(int y=(a->h-h)/2;y<(a->h-h)/2+h;y++)fwrite(&a->bgra[4*(y*a->w+(a->w-w)/2)],4,w,f);
 fclose(f);}
return 0;}
