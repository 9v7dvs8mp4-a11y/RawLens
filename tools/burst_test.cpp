// Full RAW -> shared CUDA texture throughput. No UI or preview substitution.
#include "cuda_decode.h"
#include "render.h"
#include "raw_engine.h"
#include <chrono>
#include <omp.h>
#include <thread>
#include <cstdio>

int wmain(int argc,wchar_t**argv){
    if(argc<3)return 1;
    CoInitializeEx(nullptr,COINIT_MULTITHREADED);
    HWND window=CreateWindowExW(0,L"STATIC",L"Burst",WS_POPUP,0,0,800,600,nullptr,nullptr,GetModuleHandleW(nullptr),nullptr);
    Renderer renderer;
    if(!window||!renderer.Init(window)||!renderer.EnsureTarget())return 2;
    DecodeOptions opt;
    opt.quality=11;
    opt.interop=renderer.Device();
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    std::shared_ptr<ImageData> warm;
    std::wstring error;
    if(!DecodeFullRaw(argv[1],opt,nullptr,0,warm,error)||!warm->cuda||!warm->texture)return 3;
    warm.reset();
    using Clock=std::chrono::steady_clock;
    std::atomic<int> next{1},count{0};
    std::vector<std::thread> workers;
    const auto start=Clock::now();
    for(int i=0;i<4;++i)workers.emplace_back([&]{
        omp_set_dynamic(0);
        omp_set_num_threads(4);
        for(int j=next++;j<argc;j=next++){
            std::shared_ptr<ImageData> img;
            std::wstring err;
            if(!DecodeFullRaw(argv[j],opt,nullptr,j,img,err,true)||!img||
               !img->cuda||img->quality!=11||!img->texture||!img->stagedUpload||
               img->exif.embeddedPreview||int64_t(img->w)*img->h<44000000)continue;
            ++count;
        }
    });
    for(auto &worker:workers)worker.join();
    double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    ReleaseCudaFrames();
    renderer.Shutdown();
    DestroyWindow(window);
    if(count!=argc-1){fprintf(stderr,"valid=%d expected=%d\n",count.load(),argc-1);return 4;}
    printf("frames,total_ms,mean_ms,fps\n%d,%.3f,%.3f,%.3f\n",count.load(),ms,ms/count,1000.*count/ms);
    return 0;
}
