#include "cuda_decode.h"
#include "render.h"
#include "raw_engine.h"
#include <omp.h>
#include <thread>
#include <vector>
#include <numeric>
int wmain(int argc,wchar_t**argv){
    if(argc<2)return 1;
    CoInitializeEx(nullptr,COINIT_MULTITHREADED);
    HWND window=CreateWindowExW(0,L"STATIC",L"Pipeline",WS_POPUP,0,0,800,600,nullptr,nullptr,GetModuleHandleW(nullptr),nullptr);
    Renderer ren;
    if(!window||!ren.Init(window)||!ren.EnsureTarget())return 2;
    FILE* log=_wfopen(L"build/pipeline.log",L"wb");
    if(!log)return 3;
    DecodeOptions opt;
    opt.interop=ren.Device(); if(auto q=getenv("RAWLENS_TEST_QUALITY"))opt.quality=atoi(q);
    std::shared_ptr<ImageData> warm;
    std::wstring err;
    if(!DecodeFullRaw(argv[1],opt,nullptr,0,warm,err))return 4;
    warm.reset();
    for(int n:{1,3,3,1}){
        std::atomic<int> next{0},ok{0},textures{0},wavelet{0};
        std::vector<double> unpack(argc-1),disp(argc-1);
        std::vector<std::thread> threads;
        auto start=GetTickCount64();
        for(int k=0;k<n;k++)threads.emplace_back([&]{
            omp_set_dynamic(0);omp_set_num_threads(4);
            for(;;){
                int i=next++;
                if(i>=argc-1)break;
                std::shared_ptr<ImageData> image;
                std::wstring error;
                if(!DecodeFullRaw(argv[1+i],opt,nullptr,0,image,error))continue;
                if(image->cuda||image->directCompute){if(opt.quality==image->quality||image->quality==91)++ok;}
                if(image->texture)++textures;
                if(image->residentBayer)++wavelet;
                unpack[i]=image->unpackMs;
                disp[i]=image->convertMs;
            }
        });
        for(auto &t:threads)t.join();
        auto elapsed=GetTickCount64()-start;
        fprintf(log,"workers=%d files=%d gpu=%d shared=%d total=%llu ms unpackAvg=%.1f displayAvg=%.1f\n",
              n,argc-1,int(ok),int(textures),elapsed,std::accumulate(unpack.begin(),unpack.end(),0.)/(argc-1),
              std::accumulate(disp.begin(),disp.end(),0.)/(argc-1));
        fprintf(log,"resident=%d\n",int(wavelet));
        fflush(log);
        if(ok!=argc-1)return 5;
    }
    fclose(log);ReleaseCudaFrames();ren.Shutdown();DestroyWindow(window);
    return 0;
}
