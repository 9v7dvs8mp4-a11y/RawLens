#include "libraw/libraw.h"
#include "internal/rawlens_job.h"
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdio>
#include <omp.h>
#include <cstring>
#include <cstdlib>

// Count late submissions on the optional CRX path without submitting any GPU work.
using Transform = bool (*)(const int16_t*,int,int,int,int,int,void*,const uint32_t*,unsigned);
extern "C" void rlSetTransform(Transform);
static int staleSubmissions;
static bool probe(const int16_t*,int,int,int,int,int,void*,const uint32_t*,unsigned){
    if(rawlens_job::current().stale())++staleSubmissions;
    return false;
}

// Measure from invalidating a live generation until LibRaw::unpack returns,
// including the OpenMP join and error cleanup. Open and disk lookup excluded.
int wmain(int argc,wchar_t**argv){
    if(argc<2)return 1;
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    using Clock=std::chrono::steady_clock;
    const bool bands=std::getenv("RAWLENS_TEST_BANDS")!=nullptr;
    printf("file,planned_ms,actual_ms,exit_ms%s\n",bands?",stale_submissions":"");
    for(int delay:{5,17,31})for(int i=1;i<argc;i++){
        if(bands && delay!=17)continue;
        LibRaw raw;
        if(raw.open_file(argv[i]) || !strstr(raw.unpack_function_name(),"crxLoadRaw"))return 2;
        std::atomic<int> gen{1};
        rawlens_job::Scope ticket(&gen,1);
        staleSubmissions=0;
        if(bands)rlSetTransform(probe);
        Clock::time_point signal;
        auto start=Clock::now();
        std::thread cancel([&]{
            std::this_thread::sleep_until(start+std::chrono::milliseconds(delay));
            signal=Clock::now();
            gen.store(2);
        });
        int e=raw.unpack();
        auto end=Clock::now();
        cancel.join();
        if(bands)rlSetTransform(nullptr);
        if(e!=LIBRAW_CANCELLED_BY_CALLBACK || end<signal){
            fprintf(stderr,"file %d status %d\n",i,e);return 3;
        }
        printf("%d,%d,%.3f,%.3f",i-1,delay,
               std::chrono::duration<double,std::milli>(signal-start).count(),
               std::chrono::duration<double,std::milli>(end-signal).count());
        if(bands)printf(",%d",staleSubmissions);
        putchar('\n');
        fflush(stdout);
    }
    return 0;
}
