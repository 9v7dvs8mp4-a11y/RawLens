#include "dx_decode.h"
#include "libraw/libraw.h"
#include <cstdio>
#include <chrono>
#include <omp.h>
int wmain(int argc,wchar_t**argv){
    omp_set_num_threads(4);
    for(int i=1;i<argc;i++){
        std::vector<unsigned short> ref;
        for(int k=0;k<4;k++){
            LibRaw raw;
            if(raw.open_file(argv[i]))return 2;
            EnableCrx(k%2);
            auto t=std::chrono::steady_clock::now();
            if(raw.unpack())return 3;
            EndCrx();
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
            auto s=raw.imgdata.sizes;auto p=raw.imgdata.rawdata.raw_image;
            size_t n=size_t(s.raw_width)*s.raw_height;
            if(!p||!n)return 4;
            if(k==0)ref.assign(p,p+n);
            size_t diff=0,first=n;
            for(size_t j=0;j<n;j++)if(ref[j]!=p[j]){if(!diff)first=j;diff++;}
            printf("frame=%d gpu=%d samples=%zu ms=%.2f mismatches=%zu first=%zu\n",i,int(CrxGpuUsed()),n,ms,diff,first);
            fflush(stdout);
            if(diff)return 5;
            if(k%2&&!CrxGpuUsed())return 6;
        }
    }
    return 0;
}
