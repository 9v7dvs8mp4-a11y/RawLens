#include "internal/rawlens_job.h"
#include "libraw/libraw.h"
#include <chrono>
#include <thread>
#include <cstdio>
#include <omp.h>
#include <atomic>
#include <vector>
#include <cstring>
// Run with full single-tile C-RAW files. No output image is written.
int wmain(int n,wchar_t**argv){
 if(n<2)return 1;
 omp_set_dynamic(0);omp_set_num_threads(2);
 for(int i=1;i<n;++i){
  LibRaw ref;
  if(ref.open_file(argv[i])||ref.unpack()||!ref.imgdata.rawdata.raw_image)return 2;
  size_t bytes=size_t(ref.imgdata.sizes.raw_pitch)*ref.imgdata.sizes.raw_height;
  std::atomic<int> errors{0},cancelled{0},ready{0};
  std::vector<std::thread> jobs;
  for(int j=0;j<4;++j)jobs.emplace_back([&,j](){
    omp_set_dynamic(0);omp_set_num_threads(4);
    ++ready;
    while(ready.load()<4)std::this_thread::yield();
    for(int iter=0;iter<3;++iter){
      LibRaw raw;
      std::atomic<int> gen{0};
      rawlens_job::Scope scope(&gen,0,j>=2);
      if(raw.open_file(argv[i])){++errors;continue;}
      std::thread stop;
      bool interrupt=(j==iter%2&&iter<2);
      if(interrupt)stop=std::thread([&](){
        std::this_thread::sleep_for(std::chrono::milliseconds(10+iter*8));++gen;
      });
      int rc=raw.unpack();
      if(stop.joinable())stop.join();
      if(interrupt&&rc==LIBRAW_CANCELLED_BY_CALLBACK){++cancelled;continue;}
      if(rc||!raw.imgdata.rawdata.raw_image||
        size_t(raw.imgdata.sizes.raw_pitch)*raw.imgdata.sizes.raw_height!=bytes||
        std::memcmp(ref.imgdata.rawdata.raw_image,raw.imgdata.rawdata.raw_image,bytes))++errors;
    }
  });
  for(auto &t:jobs)t.join();
  printf("%d,%d,%d,%d\n",i-1,12-cancelled.load(),cancelled.load(),errors.load());
  if(errors)return 3;
 }
 return 0;
}
