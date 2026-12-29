#include "libraw/libraw.h"
#include <chrono>
#include <cstdio>
#include <omp.h>
int wmain(int argc,wchar_t**argv){
 if(argc<3 || _wtoi(argv[1])<1 || _wtoi(argv[1])>64)return 2;
 omp_set_dynamic(0);omp_set_num_threads(_wtoi(argv[1]));
 for(int i=2;i<argc;i++){
  LibRaw raw;
  int e=raw.open_file(argv[i]);if(e){printf("%d open %d\n",i,e);continue;}
  auto t=std::chrono::steady_clock::now();e=raw.unpack();
  auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
  auto&s=raw.imgdata.sizes;auto p=raw.imgdata.rawdata.raw_image;
  unsigned long long h[8]={};
  if(!e&&raw.imgdata.rawdata.color4_image){auto rgb=raw.imgdata.rawdata.color4_image;for(size_t j=0;j<size_t(s.raw_height)*s.raw_width;j++)for(int c=0;c<3;c++)h[j&7]=h[j&7]*1099511628211ull+rgb[j][c];}
  if(!e&&p)for(size_t j=0;j<size_t(s.raw_height)*s.raw_width;j++)h[j&7]=h[j&7]*1099511628211ull+p[j];
  printf("%d %s %s %dx%d ISO%.0f bayer=%d e=%d ",i,raw.imgdata.idata.model,raw.unpack_function_name(),s.raw_width,s.raw_height,raw.imgdata.other.iso_speed,!!p,e);
  for(auto v:h)printf("%016llx",v);
  printf(" %.2f\n",ms);fflush(stdout);
 }
 return 0;
}