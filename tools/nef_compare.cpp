// Compile once against each version of LibRaw. The companion script
// compares the complete sensor plane in memory, including row stride.
#include <windows.h>
#include <omp.h>
#include <cstdio>
#include <cstring>
#include "libraw/libraw.h"

int wmain(int argc,wchar_t** argv){
    if(argc!=5)return 1;
    const int threads=_wtoi(argv[1]);
    if(threads<1 || threads>64)return 1;
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    LibRaw decoder;
    if(decoder.open_file(argv[2]) || decoder.unpack())return 2;
    const auto& d=decoder.imgdata;
    const size_t bytes=size_t(d.sizes.raw_pitch)*d.sizes.raw_height;
    if(!d.rawdata.raw_image || !bytes || bytes>134217728)return 3;
    const bool write=wcscmp(argv[3],L"write")==0;
    const DWORD access=write?FILE_MAP_WRITE:FILE_MAP_READ;
    HANDLE mapping=OpenFileMappingW(access,FALSE,argv[4]);
    if(!mapping)return 4;
    void* pixels=MapViewOfFile(mapping,access,0,0,bytes);
    if(!pixels){CloseHandle(mapping);return 5;}
    int result=0;
    if(write)std::memcpy(pixels,d.rawdata.raw_image,bytes);
    else if(std::memcmp(pixels,d.rawdata.raw_image,bytes))result=6;
    UnmapViewOfFile(pixels);
    CloseHandle(mapping);
    std::printf("%zu",bytes);
    return result;
}
