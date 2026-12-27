#include "distance_meta.h"
#include <windows.h>
#include <cstdio>
int wmain(int argc,wchar_t** argv){
 for(int i=1;i<argc;i++){
  LibRaw raw;
  int error=raw.open_file(argv[i]);
  auto val=error?L"打开失败":distance_meta::read(raw.imgdata);
  auto utf8=[](const std::wstring& s){
    std::string out(4*s.size()+1,0);
    WideCharToMultiByte(CP_UTF8,0,s.c_str(),-1,out.data(),int(out.size()),nullptr,nullptr);
    return out;
  };
  std::wstring path=argv[i];
  printf("%s\t%s\n",utf8(path.substr(path.find_last_of(L"/\\")+1)).c_str(),utf8(val).c_str());fflush(stdout);
 }
 return 0;
}
