#pragma once
#include "profile.h"
#include <fstream>
#include <filesystem>
#include <vector>
#include <string>
#include <cstring>
namespace profile {
struct Correction {
    int hues=0,sats=0;
    std::vector<float> table;
};
// Read only the little-endian, two-illuminant, value-independent DCP subset.
// No file paths or external resources from the profile are followed.
inline bool external(LibRaw& raw,Correction &map){
    auto &i=raw.imgdata.idata;
    if(i.colors!=3||i.dng_version||!i.filters||raw.imgdata.color.as_shot_wb_applied)return false;
    std::string name=i.model;
    if(_strnicmp(name.c_str(),i.make,strlen(i.make)))name=std::string(i.make)+" "+name;
    if(name.empty()||name.find_first_of("\\/:*?\"<>|")!=std::string::npos)return false;
    wchar_t folder[1024]{};
    DWORD len=GetEnvironmentVariableW(L"ProgramData",folder,1024);
    if(!len||len>=1024)return false;
    auto file=std::filesystem::path(folder)/L"Adobe/CameraRaw/CameraProfiles/Adobe Standard"/
        (std::wstring(name.begin(),name.end())+L" Adobe Standard.dcp");
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    if(!in)return false;
    auto bytes=in.tellg();
    if(bytes<12||bytes>(8<<20))return false;
    std::vector<unsigned char> buf(size_t(bytes),0);
    in.seekg(0);
    if(!in.read((char*)buf.data(),bytes)||memcmp(buf.data(),"IIRC",4))return false;
    auto rd=[](const unsigned char*p){uint32_t u;memcpy(&u,p,4);return u;};
    size_t off=rd(buf.data()+4);
    if(off>buf.size()-2)return false;
    auto dir=buf.data()+off;
    int entries=dir[0]+256*dir[1];
    if(entries>512||off+2+12*entries>buf.size())return false;
    auto tag=[&](int key,int type,unsigned count)->const unsigned char*{
        for(int k=0;k<entries;k++){
            auto t=dir+2+12*k;
            if(t[0]+256*t[1]!=key||t[2]+256*t[3]!=type||rd(t+4)!=count)continue;
            size_t n=size_t(count)*(type==10?8:type==2?1:type==3?2:4);
            if(n<=4)return t+8;
            size_t pos=rd(t+8);
            if(pos+n<=buf.size())return buf.data()+pos;
        }
        return nullptr;
    };
    auto model=tag(50708,2,unsigned(name.size()+1));
    if(!model||memcmp(model,name.c_str(),name.size()+1))return false;
    libraw_dng_color_t d[2]{};
    for(int l=0;l<2;l++){
        auto ill=tag(50778+l,3,1);
        if(!ill)return false;
        d[l].illuminant=ill[0]+256*ill[1];
        for(int f=0;f<2;f++){
            auto values=tag((f?50964:50721)+l,10,9);
            if(!values)return false;
            for(int k=0;k<9;k++){
                auto p=values+8*k;
                int denom=int32_t(rd(p+4));
                if(!denom)return false;
                float value=float(int32_t(rd(p)))/denom;
                if(f)d[l].forwardmatrix[k/3][k%3]=value;
                else d[l].colormatrix[k/3][k%3]=value;
            }
        }
    }
    auto dims=tag(50937,4,3);
    Correction result;
    const unsigned char *data[2]{};
    if(dims){
        unsigned h=rd(dims),s=rd(dims+4);
        if(h<2||h>360||s<2||s>256||rd(dims+8)!=1)return false;
        result.hues=h;result.sats=s;
        unsigned count=3*h*s;
        data[0]=tag(50938,11,count);data[1]=tag(50939,11,count);
        if(!data[0]||!data[1])return false;
        result.table.resize(count);
        for(auto ptr:data)for(unsigned k=0;k<count;k++){
            float v;memcpy(&v,ptr+4*k,4);
            if(!std::isfinite(v)||fabsf(v)>((k%3)?8.f:180.f))return false;
        }
    }
    double t=0;
    if(!dual(raw,d,&t))return false;
    for(size_t k=0;k<result.table.size();k++){
        float a,b;memcpy(&a,data[0]+4*k,4);memcpy(&b,data[1]+4*k,4);
        result.table[k]=float(a+t*(b-a));
    }
    map=std::move(result);
    return true;
}
}
