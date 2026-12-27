#pragma once
#include "libraw/libraw.h"
#include <algorithm>
#include <cmath>
#include <cwchar>
#include <string>
#include <string_view>
#include <charconv>

// Use only metadata already collected by the LibRaw reader. No file access.
namespace distance_meta {
inline std::wstring number(double value,int precision=-1){
    if(!std::isfinite(value))return L"∞";
    wchar_t text[64]{};
    std::swprintf(text,64,L"%.*f",precision<0?4:precision,value);
    std::wstring result=text;
    if(precision<0){
        while(!result.empty()&&result.back()==L'0')result.pop_back();
        if(!result.empty()&&result.back()==L'.')result.pop_back();
    }
    return result;
}
inline double approximate(const libraw_iparams_t& id){
    if(!id.xmpdata||!id.xmplen)return 0;
    std::string_view x(id.xmpdata,id.xmplen);
    constexpr std::string_view tag="exif:ApproximateFocusDistance";
    auto at=x.find(tag);
    if(at==x.npos)return 0;
    x.remove_prefix(at+tag.size());
    auto first=x.find_first_not_of(" \r\n\t=>\"'");
    if(first==x.npos)return 0;
    const char* p=x.data()+first;
    const char* end=x.data()+x.size();
    double a=0,b=1;
    auto r=std::from_chars(p,end,a);
    if(r.ec!=std::errc{})return 0;
    if(r.ptr<end&&*r.ptr=='/'){
        r=std::from_chars(r.ptr+1,end,b);
        if(r.ec!=std::errc{}||b<=0)return 0;
    }
    if(r.ptr==end||std::string_view("<\"' \t\r\n").find(*r.ptr)==x.npos)return 0;
    return a/b;
}
inline std::wstring read(const libraw_data_t& d){
    const auto& info=d.capture_distance;
    if(info.near_cm&&info.far_cm){
        auto cm=[](unsigned x){return x==65535?INFINITY:x/100.;};
        double lo=cm(info.near_cm),hi=cm(info.far_cm);
        if(lo>hi)std::swap(lo,hi);
        if(lo==hi)return std::isinf(lo)?L"∞":number(lo)+L" m";
        return number(lo)+L" – "+number(hi)+L" m";
    }
    if(info.nikon_kind==1)
        return number(.01*std::pow(10.,info.nikon_value/40.),2)+L" m";
    if(info.nikon_kind==2){
        double m=std::exp2((info.nikon_value/256.-80.)/12.);
        return number(m,m<.35?4:m<1?3:m<10?2:m<100?1:0)+L" m";
    }
    const auto pos=d.makernotes.sony.FocusPosition;
    const auto eq=d.lens.FocalLengthIn35mmFormat;
    if(pos>0&&pos<=255&&eq){
        if(pos==255)return L"∞（估算）";
        double m=(std::exp2(pos/16.-5.)+1.)*eq/1000.;
        wchar_t text[48]{};
        std::swprintf(text,48,L"%.4g",m);
        return std::wstring(L"约 ")+text+L" m（估算）";
    }
    for(double m:{d.makernotes.olympus.FocusDistance,info.subject_m}){
        if(m==-1)return L"∞ m";
        if(m>0&&m<1e7)return number(m)+L" m";
    }
    double m=approximate(d.idata);
    if(m>0&&m<1e7)return number(m)+L" m（估算）";
    return L"未记录";
}
}
