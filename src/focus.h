#pragma once
#include "raw_engine.h"
#include "libraw/libraw.h"
#include <algorithm>
#include <cmath>

// Panasonic RW2 often stores AFPointPosition only in the JPEG Exif APP1.
// Limit reads to the header, validate TIFF byte order, offsets and rationals.
inline bool PanasonicPosition(const std::wstring& path,float& x,float& y){
    FILE* file=_wfopen(path.c_str(),L"rb");
    if(!file)return false;
    unsigned char buf[98304];
    size_t n=fread(buf,1,sizeof buf,file);
    fclose(file);
    for(size_t i=0;i+20<n;i++){
        if(memcmp(buf+i,"\xff\xe1",2)||memcmp(buf+i+4,"Exif\0\0II\x2a\0",10))continue;
        size_t end=i+2+buf[i+2]*256+buf[i+3],base=i+10;
        if(end>n||end<base+8)continue;
        auto rd=[&](size_t j){uint32_t v;memcpy(&v,buf+j,4);return v;};
        for(size_t j=base+8;j+14<=end;j++){
            if(memcmp(buf+j,"Panasonic\0\0\0",12))continue;
            unsigned count=buf[j+12]+256*buf[j+13];
            size_t start=j+14;
            if(count>(end-start)/12)continue;
            for(size_t k=start;k<start+12*count;k+=12){
                if(rd(k)!=0x5004d || rd(k+4)!=2)continue;
                size_t pos=base+rd(k+8);
                if(pos+16>end||!rd(pos+4)||!rd(pos+12))continue;
                x=float(rd(pos))/rd(pos+4); y=float(rd(pos+8))/rd(pos+12);
                return x>=0&&x<=1&&y>=0&&y<=1;
            }
        }
    }
    return false;
}

struct FocusExtras {
    unsigned w=0,h=0;
    static void note(void* ctx,int tag,int type,int len,unsigned order,void* stream,INT64){
        if(tag!=0x2037 || !((type==7 && len==6)||(type==3 && len==3)))return;
        unsigned char b[6];
        if(static_cast<LibRaw_abstract_datastream*>(stream)->read(b,1,6)!=6)return;
        auto u=[&](int i){return order==0x4d4d?b[i]*256+b[i+1]:b[i]+256*b[i+1];};
        if(u(4)){auto& a=*static_cast<FocusExtras*>(ctx);a.w=u(0);a.h=u(2);}
    }
};

// Normalized in displayed orientation. Anchor on an actual point nearest
// the group centroid so gaps between disjoint subjects are not targeted.
inline void ReadFocus(const libraw_data_t& d,ExifInfo& e,const std::wstring& path,const FocusExtras& extra){
    auto& boxes=e.focus;
    boxes.clear();
    const auto& s=d.sizes;
    const auto& m=d.makernotes;
    int maker=d.idata.maker_index;
    auto add=[&](float x,float y,float w,float h,bool confirmed=false){
        if(!(x>=0 && x<=1 && y>=0 && y<=1 && w>=0 && w<=1 && h>=0 && h<=1) ||
           (x==0 && y==0) || boxes.size()>=2048)return;
        if(s.flip&1)x=1-x;
        if(s.flip&2)y=1-y;
        if(s.flip&4){std::swap(x,y);std::swap(w,h);}
        boxes.push_back({x,y,w,h,confirmed});
    };
    if(maker==LIBRAW_CAMERAMAKER_Sony){
        auto p=m.sony.FocusLocation;
        if(p[0] && p[1]){
            bool valid=extra.w<=p[0] && extra.h<=p[1];
            add(float(p[2])/p[0],float(p[3])/p[1],valid?float(extra.w)/p[0]:0,valid?float(extra.h)/p[1]:0);
        }
    }else if(maker==LIBRAW_CAMERAMAKER_Panasonic){
        float x=0,y=0;
        if(PanasonicPosition(path,x,y))add(x,y,0,0);
    }else if(maker==LIBRAW_CAMERAMAKER_Olympus){
        auto p=m.olympus.AFPointSelected;
        if(p[1]>=0&&p[2]>=0&&p[3]>=p[1]&&p[4]>=p[2]&&p[3]<=1&&p[4]<=1)
            add(float((p[1]+p[3])*.5),float((p[2]+p[4])*.5),float(p[3]-p[1]),float(p[4]-p[2]));
    }else if(maker==LIBRAW_CAMERAMAKER_Ricoh){
        auto& r=m.ricoh;
        auto x=r.AFAreaXPosition,y=r.AFAreaYPosition;
        if(r.SensorWidth && r.SensorHeight && x[1]>=x[0] && y[1]>=y[0] && x[1]<r.SensorWidth && y[1]<r.SensorHeight)
            add((float(x[0])+x[1])*.5f/r.SensorWidth,(float(y[0])+y[1])*.5f/r.SensorHeight,
                float(x[1]-x[0])/r.SensorWidth,float(y[1]-y[0])/r.SensorHeight);
    }else if(maker==LIBRAW_CAMERAMAKER_Fujifilm && s.width && s.height){
        auto p=m.fuji.FocusPixel;
        // RAF FocusPixel is recorded in the embedded JPEG coordinate space.
        auto &t=d.thumbnail;
        if(t.twidth && t.theight && p[0]<t.twidth && p[1]<t.theight)
            add(float(p[0])/t.twidth,float(p[1])/t.theight,0,0);
        else if(p[0]<s.width && p[1]<s.height)
            add(float(p[0])/s.width,float(p[1])/s.height,0,0);
    }
    for(int j=0;j<m.common.afcount && j<LIBRAW_AFDATA_MAXCOUNT && boxes.empty();j++){
        auto& a=m.common.afdata[j]; auto p=a.AFInfoData;
        unsigned len=a.AFInfoData_length;
        if(!p || len<16)continue;
        auto word=[&](unsigned off){
            return a.AFInfoData_order==0x4d4d ? 256*p[off]+p[off+1] : p[off]+256*p[off+1];
        };
        if(maker==LIBRAW_CAMERAMAKER_Canon && (a.AFInfoData_tag==38 || a.AFInfoData_tag==60)){
            int n=word(4),valid=word(6);
            float w=word(12),h=word(14);
            if(!n||!valid||valid>n||!w||!h||word(0)!=int(len)||16u+n*8+2*((n+15)/16)>len)continue;
            for(int i=0;i<valid;i++){
                if(!(word(16+8*n+2*(i/16))&(1<<(i%16))))continue;
                float x=short(word(16+4*n+2*i)),y=short(word(16+6*n+2*i));
                add(.5f+x/w,.5f-y/h,word(16+2*i)/w,word(16+2*n+2*i)/h,true);
            }
        }else if(maker==LIBRAW_CAMERAMAKER_Nikon && a.AFInfoData_tag==0xb7){
            // LibRaw removes the first four version bytes.
            unsigned v=a.AFInfoData_version;
            unsigned off=(v>=400&&v<=402)?58:v==300?38:v==101?66:v==100?12:0;
            if(!off||off+12>len)continue;
            if(v>=300 && p[3]!=1){
                // Z8/9 auto-area bit mask. Approximate zone centers, not pixels.
                if(v==400 && (p[1]==197||p[1]==207) && m.nikon.HighSpeedCropFormat==11){
                    for(int i=0;i<405;i++)if(p[6+i/8]&(1<<(i%8)))
                        add((i%27+.5f)/27,(i/27+.5f)/15,1.f/27,1.f/15);
                }
                continue;
            }
            float w=word(off),h=word(off+2),x=word(off+4),y=word(off+6);
            if(w<1||h<1||(!x&&!y))continue;
            auto crop=m.nikon.SensorHighSpeedCrop;
            if(v>=400 && crop.cwidth && crop.cheight && (crop.cleft||crop.ctop) &&
               w>s.width*1.1f && h>s.height*1.1f){
                x+=(crop.cwidth-w)*.5f-crop.cleft;
                y+=(crop.cheight-h)*.5f-crop.ctop;
                w=s.width; h=s.height;
            }
            add(x/w,y/h,word(off+8)/w,word(off+10)/h,v>=400 && len>70 && p[70]==1);
        }
    }
    if(boxes.size()>1){
        float x=0,y=0;
        for(auto& f:boxes){x+=f.x;y+=f.y;}
        x/=boxes.size();y/=boxes.size();
        auto dist=[&](auto& f){return (f.x-x)*(f.x-x)+(f.y-y)*(f.y-y);};
        std::iter_swap(boxes.begin(),std::min_element(boxes.begin(),boxes.end(),
            [&](auto& a,auto& b){return dist(a)<dist(b);}));
    }
}
