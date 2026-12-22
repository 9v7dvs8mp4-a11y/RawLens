#pragma once
#include "libraw/libraw.h"
#include <cmath>
#include <algorithm>

// Three-channel DNG ColorMatrix profiles. All computations stay local until
// both anchors, the neutral and the interpolated transform pass validation.
namespace profile {
struct M { double v[3][3]{}; };
inline M mul(const M&a,const M&b){
    M r{};
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) for(int k=0;k<3;k++)
        r.v[i][j]+=a.v[i][k]*b.v[k][j];
    return r;
}
inline bool inverse(const M&a,M&r){
    for(int i=0;i<3;i++) for(int j=0;j<3;j++){
        int x=(i+1)%3,y=(i+2)%3,u=(j+1)%3,v=(j+2)%3;
        r.v[j][i]=a.v[x][u]*a.v[y][v]-a.v[x][v]*a.v[y][u];
    }
    double d=0;
    for(int i=0;i<3;i++)d+=a.v[0][i]*r.v[i][0];
    if(!std::isfinite(d)||std::abs(d)<1e-7)return false;
    for(auto &row:r.v)for(double&x:row)x/=d;
    return true;
}
inline int kelvin(int id){
    switch(id){
    case 17:case 3:return 2856;
    case 18:return 4874;
    case 19:return 6774;
    case 20:return 5503;
    case 21:return 6504;
    case 22:return 7504;
    case 23:return 5003;
    default:return 0;
    }
}
inline bool dual(LibRaw&raw, const libraw_dng_color_t* ext=nullptr, double *weight=nullptr){
    auto &data=raw.imgdata;
    if((!ext&&!data.idata.dng_version)||data.idata.colors!=3)return false;
    auto &c=data.color;
    auto *d=ext?ext:c.dng_color;
    int k0=kelvin(d[0].illuminant), k1=kelvin(d[1].illuminant);
    if(!k0||!k1||k0==k1)return false;
    M neutral{},cal[2]{},cm[2]{},ab{};
    for(int i=0;i<3;i++){
        double n=ext ? c.cam_mul[1]/double(c.cam_mul[i]) : c.dng_levels.asshotneutral[i];
        if(!(n>0&&n<16))return false;
        neutral.v[i][i]=n;
        double b=ext?1.:c.dng_levels.analogbalance[i];
        ab.v[i][i]=b>0?b:1;
        for(int l=0;l<2;l++) for(int j=0;j<3;j++){
            cm[l].v[i][j]=d[l].colormatrix[i][j];
            cal[l].v[i][j]=d[l].calibration[0][0]>0?d[l].calibration[i][j]:double(i==j);
        }
    }
    M inv{};
    if(!inverse(cm[0],inv)||!inverse(cm[1],inv))return false;
    auto mix=[](M a,const M&b,double t){
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)a.v[i][j]+=t*(b.v[i][j]-a.v[i][j]);
        return a;
    };
    double t=0.5;
    M xyz{};
    for(int iter=0;iter<10;iter++){
        M cam=mul(ab,mul(mix(cal[0],cal[1],t),mix(cm[0],cm[1],t)));
        if(!inverse(cam,inv))return false;
        xyz=mul(inv,neutral);
        double w[3]{};
        for(int i=0;i<3;i++){
            for(double a:xyz.v[i])w[i]+=a;
            if(!(w[i]>0))return false;
        }
        double sum=w[0]+w[1]+w[2], x=w[0]/sum,y=w[1]/sum;
        if(std::abs(.1858-y)<1e-6)return false;
        double n=(x-.332)/(.1858-y);
        double temp=((449*n+3525)*n+6823.3)*n+5520.33;
        if(!(temp>=1800&&temp<=25000))return false;
        double next=std::clamp((1/temp-1./k0)/(1./k1-1./k0),0.,1.);
        if(std::abs(next-t)<.0001)break;
        if(iter==9)return false;
        t=next;
    }
    M brad={{{.8951,.2664,-.1614},{-.7502,1.7135,.0367},{.0389,-.0685,1.0296}}};
    M rgb={{{3.2404542,-1.5371385,-.4985314},{-.969266,1.8760108,.041556},{.0556434,-.2040259,1.0572252}}};
    M cone=mul(brad,xyz);
    double white[]={.95047,1.,1.08883};
    for(int i=0;i<3;i++){
        double src=0,dst=0;
        for(int j=0;j<3;j++){src+=cone.v[i][j];dst+=brad.v[i][j]*white[j];}
        if(!(src>1e-6))return false;
        for(auto &v:cone.v[i])v*=dst/src;
    }
    if(!inverse(brad,inv))return false;
    M result=mul(rgb,mul(inv,cone));
    if(ext){
        // Forward matrices expect balanced camera values and produce D50 XYZ.
        M forward[2]{};
        for(int l=0;l<2;l++)for(int i=0;i<3;i++)for(int j=0;j<3;j++)
            forward[l].v[i][j]=ext[l].forwardmatrix[i][j];
        M f=mix(forward[0],forward[1],t);
        if(!inverse(f,inv))return false;
        M d50ToRgb={{{3.1338561,-1.6168667,-.4906146},{-.9787684,1.9161415,.033454},{.0719453,-.2289914,1.4052427}}};
        result=mul(d50ToRgb,f);
        for(auto &row:result.v){
            double sum=row[0]+row[1]+row[2];
            if(!(sum>.85&&sum<1.15))return false;
            for(double &v:row)v/=sum;
        }
        if(weight)*weight=t;
    }
    for(auto &row:result.v)for(double v:row)if(!std::isfinite(v)||std::abs(v)>6)return false;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)c.rgb_cam[i][j]=float(result.v[i][j]);
    raw.get_internal_data_pointer()->internal_output_params.raw_color=0;
    return true;
}
}
