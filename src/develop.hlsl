// RawLens DirectCompute. All resources use D3D feature level 11.0 formats.
// No wave intrinsics, vendor extensions, typed UAV loads or doubles.
cbuffer Frame : register(b0) {
    uint w,h,flip,tone;
    uint4 black;
    float4 wb;
    float4 r0,r1,r2;
    uint nh,ns,sharp,xt;
    uint4 phases[9];
    float white,clipValue; uint fixedWhite;float floorG;
    uint2 cropOrigin;uint2 reserved;
};
Texture2D<uint> sensor:register(t0);
Texture2D<float4> plane:register(t1);
Buffer<float> curve:register(t2);
Buffer<uint> encode:register(t3);
Buffer<float> profileMap:register(t4);
RWTexture2D<float4> target:register(u0);
RWBuffer<uint> hist:register(u1);
groupshared uint localHist[1024];
groupshared uint peak;

uint chan(int2 p){
    uint k=xt ? (uint(p.y)%6u)*6u+uint(p.x)%6u : (p.y&1)*2+(p.x&1);
    return phases[k/4][k%4];
}
uint signalAt(int2 p){
    return max(0,int(sensor[p+int2(cropOrigin)])-int(black[chan(p)]));
}
[numthreads(16,16,1)]
void Maximum(uint3 id:SV_DispatchThreadID,uint tid:SV_GroupIndex){
    if(!tid)peak=0;
    GroupMemoryBarrierWithGroupSync();
    if(id.x<w && id.y<h)InterlockedMax(peak,signalAt(id.xy));
    GroupMemoryBarrierWithGroupSync();
    if(!tid)InterlockedMax(hist[1023],peak);
}
float cfa(int2 p,float norm){
    // Reflect across an edge sample to preserve Bayer phase.
    p=abs(p);
    p=min(p,2*int2(w-1,h-1)-p);
    return saturate(signalAt(p)*wb[chan(p)]*norm);
}
[numthreads(16,16,1)]
void Green(uint3 id:SV_DispatchThreadID){
    if(id.x>=w||id.y>=h)return;
    int2 p=id.xy;
    float m=hist[1023];
    float norm=1/(fixedWhite==0 && m>white*.75 && m<white?m:white);
    float v=cfa(p,norm),g=v;
    if((chan(p)&1)==0){
        if(xt){
            float value=0,weight=0;
            [loop] for(int axis=0;axis<4;++axis){
                int2 dir=int2(axis==1?0:1,axis==0?0:axis==3?-1:1);
                float2 pair=0,dist=0;
                [unroll] for(int side=0;side<2;side++){
                    [loop] for(int n=1;n<=3;n++){
                        int2 q=p+dir*(side?1:-1)*n;
                        if(any(q<0)||any(q>=int2(w,h)))break;
                        if(chan(q)==1){pair[side]=cfa(q,norm);dist[side]=n;break;}
                    }
                }
                float span=dist.x+dist.y;
                if(span>0){
                    bool both=dist.x*dist.y>0;
                    float est=both?dot(pair,dist.yx)/span:pair.x+pair.y;
                    float wt=1/(span*(both?span*span*(.001465+abs(pair.x-pair.y)):.125));
                    if(both)est+=.8*(v-est)*saturate(1-abs(v-est)/(.001465+.055*est+.5*abs(pair.x-pair.y)));
                    value+=est*wt;weight+=wt;
                }
            }
            if(weight>0)g=value/weight;
        }else{
            // Hamilton-Adams green reconstruction with a continuous direction weight.
            int2 x=int2(1,0),y=int2(0,1);
            float l=cfa(p-x,norm),r=cfa(p+x,norm),u=cfa(p-y,norm),d=cfa(p+y,norm);
            float dx=2*v-cfa(p-2*x,norm)-cfa(p+2*x,norm);
            float dy=2*v-cfa(p-2*y,norm)-cfa(p+2*y,norm);
            float ex=abs(l-r)+abs(dx)+.0005,ey=abs(u-d)+abs(dy)+.0005;
            float gx=clamp(.5*(l+r)+.25*dx,min(l,r),max(l,r));
            float gy=clamp(.5*(u+d)+.25*dy,min(u,d),max(u,d));
            g=lerp(gx,gy,ex*ex/(ex*ex+ey*ey));
            float ax=ex-.0005,ay=ey-.0005;
            float activity=min(ax,ay);
            float gate=.000733+.65*floorG+.11*(l+r+u+d);
            [branch]if(activity>gate && all(p>=2) && all(p<int2(w,h)-2)){
                float ps=12*v-2*(dx+dy);
                float gs=2*(l+r+u+d);
                [unroll]for(int i=-1;i<=1;i+=2){
                    [unroll]for(int j=-1;j<=1;j+=2){
                        ps+=cfa(p+2*i*x+2*j*y,norm);
                        gs+=cfa(p+i*x+2*j*y,norm)+cfa(p+2*i*x+j*y,norm);
                    }
                }
                float k=saturate((activity-gate)/gate)*saturate(3*(min(gs,ps)/max(.00001,max(gs,ps))-.42));
                g=lerp(g,saturate(v*(gs+.000488)/(ps+.000488)),k);
            }
        }
    }
    target[p]=float4(v,g,0,1);
}
float3 hsv(float3 a){
    float v=max(a.r,max(a.g,a.b)),diff=v-min(a.r,min(a.g,a.b));
    if(diff<1e-8)return float3(0,0,v);
    float hue=(v==a.r?(a.g-a.b)/diff:v==a.g?2+(a.b-a.r)/diff:4+(a.r-a.g)/diff);
    return float3(frac(hue/6),diff/v,v);
}
float3 rgb(float3 c){
    return c.z*lerp(1.0,saturate(abs(frac(c.x+float3(0,2./3.,1./3.))*6-3)-1),c.y);
}
float3 mapRow(uint i,float f){
    return lerp(float3(profileMap[i],profileMap[i+1],profileMap[i+2]),
                float3(profileMap[i+3],profileMap[i+4],profileMap[i+5]),f);
}
float3 dcp(float3 c){
    float3 a=hsv(max(0,mul(float3x3(.83518868,.04882602,.11598230,.05401351,.92892942,.01705908,-.00234574,.03631857,.96602617),c)));
    if(a.y<1e-5)return c;
    float x=a.x*nh,y=a.y*(ns-1);
    uint i=(uint)x%nh,j=min((uint)y,ns-2);
    float3 adj=lerp(mapRow(3*(i*ns+j),y-j),mapRow(3*(((i+1)%nh)*ns+j),y-j),frac(x));
    a=rgb(float3(frac(a.x+adj.x/360),saturate(a.y*adj.y),max(0,a.z*adj.z)));
    return mul(float3x3(1.20065165,-.05751195,-.14313612,-.06991487,1.08060077,-.01068829,.00554397,-.04076575,1.03522291),a);
}
// Bayer reconstruction in normalized FP32. Four-pixel halo includes
// the complete support of the three shifted seven-tap RCD responses.
// reserved.y is the first output row. Overlap by 16 rows on each
// side so the cross/diagonal/green stencils never see an interior seam.
uint originY(){ return reserved.y>16 ? reserved.y-16 : 0; }
groupshared float tile[576];
float sq(float a){return a*a;}
float energy(int i,int d){
    float z=tile[i-3*d]+tile[i+3*d]-3*(tile[i-2*d]+tile[i+2*d])-tile[i-d]-tile[i+d]+6*tile[i];
    return z*z;
}
float band(int i,int d){
    return max(1e-10,energy(i-d,d)+energy(i,d)+energy(i+d,d));
}
float dist(float a,float b){return max(a,b)/max(1e-14,min(a,b));}
float cost(int i,int d){
    float v=tile[i],a=tile[i-d],b=tile[i+d],l=tile[i-2*d],r=tile[i+2*d];
    float k=dist(a/(l+v),b/(r+v))*dist(v*v,l*r);
    return 8*log2(k)+log2(dist(tile[i-3*d]*tile[i+3*d],a*b));
}
void writeDirection(uint3 id,uint tid,bool rcd){
    int i=100+(tid/16)*24+(tid%16);
    float hv,pq=0,lp=0;
    if(rcd){
        float a=band(i,24),b=band(i,1);
        hv=a/(a+b);
        a=band(i,25); b=band(i,23); pq=a/(a+b);
        lp=.25*tile[i]+.125*(tile[i-1]+tile[i+1]+tile[i-24]+tile[i+24])
           +.0625*(tile[i-25]+tile[i+25]+tile[i-23]+tile[i+23]);
    }else{
        float diff=cost(i,24)-cost(i,1);
        hv=diff>0?1:0;
        pq=abs(diff)>8?1:0;
    }
    target[id.xy]=float4(tile[i],lp,hv,pq);
}
[numthreads(16,16,1)]
void Direction(uint3 id:SV_DispatchThreadID,uint tid:SV_GroupIndex,uint3 group:SV_GroupID){
    float m=hist[1023],norm=1/(fixedWhite==0 && m>white*.75 && m<white?m:white);
    bool rcd=reserved.x==13;
    for(uint j=tid;j<576;j+=256){
#ifdef MATCH_CUDA
        int2 q=int2(group.xy)*16+int2(j%24,j/24)-4;
        q.y+=int(originY());
        float v=cfa(q,norm);
        tile[j]=rcd?v:max(v,.5/65535);
#else
        int2 q=int2(group.xy)*16+int2(j%24,j/24)-4;
        q.y+=int(originY());
        tile[j]=cfa(q,norm)+(rcd?0:1./65535);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if(id.x>=w||id.y>=h)return;
    writeDirection(id,tid,rcd);
}
#ifdef MATCH_CUDA
// Reuse the CUDA same-colour estimate in the initial Bayer tile. An extra
// two samples per edge cover the same-phase neighbours. No new global pass.
groupshared float signalTile[784];
float highSample(int k,int2 p){
    float v=signalTile[k];
    if(any(p<2)||any(p>=int2(w,h)-2)||v>=65000)return v;
    uint c=chan(p);
    float sigma=r1.w*(c&1?1:clamp(wb[c]/wb.y,.5,2.5));
    float peakNear=max(max(signalTile[k-1],signalTile[k+1]),max(signalTile[k-28],signalTile[k+28]));
    peakNear=max(peakNear,max(max(signalTile[k-27],signalTile[k+27]),max(signalTile[k-29],signalTile[k+29])));
    float4 side=float4(signalTile[k-2],signalTile[k+2],signalTile[k-56],signalTile[k+56]);
    float lo=min(v,min(min(side.x,side.y),min(side.z,side.w)));
    float hi=max(v,max(max(side.x,side.y),max(side.z,side.w)));
    if(max(hi,peakNear)>=65000)return v;
    float inv=.5/(sigma*sigma);
    float4 d=side-v,weights=exp(-d*d*inv);
    float mean=(v+dot(weights,side))/(1+dot(weights,1.0));
    float extra=max(0,hi-lo-3.2*sigma);
    return floor(.5+lerp(v,mean,.8*exp(-extra*extra*inv)));
}
[numthreads(16,16,1)]
void DirectionIso(uint3 id:SV_DispatchThreadID,uint tid:SV_GroupIndex,uint3 group:SV_GroupID){
    float m=hist[1023],norm=1/(fixedWhite==0 && m>white*.75 && m<white?m:white);
    int2 start=int2(group.xy)*16+int2(0,originY());
    for(uint u=tid;u<784;u+=256){
        int2 q=start+int2(u%28,u/28)-6;
        signalTile[u]=floor(cfa(q,norm)*65535);
    }
    GroupMemoryBarrierWithGroupSync();
    for(uint j=tid;j<576;j+=256){
        int2 t=int2(j%24,j/24);
        float v=highSample(58+t.y*28+t.x,start+t-4);
        tile[j]=max(v,.5)/65535;
    }
    GroupMemoryBarrierWithGroupSync();
    if(id.x>=w||id.y>=h)return;
    writeDirection(id,tid,reserved.x==13);
}
#endif
float4 at(int2 p){
    p=abs(p);
    return plane[min(p,2*int2(w-1,h-originY()-1)-p)];
}
static const int2 X=int2(1,0),Y=int2(0,1),D=int2(1,1),E=int2(-1,1);
float prefer(float a,float b){return abs(b-.5)>abs(a-.5)?b:a;}
float2 axes(int2 p){
    float2 a=at(p).zw,b=.25*(at(p-D)+at(p+D)+at(p-E)+at(p+E)).zw;
    return float2(prefer(a.x,b.x),prefer(a.y,b.y));
}
float ratio(int2 p,int2 d){
    float2 v=at(p).xy,l=at(p-2*d).xy,r=at(p+2*d).xy;
    float x=at(p-d).x,y=at(p+d).x,k=.00001+abs(x-y);
    float a=k+abs(v.x-l.x)+abs(x-at(p-3*d).x)+abs(l.x-at(p-4*d).x);
    float b=k+abs(v.x-r.x)+abs(y-at(p+3*d).x)+abs(r.x-at(p+4*d).x);
    float lo=x*(1+(v.y-l.y)/(1e-5+v.y+l.y));
    float hi=y*(1+(v.y-r.y)/(1e-5+v.y+r.y));
    return (b*lo+a*hi)/(a+b);
}
float limitRatio(float v,float x,float y){
    float lo=min(x,y)/1.2,hi=max(x,y)*1.2;
    float s=.6*lo,t=.4*hi;
    if(v<lo)return lo+s-sqrt(s*(lo-v+s));
    if(v>hi)return hi-t+sqrt(t*(v-hi+t));
    return v;
}
float pairSum(int2 p,int2 d){return at(p-d).x+at(p+d).x;}
float detail(int2 p,float v,float g,bool rcd){
    float a=pairSum(p,2*X),b=pairSum(p,2*Y),x=pairSum(p,X),y=pairSum(p,Y);
    float ex=abs(2*v-a)+abs(at(p-X).x-at(p+X).x);
    float ey=abs(2*v-b)+abs(at(p-Y).x-at(p+Y).x);
    float gate=rcd?64./65535+.077*(x+y):48./65535+.65*floorG+.11*(x+y);
    float mn=min(ex,ey),mx=max(ex,ey),eps=32./65535;
    if(mn>gate){
        float raw=4*v+2*(a+b)+pairSum(p,2*D)+pairSum(p,2*E);
        float green=2*(x+y)+pairSum(p,D+Y)+pairSum(p,E+Y)+pairSum(p,D+X)+pairSum(p,E-X);
        float k=saturate((mn-gate)/(gate+(rcd?0:1./65535)));
        k*=saturate(3*(min(raw,green)/(1./65535+max(raw,green))-(rcd?.48:.42)));
        g=lerp(g,v*(green+eps)/(raw+eps),k);
    }
    else if(rcd)g=lerp(g,.5*(ex<ey?x:y),saturate(1-8*(mn+eps)/(mx+eps)));
    else {
        float ref=sq(.32*floorG);
        g=lerp(g,.25*(x+y),ref/max(1e-15,ref+mx*mx));
    }
    return g;
}
#ifdef MATCH_CUDA
// DHT checkerboard correction. Only one parity is written in each
// pass, and it reads exclusively from the other parity. Three halo sites
// cover both checkerboard steps and the final isolated-direction check.
groupshared uint votes[484];
void refineDht(uint tid,uint2 group){
    for(uint k=tid;k<484;k+=256){
        int2 p=int2(group*16)+int2(k%22,k/22)-3;
        float2 dir=at(p).zw;
        votes[k]=uint(dir.x)+2*uint(dir.y);
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint parity=0;parity<2;++parity){
        if(tid<200){
            uint y=1+tid/10,x=1+2*(tid%10)+((y^1^parity)&1);
            uint k=22*y+x,v=votes[k];
            uint h=(votes[k-1]&1)+(votes[k+1]&1);
            uint a=(votes[k-22]&1)+(votes[k+22]&1);
            if(v==0&&a==2&&h>0)votes[k]=1;
            if(v==1&&h==0&&a<2)votes[k]=0;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
[numthreads(16,16,1)]
void BayerGreen(uint3 id:SV_DispatchThreadID,uint tid:SV_GroupIndex,uint3 group:SV_GroupID){
    bool rcd=reserved.x==13;
    if(!rcd)refineDht(tid,group.xy);
    if(id.x>=w||id.y>=h)return;
    int2 p=id.xy;
    float4 t=at(p);
    float2 dir=t.zw;
    if(rcd)dir=axes(p);
    else if(t.w==0){
        uint k=69+(tid/16)*22+tid%16;
        uint count=(votes[k-1]&1)+(votes[k+1]&1)+(votes[k-22]&1)+(votes[k+22]&1);
        dir.x=count==0?0:count==4?1:(votes[k]&1);
    }
#else
[numthreads(16,16,1)]
void BayerGreen(uint3 id:SV_DispatchThreadID){
    if(id.x>=w||id.y>=h)return;
    int2 p=id.xy;
    float4 t=at(p);
    bool rcd=reserved.x==13;
    float2 dir=t.zw;
    if(rcd)dir=axes(p);
    else if(t.w==0){
        float vote=(at(p-X)+at(p+X)+at(p-Y)+at(p+Y)).z;
        if(vote==0||vote==4)dir.x=vote*.25;
    }
#endif
    float v=t.x,g=v;
    if(!(chan(p)&1)){
        if(rcd)g=lerp(ratio(p,Y),ratio(p,X),dir.x);
        else{
            int2 d=dir.x>0?X:Y;
            float a=at(p-2*d).x,b=at(p+2*d).x,x=at(p-d).x,y=at(p+d).x;
            float l=sq(1/dist(v,a)),r=sq(1/dist(v,b));
            g=limitRatio(2*v*(l*x/(v+a)+r*y/(v+b))/(l+r),x,y);
        }
        g=detail(p,v,g,rcd);
    }
    target[p]=float4(v,g,dir);
}
float delta(int2 p,int2 d,int c){
    float4 a=at(p-d),b=at(p+d);
    float g=at(p).y,k=.00001+abs(b[c]-a[c]);
    float l=k+abs(a[c]-at(p-3*d)[c])+abs(g-at(p-2*d).y);
    float r=k+abs(b[c]-at(p+3*d)[c])+abs(g-at(p+2*d).y);
    return (r*(a[c]-a.y)+l*(b[c]-b.y))/(l+r);
}
#ifdef MATCH_CUDA
float dhtColor(int2 p,int2 d,int2 u,int component,bool axial=false){
    float4 a=at(p-d),b=at(p+d);
    float v=at(p).y,x=a[component],y=b[component],l=1/dist(v,a.y),r=1/dist(v,b.y);
    // Diagonal uses cubed weights. At green sites CUDA uses squared
    // weights and the measured Bayer axis for chroma and line checks.
    if(!axial){l*=l*l;r*=r*r;}
    else {l*=l;r*=r;}
    float val=limitRatio(v*(l*x/a.y+r*y/b.y)/max(1e-20,l+r),x,y);
    if(axial){
        u=chan(p^X)==uint(component)?X:Y;
        a=at(p-u);b=at(p+u);
        x=a[component];y=b[component];
    }
    if(floorG>0){
        float4 e=at(p-u),f=at(p+u);
        float avg=.25*(a.y+b.y+e.y+f.y);
        float span=max(max(a.y,b.y),max(e.y,f.y))-min(min(a.y,b.y),min(e.y,f.y));
        float ref=sq(.75*floorG*(1+7.8642*v));
        val=lerp(val,v+.25*(x+y+e[component]+f[component])-avg,ref/(ref+sq(max(span,2*abs(v-avg)))));
    }
    float hi=max(a.y,b.y),lo=min(a.y,b.y),contrast=max(v-hi,lo-v);
    if(lo>=128./65535&&max(max(hi,v),max(x,y))<=62000./65535&&contrast>.1*hi){
        float err=abs(x/a.y-y/b.y)+.14*abs(x/a.y+y/b.y-2);
        val=lerp(val,v*(x+y)/(a.y+b.y),saturate(1.15-5*err)*saturate((contrast/hi-.1)*4));
    }
    return val;
}
#else
float dhtColor(int2 p,int2 d,int2 u,int c){
    float4 a=at(p-d),b=at(p+d);
    float v=at(p).y,x=a[c],y=b[c],l=1/dist(v,a.y),r=1/dist(v,b.y);
    l*=l*l;r*=r*r;
    float val=limitRatio(v*(l*x/a.y+r*y/b.y)/max(1e-20,l+r),x,y);
    if(floorG>0){
        float4 e=at(p-u),f=at(p+u);
        float avg=.25*(a.y+b.y+e.y+f.y);
        float span=max(max(a.y,b.y),max(e.y,f.y))-min(min(a.y,b.y),min(e.y,f.y));
        float ref=sq(.75*floorG*(1+7.8642*v));
        val=lerp(val,v+.25*(x+y+e[c]+f[c])-avg,ref/(ref+sq(max(span,2*abs(v-avg)))));
    }
    float hi=max(a.y,b.y),lo=min(a.y,b.y),contrast=max(v-hi,lo-v);
    if(lo>=128./65535&&max(max(hi,v),max(x,y))<=62000./65535&&contrast>.1*hi){
        float err=abs(x/a.y-y/b.y)+.14*abs(x/a.y+y/b.y-2);
        val=lerp(val,v*(x+y)/(a.y+b.y),saturate(1.15-5*err)*saturate((contrast/hi-.1)*4));
    }
    return val;
}
#endif
float diagCost(int2 p,int2 d){
    float2 a=at(p-d).xy,b=at(p+d).xy;
    return dist(a.y/a.x,b.y/b.x)*dist(a.y*b.y,sq(at(p).y));
}
[numthreads(16,16,1)]
void Diagonal(uint3 id:SV_DispatchThreadID){
    if(id.x>=w||id.y>=h)return;
    int2 p=id.xy;
    float4 t=at(p);
    uint c=chan(p);
    float other=0;
    if(!(c&1)){
        if(reserved.x==13)other=t.y+lerp(delta(p,D,0),delta(p,E,0),t.w);
        else{
            bool useD=diagCost(p,D)<=diagCost(p,E);
            other=dhtColor(p,useD?D:E,useD?E:D,0);
        }
    }
    target[p]=float4(c==0?t.x:other,t.y,c==2?t.x:other,t.z);
}
float3 bayerRgb(int2 p){
    float4 t=at(p);
    if(chan(p)&1){
        if(reserved.x==13){
            t.x=t.y+lerp(delta(p,Y,0),delta(p,X,0),t.w);
            t.z=t.y+lerp(delta(p,Y,2),delta(p,X,2),t.w);
        }else{
            int2 d=t.w>0?X:Y,u=t.w>0?Y:X;
#ifdef MATCH_CUDA
            t.x=dhtColor(p,d,u,0,true);t.z=dhtColor(p,d,u,2,true);
#else
            t.x=dhtColor(p,d,u,0);t.z=dhtColor(p,d,u,2);
#endif
        }
    }
#ifdef MATCH_CUDA
    return saturate(t.xyz);
#else
    return saturate(t.xyz-(reserved.x==13?0:1./65535));
#endif
}
void emitPixel(uint3 id,float3 c){
    int2 p=id.xy;
    if(max(c.x,max(c.y,c.z))>clipValue){
        float3 cc=min(c,clipValue);
        float avg=dot(c,1./3.);
        float3 d=c-avg,dc=cc-dot(cc,1./3.);
        c=avg+d*sqrt(dot(dc,dc)/max(1e-12,dot(d,d)));
    }
    c=float3(dot(c,r0.xyz),dot(c,r1.xyz),dot(c,r2.xyz));
    if(nh>0)c=dcp(c);
    target[p]=float4(c,1);
    if(tone && ((id.x|id.y)&3)==0){

        InterlockedAdd(hist[(uint)round(saturate(dot(c,float3(.2627,.678,.0593)))*65535)>>8],1);
    }
}
[numthreads(16,16,1)]
void Develop(uint3 id:SV_DispatchThreadID){
    if(id.x>=w||id.y>=h)return;
    int2 p=id.xy;
    float2 vg=plane[p].rg;
    float2 sum=0,weights=0;
    uint own=chan(p);
    int radius=xt?2:1;
    [loop]for(int y=-radius;y<=radius;y++)[loop]for(int x=-radius;x<=radius;x++){
        int2 q=p+int2(x,y);
        if(any(q<0)||any(q>=int2(w,h)))continue;
        uint color=chan(q);
        if(color==own||(color&1))continue;
        float2 t=plane[q].rg;
        float range=xt?.002441:max(.002441,floorG*(1+52.43*vg.y));
        float a=1/((x*x+y*y)*(range+abs(t.y-vg.y)));
        float2 wt=color==0?float2(a,0):float2(0,a);
        sum+=wt*(t.x-t.y);weights+=wt;
    }
    float2 rb=vg.y+sum/max(weights,1e-6);
    float3 c=saturate(float3(own==0?vg.x:rb.x,vg.y,own==2?vg.x:rb.y));
    emitPixel(id,c);
}
[numthreads(16,16,1)]
void BayerDevelop(uint3 id:SV_DispatchThreadID){
    if(id.x>=w||id.y>=h)return;
    id.y+=reserved.y;
    if(id.y<h)emitPixel(id,bayerRgb(int2(id.x,id.y-originY())));
}
float3 agx(float3 c){
    float3 a=mul(float3x3(.85662715,.09512124,.04825161,.13731897,.76124199,.10143904,.11189821,.07679942,.81130237),c);
    float mn=min(a.x,min(a.y,a.z));
    if(mn<0){
        float l=max(0,dot(c,float3(.2627,.678,.0593)));
        a=l+(a-l)*(l/(l-mn));
    }
    uint3 i=(uint3)round(saturate(a)*65535+clamp(a-1,0,4)*1024);
    float3 formed=hsv(float3(curve[i.x],curve[i.y],curve[i.z]));
    formed.x=hsv(a).x;
    formed.y+=1.55*formed.z*(1-formed.z)*formed.y*(1-formed.y);
    a=mul(float3x3(1.12710058,-.11060664,-.01649394,-.14132976,1.15782370,-.01649394,-.14132976,-.11060664,1.25193641),rgb(formed));
    a=mul(float3x3(1.66047916,-.58765041,-.07283903,-.12454959,1.13291777,-.00834818,-.01815063,-.10058048,1.11856325),a);
    float lo=min(a.r,min(a.g,a.b)),hi=max(a.r,max(a.g,a.b));
    float l=saturate(dot(a,float3(.2126,.7152,.0722))),k=1;
    if(lo<.35*l){
        float e=.35*l-lo;
        k=(.65*l+.35*l*e/(.35*l+e))/(l-lo);
    }
    if(hi>1)k=min(k,(1-l)/(hi-l));
    return saturate(l+k*(a-l));
}
// Match the CUDA display quantizer using two uints on shader model 5.
// The high half of the product fits in four 16-bit partial products.
uint2 product64(uint a,uint2 b){
    uint lo=a&65535u,hi=a>>16,l=b.x&65535u,h=b.x>>16;
    uint m=hi*l+((lo*l)>>16);
    uint carry=((m&65535u)+lo*h)>>16;
    return uint2(a*b.x,a*b.y+hi*h+(m>>16)+carry);
}
int3 quantizer(uint2 p){
    uint2 x=product64(p.x,uint2(0x7f4a7c15u,0x9e3779b9u));
    uint2 y=product64(p.y,uint2(0x27d4eb4fu,0xc2b2ae3du));
    uint2 t=x+y;
    t.y+=uint(t.x<x.x);
    t^=uint2((t.x>>29)|(t.y<<3),t.y>>29);
    uint2 v=product64(t.x,uint2(0x1ce4e5b9u,0xbf58476du));
    v.y+=t.y*0x1ce4e5b9u;
    v.x^=v.y;
    uint3 a=uint3(v.x,v.x>>12,(v.x>>24)|(v.y<<8));
    return (int3(a&63u)-int3((a>>6)&63u))>>1;
}
[numthreads(16,16,1)]
void Display(uint3 id:SV_DispatchThreadID){
    uint2 p=(flip&4)?id.yx:id.xy;
    if(p.x>=w||p.y>=h)return;
    if(flip&1)p.x=w-1-p.x;
    if(flip&2)p.y=h-1-p.y;
    float3 c=plane[p].rgb;
    if(tone)c=agx(c);
    uint3 i=(uint3)round(saturate(c)*65535);
    uint3 e=uint3(encode[i.x],encode[i.y],encode[i.z]);
#ifdef MATCH_CUDA
    if(!xt && (reserved.x==11||reserved.x==13)){
        int3 q=(int3(e)+quantizer(id.xy))>>6;
        target[id.xy]=float4(clamp(q,0,255)/255.,1);
        return;
    }
#endif
    uint t=id.x*0x9e3779b9u+id.y*0x85ebca6bu;
    t=(t^(t>>16))*0x7feb352du;t=(t^(t>>15))*0x846ca68bu;t^=t>>16;
    uint3 a=uint3(t,t>>10,t>>20);
    float3 noise=(float3(a&31)-float3((a>>5)&31))/64.;
    target[id.xy]=float4(floor(e/64.+noise)/255.,1);
}
int luma(int2 p){
    int3 c=(int3)round(plane[p].rgb*255);
    return (77*c.r+150*c.g+29*c.b)>>8;
}
[numthreads(16,16,1)]
void Finish(uint3 id:SV_DispatchThreadID,uint tid:SV_GroupIndex){
    [unroll]for(uint j=tid;j<1024;j+=256)localHist[j]=0;
    GroupMemoryBarrierWithGroupSync();
    int2 p=id.xy,size=(flip&4)?int2(h,w):int2(w,h);
    if(all(p<size)){
        int3 c=(int3)round(plane[p].rgb*255);
        int amt=sharp&255,th=sharp>>8;
        if(amt && all(p>0) && all(p<size-1)){
            int2 x=int2(1,0),y=int2(0,1);
            int hp=4*luma(p)-luma(p-x)-luma(p+x)-luma(p-y)-luma(p+y);
            th=max(3,th-abs(luma(p-x)-luma(p+x))-abs(luma(p-y)-luma(p+y)));
            hp=hp>th?hp-th:hp< -th?hp+th:0;
            c=clamp(c+(hp*amt+(hp>0?200:-200))/400,0,255);
        }
        target[p]=float4(c/255.,1);
        InterlockedAdd(localHist[c.r],1);
        InterlockedAdd(localHist[256+c.g],1);
        InterlockedAdd(localHist[512+c.b],1);
        InterlockedAdd(localHist[768+((77*c.r+150*c.g+29*c.b)>>8)],1);
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint k=tid;k<1024;k+=256)if(localHist[k])InterlockedAdd(hist[k],localHist[k]);
}

// ISO >= 800 Bayer: port of CUDA chroma_down, h, v and up.
// The two temporary planes are reused after demosaic, before display.
// Y and chroma are encoded as normalized Q8.8 just as in the CUDA path.
Texture2D<float4> chromaPlane:register(t5);
float3 q88(float3 v){return saturate(floor(v*256+.5)/65535);}
[numthreads(16,16,1)]
void ChromaDown(uint3 id:SV_DispatchThreadID){
    uint2 p=id.xy*2;
    if(p.x>=w||p.y>=h)return;
    int2 a=p,b=min(p+1,uint2(w-1,h-1));
    float3 avg=(plane[a].xyz+plane[int2(b.x,a.y)].xyz+
                plane[int2(a.x,b.y)].xyz+plane[b].xyz)*.25;
    float3 c=255*sqrt(max(0,avg));
    float3 ycc=float3(dot(c,float3(.299,.587,.114)),
        128+dot(c,float3(-.168736,-.331264,.5)),
        128+dot(c,float3(.5,-.418688,-.081312)));
    target[id.xy]=float4(q88(ycc),1);
}
// Recover exact Q8.8 integers before interpolation on both float and UNORM surfaces.
void chromaPass(int2 p,int2 axis){
    int2 size=(int2(w,h)+1)/2;
    if(any(p>=size))return;
    bool strong=r0.w>4;
    int radius=strong?6:4;
    float ss=strong?3.2:2.4,sy=strong?8:6,sc=strong?14:10;
    float3 base=round(plane[p].xyz*65535)/256.;
    float2 sum=0;
    float weights=0;
    int a=axis.x?p.x:p.y,n=axis.x?size.x:size.y;
    [loop]for(int j=max(-radius,-a);j<=min(radius,n-1-a);++j){
        float3 t=round(plane[p+axis*j].xyz*65535)/256.;
        float3 d=t-base;
        float weight=exp(-.5*(j*j/(ss*ss)+d.x*d.x/(sy*sy)+dot(d.yz,d.yz)/(sc*sc)));
        weights+=weight;
        sum+=weight*t.yz;
    }
    target[p]=float4(q88(float3(base.x,sum/weights)),1);
}
[numthreads(16,16,1)]
void ChromaH(uint3 id:SV_DispatchThreadID){chromaPass(id.xy,int2(1,0));}
[numthreads(16,16,1)]
void ChromaV(uint3 id:SV_DispatchThreadID){chromaPass(id.xy,int2(0,1));}
[numthreads(16,16,1)]
void DisplayIso(uint3 id:SV_DispatchThreadID){
    uint2 p=(flip&4)?id.yx:id.xy;
    if(p.x>=w||p.y>=h)return;
    if(flip&1)p.x=w-1-p.x;
    if(flip&2)p.y=h-1-p.y;
    float3 c=plane[p].rgb;
    if(all(c>=0)&&all(c<=1)){
        float2 uv=max(0,(float2(p)-.5)*.5);
        int2 a=int2(uv),b=min(a+1,(int2(w,h)-1)/2);
        float2 f=frac(uv);
        float2 top=lerp(round(chromaPlane[a].yz*65535),round(chromaPlane[int2(b.x,a.y)].yz*65535),f.x);
        float2 bottom=lerp(round(chromaPlane[int2(a.x,b.y)].yz*65535),round(chromaPlane[b].yz*65535),f.x);
        float2 cc=lerp(top,bottom,f.y)/256.-128;
        float y=dot(sqrt(c)*255,float3(.299,.587,.114));
        float3 t=y+float3(1.402*cc.y,-.344136*cc.x-.714136*cc.y,1.772*cc.x);
        c=t*abs(t)/65025.;
    }
    if(tone)c=agx(c);
    uint3 i=(uint3)round(saturate(c)*65535);
    int3 q=(int3(encode[i.x],encode[i.y],encode[i.z])+quantizer(id.xy))>>6;
    target[id.xy]=float4(clamp(q,0,255)/255.,1);
}
