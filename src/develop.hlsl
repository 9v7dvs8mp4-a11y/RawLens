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
    if(!tid)InterlockedMax(hist[0],peak);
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
    float m=hist[0];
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
                    float wt=1/(span*(both?.001465+abs(pair.x-pair.y):.125));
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
[numthreads(16,16,1)]
void Develop(uint3 id:SV_DispatchThreadID){
    if(id.x>=w||id.y>=h)return;
    int2 p=id.xy;
    float2 vg=plane[p].rg;
    float2 sum=0,weights=0;
    uint own=chan(p);
    int radius=xt?3:1;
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
