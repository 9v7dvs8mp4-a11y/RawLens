// Reversible integer 5/3 synthesis, horizontal then vertical.
// Coefficients for each level are in LL/HL/LH/HH quadrants.
cbuffer Crx : register(b0){int width,height,strideY,vertical;int bits,layout,firstLevel,scaleLevel;}
Texture2D<int> src : register(t0);
RWTexture2D<int> dst : register(u0);
Texture2D<int> coeff : register(t1);
Buffer<uint> quant:register(t2);
RWTexture2D<uint> mosaic:register(u1);
// The deepest level includes LL. Higher LL rectangles are already reconstructed.
[numthreads(16,16,1)]
void Dequant(uint3 id:SV_DispatchThreadID){
    int2 p=int2(id.xy),lo=(int2(width,height)+1)>>1;
    if(p.x>=width||p.y>=height)return;
    int band=int(p.x>=lo.x)+2*int(p.y>=lo.y);
    if(!firstLevel&&!band)return;
    int2 local=p-int2(p.x>=lo.x?lo.x:0,p.y>=lo.y?lo.y:0);
    uint i=4*(10*id.z+scaleLevel*3+band);
    uint offset=quant[i],info=quant[i+1];
    int scale;
    if(info){
        uint q=quant[offset+local.y*(info&65535)+(local.x>>(info>>16))];
        scale=clamp(int(quant[i+2]+((q*quant[i+3])>>3)),1,0x168000);
    }else scale=int(quant[offset+local.y]);
    p.y+=id.z*strideY;
    dst[p]=coeff[p]*scale;
}
int loadAt(int2 p,int origin){return src[p];}
int evenAt(int2 base,int2 step,int i,int len,int origin){
    int halfLo=(len+1)>>1;
    int a=loadAt(base+step*(halfLo+max(i-1,0)),origin);
    int b=loadAt(base+step*(halfLo+min(i,(len>>1)-1)),origin);
    return loadAt(base+step*i,origin)-((a+b+2)>>2);
}
[numthreads(16,16,1)]
void Lift(uint3 id:SV_DispatchThreadID){
    int2 step=vertical?int2(0,1):int2(1,0);
    int len=vertical?height:width;
    int i=vertical?id.y:id.x;
    int2 pos=int2(id.xy)*(1+step);
    if(pos.x>=width||pos.y>=height)return;
    int origin=int(id.z)*strideY;
    pos.y+=origin;
    int2 base=pos-2*i*step;
    int a=evenAt(base,step,i,len,origin);
    dst[pos]=a;
    if(2*i+1<len){
        int b=evenAt(base,step,min(i+1,(len-1)>>1),len,origin);
        dst[pos+step]=loadAt(base+step*(((len+1)>>1)+i),origin)+((a+b)>>1);
    }
}
[numthreads(16,16,1)]
void Pack(uint3 id:SV_DispatchThreadID){
    if(int(id.x)>=width||int(id.y)>=height)return;
    int p=(int(id.z)*2)^layout;
    int mid=1<<(bits-1);
    int2 pos=int2(id.xy);
    int a=clamp(src[pos+int2(0,p*strideY)]+mid,0,mid*2-1);
    int b=clamp(src[pos+int2(0,(p^1)*strideY)]+mid,0,mid*2-1);
    mosaic[int2(2*id.x,id.y*2+id.z)]=a;
    mosaic[int2(2*id.x+1,id.y*2+id.z)]=b;
}
