#include "dx_decode.h"
#include "libraw/libraw.h"
#include "crx_shaders.h"
#include <wrl/client.h>
#include <mutex>
#include <cstdlib>
using Microsoft::WRL::ComPtr;
using RLTransform=bool(*)(const int16_t*,int,int,int,int,int,void*,const uint32_t*,unsigned);
extern "C" void rlSetTransform(RLTransform);
extern "C" void rlSetBandUpload(void*(*)(int,int),void(*)(void*,const int16_t*,int,int,int,int));
namespace {
thread_local bool used=false,resident=false,noMask=false;
thread_local UINT left=0,right=0;
thread_local ComPtr<ID3D11Texture2D> sensor;
struct Surface{
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    bool init(ID3D11Device*d,UINT w,UINT h,bool stage=false,bool input=false,bool bayer=false){
        D3D11_TEXTURE2D_DESC t{};
        t.Width=w;t.Height=h;t.ArraySize=t.MipLevels=t.SampleDesc.Count=1;
        t.Format=bayer?DXGI_FORMAT_R16_UINT:input?DXGI_FORMAT_R16_SINT:DXGI_FORMAT_R32_SINT;
        if(input)t.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        else if(stage){t.Usage=D3D11_USAGE_STAGING;t.CPUAccessFlags=D3D11_CPU_ACCESS_READ;}
        else t.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS;
        return SUCCEEDED(d->CreateTexture2D(&t,nullptr,&tex)) && (stage ||
        (SUCCEEDED(d->CreateShaderResourceView(tex.Get(),nullptr,&srv))&&
        (input||SUCCEEDED(d->CreateUnorderedAccessView(tex.Get(),nullptr,&uav)))));
    }
};
struct Pool{
    Surface a,b,coeff;
    ComPtr<ID3D11ComputeShader> lift,pack,dequant;
    ComPtr<ID3D11Buffer> cb;
    int w=0,h=0;
    bool init(ID3D11Device*d,int x,int y){
        if(x==w&&y==h)return true;
        *this=Pool{};
        D3D11_BUFFER_DESC bd{};bd.ByteWidth=32;bd.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if(FAILED(d->CreateComputeShader(dxDequant,sizeof dxDequant,nullptr,&dequant))||FAILED(d->CreateComputeShader(dxLift,sizeof dxLift,nullptr,&lift))||
           FAILED(d->CreateComputeShader(dxPack,sizeof dxPack,nullptr,&pack))||
           FAILED(d->CreateBuffer(&bd,nullptr,&cb))||
           !coeff.init(d,x,4*y,false,true)||!a.init(d,x,4*y)||!b.init(d,x,4*y)){
            *this=Pool{};return false;
        }
        w=x;h=y;return true;
    }
};
std::mutex queue;
Pool pool;
struct UploadSession {
    std::unique_lock<std::mutex> lease;
    ComPtr<ID3D11DeviceContext> context;
};
thread_local UploadSession session;
void* beginBands(int w,int h){
    auto device=ComputeDevice();
    if(!device || !resident)return nullptr;
    std::unique_lock<std::mutex> guard(queue,std::try_to_lock);
    if(!guard || !pool.init(device.get(),w,h))return nullptr;
    device->GetImmediateContext(&session.context);
    if(!session.context)return nullptr;
    session.lease=std::move(guard);
    return &session;
}
// The level layout is checked by LibRaw. Each rectangle is disjoint.
// Serialize only the immediate-context operation, never the entropy loop.
void uploadBand(void *ctx,const int16_t *src,int stride,int offset,int w,int h){
    auto &stage=*static_cast<UploadSession*>(ctx);
    UINT x=offset%stride,y=offset/stride;
    D3D11_BOX rect={x,y,0,x+UINT(w),y+UINT(h),1};
    GraphicsLock lock(GraphicsGate());
    stage.context->UpdateSubresource(pool.coeff.tex.Get(),0,&rect,src,2*stride,0);
}
bool transform(const int16_t*data,int w,int h,int levels,int bits,int layout,void*out,const uint32_t*q,unsigned count){
    auto device=ComputeDevice();if(!device)return false;
    const bool staged=session.lease.owns_lock();
    std::unique_lock<std::mutex> guard=staged?std::move(session.lease):std::unique_lock<std::mutex>(queue);
    auto d=device.get();
    if(!pool.init(d,w,h))return false;
    Surface packed,read;
    if(resident&&left+right>=UINT(2*w))return false;
    UINT readWidth=resident?left+right:UINT(w*2);
    if(!packed.init(d,2*w,2*h,false,false,true)||(!noMask&&!read.init(d,readWidth,2*h,true,false,true)))return false;
    D3D11_BUFFER_DESC bd{};bd.ByteWidth=4*count;bd.BindFlags=D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init{q,0,0};
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};sv.Format=DXGI_FORMAT_R32_UINT;sv.ViewDimension=D3D11_SRV_DIMENSION_BUFFER;sv.Buffer.NumElements=count;
    ComPtr<ID3D11Buffer> table;ComPtr<ID3D11ShaderResourceView> view;
    if(FAILED(d->CreateBuffer(&bd,&init,&table))||FAILED(d->CreateShaderResourceView(table.Get(),&sv,&view)))return false;
    ComPtr<ID3D11DeviceContext> c;d->GetImmediateContext(&c);
    {
        GraphicsLock lock(GraphicsGate());
        if(!staged)c->UpdateSubresource(pool.coeff.tex.Get(),0,nullptr,data,2*w,0);
        c->CSSetShaderResources(1,1,pool.coeff.srv.GetAddressOf());
        c->CSSetShaderResources(2,1,view.GetAddressOf());
        int level=0;
        auto dispatch=[&](Surface&in,Surface&to,ID3D11ComputeShader*shader,int x,int y,int dir){
            int params[8]={x,y,h,dir,bits,layout,int(level==0),level};
            c->UpdateSubresource(pool.cb.Get(),0,nullptr,params,0,0);
            c->CSSetConstantBuffers(0,1,pool.cb.GetAddressOf());
            c->CSSetShaderResources(0,1,in.srv.GetAddressOf());
            c->CSSetUnorderedAccessViews(dir==2?1:0,1,to.uav.GetAddressOf(),nullptr);
            c->CSSetShader(shader,nullptr,0);
            c->Dispatch((x+(dir==0?31:15))/(dir==0?32:16),(y+(dir==1?31:15))/(dir==1?32:16),dir==2?2:4);
            ID3D11ShaderResourceView*s=nullptr;ID3D11UnorderedAccessView*u=nullptr;
            c->CSSetShaderResources(0,1,&s);c->CSSetUnorderedAccessViews(dir==2?1:0,1,&u,nullptr);
        };
        for(int i=levels-1;i>=0;i--){
            int x=(w+(1<<i)-1)>>i,y=(h+(1<<i)-1)>>i;
            level=levels-1-i;
            dispatch(pool.b,pool.a,pool.dequant.Get(),x,y,3);
            dispatch(pool.a,pool.b,pool.lift.Get(),x,y,0);
            dispatch(pool.b,pool.a,pool.lift.Get(),x,y,1);
        }
        dispatch(levels?pool.a:pool.coeff,packed,pool.pack.Get(),w,h,2);
        ID3D11ShaderResourceView* none=nullptr;c->CSSetShaderResources(1,1,&none);c->CSSetShaderResources(2,1,&none);
        ID3D11Buffer* empty=nullptr;c->CSSetConstantBuffers(0,1,&empty);c->CSSetShader(nullptr,nullptr,0);
        if(resident){
            if(FAILED(d->GetDeviceRemovedReason()))return false;
            if(noMask){sensor=packed.tex;used=true;return true;}
            D3D11_BOX l={0,0,0,left,UINT(2*h),1},r={UINT(2*w)-right,0,0,UINT(2*w),UINT(2*h),1};
            if(left)c->CopySubresourceRegion(read.tex.Get(),0,0,0,0,packed.tex.Get(),0,&l);
            if(right)c->CopySubresourceRegion(read.tex.Get(),0,left,0,0,packed.tex.Get(),0,&r);
        }else c->CopyResource(read.tex.Get(),packed.tex.Get());
        c->Flush();
    }
    // The command stream orders writes to shared scratch. The staging and
    // Bayer textures are private to this request, so release before polling.
    guard.unlock();
    D3D11_MAPPED_SUBRESOURCE m{};
    for(;;){
        HRESULT hr;
        {GraphicsLock lock(GraphicsGate());hr=c->Map(read.tex.Get(),0,D3D11_MAP_READ,D3D11_MAP_FLAG_DO_NOT_WAIT,&m);}
        if(hr!=DXGI_ERROR_WAS_STILL_DRAWING){if(FAILED(hr))return false;break;}
        Sleep(1);
    }
    for(int y=0;y<2*h;y++){
        auto dst=(char*)out+size_t(y)*w*4;
        auto src=(char*)m.pData+size_t(y)*m.RowPitch;
        if(resident){
            memcpy(dst,src,left*2);
            memcpy(dst+4*w-right*2,src+2*left,right*2);
        }else memcpy(dst,src,4*w);
    }
    {GraphicsLock lock(GraphicsGate());c->Unmap(read.tex.Get(),0);}
    used=SUCCEEDED(d->GetDeviceRemovedReason());
    if(used&&resident)sensor=packed.tex;
    return used;
}
}
bool CrxGpuUsed(){return used;}
ID3D11Texture2D* CrxSensor(){return sensor.Get();}
void ReleaseCrxSensor(){sensor.Reset();}
void EnableCrx(bool on,LibRaw* direct){
    sensor.Reset();resident=direct!=nullptr;noMask=false;
    if(direct){
        auto&s=direct->imgdata.sizes;
        noMask=s.mask[0][3]>0;
        for(const auto& m:s.mask)if(m[2]>m[0]&&m[3]>m[1])noMask=false;
        left=s.left_margin;right=s.raw_width-s.width-left;
    }
    used=false;
    rlSetBandUpload(on&&direct?beginBands:nullptr,on&&direct?uploadBand:nullptr);
    rlSetTransform(on&&ComputeDevice()?transform:nullptr);
}
void EndCrx(){
    rlSetTransform(nullptr);
    rlSetBandUpload(nullptr,nullptr);
    // Also release on cancellation, overflow or fallback before transform().
    session.context.Reset();
    if(session.lease.owns_lock())session.lease.unlock();
}
