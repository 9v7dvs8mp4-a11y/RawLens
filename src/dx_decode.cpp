#include "dx_decode.h"
#include "cuda_decode.h"
#include "dx_shaders.h"
#include "dcp.h"
#include <wrl/client.h>
#include <d3d10.h>
#include <cstdlib>
using Microsoft::WRL::ComPtr;
namespace {
using Clock=std::chrono::steady_clock;
struct Adapter {
    ComPtr<IDXGIAdapter1> gpu;
    DXGI_ADAPTER_DESC1 info{};
    int score=0;
};
struct BayerPrograms {
    ComPtr<ID3D11ComputeShader> display,direction,bayerGreen,diagonal,bayerDevelop;
    bool valid()const{return display&&direction&&bayerGreen&&diagonal&&bayerDevelop;}
};
struct Programs : BayerPrograms {
    BayerPrograms match;
    ComPtr<ID3D11ComputeShader> down,horiz,vert,isoDisplay,isoDirection;
    ComPtr<ID3D11ComputeShader> maximum,green,develop,finish;
    bool init(ID3D11Device* dev){
        dev->CreateComputeShader(dxDirectionIsoMatch,sizeof dxDirectionIsoMatch,nullptr,&isoDirection);
        dev->CreateComputeShader(dxChromaDown,sizeof dxChromaDown,nullptr,&down);
        dev->CreateComputeShader(dxChromaH,sizeof dxChromaH,nullptr,&horiz);
        dev->CreateComputeShader(dxChromaV,sizeof dxChromaV,nullptr,&vert);
        dev->CreateComputeShader(dxDisplayIso,sizeof dxDisplayIso,nullptr,&isoDisplay);
        // Optional programs must not disqualify an otherwise usable adapter.
        dev->CreateComputeShader(dxDirectionMatch,sizeof dxDirectionMatch,nullptr,&match.direction);
        dev->CreateComputeShader(dxBayerGreenMatch,sizeof dxBayerGreenMatch,nullptr,&match.bayerGreen);
        dev->CreateComputeShader(dxDiagonalMatch,sizeof dxDiagonalMatch,nullptr,&match.diagonal);
        dev->CreateComputeShader(dxBayerDevelopMatch,sizeof dxBayerDevelopMatch,nullptr,&match.bayerDevelop);
        dev->CreateComputeShader(dxDisplayMatch,sizeof dxDisplayMatch,nullptr,&match.display);
        dev->CreateComputeShader(dxDirection,sizeof dxDirection,nullptr,&direction);
        dev->CreateComputeShader(dxBayerGreen,sizeof dxBayerGreen,nullptr,&bayerGreen);
        dev->CreateComputeShader(dxDiagonal,sizeof dxDiagonal,nullptr,&diagonal);
        dev->CreateComputeShader(dxBayerDevelop,sizeof dxBayerDevelop,nullptr,&bayerDevelop);
        return SUCCEEDED(dev->CreateComputeShader(dxMaximum,sizeof dxMaximum,nullptr,&maximum))
            && SUCCEEDED(dev->CreateComputeShader(dxGreen,sizeof dxGreen,nullptr,&green))
            && SUCCEEDED(dev->CreateComputeShader(dxDevelop,sizeof dxDevelop,nullptr,&develop))
            && SUCCEEDED(dev->CreateComputeShader(dxDisplay,sizeof dxDisplay,nullptr,&display))
            && SUCCEEDED(dev->CreateComputeShader(dxFinish,sizeof dxFinish,nullptr,&finish));
    }
};
struct Processor {
    std::shared_ptr<ID3D11Device> device;
    Programs shaders;
    std::wstring name;
    size_t limit=0;
    size_t dedicated=0;
    bool force=false,off=false;
    Processor(){
        const char* mode=std::getenv("RAWLENS_GPU");
        if(!mode)mode="auto";
        off=!_stricmp(mode,"cpu");
        if(off)return;
        UINT requested=!_stricmp(mode,"amd")?0x1002:!_stricmp(mode,"intel")?0x8086:
            !_stricmp(mode,"nvidia")?0x10de:0;
        force=requested||!_stricmp(mode,"directcompute");
        ComPtr<IDXGIFactory1> factory;
        if(FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))return;
        std::vector<Adapter> list;
        for(UINT index=0;index<32;index++){
            Adapter a;
            if(FAILED(factory->EnumAdapters1(index,&a.gpu)))break;
            if(FAILED(a.gpu->GetDesc1(&a.info))||(a.info.Flags&DXGI_ADAPTER_FLAG_SOFTWARE))continue;
            auto vendor=a.info.VendorId;
            if(requested && vendor!=requested)continue;
            if(vendor!=0x10de && vendor!=0x1002 && vendor!=0x8086)continue;
            a.score=int(std::min<size_t>(65536,a.info.DedicatedVideoMemory>>20));
            if(vendor==0x10de && GetCudaInfo().available)a.score+=100000;
            list.push_back(a);
        }
        std::stable_sort(list.begin(),list.end(),[](auto&a,auto&b){return a.score>b.score;});
        for(auto&a:list){
            ComPtr<ID3D11Device> d;
            D3D_FEATURE_LEVEL level=D3D_FEATURE_LEVEL_11_0;
            if(FAILED(D3D11CreateDevice(a.gpu.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,&level,1,D3D11_SDK_VERSION,&d,nullptr,nullptr)))continue;
            Programs candidate;
            if(!candidate.init(d.Get()))continue;
            ComPtr<ID3D10Multithread> mt;
            if(SUCCEEDED(d.As(&mt)))mt->SetMultithreadProtected(TRUE);
            device.reset(d.Detach(),[](auto *p){p->Release();});
            shaders=std::move(candidate);
            name=a.info.Description;
            dedicated=a.info.DedicatedVideoMemory;
            // Leave room for scanout and transient sensor/linear surfaces.
            size_t available=std::max(a.info.DedicatedVideoMemory,a.info.SharedSystemMemory/4);
            if(a.info.DedicatedVideoMemory>=1024ull<<20)available=a.info.DedicatedVideoMemory;
            limit=std::min<size_t>(1024ull<<20,available/5);
            break;
        }
    }
};
Processor& processor(){static Processor p;return p;}
struct Params{
    UINT w,h,flip,tone;
    UINT black[4];
    float wb[4],rows[3][4];
    UINT nh,ns,sharp,xt,phases[36];
    float white,clipValue;UINT fixedWhite;float floorG;UINT crop[4];
};
static_assert(sizeof(Params)==288);
bool prepare(LibRaw& raw,const DecodeOptions&opt,Params&p){
    auto &d=raw.imgdata;
    auto &s=d.sizes;
    auto &c=d.color;
    auto &i=d.idata;
    if(!d.rawdata.raw_image || i.colors!=3 || d.rawdata.ioparams.zero_is_bad ||
       d.rawdata.ioparams.fuji_width || s.pixel_aspect!=1. || s.raw_pitch<2u*s.raw_width ||
       (s.raw_pitch&1) || s.width<32 || s.height<32 || s.width>16384 || s.height>16384 ||
       s.left_margin+s.width>s.raw_width || s.top_margin+s.height>s.raw_height ||
       d.params.bad_pixels||d.params.dark_frame||opt.noiseReduction||!opt.demosaic)return false;
    p.w=s.width;p.h=s.height;p.flip=s.flip&7;p.tone=opt.tone;
    p.sharp=opt.sharpen?ClampI(opt.sharpenAmount,0,150):0;
    float iso=d.other.iso_speed;
    p.sharp|=UINT(SharpenThreshold(iso))<<8;
    p.floorG=iso>=400.f?std::min(1050.f,5.f*std::sqrt(iso))/65535.f:0.f;
    p.xt=i.filters==9;
    if(p.xt&&!opt.xtrans)return false;
    if(!p.xt){
        UINT f=i.filters & ~((i.filters&0x55555555u)<<1);
        if(f!=0x16161616u&&f!=0x61616161u&&f!=0x49494949u&&f!=0x94949494u)return false;
    }
    UINT nr=c.cblack[4],nc=c.cblack[5];
    // Only accept a 6x6 pedestal when every phase has the same offset.
    const bool flatX=p.xt && nr==6 && nc==6 && c.cblack[6]<=65535 &&
        std::all_of(c.cblack+6,c.cblack+42,[&](unsigned v){return v==c.cblack[6];});
    if(!flatX && ((nr==0)!=(nc==0)||nr>(p.xt?1:2)||nc>(p.xt?1:2)))return false;
    int counts[4]{};
    UINT common=65535;
    int side=p.xt?6:2;
    for(int y=0;y<side;y++)for(int x=0;x<side;x++){
        int k=raw.COLOR(y,x);
        if(k<0||k>(p.xt?2:3))return false;
        p.phases[y*side+x]=k;
        uint64_t b=uint64_t(c.black)+c.cblack[k];
        if(nr)b+=c.cblack[6+(y%nr)*nc+x%nc];
        if(b>65535||(counts[k] && p.black[k]!=b))return false;
        common=std::min(common,UINT(b));
        p.black[k]=UINT(b);counts[k]++;
    }
    if(p.xt && (counts[0]!=8||counts[1]!=20||counts[2]!=8))return false;
    if(c.maximum<=common || c.maximum>65535)return false;
    p.white=float(c.maximum-common);
    libraw_decoder_info_t info{};
    p.fixedWhite=raw.get_decoder_info(&info)!=LIBRAW_SUCCESS || (info.decoder_flags&LIBRAW_DECODER_FIXEDMAXC);
    double sums[4]{};int samples[4]{};
    for(int y=0;y<8;y++)for(int x=0;x<8;x++){
        int k=p.phases[(y%side)*side+x%side];
        sums[k]+=c.white[y][x];samples[k]++;
    }
    float largest=0;
    for(int k=0;k<4;k++){
        float v=c.as_shot_wb_applied?1.f:sums[0]&&sums[1]&&sums[2]&&sums[3]?
            float(samples[k]/sums[k]):c.cam_mul[k];
        if(k==3 && !v)v=p.wb[1];
        if(!std::isfinite(v)||v<=0)return false;
        p.wb[k]=v;largest=std::max(largest,v);
    }
    for(float&v:p.wb)v/=largest;
    p.clipValue=std::min({p.wb[0],p.wb[1],p.wb[2]});
    const double wide[3][3]={{.627452,.329249,.043299},{.069109,.919531,.011360},{.016398,.088030,.895572}};
    for(int a=0;a<3;a++)for(int b=0;b<3;b++){
        for(int k=0;k<3;k++)p.rows[a][b]+=float((p.tone?wide[a][k]:double(a==k))*c.rgb_cam[k][b]);
        if(!std::isfinite(p.rows[a][b]))return false;
    }
    return true;
}

struct Resource{
    ComPtr<ID3D11Texture2D> texture;
    ComPtr<ID3D11Buffer> buffer;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    void reset(){texture.Reset();buffer.Reset();srv.Reset();uav.Reset();}
};
std::atomic<size_t> sharedBytes{0};
std::mutex dispatchMutex;
struct Frame {
    ID3D11Device* d;
    ComPtr<ID3D11DeviceContext> dc;
    ComPtr<ID3D11Buffer> constants,readHist;
    Resource hist;
    const std::atomic<int>* gen;
    int id;
    Frame(ID3D11Device* device,const std::atomic<int>* g,int i):d(device),gen(g),id(i){
        d->GetImmediateContext(&dc);
    }
    bool cancelled()const{return gen&&gen->load()!=id;}
    bool texture(Resource& r,UINT w,UINT h,DXGI_FORMAT format,const void* ptr=nullptr,UINT pitch=0){
        D3D11_TEXTURE2D_DESC td{};
        td.Width=w;td.Height=h;td.Format=format;
        td.MipLevels=td.ArraySize=td.SampleDesc.Count=1;
        td.BindFlags=D3D11_BIND_SHADER_RESOURCE|(ptr?0:D3D11_BIND_UNORDERED_ACCESS);
        D3D11_SUBRESOURCE_DATA data{ptr,pitch,0};
        return SUCCEEDED(d->CreateTexture2D(&td,ptr?&data:nullptr,&r.texture))&&
          SUCCEEDED(d->CreateShaderResourceView(r.texture.Get(),nullptr,&r.srv))&&
          (ptr||SUCCEEDED(d->CreateUnorderedAccessView(r.texture.Get(),nullptr,&r.uav)));
    }
    bool table(Resource& r,const void* data,UINT count,DXGI_FORMAT fmt,UINT step){
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth=count*step;desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA init{data,0,0};
        D3D11_SHADER_RESOURCE_VIEW_DESC view{};
        view.Format=fmt;view.ViewDimension=D3D11_SRV_DIMENSION_BUFFER;
        view.Buffer.NumElements=count;
        return SUCCEEDED(d->CreateBuffer(&desc,&init,&r.buffer))&&
            SUCCEEDED(d->CreateShaderResourceView(r.buffer.Get(),&view,&r.srv));
    }
    bool init(const Params&p){
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth=sizeof p;desc.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        D3D11_SUBRESOURCE_DATA init{&p,0,0};
        if(FAILED(d->CreateBuffer(&desc,&init,&constants)))return false;
        desc.ByteWidth=4096;desc.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
        if(FAILED(d->CreateBuffer(&desc,nullptr,&hist.buffer)))return false;
        D3D11_UNORDERED_ACCESS_VIEW_DESC v{};
        v.Format=DXGI_FORMAT_R32_UINT;v.ViewDimension=D3D11_UAV_DIMENSION_BUFFER;v.Buffer.NumElements=1024;
        if(FAILED(d->CreateUnorderedAccessView(hist.buffer.Get(),&v,&hist.uav)))return false;
        desc.BindFlags=0;desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;desc.Usage=D3D11_USAGE_STAGING;
        return SUCCEEDED(d->CreateBuffer(&desc,nullptr,&readHist));
    }
    bool run(ID3D11ComputeShader* shader,UINT w,UINT h,bool clear,Resource* dest,
             Resource* sensor,Resource* input,Resource* curve=nullptr,Resource* enc=nullptr,Resource* map=nullptr,Resource* chroma=nullptr){
        if(cancelled())return false;
        GraphicsLock lock(GraphicsGate());
        auto view=[](Resource* r){return r?r->srv.Get():nullptr;};
        ID3D11ShaderResourceView* inputs[]={view(sensor),view(input),view(curve),view(enc),view(map),view(chroma)};
        ID3D11UnorderedAccessView* outputs[]={dest?dest->uav.Get():nullptr,hist.uav.Get()};
        if(clear){UINT zeros[4]{};dc->ClearUnorderedAccessViewUint(hist.uav.Get(),zeros);}
        dc->CSSetShader(shader,nullptr,0);
        dc->CSSetConstantBuffers(0,1,constants.GetAddressOf());
        dc->CSSetShaderResources(0,6,inputs);
        dc->CSSetUnorderedAccessViews(0,2,outputs,nullptr);
        dc->Dispatch((w+15)/16,(h+15)/16,1);
        ID3D11ShaderResourceView* empty[6]{};
        ID3D11UnorderedAccessView* none[2]{};
        ID3D11Buffer* cb=nullptr;
        dc->CSSetShaderResources(0,6,empty);
        dc->CSSetUnorderedAccessViews(0,2,none,nullptr);
        dc->CSSetConstantBuffers(0,1,&cb);
        dc->CSSetShader(nullptr,nullptr,0);
        return true;
    }
    // Never block the UI on a long dispatch while holding the D2D interop gate.
    HRESULT waitRead(ID3D11Resource* resource,D3D11_MAPPED_SUBRESOURCE* m){
        const auto deadline=Clock::now()+std::chrono::seconds(8);
        for(;;){
            {
                GraphicsLock lock(GraphicsGate());
                HRESULT hr=dc->Map(resource,0,D3D11_MAP_READ,D3D11_MAP_FLAG_DO_NOT_WAIT,m);
                if(hr!=DXGI_ERROR_WAS_STILL_DRAWING)return hr;
            }
            if(Clock::now()>=deadline||cancelled())return E_ABORT;
            // Sleep(1) can wait an entire desktop clock tick. Avoid busy
            // polling while keeping the UI gate available for rendering.
            struct Timer {
                HANDLE h=CreateWaitableTimerExW(nullptr,nullptr,2,TIMER_MODIFY_STATE|SYNCHRONIZE);
                ~Timer(){if(h)CloseHandle(h);}
            };
            static thread_local Timer timer;
            LARGE_INTEGER due{};due.QuadPart=-5000;
            if(timer.h && SetWaitableTimer(timer.h,&due,0,nullptr,nullptr,FALSE))
                WaitForSingleObject(timer.h,10);
            else Sleep(1);
        }
    }
    bool download(UINT* bins){
        {
            GraphicsLock submit(GraphicsGate());
            dc->CopyResource(readHist.Get(),hist.buffer.Get());
            dc->Flush();
        }
        D3D11_MAPPED_SUBRESOURCE m{};
        if(FAILED(waitRead(readHist.Get(),&m)))return false;

        GraphicsLock lock(GraphicsGate());

        memcpy(bins,m.pData,4096);
        dc->Unmap(readHist.Get(),0);
        return !cancelled();
    }
    bool output(Resource& r,ImageData& img,bool share){
        size_t bytes=size_t(img.w)*img.h*4;
        if(share && sharedBytes.load()+bytes<=processor().limit){
            sharedBytes+=bytes;
            img.texture.reset(r.texture.Detach(),[bytes](auto*t){t->Release();sharedBytes-=bytes;});
            return true;
        }
        ComPtr<ID3D11Texture2D> stage;
        D3D11_TEXTURE2D_DESC td;r.texture->GetDesc(&td);
        td.Usage=D3D11_USAGE_STAGING;td.CPUAccessFlags=D3D11_CPU_ACCESS_READ;td.BindFlags=0;
        if(FAILED(d->CreateTexture2D(&td,nullptr,&stage)))return false;
        img.bgra.resize(bytes);
        D3D11_MAPPED_SUBRESOURCE m{};
        {
            GraphicsLock lock(GraphicsGate());
            dc->CopyResource(stage.Get(),r.texture.Get());
            dc->Flush();
        }
        if(FAILED(waitRead(stage.Get(),&m)))return false;
#pragma omp parallel for schedule(static)
        for(int y=0;y<img.h;y++){
            auto*src=(const UINT*)((BYTE*)m.pData+size_t(y)*m.RowPitch);
            auto*dst=(UINT*)(img.bgra.data()+size_t(y)*img.w*4);
            for(int x=0;x<img.w;x++){
                UINT v=src[x];
                dst[x]=(v&0xff00ff00u)|((v&255u)<<16)|((v>>16)&255u);
            }
        }
        GraphicsLock lock(GraphicsGate());dc->Unmap(stage.Get(),0);
        return true;
    }
};
} // namespace
std::shared_ptr<ID3D11Device> ComputeDevice(){return processor().device;}
const std::wstring& ComputeName(){return processor().name;}
size_t ComputeShareLimit(){return processor().limit;}
bool PreferCuda(){return !processor().force&&!processor().off&&GetCudaInfo().available;}
bool GpuAvailable(){return PreferCuda()||bool(ComputeDevice());}

bool ComputeDecodeRaw(LibRaw&raw,const DecodeOptions&opt,const std::atomic<int>*gen,int id,
                      const profile::Correction&correction,std::shared_ptr<ImageData>&out,
                      double& processMs,double& displayMs) try {
    Params p{};
    if(!prepare(raw,opt,p))return false;
    auto& gpu=processor();
    if(!gpu.device)return false;
    std::lock_guard<std::mutex> queue(dispatchMutex);
    auto t0=Clock::now();
    Frame f(gpu.device.get(),gen,id);
    if(f.cancelled()||FAILED(gpu.device->GetDeviceRemovedReason()))return false;
    p.nh=correction.hues;p.ns=correction.sats;
    if(CrxSensor()){p.crop[0]=raw.imgdata.sizes.left_margin;p.crop[1]=raw.imgdata.sizes.top_margin;}
    p.crop[2]=opt.quality; // reserved.x in Frame
    auto &s=raw.imgdata.sizes;
    auto ptr=raw.imgdata.rawdata.raw_image+size_t(s.top_margin)*(s.raw_pitch/2)+s.left_margin;
    Resource rawtex,green,linear,map,curve,encoding,display,result;
    auto &cs=gpu.shaders;
    if(CrxSensor()){
        rawtex.texture=CrxSensor();
        if(FAILED(f.d->CreateShaderResourceView(rawtex.texture.Get(),nullptr,&rawtex.srv)))return false;
    }else if(!f.texture(rawtex,p.w,p.h,DXGI_FORMAT_R16_UINT,ptr,s.raw_pitch))return false;
    Resource scratch;
    // Only one resolution can occupy the dispatch queue cache. On
    // integrated or smaller adapters use strips instead of two full planes.
    struct Pool {
        UINT w=0,h=0,rows=0;
        Resource first,second,rgb,encoded;
        UINT encodedWidth=0;
    };
    static Pool pool;
    const bool large=size_t(p.w)*p.h*40<=gpu.dedicated/4;
    const UINT step=large?p.h:512u;
    const UINT rows=std::min(p.h,step+32);
    // Retain X-Trans and the original display fallback. Older
    // drivers can reject an individual shader without losing the device.
    bool bayer=!p.xt && opt.quality!=14;
    const float iso=raw.imgdata.other.iso_speed;
    const UINT hw=(p.w+1)/2,hh=(p.h+1)/2;
    bool high=bayer && iso>=800 && cs.down && cs.horiz && cs.vert && cs.isoDisplay && cs.match.valid();
    Resource cc0,cc1;
    if(high && rows<hh){
        // Low-memory strips cannot cover half the image. Fall back to
        // the original display path if either temporary surface fails.
        high=f.texture(cc0,hw,hh,DXGI_FORMAT_R16G16B16A16_UNORM) &&
             f.texture(cc1,hw,hh,DXGI_FORMAT_R16G16B16A16_UNORM);
        if(!high){cc0.reset();cc1.reset();}
    }
    p.rows[0][3]=high?(iso>3200?6.f:4.f):0.f;
    const BayerPrograms& selected=bayer && (p.floorG==0||high) && cs.match.valid()
        ?cs.match:static_cast<const BayerPrograms&>(cs);
    bayer=bayer && selected.valid();
    if(!bayer||pool.w!=p.w||pool.h!=p.h||pool.rows!=rows)pool=Pool{};
    if(bayer){
        pool.w=p.w;pool.h=p.h;pool.rows=rows;
        green=pool.first;scratch=pool.second;linear=pool.rgb;
    }
    const auto fp=DXGI_FORMAT_R32G32B32A32_FLOAT;
    bool full=bayer && (green.texture || f.texture(green,p.w,rows,fp))
        && (scratch.texture || f.texture(scratch,p.w,rows,fp));
    if(!full){
        high=false;cc0.reset();cc1.reset();
        p.crop[2]=0;
        pool=Pool{};green.reset();scratch.reset();
        if(opt.quality==13&&!p.xt)return false;
        if(!f.texture(green,p.w,p.h,DXGI_FORMAT_R16G16_FLOAT))return false;
    }
    if(high && cs.isoDirection && !CrxSensor()){
        // Same green-pair sampling grid and valid range as CudaDecodeRaw.
        unsigned bins[1024]={},samples=0;
        for(UINT y=1;y<p.h-2;y+=11){
            if(!(p.phases[(y&1)*2]&1))continue;
            auto row=ptr+size_t(y)*(s.raw_pitch/2);
            for(UINT x=2;x<p.w-3;x+=8){
                ++bins[std::min(1023,std::abs(int(row[x+2])-int(row[x])))];
                ++samples;
            }
        }
        if(samples>4096){
            unsigned sum=0,q=0;
            while(q<1023 && (sum+=bins[q])<samples/4)++q;
            float sigma=(float(q)/.4506f)*(65535.f*p.wb[1]/p.white);
            if(sigma>=8 && sigma<=700){
                p.rows[1][3]=sigma;
                p.floorG=std::min(1050.f/65535,std::max(p.floorG,3.5f*sigma/65535));
            }
        }
    }
    if(!f.init(p))return false;
    if(p.nh&&!f.table(map,correction.table.data(),UINT(correction.table.size()),DXGI_FORMAT_R32_FLOAT,4))return false;
    if(!linear.texture&&!f.texture(linear,p.w,p.h,DXGI_FORMAT_R16G16B16A16_FLOAT)){
        pool=Pool{};return false;
    }
    if(!f.run(cs.maximum.Get(),p.w,p.h,true,nullptr,&rawtex,nullptr))return false;
    if(full){
        pool.first=green;pool.second=scratch;
        if(large)pool.rgb=linear;
        // hist[1023] holds the global sensor peak until Finish. Accumulate
        // only output pixels in bins 0..255, never the duplicated halo.
        for(UINT y=0;y<p.h;y+=step){
            if(y){
                p.crop[3]=y;
                GraphicsLock lock(GraphicsGate());
                f.dc->UpdateSubresource(f.constants.Get(),0,nullptr,&p,0,0);
            }
            UINT count=std::min(rows,p.h-(y?y-16:0));
            if(!f.run(p.rows[1][3]>0?cs.isoDirection.Get():selected.direction.Get(),p.w,count,false,&green,&rawtex,nullptr)||
               !f.run(selected.bayerGreen.Get(),p.w,count,false,&scratch,nullptr,&green)||
               !f.run(selected.diagonal.Get(),p.w,count,false,&green,nullptr,&scratch)||
               !f.run(selected.bayerDevelop.Get(),p.w,std::min(step,p.h-y),false,&linear,nullptr,&green,nullptr,nullptr,&map))return false;
        }
    }else if(!f.run(cs.green.Get(),p.w,p.h,false,&green,&rawtex,nullptr)||
             !f.run(cs.develop.Get(),p.w,p.h,true,&linear,nullptr,&green,nullptr,nullptr,&map))return false;
    if(high && rows>=hh){cc0=green;cc1=scratch;}
    rawtex.reset();green.reset();scratch.reset();
    auto image=std::make_shared<ImageData>();
    auto &img=*image;
    img.w=(p.flip&4)?p.h:p.w;img.h=(p.flip&4)?p.w:p.h;
    UINT bins[1024]{};
    if(p.tone){
        if(!f.download(bins))return false;
        size_t samples=((p.w+3)/4)*((p.h+3)/4);
        img.sceneGain=opt.lockedGain?opt.lockedGain/1024.f:SceneGainFromHistogram(bins,samples,&img.sceneP50Bin);
    }
    auto t1=Clock::now();
    if(p.tone){
        std::vector<float> lut;
        BuildAgxYLut(img.sceneGain,lut);
        if(!f.table(curve,lut.data(),69632,DXGI_FORMAT_R32_FLOAT,4)||
           !f.table(encoding,GetAgxOetf().data(),65536,DXGI_FORMAT_R16_UINT,2))return false;
    }else{
        std::vector<uint16_t> lut;BuildDisplayLut(lut);
        if(!f.table(encoding,lut.data(),65536,DXGI_FORMAT_R16_UINT,2))return false;
    }
    if(high && (!f.run(cs.down.Get(),hw,hh,false,&cc0,nullptr,&linear)||
                !f.run(cs.horiz.Get(),hw,hh,false,&cc1,nullptr,&cc0)||
                !f.run(cs.vert.Get(),hw,hh,false,&cc0,nullptr,&cc1)))return false;
    // Display is private to the serialized compute queue. Result remains
    // individually owned by the UI. A quarter turn swaps texture dimensions.
    const bool cacheDisplay=full && size_t(p.w)*p.h*44<=gpu.dedicated/4;
    if(cacheDisplay){
        if(pool.encodedWidth!=UINT(img.w))pool.encoded.reset();
        display=pool.encoded;
    }
    if((!display.texture&&!f.texture(display,img.w,img.h,DXGI_FORMAT_R8G8B8A8_UNORM))||
       !f.run(high?cs.isoDisplay.Get():full?selected.display.Get():cs.display.Get(),img.w,img.h,false,&display,nullptr,&linear,&curve,&encoding,nullptr,high?&cc0:nullptr))return false;
    if(cacheDisplay){pool.encoded=display;pool.encodedWidth=img.w;}
    linear.reset();
    if(!f.texture(result,img.w,img.h,DXGI_FORMAT_R8G8B8A8_UNORM)||
       !f.run(cs.finish.Get(),img.w,img.h,true,&result,nullptr,&display)||!f.download(bins))return false;
    display.reset();
    for(int channel=0;channel<4;channel++){
        uint64_t n=0;
        for(int i=0;i<256;i++)n+=bins[channel*256+i];
        if(n!=size_t(img.w)*img.h)return false;
    }
    memcpy(img.histR,bins,1024);memcpy(img.histG,bins+256,1024);
    memcpy(img.histB,bins+512,1024);memcpy(img.histL,bins+768,1024);
    if(!f.output(result,img,opt.interop==gpu.device)||f.cancelled())return false;
    img.directCompute=true;img.quality=p.xt?90:full?opt.quality:91;
    processMs=std::chrono::duration<double,std::milli>(t1-t0).count();
    displayMs=std::chrono::duration<double,std::milli>(Clock::now()-t1).count();
    out=std::move(image);
    return true;
} catch(...){return false;}
