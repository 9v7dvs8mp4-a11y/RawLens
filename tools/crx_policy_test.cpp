// Standalone test. Include the decoder so the checks use its private SIMD helpers.
#include "../src/prefetch_policy.h"
#include "../third_party/LibRaw-0.22.3/src/decoders/crx.cpp"
#include <cstdio>
#include <random>

int main(){
    PrefetchPolicy p;
    constexpr uint64_t frame=180000000;
    for(int i=0;i<10;i++){p.decoded(140,55);p.step(65,true,false);}
    int burst=p.depth(6);
    for(int i=0;i<20;i++)p.step(320,true,true);
    if(burst<=p.depth(6) || p.depth(1)!=1)return 1;
    p.memory(500000000,0,0,frame);
    if(p.depth(6)!=1)return 2;
    p.memory(1600000000,0,0,frame);
    if(p.depth(6)!=1)return 3;
    p.memory(4000000000,0,0,frame);
    if(p.depth(6)<=1)return 4;
    p.memory(4000000000,8000000000,7900000000,frame);
    if(p.depth(6)!=1)return 5;
    p.memory(4000000000,8000000000,6000000000,frame);
    p.step(20,false,false);
    if(p.depth(6)!=6)return 6;
    puts("prefetch cadence, hit ratio, RAM, VRAM, recovery, reversal OK");
#ifdef RL_X64_CRX
    std::mt19937 rng(233);
    auto sample=[&](){return int(rng()%1000001)-500000;};
    for(int t=0;t<10000;t++){
        int32_t lo[4],hi[5],out[9];
        for(auto &x:lo)x=sample();
        for(auto &x:hi)x=sample();
        int prev=out[0]=sample();
        rlLift4(out,lo,hi);
        for(int i=0;i<4;i++){
            int even=lo[i]-((hi[i]+hi[i+1]+2)>>2);
            if(out[2*i+2]!=even || out[2*i+1]!=hi[i]+((even+prev)>>1))return 7;
            prev=even;
        }
    }
    puts("10000 SSE2 inverse lifting blocks OK");
    if(!__builtin_cpu_supports("avx2"))return 0;
    for(int shift=0;shift<=2;shift++)for(int n=1;n<=257;n++){
        int32_t src[257],out[258]={};
        uint32_t q[257];
        for(int i=0;i<n;i++){src[i]=sample();q[i]=rng()%65536;}
        int base=sample();
        unsigned mult=rng()%1024;
        int done=rlQuant8(out,src,q,n,shift,base,mult);
        if(done!=n/8*8 || out[done])return 8;
        for(int i=0;i<done;i++){
            int k=base+((q[i>>shift]*mult)>>3);
            unsigned scale=std::clamp(k,1,0x168000);
            if(unsigned(out[i])!=scale*unsigned(src[i]))return 9;
        }
    }
    puts("771 AVX2 inverse quantization cases OK");
#endif
}
