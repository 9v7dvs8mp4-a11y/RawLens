// Compare the grouped decoder to the separate magnitude, sign and
// dequantization functions on reproducible, mixed-width coefficient groups.
#include "src/decoders/nikon_he/nikon_he_coefficient_decode.h"
#include "src/decoders/nikon_he/nikon_he_dequantize.h"
#include <random>
#include <cstdio>
using namespace nikon_he;
int main(){
    std::mt19937 rng(245);
    constexpr int groups=64;
    for(int gt=0;gt<16;++gt)for(int round=0;round<1024;++round){
        uint8_t levels[groups],data[512],sign[64];
        for(auto& v:levels)v=rng()%16;
        for(auto& v:data)v=round==0?0:rng();
        for(auto& v:sign)v=rng();
        BitReader bits(data,sizeof data),flags(sign,sizeof sign);
        BitReader b=bits,f=flags;
        int32_t ref[4*groups],out[4*groups];
        unpack_coefficient_magnitudes(bits,levels,gt,groups,ref);
        apply_sign_bits(flags,ref,4*groups);
        bool zero=unpack_sign_and_dequantize(b,f,levels,gt,groups,out);
        bool expected=true;
        for(int k=0;k<4*groups;++k){
            auto v=dequantize_coefficient(ref[k],levels[k/4],gt);
            if(v!=out[k])return 1;
            expected&=v==0;
        }
        if(expected!=zero || bits.read_bits(24)!=b.read_bits(24) ||
           flags.read_bits(24)!=f.read_bits(24))return 2;
    }
    puts("PASS 1048576 groups, 4194304 coefficients");
}
