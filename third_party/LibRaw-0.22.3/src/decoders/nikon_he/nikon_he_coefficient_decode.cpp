/* -*- C++ -*-
 * File: nikon_he_coefficient_decode.cpp
 * Copyright (C) 2026 Dmitri Sotnikov
 *
   Nikon HE coefficient magnitude/sign decode implementation

LibRaw is free software; you can redistribute it and/or modify
it under the terms of the one of two licenses as you choose:

1. GNU LESSER GENERAL PUBLIC LICENSE version 2.1
   (See file LICENSE.LGPL provided in LibRaw distribution archive for details).

2. COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL) Version 1.0
   (See file LICENSE.CDDL provided in LibRaw distribution archive for details).

 */

// Nikon HE coefficient decode — implementation.
//
// See nikon_he_coefficient_decode.h for the public API.

#include "nikon_he_coefficient_decode.h"
#include "nikon_he_dequantize.h"

namespace nikon_he {

static inline void unpack_one_nibble(int32_t m[4], uint32_t nibble) {
    m[0] = (m[0] << 1) | static_cast<int32_t>((nibble >> 3) & 1u);
    m[1] = (m[1] << 1) | static_cast<int32_t>((nibble >> 2) & 1u);
    m[2] = (m[2] << 1) | static_cast<int32_t>((nibble >> 1) & 1u);
    m[3] = (m[3] << 1) | static_cast<int32_t>( nibble       & 1u);
}

void unpack_coefficient_magnitudes(
    BitReader& data_reader,
    const uint8_t* gcli_values,
    int gtli,
    int num_groups,
    int32_t* coefficients_out) {

    for (int g = 0; g < num_groups; ++g) {
        const int num_bitplanes = static_cast<int>(gcli_values[g]) - gtli;
        int32_t* dst = coefficients_out + g * 4;
        if (num_bitplanes <= 0) {
            dst[0] = dst[1] = dst[2] = dst[3] = 0;
            continue;
        }

        int32_t m[4] = {0, 0, 0, 0};
        int bp = 0;
        while (bp + 8 <= num_bitplanes) {
            uint32_t bits = data_reader.read_bits(32);
            for (int k = 0; k < 8; ++k) {
                unpack_one_nibble(m, bits >> 28);
                bits <<= 4;
            }
            bp += 8;
        }
        for (; bp < num_bitplanes; ++bp) {
            unpack_one_nibble(m, data_reader.read_bits(4));
        }

        dst[0] = m[0] << gtli;
        dst[1] = m[1] << gtli;
        dst[2] = m[2] << gtli;
        dst[3] = m[3] << gtli;
    }
}

void apply_sign_bits(
    BitReader& sign_reader,
    int32_t* coefficients,
    int coefficient_count) {

    for (int i = 0; i < coefficient_count; ++i) {
        if (coefficients[i] == 0) {
            continue;
        }
        if (sign_reader.read_bits(1) == 1) {
            coefficients[i] = -coefficients[i];
        }
    }
}

// RawLens: transpose two four-coefficient bit planes into four 16-bit
// lanes. Reading a whole group also avoids refilling after each nibble.
namespace {
struct PlaneTable {
    uint64_t pair[256]{};
    unsigned char count[16]{},signs[16][16]{};
    constexpr PlaneTable(){
        for(int i=0;i<256;++i)
            for(int c=0;c<4;++c)
                pair[i]|=uint64_t(((i>>(3-c))&1)|(((i>>(7-c))&1)<<1))<<(16*c);
        for(int mask=0;mask<16;++mask){
            for(int c=0;c<4;++c)count[mask]+=(mask>>c)&1;
            for(int bits=0;bits<16;++bits){
                int n=count[mask];
                for(int c=0;c<4;++c)
                    if(mask&(1<<c))signs[mask][bits]|=((bits>>--n)&1)<<c;
            }
        }
    }
};
constexpr PlaneTable planes{};
}

bool unpack_sign_and_dequantize(
    BitReader& data_reader,
    BitReader& sign_reader,
    const uint8_t* gcli_values,
    int gtli,
    int num_groups,
    int32_t* coefficients_out) {

    bool all_zero = true;
    for (int g = 0; g < num_groups; ++g) {
        const int gcli = static_cast<int>(gcli_values[g]);
        const int num_bitplanes = gcli - gtli;
        int32_t* dst = coefficients_out + g * 4;
        if (num_bitplanes <= 0) {
            dst[0] = dst[1] = dst[2] = dst[3] = 0;
            continue;
        }

        if(num_bitplanes>15){
            // Invalid group: consume the same bit planes and sign bits.
            unsigned present=0;
            for(int i=0;i<num_bitplanes;++i)present|=data_reader.read_bits(4);
            if(present)sign_reader.read_bits(planes.count[present]);
            dst[0]=dst[1]=dst[2]=dst[3]=0;
            continue;
        }
        uint64_t m=0;
        int n=num_bitplanes;
        // The common 1..4 planes need one read and at most two table loads.
        if(n<=4){
            unsigned b=data_reader.read_bits(n*4);
            m=planes.pair[b&255];
            if(n>2)m|=planes.pair[b>>8]<<2;
            n=0;
        }
        while(n>0){
            const int chunk=n>8?n-8:n;
            unsigned bits=data_reader.read_bits(4*chunk);
            for(int shift=(chunk-1)/2*8;shift>=0;shift-=8)
                m=(m<<2)|planes.pair[(bits>>shift)&255];
            n-=chunk;
        }
        // Magnitudes have at most 15 bits so adding 0x7fff cannot
        // overflow any lane. Gather the four nonzero bits in lane order.
        uint64_t nz=((m+0x7fff7fff7fff7fffULL)>>15)&0x0001000100010001ULL;
        unsigned mask=unsigned((nz*0x0001000200040008ULL)>>48);
        unsigned signs=mask?planes.signs[mask][sign_reader.read_bits(planes.count[mask])]:0;
        all_zero&=!mask;
        const uint32_t scale=kMidpointScaleTable[num_bitplanes-1];
        for(int c=0;c<4;++c){
            const uint32_t magnitude=uint16_t(m>>(16*c));
            const int32_t v=((magnitude*scale)>>(16-gtli))<<kW4Shift;
            int32_t neg=-int32_t((signs>>c)&1);
            dst[c]=(v^neg)-neg;
        }
    }
    return all_zero;
}

}  // namespace nikon_he
