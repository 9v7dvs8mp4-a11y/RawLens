// RawLens extension for the bundled LibRaw. SPDX-License-Identifier: LGPL-2.1-only
#pragma once
#include "rawlens_job.h"
#include <vector>
#include <memory>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
namespace rawlens_nef {
struct Prefix { short delta; uint8_t length,tail; };
inline uint32_t peek(const uint8_t* input, size_t offset){
    const uint8_t* p=input+(offset>>3);
    return ((uint32_t(p[0])<<24)|(uint32_t(p[1])<<16)|(p[2]<<8)|p[3])<<(offset&7);
}
// The first complete symbol after a cut starts within [cut,cut+longest).
// Follow every possible parse until all have the same next boundary.
// Never guess a restart point. On failure use LibRaw's sequential reader.
inline size_t converge(const uint8_t* src,size_t cut,const Prefix* lut,unsigned longest){
    uint32_t paths=(1u<<longest)-1;
    for(unsigned i=0;i<16384;++i){
        if(paths==1)return cut+i;
        if(paths&1)paths|=1u<<lut[peek(src,cut+i)>>19].length;
        paths>>=1;
    }
    return 0;
}
inline bool unpack(const uint8_t* src,size_t bytes,const uint16_t* codes,
                   const uint16_t* curveTable,const uint16_t initial[2][2],
                   unsigned limit,int w,int h,uint16_t* dest){
    Prefix lut[8192];
    unsigned longest=0,shortest=32;
    for(unsigned k=0;k<8192;++k){
        unsigned symbol=codes[1+(k>>(13-codes[0]))];
        unsigned n=symbol&15,used=(symbol>>8)+n;
        if(!used||used>24)return false;
        shortest=std::min(used,shortest);longest=std::max(used,longest);
        int v=((k<<11)>>(24-used))&((1u<<n)-1);
        if(n&&v<(1<<(n-1)))v-=(1<<n)-1;
        lut[k]={short(v),uint8_t(used),uint8_t(used>13?used-13:0)};
    }
    constexpr size_t block=256*1024;
    int count=int(bytes/block);
    if(count<2||shortest<5)return false;
    const auto ticket=rawlens_job::current();
    std::vector<size_t> cuts(count+1),sizes(count),starts(count+1);
    cuts[count]=bytes*8;
    std::atomic<bool> ok{true};
#pragma omp parallel for schedule(static)
    for(int k=1;k<count;++k){
        cuts[k]=converge(src,size_t(k)*block*8,lut,longest);
        if(!cuts[k])ok.store(false,std::memory_order_relaxed);
    }
    if(!ok||ticket.stale())return false;
    // Recycle residual storage after a wave of complete rows. One short
    // fragment may cross a wave boundary. Keep it in a separate row.
    const int wave=std::min(count,std::min(32,4*omp_get_max_threads()));
    const size_t stride=(block*8+16384)/shortest+1;
    // The final block includes the tail and can be almost two blocks long.
    std::unique_ptr<int16_t[]> deltas(new int16_t[stride*(wave+1)]);
    std::vector<int16_t> carry(w);
    struct Row {int k; uint16_t first[2];};
    std::vector<Row> rows(h);
    uint16_t pred[2][2];std::memcpy(pred,initial,sizeof pred);
    int y0=0;
    for(int first=0;first<count;first+=wave){
      int last=std::min(first+wave,count);
      auto chunk=[&](int k){return k<first?carry.data():deltas.get()+(k-first)*stride;};
#pragma omp parallel for schedule(dynamic,1)
      for(int k=first;k<last;k+=2){
        if(ticket.stale())continue;
        // Interleave two independently synchronized Huffman streams. A
        // lookup in one stream can overlap the dependent load in the other.
        auto step=[&](size_t &bit,size_t end,int16_t *&p){
            uint32_t word=peek(src,bit);
            const Prefix e=lut[word>>19];
            bit+=e.length;
            if(bit<=end)*p++=int16_t(e.delta+int((word&0x7ffffu)>>(19-e.tail)));
        };
        auto decodeTail=[&](int j,size_t bit,int16_t *p){
            size_t end=cuts[j+1];
            while(bit<end)step(bit,end,p);
            if(j+1<count&&bit!=end)ok.store(false,std::memory_order_relaxed);
            sizes[j]=size_t(p-chunk(j));
        };
        size_t left=cuts[k],mid=cuts[k+1];
        auto pa=chunk(k);
        if(k+1<last){
            size_t right=mid,end=cuts[k+2];
            auto pb=chunk(k+1);
            while(left<mid && right<end){
                step(left,mid,pa);
                step(right,end,pb);
            }
            decodeTail(k+1,right,pb);
        }
        decodeTail(k,left,pa);
      }
      if(ticket.stale()||!ok)return false;
      for(int k=first;k<last;++k)starts[k+1]=starts[k]+sizes[k];
      int y1=int(std::min(size_t(h),starts[last]/w));
      int slot=first>0?first-1:0;
      for(int y=y0;y<y1;++y){
          size_t off=size_t(y)*w;
          for(int c=0;c<2;++c,++off){
              while(off>=starts[slot+1])++slot;
              uint16_t val=pred[y&1][c]+=chunk(slot)[off-starts[slot]];
              if(val>=limit)return false;
              rows[y].first[c]=val;
          }
          rows[y].k=slot;
      }
#pragma omp parallel for schedule(static)
      for(int y=y0;y<y1;++y){
          if(ticket.stale())continue;
          int k=rows[y].k;
          auto out=dest+size_t(y)*w;
          uint16_t hval[2]={rows[y].first[0],rows[y].first[1]};
          out[0]=curveTable[hval[0]];out[1]=curveTable[hval[1]];
          for(int x=2;x<w;){
              size_t off=size_t(y)*w+x;
              while(off>=starts[k+1])++k;
              auto p=chunk(k)+(off-starts[k]);
              int stop=x+int(std::min(size_t(w-x),starts[k+1]-off));
              for(;x<stop;++x){
                  uint16_t v=hval[x&1]+=*p++;
                  if(v>=limit){ok.store(false,std::memory_order_relaxed);v=0;}
                  out[x]=curveTable[v];
              }
          }
      }
      if(!ok||ticket.stale())return false;
      if(y1==h)return true;
      size_t next=size_t(y1)*w;
      // Fall back on degenerate block sizes rather than reading stale data.
      if(next<starts[last-1])return false;
      std::memcpy(carry.data(),chunk(last-1)+(next-starts[last-1]),
                  (starts[last]-next)*sizeof(int16_t));
      starts[last-1]=next;
      y0=y1;
    }
    return false;
}
}
