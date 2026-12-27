// Exercise the bundled CRX line reader without any camera files.
// Build separately with the bundled LibRaw include path and static library.
#include "src/decoders/crx.cpp"
#include <cstdio>

int main(){
    constexpr int width=257;
    unsigned rng=1234;
    auto randomWord=[&](){
        rng ^= rng<<13; rng ^= rng>>17; rng ^= rng<<5;
        return rng;
    };
    for(int trial=0;trial<4096;++trial){
        CrxBandParam p{};
        int32_t prev[width+2]{}, decoded[width+2]{}, ks[width]{};
        int32_t expected[width+2]{}, pred[width]{};
        p.subbandWidth=width;
        p.lineBuf0=prev; p.lineBuf1=decoded; p.lineBuf2=ks;
        auto& stream=p.bitStream;
        unsigned count=0;
        auto put=[&](unsigned value,int n){
            for(int b=n-1;b>=0;--b,++count)
                stream.mdatBuf[count/8] |= ((value>>b)&1u) << (7-count%8);
        };
        for(auto& k:ks)k=randomWord()%16;
        if(trial%3)for(auto& v:prev)v=1;
        unsigned k=p.kParam=trial%16;
        for(int i=0;i<width;++i){
            bool run=i+1<width && !(prev[i+1]|prev[i+2]|expected[i]);
            if(run)put(0,1); // zero-length run, followed by a nonzero residual
            unsigned z=(randomWord()%5) ? randomWord()%9 : randomWord()%42;
            if(i==0)z=(trial/16)%42;
            if(z>0)count+=z;
            put(1,1);
            unsigned symbol;
            if(z>=41){
                symbol=randomWord()&0x1fffffu;
                put(symbol,21);
            }else{
                unsigned suffix=randomWord()&((1u<<k)-1);
                symbol=(z<<k)|suffix;
                put(suffix,k);
            }
            unsigned v=symbol+unsigned(run);
            expected[i+1]=v&1 ? -int(v/2)-1 : int(v/2);
            // Reference recurrence uses the decoded value, not a prefix table.
            unsigned quotient=symbol>>k;
            k=k-(symbol<((1u<<k)>>1))+(quotient>2)+(quotient>5);
            if(i+1<width && unsigned(ks[i+1])>k+1)++k;
            if(k>15)k=15;
            pred[i]=int(k);
        }
        stream.curBufSize=(count+7)/8;
        int rc=trial&1 ? crxDecodeLineNoRefPrevLine(&p) : crxDecodeLineNoRefPrevLineBody(&p);
        if(rc || stream.curPos*8-stream.bitsLeft!=count || unsigned(p.kParam)!=k ||
           memcmp(ks,pred,sizeof ks) || memcmp(decoded,expected,sizeof decoded)){
            fprintf(stderr,"Mismatch trial %d\n",trial);
            return 1;
        }
    }
    // Single-symbol zero residual. Include all orderings and ties of
    // the upper-left, top and left samples in the original predictor.
    CrxBandParam p{};
    int32_t prev[2]{}, out[2]{};
    p.lineBuf0=prev;
    for(int a=-16;a<=16;++a)for(int b=-16;b<=16;++b)for(int c=-16;c<=16;++c){
        prev[0]=a;prev[1]=b;out[0]=c;
        p.lineBuf1=out;
        p.kParam=0;
        p.bitStream.bitData=uint64_t(1)<<63;
        p.bitStream.bitsLeft=1;
        int pred[4]={c+(b-a),c+(b-a),c,b};
        int index=(((a<c)^(b<a))<<1)+((c<b)^(b<a));
        crxDecodeSymbolL1(&p,1,0);
        if(out[1]!=pred[index])return 2;
    }
    printf("35937 predictor triples match\n");
    printf("4096 rows, %d symbols, residuals, K and bit positions match\n",4096*width);
}
