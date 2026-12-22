// RawLens CUDA decode pipeline.
// Compiled to PTX at build time with NVRTC (sm_120), no CUDA headers needed.
// Replicates LibRaw 0.22.3: adjust_bl + copy_bayer inline black subtraction,
// scale_colors, pre_interpolate (G2 -> G1), AHD demosaic, blend_highlights,
// convert_to_rgb, then the viewer's percentile tone curve + dither to BGRA.
//
// All pixel kernels are gather-style (no tiles); the numerical formulas match
// the reference tiles at every output pixel in [5, H-6] x [5, W-6].

__device__ __forceinline__ int fc_of(unsigned int filters, int r, int c) {
    int shift = ((((r << 1) & 14) | (c & 1)) << 1);
    return (int)((filters >> shift) & 3u);
}

__device__ __forceinline__ int clip16(int v) {
    return v < 0 ? 0 : (v > 65535 ? 65535 : v);
}

__device__ __forceinline__ int ulim(int x, int a, int b) {
    int lo = a < b ? a : b;
    int hi = a < b ? b : a;
    return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ int imin2(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax2(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned int umin2(unsigned int a, unsigned int b) {
    return a < b ? a : b;
}
__device__ __forceinline__ unsigned int umax2(unsigned int a, unsigned int b) {
    return a > b ? a : b;
}

// ---------------------------------------------------------------- black + dmax
struct Mosaic6 { unsigned char c[36]; };
extern "C" __global__ void k_sub(const unsigned short *raw, int pitch2, int left,
                                 int top, int W, int H, unsigned int filters,
                                 int cb0, int cb1, int cb2, int cb3,
                                 unsigned short *bayer, unsigned int *dmax, Mosaic6 pattern) {
    __shared__ unsigned int shmax[256];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int m = 0;
    if (x < W && y < H) {
        int cc = filters==9 ? pattern.c[(y%6)*6+x%6] : fc_of(filters, y, x);
        int black = cc == 0 ? cb0 : (cc == 1 ? cb1 : (cc == 2 ? cb2 : cb3));
        int v = (int)raw[(y + top) * pitch2 + (x + left)];
        if (v > black) {
            v -= black;
            m = (unsigned int)v;
        } else {
            v = 0;
        }
        bayer[y * W + x] = (unsigned short)v;
    }
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    shmax[tid] = m;
    __syncthreads();
    for (int s = (blockDim.x * blockDim.y) >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            unsigned int o = shmax[tid + s];
            if (o > shmax[tid]) shmax[tid] = o;
        }
        __syncthreads();
    }
    if (tid == 0 && shmax[0]) atomicMax(dmax, shmax[0]);
}

// ------------------------------------------------------------------- WB scaling
extern "C" __global__ void k_scale(unsigned short *bayer, int W, int H,
                                   unsigned int filters, float s0, float s1,
                                   float s2, float s3, Mosaic6 pattern) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int i = y * W + x;
    int cc = filters==9 ? pattern.c[(y%6)*6+x%6] : fc_of(filters, y, x);
    float sm = cc == 0 ? s0 : (cc == 1 ? s1 : (cc == 2 ? s2 : s3));
    bayer[i] = (unsigned short)clip16((int)((float)bayer[i] * sm));
}

// ---------------------------------------------------- CFA structural pre-filter
// 去马赛克之前的 CFA 结构自适应降噪：每个位点用上下左右 4 个同色邻点
// （间隔 2 的 Bayer 同色网格）做加权平均。权重的差值尺度取该通道的噪声
// 估计 sig，邻域差值在噪声带内（真实平坦区）时近似等权平均，噪声方差
// 明显下降；差值超出噪声（真实纹理/边缘）时权重迅速衰减，并用 5 点散布
// 门控整体混合量，避免让去马赛克看到被抹平的细节。只作用于解码输入，
// 不是显示层的降噪/模糊。
extern "C" __global__ void k_cfa(const unsigned short *src,
                                 unsigned short *dst, int W, int H,
                                 unsigned int filters, float sigR, float sigG,
                                 float sigB, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = y * W + x;
    float v0 = (float)src[p];
    // 所有跳过滤波的位点都必须把源样本原样写到目标。读写分离后目标缓冲
    // 在未写入处是未初始化数据，直接 return 会让图像边界和饱和邻域变成
    // 随机花屏（原地滤波时缓冲区本来就是原值，才没有暴露）。
    if (x < 2 || x >= W - 2 || y < 2 || y >= H - 2) {
        dst[p] = src[p];
        return;
    }
    int c = fc_of(filters, y, x);
    float sig = c == 0 ? sigR : (c == 2 ? sigB : sigG);
    // 饱和像素及其邻域不参与：高光混合依赖 R/G/B 的通道比例，改动单通道
    // 会在镜面高光上产生品红/绿色边。先看 8 个紧邻样本，再看 4 个同色邻点。
    if (v0 >= 65000.0f) {
        dst[p] = src[p];
        return;
    }
    {
        int hot = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            const unsigned short *r = src + p + dy * W;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx | dy) hot += (r[dx] >= 65000);
            }
        }
        if (hot) {
            dst[p] = src[p];
            return;
        }
    }
    int q[4];
    q[0] = p - 2;
    q[1] = p + 2;
    q[2] = p - 2 * W;
    q[3] = p + 2 * W;
    const float inv = 1.0f / (2.0f * sig * sig);
    // 中心样本权重恒为 1：既让平坦区等价于 5 点平均（降噪更充分），又保证
    // 四邻权重全部下溢为 0 时 sw 不为 0（否则 0/0 得到 NaN，写回 0 会在
    // 镜面高光上留下品红噪点）。
    float sw = 1.0f, sv = v0, mn = v0, mx = v0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = (float)src[q[i]];
        if (v >= 65000.0f) {
            dst[p] = src[p];
            return;
        }
        float d = v - v0;
        float w = __expf(-d * d * inv);
        sw += w;
        sv += w * v;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    // 5 点散布门控：纯噪声下散布通常 < 3.2 sig；单像素亮斑/暗斑（散布远超
    // 噪声）不参与混合，避免在细边缘上抹出彩色边。
    float ds = fmaxf((mx - mn) - 3.2f * sig, 0.0f);
    float gate = __expf(-ds * ds / (2.0f * sig * sig));
    float out = v0 + alpha * gate * (sv / sw - v0);
    dst[p] = (unsigned short)clip16((int)(out + 0.5f));
}

// ------------------------------------------------------------ AHD green H / V
extern "C" __global__ void k_green(const unsigned short *bayer, int W, int H,
                                   unsigned int filters, unsigned short *gH,
                                   unsigned short *gV) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 2 || x >= W - 2 || y < 2 || y >= H - 2) return;
    if (fc_of(filters, y, x) == 1) return;
    int i = y * W + x;
    int c0 = (int)bayer[i];
    int l = (int)bayer[i - 1];
    int r = (int)bayer[i + 1];
    int v = ((l + c0 + r) * 2 - (int)bayer[i - 2] - (int)bayer[i + 2]) >> 2;
    gH[i] = (unsigned short)ulim(v, l, r);
    int u = (int)bayer[i - W];
    int d = (int)bayer[i + W];
    v = ((u + c0 + d) * 2 - (int)bayer[i - 2 * W] - (int)bayer[i + 2 * W]) >> 2;
    gV[i] = (unsigned short)ulim(v, u, d);
}

// ------------------------------------------- AHD R/B interpolation + CIELAB
extern "C" __global__ void k_rgb_lab(const unsigned short *bayer,
                                     const unsigned short *gdir,
                                     unsigned short *pr, unsigned short *pg,
                                     unsigned short *pb, short *l0, short *l1,
                                     short *l2, int W, int H,
                                     unsigned int filters, float x00, float x01,
                                     float x02, float x10, float x11, float x12,
                                     float x20, float x21, float x22,
                                     const float *cbrt) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 3 || x >= W - 3 || y < 3 || y >= H - 3) return;
    int i = y * W + x;
    int fc = fc_of(filters, y, x);
    int R, G, B;
    if (fc == 1) {
        int cd = fc_of(filters, y + 1, x);
        int t1 = 2 - cd;
        int ctr = (int)bayer[i];
        int v1 = ctr + (((int)bayer[i - 1] + (int)bayer[i + 1] -
                         (int)gdir[i - 1] - (int)gdir[i + 1]) >> 1);
        int v2 = ctr + (((int)bayer[i - W] + (int)bayer[i + W] -
                         (int)gdir[i - W] - (int)gdir[i + W]) >> 1);
        int cA = clip16(v1);
        int cB = clip16(v2);
        G = ctr;
        if (t1 == 0) {
            R = cA;
            B = cB;
        } else {
            R = cB;
            B = cA;
        }
    } else {
        int oc = 2 - fc;
        int v = (int)gdir[i] +
                (((int)bayer[i - W - 1] + (int)bayer[i - W + 1] +
                  (int)bayer[i + W - 1] + (int)bayer[i + W + 1] -
                  (int)gdir[i - W - 1] - (int)gdir[i - W + 1] -
                  (int)gdir[i + W - 1] - (int)gdir[i + W + 1] + 1) >> 2);
        v = clip16(v);
        G = (int)gdir[i];
        if (oc == 0) {
            R = v;
            B = (int)bayer[i];
        } else {
            R = (int)bayer[i];
            B = v;
        }
    }
    pr[i] = (unsigned short)R;
    pg[i] = (unsigned short)G;
    pb[i] = (unsigned short)B;

    // Reproduce GCC's FMA-contracted evaluation of LibRaw::cielab exactly
    // (libraw.a is built with -march=x86-64-v3 -ffp-contract=fast).
    float fx = 0.5f;
    fx = __fmaf_rn(x00, (float)R, fx);
    fx = __fmaf_rn(x01, (float)G, fx);
    fx = __fmaf_rn(x02, (float)B, fx);
    float fy = 0.5f;
    fy = __fmaf_rn(x10, (float)R, fy);
    fy = __fmaf_rn(x11, (float)G, fy);
    fy = __fmaf_rn(x12, (float)B, fy);
    float fz = 0.5f;
    fz = __fmaf_rn(x20, (float)R, fz);
    fz = __fmaf_rn(x21, (float)G, fz);
    fz = __fmaf_rn(x22, (float)B, fz);
    float cx = cbrt[clip16((int)fx)];
    float cy = cbrt[clip16((int)fy)];
    float cz = cbrt[clip16((int)fz)];
    l0[i] = (short)(64.0f * __fmaf_rn(116.0f, cy, -16.0f));
    l1[i] = (short)(32000.0f * (cx - cy));
    l2[i] = (short)(12800.0f * (cy - cz));
}

// ---------------------------------------------------- AHD homogeneity maps
extern "C" __global__ void k_homo(const short *h0, const short *h1,
                                  const short *h2, const short *v0,
                                  const short *v1, const short *v2, int W,
                                  int H, unsigned short *homo) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) return;
    int i = y * W + x;
    const short *L0[2];
    const short *L1[2];
    const short *L2[2];
    L0[0] = h0;
    L0[1] = v0;
    L1[0] = h1;
    L1[1] = v1;
    L2[0] = h2;
    L2[1] = v2;
    int dx[4];
    int dy[4];
    dx[0] = -1;
    dy[0] = 0;
    dx[1] = 1;
    dy[1] = 0;
    dx[2] = 0;
    dy[2] = -1;
    dx[3] = 0;
    dy[3] = 1;
    unsigned int ld[2][4];
    unsigned int ab[2][4];
    for (int d = 0; d < 2; d++) {
        for (int k = 0; k < 4; k++) {
            int j = i + dy[k] * W + dx[k];
            int t = (int)L0[d][i] - (int)L0[d][j];
            if (t < 0) t = -t;
            ld[d][k] = (unsigned int)t;
            int a = (int)L1[d][i] - (int)L1[d][j];
            int b = (int)L2[d][i] - (int)L2[d][j];
            unsigned int aa = (unsigned int)(a * a);
            unsigned int bb = (unsigned int)(b * b);
            ab[d][k] = aa + bb;
        }
    }
    unsigned int leps = umin2(umax2(ld[0][0], ld[0][1]), umax2(ld[1][2], ld[1][3]));
    unsigned int abeps = umin2(umax2(ab[0][0], ab[0][1]), umax2(ab[1][2], ab[1][3]));
    int hm0 = 0, hm1 = 0;
    for (int k = 0; k < 4; k++) {
        if (ld[0][k] <= leps && ab[0][k] <= abeps) hm0++;
        if (ld[1][k] <= leps && ab[1][k] <= abeps) hm1++;
    }
    homo[i] = (unsigned short)(hm0 | (hm1 << 8));
}

// --------------------------------------------- highlight blend (3 channels)
__device__ __forceinline__ void blend_rgb(int clip, float p0, float p1,
                                          float p2, int &R, int &G, int &B) {
    if (R <= clip && G <= clip && B <= clip) return;
    float cam0[3];
    float cam1[3];
    cam0[0] = (float)R;
    cam0[1] = (float)G;
    cam0[2] = (float)B;
    cam1[0] = (float)(R < clip ? R : clip);
    cam1[1] = (float)(G < clip ? G : clip);
    cam1[2] = (float)(B < clip ? B : clip);
    float lab0[3];
    float lab1[3];
    lab0[0] = 0.0f + (float)(int)(1.0f * cam0[0]) + (float)(int)(1.0f * cam0[1]) +
              (float)(int)(1.0f * cam0[2]);
    lab0[1] = 0.0f + (float)(int)(1.7320508f * cam0[0]) +
              (float)(int)(-1.7320508f * cam0[1]) + (float)(int)(0.0f * cam0[2]);
    lab0[2] = 0.0f + (float)(int)(-1.0f * cam0[0]) +
              (float)(int)(-1.0f * cam0[1]) + (float)(int)(2.0f * cam0[2]);
    lab1[0] = 0.0f + (float)(int)(1.0f * cam1[0]) + (float)(int)(1.0f * cam1[1]) +
              (float)(int)(1.0f * cam1[2]);
    lab1[1] = 0.0f + (float)(int)(1.7320508f * cam1[0]) +
              (float)(int)(-1.7320508f * cam1[1]) + (float)(int)(0.0f * cam1[2]);
    lab1[2] = 0.0f + (float)(int)(-1.0f * cam1[0]) +
              (float)(int)(-1.0f * cam1[1]) + (float)(int)(2.0f * cam1[2]);
    float sum0 = lab0[1] * lab0[1] + lab0[2] * lab0[2];
    float sum1 = lab1[1] * lab1[1] + lab1[2] * lab1[2];
    float chratio = sqrtf(sum1 / sum0);
    lab0[1] *= chratio;
    lab0[2] *= chratio;
    float c0 = lab0[0] + 0.8660254f * lab0[1] - 0.5f * lab0[2];
    float c1 = lab0[0] - 0.8660254f * lab0[1] - 0.5f * lab0[2];
    float c2 = lab0[0] + lab0[2];
    R = (int)(c0 / 3.0f) & 0xFFFF;
    G = (int)(c1 / 3.0f) & 0xFFFF;
    B = (int)(c2 / 3.0f) & 0xFFFF;
}

// --------------------------------- border ring (<5px): 3x3 CFA averages
extern "C" __global__ void k_border(const unsigned short *bayer, int W, int H,
                                    unsigned int filters, float p0, float p1,
                                    float p2, int clip, float m00, float m01,
                                    float m02, float m10, float m11, float m12,
                                    float m20, float m21, float m22,
                                    unsigned short *orR, unsigned short *orG,
                                    unsigned short *orB) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    if (x >= 5 && x < W - 5 && y >= 5 && y < H - 5) return;
    int sum[3];
    int cnt[3];
    sum[0] = sum[1] = sum[2] = 0;
    cnt[0] = cnt[1] = cnt[2] = 0;
    for (int yy = y - 1; yy <= y + 1; yy++) {
        if (yy < 0 || yy >= H) continue;
        for (int xx = x - 1; xx <= x + 1; xx++) {
            if (xx < 0 || xx >= W) continue;
            int c = fc_of(filters, yy, xx);
            sum[c] += (int)bayer[yy * W + xx];
            cnt[c]++;
        }
    }
    int f = fc_of(filters, y, x);
    int i = y * W + x;
    int R = (f == 0 || cnt[0] == 0) ? (int)bayer[i] : sum[0] / cnt[0];
    int G = (f == 1 || cnt[1] == 0) ? (int)bayer[i] : sum[1] / cnt[1];
    int B = (f == 2 || cnt[2] == 0) ? (int)bayer[i] : sum[2] / cnt[2];
    blend_rgb(clip, p0, p1, p2, R, G, B);
    orR[i] = (unsigned short)clip16((int)(m00 * (float)R + m01 * (float)G + m02 * (float)B));
    orG[i] = (unsigned short)clip16((int)(m10 * (float)R + m11 * (float)G + m12 * (float)B));
    orB[i] = (unsigned short)clip16((int)(m20 * (float)R + m21 * (float)G + m22 * (float)B));
}

// ------------------------------- combine + blend + color matrix (interior)
extern "C" __global__ void k_finish(const unsigned short *hr,
                                    const unsigned short *hg,
                                    const unsigned short *hb,
                                    const unsigned short *vr,
                                    const unsigned short *vg,
                                    const unsigned short *vb,
                                    const unsigned short *homo, int W, int H,
                                    float p0, float p1, float p2, int clip,
                                    float m00, float m01, float m02, float m10,
                                    float m11, float m12, float m20, float m21,
                                    float m22, unsigned short *orR,
                                    unsigned short *orG, unsigned short *orB) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 5 || x >= W - 5 || y < 5 || y >= H - 5) return;
    int i = y * W + x;
    int hm0 = 0, hm1 = 0;
    for (int yy = y - 1; yy <= y + 1; yy++) {
        for (int xx = x - 1; xx <= x + 1; xx++) {
            unsigned short v = homo[yy * W + xx];
            hm0 += v & 255;
            hm1 += v >> 8;
        }
    }
    int R, G, B;
    if (hm0 == hm1) {
        R = ((int)hr[i] + (int)vr[i]) >> 1;
        G = ((int)hg[i] + (int)vg[i]) >> 1;
        B = ((int)hb[i] + (int)vb[i]) >> 1;
    } else if (hm1 > hm0) {
        R = (int)vr[i];
        G = (int)vg[i];
        B = (int)vb[i];
    } else {
        R = (int)hr[i];
        G = (int)hg[i];
        B = (int)hb[i];
    }
    blend_rgb(clip, p0, p1, p2, R, G, B);
    orR[i] = (unsigned short)clip16((int)(m00 * (float)R + m01 * (float)G + m02 * (float)B));
    orG[i] = (unsigned short)clip16((int)(m10 * (float)R + m11 * (float)G + m12 * (float)B));
    orB[i] = (unsigned short)clip16((int)(m20 * (float)R + m21 * (float)G + m22 * (float)B));
}

// =====================================================================
// GPU DHT (port of LibRaw 0.22.3 dht_demosaic.cpp for 3-colour Bayer)
// nraw is kept in three padded float planes: 4-pixel border, init 0.5.
// ndir is padded as well, so border reads see zeros like LibRaw's calloc.
// =====================================================================

__device__ __forceinline__ float dht_dist(float c1, float c2) {
    return c1 > c2 ? c1 / c2 : c2 / c1;
}

__device__ __forceinline__ float dht_over(float ec, float base) {
    float s = base * 0.4f;
    float o = ec - base;
    return base + sqrtf(s * (o + s)) - s;
}

__device__ __forceinline__ float dht_under(float ec, float base) {
    float s = base * 0.6f;
    float o = base - ec;
    return base - sqrtf(s * (o + s)) + s;
}

__device__ __forceinline__ const float *dht_plane(const float *r,
                                                 const float *g,
                                                 const float *b, int c) {
    return c == 0 ? r : (c == 1 ? g : b);
}

// Initialise padded planes: 0.5 everywhere, CFA value where non-zero.
extern "C" __global__ void k_dht_init(const unsigned short *bayer, int W,
                                      int H, unsigned int filters, int PW,
                                      float *rr, float *gg, float *bb) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    int PH = H + 8;
    if (px >= PW || py >= PH) return;
    int p = py * PW + px;
    rr[p] = 0.5f;
    gg[p] = 0.5f;
    bb[p] = 0.5f;
    int x = px - 4, y = py - 4;
    if (x < 0 || x >= W || y < 0 || y >= H) return;
    int c = fc_of(filters, y, x);
    if (c == 3) c = 1;
    float v = (float)bayer[y * W + x];
    if (v == 0.0f) return;
    if (c == 0)
        rr[p] = v;
    else if (c == 1)
        gg[p] = v;
    else
        bb[p] = v;
}

// Per-channel min/max of the WB-scaled CFA data (max in [0..3], min in [4..7]).
extern "C" __global__ void k_cfa_stats(const unsigned short *bayer, int W,
                                       int H, unsigned int filters,
                                       unsigned int *stats) {
    __shared__ unsigned int smx[3][256];
    __shared__ unsigned int smn[3][256];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int mx[3] = {0u, 0u, 0u};
    unsigned int mn[3] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    if (x < W && y < H) {
        int c = fc_of(filters, y, x);
        if (c > 2) c = 1; // filters2 已合并 G2，这里仅防御
        unsigned int v = bayer[y * W + x];
        if (v) {
            mx[c] = v;
            mn[c] = v;
        }
    }
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        smx[k][tid] = mx[k];
        smn[k][tid] = mn[k];
    }
    __syncthreads();
    for (int s = (blockDim.x * blockDim.y) >> 1; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                unsigned int a = smx[k][tid + s];
                if (a > smx[k][tid]) smx[k][tid] = a;
                unsigned int b = smn[k][tid + s];
                if (b < smn[k][tid]) smn[k][tid] = b;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (smx[k][0]) atomicMax(&stats[k], smx[k][0]);
            if (smn[k][0] != 0xFFFFFFFFu) atomicMin(&stats[4 + k], smn[k][0]);
        }
    }
}

// Hot-pixel detection (LibRaw hide_hots). Writes HOT flag and replacement
// into hotVal; the caller applies them in a second kernel, so neighbours
// are always read from the untouched original data.
extern "C" __global__ void k_dht_hots(const float *rr, const float *gg,
                                      const float *bb, int W, int H,
                                      unsigned int filters, int PW,
                                      unsigned char *ndir, float *hotVal) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    int i = y * W + x;
    int c = fc_of(filters, y, x);
    if (c == 3) c = 1;
    const float *P = dht_plane(rr, gg, bb, c);

    const float *Q = nullptr;
    const float *R = nullptr;
    float gx1, gx2, gy1, gy2;
    if (c != 1) {
        Q = gg;
        R = gg;
        gx1 = gg[p + 1];
        gx2 = gg[p - 1];
        gy1 = gg[p + PW];
        gy2 = gg[p - PW];
    } else {
        int js = fc_of(filters, y, 0) & 1;
        int kc = fc_of(filters, y, js);
        if (kc == 3) kc = 1;
        Q = dht_plane(rr, gg, bb, kc);
        R = dht_plane(rr, gg, bb, kc ^ 2);
        gx1 = Q[p + 1];
        gx2 = Q[p - 1];
        gy1 = R[p + PW];
        gy2 = R[p - PW];
    }
    float cv = P[p];
    float vx1 = P[p + 2], vx2 = P[p - 2];
    float vy1 = P[p + 2 * PW], vy2 = P[p - 2 * PW];
    bool hi = cv > vx1 && cv > vx2 && cv > vy1 && cv > vy2 && cv > gx1 &&
              cv > gx2 && cv > gy1 && cv > gy2;
    bool lo = cv < vx1 && cv < vx2 && cv < vy1 && cv < vy2 && cv < gx1 &&
              cv < gx2 && cv < gy1 && cv < gy2;
    if (!hi && !lo) return;
    float avg = 0;
#pragma unroll
    for (int dy = -2; dy <= 2; dy += 2)
#pragma unroll
        for (int dx = -2; dx <= 2; dx += 2) {
            if (dx == 0 && dy == 0) continue;
            avg += P[p + dy * PW + dx];
        }
    avg *= 0.125f;
    if (dht_dist(cv, avg) <= 64.0f) return;

    float dv, dh;
    if (c != 1) {
        dv = dht_dist(P[p - 2 * PW] * gg[p - PW], P[p + 2 * PW] * gg[p + PW]);
        dh = dht_dist(P[p - 2] * gg[p - 1], P[p + 2] * gg[p + 1]);
    } else {
        dv = dht_dist(gg[p - 2 * PW] * R[p - PW], gg[p + 2 * PW] * R[p + PW]);
        dh = dht_dist(gg[p - 2] * Q[p - 1], gg[p + 2] * Q[p + 1]);
    }
    ndir[p] |= 64;
    hotVal[i] = dv > dh ? (vx1 + vx2) * 0.5f : (vy1 + vy2) * 0.5f;
}

extern "C" __global__ void k_dht_hots_apply(const float *hotVal,
                                            unsigned char *ndir, int W, int H,
                                            unsigned int filters, int PW,
                                            float *rr, float *gg, float *bb) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    if (!(ndir[p] & 64)) return;
    int c = fc_of(filters, y, x);
    if (c == 3) c = 1;
    float v = hotVal[y * W + x];
    if (c == 0)
        rr[p] = v;
    else if (c == 1)
        gg[p] = v;
    else
        bb[p] = v;
}

__device__ __forceinline__ int dht_hv_grb(const float *P, const float *G, int p, int PW) {
    float hv1 = 2.0f * G[p - PW] / (P[p - 2 * PW] + P[p]);
    float hv2 = 2.0f * G[p + PW] / (P[p + 2 * PW] + P[p]);
    float kv = dht_dist(hv1, hv2) *
               dht_dist(P[p] * P[p], P[p - 2 * PW] * P[p + 2 * PW]);
    kv *= kv;
    kv *= kv;
    kv *= kv;
    float dv = kv * dht_dist(G[p - 3 * PW] * G[p + 3 * PW],
                             G[p - PW] * G[p + PW]);
    float hh1 = 2.0f * G[p - 1] / (P[p - 2] + P[p]);
    float hh2 = 2.0f * G[p + 1] / (P[p + 2] + P[p]);
    float kh = dht_dist(hh1, hh2) * dht_dist(P[p] * P[p], P[p - 2] * P[p + 2]);
    kh *= kh;
    kh *= kh;
    kh *= kh;
    float dh = kh * dht_dist(G[p - 3] * G[p + 3], G[p - 1] * G[p + 1]);
    float e = dht_dist(dh, dv);
    return dh < dv ? (e > 256.0f ? 3 : 2) : (e > 256.0f ? 5 : 4);
}

__device__ __forceinline__ int dht_hv_rbg(const float *P, const float *Q, const float *G, int p,
                                          int PW) {
    float hv1 = 2.0f * Q[p - PW] / (G[p - 2 * PW] + G[p]);
    float hv2 = 2.0f * Q[p + PW] / (G[p + 2 * PW] + G[p]);
    float kv = dht_dist(hv1, hv2) *
               dht_dist(G[p] * G[p], G[p - 2 * PW] * G[p + 2 * PW]);
    kv *= kv;
    kv *= kv;
    kv *= kv;
    float dv = kv * dht_dist(Q[p - 3 * PW] * Q[p + 3 * PW],
                             Q[p - PW] * Q[p + PW]);
    float hh1 = 2.0f * P[p - 1] / (G[p - 2] + G[p]);
    float hh2 = 2.0f * P[p + 1] / (G[p + 2] + G[p]);
    float kh = dht_dist(hh1, hh2) * dht_dist(G[p] * G[p], G[p - 2] * G[p + 2]);
    kh *= kh;
    kh *= kh;
    kh *= kh;
    float dh = kh * dht_dist(P[p - 3] * P[p + 3], P[p - 1] * P[p + 1]);
    float e = dht_dist(dh, dv);
    return dh < dv ? (e > 256.0f ? 3 : 2) : (e > 256.0f ? 5 : 4);
}

extern "C" __global__ void k_dht_hv_dirs(const float *rr, const float *gg,
                                         const float *bb, int W, int H,
                                         unsigned int filters, int PW,
                                         unsigned char *ndir) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    int js = fc_of(filters, y, 0) & 1;
    int kc = fc_of(filters, y, js);
    if (kc == 3) kc = 1;
    int d;
    if ((x & 1) == js)
        d = dht_hv_grb(dht_plane(rr, gg, bb, kc), gg, p, PW);
    else
        d = dht_hv_rbg(dht_plane(rr, gg, bb, kc),
                       dht_plane(rr, gg, bb, kc ^ 2), gg, p, PW);
    ndir[p] |= (unsigned char)d;
}

extern "C" __global__ void k_dht_refine_hv(unsigned char *ndir, int W, int H,
                                           int PW, int pass) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    if ((x & 1) != ((y & 1) ^ pass)) return;
    int p = (y + 4) * PW + (x + 4);
    unsigned int d = ndir[p];
    if (d & 1) return;
    int nv = (ndir[p - PW] & 4) + (ndir[p + PW] & 4) +
             (ndir[p - 1] & 4) + (ndir[p + 1] & 4);
    int nh = (ndir[p - PW] & 2) + (ndir[p + PW] & 2) +
             (ndir[p - 1] & 2) + (ndir[p + 1] & 2);
    bool codir = (d & 4) ? ((ndir[p - PW] & 4) || (ndir[p + PW] & 4))
                         : ((ndir[p - 1] & 2) || (ndir[p + 1] & 2));
    nv /= 4;
    nh /= 2;
    if ((d & 4) && (nh > 2 && !codir)) {
        d &= ~4u;
        d |= 2u;
    }
    if ((d & 2) && (nv > 2 && !codir)) {
        d &= ~2u;
        d |= 4u;
    }
    ndir[p] = (unsigned char)d;
}

extern "C" __global__ void k_dht_refine_ihv(const unsigned char *src,
                                            unsigned char *dst, int W, int H,
                                            int PW) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    unsigned int d = src[p];
    if (!(d & 1)) {
        int nv = (src[p - PW] & 4) + (src[p + PW] & 4) + (src[p - 1] & 4) +
                 (src[p + 1] & 4);
        int nh = (src[p - PW] & 2) + (src[p + PW] & 2) + (src[p - 1] & 2) +
                 (src[p + 1] & 2);
        nv /= 4;
        nh /= 2;
        if ((d & 4) && nh > 3) {
            d &= ~4u;
            d |= 2u;
        }
        if ((d & 2) && nv > 3) {
            d &= ~2u;
            d |= 4u;
        }
    }
    dst[p] = (unsigned char)d;
}

extern "C" __global__ void k_dht_greens(float *rr, float *gg, float *bb, int W,
                                        int H, unsigned int filters, int PW,
                                        const unsigned char *ndir, float chmin1,
                                        float chmax1,float floorG) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    int c = fc_of(filters, y, x);
    if (c == 3) c = 1;
    if (c == 1) return;
    float *P = (c == 0) ? rr : bb;
    int dx, dy, dx2, dy2;
    float h1, h2;
    if (ndir[p] & 4) {
        dx = dx2 = 0;
        dy = -1;
        dy2 = 1;
        h1 = 2.0f * gg[p - PW] / (P[p - 2 * PW] + P[p]);
        h2 = 2.0f * gg[p + PW] / (P[p + 2 * PW] + P[p]);
    } else {
        dy = dy2 = 0;
        dx = 1;
        dx2 = -1;
        h1 = 2.0f * gg[p + 1] / (P[p + 2] + P[p]);
        h2 = 2.0f * gg[p - 1] / (P[p - 2] + P[p]);
    }
    float b1 = 1.0f / dht_dist(P[p], P[p + (dy * 2) * PW + dx * 2]);
    float b2 = 1.0f / dht_dist(P[p], P[p + (dy2 * 2) * PW + dx2 * 2]);
    b1 *= b1;
    b2 *= b2;
    float eg = P[p] * (b1 * h1 + b2 * h2) / (b1 + b2);
    float mn = fminf(gg[p + dy * PW + dx], gg[p + dy2 * PW + dx2]) / 1.2f;
    float mx = fmaxf(gg[p + dy * PW + dx], gg[p + dy2 * PW + dx2]) * 1.2f;
    if (eg < mn)
        eg = dht_under(eg, mn);
    else if (eg > mx)
        eg = dht_over(eg, mx);
    // Keep measured spatial detail in dense textures. Estimate the G/P
    // ratio from matched Bayer neighbourhoods only when BOTH axes vary.
    float l=gg[p-1],r=gg[p+1],u=gg[p-PW],d=gg[p+PW],v=P[p];
    float L=P[p-2],R=P[p+2],U=P[p-2*PW],D=P[p+2*PW];
    float ax=fabsf(l-r)+fabsf(2*v-L-R);
    float ay=fabsf(u-d)+fabsf(2*v-U-D);
    float activity=fminf(ax,ay);
    float gate=48.f+floorG*.65f+.11f*(l+r+u+d);
    if(activity>gate && x>=2 && y>=2 && x<W-2 && y<H-2){
        float corners=P[p-2*PW-2]+P[p-2*PW+2]+P[p+2*PW-2]+P[p+2*PW+2];
        float ps=4*v+2*(L+R+U+D)+corners;
        float gs=2*(l+r+u+d)+gg[p-2*PW-1]+gg[p-2*PW+1]+gg[p+2*PW-1]+gg[p+2*PW+1]
                +gg[p-PW-2]+gg[p-PW+2]+gg[p+PW-2]+gg[p+PW+2];
        float k=fminf(1.f,(activity-gate)/(gate+1.f));
        float balance=fminf(gs,ps)/fmaxf(1.f,fmaxf(gs,ps));
        k*=fminf(1.f,fmaxf(0.f,(balance-.42f)*3.f));
        eg+=k*(v*(gs+32.f)/(ps+32.f)-eg);
    }else if(floorG>0.f){
        float ref=.32f*floorG;
        float energy=fmaxf(ax,ay);
        float k=ref*ref/(ref*ref+energy*energy);
        eg+=k*(.25f*(l+r+u+d)-eg);
    }
    if (eg > chmax1)
        eg = chmax1;
    else if (eg < chmin1)
        eg = chmin1;
    gg[p] = eg;
}

__device__ __forceinline__ int dht_diag_grb(const float *P, const float *G, int p, int PW) {
    float hlu = G[p - PW - 1] / P[p - PW - 1];
    float hrd = G[p + PW + 1] / P[p + PW + 1];
    float dlurd = dht_dist(hlu, hrd) *
                  dht_dist(G[p - PW - 1] * G[p + PW + 1],
                           G[p] * G[p]);
    float hru = G[p - PW + 1] / P[p - PW + 1];
    float hld = G[p + PW - 1] / P[p + PW - 1];
    float druld = dht_dist(hru, hld) *
                  dht_dist(G[p - PW + 1] * G[p + PW - 1],
                           G[p] * G[p]);
    float e = dht_dist(dlurd, druld);
    return druld < dlurd ? (e > 1.4f ? 40 : 32)
                         : (e > 1.4f ? 24 : 16);
}

__device__ __forceinline__ int dht_diag_rbg(const float *G, int p, int PW) {
    float dlurd = dht_dist(G[p - PW - 1] * G[p + PW + 1],
                           G[p] * G[p]);
    float druld = dht_dist(G[p - PW + 1] * G[p + PW - 1],
                           G[p] * G[p]);
    float e = dht_dist(dlurd, druld);
    return druld < dlurd ? (e > 1.4f ? 40 : 32)
                         : (e > 1.4f ? 24 : 16);
}

extern "C" __global__ void k_dht_diag_dirs(const float *rr, const float *gg,
                                           const float *bb, int W, int H,
                                           unsigned int filters, int PW,
                                           unsigned char *ndir) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    int js = fc_of(filters, y, 0) & 1;
    int kc = fc_of(filters, y, js);
    if (kc == 3) kc = 1;
    int d;
    if ((x & 1) == js)
        d = dht_diag_grb(dht_plane(rr, gg, bb, kc ^ 2), gg, p, PW);
    else
        d = dht_diag_rbg(gg, p, PW);
    ndir[p] |= (unsigned char)d;
}

extern "C" __global__ void k_dht_refine_idiag(const unsigned char *src,
                                              unsigned char *dst, int W, int H,
                                              int PW) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    unsigned int d = src[p];
    if (!(d & 8)) {
        int nv = (src[p - PW] & 16) + (src[p + PW] & 16) +
                 (src[p - 1] & 16) + (src[p + 1] & 16) +
                 (src[p - PW - 1] & 16) + (src[p - PW + 1] & 16) +
                 (src[p + PW - 1] & 16) + (src[p + PW + 1] & 16);
        int nh = (src[p - PW] & 32) + (src[p + PW] & 32) +
                 (src[p - 1] & 32) + (src[p + 1] & 32) +
                 (src[p - PW - 1] & 32) + (src[p - PW + 1] & 32) +
                 (src[p + PW - 1] & 32) + (src[p + PW + 1] & 32);
        nv /= 16;
        nh /= 32;
        if ((d & 16) && nh > 7) {
            d &= ~16u;
            d |= 32u;
        }
        if ((d & 32) && nv > 7) {
            d &= ~32u;
            d |= 16u;
        }
    }
    dst[p] = (unsigned char)d;
}

// Bayer colour difference interpolation is well-conditioned near black.
// Only reference sensor sites of the missing channel, never inferred ones.
__device__ __forceinline__ float dht_missing(float ratio,const float* P,const float* G,
                                           int p,int a,int b,float floorG){
    if(floorG<=0.f)return ratio;
    float ga=G[p-a],gb=G[p+a],gc=G[p-b],gd=G[p+b];
    float delta=.25f*(P[p-a]-ga+P[p+a]-gb+P[p-b]-gc+P[p+b]-gd);
    float ref=.75f*floorG*(1.f+.00012f*G[p]);
    float span=fmaxf(fmaxf(ga,gb),fmaxf(gc,gd))-fminf(fminf(ga,gb),fminf(gc,gd));
    float edge=fmaxf(span,2.f*fabsf(G[p]-.25f*(ga+gb+gc+gd)));
    float k=ref*ref/(ref*ref+edge*edge);
    return ratio+k*(G[p]+delta-ratio);
}

// DHT's 20% excursion limit can turn a neutral bright line into a coloured
// one if its neighbours are both dark. Relax only for agreeing *measured*
// colour ratios, never for clipped / near-black references.
__device__ __forceinline__ float dht_line(float base,const float* P,const float* G,
                                         int p,int offset){
    float a=G[p-offset],b=G[p+offset];
    float x=P[p-offset],y=P[p+offset];
    float peak=fmaxf(a,b),low=fminf(a,b);
    if(low<128.f||peak>62000.f||G[p]>62000.f||x>62000.f||y>62000.f)return base;
    float v=G[p],contrast=fmaxf(v-peak,low-v);
    if(contrast<.10f*peak)return base;
    float r=x/a,s=y/b;
    float err=fabsf(r-s)+.14f*fabsf(r+s-2.f);
    float k=fminf(1.f,fmaxf(0.f,1.15f-5.f*err));
    k*=fminf(1.f,(contrast/peak-.10f)*4.f);
    return base+k*(v*(x+y)/(a+b)-base);
}

extern "C" __global__ void k_dht_rbdiag(float *rr, float *gg, float *bb, int W,
                                        int H, unsigned int filters, int PW,
                                        const unsigned char *ndir, float chmin0,
                                        float chmax0, float chmin2,
                                        float chmax2,float floorG) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    int js = fc_of(filters, y, 0) & 1;
    if ((x & 1) != js) return;
    int uc = fc_of(filters, y, x);
    if (uc == 3) uc = 1;
    if (uc == 1) return;
    int cl = uc ^ 2;
    float *P = (cl == 0) ? rr : bb;
    int dx, dy, dx2, dy2;
    if (ndir[p] & 16) {
        dx = -1;
        dx2 = 1;
        dy = -1;
        dy2 = 1;
    } else {
        dx = -1;
        dx2 = 1;
        dy = 1;
        dy2 = -1;
    }
    int n1 = p + dy * PW + dx;
    int n2 = p + dy2 * PW + dx2;
    float g1 = 1.0f / dht_dist(gg[p], gg[n1]);
    float g2 = 1.0f / dht_dist(gg[p], gg[n2]);
    g1 *= g1 * g1;
    g2 *= g2 * g2;
    float eg = gg[p] * (g1 * P[n1] / gg[n1] + g2 * P[n2] / gg[n2]) /
               (g1 + g2);
    float mn = fminf(P[n1], P[n2]) / 1.2f;
    float mx = fmaxf(P[n1], P[n2]) * 1.2f;
    if (eg < mn)
        eg = dht_under(eg, mn);
    else if (eg > mx)
        eg = dht_over(eg, mx);
    eg=dht_missing(eg,P,gg,p,PW-1,PW+1,floorG);
    eg=dht_line(eg,P,gg,p,n1-p);
    float lo = cl == 0 ? chmin0 : chmin2;
    float hi = cl == 0 ? chmax0 : chmax2;
    if (eg > hi)
        eg = hi;
    else if (eg < lo)
        eg = lo;
    P[p] = eg;
}

extern "C" __global__ void k_dht_rbhv(float *rr, float *gg, float *bb, int W,
                                      int H, unsigned int filters, int PW,
                                      const unsigned char *ndir, float chmin0,
                                      float chmax0, float chmin2,
                                      float chmax2,float floorG) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    int js = fc_of(filters, y, 0) & 1;
    if ((x & 1) == js) return;
    int dx, dy, dx2, dy2;
    if (ndir[p] & 4) {
        dx = dx2 = 0;
        dy = -1;
        dy2 = 1;
    } else {
        dy = dy2 = 0;
        dx = 1;
        dx2 = -1;
    }
    int n1 = p + dy * PW + dx;
    int n2 = p + dy2 * PW + dx2;
    float g1 = 1.0f / dht_dist(gg[p], gg[n1]);
    float g2 = 1.0f / dht_dist(gg[p], gg[n2]);
    g1 *= g1;
    g2 *= g2;
    float eg_r = gg[p] * (g1 * rr[n1] / gg[n1] + g2 * rr[n2] / gg[n2]) /
                 (g1 + g2);
    float eg_b = gg[p] * (g1 * bb[n1] / gg[n1] + g2 * bb[n2] / gg[n2]) /
                 (g1 + g2);
    float mnr = fminf(rr[n1], rr[n2]) / 1.2f;
    float mxr = fmaxf(rr[n1], rr[n2]) * 1.2f;
    float mnb = fminf(bb[n1], bb[n2]) / 1.2f;
    float mxb = fmaxf(bb[n1], bb[n2]) * 1.2f;
    if (eg_r < mnr)
        eg_r = dht_under(eg_r, mnr);
    else if (eg_r > mxr)
        eg_r = dht_over(eg_r, mxr);
    if (eg_b < mnb)
        eg_b = dht_under(eg_b, mnb);
    else if (eg_b > mxb)
        eg_b = dht_over(eg_b, mxb);
    int rs=fc_of(filters,y,x^1)==0?1:PW;
    int bs=rs==1?PW:1;
    eg_r=dht_missing(eg_r,rr,gg,p,rs,rs,floorG);
    eg_b=dht_missing(eg_b,bb,gg,p,bs,bs,floorG);
    eg_r=dht_line(eg_r,rr,gg,p,rs);
    eg_b=dht_line(eg_b,bb,gg,p,bs);
    if (eg_r > chmax0)
        eg_r = chmax0;
    else if (eg_r < chmin0)
        eg_r = chmin0;
    if (eg_b > chmax2)
        eg_b = chmax2;
    else if (eg_b < chmin2)
        eg_b = chmin2;
    rr[p] = eg_r;
    bb[p] = eg_b;
}

// Restore hot pixels, blend highlights and convert to sRGB output planes.
extern "C" __global__ void k_dht_finish(const float *rr, const float *gg,
                                        const float *bb,
                                        const unsigned short *bayer,
                                        const unsigned char *ndir, int W,
                                        int H, unsigned int filters, int PW,
                                        float p0, float p1, float p2, int clip,
                                        float m00, float m01, float m02,
                                        float m10, float m11, float m12,
                                        float m20, float m21, float m22,
                                        unsigned short *orR,
                                        unsigned short *orG,
                                        unsigned short *orB) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    int i = y * W + x;
    int c = fc_of(filters, y, x);
    if (c == 3) c = 1;
    float fr = rr[p], fg = gg[p], fb = bb[p];
    if (ndir[p] & 64) {
        float v = (float)bayer[i];
        if (c == 0)
            fr = v;
        else if (c == 1)
            fg = v;
        else
            fb = v;
    }
    int R = (int)fr, G = (int)fg, B = (int)fb;
    R = R < 0 ? 0 : (R > 65535 ? 65535 : R);
    G = G < 0 ? 0 : (G > 65535 ? 65535 : G);
    B = B < 0 ? 0 : (B > 65535 ? 65535 : B);
    blend_rgb(clip, p0, p1, p2, R, G, B);
    orR[i] = (unsigned short)clip16(
        (int)(m00 * (float)R + m01 * (float)G + m02 * (float)B));
    orG[i] = (unsigned short)clip16(
        (int)(m10 * (float)R + m11 * (float)G + m12 * (float)B));
    orB[i] = (unsigned short)clip16(
        (int)(m20 * (float)R + m21 * (float)G + m22 * (float)B));
}

// =====================================================================
// GPU RCD（Ratio Corrected Demosaicing）
// 依据 Luis Sanz Rodríguez 公开发表的方法描述独立实现，未复制参考代码。
// R/B 重建采用色差最小二乘模型：在水平窗口内累积 G/X 的一二阶矩，
// 拟合 X = a*G + b，再做残差修正、临界值平滑和加权合成。该结构参考
// RapidRAW / Furka Engine 公开的 WGSL 实现思路，CUDA 代码为独立编写。
// 平面沿用 DHT 的 4 像素 padding 布局，数值归一化到 [0,1]。
//
// 阶段：
//   1. 7 抽头高通过滤 [1,-3,-1,6,-1,-3,1] 在 3 个相邻位置求平方和，
//      得到垂直/水平粗糙度 V/H，d = V/(V+H)。
//   2. 3x3 高斯低通 L。
//   3. 绿色：N/S/W/E 四个比例校正估计，按方向梯度混合，再按 d 融合；
//      比例项分母使用随梯度衰减的 epsilon，平坦区更稳、边缘更利。
//   4. 绿色去棋盘：signed G 的 7x7 二项式低通，在 R/B 位置减去 2x，
//      限幅按 7x7 加权绿色电平计算。
//   5. R/B：分条带 rb_prepare -> stats -> coef -> average -> tentative
//      -> residual -> smooth -> out，scratch 为 10 个 vec4 平面。
// =====================================================================

__device__ __forceinline__ int rcd_p(int PW, int x, int y) {
    return (y + 4) * PW + (x + 4);
}

__device__ __forceinline__ int rcd_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// CFA 值（该位置实际测量的颜色）
__device__ __forceinline__ float rcd_cfa(const float *rr, const float *gg,
                                         const float *bb, unsigned int filters,
                                         int PW, int x, int y) {
    int p = (y + 4) * PW + (x + 4);
    int c = fc_of(filters, y, x);
    if (c == 3) c = 1;
    float v = c == 0 ? rr[p] : (c == 1 ? gg[p] : bb[p]);
    return v * (1.0f / 65535.0f);
}

// 指定通道的平面值（可能是插值结果）
__device__ __forceinline__ float rcd_ch(const float *rr, const float *gg,
                                        const float *bb, int PW, int x, int y,
                                        int c) {
    int p = (y + 4) * PW + (x + 4);
    float v = c == 0 ? rr[p] : (c == 1 ? gg[p] : bb[p]);
    return v * (1.0f / 65535.0f);
}

// 沿 (dx,dy) 方向的 7 抽头高通：1 -3 -1 6 -1 -3 1
__device__ __forceinline__ float rcd_hp7(const float *rr, const float *gg,
                                         const float *bb, unsigned int filters,
                                         int PW, int x, int y, int dx, int dy) {
    float m3 = rcd_cfa(rr, gg, bb, filters, PW, x - 3 * dx, y - 3 * dy);
    float m2 = rcd_cfa(rr, gg, bb, filters, PW, x - 2 * dx, y - 2 * dy);
    float m1 = rcd_cfa(rr, gg, bb, filters, PW, x - dx, y - dy);
    float c0 = rcd_cfa(rr, gg, bb, filters, PW, x, y);
    float p1 = rcd_cfa(rr, gg, bb, filters, PW, x + dx, y + dy);
    float p2 = rcd_cfa(rr, gg, bb, filters, PW, x + 2 * dx, y + 2 * dy);
    float p3 = rcd_cfa(rr, gg, bb, filters, PW, x + 3 * dx, y + 3 * dy);
    return m3 - 3.0f * m2 - m1 + 6.0f * c0 - p1 - 3.0f * p2 + p3;
}

__device__ __forceinline__ float rcd_sq(float v) { return v * v; }

// 夹紧坐标的 CFA 读取：边缘复制，避免 padding 哨兵值进入低通。
__device__ __forceinline__ float rcd_cfa_edge(const float *rr, const float *gg,
                                              const float *bb, unsigned int filters,
                                              int W, int H, int PW, int x, int y) {
    return rcd_cfa(rr, gg, bb, filters, PW, rcd_clampi(x, 0, W - 1),
                   rcd_clampi(y, 0, H - 1));
}

// 3x3 高斯低通，全图计算（绿色位置也会被 k_rcd_green 以 ±2 偏移读取）。
extern "C" __global__ void k_rcd_lpf(const float *rr, const float *gg,
                                     const float *bb, int W, int H,
                                     unsigned int filters, int PW,
                                     float *lpf) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float v = 0.25f * rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x, y) +
              0.125f * (rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x - 1, y) +
                        rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x + 1, y) +
                        rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x, y - 1) +
                        rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x, y + 1)) +
              0.0625f * (rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x - 1, y - 1) +
                         rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x + 1, y - 1) +
                         rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x - 1, y + 1) +
                         rcd_cfa_edge(rr, gg, bb, filters, W, H, PW, x + 1, y + 1));
    lpf[rcd_p(PW, x, y)] = v;
}

// 垂直/水平方向判别 d = V/(V+H)。边界留 3 像素（padding 足够）。
extern "C" __global__ void k_rcd_dir(const float *rr, const float *gg,
                                     const float *bb, int W, int H,
                                     unsigned int filters, int PW,
                                     float *dir) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 3 || x >= W - 3 || y < 3 || y >= H - 3) return;
    float vm = rcd_hp7(rr, gg, bb, filters, PW, x, y - 1, 0, 1);
    float v0 = rcd_hp7(rr, gg, bb, filters, PW, x, y, 0, 1);
    float vp = rcd_hp7(rr, gg, bb, filters, PW, x, y + 1, 0, 1);
    float hm = rcd_hp7(rr, gg, bb, filters, PW, x - 1, y, 1, 0);
    float h0 = rcd_hp7(rr, gg, bb, filters, PW, x, y, 1, 0);
    float hp = rcd_hp7(rr, gg, bb, filters, PW, x + 1, y, 1, 0);
    float V = fmaxf(rcd_sq(vm) + rcd_sq(v0) + rcd_sq(vp), 1e-10f);
    float Hh = fmaxf(rcd_sq(hm) + rcd_sq(h0) + rcd_sq(hp), 1e-10f);
    dir[rcd_p(PW, x, y)] = V / (V + Hh);
}

// 比例项自适应 epsilon：梯度接近平坦时取 1e-4，边缘时收窄到 1e-5。
__device__ __forceinline__ float rcd_cardinal_eps(float grad) {
    const float eps = 1e-5f;
    const float flat = eps + 1e-4f;
    const float edge = eps + 1e-3f;
    float u = (grad - flat) * (1.0f / (edge - flat));
    u = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
    return eps * (1.0f - u * u * (3.0f - 2.0f * u));
}

// 绿色插值（仅 R/B 位置）。
extern "C" __global__ void k_rcd_green(float *rr, float *gg, float *bb, int W,
                                       int H, unsigned int filters, int PW,
                                       const float *lpf, const float *dir) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) return;
    int c = fc_of(filters, y, x);
    if (c == 1 || c == 3) return;
    const float eps = 1e-5f;
    int p = rcd_p(PW, x, y);

    float dc = dir[p];
    float dn = 0.25f * (dir[p - PW - 1] + dir[p - PW + 1] + dir[p + PW - 1] +
                        dir[p + PW + 1]);
    float disc = (fabsf(0.5f - dc) < fabsf(0.5f - dn)) ? dn : dc;
    disc = disc < 0.0f ? 0.0f : (disc > 1.0f ? 1.0f : disc);

    float c0 = rcd_cfa(rr, gg, bb, filters, PW, x, y);
    float n1 = rcd_cfa(rr, gg, bb, filters, PW, x, y - 1);
    float s1 = rcd_cfa(rr, gg, bb, filters, PW, x, y + 1);
    float w1 = rcd_cfa(rr, gg, bb, filters, PW, x - 1, y);
    float e1 = rcd_cfa(rr, gg, bb, filters, PW, x + 1, y);
    float n2 = rcd_cfa(rr, gg, bb, filters, PW, x, y - 2);
    float s2 = rcd_cfa(rr, gg, bb, filters, PW, x, y + 2);
    float w2 = rcd_cfa(rr, gg, bb, filters, PW, x - 2, y);
    float e2 = rcd_cfa(rr, gg, bb, filters, PW, x + 2, y);
    float n3 = rcd_cfa(rr, gg, bb, filters, PW, x, y - 3);
    float s3 = rcd_cfa(rr, gg, bb, filters, PW, x, y + 3);
    float w3 = rcd_cfa(rr, gg, bb, filters, PW, x - 3, y);
    float e3 = rcd_cfa(rr, gg, bb, filters, PW, x + 3, y);
    float n4 = rcd_cfa(rr, gg, bb, filters, PW, x, y - 4);
    float s4 = rcd_cfa(rr, gg, bb, filters, PW, x, y + 4);
    float w4 = rcd_cfa(rr, gg, bb, filters, PW, x - 4, y);
    float e4 = rcd_cfa(rr, gg, bb, filters, PW, x + 4, y);

    float l0 = lpf[p];
    float ln2 = lpf[p - 2 * PW];
    float ls2 = lpf[p + 2 * PW];
    float lw2 = lpf[p - 2];
    float le2 = lpf[p + 2];

    float ng = eps + fabsf(n1 - s1) + fabsf(c0 - n2) + fabsf(n1 - n3) +
               fabsf(n2 - n4);
    float sg = eps + fabsf(s1 - n1) + fabsf(c0 - s2) + fabsf(s1 - s3) +
               fabsf(s2 - s4);
    float wg = eps + fabsf(w1 - e1) + fabsf(c0 - w2) + fabsf(w1 - w3) +
               fabsf(w2 - w4);
    float eg = eps + fabsf(e1 - w1) + fabsf(c0 - e2) + fabsf(e1 - e3) +
               fabsf(e2 - e4);

    float num = 2.0f * l0 + rcd_cardinal_eps(fmaxf(fmaxf(ng, sg), fmaxf(wg, eg)));
    float nEst = n1 * num / (eps + l0 + ln2);
    float sEst = s1 * num / (eps + l0 + ls2);
    float wEst = w1 * num / (eps + l0 + lw2);
    float eEst = e1 * num / (eps + l0 + le2);

    float vEst = (sg * nEst + ng * sEst) / (ng + sg);
    float hEst = (wg * eEst + eg * wEst) / (eg + wg);
    float g = disc * hEst + (1.0f - disc) * vEst;
    g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
    gg[p] = g * 65535.0f;
}

// 去棋盘：signed green 的水平 7 抽头二项式低通；同时保存电平。
extern "C" __global__ void k_rcd_debias_h(const float *gg, int W, int H,
                                          unsigned int filters, int PW,
                                          float *tmp) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 3 || x >= W - 3 || y < 2 || y >= H - 2) return;
    int p = rcd_p(PW, x, y);
    float v = 0.0f;
    float level = 0.0f;
    for (int k = -3; k <= 3; ++k) {
        int pk = p + k;
        float s = gg[pk] * (1.0f / 65535.0f);
        float a = fabsf(s);
        int cc = fc_of(filters, y, x + k);
        if (cc == 1 || cc == 3) s = -s;
        int w = k == -3 || k == 3 ? 1 : (k == -2 || k == 2 ? 6 : (k == -1 || k == 1 ? 15 : 20));
        v += (float)w * s;
        level += (float)w * a;
    }
    tmp[p] = v * (1.0f / 64.0f);
    tmp[(size_t)PW * (H + 8) + p] = level * (1.0f / 64.0f);
}

// 垂直方向完成 7x7 低通，并在 R/B 位置减去 2x；限幅按 7x7 加权电平。
extern "C" __global__ void k_rcd_debias_v(float *gg, int W, int H,
                                          unsigned int filters, int PW,
                                          const float *tmp) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 5 || x >= W - 5 || y < 5 || y >= H - 5) return;
    int c = fc_of(filters, y, x);
    if (c == 1 || c == 3) return;
    int p = rcd_p(PW, x, y);
    size_t np = (size_t)PW * (H + 8);
    float v = 0.0f;
    float level = 0.0f;
    for (int k = -3; k <= 3; ++k) {
        int w = k == -3 || k == 3 ? 1 : (k == -2 || k == 2 ? 6 : (k == -1 || k == 1 ? 15 : 20));
        int pk = p + k * PW;
        v += (float)w * tmp[pk];
        level += (float)w * tmp[np + pk];
    }
    float g = gg[p] * (1.0f / 65535.0f);
    float lim = 0.04f * fabsf(level) * (1.0f / 64.0f);
    float corr = 2.0f * v * (1.0f / 64.0f);
    if (corr > lim) corr = lim;
    if (corr < -lim) corr = -lim;
    g -= corr;
    g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
    gg[p] = g * 65535.0f;
}

// =====================================================================
// RCD R/B 重建：色差最小二乘 + 残差修正 + 边缘感知平滑。
// 分条带执行，scratch 为 10 个 float4 平面（160 B/px）：
//   plane 0: STATE / TENTATIVE
//   plane 1: STATE+1 / REFINED
//   plane 2..5: STATS；rb_average 之后 2..4 改存水平平均系数
//   plane 6..8: COEF；plane 6 在 rb_smooth 之后改存 SMOOTH
//   plane 9: CRIT
// =====================================================================
#define RB_RADIUS 4
#define RB_RUN 4
#define RB_PAIR 2
#define RB_AREA 81.0f
#define RB_EPS 1e-5f
#define RB_SHOT 1e-4f
#define RB_TINY 1e-20f

__constant__ float kRbGauss[11] = {
    0.00386592014f, 0.0285655008f, 0.135335283f, 0.411112291f,
    0.800737403f,   1.0f,          0.800737403f,  0.411112291f,
    0.135335283f,   0.0285655008f, 0.00386592014f};
__constant__ float kRbGaussTotal = 3.7592328f;

__device__ __forceinline__ int rb_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float4 f4add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 f4mul(float4 a, float f) {
    return make_float4(a.x * f, a.y * f, a.z * f, a.w * f);
}

__device__ __forceinline__ float4 rb_get(const float4 *s, int plane, int ps,
                                         int W, int y0, int y1, int x, int y) {
    int lx = rb_clampi(x, 0, W - 1);
    int ly = rb_clampi(y, y0, y1 - 1);
    return s[(size_t)plane * ps + (size_t)(ly - y0) * W + lx];
}

__device__ __forceinline__ void rb_put(float4 *s, int plane, int ps, int W,
                                       int y0, int y1, int x, int y, float4 v) {
    int lx = rb_clampi(x, 0, W - 1);
    int ly = rb_clampi(y, y0, y1 - 1);
    s[(size_t)plane * ps + (size_t)(ly - y0) * W + lx] = v;
}

// 去棋盘后的绿色平面（全局，带 4 像素 padding），归一化到 [0,1]。
__device__ __forceinline__ float rb_green(const float *gg, int PW, int W, int H,
                                          int x, int y) {
    int lx = rb_clampi(x, 0, W - 1);
    int ly = rb_clampi(y, 0, H - 1);
    return gg[(size_t)(ly + 4) * PW + (lx + 4)] * (1.0f / 65535.0f);
}

// 原始 CFA 值（只在非绿色位置调用）。
__device__ __forceinline__ float rb_pick(const float *rr, const float *bb,
                                         unsigned int filters, int PW, int W,
                                         int H, int x, int y) {
    int lx = rb_clampi(x, 0, W - 1);
    int ly = rb_clampi(y, 0, H - 1);
    int c = fc_of(filters, ly, lx);
    size_t p = (size_t)(ly + 4) * PW + (lx + 4);
    return (c == 0 ? rr[p] : bb[p]) * (1.0f / 65535.0f);
}

struct RbCoef {
    float a;
    float b;
    float w0;
    float w1;
    float w;
};

__device__ __forceinline__ RbCoef rb_color_coef(float4 s0, float4 s1) {
    RbCoef c;
    float n = fmaxf(s0.x, 1e-12f);
    float mg = s0.y / n;
    float mx = s0.z / n;
    c.a = (s1.y / n - mg * mx) /
          (s0.w / n - mg * mg + RB_EPS + RB_SHOT * mg);
    c.b = mx - c.a * mg;
    float a2 = s1.z / (s1.w + RB_EPS + RB_SHOT * 20.0f * s0.y);
    float b2 = mx - a2 * mg;
    float e = (s1.x - 2.0f * a2 * s1.y - 2.0f * b2 * s0.z +
               a2 * a2 * s0.w + 2.0f * a2 * b2 * s0.y + b2 * b2 * s0.x) / n;
    float wt = 1.0f / fmaxf(e, 1e-10f);
    c.w0 = wt * a2;
    c.w1 = wt * b2;
    c.w = wt;
    return c;
}

// 准备：在每个非绿色位置计算 G/X 的局部电平与拉普拉斯，存两片矩。
extern "C" __global__ void k_rcd_rb_prepare(
    const float *rr, const float *gg, const float *bb, unsigned int filters,
    int W, int H, int PW, float4 *scr, int ps, int y0, int y1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= y1) return;
    if (fc_of(filters, y, x) == 1) {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        rb_put(scr, 0, ps, W, y0, y1, x, y, z);
        rb_put(scr, 1, ps, W, y0, y1, x, y, z);
        return;
    }
    float g = rb_green(gg, PW, W, H, x, y);
    float px = rb_pick(rr, bb, filters, PW, W, H, x, y);
    float gm = rb_green(gg, PW, W, H, x - 2, y);
    float gp = rb_green(gg, PW, W, H, x + 2, y);
    float gu = rb_green(gg, PW, W, H, x, y - 2);
    float gd = rb_green(gg, PW, W, H, x, y + 2);
    float lg = 4.0f * g - gm - gp - gu - gd;
    float xm = rb_pick(rr, bb, filters, PW, W, H, x - 2, y);
    float xp = rb_pick(rr, bb, filters, PW, W, H, x + 2, y);
    float xu = rb_pick(rr, bb, filters, PW, W, H, x, y - 2);
    float xd = rb_pick(rr, bb, filters, PW, W, H, x, y + 2);
    float lx = 4.0f * px - xm - xp - xu - xd;
    rb_put(scr, 0, ps, W, y0, y1, x, y,
           make_float4(1.0f, g, px, g * g));
    rb_put(scr, 1, ps, W, y0, y1, x, y,
           make_float4(px * px, g * px, lg * lx, lg * lg));
}

// 水平 9 点窗口：分别累积红色位置和非红色位置的矩。
extern "C" __global__ void k_rcd_rb_stats(
    unsigned int filters, int W, int H, float4 *scr, int ps, int y0, int y1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= y1) return;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = r0, u0 = r0, u1 = r0;
    for (int s = -RB_RADIUS; s <= RB_RADIUS; ++s) {
        int q = rb_clampi(x + s, 0, W - 1);
        float4 a = rb_get(scr, 0, ps, W, y0, y1, q, y);
        float4 b = rb_get(scr, 1, ps, W, y0, y1, q, y);
        if (fc_of(filters, y, q) == 0) {
            r0 = f4add(r0, a);
            r1 = f4add(r1, b);
        } else {
            u0 = f4add(u0, a);
            u1 = f4add(u1, b);
        }
    }
    rb_put(scr, 2, ps, W, y0, y1, x, y, r0);
    rb_put(scr, 3, ps, W, y0, y1, x, y, r1);
    rb_put(scr, 4, ps, W, y0, y1, x, y, u0);
    rb_put(scr, 5, ps, W, y0, y1, x, y, u1);
}

__device__ __forceinline__ void rb_store_coef(float4 *scr, int ps, int W,
                                              int y0, int y1, int x, int y,
                                              float4 r0, float4 r1, float4 u0,
                                              float4 u1) {
    const float inv = 1.0f / RB_AREA;
    RbCoef rc = rb_color_coef(f4mul(r0, inv), f4mul(r1, inv));
    RbCoef bc = rb_color_coef(f4mul(u0, inv), f4mul(u1, inv));
    rb_put(scr, 6, ps, W, y0, y1, x, y, make_float4(rc.a, rc.b, bc.a, bc.b));
    rb_put(scr, 7, ps, W, y0, y1, x, y,
           make_float4(rc.w0, rc.w1, rc.w, bc.w0));
    rb_put(scr, 8, ps, W, y0, y1, x, y,
           make_float4(bc.w1, bc.w, 0.0f, 0.0f));
}

// 垂直 9 点窗口合并 stats，每线程输出相邻两行系数。
extern "C" __global__ void k_rcd_rb_coef(int W, int H, float4 *scr, int ps,
                                         int y0, int y1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + (blockIdx.y * blockDim.y + threadIdx.y) * RB_PAIR;
    if (x >= W || y >= y1) return;
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a0 = z, b0 = z, c0 = z, d0 = z;
    float4 a1 = z, b1 = z, c1 = z, d1 = z;
    for (int j = 0; j < 2 * RB_RADIUS + RB_PAIR; ++j) {
        int qy = y + j - RB_RADIUS;
        float4 a = rb_get(scr, 2, ps, W, y0, y1, x, qy);
        float4 b = rb_get(scr, 3, ps, W, y0, y1, x, qy);
        float4 c = rb_get(scr, 4, ps, W, y0, y1, x, qy);
        float4 d = rb_get(scr, 5, ps, W, y0, y1, x, qy);
        if (j <= 2 * RB_RADIUS) {
            a0 = f4add(a0, a);
            b0 = f4add(b0, b);
            c0 = f4add(c0, c);
            d0 = f4add(d0, d);
        }
        if (j >= 1 && j <= 2 * RB_RADIUS + 1) {
            a1 = f4add(a1, a);
            b1 = f4add(b1, b);
            c1 = f4add(c1, c);
            d1 = f4add(d1, d);
        }
    }
    rb_store_coef(scr, ps, W, y0, y1, x, y, a0, b0, c0, d0);
    if (y + 1 < y1)
        rb_store_coef(scr, ps, W, y0, y1, x, y + 1, a1, b1, c1, d1);
}

// 水平半径 4 平均系数，写回 STATS 平面（2..4）。
extern "C" __global__ void k_rcd_rb_average(int W, int H, float4 *scr, int ps,
                                            int y0, int y1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= y1) return;
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = s0, s2 = s0;
    for (int s = -RB_RADIUS; s <= RB_RADIUS; ++s) {
        s0 = f4add(s0, rb_get(scr, 6, ps, W, y0, y1, x + s, y));
        s1 = f4add(s1, rb_get(scr, 7, ps, W, y0, y1, x + s, y));
        s2 = f4add(s2, rb_get(scr, 8, ps, W, y0, y1, x + s, y));
    }
    rb_put(scr, 2, ps, W, y0, y1, x, y, s0);
    rb_put(scr, 3, ps, W, y0, y1, x, y, s1);
    rb_put(scr, 4, ps, W, y0, y1, x, y, s2);
}

__device__ __forceinline__ void rb_store_tentative(
    float4 *scr, int ps, int W, int y0, int y1, const float *gg, int PW, int H,
    int x, int y, float4 a, float4 b, float4 c) {
    if (y >= y1) return;
    float g = rb_green(gg, PW, W, H, x, y);
    rb_put(scr, 0, ps, W, y0, y1, x, y,
           make_float4((a.x * g + a.y) / RB_AREA, (b.x * g + b.y) / b.z,
                       (a.z * g + a.w) / RB_AREA, (b.w * g + c.x) / c.y));
}

// 垂直 13 点窗口合并平均系数，每线程输出相邻四行 tentative。
extern "C" __global__ void k_rcd_rb_tentative(
    const float *gg, int W, int H, int PW, float4 *scr, int ps, int y0, int y1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + (blockIdx.y * blockDim.y + threadIdx.y) * RB_RUN;
    if (x >= W || y >= y1) return;
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a0 = z, b0 = z, c0 = z;
    float4 a1 = z, b1 = z, c1 = z;
    float4 a2 = z, b2 = z, c2 = z;
    float4 a3 = z, b3 = z, c3 = z;
    for (int j = 0; j < 2 * RB_RADIUS + RB_RUN; ++j) {
        int qy = y + j - RB_RADIUS;
        float4 a = rb_get(scr, 2, ps, W, y0, y1, x, qy);
        float4 b = rb_get(scr, 3, ps, W, y0, y1, x, qy);
        float4 c = rb_get(scr, 4, ps, W, y0, y1, x, qy);
        if (j >= 0 && j <= 2 * RB_RADIUS) {
            a0 = f4add(a0, a);
            b0 = f4add(b0, b);
            c0 = f4add(c0, c);
        }
        if (j >= 1 && j <= 2 * RB_RADIUS + 1) {
            a1 = f4add(a1, a);
            b1 = f4add(b1, b);
            c1 = f4add(c1, c);
        }
        if (j >= 2 && j <= 2 * RB_RADIUS + 2) {
            a2 = f4add(a2, a);
            b2 = f4add(b2, b);
            c2 = f4add(c2, c);
        }
        if (j >= 3 && j <= 2 * RB_RADIUS + 3) {
            a3 = f4add(a3, a);
            b3 = f4add(b3, b);
            c3 = f4add(c3, c);
        }
    }
    rb_store_tentative(scr, ps, W, y0, y1, gg, PW, H, x, y, a0, b0, c0);
    rb_store_tentative(scr, ps, W, y0, y1, gg, PW, H, x, y + 1, a1, b1, c1);
    rb_store_tentative(scr, ps, W, y0, y1, gg, PW, H, x, y + 2, a2, b2, c2);
    rb_store_tentative(scr, ps, W, y0, y1, gg, PW, H, x, y + 3, a3, b3, c3);
}

// 3x3 邻域实测色差残差；同时生成用于置信度平滑的临界图。
extern "C" __global__ void k_rcd_rb_residual(
    const float *rr, const float *gg, const float *bb, unsigned int filters,
    int W, int H, int PW, float4 *scr, int ps, int y0, int y1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= y1) return;
    float4 resid = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float bx = 0.0f, by = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = x + dx, qy = y + dy;
            int lx = rb_clampi(qx, 0, W - 1);
            int ly = rb_clampi(qy, 0, H - 1);
            int col = fc_of(filters, ly, lx);
            if (col == 1) continue;
            float k = (dx == 0 && dy == 0)
                          ? 1.0f
                          : ((dx == 0 || dy == 0) ? 0.5f : 0.25f);
            float c = rb_pick(rr, bb, filters, PW, W, H, qx, qy);
            float4 t = rb_get(scr, 0, ps, W, y0, y1, qx, qy);
            float gq = rb_green(gg, PW, W, H, qx, qy);
            if (col == 0) {
                resid.x += k * (c - t.x);
                resid.y += k * (c - t.y);
                bx += k * (c - gq);
            } else {
                resid.z += k * (c - t.z);
                resid.w += k * (c - t.w);
                by += k * (c - gq);
            }
        }
    }
    float4 t0 = rb_get(scr, 0, ps, W, y0, y1, x, y);
    float g = rb_green(gg, PW, W, H, x, y);
    rb_put(scr, 1, ps, W, y0, y1, x, y,
           make_float4(t0.x + resid.x, t0.y + resid.y, t0.z + resid.z,
                       t0.w + resid.w));
    rb_put(scr, 9, ps, W, y0, y1, x, y,
           make_float4(t0.x - g - bx, t0.y - g - bx, t0.z - g - by,
                       t0.w - g - by));
}

__device__ __forceinline__ float4 rb_color_crit(const float4 *scr, int ps,
                                                int W, int y0, int y1, int x,
                                                int y) {
    float4 d = rb_get(scr, 9, ps, W, y0, y1, x, y);
    float4 xp = rb_get(scr, 9, ps, W, y0, y1, x + 1, y);
    float4 xm = rb_get(scr, 9, ps, W, y0, y1, x - 1, y);
    float4 yp = rb_get(scr, 9, ps, W, y0, y1, x, y + 1);
    float4 ym = rb_get(scr, 9, ps, W, y0, y1, x, y - 1);
    float gx0 = fabsf(xp.x - xm.x), gx1 = fabsf(xp.y - xm.y);
    float gx2 = fabsf(xp.z - xm.z), gx3 = fabsf(xp.w - xm.w);
    float gy0 = fabsf(yp.x - ym.x), gy1 = fabsf(yp.y - ym.y);
    float gy2 = fabsf(yp.z - ym.z), gy3 = fabsf(yp.w - ym.w);
    return make_float4(d.x * d.x * (gx0 + gy0) * 0.5f,
                       d.y * d.y * (gx1 + gy1) * 0.5f,
                       d.z * d.z * (gx2 + gy2) * 0.5f,
                       d.w * d.w * (gx3 + gy3) * 0.5f);
}

// 水平高斯平滑临界图（sigma 1.5，半径 5），写入 plane 6。
extern "C" __global__ void k_rcd_rb_smooth(int W, int H, float4 *scr, int ps,
                                           int y0, int y1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= y1) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = -5; s <= 5; ++s) {
        float k = kRbGauss[s + 5];
        float4 c = rb_color_crit(scr, ps, W, y0, y1, x + s, y);
        acc.x += k * c.x;
        acc.y += k * c.y;
        acc.z += k * c.z;
        acc.w += k * c.w;
    }
    acc.x *= 1.0f / kRbGaussTotal;
    acc.y *= 1.0f / kRbGaussTotal;
    acc.z *= 1.0f / kRbGaussTotal;
    acc.w *= 1.0f / kRbGaussTotal;
    rb_put(scr, 6, ps, W, y0, y1, x, y, acc);
}

__device__ __forceinline__ void rb_finish(float *rr, float *bb,
                                          unsigned int filters, int W, int H,
                                          int PW, float4 *scr, int ps, int y0,
                                          int y1, int x, int y, float4 acc) {
    float4 wt = make_float4(
        1.0f / (acc.x * (1.0f / kRbGaussTotal) + RB_TINY),
        1.0f / (acc.y * (1.0f / kRbGaussTotal) + RB_TINY),
        1.0f / (acc.z * (1.0f / kRbGaussTotal) + RB_TINY),
        1.0f / (acc.w * (1.0f / kRbGaussTotal) + RB_TINY));
    float4 rf = rb_get(scr, 1, ps, W, y0, y1, x, y);
    float r = (rf.x * wt.x + rf.y * wt.y) / (wt.x + wt.y);
    float b = (rf.z * wt.z + rf.w * wt.w) / (wt.z + wt.w);
    int c = fc_of(filters, y, x);
    if (c == 0)
        r = rb_pick(rr, bb, filters, PW, W, H, x, y);
    else if (c == 2)
        b = rb_pick(rr, bb, filters, PW, W, H, x, y);
    size_t p = (size_t)(y + 4) * PW + (x + 4);
    rr[p] = fmaxf(r, 0.0f) * 65535.0f;
    bb[p] = fmaxf(b, 0.0f) * 65535.0f;
}

// 垂直高斯平滑后合成 R/B，每线程输出相邻四行，只写 core 行。
extern "C" __global__ void k_rcd_rb_out(
    float *rr, float *gg, float *bb, unsigned int filters, int W, int H,
    int PW, float4 *scr, int ps, int y0, int y1, int core0, int core1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int batch = y0 + (blockIdx.y * blockDim.y + threadIdx.y) * RB_RUN;
    if (x >= W || batch >= y1) return;
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = a0, a2 = a0, a3 = a0;
    for (int j = 0; j < 2 * 5 + RB_RUN; ++j) {
        float4 c = rb_get(scr, 6, ps, W, y0, y1, x, batch + j - 5);
        if (j >= 0 && j <= 10) {
            float k = kRbGauss[j - 5];
            a0.x += k * c.x;
            a0.y += k * c.y;
            a0.z += k * c.z;
            a0.w += k * c.w;
        }
        if (j >= 1 && j <= 11) {
            float k = kRbGauss[j - 6];
            a1.x += k * c.x;
            a1.y += k * c.y;
            a1.z += k * c.z;
            a1.w += k * c.w;
        }
        if (j >= 2 && j <= 12) {
            float k = kRbGauss[j - 7];
            a2.x += k * c.x;
            a2.y += k * c.y;
            a2.z += k * c.z;
            a2.w += k * c.w;
        }
        if (j >= 3 && j <= 13) {
            float k = kRbGauss[j - 8];
            a3.x += k * c.x;
            a3.y += k * c.y;
            a3.z += k * c.z;
            a3.w += k * c.w;
        }
    }
    int p0 = batch;
    if (p0 >= core0 && p0 < core1)
        rb_finish(rr, bb, filters, W, H, PW, scr, ps, y0, y1, x, p0, a0);
    if (p0 + 1 >= core0 && p0 + 1 < core1)
        rb_finish(rr, bb, filters, W, H, PW, scr, ps, y0, y1, x, p0 + 1, a1);
    if (p0 + 2 >= core0 && p0 + 2 < core1)
        rb_finish(rr, bb, filters, W, H, PW, scr, ps, y0, y1, x, p0 + 2, a2);
    if (p0 + 3 >= core0 && p0 + 3 < core1)
        rb_finish(rr, bb, filters, W, H, PW, scr, ps, y0, y1, x, p0 + 3, a3);
}

// =====================================================================
// 色度净化（高 ISO 彩色脏点抑制）
// 半分辨率 + sqrt 感知空间，只平滑 Cb/Cr，亮度 Y 逐像素保留，
// 与 CPU CleanChromaHalf 同算法。中间值用 16-bit 存，量化系数 256。
// =====================================================================
__device__ __forceinline__ float chr_f(unsigned short v) {
    return (float)v * (1.0f / 256.0f);
}
__device__ __forceinline__ unsigned short chr_q(float v) {
    int q = (int)(v * 256.0f + 0.5f);
    return (unsigned short)(q < 0 ? 0 : (q > 65535 ? 65535 : q));
}

// 2x2 平均 + sqrt 编码 + RGB -> YCbCr
extern "C" __global__ void k_chroma_down(const unsigned short *r,
                                         const unsigned short *g,
                                         const unsigned short *b, int W, int H,
                                         int HW, int HH, unsigned short *oY,
                                         unsigned short *oCb,
                                         unsigned short *oCr) {
    int hx = blockIdx.x * blockDim.x + threadIdx.x;
    int hy = blockIdx.y * blockDim.y + threadIdx.y;
    if (hx >= HW || hy >= HH) return;
    int x0 = hx * 2, x1 = min(x0 + 2, W);
    int y0 = hy * 2, y1 = min(y0 + 2, H);
    float sr = 0.f, sg = 0.f, sb = 0.f;
    int n = 0;
    for (int y = y0; y < y1; ++y) {
        int row = y * W;
        for (int x = x0; x < x1; ++x, ++n) {
            sr += (float)r[row + x];
            sg += (float)g[row + x];
            sb += (float)b[row + x];
        }
    }
    if (!n) return;
    const float inv65535 = 1.0f / 65535.0f;
    float rr = sqrtf(sr / (float)n * inv65535) * 255.0f;
    float gg = sqrtf(sg / (float)n * inv65535) * 255.0f;
    float bb = sqrtf(sb / (float)n * inv65535) * 255.0f;
    size_t i = (size_t)hy * HW + hx;
    oY[i] = chr_q(0.299f * rr + 0.587f * gg + 0.114f * bb);
    oCb[i] = chr_q(-0.168736f * rr - 0.331264f * gg + 0.5f * bb + 128.0f);
    oCr[i] = chr_q(0.5f * rr - 0.418688f * gg - 0.081312f * bb + 128.0f);
}

// 水平亮度引导双边
extern "C" __global__ void k_chroma_h(const unsigned short *Y,
                                      const unsigned short *Cb,
                                      const unsigned short *Cr, int HW, int HH,
                                      int R, float ss, float inv2y,
                                      float inv2c, unsigned short *oTb,
                                      unsigned short *oTr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= HW || y >= HH) return;
    size_t i = (size_t)y * HW + x;
    float yi = chr_f(Y[i]), cbi = chr_f(Cb[i]), cri = chr_f(Cr[i]);
    float sw = 0.f, sb = 0.f, sr = 0.f;
    int x0 = max(0, x - R), x1 = min(HW - 1, x + R);
    for (int xx = x0; xx <= x1; ++xx) {
        int d = xx - x;
        size_t j = (size_t)y * HW + xx;
        float yj = chr_f(Y[j]), cbj = chr_f(Cb[j]), crj = chr_f(Cr[j]);
        float dy = yj - yi, db = cbj - cbi, dr = crj - cri;
        float e = (float)(d * d) / (2.0f * ss * ss) +
                  dy * dy * inv2y + (db * db + dr * dr) * inv2c;
        float wgt = __expf(-e);
        sw += wgt;
        sb += wgt * cbj;
        sr += wgt * crj;
    }
    oTb[i] = chr_q(sb / sw);
    oTr[i] = chr_q(sr / sw);
}

// 垂直亮度引导双边
extern "C" __global__ void k_chroma_v(const unsigned short *Y,
                                      const unsigned short *Tb,
                                      const unsigned short *Tr, int HW, int HH,
                                      int R, float ss, float inv2y,
                                      float inv2c, unsigned short *oCb,
                                      unsigned short *oCr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= HW || y >= HH) return;
    size_t i = (size_t)y * HW + x;
    float yi = chr_f(Y[i]), cbi = chr_f(Tb[i]), cri = chr_f(Tr[i]);
    float sw = 0.f, sb = 0.f, sr = 0.f;
    int y0 = max(0, y - R), y1 = min(HH - 1, y + R);
    for (int yy = y0; yy <= y1; ++yy) {
        int d = yy - y;
        size_t j = (size_t)yy * HW + x;
        float yj = chr_f(Y[j]), cbj = chr_f(Tb[j]), crj = chr_f(Tr[j]);
        float dy = yj - yi, db = cbj - cbi, dr = crj - cri;
        float e = (float)(d * d) / (2.0f * ss * ss) +
                  dy * dy * inv2y + (db * db + dr * dr) * inv2c;
        float wgt = __expf(-e);
        sw += wgt;
        sb += wgt * cbj;
        sr += wgt * crj;
    }
    oCb[i] = chr_q(sb / sw);
    oCr[i] = chr_q(sr / sw);
}

// 双线性上采样色度，亮度 Y 用全分辨率逐像素值，重建 RGB
extern "C" __global__ void k_chroma_up(const unsigned short *Cb,
                                       const unsigned short *Cr, int HW, int HH,
                                       int W, int H, unsigned short *r,
                                       unsigned short *g,
                                       unsigned short *b) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float fx = ((float)x - 0.5f) * 0.5f;
    int hx0 = (int)floorf(fx);
    float ax = fx - (float)hx0;
    if (hx0 < 0) {
        hx0 = 0;
        ax = 0.0f;
    }
    if (hx0 > HW - 1) {
        hx0 = HW - 1;
        ax = 0.0f;
    }
    int hx1 = min(hx0 + 1, HW - 1);

    float fy = ((float)y - 0.5f) * 0.5f;
    int hy0 = (int)floorf(fy);
    float ay = fy - (float)hy0;
    if (hy0 < 0) {
        hy0 = 0;
        ay = 0.0f;
    }
    if (hy0 > HH - 1) {
        hy0 = HH - 1;
        ay = 0.0f;
    }
    int hy1 = min(hy0 + 1, HH - 1);

    size_t i00 = (size_t)hy0 * HW + hx0;
    size_t i10 = (size_t)hy0 * HW + hx1;
    size_t i01 = (size_t)hy1 * HW + hx0;
    size_t i11 = (size_t)hy1 * HW + hx1;
    float cbTop = chr_f(Cb[i00]) + (chr_f(Cb[i10]) - chr_f(Cb[i00])) * ax;
    float cbBot = chr_f(Cb[i01]) + (chr_f(Cb[i11]) - chr_f(Cb[i01])) * ax;
    float crTop = chr_f(Cr[i00]) + (chr_f(Cr[i10]) - chr_f(Cr[i00])) * ax;
    float crBot = chr_f(Cr[i01]) + (chr_f(Cr[i11]) - chr_f(Cr[i01])) * ax;
    float cb = cbTop + (cbBot - cbTop) * ay;
    float cr = crTop + (crBot - crTop) * ay;

    size_t i = (size_t)y * W + x;
    const float inv65535 = 1.0f / 65535.0f;
    float rr = sqrtf((float)r[i] * inv65535) * 255.0f;
    float gg = sqrtf((float)g[i] * inv65535) * 255.0f;
    float bb = sqrtf((float)b[i] * inv65535) * 255.0f;
    float yy = 0.299f * rr + 0.587f * gg + 0.114f * bb;
    float nr = yy + 1.402f * (cr - 128.0f);
    float ng = yy - 0.344136f * (cb - 128.0f) - 0.714136f * (cr - 128.0f);
    float nb = yy + 1.772f * (cb - 128.0f);

    float cr8 = nr < 0.0f ? 0.0f : (nr > 255.0f ? 255.0f : nr);
    float cg8 = ng < 0.0f ? 0.0f : (ng > 255.0f ? 255.0f : ng);
    float cb8 = nb < 0.0f ? 0.0f : (nb > 255.0f ? 255.0f : nb);
    r[i] = (unsigned short)clip16((int)(cr8 * cr8 * (65535.0f / 65025.0f) + 0.5f));
    g[i] = (unsigned short)clip16((int)(cg8 * cg8 * (65535.0f / 65025.0f) + 0.5f));
    b[i] = (unsigned short)clip16((int)(cb8 * cb8 * (65535.0f / 65025.0f) + 0.5f));
}

// --------------------------------------------------- tone mapping histogram
extern "C" __global__ void k_tone(const unsigned short *r,
                                  const unsigned short *g,
                                  const unsigned short *b, int W, int H,
                                  unsigned int *hist) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    if (x & 1) return;
    if (y & 1) return;
    int i = y * W + x;
    unsigned int v = r[i];
    if (g[i] > v) v = g[i];
    if (b[i] > v) v = b[i];
    atomicAdd(hist + v, 1u);
}

// --------------------------------------- LUT + dither + flip -> BGRA + hist
// 三角抖动（TPDF）：每像素、每通道独立，峰峰值 ±0.5 LSB。
// 返回值以 1/64 LSB 为单位，直接加到 LUT 定点值上再 >>6。
__device__ __forceinline__ unsigned long long ditherHash(int x, int y) {
    unsigned long long h =
        (unsigned long long)(unsigned)x * 0x9E3779B97F4A7C15ull +
        (unsigned long long)(unsigned)y * 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

__device__ __forceinline__ int triDither(unsigned long long h, int shift) {
    int a = (int)((h >> shift) & 63ull);
    int b = (int)((h >> (shift + 6)) & 63ull);
    return (a - b) >> 1;
}

__device__ __forceinline__ float agxClamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

__device__ __forceinline__ void agxRgbToHsv(float r, float g, float b, float &h,
                                            float &s, float &v) {
    v = r > g ? (r > b ? r : b) : (g > b ? g : b);
    float mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    float d = v - mn;
    if (d <= 0.0f) {
        h = 0.0f;
        s = 0.0f;
        return;
    }
    s = d / v;
    if (v == r)
        h = (g - b) / d;
    else if (v == g)
        h = (b - r) / d + 2.0f;
    else
        h = (r - g) / d + 4.0f;
    h *= (1.0f / 6.0f);
    if (h < 0.0f) h += 1.0f;
    else if (h >= 1.0f) h -= 1.0f;
}

__device__ __forceinline__ void agxHsvToRgb(float h, float s, float v, float &r,
                                            float &g, float &b) {
    float hh = h * 6.0f;
    if (hh >= 6.0f) hh = 0.0f;
    int i = (int)hh;
    float f = hh - (float)i;
    float p = v * (1.0f - s);
    float q = v * (1.0f - f * s);
    float t = v * (1.0f - (1.0f - f) * s);
    if (i == 0) { r = v; g = t; b = p; }
    else if (i == 1) { r = q; g = v; b = p; }
    else if (i == 2) { r = p; g = v; b = t; }
    else if (i == 3) { r = p; g = q; b = v; }
    else if (i == 4) { r = t; g = p; b = v; }
    else { r = v; g = p; b = q; }
}

// AgX Base Rec.2020，与 CPU AgxMapPixel 完全相同的 float 运算顺序。
__device__ __forceinline__ void agxMapPixel(int r16, int g16, int b16,
                                            unsigned long long h,
                                            const float *yLut,
                                            const unsigned short *oetf, int &rr,
                                            int &gg, int &bb) {
    const float inv = 1.0f / 65535.0f;
    const float r = (float)r16 * inv, g = (float)g16 * inv, b = (float)b16 * inv;
    const float inset[3][3] = {
        {0.856627153315983f, 0.0951212405381588f, 0.0482516061458583f},
        {0.137318972929847f, 0.761241990602591f, 0.101439036467562f},
        {0.11189821299995f, 0.0767994186031903f, 0.811302368396859f}};
    const float outset[3][3] = {
        {1.1271005818144368f, -0.11060664309660322f, -0.016493938717834569f},
        {-0.14132976349843829f, 1.1578237022162718f, -0.016493938717834257f},
        {-0.14132976349843826f, -0.11060664309660294f, 1.2519364065950402f}};
    const float b2s[3][3] = {
        {1.6604791627936868f, -0.58765040781722511f, -0.072839026818062785f},
        {-0.12454958647566472f, 1.132917766674125f, -0.0083481806180548471f},
        {-0.018150633939810694f, -0.10058048446720549f, 1.1185632490257986f}};

    float R=r, G=g, B=b;
    float ir = inset[0][0] * R + inset[0][1] * G + inset[0][2] * B;
    float ig = inset[1][0] * R + inset[1][1] * G + inset[1][2] * B;
    float ib = inset[2][0] * R + inset[2][1] * G + inset[2][2] * B;
    ir = agxClamp01(ir);
    ig = agxClamp01(ig);
    ib = agxClamp01(ib);
    float hPre, sPre, vPre;
    agxRgbToHsv(ir, ig, ib, hPre, sPre, vPre);

    int i0 = (int)(ir * 65535.0f + 0.5f);
    int i1 = (int)(ig * 65535.0f + 0.5f);
    int i2 = (int)(ib * 65535.0f + 0.5f);
    i0 = i0 < 0 ? 0 : (i0 > 65535 ? 65535 : i0);
    i1 = i1 < 0 ? 0 : (i1 > 65535 ? 65535 : i1);
    i2 = i2 < 0 ? 0 : (i2 > 65535 ? 65535 : i2);
    float y0 = yLut[i0], y1 = yLut[i1], y2 = yLut[i2];

    float hPost, sPost, vPost;
    agxRgbToHsv(y0, y1, y2, hPost, sPost, vPost);
    // Keep the scene hue. Taper the chroma lift toward saturated colors
    // and specular white so the weakest channel cannot be driven to zero.
    sPost += 1.55f * vPost * (1.f - vPost) * sPost * (1.f - sPost);
    float hMix = hPre;

    float fr, fg, fb;
    agxHsvToRgb(hMix, sPost, vPost, fr, fg, fb);

    float qr = outset[0][0] * fr + outset[0][1] * fg + outset[0][2] * fb;
    float qg = outset[1][0] * fr + outset[1][1] * fg + outset[1][2] * fb;
    float qb = outset[2][0] * fr + outset[2][1] * fg + outset[2][2] * fb;
    float sr = b2s[0][0] * qr + b2s[0][1] * qg + b2s[0][2] * qb;
    float sg = b2s[1][0] * qr + b2s[1][1] * qg + b2s[1][2] * qb;
    float sb = b2s[2][0] * qr + b2s[2][1] * qg + b2s[2][2] * qb;

    // Fit out-of-gamut RGB along the constant-luminance line to neutral.
    float lo = fminf(sr, fminf(sg, sb)), hi = fmaxf(sr, fmaxf(sg, sb));
    float luma = fminf(1.f, fmaxf(0.f, 0.2126f*sr + 0.7152f*sg + 0.0722f*sb));
    // Smoothly compress the last 35% of the distance to the lower
    // gamut boundary. Keep neutral and moderately saturated pixels intact.
    if (lo < 0.35f*luma || hi > 1.f) {
        float scale = 1.f;
        if (lo < 0.35f*luma) {
            float excess = 0.35f*luma - lo;
            float compressed = 0.65f*luma + 0.35f*luma * (excess / (0.35f*luma + excess));
            scale = compressed / (luma - lo);
        }
        if (hi > 1.f) scale = fminf(scale, (1.f - luma) / (hi - luma));
        sr = luma + scale * (sr - luma);
        sg = luma + scale * (sg - luma);
        sb = luma + scale * (sb - luma);
    }
    int o0 = (int)(agxClamp01(sr) * 65535.0f + 0.5f);
    int o1 = (int)(agxClamp01(sg) * 65535.0f + 0.5f);
    int o2 = (int)(agxClamp01(sb) * 65535.0f + 0.5f);
    rr = ((int)oetf[o0] + triDither(h, 0)) >> 6;
    gg = ((int)oetf[o1] + triDither(h, 12)) >> 6;
    bb = ((int)oetf[o2] + triDither(h, 24)) >> 6;
    rr = rr < 0 ? 0 : (rr > 255 ? 255 : rr);
    gg = gg < 0 ? 0 : (gg > 255 ? 255 : gg);
    bb = bb < 0 ? 0 : (bb > 255 ? 255 : bb);
}

// 与 CPU SharpenBgra 完全相同的 3x3 高通 + 阈值 + 百分比缩放。
extern "C" __global__ void k_sharpen(unsigned char *bgra, const unsigned char *lum,
                                     int W, int H, int amt, int th) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || x >= W - 1 || y < 1 || y >= H - 1) return;
    int i = y * W + x;
    int hp = 4 * (int)lum[i] - (int)lum[i - W] - (int)lum[i + W] -
             (int)lum[i - 1] - (int)lum[i + 1];
    int edge=abs((int)lum[i-1]-lum[i+1])+abs((int)lum[i-W]-lum[i+W]);
    th=th-edge>3?th-edge:3;
    if (hp > th)
        hp -= th;
    else if (hp < -th)
        hp += th;
    else
        return;
    int d = (hp * amt + (hp > 0 ? 200 : -200)) / 400;
    if (!d) return;
    unsigned char *p = bgra + (size_t)i * 4;
    int b = (int)p[0] + d, g = (int)p[1] + d, r = (int)p[2] + d;
    p[0] = (unsigned char)(b < 0 ? 0 : (b > 255 ? 255 : b));
    p[1] = (unsigned char)(g < 0 ? 0 : (g > 255 ? 255 : g));
    p[2] = (unsigned char)(r < 0 ? 0 : (r > 255 ? 255 : r));
}

extern "C" __global__ void k_hist(const unsigned char *bgra, int W, int H,
                                  unsigned int *ghist) {
    __shared__ unsigned int sh[1024];
    for (int t = threadIdx.x; t < 1024; t += blockDim.x) sh[t] = 0u;
    __syncthreads();
    int total = W * H;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        const unsigned char *p = bgra + (size_t)idx * 4;
        int rr = p[2], gg = p[1], bb = p[0];
        atomicAdd(&sh[rr], 1u);
        atomicAdd(&sh[256 + gg], 1u);
        atomicAdd(&sh[512 + bb], 1u);
        atomicAdd(&sh[768 + (rr * 77 + gg * 150 + bb * 29) / 256], 1u);
    }
    __syncthreads();
    for (int t = threadIdx.x; t < 1024; t += blockDim.x) atomicAdd(&ghist[t], sh[t]);
}

// AgX 前场景线性亮度直方图：与 CPU ComputeSceneHistogram 使用同一 stride-4
// 采样网格和同一整数 Rec.709 公式，保证 CPU/GPU 得到相同的中位数 bin。
extern "C" __global__ void k_scene_hist(const unsigned short *r,
                                        const unsigned short *g,
                                        const unsigned short *b, int W, int H,
                                        unsigned int *ghist) {
    __shared__ unsigned int sh[256];
    for (int t = threadIdx.x; t < 256; t += blockDim.x) sh[t] = 0u;
    __syncthreads();
    int SW = (W + 3) >> 2, SH = (H + 3) >> 2;
    int total = SW * SH;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        int sx = (idx % SW) << 2;
        int sy = (idx / SW) << 2;
        int si = sy * W + sx;
        unsigned int lum = ((unsigned int)r[si] * 17216u +
                            (unsigned int)g[si] * 44433u +
                            (unsigned int)b[si] * 3887u) >> 16;
        atomicAdd(&sh[lum >> 8], 1u);
    }
    __syncthreads();
    for (int t = threadIdx.x; t < 256; t += blockDim.x) atomicAdd(&ghist[t], sh[t]);
}

extern "C" __global__ void k_display(const unsigned short *r,
                                     const unsigned short *g,
                                     const unsigned short *b, int W, int H,
                                     const unsigned short *lut, int tone,
                                     const float *yLut,
                                     const unsigned short *oetf, int flip,
                                     unsigned char *out, int OW, int OH, unsigned char* lum) {
    int total = OW * OH;
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        int ox = idx % OW;
        int oy = idx / OW;
        int sr = oy;
        int sc = ox;
        if (flip & 4) {
            int t = sr;
            sr = sc;
            sc = t;
        }
        if (flip & 2) sr = H - 1 - sr;
        if (flip & 1) sc = W - 1 - sc;
        if (sr < 0 || sr >= H || sc < 0 || sc >= W) continue;
        int si = sr * W + sc;
        unsigned long long h = ditherHash(ox, oy);
        int rr, gg, bb;
        if (tone == 1) {
            agxMapPixel((int)r[si], (int)g[si], (int)b[si], h, yLut, oetf, rr,
                        gg, bb);
        } else {
            rr = ((int)lut[r[si]] + triDither(h, 0)) >> 6;
            gg = ((int)lut[g[si]] + triDither(h, 12)) >> 6;
            bb = ((int)lut[b[si]] + triDither(h, 24)) >> 6;
            rr = rr < 0 ? 0 : (rr > 255 ? 255 : rr);
            gg = gg < 0 ? 0 : (gg > 255 ? 255 : gg);
            bb = bb < 0 ? 0 : (bb > 255 ? 255 : bb);
        }
        int oi = oy * OW + ox;
        out[oi * 4 + 0] = (unsigned char)bb;
        out[oi * 4 + 1] = (unsigned char)gg;
        out[oi * 4 + 2] = (unsigned char)rr;
        out[oi * 4 + 3] = 255;
        if(lum)lum[oi]=(unsigned char)((rr*77+gg*150+bb*29)>>8);
    }
}

// 6x6 CFA in active-image coordinates, supplied by LibRaw.

__device__ int phase6(Mosaic6 const &m,int x,int y) { return m.c[(y%6)*6+x%6]; }
extern "C" __global__ void k_xt_green(const unsigned short* raw,int w,int h,Mosaic6 m,
                                       unsigned short* green) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int i=y*w+x;
    if(phase6(m,x,y)==1){green[i]=raw[i];return;}
    float sum=0, weights=0;
    for(int dir=0;dir<4;dir++){
        int dx=dir==1?0:1, dy=dir==0?0:dir==3?-1:1;
        int v[2]={0,0},d[2]={0,0};
        for(int side=0;side<2;side++)for(int t=1;t<=3;t++){
            int u=x+(side?1:-1)*dx*t, z=y+(side?1:-1)*dy*t;
            if(u<0||z<0||u>=w||z>=h)break;
            if(phase6(m,u,z)==1){v[side]=raw[z*w+u];d[side]=t;break;}
        }
        int span=d[0]+d[1];
        if(!span)continue;
        bool pair=d[0]&&d[1];
        float est=pair?float(v[0]*d[1]+v[1]*d[0])/span:float(v[0]+v[1]);
        float wt=pair?1.f/(span*(96.f+fabsf(float(v[1]-v[0])))):1.f/(span*8192.f);
        sum+=wt*est; weights+=wt;
    }
    green[i]=weights>0?clip16(int(sum/weights+.5f)):raw[i];
}
extern "C" __global__ void k_xt_rgb(const unsigned short* raw,const unsigned short* green,
        int w,int h,Mosaic6 m,int clip,float p0,float p1,float p2,
        float a,float b,float c,float d,float e,float f,float g,float h1,float j,
        unsigned short* rr,unsigned short* gg,unsigned short* bb){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int i=y*w+x, own=phase6(m,x,y),G=green[i];
    float diff[3]={},wt[3]={};
    for(int dy=-3;dy<=3;dy++)for(int dx=-3;dx<=3;dx++){
        int u=x+dx,v=y+dy;
        if(u<0||v<0||u>=w||v>=h)continue;
        int ch=phase6(m,u,v);
        if(ch==1||ch==own)continue;
        int t=v*w+u;
        float weight=1.f/((dx*dx+dy*dy)*(160.f+fabsf(float(G-green[t]))));
        diff[ch]+=weight*(int(raw[t])-int(green[t])); wt[ch]+=weight;
    }
    int R=own==0?raw[i]:clip16(int(G+(wt[0]?diff[0]/wt[0]:0)+.5f));
    int B=own==2?raw[i]:clip16(int(G+(wt[2]?diff[2]/wt[2]:0)+.5f));
    blend_rgb(clip,p0,p1,p2,R,G,B);
    rr[i]=clip16(int(a*R+b*G+c*B));gg[i]=clip16(int(d*R+e*G+f*B));bb[i]=clip16(int(g*R+h1*G+j*B));
}
extern "C" __global__ void k_rgba(const unsigned int* src,unsigned int* dst,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int i=y*w+x; unsigned v=src[i];
    dst[i]=(v&0xff00ff00u)|((v&255u)<<16)|((v>>16)&255u);
}

__device__ void correctDcp(unsigned short &r,unsigned short &g,unsigned short &b,
                const float* table,int hues,int sats){
    // Linear Rec.2020 -> ProPhoto RGB, hue in turns.
    float a=.83518868f*r+.04882602f*g+.11598230f*b;
    float c=.05401351f*r+.92892942f*g+.01705908f*b;
    float d=fmaxf(0.f,-.00234574f*r+.03631857f*g+.96602617f*b);
    float h,s,v;
    agxRgbToHsv(a,c,d,h,s,v);
    if(v<=0.f || s<1e-5f)return;
    float x=(h-floorf(h))*hues,y=fminf(1.f,s)*(sats-1);
    int x0=int(x)%hues,x1=(x0+1)%hues,y0=int(y);
    if(y0>=sats-1)y0=sats-2;
    float dx=x-floorf(x),dy=y-y0;
    float vals[3];
    for(int i=0;i<3;i++){
        int p=3*(x0*sats+y0)+i,q=3*(x1*sats+y0)+i;
        float left=table[p]+dy*(table[p+3]-table[p]);
        float right=table[q]+dy*(table[q+3]-table[q]);
        vals[i]=left+dx*(right-left);
    }
    h+=vals[0]/360.f;h-=floorf(h);
    s=fminf(1.f,fmaxf(0.f,s*vals[1]));
    v=fmaxf(0.f,v*vals[2]);
    agxHsvToRgb(h,s,v,a,c,d);
    r=(unsigned short)fminf(65535.f,fmaxf(0.f,1.20065165f*a-.05751195f*c-.14313612f*d+.5f));
    g=(unsigned short)fminf(65535.f,fmaxf(0.f,-.06991487f*a+1.08060077f*c-.01068829f*d+.5f));
    b=(unsigned short)fminf(65535.f,fmaxf(0.f,.00554397f*a-.04076575f*c+1.03522291f*d+.5f));
}
extern "C" __global__ void k_dcp(unsigned short*r,unsigned short*g,unsigned short*b,int w,int h,
                                   const float* table,int hues,int sats){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int i=y*w+x;
    correctDcp(r[i],g[i],b[i],table,hues,sats);
}

extern "C" __global__ void k_sample_cfa(const unsigned short* raw,int w,int h,unsigned filters,unsigned* bins){
    int x=2+8*(blockIdx.x*blockDim.x+threadIdx.x),y=1+11*(blockIdx.y*blockDim.y+threadIdx.y);
    if(x>=w-3||y>=h-2||!(fc_of(filters,y,x)&1)||!(fc_of(filters,y,x+2)&1))return;
    int d=abs(int(raw[y*w+x+2])-int(raw[y*w+x]));
    atomicAdd(bins+(d>1023?1023:d),1u);
}
