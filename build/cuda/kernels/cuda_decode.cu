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
                                    float *orR, float *orG,
                                    float *orB) {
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
    orR[i] = m00 * (float)R + m01 * (float)G + m02 * (float)B;
    orG[i] = m10 * (float)R + m11 * (float)G + m12 * (float)B;
    orB[i] = m20 * (float)R + m21 * (float)G + m22 * (float)B;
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
                                    float m22, float *orR,
                                    float *orG, float *orB) {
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
    orR[i] = m00 * (float)R + m01 * (float)G + m02 * (float)B;
    orG[i] = m10 * (float)R + m11 * (float)G + m12 * (float)B;
    orB[i] = m20 * (float)R + m21 * (float)G + m22 * (float)B;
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

// Blend highlights and transform to floating-point working RGB.
extern "C" __global__ void k_dht_finish(const float *rr, const float *gg,
                                        const float *bb,
                                        const unsigned short *bayer,
                                        const unsigned char *ndir, int W,
                                        int H, unsigned int filters, int PW,
                                        float p0, float p1, float p2, int clip,
                                        float m00, float m01, float m02,
                                        float m10, float m11, float m12,
                                        float m20, float m21, float m22,
                                        float *orR,
                                        float *orG,
                                        float *orB) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int p = (y + 4) * PW + (x + 4);
    int i = y * W + x;
    int c = fc_of(filters, y, x);
    if (c == 3) c = 1;
    float fr = rr[p], fg = gg[p], fb = bb[p];
    if (ndir && (ndir[p] & 64)) {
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
    orR[i] = m00 * (float)R + m01 * (float)G + m02 * (float)B;
    orG[i] = m10 * (float)R + m11 * (float)G + m12 * (float)B;
    orB[i] = m20 * (float)R + m21 * (float)G + m22 * (float)B;
}

// =====================================================================
// Directional reconstruction based on Luis Sanz Rodriguez, RCD.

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
    if(x>=W||y>=H)return;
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

// RGB planes use sensor units. Only the missing components may be written.
// Separate dispatches enforce dependencies between diagonal and axial sites.
#define BAYER_ARGS float *r,float *g,float *b,int w,int h,unsigned f,int s,float *tmp,float *dir
#define SITE int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y; \
    if(x>=w||y>=h)return; int p=(y+4)*s+x+4,c=fc_of(f,y,x)
__device__ __forceinline__ float preferAxis(const float *q,int s){
    float a=q[0],b=.25f*(q[-s-1]+q[-s+1]+q[s-1]+q[s+1]);
    return fabsf(b-.5f)>fabsf(a-.5f)?b:a;
}
__device__ __forceinline__ float ratioAxis(const float* v,const float* g,const float* l,int d){
    float common=.65535f+fabsf(g[d]-g[-d]);
    float a=common+fabsf(v[0]-v[-2*d])+fabsf(g[-d]-g[-3*d])+fabsf(v[-2*d]-v[-4*d]);
    float z=common+fabsf(v[0]-v[2*d])+fabsf(g[d]-g[3*d])+fabsf(v[2*d]-v[4*d]);
    float lo=g[-d]*(1.f+(l[0]-l[-2*d])/(1e-5f+l[0]+l[-2*d]));
    float hi=g[d]*(1.f+(l[0]-l[2*d])/(1e-5f+l[0]+l[2*d]));
    return (z*lo+a*hi)/(a+z);
}
// Recover green at a missing site using phase-matched local color ratios
// when the two axial predictions are unreliable on dense textures.
__device__ __forceinline__ float textureGreen(float est,const float *v,const float *g,int s){
    float h=v[-2]+v[2],a=v[-2*s]+v[2*s],x=g[-1]+g[1],y=g[-s]+g[s];
    float eh=fabsf(2*v[0]-h)+fabsf(g[-1]-g[1]);
    float ev=fabsf(2*v[0]-a)+fabsf(g[-s]-g[s]);
    float gate=64.f+.077f*(x+y);
    float least=fminf(eh,ev);
    if(least>gate){
        float raw=4*v[0]+2*(h+a)+v[-2*s-2]+v[-2*s+2]+v[2*s-2]+v[2*s+2];
        float green=2*(x+y)+g[-2*s-1]+g[-2*s+1]+g[2*s-1]+g[2*s+1]
                   +g[-s-2]+g[-s+2]+g[s-2]+g[s+2];
        float confidence=fminf(1.f,(least-gate)/gate)*fminf(1.f,fmaxf(0.f,3.f*(fminf(raw,green)/(1+fmaxf(raw,green))-.48f)));
        return est+confidence*(v[0]*(green+32.f)/(raw+32.f)-est);
    }
    // If one axis is virtually constant, use its measured greens.
    float k=fminf(1.f,fmaxf(0.f,1.f-8.f*(least+32.f)/(fmaxf(eh,ev)+32.f)));
    return est+k*(.5f*(eh<ev?x:y)-est);
}
extern "C" __global__ void k_rcd_green(BAYER_ARGS){
    SITE;
    if(c&1)return;
    float *v=(c==0?r:b)+p;
    if(x<4||x>=w-4||y<4||y>=h-4){
        g[p]=.25f*(g[p-s]+g[p+s]+g[p-1]+g[p+1]);return;
    }
    float a=ratioAxis(v,g+p,tmp+p,s),z=ratioAxis(v,g+p,tmp+p,1);
    g[p]=textureGreen(a+(z-a)*preferAxis(dir+p,s),v,g+p,s);
}
__device__ __forceinline__ float band(const float *u,const float *v,int d){
    // Three consecutive high-pass responses on alternating R/B samples.
    float q=u[-2*d]+u[2*d],a=v[-d]+v[d];
    float z=v[-3*d]+v[3*d]-3*q-a+6*u[0];
    float l=u[-4*d]+u[2*d]-3*(v[-3*d]+v[d])-u[-2*d]-u[0]+6*v[-d];
    float t=u[4*d]+u[-2*d]-3*(v[3*d]+v[-d])-u[2*d]-u[0]+6*v[d];
    return .42948f+z*z+l*l+t*t;
}
extern "C" __global__ void k_pq(BAYER_ARGS){
    SITE;
    if(c&1)return;
    const float *u=(c==0?r:b)+p,*v=(c==0?b:r)+p;
    float a=band(u,v,s+1),z=band(u,v,s-1);
    tmp[p]=a/(a+z);
}
__device__ __forceinline__ float deltaAxis(const float *v,const float *g,int d){
    float base=.65535f+fabsf(v[d]-v[-d]);
    float a=base+fabsf(v[-d]-v[-3*d])+fabsf(g[0]-g[-2*d]);
    float z=base+fabsf(v[d]-v[3*d])+fabsf(g[0]-g[2*d]);
    return (z*(v[-d]-g[-d])+a*(v[d]-g[d]))/(a+z);
}
extern "C" __global__ void k_diag(BAYER_ARGS){
    SITE;
    if((c&1)||x<1||y<1||x>=w-1||y>=h-1)return;
    float *v=(c==0?b:r)+p;
    float a=deltaAxis(v,g+p,s+1),z=deltaAxis(v,g+p,s-1);
    *v=g[p]+a+(z-a)*preferAxis(tmp+p,s);
}
extern "C" __global__ void k_cross(BAYER_ARGS){
    SITE;
    if(!(c&1)||x<2||y<2||x>=w-2||y>=h-2)return;
    float t=preferAxis(dir+p,s);
    #pragma unroll
    for(int j=0;j<2;j++){
        float *v=(j?r:b)+p;
        float a=deltaAxis(v,g+p,s),z=deltaAxis(v,g+p,1);
        *v=g[p]+a+(z-a)*t;
    }
}

#undef SITE
#undef BAYER_ARGS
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
extern "C" __global__ void k_chroma_down(const float *r,
                                         const float *g,
                                         const float *b, int W, int H,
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
    float rr = sqrtf(fmaxf(0.f,sr / (float)n * inv65535)) * 255.0f;
    float gg = sqrtf(fmaxf(0.f,sg / (float)n * inv65535)) * 255.0f;
    float bb = sqrtf(fmaxf(0.f,sb / (float)n * inv65535)) * 255.0f;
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
                                       int W, int H, float *r,
                                       float *g,
                                       float *b) {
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
    // Preserve signed or extended scene values outside the legacy filter domain.
    if(fminf(r[i],fminf(g[i],b[i]))<0.f || fmaxf(r[i],fmaxf(g[i],b[i]))>65535.f)return;
    float rr = sqrtf((float)r[i] * inv65535) * 255.0f;
    float gg = sqrtf((float)g[i] * inv65535) * 255.0f;
    float bb = sqrtf((float)b[i] * inv65535) * 255.0f;
    float yy = 0.299f * rr + 0.587f * gg + 0.114f * bb;
    float nr = yy + 1.402f * (cr - 128.0f);
    float ng = yy - 0.344136f * (cb - 128.0f) - 0.714136f * (cr - 128.0f);
    float nb = yy + 1.772f * (cb - 128.0f);

    r[i]=nr*fabsf(nr)*(65535.f/65025.f);
    g[i]=ng*fabsf(ng)*(65535.f/65025.f);
    b[i]=nb*fabsf(nb)*(65535.f/65025.f);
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

__device__ __forceinline__ int sceneIndex(float v){
    return int(fminf(69631.f,fmaxf(0.f,fminf(v,1.f)*65535.f+fmaxf(0.f,v-1.f)*1024.f))+.5f);
}
__device__ __forceinline__ void agxMapPixel(float r16,float g16,float b16,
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
    float mn=fminf(ir,fminf(ig,ib));
    if(mn<0){
        float l=fmaxf(0.f,.2627f*r+.678f*g+.0593f*b);
        float k=l/(l-mn);
        ir=l+(ir-l)*k; ig=l+(ig-l)*k; ib=l+(ib-l)*k;
    }
    float hPre, sPre, vPre;
    agxRgbToHsv(ir, ig, ib, hPre, sPre, vPre);

    int i0=sceneIndex(ir),i1=sceneIndex(ig),i2=sceneIndex(ib);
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
extern "C" __global__ void k_scene_hist(const float *r,
                                        const float *g,
                                        const float *b, int W, int H,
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
        unsigned lum=clip16(int(r[si]*.2627f+g[si]*.678f+b[si]*.0593f+.5f));
        atomicAdd(&sh[lum >> 8], 1u);
    }
    __syncthreads();
    for (int t = threadIdx.x; t < 256; t += blockDim.x) atomicAdd(&ghist[t], sh[t]);
}

extern "C" __global__ void k_display(const float *r,
                                     const float *g,
                                     const float *b, int W, int H,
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
            agxMapPixel(r[si],g[si],b[si], h, yLut, oetf, rr,
                        gg, bb);
        } else {
            rr = ((int)lut[clip16(int(r[si]))] + triDither(h, 0)) >> 6;
            gg = ((int)lut[clip16(int(g[si]))] + triDither(h, 12)) >> 6;
            bb = ((int)lut[clip16(int(b[si]))] + triDither(h, 24)) >> 6;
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
        float* rr,float* gg,float* bb){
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
    rr[i]=a*R+b*G+c*B;gg[i]=d*R+e*G+f*B;bb[i]=g*R+h1*G+j*B;
}
extern "C" __global__ void k_rgba(const unsigned int* src,unsigned int* dst,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int i=y*w+x; unsigned v=src[i];
    dst[i]=(v&0xff00ff00u)|((v&255u)<<16)|((v>>16)&255u);
}

__device__ void correctDcp(float &r,float &g,float &b,
                const float* table,int hues,int sats){
    // Linear Rec.2020 -> ProPhoto RGB, hue in turns.
    float a=.83518868f*r+.04882602f*g+.11598230f*b;
    float c=.05401351f*r+.92892942f*g+.01705908f*b;
    float d=fmaxf(0.f,-.00234574f*r+.03631857f*g+.96602617f*b);
    float h,s,v;
    agxRgbToHsv(fmaxf(0.f,a),fmaxf(0.f,c),d,h,s,v);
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
    r=1.20065165f*a-.05751195f*c-.14313612f*d;
    g=-.06991487f*a+1.08060077f*c-.01068829f*d;
    b=.00554397f*a-.04076575f*c+1.03522291f*d;
}
extern "C" __global__ void k_dcp(float*r,float*g,float*b,int w,int h,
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
