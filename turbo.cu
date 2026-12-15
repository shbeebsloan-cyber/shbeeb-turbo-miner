// ShbeebHash v1 "turbo" engine for NVIDIA cards with int8 tensor cores (compute capability 8.0+:
// RTX 30/40/50, A-series, L4, L40S, A100, H100, Blackwell). Compiled at run time by CuPy (NVRTC); needs no
// CUDA headers because the tensor-core instruction is written as inline PTX.
//
// Why it is faster than the stock CUDA engine (shbeebhash.cl + cuBLAS SGEMM):
//   1. ShbeebHash only keeps the LOW BYTE of every C value, so C only matters mod 256. Inputs are in
//      [-64, 63], so they are exact int8, and an int8 x int8 -> int32 tensor-core product gives exactly the
//      right low byte. Int8 tensor cores run 8-30x the float32 rate the stock engine uses.
//   2. The A tables are never written to memory: each GEMM tile makes its slice of A straight from the
//      nonce's 64-bit seed (SplitMix64) into shared memory. The stock engine writes and reads 64 KB of
//      float A per guess.
//   3. The GEMM writes 1 byte per result (16 KB per guess) instead of a 4-byte float (64 KB), and batches are
//      split into chunks small enough to stay in the L2 cache between the GEMM and the SHA-256 pass.
//   4. The SHA-256 pass reads 16 bytes per load instead of 1 float per byte, and runs on a second stream
//      so it overlaps the next chunk's GEMM.
//
// Kernels (all "extern C"):
//   seeds   one thread per nonce: seedA = SHA256d(header) folded to 64 bits (as the reference)
//   gemm_tc 256 threads make a 128x128 tile of C = A x B with mma.sync m16n8k32 s8, keep low bytes
//   finish  one thread per nonce: digest = SHA256(low bytes), pow = SHA256d(header || digest), compare

typedef unsigned int uint;
typedef unsigned long long u64;
typedef unsigned char uchar;
typedef unsigned short ushort;

#define NROWS 32
#define KDIM 512
#define MDIM 512
#define LOWBYTES (NROWS * MDIM)  // 16384 low bytes per nonce

__constant__ uint SHA_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

__device__ __forceinline__ uint rotr(uint x, int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ uint bswap32(uint x) { return __byte_perm(x, 0, 0x0123); }

__device__ __forceinline__ void sha_init(uint *s) {
    s[0] = 0x6a09e667; s[1] = 0xbb67ae85; s[2] = 0x3c6ef372; s[3] = 0xa54ff53a;
    s[4] = 0x510e527f; s[5] = 0x9b05688c; s[6] = 0x1f83d9ab; s[7] = 0x5be0cd19;
}

// One compression. w: 16 big-endian message words (used as the rolling schedule, overwritten).
__device__ __forceinline__ void sha_block(uint *s, uint *w) {
    uint a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        uint wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            uint s0 = rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3);
            uint s1 = rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10);
            wi = w[i & 15] = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
        }
        uint S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint ch = (e & f) ^ (~e & g);
        uint t1 = h + S1 + ch + SHA_K[i] + wi;
        uint S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint mj = (a & b) ^ (a & c) ^ (b & c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + S0 + mj;
    }
    s[0] += a; s[1] += b; s[2] += c; s[3] += d; s[4] += e; s[5] += f; s[6] += g; s[7] += h;
}

// SHA256 of a 32-byte message given as 8 big-endian words
__device__ __forceinline__ void sha_32(const uint *in, uint *out) {
    uint w[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) w[i] = in[i];
    w[8] = 0x80000000;
    #pragma unroll
    for (int i = 9; i < 15; i++) w[i] = 0;
    w[15] = 256;
    sha_init(out);
    sha_block(out, w);
}

__device__ __forceinline__ void header_words(const uchar *prefix, uint nonce, uint *hw) {
    #pragma unroll
    for (int i = 0; i < 19; i++)
        hw[i] = ((uint)prefix[4 * i] << 24) | ((uint)prefix[4 * i + 1] << 16) | ((uint)prefix[4 * i + 2] << 8) | prefix[4 * i + 3];
    hw[19] = bswap32(nonce);
}

extern "C" __global__ void seeds(const uchar *prefix, uint start, u64 *seed_out, uint count) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    uint hw[20], s1[8], s2[8], w[16];
    header_words(prefix, start + n, hw);
    sha_init(s1);
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(s1, w);
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    w[4] = 0x80000000;
    #pragma unroll
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 80 * 8;
    sha_block(s1, w);
    sha_32(s1, s2);
    u64 v = 0;
    #pragma unroll
    for (int q = 0; q < 4; q++) v ^= (u64)bswap32(s2[2 * q]) | ((u64)bswap32(s2[2 * q + 1]) << 32);
    seed_out[n] = v;
}

// 8 table values of word w (values w*8 .. w*8+7) packed as int8 bytes, little-endian.
__device__ __forceinline__ u64 splitmix_word(u64 seed, uint w) {
    u64 z = seed + (u64)(w + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    // per byte: (b & 0x7F) - 64 as int8, without borrows between bytes
    u64 x = z & 0x7F7F7F7F7F7F7F7FULL;
    return ((x | 0x8080808080808080ULL) - 0x4040404040404040ULL) ^ 0x8080808080808080ULL;
}

__device__ __forceinline__ void mma_s8(int *c, const uint *a, const uint *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#define BM 128   // rows per block tile (= 4 nonces)
#define BN 128   // columns per block tile
#define BK 64    // k per shared-memory stage
#define LDS 80   // bytes per shared row: 64 + 16 padding, makes fragment reads bank-conflict free

// seeds: one 64-bit seed per nonce of this chunk. Bt: B transposed (512 n x 512 k, int8).
// L: low bytes, row-major (chunk*32 rows x 512). grid = (512/BN, chunk*32/BM), block = 256.
extern "C" __global__ void __launch_bounds__(256)
gemm_tc(const u64 *__restrict__ seeds_in, const uchar *__restrict__ Bt, uchar *__restrict__ L) {
    __shared__ __align__(16) uchar As[BM * LDS];
    __shared__ __align__(16) uchar Bs[BN * LDS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // warp tile: 64 rows x 32 cols
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    // A generation: thread makes word kw (8 k-values) of row i=tid>>3 for each of the tile's 4 nonces.
    const int ai = tid >> 3, akw = tid & 7;
    u64 seed[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) seed[q] = seeds_in[row0 / NROWS + q];
    // B loading: two 16-byte pieces per thread per stage
    const int bn0 = tid >> 2, bc = (tid & 3) * 16;

    int acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0;

    for (int kt = 0; kt < KDIM; kt += BK) {
        const uint w = ai * (KDIM / 8) + kt / 8 + akw;
        #pragma unroll
        for (int q = 0; q < 4; q++)
            *(u64 *)&As[(ai + NROWS * q) * LDS + akw * 8] = splitmix_word(seed[q], w);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int n = bn0 + 64 * p;
            *(uint4 *)&Bs[n * LDS + bc] = *(const uint4 *)&Bt[(size_t)(col0 + n) * KDIM + kt + bc];
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint a[4][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                const int r = wm * 64 + mi * 16 + g;
                a[mi][0] = *(const uint *)&As[r * LDS + ks + t * 4];
                a[mi][1] = *(const uint *)&As[(r + 8) * LDS + ks + t * 4];
                a[mi][2] = *(const uint *)&As[r * LDS + ks + 16 + t * 4];
                a[mi][3] = *(const uint *)&As[(r + 8) * LDS + ks + 16 + t * 4];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int n = wn * 32 + ni * 8 + g;
                b[ni][0] = *(const uint *)&Bs[n * LDS + ks + t * 4];
                b[ni][1] = *(const uint *)&Bs[n * LDS + ks + 16 + t * 4];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_s8(acc[mi][ni], a[mi], b[ni]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const size_t r = row0 + wm * 64 + mi * 16 + g;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const int c = col0 + wn * 32 + ni * 8 + t * 2;
            const int *v = acc[mi][ni];
            *(ushort *)&L[r * MDIM + c] = (ushort)((v[0] & 0xFF) | ((v[1] & 0xFF) << 8));
            *(ushort *)&L[(r + 8) * MDIM + c] = (ushort)((v[2] & 0xFF) | ((v[3] & 0xFF) << 8));
        }
    }
}

// start: nonce of this chunk's first entry; off: index of that entry within the whole batch.
// found[0] = 1 + lowest winning batch index (start it at 0xffffffff). target: 32 bytes little-endian.
extern "C" __global__ void finish(const uchar *prefix, uint start, const uchar *L, const uchar *target,
                                  uint *found, uchar *all_hashes, uint keep_hashes, uint count, uint off) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const uint4 *p = (const uint4 *)(L + (size_t)n * LOWBYTES);
    uint d[8], w[16];
    sha_init(d);
    for (int b = 0; b < LOWBYTES / 64; b++) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint4 v = __ldg(p + b * 4 + q);
            w[4 * q] = bswap32(v.x); w[4 * q + 1] = bswap32(v.y);
            w[4 * q + 2] = bswap32(v.z); w[4 * q + 3] = bswap32(v.w);
        }
        sha_block(d, w);
    }
    w[0] = 0x80000000;
    #pragma unroll
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = LOWBYTES * 8;
    sha_block(d, w);

    uint hw[20], p1[8], p2[8];
    header_words(prefix, start + n, hw);
    sha_init(p1);
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(p1, w);
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    #pragma unroll
    for (int i = 0; i < 8; i++) w[4 + i] = d[i];
    w[12] = 0x80000000; w[13] = 0; w[14] = 0; w[15] = 112 * 8;
    sha_block(p1, w);
    sha_32(p1, p2);

    if (keep_hashes)
        for (int i = 0; i < 32; i++) all_hashes[(size_t)(off + n) * 32 + i] = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
    int below = 1;
    for (int i = 31; i >= 0; i--) {
        uchar hb = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
        uchar tb = target[i];
        if (hb < tb) { below = 1; break; }
        if (hb > tb) { below = 0; break; }
    }
    if (below) atomicMin(found, off + n + 1);
}

// ---------------------------------------------------------------------------------------------- v2
// gemm_v2: one block = 4 nonces x all 512 columns. A (128 x 512 int8) is generated ONCE into shared memory
// (no 4x regeneration), B tiles stream through a double buffer. Results are written as big-endian 32-bit
// words, nonce-interleaved: L32[w * cn + n] = low bytes 4w..4w+3 of nonce n, so finish_v2 reads coalesced.
// Dynamic shared memory: V2_SMEM bytes. grid = (cn / 4), block = 256.
#define ALD 528                       // A row stride: 512 + 16, conflict-free fragment reads
#define V2_SMEM (BM * ALD + 2 * BN * LDS)

extern "C" __global__ void __launch_bounds__(256)
gemm_v2(const u64 *__restrict__ seeds_in, const uchar *__restrict__ Bt, uint *__restrict__ L32, uint cn) {
    extern __shared__ __align__(16) uchar smem[];
    uchar *As = smem;
    uchar *Bs = smem + BM * ALD;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    const int nonce0 = blockIdx.x * 4;

    // A for 4 nonces: 128 rows x 64 words of 8 bytes
    #pragma unroll 4
    for (int j = 0; j < 32; j++) {
        const int q = tid + 256 * j, row = q >> 6, kw = q & 63;
        const u64 seed = seeds_in[nonce0 + (row >> 5)];
        *(u64 *)&As[row * ALD + kw * 8] = splitmix_word(seed, (row & 31) * 64 + kw);
    }
    const int bn0 = tid >> 2, bc = (tid & 3) * 16;
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int n = bn0 + 64 * p;
        *(uint4 *)&Bs[n * LDS + bc] = *(const uint4 *)&Bt[(size_t)n * KDIM + bc];
    }
    __syncthreads();

    int acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0;

    for (int s = 0; s < 32; s++) {           // stage = (column tile ct, k step kt)
        const int ct = s >> 3, kt = (s & 7) * BK;
        uchar *Bcur = Bs + (s & 1) * (BN * LDS);
        uint4 nb[2];
        if (s + 1 < 32) {
            const int ct1 = (s + 1) >> 3, kt1 = ((s + 1) & 7) * BK;
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int n = bn0 + 64 * p;
                nb[p] = *(const uint4 *)&Bt[(size_t)(ct1 * BN + n) * KDIM + kt1 + bc];
            }
        }
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint a[4][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                const int r = wm * 64 + mi * 16 + g;
                const int k0 = kt + ks + t * 4;
                a[mi][0] = *(const uint *)&As[r * ALD + k0];
                a[mi][1] = *(const uint *)&As[(r + 8) * ALD + k0];
                a[mi][2] = *(const uint *)&As[r * ALD + k0 + 16];
                a[mi][3] = *(const uint *)&As[(r + 8) * ALD + k0 + 16];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int n = wn * 32 + ni * 8 + g;
                b[ni][0] = *(const uint *)&Bcur[n * LDS + ks + t * 4];
                b[ni][1] = *(const uint *)&Bcur[n * LDS + ks + 16 + t * 4];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_s8(acc[mi][ni], a[mi], b[ni]);
        }
        if (s + 1 < 32) {
            uchar *Bnext = Bs + ((s + 1) & 1) * (BN * LDS);
            #pragma unroll
            for (int p = 0; p < 2; p++) *(uint4 *)&Bnext[(bn0 + 64 * p) * LDS + bc] = nb[p];
        }
        if ((s & 7) == 7) {                  // column tile done: store its low bytes, reset
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    int *v = acc[mi][ni];
                    const uint plo = ((v[0] & 0xFF) << 8) | (v[1] & 0xFF);   // row r,   cols c, c+1
                    const uint phi = ((v[2] & 0xFF) << 8) | (v[3] & 0xFF);   // row r+8, cols c, c+1
                    const uint recv = __shfl_xor_sync(0xffffffffu, (t & 1) ? plo : phi, 1);
                    const int row = wm * 64 + mi * 16 + g + ((t & 1) ? 8 : 0);
                    const int col = ct * BN + wn * 32 + ni * 8 + (t & ~1) * 2;
                    const uint word = (t & 1) ? ((recv << 16) | phi) : ((plo << 16) | recv);
                    const uint w = (row & 31) * (MDIM / 4) + col / 4;
                    L32[(size_t)w * cn + nonce0 + (row >> 5)] = word;
                    v[0] = v[1] = v[2] = v[3] = 0;
                }
            }
        }
        __syncthreads();
    }
}

// finish_v2: as finish, reading the nonce-interleaved big-endian words written by gemm_v2.
extern "C" __global__ void finish_v2(const uchar *prefix, uint start, const uint *L32, const uchar *target,
                                     uint *found, uchar *all_hashes, uint keep_hashes, uint count, uint off) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const uint *p = L32 + n;
    uint d[8], w[16];
    sha_init(d);
    for (int b = 0; b < LOWBYTES / 64; b++) {
        #pragma unroll
        for (int j = 0; j < 16; j++) w[j] = __ldg(p + (size_t)(b * 16 + j) * count);
        sha_block(d, w);
    }
    w[0] = 0x80000000;
    #pragma unroll
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = LOWBYTES * 8;
    sha_block(d, w);

    uint hw[20], p1[8], p2[8];
    header_words(prefix, start + n, hw);
    sha_init(p1);
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(p1, w);
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    #pragma unroll
    for (int i = 0; i < 8; i++) w[4 + i] = d[i];
    w[12] = 0x80000000; w[13] = 0; w[14] = 0; w[15] = 112 * 8;
    sha_block(p1, w);
    sha_32(p1, p2);

    if (keep_hashes)
        for (int i = 0; i < 32; i++) all_hashes[(size_t)(off + n) * 32 + i] = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
    int below = 1;
    for (int i = 31; i >= 0; i--) {
        uchar hb = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
        uchar tb = target[i];
        if (hb < tb) { below = 1; break; }
        if (hb > tb) { below = 0; break; }
    }
    if (below) atomicMin(found, off + n + 1);
}

// gemm_v3: gemm_tc tiling (fastest GEMM) with gemm_v2's nonce-interleaved big-endian output, for finish_v2.
// grid = (512/BN, cn*32/BM), block = 256.
extern "C" __global__ void __launch_bounds__(256)
gemm_v3(const u64 *__restrict__ seeds_in, const uchar *__restrict__ Bt, uint *__restrict__ L32, uint cn) {
    __shared__ __align__(16) uchar As[BM * LDS];
    __shared__ __align__(16) uchar Bs[BN * LDS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // warp tile: 64 rows x 32 cols
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    // A generation: thread makes word kw (8 k-values) of row i=tid>>3 for each of the tile's 4 nonces.
    const int ai = tid >> 3, akw = tid & 7;
    u64 seed[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) seed[q] = seeds_in[row0 / NROWS + q];
    // B loading: two 16-byte pieces per thread per stage
    const int bn0 = tid >> 2, bc = (tid & 3) * 16;

    int acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0;

    for (int kt = 0; kt < KDIM; kt += BK) {
        const uint w = ai * (KDIM / 8) + kt / 8 + akw;
        #pragma unroll
        for (int q = 0; q < 4; q++)
            *(u64 *)&As[(ai + NROWS * q) * LDS + akw * 8] = splitmix_word(seed[q], w);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int n = bn0 + 64 * p;
            *(uint4 *)&Bs[n * LDS + bc] = *(const uint4 *)&Bt[(size_t)(col0 + n) * KDIM + kt + bc];
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint a[4][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                const int r = wm * 64 + mi * 16 + g;
                a[mi][0] = *(const uint *)&As[r * LDS + ks + t * 4];
                a[mi][1] = *(const uint *)&As[(r + 8) * LDS + ks + t * 4];
                a[mi][2] = *(const uint *)&As[r * LDS + ks + 16 + t * 4];
                a[mi][3] = *(const uint *)&As[(r + 8) * LDS + ks + 16 + t * 4];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int n = wn * 32 + ni * 8 + g;
                b[ni][0] = *(const uint *)&Bs[n * LDS + ks + t * 4];
                b[ni][1] = *(const uint *)&Bs[n * LDS + ks + 16 + t * 4];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_s8(acc[mi][ni], a[mi], b[ni]);
        }
        __syncthreads();
    }

    const int nonce0 = row0 / NROWS;
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const int *v = acc[mi][ni];
            const uint plo = ((v[0] & 0xFF) << 8) | (v[1] & 0xFF);
            const uint phi = ((v[2] & 0xFF) << 8) | (v[3] & 0xFF);
            const uint recv = __shfl_xor_sync(0xffffffffu, (t & 1) ? plo : phi, 1);
            const int row = wm * 64 + mi * 16 + g + ((t & 1) ? 8 : 0);
            const int col = col0 + wn * 32 + ni * 8 + (t & ~1) * 2;
            const uint word = (t & 1) ? ((recv << 16) | phi) : ((plo << 16) | recv);
            L32[(size_t)((row & 31) * (MDIM / 4) + col / 4) * cn + nonce0 + (row >> 5)] = word;
        }
    }
}

// gemm_v4: gemm_tc tiling with a shared-memory staged, coalesced, nonce-interleaved store (for finish_v4).
// grid = (512/BN, cn*32/BM), block = 256.
extern "C" __global__ void __launch_bounds__(256)
gemm_v4(const u64 *__restrict__ seeds_in, const uchar *__restrict__ Bt, uint4 *__restrict__ L16, uint cn) {
    __shared__ __align__(16) uchar sm[(BM + BN) * LDS];   // A|B tiles; reused to stage the output
    uchar *As = sm, *Bs = sm + BM * LDS;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // warp tile: 64 rows x 32 cols
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    // A generation: thread makes word kw (8 k-values) of row i=tid>>3 for each of the tile's 4 nonces.
    const int ai = tid >> 3, akw = tid & 7;
    u64 seed[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) seed[q] = seeds_in[row0 / NROWS + q];
    // B loading: two 16-byte pieces per thread per stage
    const int bn0 = tid >> 2, bc = (tid & 3) * 16;

    int acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0;

    for (int kt = 0; kt < KDIM; kt += BK) {
        const uint w = ai * (KDIM / 8) + kt / 8 + akw;
        #pragma unroll
        for (int q = 0; q < 4; q++)
            *(u64 *)&As[(ai + NROWS * q) * LDS + akw * 8] = splitmix_word(seed[q], w);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int n = bn0 + 64 * p;
            *(uint4 *)&Bs[n * LDS + bc] = *(const uint4 *)&Bt[(size_t)(col0 + n) * KDIM + kt + bc];
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint a[4][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                const int r = wm * 64 + mi * 16 + g;
                a[mi][0] = *(const uint *)&As[r * LDS + ks + t * 4];
                a[mi][1] = *(const uint *)&As[(r + 8) * LDS + ks + t * 4];
                a[mi][2] = *(const uint *)&As[r * LDS + ks + 16 + t * 4];
                a[mi][3] = *(const uint *)&As[(r + 8) * LDS + ks + 16 + t * 4];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int n = wn * 32 + ni * 8 + g;
                b[ni][0] = *(const uint *)&Bs[n * LDS + ks + t * 4];
                b[ni][1] = *(const uint *)&Bs[n * LDS + ks + 16 + t * 4];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_s8(acc[mi][ni], a[mi], b[ni]);
        }
        __syncthreads();
    }

    // stage the 128x128 low-byte tile, then write it out as 16-byte chunks interleaved by nonce:
    // L16[c * cn + n] = bytes 16c..16c+15 of nonce n's 16384-byte low-byte string.
    #define SOFF(r) ((r) * 144 + ((r) >> 5) * 32)
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const int r = wm * 64 + mi * 16 + g;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const int c = wn * 32 + ni * 8 + t * 2;
            const int *v = acc[mi][ni];
            *(ushort *)&sm[SOFF(r) + c] = (ushort)((v[0] & 0xFF) | ((v[1] & 0xFF) << 8));
            *(ushort *)&sm[SOFF(r + 8) + c] = (ushort)((v[2] & 0xFF) | ((v[3] & 0xFF) << 8));
        }
    }
    __syncthreads();
    const int nonce0 = row0 / NROWS;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int idx = tid + 256 * k, q = idx & 3, j = (idx >> 2) & 7, i = idx >> 5;
        const uint4 val = *(const uint4 *)&sm[SOFF(q * 32 + i) + j * 16];
        L16[(size_t)(i * 32 + col0 / 16 + j) * cn + nonce0 + q] = val;
    }
    #undef SOFF
}

// finish_v4: reads gemm_v4's nonce-interleaved 16-byte chunks (fully coalesced), else as finish.
extern "C" __global__ void finish_v4(const uchar *prefix, uint start, const uint4 *L16, const uchar *target,
                                     uint *found, uchar *all_hashes, uint keep_hashes, uint count, uint off) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const uint4 *p = L16 + n;
    uint d[8], w[16];
    sha_init(d);
    for (int b = 0; b < LOWBYTES / 64; b++) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint4 v = __ldg(p + (size_t)(b * 4 + q) * count);
            w[4 * q] = bswap32(v.x); w[4 * q + 1] = bswap32(v.y);
            w[4 * q + 2] = bswap32(v.z); w[4 * q + 3] = bswap32(v.w);
        }
        sha_block(d, w);
    }
    w[0] = 0x80000000;
    #pragma unroll
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = LOWBYTES * 8;
    sha_block(d, w);

    uint hw[20], p1[8], p2[8];
    header_words(prefix, start + n, hw);
    sha_init(p1);
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(p1, w);
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    #pragma unroll
    for (int i = 0; i < 8; i++) w[4 + i] = d[i];
    w[12] = 0x80000000; w[13] = 0; w[14] = 0; w[15] = 112 * 8;
    sha_block(p1, w);
    sha_32(p1, p2);

    if (keep_hashes)
        for (int i = 0; i < 32; i++) all_hashes[(size_t)(off + n) * 32 + i] = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
    int below = 1;
    for (int i = 31; i >= 0; i--) {
        uchar hb = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
        uchar tb = target[i];
        if (hb < tb) { below = 1; break; }
        if (hb > tb) { below = 0; break; }
    }
    if (below) atomicMin(found, off + n + 1);
}

// ---------------------------------------------------------------------------------------------- v5
// gemm_v5: gemm_v4's tiling and coalesced nonce-interleaved store, plus
//  - ldmatrix.x4 fragment loads (6 shared loads per 16 MMAs instead of 24),
//  - a two-stage shared-memory pipeline: B arrives by cp.async and A is generated for stage s+1 while
//    stage s is multiplied, with one barrier per stage,
//  - persistent blocks (tile loop) so a smaller grid can leave SM room for finish_v4 on another stream.
// tile t: column block t & 3, nonces 4*(t >> 2) .. +3. grid = (G), block = 256.
#define V5_STG ((BM + BN) * LDS)

__device__ __forceinline__ void ldsm4(uint &r0, uint &r1, uint &r2, uint &r3, const uchar *p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void cp16(uchar *dst, const uchar *src) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
}

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_v5(const u64 *__restrict__ seeds_in, const uchar *__restrict__ Bt, uint4 *__restrict__ L16, uint cn, uint ntiles) {
    __shared__ __align__(16) uchar sm[2 * V5_STG];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    const int ai = tid >> 3, akw = tid & 7;          // A generation: row ai of each of the 4 nonces, word akw
    const int bn0 = tid >> 2, bc = (tid & 3) * 16;   // B copy: rows bn0, bn0+64, 16 bytes at bc
    // ldmatrix lane addresses (byte offsets inside a stage)
    const int a_off = (wm * 64 + (lane & 15)) * LDS + (lane >> 4) * 16;
    const int b_off = BM * LDS + (wn * 32 + (lane & 7) + ((lane >> 4) << 3)) * LDS + ((lane >> 3) & 1) * 16;

    for (uint tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int col0 = (tile & 3) * BN, nonce0 = (tile >> 2) * 4;
        u64 seed[4];
        #pragma unroll
        for (int q = 0; q < 4; q++) seed[q] = seeds_in[nonce0 + q];
        const uchar *bsrc = Bt + (size_t)(col0 + bn0) * KDIM + bc;

        int acc[4][4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; mi++)
            #pragma unroll
            for (int ni = 0; ni < 4; ni++)
                #pragma unroll
                for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0;

        // stage 0
        {
            uchar *st = sm;
            cp16(st + BM * LDS + bn0 * LDS + bc, bsrc);
            cp16(st + BM * LDS + (bn0 + 64) * LDS + bc, bsrc + 64 * KDIM);
            asm volatile("cp.async.commit_group;\n");
            #pragma unroll
            for (int q = 0; q < 4; q++)
                *(u64 *)&st[(ai + NROWS * q) * LDS + akw * 8] = splitmix_word(seed[q], ai * (KDIM / 8) + akw);
        }
        #pragma unroll 1
        for (int s = 0; s < KDIM / BK; s++) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            if (s + 1 < KDIM / BK) {
                uchar *st = sm + ((s + 1) & 1) * V5_STG;
                const int kt = (s + 1) * BK;
                cp16(st + BM * LDS + bn0 * LDS + bc, bsrc + kt);
                cp16(st + BM * LDS + (bn0 + 64) * LDS + bc, bsrc + 64 * KDIM + kt);
                asm volatile("cp.async.commit_group;\n");
                #pragma unroll
                for (int q = 0; q < 4; q++)
                    *(u64 *)&st[(ai + NROWS * q) * LDS + akw * 8] =
                        splitmix_word(seed[q], ai * (KDIM / 8) + kt / 8 + akw);
            }
            const uchar *cur = sm + (s & 1) * V5_STG;
            #pragma unroll
            for (int ks = 0; ks < BK; ks += 32) {
                uint a[4][4], b[4][2];
                #pragma unroll
                for (int mi = 0; mi < 4; mi++)
                    ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], cur + a_off + mi * 16 * LDS + ks);
                #pragma unroll
                for (int np = 0; np < 2; np++)
                    ldsm4(b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1],
                          cur + b_off + np * 16 * LDS + ks);
                #pragma unroll
                for (int mi = 0; mi < 4; mi++)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ni++) mma_s8(acc[mi][ni], a[mi], b[ni]);
            }
        }
        __syncthreads();   // all warps done reading the last stage before it becomes the staging area
        #define SOFF(r) ((r) * 144 + ((r) >> 5) * 32)
        #pragma unroll
        for (int mi = 0; mi < 4; mi++) {
            const int r = wm * 64 + mi * 16 + g;
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int c = wn * 32 + ni * 8 + t * 2;
                const int *v = acc[mi][ni];
                *(ushort *)&sm[SOFF(r) + c] = (ushort)((v[0] & 0xFF) | ((v[1] & 0xFF) << 8));
                *(ushort *)&sm[SOFF(r + 8) + c] = (ushort)((v[2] & 0xFF) | ((v[3] & 0xFF) << 8));
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int idx = tid + 256 * k, q = idx & 3, j = (idx >> 2) & 7, i = idx >> 5;
            const uint4 val = *(const uint4 *)&sm[SOFF(q * 32 + i) + j * 16];
            L16[(size_t)(i * 32 + col0 / 16 + j) * cn + nonce0 + q] = val;
        }
        #undef SOFF
        __syncthreads();   // staging area is stage 0 of the next tile
    }
}

// ---------------------------------------------------------------------------------------------- v6
// Row-streamed: SHA-256 eats each nonce's 16 KB low-byte string in order, 512 bytes (one C row) at a time.
// So for row i = 0..31: gemm_v6 makes row i of every nonce in the chunk (cn x 512 bytes, L2-sized), then
// sha_v6 absorbs those 8 blocks per nonce into a running state. The low bytes never go out to DRAM.
// Slot layout: L16[c * cn + n] = bytes 16c..16c+15 of row i of nonce n (c = 0..31).
// gemm_v6 grid = (512/BN, ceil(cn/128)), block 256: a tile is 128 nonces x 128 columns.
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_v6(const u64 *__restrict__ seeds_in, const uchar *__restrict__ Bt, uint4 *__restrict__ L16, uint cn, uint row) {
    __shared__ __align__(16) uchar sm[2 * V5_STG];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    const int col0 = blockIdx.x * BN;
    const uint n0 = blockIdx.y * 128;
    const int ar = tid >> 1, akw0 = (tid & 1) * 4;          // A: tile row ar (= nonce n0+ar), words akw0..+3
    const u64 seed = seeds_in[min(n0 + ar, cn - 1)];
    const uint wbase = row * (KDIM / 8);
    const int bn0 = tid >> 2, bc = (tid & 3) * 16;
    const int a_off = (wm * 64 + (lane & 15)) * LDS + (lane >> 4) * 16;
    const int b_off = BM * LDS + (wn * 32 + (lane & 7) + ((lane >> 4) << 3)) * LDS + ((lane >> 3) & 1) * 16;
    const uchar *bsrc = Bt + (size_t)(col0 + bn0) * KDIM + bc;

    int acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0;
    {
        uchar *st = sm;
        cp16(st + BM * LDS + bn0 * LDS + bc, bsrc);
        cp16(st + BM * LDS + (bn0 + 64) * LDS + bc, bsrc + 64 * KDIM);
        asm volatile("cp.async.commit_group;\n");
        #pragma unroll
        for (int q = 0; q < 4; q++)
            *(u64 *)&st[ar * LDS + (akw0 + q) * 8] = splitmix_word(seed, wbase + akw0 + q);
    }
    #pragma unroll 1
    for (int s = 0; s < KDIM / BK; s++) {
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (s + 1 < KDIM / BK) {
            uchar *st = sm + ((s + 1) & 1) * V5_STG;
            const int kt = (s + 1) * BK;
            cp16(st + BM * LDS + bn0 * LDS + bc, bsrc + kt);
            cp16(st + BM * LDS + (bn0 + 64) * LDS + bc, bsrc + 64 * KDIM + kt);
            asm volatile("cp.async.commit_group;\n");
            #pragma unroll
            for (int q = 0; q < 4; q++)
                *(u64 *)&st[ar * LDS + (akw0 + q) * 8] = splitmix_word(seed, wbase + kt / 8 + akw0 + q);
        }
        const uchar *cur = sm + (s & 1) * V5_STG;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint a[4][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], cur + a_off + mi * 16 * LDS + ks);
            #pragma unroll
            for (int np = 0; np < 2; np++)
                ldsm4(b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1],
                      cur + b_off + np * 16 * LDS + ks);
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_s8(acc[mi][ni], a[mi], b[ni]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const int r = wm * 64 + mi * 16 + g;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const int c = wn * 32 + ni * 8 + t * 2;
            const int *v = acc[mi][ni];
            *(ushort *)&sm[r * 144 + c] = (ushort)((v[0] & 0xFF) | ((v[1] & 0xFF) << 8));
            *(ushort *)&sm[(r + 8) * 144 + c] = (ushort)((v[2] & 0xFF) | ((v[3] & 0xFF) << 8));
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int idx = tid + 256 * k, r = idx & 127, j = idx >> 7;
        if (n0 + r < cn) L16[(size_t)(col0 / 16 + j) * cn + n0 + r] = *(const uint4 *)&sm[r * 144 + j * 16];
    }
}

// sha_v6: absorb row `row` (8 SHA blocks) of each nonce; state[j * count + n] carries the 8 state words.
// After row 31 it finishes like finish_v4.
extern "C" __global__ void sha_v6(const uchar *prefix, uint start, const uint4 *L16, uint *state, const uchar *target,
                                  uint *found, uchar *all_hashes, uint keep_hashes, uint count, uint off, uint row) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    uint d[8], w[16];
    if (row == 0) sha_init(d);
    else {
        #pragma unroll
        for (int j = 0; j < 8; j++) d[j] = state[(size_t)j * count + n];
    }
    const uint4 *p = L16 + n;
    #pragma unroll 1
    for (int b = 0; b < 8; b++) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint4 v = __ldcs(p + (size_t)(b * 4 + q) * count);
            w[4 * q] = bswap32(v.x); w[4 * q + 1] = bswap32(v.y);
            w[4 * q + 2] = bswap32(v.z); w[4 * q + 3] = bswap32(v.w);
        }
        sha_block(d, w);
    }
    if (row < NROWS - 1) {
        #pragma unroll
        for (int j = 0; j < 8; j++) state[(size_t)j * count + n] = d[j];
        return;
    }
    w[0] = 0x80000000;
    #pragma unroll
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = LOWBYTES * 8;
    sha_block(d, w);

    uint hw[20], p1[8], p2[8];
    header_words(prefix, start + n, hw);
    sha_init(p1);
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(p1, w);
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    #pragma unroll
    for (int i = 0; i < 8; i++) w[4 + i] = d[i];
    w[12] = 0x80000000; w[13] = 0; w[14] = 0; w[15] = 112 * 8;
    sha_block(p1, w);
    sha_32(p1, p2);

    if (keep_hashes)
        for (int i = 0; i < 32; i++) all_hashes[(size_t)(off + n) * 32 + i] = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
    int below = 1;
    for (int i = 31; i >= 0; i--) {
        uchar hb = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
        uchar tb = target[i];
        if (hb < tb) { below = 1; break; }
        if (hb > tb) { below = 0; break; }
    }
    if (below) atomicMin(found, off + n + 1);
}

// ---------------------------------------------------------------------------------------------- v7
// v6 with A made once per guess: the SHA pass of row i generates row i+1 of A (64 SplitMix64 words per
// nonce) into A16[c * cn + n] (16 bytes c of nonce n's A row), and gemm_v7 copies A tiles in with cp.async
// like B. gemm_v6 regenerated each A word in all four column tiles.
__device__ __forceinline__ void agen_row(u64 seed, uint row, uint4 *A16, uint n, uint cn) {
    #pragma unroll 4
    for (int c = 0; c < 32; c++) {
        const u64 lo = splitmix_word(seed, row * (KDIM / 8) + 2 * c);
        const u64 hi = splitmix_word(seed, row * (KDIM / 8) + 2 * c + 1);
        A16[(size_t)c * cn + n] = make_uint4((uint)lo, (uint)(lo >> 32), (uint)hi, (uint)(hi >> 32));
    }
}
extern "C" __global__ void agen_v7(const u64 *seeds_in, uint4 *A16, uint cn, uint row) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < cn) agen_row(seeds_in[n], row, A16, n, cn);
}
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_v7(const uint4 *__restrict__ A16, const uchar *__restrict__ Bt, uint4 *__restrict__ L16, uint cn) {
    __shared__ __align__(16) uchar sm[2 * V5_STG];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    const int col0 = blockIdx.x * BN;
    const uint n0 = blockIdx.y * 128;
    const int ar = tid & 127, aseg = tid >> 7;               // A: tile row ar, 16-byte segments aseg, aseg+2
    const uint4 *asrc = A16 + min(n0 + ar, cn - 1);
    const int bn0 = tid >> 2, bc = (tid & 3) * 16;
    const int a_off = (wm * 64 + (lane & 15)) * LDS + (lane >> 4) * 16;
    const int b_off = BM * LDS + (wn * 32 + (lane & 7) + ((lane >> 4) << 3)) * LDS + ((lane >> 3) & 1) * 16;
    const uchar *bsrc = Bt + (size_t)(col0 + bn0) * KDIM + bc;

    int acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0;
    {
        uchar *st = sm;
        cp16(st + BM * LDS + bn0 * LDS + bc, bsrc);
        cp16(st + BM * LDS + (bn0 + 64) * LDS + bc, bsrc + 64 * KDIM);
        asm volatile("cp.async.commit_group;\n");
        cp16(st + ar * LDS + aseg * 16, (const uchar *)(asrc + (size_t)aseg * cn));
        cp16(st + ar * LDS + (aseg + 2) * 16, (const uchar *)(asrc + (size_t)(aseg + 2) * cn));
        asm volatile("cp.async.commit_group;\n");
    }
    #pragma unroll 1
    for (int s = 0; s < KDIM / BK; s++) {
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (s + 1 < KDIM / BK) {
            uchar *st = sm + ((s + 1) & 1) * V5_STG;
            const int kt = (s + 1) * BK;
            cp16(st + BM * LDS + bn0 * LDS + bc, bsrc + kt);
            cp16(st + BM * LDS + (bn0 + 64) * LDS + bc, bsrc + 64 * KDIM + kt);
            cp16(st + ar * LDS + aseg * 16, (const uchar *)(asrc + (size_t)(kt / 16 + aseg) * cn));
            cp16(st + ar * LDS + (aseg + 2) * 16, (const uchar *)(asrc + (size_t)(kt / 16 + aseg + 2) * cn));
            asm volatile("cp.async.commit_group;\n");
        }
        const uchar *cur = sm + (s & 1) * V5_STG;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint a[4][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], cur + a_off + mi * 16 * LDS + ks);
            #pragma unroll
            for (int np = 0; np < 2; np++)
                ldsm4(b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1],
                      cur + b_off + np * 16 * LDS + ks);
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_s8(acc[mi][ni], a[mi], b[ni]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const int r = wm * 64 + mi * 16 + g;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const int c = wn * 32 + ni * 8 + t * 2;
            const int *v = acc[mi][ni];
            *(ushort *)&sm[r * 144 + c] = (ushort)((v[0] & 0xFF) | ((v[1] & 0xFF) << 8));
            *(ushort *)&sm[(r + 8) * 144 + c] = (ushort)((v[2] & 0xFF) | ((v[3] & 0xFF) << 8));
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int idx = tid + 256 * k, r = idx & 127, j = idx >> 7;
        if (n0 + r < cn) L16[(size_t)(col0 / 16 + j) * cn + n0 + r] = *(const uint4 *)&sm[r * 144 + j * 16];
    }
}

extern "C" __global__ void sha_v7(const uchar *prefix, uint start, const uint4 *L16, uint *state, const u64 *seeds_in, uint4 *A16, const uchar *target,
                                  uint *found, uchar *all_hashes, uint keep_hashes, uint count, uint off, uint row) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    uint d[8], w[16];
    if (row == 0) sha_init(d);
    else {
        #pragma unroll
        for (int j = 0; j < 8; j++) d[j] = state[(size_t)j * count + n];
    }
    const uint4 *p = L16 + n;
    #pragma unroll 1
    for (int b = 0; b < 8; b++) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint4 v = __ldcs(p + (size_t)(b * 4 + q) * count);
            w[4 * q] = bswap32(v.x); w[4 * q + 1] = bswap32(v.y);
            w[4 * q + 2] = bswap32(v.z); w[4 * q + 3] = bswap32(v.w);
        }
        sha_block(d, w);
    }
    if (row < NROWS - 1) {
        #pragma unroll
        for (int j = 0; j < 8; j++) state[(size_t)j * count + n] = d[j];
        agen_row(seeds_in[n], row + 1, A16, n, count);   // A row for the next gemm_v7, made once per nonce
        return;
    }
    w[0] = 0x80000000;
    #pragma unroll
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = LOWBYTES * 8;
    sha_block(d, w);

    uint hw[20], p1[8], p2[8];
    header_words(prefix, start + n, hw);
    sha_init(p1);
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(p1, w);
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    #pragma unroll
    for (int i = 0; i < 8; i++) w[4 + i] = d[i];
    w[12] = 0x80000000; w[13] = 0; w[14] = 0; w[15] = 112 * 8;
    sha_block(p1, w);
    sha_32(p1, p2);

    if (keep_hashes)
        for (int i = 0; i < 32; i++) all_hashes[(size_t)(off + n) * 32 + i] = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
    int below = 1;
    for (int i = 31; i >= 0; i--) {
        uchar hb = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
        uchar tb = target[i];
        if (hb < tb) { below = 1; break; }
        if (hb > tb) { below = 0; break; }
    }
    if (below) atomicMin(found, off + n + 1);
}

// ---------------------------------------------------------------------------------------------- v8
// v6 kernels run side by side instead of in turn: gemm_v8 is gemm_v6 as a persistent tile loop (grid = a few
// blocks per SM, leaving registers and warps free), and the launcher puts it and sha_v8 on two streams with two
// row buffers, so the tensor-core GEMM of row r+1 overlaps the integer SHA of row r on the same SMs.
// sha_v8 is sha_v6 capped at 85 registers so it fits beside the GEMM blocks.
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_v8(const u64 *__restrict__ seeds_in, const uchar *__restrict__ Bt, uint4 *__restrict__ L16, uint cn, uint row, uint ntiles) {
    __shared__ __align__(16) uchar sm[2 * V5_STG];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll 1
    for (uint tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
    const int col0 = (tile & 3) * BN;
    const uint n0 = (tile >> 2) * 128;
    __syncthreads();
    const int ar = tid >> 1, akw0 = (tid & 1) * 4;          // A: tile row ar (= nonce n0+ar), words akw0..+3
    const u64 seed = seeds_in[min(n0 + ar, cn - 1)];
    const uint wbase = row * (KDIM / 8);
    const int bn0 = tid >> 2, bc = (tid & 3) * 16;
    const int a_off = (wm * 64 + (lane & 15)) * LDS + (lane >> 4) * 16;
    const int b_off = BM * LDS + (wn * 32 + (lane & 7) + ((lane >> 4) << 3)) * LDS + ((lane >> 3) & 1) * 16;
    const uchar *bsrc = Bt + (size_t)(col0 + bn0) * KDIM + bc;

    int acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0;
    {
        uchar *st = sm;
        cp16(st + BM * LDS + bn0 * LDS + bc, bsrc);
        cp16(st + BM * LDS + (bn0 + 64) * LDS + bc, bsrc + 64 * KDIM);
        asm volatile("cp.async.commit_group;\n");
        #pragma unroll
        for (int q = 0; q < 4; q++)
            *(u64 *)&st[ar * LDS + (akw0 + q) * 8] = splitmix_word(seed, wbase + akw0 + q);
    }
    #pragma unroll 1
    for (int s = 0; s < KDIM / BK; s++) {
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (s + 1 < KDIM / BK) {
            uchar *st = sm + ((s + 1) & 1) * V5_STG;
            const int kt = (s + 1) * BK;
            cp16(st + BM * LDS + bn0 * LDS + bc, bsrc + kt);
            cp16(st + BM * LDS + (bn0 + 64) * LDS + bc, bsrc + 64 * KDIM + kt);
            asm volatile("cp.async.commit_group;\n");
            #pragma unroll
            for (int q = 0; q < 4; q++)
                *(u64 *)&st[ar * LDS + (akw0 + q) * 8] = splitmix_word(seed, wbase + kt / 8 + akw0 + q);
        }
        const uchar *cur = sm + (s & 1) * V5_STG;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint a[4][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], cur + a_off + mi * 16 * LDS + ks);
            #pragma unroll
            for (int np = 0; np < 2; np++)
                ldsm4(b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1],
                      cur + b_off + np * 16 * LDS + ks);
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_s8(acc[mi][ni], a[mi], b[ni]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const int r = wm * 64 + mi * 16 + g;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const int c = wn * 32 + ni * 8 + t * 2;
            const int *v = acc[mi][ni];
            *(ushort *)&sm[r * 144 + c] = (ushort)((v[0] & 0xFF) | ((v[1] & 0xFF) << 8));
            *(ushort *)&sm[(r + 8) * 144 + c] = (ushort)((v[2] & 0xFF) | ((v[3] & 0xFF) << 8));
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int idx = tid + 256 * k, r = idx & 127, j = idx >> 7;
        if (n0 + r < cn) L16[(size_t)(col0 / 16 + j) * cn + n0 + r] = *(const uint4 *)&sm[r * 144 + j * 16];
    }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) sha_v8(const uchar *prefix, uint start, const uint4 *L16, uint *state, const uchar *target,
                                  uint *found, uchar *all_hashes, uint keep_hashes, uint count, uint off, uint row) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    uint d[8], w[16];
    if (row == 0) sha_init(d);
    else {
        #pragma unroll
        for (int j = 0; j < 8; j++) d[j] = state[(size_t)j * count + n];
    }
    const uint4 *p = L16 + n;
    #pragma unroll 1
    for (int b = 0; b < 8; b++) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint4 v = __ldcs(p + (size_t)(b * 4 + q) * count);
            w[4 * q] = bswap32(v.x); w[4 * q + 1] = bswap32(v.y);
            w[4 * q + 2] = bswap32(v.z); w[4 * q + 3] = bswap32(v.w);
        }
        sha_block(d, w);
    }
    if (row < NROWS - 1) {
        #pragma unroll
        for (int j = 0; j < 8; j++) state[(size_t)j * count + n] = d[j];
        return;
    }
    w[0] = 0x80000000;
    #pragma unroll
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = LOWBYTES * 8;
    sha_block(d, w);

    uint hw[20], p1[8], p2[8];
    header_words(prefix, start + n, hw);
    sha_init(p1);
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(p1, w);
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    #pragma unroll
    for (int i = 0; i < 8; i++) w[4 + i] = d[i];
    w[12] = 0x80000000; w[13] = 0; w[14] = 0; w[15] = 112 * 8;
    sha_block(p1, w);
    sha_32(p1, p2);

    if (keep_hashes)
        for (int i = 0; i < 32; i++) all_hashes[(size_t)(off + n) * 32 + i] = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
    int below = 1;
    for (int i = 31; i >= 0; i--) {
        uchar hb = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
        uchar tb = target[i];
        if (hb < tb) { below = 1; break; }
        if (hb > tb) { below = 0; break; }
    }
    if (below) atomicMin(found, off + n + 1);
}
