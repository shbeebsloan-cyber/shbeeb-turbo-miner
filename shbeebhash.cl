// ShbeebHash v1 on the GPU. Specification: shbeebhash.py.
// Compiles as OpenCL (AMD/Intel/Apple/NVIDIA, gpu_miner.py --device opencl) and as CUDA through CuPy/NVRTC
// (NVIDIA, --device cuda). In the CUDA build the matrix multiply is cuBLAS (float32, exact here), so tables
// are written as float and `finish` reads float results; `gemm` below is OpenCL only.
//
// One batch = `count` nonces starting at `start`. Four kernels:
//   seeds   one work-item per nonce: seedA = SHA256d(header), folded to 64 bits
//   expand  one work-item per 8 table values: A tables for every nonce (SplitMix64)
//   gemm    the stacked A tables (count*32 rows x 512) times B (512 x 512), keeping the low byte of each result
//   finish  one work-item per nonce: digest = SHA256(low bytes), pow = SHA256d(header || digest), compare to target

#ifdef __CUDACC__
typedef unsigned int uint;
typedef unsigned long long ulong;
typedef unsigned char uchar;
#define KERNEL extern "C" __global__
#define DEVFN __device__ __forceinline__
#define GLOBAL
#define CONST_ARG const
#define CONST_TABLE __constant__
#define GID0 (blockIdx.x * (size_t)blockDim.x + threadIdx.x)
#define ATOMIC_MIN(p, v) atomicMin((unsigned int *)(p), (v))
typedef float table_t;   // A tables feed cuBLAS SGEMM
typedef float result_t;  // C from cuBLAS
#define LOW(r) ((uint)((int)(r) & 0xFF))
#else
#define KERNEL __kernel
#define DEVFN inline
#define GLOBAL __global
#define CONST_ARG __constant const
#define CONST_TABLE __constant
#define GID0 get_global_id(0)
#define ATOMIC_MIN(p, v) atomic_min((p), (v))
typedef char table_t;
typedef uchar result_t;  // OpenCL gemm already keeps only the low byte
#define LOW(r) ((uint)(r))
#endif

#define NROWS 32
#define KDIM 512
#define MDIM 512
#define TABLE (NROWS * KDIM)

CONST_TABLE uint SHA_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROTR(x, n) (((uint)(x) >> (n)) | ((uint)(x) << (32 - (n))))

DEVFN void sha_init(uint *s) {
    s[0] = 0x6a09e667; s[1] = 0xbb67ae85; s[2] = 0x3c6ef372; s[3] = 0xa54ff53a;
    s[4] = 0x510e527f; s[5] = 0x9b05688c; s[6] = 0x1f83d9ab; s[7] = 0x5be0cd19;
}

// w: 16 big-endian message words
DEVFN void sha_block(uint *s, const uint *w) {
    uint W[64];
    #pragma unroll
    for (int i = 0; i < 16; i++) W[i] = w[i];
    #pragma unroll
    for (int i = 16; i < 64; i++) {
        uint s0 = ROTR(W[i - 15], 7) ^ ROTR(W[i - 15], 18) ^ (W[i - 15] >> 3);
        uint s1 = ROTR(W[i - 2], 17) ^ ROTR(W[i - 2], 19) ^ (W[i - 2] >> 10);
        W[i] = W[i - 16] + s0 + W[i - 7] + s1;
    }
    uint a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        uint S1 = ROTR(e, 6) ^ ROTR(e, 11) ^ ROTR(e, 25);
        uint ch = (e & f) ^ (~e & g);
        uint t1 = h + S1 + ch + SHA_K[i] + W[i];
        uint S0 = ROTR(a, 2) ^ ROTR(a, 13) ^ ROTR(a, 22);
        uint mj = (a & b) ^ (a & c) ^ (b & c);
        uint t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s[0] += a; s[1] += b; s[2] += c; s[3] += d; s[4] += e; s[5] += f; s[6] += g; s[7] += h;
}

// Everything below works on 32-bit words. (Small private byte arrays indexed at run time miscompile on
// some AMD OpenCL drivers, so there are none.)

// 4 consecutive results' low bytes as one big-endian word
DEVFN uint low_word(GLOBAL const result_t *p) { return (LOW(p[0]) << 24) | (LOW(p[1]) << 16) | (LOW(p[2]) << 8) | LOW(p[3]); }
DEVFN uint be32c(CONST_ARG uchar *p) { return ((uint)p[0] << 24) | ((uint)p[1] << 16) | ((uint)p[2] << 8) | p[3]; }
DEVFN uint bswap32(uint x) { return (x >> 24) | ((x >> 8) & 0xff00) | ((x << 8) & 0xff0000) | (x << 24); }

// SHA256 of a 32-byte message given as 8 big-endian words (second round of SHA256d)
DEVFN void sha_32(const uint *in_state, uint *out) {
    uint w[16];
    for (int i = 0; i < 8; i++) w[i] = in_state[i];
    w[8] = 0x80000000;
    for (int i = 9; i < 15; i++) w[i] = 0;
    w[15] = 256;
    sha_init(out);
    sha_block(out, w);
}

// The 80-byte header as 20 big-endian words: 76 prefix bytes + little-endian nonce
DEVFN void header_words(CONST_ARG uchar *prefix, uint nonce, uint *hw) {
    for (int i = 0; i < 19; i++) hw[i] = be32c(prefix + 4 * i);
    hw[19] = bswap32(nonce);
}

KERNEL void seeds(CONST_ARG uchar *prefix, uint start, GLOBAL ulong *seed_out, uint count) {
    uint n = GID0;
    if (n >= count) return;
    uint hw[20];
    header_words(prefix, start + n, hw);
    uint s1[8], s2[8], w[16];
    sha_init(s1);
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(s1, w);
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    w[4] = 0x80000000;
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 80 * 8;
    sha_block(s1, w);
    sha_32(s1, s2);
    // digest bytes read as four little-endian 64-bit numbers, XORed together
    ulong v = 0;
    for (int q = 0; q < 4; q++) v ^= (ulong)bswap32(s2[2 * q]) | ((ulong)bswap32(s2[2 * q + 1]) << 32);
    seed_out[n] = v;
}

// One work-item makes 8 consecutive table values of one nonce's A table.
KERNEL void expand(GLOBAL const ulong *seed_in, GLOBAL table_t *A, uint count) {
    uint g = GID0;
    if (g >= count * (TABLE / 8)) return;
    uint n = g / (TABLE / 8), w = g % (TABLE / 8);
    ulong z = seed_in[n] + (ulong)(w + 1) * 0x9E3779B97F4A7C15UL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    z ^= z >> 31;
    GLOBAL table_t *out = A + (size_t)n * TABLE + (size_t)w * 8;
    for (int j = 0; j < 8; j++) out[j] = (table_t)((int)((z >> (8 * j)) & 0x7F) - 64);
}

#ifndef __CUDACC__
// Tiled matrix multiply: each 16x16 work-group makes a 128x128 tile of C. Each work-item makes 8 rows
// (ty*8 .. ty*8+7) x 8 columns spread 16 apart (tx, tx+16, ..., tx+112), so local-memory reads don't collide.
// Values are small integers, so float math is exact (all sums stay below 2^22).
// Rows = stacked A tables (count * 32), so `count` must be a multiple of 4.
#define TS 128
#define TK 16
__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void gemm(__global const char *A, __global const char *B, __global uchar *L) {
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int col0 = get_group_id(0) * TS, row0 = get_group_id(1) * TS;
    const int t = ty * 16 + tx;
    __local float As[TK][TS];  // [k][row]
    __local float Bs[TK][TS];  // [k][col]
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;  // rows ty*8 + 0..7

    // tile loading: each work-item reads 8 bytes of A and 8 bytes of B per k-step
    const int ar = t >> 1, ak = (t & 1) * 8;          // A: row ar, k ak..ak+7
    const int bk = t >> 4, bc = (t & 15) * 8;         // B: k bk, cols bc..bc+7
    for (int kt = 0; kt < KDIM; kt += TK) {
        char8 av = vload8(0, A + (size_t)(row0 + ar) * KDIM + kt + ak);
        float8 af = convert_float8(av);
        As[ak + 0][ar] = af.s0; As[ak + 1][ar] = af.s1; As[ak + 2][ar] = af.s2; As[ak + 3][ar] = af.s3;
        As[ak + 4][ar] = af.s4; As[ak + 5][ar] = af.s5; As[ak + 6][ar] = af.s6; As[ak + 7][ar] = af.s7;
        char8 bv = vload8(0, B + (kt + bk) * MDIM + col0 + bc);
        vstore8(convert_float8(bv), 0, &Bs[bk][bc]);
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < TK; k++) {
            const float8 a = vload8(0, &As[k][ty * 8]);
            const float8 b = (float8)(Bs[k][tx], Bs[k][tx + 16], Bs[k][tx + 32], Bs[k][tx + 48],
                                      Bs[k][tx + 64], Bs[k][tx + 80], Bs[k][tx + 96], Bs[k][tx + 112]);
            c0 = fma((float8)(a.s0), b, c0); c1 = fma((float8)(a.s1), b, c1);
            c2 = fma((float8)(a.s2), b, c2); c3 = fma((float8)(a.s3), b, c3);
            c4 = fma((float8)(a.s4), b, c4); c5 = fma((float8)(a.s5), b, c5);
            c6 = fma((float8)(a.s6), b, c6); c7 = fma((float8)(a.s7), b, c7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    __global uchar *out = L + (size_t)(row0 + ty * 8) * MDIM + col0 + tx;
#define STORE_ROW(i, c) do { int8 v = convert_int8(c) & 0xFF; __global uchar *o = out + (i) * MDIM; \
        o[0] = v.s0; o[16] = v.s1; o[32] = v.s2; o[48] = v.s3; o[64] = v.s4; o[80] = v.s5; o[96] = v.s6; o[112] = v.s7; } while (0)
    STORE_ROW(0, c0); STORE_ROW(1, c1); STORE_ROW(2, c2); STORE_ROW(3, c3);
    STORE_ROW(4, c4); STORE_ROW(5, c5); STORE_ROW(6, c6); STORE_ROW(7, c7);
#undef STORE_ROW
}

#endif  // !__CUDACC__

// target: 32 bytes, little-endian 256-bit number. found[0] = 1 + lowest winning index (start it at 0xffffffff = none).
// If `keep_hashes` is set, every pow hash is also written to all_hashes (for the self-test).
KERNEL void finish(CONST_ARG uchar *prefix, uint start, GLOBAL const result_t *L,
                   CONST_ARG uchar *target, GLOBAL volatile uint *found, GLOBAL uchar *all_hashes,
                   uint keep_hashes, uint count) {
    uint n = GID0;
    if (n >= count) return;
    GLOBAL const result_t *low = L + (size_t)n * (NROWS * MDIM);
    uint d[8], w[16];
    sha_init(d);
    for (int b = 0; b < (NROWS * MDIM) / 64; b++) {
        for (int i = 0; i < 16; i++) w[i] = low_word(low + b * 64 + 4 * i);
        sha_block(d, w);
    }
    w[0] = 0x80000000;
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = (NROWS * MDIM) * 8;
    sha_block(d, w);

    // pow = SHA256d(header || digest): 112 bytes = 28 words
    uint hw[20];
    header_words(prefix, start + n, hw);
    uint p1[8], p2[8];
    sha_init(p1);
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(p1, w);
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    for (int i = 0; i < 8; i++) w[4 + i] = d[i];
    w[12] = 0x80000000;
    w[13] = 0; w[14] = 0;
    w[15] = 112 * 8;
    sha_block(p1, w);
    sha_32(p1, p2);

    if (keep_hashes)
        for (int i = 0; i < 32; i++) all_hashes[(size_t)n * 32 + i] = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
    // compare as little-endian numbers, most significant byte (index 31) first
    int below = 1;
    for (int i = 31; i >= 0; i--) {
        uchar hb = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
        uchar tb = target[i];
        if (hb < tb) { below = 1; break; }
        if (hb > tb) { below = 0; break; }
    }
    if (below) ATOMIC_MIN(found, n + 1);
}
