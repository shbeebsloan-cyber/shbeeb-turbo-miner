// ShbeebHash v1 "turbo" engine for Apple GPUs (Metal, Apple silicon M1 and newer).
//
// Apple GPUs have no int8 tensor cores, but ShbeebHash is still exact in float32: A and B are in [-64, 63], so
// every product fits in 13 bits and every sum of 512 products in 22 bits, well inside float32's 24-bit
// mantissa. The multiply therefore runs on simdgroup 8x8 float matrices (the fastest Apple-GPU math path).
// Only the low byte of each result is kept, written nonce-interleaved so the SHA-256 pass reads coalesced.
//
// Kernels:
//   seeds   one thread per nonce: seedA = SHA256d(header) folded to 64 bits (as the reference)
//   expand  one thread per 8 table values: A (32 x 512 per nonce, as half) from the seed, SplitMix64
//   gemm    128 threads = 4 simdgroups, each 16 rows x 64 columns (2 x 8 fragments), loaded straight from
//           device memory; tile 64 rows (2 nonces) x 64 columns; low bytes out, nonce-interleaved
//
// On an M4 a sweep of tile shapes put 16 x 64 per simdgroup well ahead (about 3 TFLOPS) of threadgroup-
// staged and scalar-FMA versions (0.3-0.7 TFLOPS); half inputs with float accumulators beat float inputs.
//   finish  one thread per nonce: digest = SHA256(low bytes), pow = SHA256d(header || digest), compare
#include <metal_stdlib>
using namespace metal;

#define NROWS 32
#define KDIM 512
#define MDIM 512
#define LOWBYTES (NROWS * MDIM)
#define CHUNKS (LOWBYTES / 16)   // 1024 16-byte chunks per nonce

constant uint SHA_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint rotr(uint x, uint n) { return rotate(x, 32u - n); }
inline uint bswap32(uint x) { return (x >> 24) | ((x >> 8) & 0xff00u) | ((x << 8) & 0xff0000u) | (x << 24); }

inline void sha_init(thread uint *s) {
    s[0] = 0x6a09e667; s[1] = 0xbb67ae85; s[2] = 0x3c6ef372; s[3] = 0xa54ff53a;
    s[4] = 0x510e527f; s[5] = 0x9b05688c; s[6] = 0x1f83d9ab; s[7] = 0x5be0cd19;
}

inline void sha_block(thread uint *s, thread uint *w) {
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

inline void sha_32(thread const uint *in, thread uint *out) {
    uint w[16];
    for (int i = 0; i < 8; i++) w[i] = in[i];
    w[8] = 0x80000000;
    for (int i = 9; i < 15; i++) w[i] = 0;
    w[15] = 256;
    sha_init(out);
    sha_block(out, w);
}

inline void header_words(device const uchar *prefix, uint nonce, thread uint *hw) {
    for (int i = 0; i < 19; i++)
        hw[i] = ((uint)prefix[4 * i] << 24) | ((uint)prefix[4 * i + 1] << 16) | ((uint)prefix[4 * i + 2] << 8) | prefix[4 * i + 3];
    hw[19] = bswap32(nonce);
}

kernel void seeds(device const uchar *prefix [[buffer(0)]], constant uint &start [[buffer(1)]],
                  device ulong *seed_out [[buffer(2)]], constant uint &count [[buffer(3)]],
                  uint n [[thread_position_in_grid]]) {
    if (n >= count) return;
    uint hw[20], s1[8], s2[8], w[16];
    header_words(prefix, start + n, hw);
    sha_init(s1);
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(s1, w);
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    w[4] = 0x80000000;
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 80 * 8;
    sha_block(s1, w);
    sha_32(s1, s2);
    ulong v = 0;
    for (int q = 0; q < 4; q++) v ^= (ulong)bswap32(s2[2 * q]) | ((ulong)bswap32(s2[2 * q + 1]) << 32);
    seed_out[n] = v;
}

// 8 table values (word w) as int8 bytes, little-endian: (b & 0x7F) - 64 per byte without borrows.
inline ulong splitmix_word(ulong seed, uint w) {
    ulong z = seed + (ulong)(w + 1) * 0x9E3779B97F4A7C15UL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    z ^= z >> 31;
    ulong x = z & 0x7F7F7F7F7F7F7F7FUL;
    return ((x | 0x8080808080808080UL) - 0x4040404040404040UL) ^ 0x8080808080808080UL;
}

// Ah[n * 4096 + 2w .. 2w+1] = values 8w..8w+7 of nonce n as half (exact for -64..63), row-major 32 x 512
kernel void expand(device const ulong *seeds_in [[buffer(0)]], device half4 *Af [[buffer(1)]],
                   constant uint &count [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    uint n = g >> 11;
    if (n >= count) return;
    ulong v = splitmix_word(seeds_in[n], g & 2047u);
    Af[2 * g] = half4(as_type<char4>((uint)v));
    Af[2 * g + 1] = half4(as_type<char4>((uint)(v >> 32)));
}

#define TM 2              // fragments per simdgroup, rows (16 rows)
#define TN 8              // fragments per simdgroup, columns (64 columns)
#define GBM 64            // rows per threadgroup (4 simdgroups stacked)
#define GBN (TN * 8)      // columns per threadgroup
#define CLD (GBN + 4)

// grid (MDIM / GBN, count * 32 / GBM), 128 threads. A half [row][k], B half [k][col], float accumulators
// (exact: every partial sum is an integer below 2^22). L16[chunk * count + nonce].
kernel void gemm(device const half *A [[buffer(0)]], device const half *B [[buffer(1)]],
                 device uint4 *L16 [[buffer(2)]], constant uint &count [[buffer(3)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Cs[GBM * CLD];
    const uint col0 = tg.x * GBN, row0 = tg.y * GBM;
    const uint rb = sg * (TM * 8);
    simdgroup_float8x8 acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = simdgroup_float8x8(0);
    device const half *Ap = A + (size_t)(row0 + rb) * KDIM;
    device const half *Bp = B + col0;
    for (uint k = 0; k < KDIM; k += 8) {
        simdgroup_half8x8 af[TM], bf[TN];
        #pragma unroll
        for (int i = 0; i < TM; i++) simdgroup_load(af[i], Ap + (size_t)(8 * i) * KDIM + k, KDIM);
        #pragma unroll
        for (int j = 0; j < TN; j++) simdgroup_load(bf[j], Bp + (size_t)k * MDIM + 8 * j, MDIM);
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < TN; j++) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) simdgroup_store(acc[i][j], Cs + (rb + 8 * i) * CLD + 8 * j, CLD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // GBM rows x GBN/16 chunks of 16 bytes
    for (uint c = t; c < GBM * (GBN / 16); c += 128) {
        uint r = c / (GBN / 16), cc = c % (GBN / 16);
        threadgroup const float *src = Cs + r * CLD + cc * 16;
        uint wv[4];
        for (int q = 0; q < 4; q++) {
            uint b0 = (uint)(int)src[4 * q + 0] & 255u, b1 = (uint)(int)src[4 * q + 1] & 255u;
            uint b2 = (uint)(int)src[4 * q + 2] & 255u, b3 = (uint)(int)src[4 * q + 3] & 255u;
            wv[q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        uint grow = row0 + r;
        uint nonce = grow >> 5, rr = grow & 31;
        uint ci = rr * (MDIM / 16) + (col0 >> 4) + cc;
        L16[(size_t)ci * count + nonce] = uint4(wv[0], wv[1], wv[2], wv[3]);
    }
}

kernel void finish(device const uchar *prefix [[buffer(0)]], constant uint &start [[buffer(1)]],
                   device const uint4 *L16 [[buffer(2)]], device const uchar *target [[buffer(3)]],
                   device atomic_uint *found [[buffer(4)]], device uchar *all_hashes [[buffer(5)]],
                   constant uint &keep [[buffer(6)]], constant uint &count [[buffer(7)]],
                   uint n [[thread_position_in_grid]]) {
    if (n >= count) return;
    uint d[8], w[16];
    sha_init(d);
    for (uint b = 0; b < CHUNKS / 4; b++) {
        for (int q = 0; q < 4; q++) {
            uint4 v = L16[(size_t)(b * 4 + q) * count + n];
            w[4 * q] = bswap32(v.x); w[4 * q + 1] = bswap32(v.y);
            w[4 * q + 2] = bswap32(v.z); w[4 * q + 3] = bswap32(v.w);
        }
        sha_block(d, w);
    }
    w[0] = 0x80000000;
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = LOWBYTES * 8;
    sha_block(d, w);

    uint hw[20], p1[8], p2[8];
    header_words(prefix, start + n, hw);
    sha_init(p1);
    for (int i = 0; i < 16; i++) w[i] = hw[i];
    sha_block(p1, w);
    for (int i = 0; i < 4; i++) w[i] = hw[16 + i];
    for (int i = 0; i < 8; i++) w[4 + i] = d[i];
    w[12] = 0x80000000; w[13] = 0; w[14] = 0; w[15] = 112 * 8;
    sha_block(p1, w);
    sha_32(p1, p2);

    if (keep)
        for (int i = 0; i < 32; i++) all_hashes[(size_t)n * 32 + i] = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
    int below = 1;
    for (int i = 31; i >= 0; i--) {
        uchar hb = (uchar)(p2[i >> 2] >> (24 - 8 * (i & 3)));
        uchar tb = target[i];
        if (hb < tb) { below = 1; break; }
        if (hb > tb) { below = 0; break; }
    }
    if (below) atomic_fetch_min_explicit(found, n + 1, memory_order_relaxed);
}

