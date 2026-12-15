#!/usr/bin/env python3
"""Checks turbo.cu's index math without a GPU (pure Python, no numpy).

Emulates gemm_tc for one 128x128 tile lane by lane: A generated the way the kernel does (packed SplitMix64
bytes), shared-memory layout, fragment loads, mma.sync m16n8k32 (using the fragment layouts from the PTX ISA),
and the epilogue's low-byte stores. Compares with the reference A x B low bytes. Also checks the packed
int8 trick against shbeebhash.expand_list.
"""
import hashlib
import struct
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
import shbeebhash as sh  # noqa: E402

MASK = (1 << 64) - 1
N, K, M = 32, 512, 512
BM, BN, BK, LDS = 128, 128, 64, 80


def splitmix_word(seed, w):
    z = (seed + (w + 1) * 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    z ^= z >> 31
    x = z & 0x7F7F7F7F7F7F7F7F
    return ((((x | 0x8080808080808080) - 0x4040404040404040) & MASK) ^ 0x8080808080808080)


def s8(b):
    return b - 256 if b >= 128 else b


def word_s8(mem, off):  # 4 int8 from a little-endian 32-bit load
    return [s8(mem[off + i]) for i in range(4)]


# 1. packed expand == reference expand
seed_bytes = sh.sha256d(b"shbeeb")
seed = sh.seed64(seed_bytes)
ref = sh.expand_list(seed_bytes, 4096)
packed = []
for w in range(512):
    v = splitmix_word(seed, w)
    packed += [s8((v >> (8 * j)) & 0xFF) for j in range(8)]
assert packed == ref, "packed expand mismatch"
print("packed int8 expand matches reference")

# 2. one gemm tile, lane by lane
prefix = bytes(range(76))
headers = [prefix + struct.pack("<I", n) for n in range(4)]
seeds = [sh.seed64(sh.sha256d(h)) for h in headers]
Bfull = sh.expand_list(sh.sha256d(prefix), K * M)  # B[k][n] = Bfull[k*M+n]
Bt = bytearray(M * K)
for k in range(K):
    for n in range(M):
        Bt[n * K + k] = Bfull[k * M + n] & 0xFF
Aref = [sh.expand_list(sh.sha256d(h), N * K) for h in headers]

COLTILE = 1
row0, col0 = 0, COLTILE * BN
L = {}
acc = {}  # (warp, lane, mi, ni) -> [c0..c3]
for kt in range(0, K, BK):
    As = bytearray(BM * LDS)
    Bs = bytearray(BN * LDS)
    for tid in range(256):
        ai, akw = tid >> 3, tid & 7
        w = ai * (K // 8) + kt // 8 + akw
        for q in range(4):
            v = splitmix_word(seeds[row0 // N + q], w)
            As[(ai + N * q) * LDS + akw * 8:(ai + N * q) * LDS + akw * 8 + 8] = v.to_bytes(8, "little")
        bn0, bc = tid >> 2, (tid & 3) * 16
        for p in range(2):
            n = bn0 + 64 * p
            src = (col0 + n) * K + kt + bc
            Bs[n * LDS + bc:n * LDS + bc + 16] = Bt[src:src + 16]
    for ks in (0, 32):
        for warp in range(8):
            wm, wn = warp >> 2, warp & 3
            regsA, regsB = {}, {}
            for lane in range(32):
                g, t = lane >> 2, lane & 3
                for mi in range(4):
                    r = wm * 64 + mi * 16 + g
                    regsA[lane, mi] = [word_s8(As, r * LDS + ks + t * 4), word_s8(As, (r + 8) * LDS + ks + t * 4),
                                       word_s8(As, r * LDS + ks + 16 + t * 4), word_s8(As, (r + 8) * LDS + ks + 16 + t * 4)]
                for ni in range(4):
                    n = wn * 32 + ni * 8 + g
                    regsB[lane, ni] = [word_s8(Bs, n * LDS + ks + t * 4), word_s8(Bs, n * LDS + ks + 16 + t * 4)]
            for mi in range(4):
                for ni in range(4):
                    # Rebuild the 16x32 A and 32x8 B operands from lanes per the PTX ISA m16n8k32 .s8 layout
                    Am = [[0] * 32 for _ in range(16)]
                    Bm = [[0] * 8 for _ in range(32)]
                    for lane in range(32):
                        g, t = lane >> 2, lane & 3
                        a = sum(regsA[lane, mi], [])  # a0..a15
                        for i in range(16):
                            row = g if (i < 4 or 8 <= i < 12) else g + 8
                            col = t * 4 + (i & 3) + (16 if i >= 8 else 0)
                            Am[row][col] = a[i]
                        b = sum(regsB[lane, ni], [])  # b0..b7
                        for i in range(8):
                            Bm[t * 4 + (i & 3) + (16 if i >= 4 else 0)][g] = b[i]
                    for lane in range(32):
                        g, t = lane >> 2, lane & 3
                        c = acc.setdefault((warp, lane, mi, ni), [0, 0, 0, 0])
                        for j, (row, col) in enumerate(((g, 2 * t), (g, 2 * t + 1), (g + 8, 2 * t), (g + 8, 2 * t + 1))):
                            c[j] += sum(Am[row][k] * Bm[k][col] for k in range(32))
    print(f"  k {kt + BK}/{K}", end="\r", flush=True)

for warp in range(8):
    wm, wn = warp >> 2, warp & 3
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for mi in range(4):
            r = row0 + wm * 64 + mi * 16 + g
            for ni in range(4):
                c = col0 + wn * 32 + ni * 8 + t * 2
                v = acc[warp, lane, mi, ni]
                L[r * M + c], L[r * M + c + 1] = v[0] & 0xFF, v[1] & 0xFF
                L[(r + 8) * M + c], L[(r + 8) * M + c + 1] = v[2] & 0xFF, v[3] & 0xFF

assert len(L) == BM * BN, "epilogue did not cover the tile exactly once"
bad = 0
for r in range(BM):
    nonce, i = divmod(r, N)
    arow = Aref[nonce][i * K:(i + 1) * K]
    for c in range(col0, col0 + BN):
        want = sum(arow[k] * Bfull[k * M + c] for k in range(K)) & 0xFF
        bad += L[r * M + c] != want
assert bad == 0, f"{bad} low bytes differ"
print(f"gemm_tc tile (rows 0-127 = nonces 0-3, cols {col0}-{col0 + BN - 1}) matches the reference low bytes")

# 3. finish: bytes read as little-endian uint4 words then byte-swapped == SHA-256 over the bytes in order
low = bytes(range(256)) * 64
words = [int.from_bytes(low[i:i + 4], "little") for i in range(0, len(low), 4)]
be = b"".join(struct.pack(">I", int.from_bytes(struct.pack("<I", w), "big")) for w in words)
assert be == low and hashlib.sha256(be).digest() == hashlib.sha256(low).digest()
print("finish byte order OK")
