#!/usr/bin/env python3
"""Checks gemm_v2's epilogue (lane shuffles, big-endian packing, nonce-interleaved words) and A-gen indexing."""
BN, MDIM, cn = 128, 512, 8
val = lambda R, c: (R * 7 + c * 13) & 0xFF          # stand-in low byte of C[row R][col c]
L = {}
for block in range(cn // 4):
    nonce0 = block * 4
    for ct in range(4):
        for warp in range(8):
            wm, wn = warp >> 2, warp & 3
            lanes = {}
            for lane in range(32):
                g, t = lane >> 2, lane & 3
                for mi in range(4):
                    for ni in range(4):
                        r = wm * 64 + mi * 16 + g
                        c = ct * BN + wn * 32 + ni * 8 + t * 2
                        R = nonce0 * 32 + r
                        v = [val(R, c), val(R, c + 1), val(R + 8, c), val(R + 8, c + 1)]
                        lanes[lane, mi, ni] = ((v[0] << 8) | v[1], (v[2] << 8) | v[3])
            for lane in range(32):
                g, t = lane >> 2, lane & 3
                for mi in range(4):
                    for ni in range(4):
                        plo, phi = lanes[lane, mi, ni]
                        p_plo, p_phi = lanes[lane ^ 1, mi, ni]
                        recv = p_plo if ((lane ^ 1) & 3) & 1 else p_phi      # partner sends plo if partner odd
                        row = wm * 64 + mi * 16 + g + (8 if t & 1 else 0)
                        col = ct * BN + wn * 32 + ni * 8 + (t & ~1) * 2
                        word = ((recv << 16) | phi) if t & 1 else ((plo << 16) | recv)
                        w = (row & 31) * (MDIM // 4) + col // 4
                        key = w * cn + nonce0 + (row >> 5)
                        assert key not in L, "written twice"
                        L[key] = word
assert len(L) == cn * 4096
for n in range(cn):
    for i in range(32):
        for c in range(0, 512, 4):
            want = bytes(val(n * 32 + i, c + j) for j in range(4))
            got = L[(i * 128 + c // 4) * cn + n].to_bytes(4, "big")
            assert got == want, (n, i, c)
# A gen: thread/j -> (row, kw) covers 128 x 64 exactly once; word index matches expand order
seen = set()
for tid in range(256):
    for j in range(32):
        q = tid + 256 * j
        row, kw = q >> 6, q & 63
        seen.add((row, kw))
        assert (row & 31) * 64 + kw == ((row & 31) * 512 + kw * 8) // 8
assert len(seen) == 128 * 64
print("gemm_v2 epilogue + A indexing OK")
