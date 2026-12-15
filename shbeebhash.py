#!/usr/bin/env python3
"""ShbeebHash v1: Shbeeb Chain's own proof of work, built on the math AI models run on.

This file is the reference (specification). The node (src/crypto/shbeebhash.cpp) and the GPU
miner (contrib/shbeeb/gpu_miner.py) must give exactly the same results.

For an 80-byte block header:

  1. seedB = SHA256d(header[0:76])      (everything except the nonce)
     seedA = SHA256d(header[0:80])      (changes with every nonce)
  2. Expand each seed into signed bytes in [-64, 63] (expand() below):
       A = expand(seedA) as a 32 x 512 matrix     ("activations": new for every guess)
       B = expand(seedB) as a 512 x 512 matrix    ("weights": fixed while working on one block)
  3. C = A x B with exact integer math (32 x 512, every value fits in 23 bits, so float32 GPU math
     is also exact).
  4. digest = SHA256(low byte of every C value, row by row)
  5. pow hash = SHA256d(header || digest), compared to the target like Bitcoin's block hash.

Each guess costs one 32x512x512 matrix multiply (8.4 million multiply-adds), which graphics cards and
AI chips do far faster than CPUs, and which SHA-256 chips (Bitaxe, Bitcoin ASICs) can't do at all.
The block's ID stays SHA256d(header), like Bitcoin; only the proof of work uses ShbeebHash.
"""
import hashlib
import struct

N, K, M = 32, 512, 512
GOLDEN = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1


def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def sha256d(b: bytes) -> bytes:
    return sha256(sha256(b))


def seed64(seed: bytes) -> int:
    a, b, c, d = struct.unpack("<4Q", seed)
    return a ^ b ^ c ^ d


def expand_list(seed: bytes, count: int):
    """Plain-Python expand (slow, used to cross-check the numpy version)."""
    s = seed64(seed)
    out = []
    for i in range((count + 7) // 8):
        z = (s + (i + 1) * GOLDEN) & MASK
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        z ^= z >> 31
        out.extend((b & 0x7F) - 64 for b in z.to_bytes(8, "little"))
    return out[:count]


def expand(seed: bytes, count: int):
    """count signed values in [-64, 63] from a 32-byte seed (SplitMix64 counter mode), as an int8 numpy array."""
    import numpy as np
    s = np.uint64(seed64(seed))
    i = np.arange(1, (count + 7) // 8 + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = s + i * np.uint64(GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    b = z.astype("<u8").view(np.uint8)[:count]
    return ((b & 0x7F).astype(np.int16) - 64).astype(np.int8)


def matrices(header: bytes):
    assert len(header) == 80
    A = expand(sha256d(header), N * K).reshape(N, K)
    B = expand(sha256d(header[:76]), K * M).reshape(K, M)
    return A, B


def finish(header: bytes, C) -> bytes:
    """C: N x M integer matrix. Returns the 32-byte pow hash (Bitcoin byte order)."""
    import numpy as np
    low = (np.asarray(C).astype(np.int64) & 0xFF).astype(np.uint8)
    return sha256d(header + sha256(low.tobytes()))


def pow_hash(header: bytes) -> bytes:
    A, B = matrices(header)
    C = A.astype("int64") @ B.astype("int64")
    return finish(header, C)


def pow_hash_hex(header: bytes) -> str:
    """As shown by RPC / in C++ uint256::GetHex (reversed)."""
    return pow_hash(header)[::-1].hex()


def meets_target(h: bytes, bits: int) -> bool:
    exp, mant = bits >> 24, bits & 0x007FFFFF
    target = mant << (8 * (exp - 3)) if exp > 3 else mant >> (8 * (3 - exp))
    return int.from_bytes(h, "little") <= target


if __name__ == "__main__":
    import sys
    # Self-check: numpy expand matches the plain-Python spec, and the test vector is stable.
    seed = sha256d(b"shbeeb")
    import numpy as np
    assert list(expand(seed, 1000)) == expand_list(seed, 1000)
    hdr = bytes(range(80))
    print("test vector header 00..4f ->", pow_hash_hex(hdr))
    if len(sys.argv) > 1:
        print(pow_hash_hex(bytes.fromhex(sys.argv[1])))
