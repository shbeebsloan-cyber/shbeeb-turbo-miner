#!/usr/bin/env python3
"""Shbeeb turbo miner: the stock Shbeeb GPU miner (gpu_miner.py, unchanged) with a faster NVIDIA engine.

The "cuda" engine is replaced by TurboCudaHasher (turbo.cu: int8 tensor cores, A tables made on the fly,
1-byte results kept in L2, SHA-256 overlapped on a second stream). Everything else (solo mining against your
node, --pool, --bench, stats) is the stock miner. Every start runs the stock self-test against the
ShbeebHash reference; if the turbo engine fails it, or the card is older than compute capability 8.0, the
stock CUDA engine is used instead.

  pip install numpy cupy-cuda12x
  python shbeeb_turbo.py --bench 30                       # speed test
  python shbeeb_turbo.py --pool https://shbeebpool.com/coin --mode public --address shb1...
  python shbeeb_turbo.py --address shb1... --datadir ~/.shbeeb     # solo, against your own node

Extra option: --chunk N  nonces per GPU chunk (default: 256 per SM, max 32768).
"""
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import gpu_miner as gm  # noqa: E402
import shbeebhash as sh  # noqa: E402

N, K, M = sh.N, sh.K, sh.M
StockCudaHasher = gm.CudaHasher
CHUNK_ARG = None


class TurboCudaHasher(StockCudaHasher):
    """Same interface as the stock CudaHasher (search / pow_hashes / set_template)."""

    def __init__(self, batch, device_index=0):
        import cupy as cp
        self.cp = cp
        cp.cuda.Device(device_index).use()
        self.device_index = device_index
        props = cp.cuda.runtime.getDeviceProperties(device_index)
        self.name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        if (props["major"], props["minor"]) < (8, 0):
            raise RuntimeError(f"{self.name} is compute capability {props['major']}.{props['minor']}; "
                               "the turbo engine needs 8.0+ (int8 mma.sync m16n8k32)")
        src = open(os.path.join(HERE, "turbo.cu")).read()
        mod = cp.RawModule(code=src, options=("--std=c++14",))
        self.k_seeds, self.k_gemm, self.k_finish = (mod.get_function(n) for n in ("seeds", "gemm_tc", "finish"))

        # One SHA-256 thread per nonce, so a chunk must have enough nonces to fill every SM
        # (an L2-sized chunk left the 4090 at 7 of 128 SMs: 5.2M/s vs 10.2M/s at 32768).
        sms = int(props.get("multiProcessorCount", 64))
        chunk = CHUNK_ARG or max(4096, min(32768, sms * 256))
        self.chunk = max(4, chunk - chunk % 4)
        self.batch = max(4, batch - batch % 4)
        self.d_seeds = cp.empty(self.batch, dtype=cp.uint64)
        self.d_L = [cp.empty(self.chunk * N * M, dtype=cp.uint8) for _ in range(2)]
        self.streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
        self.d_found = cp.empty(1, dtype=cp.uint32)
        self.d_hashes = cp.empty(32 * self.batch, dtype=cp.uint8)
        self.d_target = cp.zeros(32, dtype=cp.uint8)
        self.engine = f"turbo int8 tensor cores, chunk {self.chunk}"

    def set_template(self, prefix76):
        cp = self.cp
        B = gm.expand_batch_int8(np.array([sh.seed64(sh.sha256d(prefix76))], dtype=np.uint64), K * M).reshape(K, M)
        cp.cuda.Device().synchronize()
        self.d_Bt = cp.asarray(np.ascontiguousarray(B.T))  # n x k, so 4 consecutive k are one 32-bit word
        self.d_prefix = cp.asarray(np.frombuffer(prefix76, dtype=np.uint8))
        self.prefix = prefix76

    def _run(self, start, count, target, keep):
        cp = self.cp
        count = max(4, min(count, self.batch) - min(count, self.batch) % 4)
        cp.cuda.Device().synchronize()
        self.d_target.set(np.frombuffer(target.to_bytes(32, "little"), dtype=np.uint8))
        self.d_found.fill(0xFFFFFFFF)
        cp.cuda.Device().synchronize()
        tpb = 256
        for ci, off in enumerate(range(0, count, self.chunk)):
            cn = min(self.chunk, count - off)
            s, L = self.streams[ci & 1], self.d_L[ci & 1]
            st = np.uint32((start + off) & 0xFFFFFFFF)
            seeds = self.d_seeds[off:off + cn]
            with s:
                self.k_seeds(((cn + tpb - 1) // tpb,), (tpb,), (self.d_prefix, st, seeds, np.uint32(cn)))
                self.k_gemm((M // 128, cn // 4), (256,), (seeds, self.d_Bt, L))
                self.k_finish(((cn + tpb - 1) // tpb,), (tpb,),
                              (self.d_prefix, st, L, self.d_target, self.d_found, self.d_hashes,
                               np.uint32(1 if keep else 0), np.uint32(cn), np.uint32(off)))
        for s in self.streams:
            s.synchronize()
        return count, int(self.d_found.get()[0])


def turbo_or_stock(batch, device_index=0):
    """Build the turbo engine and check it against the reference; fall back to the stock engine."""
    try:
        h = TurboCudaHasher(batch, device_index)
        prefix = bytes(range(76))
        for nonces in ([0, 1, 2, 3], [2**32 - 2, 2**32 - 1, 0, 1], list(range(1000, 1000 + 2 * h.chunk + 8))):
            got = h.pow_hashes(prefix, nonces)
            check = nonces if len(nonces) <= 8 else nonces[:: max(1, len(nonces) // 6)] + [nonces[-1]]
            for nn in check:
                if got[nonces.index(nn)] != sh.pow_hash(prefix + struct.pack("<I", nn)):
                    raise RuntimeError(f"turbo self-test mismatch at nonce {nn}")
        print(f"turbo engine on {h.name}: self-test passed ({h.engine})", flush=True)
        return h
    except Exception as e:
        print(f"turbo engine unavailable ({type(e).__name__}: {e}); using the stock CUDA engine", flush=True)
        return StockCudaHasher(batch, device_index)


def main():
    global CHUNK_ARG
    argv = sys.argv[1:]
    if "--chunk" in argv:
        i = argv.index("--chunk")
        CHUNK_ARG = int(argv[i + 1])
        del argv[i:i + 2]
    if "--device" not in argv:
        argv += ["--device", "cuda"]
    if "--batch" not in argv:
        argv += ["--batch", "131072"]  # 4 chunks of 32768 on a 4090
    sys.argv = [sys.argv[0]] + argv
    gm.CudaHasher = turbo_or_stock
    gm.main()


if __name__ == "__main__":
    main()
