#!/usr/bin/env python3
"""Shbeeb turbo miner for Macs with Apple silicon (M1 and newer): turbo.metal kernels launched through Metal
(PyObjC), plugged into the stock gpu_miner.py, so pool, solo and --bench work as usual.

  pip install numpy pyobjc-framework-Metal
  python shbeeb_turbo_metal.py --bench 30
  python shbeeb_turbo_metal.py --pool https://shbeebpool.com/coin --mode public --address shb1...

Options of its own: --chunk N (nonces per GPU pass, default 8192), --batch N (nonces per search call).
"""
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import Metal  # noqa: E402
import gpu_miner as gm  # noqa: E402
import shbeebhash as sh  # noqa: E402

N, K, M = sh.N, sh.K, sh.M
CHUNK_ARG = None
SHARED = Metal.MTLResourceStorageModeShared


def _u32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


class MetalTurboHasher:
    gpu_expand = True

    def __init__(self, batch, platform=None, device_index=0):
        devs = Metal.MTLCopyAllDevices() or [Metal.MTLCreateSystemDefaultDevice()]
        self.dev = devs[device_index]
        self.name = str(self.dev.name())
        src = open(os.environ.get("TURBO_METAL", os.path.join(HERE, "turbo.metal")), encoding="utf-8").read()
        opts = Metal.MTLCompileOptions.alloc().init()
        lib, err = self.dev.newLibraryWithSource_options_error_(src, opts, None)
        if lib is None:
            raise RuntimeError(f"Metal could not compile turbo.metal: {err}")
        self.pso = {}
        for fn in ("seeds", "expand", "gemm", "finish"):
            f = lib.newFunctionWithName_(fn)
            p, err = self.dev.newComputePipelineStateWithFunction_error_(f, None)
            if p is None:
                raise RuntimeError(f"Metal pipeline {fn}: {err}")
            self.pso[fn] = p
        self.q = self.dev.newCommandQueue()
        self.chunk = CHUNK_ARG or 4096
        self.chunk -= self.chunk % 2
        self.batch = max(2, batch - batch % 2)
        self.engine = f"turbo Metal simdgroup matrices (half in, float accumulate), chunk {self.chunk}"
        nb = lambda n: self.dev.newBufferWithLength_options_(n, SHARED)  # noqa: E731
        c = self.chunk
        self.b_seeds = [nb(8 * c) for _ in range(2)]
        self.b_A = [nb(2 * c * N * K) for _ in range(2)]   # half A
        self.b_L = [nb(c * N * M) for _ in range(2)]
        self.b_found = nb(4 * 64)
        self.b_hashes = [nb(32 * c) for _ in range(2)]
        self.b_B = nb(2 * K * M)   # half B
        self.b_prefix = nb(80)
        self.b_target = nb(32)
        self.found = np.frombuffer(self.b_found.contents().as_buffer(4 * 64), dtype=np.uint32)
        self.prefix = None

    def _view(self, buf, n, dtype=np.uint8):
        return np.frombuffer(buf.contents().as_buffer(n), dtype=dtype)

    def set_template(self, prefix76):
        B = gm.expand_batch_int8(np.array([gm.seed64(gm.sha256d(prefix76))], dtype=np.uint64), K * M)
        self._view(self.b_B, 2 * K * M, np.float16)[:] = np.asarray(B, dtype=np.float16).reshape(-1)
        self._view(self.b_prefix, 80)[:76] = np.frombuffer(prefix76, dtype=np.uint8)
        self.prefix = prefix76

    def _encode(self, cb, i, start, cn, keep, slot):
        enc = cb.computeCommandEncoder()
        sz = Metal.MTLSizeMake
        # seeds
        enc.setComputePipelineState_(self.pso["seeds"])
        enc.setBuffer_offset_atIndex_(self.b_prefix, 0, 0)
        enc.setBytes_length_atIndex_(_u32(start), 4, 1)
        enc.setBuffer_offset_atIndex_(self.b_seeds[i], 0, 2)
        enc.setBytes_length_atIndex_(_u32(cn), 4, 3)
        enc.dispatchThreads_threadsPerThreadgroup_(sz(cn, 1, 1), sz(64, 1, 1))
        # expand A
        enc.setComputePipelineState_(self.pso["expand"])
        enc.setBuffer_offset_atIndex_(self.b_seeds[i], 0, 0)
        enc.setBuffer_offset_atIndex_(self.b_A[i], 0, 1)
        enc.setBytes_length_atIndex_(_u32(cn), 4, 2)
        enc.dispatchThreads_threadsPerThreadgroup_(sz(cn * 2048, 1, 1), sz(256, 1, 1))
        # gemm
        enc.setComputePipelineState_(self.pso["gemm"])
        enc.setBuffer_offset_atIndex_(self.b_A[i], 0, 0)
        enc.setBuffer_offset_atIndex_(self.b_B, 0, 1)
        enc.setBuffer_offset_atIndex_(self.b_L[i], 0, 2)
        enc.setBytes_length_atIndex_(_u32(cn), 4, 3)
        enc.dispatchThreadgroups_threadsPerThreadgroup_(sz(M // 64, cn * N // 64, 1), sz(128, 1, 1))  # 64 x 64 tiles
        # finish
        enc.setComputePipelineState_(self.pso["finish"])
        enc.setBuffer_offset_atIndex_(self.b_prefix, 0, 0)
        enc.setBytes_length_atIndex_(_u32(start), 4, 1)
        enc.setBuffer_offset_atIndex_(self.b_L[i], 0, 2)
        enc.setBuffer_offset_atIndex_(self.b_target, 0, 3)
        enc.setBuffer_offset_atIndex_(self.b_found, 4 * slot, 4)
        enc.setBuffer_offset_atIndex_(self.b_hashes[i], 0, 5)
        enc.setBytes_length_atIndex_(_u32(1 if keep else 0), 4, 6)
        enc.setBytes_length_atIndex_(_u32(cn), 4, 7)
        enc.dispatchThreads_threadsPerThreadgroup_(sz(cn, 1, 1), sz(64, 1, 1))
        enc.endEncoding()

    def _run(self, start, count, target, keep):
        """Search count nonces from start; chunks alternate between two buffer sets, two in flight."""
        count = max(2, count - count % 2)
        self._view(self.b_target, 32)[:] = np.frombuffer(target.to_bytes(32, "little"), dtype=np.uint8)
        offs = list(range(0, count, self.chunk))
        self.found[:len(offs)] = 0xFFFFFFFF
        pending = []
        for ci, off in enumerate(offs):
            cn = min(self.chunk, count - off)
            i = ci & 1
            if len(pending) == 2:
                pending.pop(0).waitUntilCompleted()
            cb = self.q.commandBuffer()
            self._encode(cb, i, start + off, cn, keep, ci)
            cb.commit()
            pending.append(cb)
            if keep:  # self-test only: one chunk at a time, hashes copied out
                cb.waitUntilCompleted()
                pending.clear()
                self._kept.append(self._view(self.b_hashes[i], 32 * cn).copy())
        for cb in pending:
            cb.waitUntilCompleted()
        for ci, off in enumerate(offs):
            f = int(self.found[ci])
            if f != 0xFFFFFFFF:
                return count, off + f
        return count, 0xFFFFFFFF

    def search(self, prefix, start, count, target):
        if prefix != self.prefix:
            self.set_template(prefix)
        done, f = self._run(start, min(count, self.batch), target, False)
        if f == 0xFFFFFFFF:
            return None
        return prefix + struct.pack("<I", (start + f - 1) & 0xFFFFFFFF)

    def pow_hashes(self, prefix, nonces):
        """Pow hashes for consecutive nonces (self-test)."""
        self.set_template(prefix)
        n0 = nonces[0]
        assert list(nonces) == [(n0 + i) & 0xFFFFFFFF for i in range(len(nonces))]
        self._kept = []
        self._run(n0, len(nonces), 0, True)
        out = np.concatenate(self._kept)
        return [out[32 * i:32 * i + 32].tobytes() for i in range(len(nonces))]


def make(batch, platform=None, device_index=0):
    h = MetalTurboHasher(batch, platform, device_index)
    prefix = bytes(range(76))
    nonces = list(range(1000, 1000 + min(2 * h.chunk + 6, h.batch)))
    got = h.pow_hashes(prefix, nonces)
    for nn in nonces[:: max(1, len(nonces) // 6)] + [nonces[-1]]:
        if got[nonces.index(nn)] != sh.pow_hash(prefix + struct.pack("<I", nn)):
            sys.exit(f"turbo Metal self-test FAILED at nonce {nn}")
    print(f"turbo engine on {h.name}: self-test passed ({h.engine})", flush=True)
    return h


def profile():
    global CHUNK_ARG
    for ch in [int(x) for x in os.environ.get("PROF_CHUNKS", "1024,2048,4096").split(",")]:
        CHUNK_ARG = ch
        h = MetalTurboHasher(4 * ch)
        h.set_template(bytes(range(76)))
        h._run(0, 4 * ch, 0, False)
        t = time.time()
        reps = 0
        while time.time() - t < 4:
            h._run(reps * 4 * ch, 4 * ch, 0, False)
            reps += 1
        print(f"chunk {ch}: {reps * 4 * ch / (time.time() - t):,.0f} guesses/s", flush=True)


def main():
    global CHUNK_ARG
    argv = sys.argv[1:]
    if "--prof" in argv:
        return profile()
    if "--chunk" in argv:
        i = argv.index("--chunk")
        CHUNK_ARG = int(argv[i + 1])
        del argv[i:i + 2]
    argv = [x for i, x in enumerate(argv) if not (x == "--device" or (i and argv[i - 1] == "--device"))]
    argv += ["--device", "opencl"]   # the stock miner's GPU path, with this engine in place of OpenCL
    if "--batch" not in argv:
        argv += ["--batch", "65536"]
    sys.argv = [sys.argv[0]] + argv
    gm.OpenCLHasher = make
    gm.opencl_self_test = lambda h: None  # make() already checked against the reference
    gm.main()


if __name__ == "__main__":
    main()
