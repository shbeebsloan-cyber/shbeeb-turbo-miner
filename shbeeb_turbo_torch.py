#!/usr/bin/env python3
"""Shbeeb turbo miner: turbo.cu kernels launched through the CUDA driver API (ctypes), with PyTorch for
memory and streams. Runs on Linux and Windows with any NVIDIA RTX 30/40/50 card (compute capability 8.0+).
turbo.cu is compiled for the card found, by nvcc when it is on PATH, otherwise by NVRTC (which comes with
PyTorch), so a CUDA toolkit is optional. Set TURBO_COMPILER=nvrtc or nvcc to force one.
"""
import ctypes
import ctypes.util
import glob
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import gpu_miner as gm  # noqa: E402
import shbeebhash as sh  # noqa: E402

N, K, M = sh.N, sh.K, sh.M
CHUNK_ARG = None
IS_WIN = sys.platform.startswith("win")
cu = ctypes.CDLL("nvcuda.dll" if IS_WIN else "libcuda.so.1")
cu.cuModuleLoadData.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [ctypes.c_uint, ctypes.c_void_p,
                                                                       ctypes.c_void_p, ctypes.c_void_p]


def ck(r):
    if r:
        raise RuntimeError(f"CUDA driver error {r}")


def _find_nvrtc():
    """NVRTC from PyTorch's own files, the pip nvidia-cuda-nvrtc package, or a CUDA toolkit."""
    tdir = os.path.dirname(torch.__file__)
    site = os.path.dirname(tdir)
    if IS_WIN:
        pats = [os.path.join(tdir, "lib", "nvrtc64_*.dll"),
                os.path.join(site, "nvidia", "cuda_nvrtc", "bin", "nvrtc64_*.dll"),
                os.path.join(os.environ.get("CUDA_PATH", ""), "bin", "nvrtc64_*.dll")]
    else:
        pats = [os.path.join(site, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"),
                os.path.join(tdir, "lib", "libnvrtc*.so*"),
                "/usr/local/cuda/lib64/libnvrtc.so*", "/usr/local/cuda-*/lib64/libnvrtc.so*"]
    for pat in pats:
        for f in sorted(glob.glob(pat), reverse=True):
            if "builtins" in os.path.basename(f) or "alt" in os.path.basename(f):
                continue
            try:
                return ctypes.CDLL(f)
            except OSError:
                pass
    name = ctypes.util.find_library("nvrtc")
    if name:
        return ctypes.CDLL(name)
    raise RuntimeError("NVRTC not found: install PyTorch with CUDA (pip install torch --index-url "
                       "https://download.pytorch.org/whl/cu128) or put nvcc on PATH")


def _nvrtc_cubin(src_text, arch):
    nv = _find_nvrtc()
    prog = ctypes.c_void_p()
    r = nv.nvrtcCreateProgram(ctypes.byref(prog), src_text.encode(), b"turbo.cu", 0, None, None)
    if r:
        raise RuntimeError(f"nvrtcCreateProgram error {r}")
    opts = [f"--gpu-architecture=sm_{arch}".encode(), b"-default-device"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    r = nv.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetProgramLog(prog, log)
    if r:
        raise RuntimeError("NVRTC failed to compile turbo.cu:\n" + log.value.decode(errors="replace"))
    nv.nvrtcGetCUBINSize(prog, ctypes.byref(n))
    if not n.value:
        raise RuntimeError(f"this NVRTC cannot make code for sm_{arch}; it is too old for this card")
    buf = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetCUBIN(prog, buf)
    nv.nvrtcDestroyProgram(ctypes.byref(prog))
    return buf.raw


def build_cubin(src_path, major, minor):
    """Compile turbo.cu for this card once, cached in the temp folder by source hash, arch and compiler."""
    arch = f"{major}{minor}"
    text = open(src_path, encoding="utf-8").read()
    want = os.environ.get("TURBO_COMPILER", "").lower()
    use_nvcc = want == "nvcc" or (want != "nvrtc" and shutil.which("nvcc") is not None)
    comp = "nvcc" if use_nvcc else "nvrtc"
    tag = hashlib.sha256(text.encode()).hexdigest()[:12]
    cache = os.path.join(tempfile.gettempdir(), f"shbeeb_turbo_sm{arch}_{comp}_{tag}.cubin")
    if os.path.exists(cache) and os.path.getsize(cache) > 0:
        return open(cache, "rb").read(), comp
    if use_nvcc:
        try:  # on Windows nvcc also needs Visual Studio's cl.exe; without it fall back to NVRTC
            subprocess.run(["nvcc", "-cubin", f"-arch=sm_{arch}", "-O3", "-o", cache, src_path], check=True)
            return open(cache, "rb").read(), comp
        except (OSError, subprocess.CalledProcessError):
            if want == "nvcc":
                raise
            comp = "nvrtc"
            cache = cache.replace("_nvcc_", "_nvrtc_")
            if os.path.exists(cache) and os.path.getsize(cache) > 0:
                return open(cache, "rb").read(), comp
    data = _nvrtc_cubin(text, arch)
    with open(cache + ".part", "wb") as f:
        f.write(data)
    os.replace(cache + ".part", cache)
    return data, comp


class TorchTurboHasher(gm.OpenCLHasher):  # reuses search(); everything else is here
    def __init__(self, batch, device_index=0):
        self.device_index = device_index
        self.dev = torch.device("cuda", device_index)
        torch.cuda.set_device(self.dev)
        torch.zeros(1, device=self.dev)  # makes the primary context current on this thread
        self.name = torch.cuda.get_device_name(device_index)
        major, minor = torch.cuda.get_device_capability(device_index)
        if (major, minor) < (8, 0):
            raise RuntimeError(f"{self.name} is compute capability {major}.{minor}; turbo needs 8.0+")
        src = os.environ.get("TURBO_CU", os.path.join(HERE, "turbo.cu"))
        self._cubin, self.compiler = build_cubin(src, major, minor)
        mod = ctypes.c_void_p()
        ck(cu.cuModuleLoadData(ctypes.byref(mod), self._cubin))
        self.fn = {}
        for n in ("seeds", "gemm_tc", "finish", "gemm_v2", "finish_v2", "gemm_v3", "gemm_v4", "finish_v4", "gemm_v5", "gemm_v6", "sha_v6", "agen_v7", "gemm_v7", "sha_v7", "gemm_v8", "sha_v8"):
            f = ctypes.c_void_p()
            ck(cu.cuModuleGetFunction(ctypes.byref(f), mod, n.encode()))
            self.fn[n] = f
        self.version = int(os.environ.get("TURBO_V", "6"))
        self.v2_smem = 128 * 528 + 2 * 128 * 80
        ck(cu.cuFuncSetAttribute(self.fn["gemm_v2"], 8, self.v2_smem))  # MAX_DYNAMIC_SHARED_SIZE_BYTES
        sms = torch.cuda.get_device_properties(device_index).multi_processor_count
        self.sms = sms
        self.grid = int(os.environ.get("TURBO_G", "0"))   # v5 GEMM blocks; 0 = one per tile
        chunk = CHUNK_ARG or max(4096, min(32768, sms * 256))
        self.chunk = max(4, chunk - chunk % 4)
        self.batch = max(4, batch - batch % 4)
        d = self.dev
        self.d_seeds = torch.empty(self.batch, dtype=torch.int64, device=d)
        self.d_L = [torch.empty(self.chunk * N * M, dtype=torch.uint8, device=d) for _ in range(2)]
        self.streams = [torch.cuda.Stream(device=d) for _ in range(2)]
        self.d_A = [torch.empty(K * self.chunk, dtype=torch.uint8, device=d) for _ in range(2)]
        self.d_state = [torch.empty(8 * self.chunk, dtype=torch.int32, device=d) for _ in range(2)]
        self.ev_gemm = [torch.cuda.Event() for _ in range(2)]
        self.ev_sha = [torch.cuda.Event() for _ in range(2)]
        self.ev8_g = [torch.cuda.Event() for _ in range(8)]
        self.ev8_s = [torch.cuda.Event() for _ in range(8)]
        self.g8 = int(os.environ.get("TURBO_G8", "1"))    # v8 GEMM blocks per SM
        self.d_found = torch.empty(1, dtype=torch.int32, device=d)
        self.d_hashes = torch.empty(32 * self.batch, dtype=torch.uint8, device=d)
        self.d_target = torch.zeros(32, dtype=torch.uint8, device=d)
        self.engine = f"turbo v{self.version} int8 tensor cores ({self.compiler} + driver API), chunk {self.chunk}"

    def _launch(self, name, grid, block, args, stream, smem=0):
        vals = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_uint32(int(a))
                for a in args]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals])
        ck(cu.cuLaunchKernel(self.fn[name], grid[0], grid[1], 1, block, 1, 1, smem,
                             ctypes.c_void_p(stream.cuda_stream), ptrs, None))

    def set_template(self, prefix76):
        B = gm.expand_batch_int8(np.array([sh.seed64(sh.sha256d(prefix76))], dtype=np.uint64), K * M).reshape(K, M)
        torch.cuda.synchronize(self.dev)
        self.d_Bt = torch.from_numpy(np.ascontiguousarray(B.T).view(np.uint8)).to(self.dev)
        self.d_prefix = torch.from_numpy(np.frombuffer(prefix76, dtype=np.uint8).copy()).to(self.dev)
        torch.cuda.synchronize(self.dev)
        self.prefix = prefix76

    def _run(self, start, count, target, keep):
        count = max(4, min(count, self.batch) - min(count, self.batch) % 4)
        torch.cuda.synchronize(self.dev)
        self.d_target.copy_(torch.from_numpy(np.frombuffer(target.to_bytes(32, "little"), dtype=np.uint8).copy()))
        self.d_found.fill_(-1)
        torch.cuda.synchronize(self.dev)
        tpb = 256
        if self.version == 8:
            sg, ss = self.streams
            rowbytes = self.chunk * M
            g = 0
            for off in range(0, count, self.chunk):
                cn = min(self.chunk, count - off)
                st = (start + off) & 0xFFFFFFFF
                seeds = self.d_seeds[off:off + cn]
                ntiles = 4 * ((cn + 127) // 128)
                grid = min(ntiles, self.g8 * self.sms)
                self._launch("seeds", ((cn + tpb - 1) // tpb, 1), tpb, (self.d_prefix, st, seeds, cn), sg)
                for row in range(N):
                    L = self.d_L[0][(g & 1) * rowbytes:]
                    if g >= 2:
                        sg.wait_event(self.ev8_s[(g - 2) & 7])      # row buffer g & 1 read by SHA g-2
                    self._launch("gemm_v8", (grid, 1), 256, (seeds, self.d_Bt, L, cn, row, ntiles), sg)
                    self.ev8_g[g & 7].record(sg)
                    ss.wait_event(self.ev8_g[g & 7])
                    self._launch("sha_v8", ((cn + tpb - 1) // tpb, 1), tpb,
                                 (self.d_prefix, st, L, self.d_state[0], self.d_target, self.d_found, self.d_hashes,
                                  1 if keep else 0, cn, off, row), ss)
                    self.ev8_s[g & 7].record(ss)
                    g += 1
            for s in self.streams:
                s.synchronize()
            return count, int(self.d_found.item()) & 0xFFFFFFFF
        if self.version == 7:
            for ci, off in enumerate(range(0, count, self.chunk)):
                cn = min(self.chunk, count - off)
                s, L, S, A = self.streams[ci & 1], self.d_L[ci & 1], self.d_state[ci & 1], self.d_A[ci & 1]
                st = (start + off) & 0xFFFFFFFF
                seeds = self.d_seeds[off:off + cn]
                self._launch("seeds", ((cn + tpb - 1) // tpb, 1), tpb, (self.d_prefix, st, seeds, cn), s)
                self._launch("agen_v7", ((cn + tpb - 1) // tpb, 1), tpb, (seeds, A, cn, 0), s)
                for row in range(N):
                    self._launch("gemm_v7", (M // 128, (cn + 127) // 128), 256, (A, self.d_Bt, L, cn), s)
                    self._launch("sha_v7", ((cn + tpb - 1) // tpb, 1), tpb,
                                 (self.d_prefix, st, L, S, seeds, A, self.d_target, self.d_found, self.d_hashes,
                                  1 if keep else 0, cn, off, row), s)
            for s in self.streams:
                s.synchronize()
            return count, int(self.d_found.item()) & 0xFFFFFFFF
        if self.version == 6:
            for ci, off in enumerate(range(0, count, self.chunk)):
                cn = min(self.chunk, count - off)
                s, L, S = self.streams[ci & 1], self.d_L[ci & 1], self.d_state[ci & 1]
                st = (start + off) & 0xFFFFFFFF
                seeds = self.d_seeds[off:off + cn]
                self._launch("seeds", ((cn + tpb - 1) // tpb, 1), tpb, (self.d_prefix, st, seeds, cn), s)
                for row in range(N):
                    self._launch("gemm_v6", (M // 128, (cn + 127) // 128), 256, (seeds, self.d_Bt, L, cn, row), s)
                    self._launch("sha_v6", ((cn + tpb - 1) // tpb, 1), tpb,
                                 (self.d_prefix, st, L, S, self.d_target, self.d_found, self.d_hashes,
                                  1 if keep else 0, cn, off, row), s)
            for s in self.streams:
                s.synchronize()
            return count, int(self.d_found.item()) & 0xFFFFFFFF
        if self.version == 5:
            sg, sh_ = self.streams
            for ci, off in enumerate(range(0, count, self.chunk)):
                cn = min(self.chunk, count - off)
                L = self.d_L[ci & 1]
                st = (start + off) & 0xFFFFFFFF
                seeds = self.d_seeds[off:off + cn]
                if ci >= 2:
                    sg.wait_event(self.ev_sha[ci & 1])          # buffer free again
                self._launch("seeds", ((cn + tpb - 1) // tpb, 1), tpb, (self.d_prefix, st, seeds, cn), sg)
                grid = min(cn, self.grid) if self.grid else cn
                self._launch("gemm_v5", (grid, 1), 256, (seeds, self.d_Bt, L, cn, cn), sg)
                self.ev_gemm[ci & 1].record(sg)
                sh_.wait_event(self.ev_gemm[ci & 1])            # SHA of chunk k overlaps GEMM of chunk k+1
                self._launch("finish_v4", ((cn + tpb - 1) // tpb, 1), tpb,
                             (self.d_prefix, st, L, self.d_target, self.d_found, self.d_hashes, 1 if keep else 0, cn, off), sh_)
                self.ev_sha[ci & 1].record(sh_)
            for s in self.streams:
                s.synchronize()
            return count, int(self.d_found.item()) & 0xFFFFFFFF
        for ci, off in enumerate(range(0, count, self.chunk)):
            cn = min(self.chunk, count - off)
            s, L = self.streams[ci & 1], self.d_L[ci & 1]
            st = (start + off) & 0xFFFFFFFF
            seeds = self.d_seeds[off:off + cn]
            self._launch("seeds", ((cn + tpb - 1) // tpb, 1), tpb, (self.d_prefix, st, seeds, cn), s)
            if self.version == 4:
                self._launch("gemm_v4", (M // 128, cn // 4), 256, (seeds, self.d_Bt, L, cn), s)
                self._launch("finish_v4", ((cn + tpb - 1) // tpb, 1), tpb,
                             (self.d_prefix, st, L, self.d_target, self.d_found, self.d_hashes, 1 if keep else 0, cn, off), s)
            elif self.version == 3:
                self._launch("gemm_v3", (M // 128, cn // 4), 256, (seeds, self.d_Bt, L, cn), s)
                self._launch("finish_v2", ((cn + tpb - 1) // tpb, 1), tpb,
                             (self.d_prefix, st, L, self.d_target, self.d_found, self.d_hashes, 1 if keep else 0, cn, off), s)
            elif self.version == 2:
                self._launch("gemm_v2", (cn // 4, 1), 256, (seeds, self.d_Bt, L, cn), s, self.v2_smem)
                self._launch("finish_v2", ((cn + tpb - 1) // tpb, 1), tpb,
                             (self.d_prefix, st, L, self.d_target, self.d_found, self.d_hashes, 1 if keep else 0, cn, off), s)
            else:
                self._launch("gemm_tc", (M // 128, cn // 4), 256, (seeds, self.d_Bt, L), s)
                self._launch("finish", ((cn + tpb - 1) // tpb, 1), tpb,
                             (self.d_prefix, st, L, self.d_target, self.d_found, self.d_hashes, 1 if keep else 0, cn, off), s)
        for s in self.streams:
            s.synchronize()
        return count, int(self.d_found.item()) & 0xFFFFFFFF

    def pow_hashes(self, prefix, nonces):
        self.set_template(prefix)
        n0 = nonces[0]
        assert list(nonces) == [(n0 + i) & 0xFFFFFFFF for i in range(len(nonces))]
        count, _ = self._run(n0, len(nonces), 0, True)
        out = self.d_hashes.cpu().numpy()
        return [out[32 * i:32 * i + 32].tobytes() for i in range(len(nonces))]


def make(batch, device_index=0):
    h = TorchTurboHasher(batch, device_index)
    prefix = bytes(range(76))
    nonces = list(range(1000, 1000 + min(2 * h.chunk + 8, h.batch)))

    def ok():
        got = h.pow_hashes(prefix, nonces)
        return all(got[nonces.index(nn)] == sh.pow_hash(prefix + struct.pack("<I", nn))
                   for nn in nonces[:: len(nonces) // 6] + [nonces[-1]])
    if not ok():
        if h.version == 1:
            sys.exit("turbo self-test failed")
        nv = {8: 6, 7: 6, 6: 5, 5: 4}.get(h.version, 1)
        print(f"turbo v{h.version} failed the self-test; trying v{nv}", flush=True)
        h.engine = h.engine.replace(f"v{h.version}", f"v{nv}")
        h.version = nv
        if not ok():
            sys.exit("turbo self-test failed")
    print(f"turbo engine on {h.name}: self-test passed ({h.engine})", flush=True)
    return h


def profile(batch=131072):
    """--prof: per-kernel and whole-batch speed for v1 and v2 at a few chunk sizes."""
    import time
    global CHUNK_ARG
    for ch in (32768, 65536):
        CHUNK_ARG = ch
        h = TorchTurboHasher(batch)
        h.set_template(bytes(range(76)))
        s = h.streams[0]
        cn = h.chunk
        seeds, L = h.d_seeds[:cn], h.d_L[0]

        def timed(fn, n=10):
            fn(); torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            return (time.time() - t0) / n
        args_f = lambda: (h.d_prefix, 0, L, h.d_target, h.d_found, h.d_hashes, 0, cn, 0)
        nt = 4 * ((cn + 127) // 128)
        rows = {
            "v6 gemm x32": lambda: [h._launch("gemm_v6", (M // 128, (cn + 127) // 128), 256, (seeds, h.d_Bt, L, cn, r), s) for r in range(32)],
            "v8 gemm x32 (1/SM)": lambda: [h._launch("gemm_v8", (h.sms, 1), 256, (seeds, h.d_Bt, L, cn, r, nt), s) for r in range(32)],
            "v8 gemm x32 (2/SM)": lambda: [h._launch("gemm_v8", (2 * h.sms, 1), 256, (seeds, h.d_Bt, L, cn, r, nt), s) for r in range(32)],
            "v6 sha x32": lambda: [h._launch("sha_v6", ((cn + 255) // 256, 1), 256, (h.d_prefix, 0, L, h.d_state[0], h.d_target, h.d_found, h.d_hashes, 0, cn, 0, r), s) for r in range(32)],
            "v8 sha x32": lambda: [h._launch("sha_v8", ((cn + 255) // 256, 1), 256, (h.d_prefix, 0, L, h.d_state[0], h.d_target, h.d_found, h.d_hashes, 0, cn, 0, r), s) for r in range(32)],
        }
        for name, fn in rows.items():
            dt = timed(fn)
            print(f"chunk {cn}: {name}: {cn / dt / 1e6:.2f} M nonces/s", flush=True)
        for v, g in ((6, 1), (8, 1), (8, 2), (8, 3)):
            h.version, h.g8 = v, g
            dt = timed(lambda: h._run(0, h.batch, 0, False), 5)
            print(f"chunk {cn}: whole batch v{v} g8 {g}: {h.batch / dt / 1e6:.2f} M guesses/s", flush=True)


def main():
    global CHUNK_ARG
    for st in (sys.stdout, sys.stderr):  # a Windows console code page must never crash a "block found" line
        try:
            st.reconfigure(errors="replace")
        except Exception:
            pass
    argv = sys.argv[1:]
    if "--prof" in argv:
        return profile(524288)
    if "--chunk" in argv:
        i = argv.index("--chunk")
        CHUNK_ARG = int(argv[i + 1])
        del argv[i:i + 2]
    if "--device" not in argv:
        argv += ["--device", "cuda"]
    if "--batch" not in argv:
        argv += ["--batch", "524288"]
    sys.argv = [sys.argv[0]] + argv
    gm.CudaHasher = make
    gm.main()


if __name__ == "__main__":
    main()
