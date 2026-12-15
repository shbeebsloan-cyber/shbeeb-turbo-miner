#!/usr/bin/env python3
"""Shbeeb GPU miner (ShbeebHash v1) for a local Shbeeb node.

Engines:
  - "cuda" (NVIDIA): the whole of ShbeebHash on the GPU; kernels from shbeebhash.cl compiled by CuPy, the
    multiply by cuBLAS. pip install cupy-cuda12x numpy
  - "opencl": the whole of ShbeebHash on the GPU (shbeebhash.cl). Needs pyopencl. AMD, Intel, Apple, NVIDIA.
  - PyTorch: runs the matrix-multiply part of ShbeebHash on the graphics card:
  - Mac (Apple GPU, "mps"), NVIDIA ("cuda"), Windows AMD/Intel/NVIDIA via DirectML ("dml",
    pip install torch-directml), or the CPU as a fallback.
Gets work from the node with getblocktemplate and sends solved blocks back with submitblock.

Usage:
  gpu_miner.py --address <shbeeb address> [--testnet4|--regtest] [--rpcport N]
               [--rpcuser U --rpcpassword P | --datadir D] [--device mps|cuda|cpu] [--batch 256] [--blocks N]

Needs: Python 3.9+, numpy, torch (or torch-directml on Windows).
"""
import argparse
import base64
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

try:
    import numpy as np
except ImportError:
    exe = sys.executable
    sys.exit(f"""The miner needs numpy, which this Python ({exe}) doesn't have. Install it into this same Python:

  {exe} -m pip install numpy pyopencl        (NVIDIA cards: numpy cupy-cuda12x)

If pip says "externally-managed-environment", use a private environment instead:

  {exe} -m venv ~/shbeeb-node/venv
  ~/shbeeb-node/venv/bin/pip install numpy pyopencl
  ~/shbeeb-node/venv/bin/python {os.path.abspath(__file__)} <same options as before>

(On Windows the last two are venv\\Scripts\\pip.exe and venv\\Scripts\\python.exe.)""")

try:
    import torch
except ImportError:  # only the PyTorch engine needs it
    torch = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shbeebhash as sh  # noqa: E402  (reference spec, used for the self-test)

N, K, M = sh.N, sh.K, sh.M
GOLDEN, C1, C2 = np.uint64(sh.GOLDEN), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


# ---------------------------------------------------------------- node RPC
class Node:
    """auth is a header value, or a function returning one (re-read each try, e.g. a cookie that changes when
    the node restarts). While the node is down or starting up, calls wait and retry instead of failing."""

    def __init__(self, url, auth):
        self.url, self.auth = url, auth

    def call(self, method, *params):
        body = json.dumps({"jsonrpc": "1.0", "id": "miner", "method": method, "params": list(params)}).encode()
        for attempt in range(10**9):
            auth = self.auth() if callable(self.auth) else self.auth
            req = urllib.request.Request(self.url, body, {"Content-Type": "application/json", "Authorization": auth})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    out = json.load(r)
            except urllib.error.HTTPError as e:
                try:
                    out = json.load(e)
                except ValueError:          # 401 after a restart (new cookie), or 503 while starting
                    out = None
            except (OSError, ValueError):   # node down or restarting
                out = None
            if out is None or (out.get("error") or {}).get("code") == -28:   # -28: still loading
                if attempt % 12 == 0:
                    print(f"waiting for the node ({method})...", flush=True)
                time.sleep(5)
                continue
            if out.get("error"):
                raise RuntimeError(f"{method}: {out['error'].get('message')}")
            return out["result"]


# ---------------------------------------------------------------- block building
def sha256d(b):
    return hashlib.sha256(hashlib.sha256(b).digest()).digest()


def varint(n):
    if n < 0xfd:
        return bytes([n])
    if n <= 0xffff:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xffffffff:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def push(data):
    assert len(data) < 0x4c
    return bytes([len(data)]) + data


def script_height(h):
    """CScript() << height, exactly as Bitcoin Core writes it (BIP34)."""
    if 1 <= h <= 16:
        return bytes([0x50 + h])
    out = bytearray()
    while h:
        out.append(h & 0xff)
        h >>= 8
    if out[-1] & 0x80:
        out.append(0)
    return push(bytes(out))


def build_coinbase(tpl, payout_script, extranonce, training=None):
    """Coinbase paying the miner, then (proof of training) each verified trainer, then the witness commitment.

    training: [(scriptPubKey bytes, sats)] in consensus order; defaults to the template's "trainingpayouts".
    """
    if training is None:
        training = [(bytes.fromhex(t["script"]), t["amount"]) for t in tpl.get("trainingpayouts", [])]
    script_sig = script_height(tpl["height"]) + push(struct.pack("<Q", extranonce)) + push(b"/shbeeb-gpu/")
    vin = varint(1) + b"\x00" * 32 + b"\xff" * 4 + varint(len(script_sig)) + script_sig + b"\xff" * 4
    miner_value = tpl["coinbasevalue"] - sum(a for _, a in training)
    outs = [struct.pack("<q", miner_value) + varint(len(payout_script)) + payout_script]
    outs += [struct.pack("<q", a) + varint(len(sc)) + sc for sc, a in training]
    commitment = tpl.get("default_witness_commitment")
    if commitment:
        c = bytes.fromhex(commitment)
        outs.append(struct.pack("<q", 0) + varint(len(c)) + c)
    vout = varint(len(outs)) + b"".join(outs)
    version, locktime = struct.pack("<i", 2), struct.pack("<I", 0)
    no_witness = version + vin + vout + locktime
    with_witness = version + b"\x00\x01" + vin + vout + varint(1) + varint(32) + b"\x00" * 32 + locktime
    return no_witness, (with_witness if commitment else no_witness)


def merkle_root(txids):
    layer = list(txids)
    while len(layer) > 1:
        if len(layer) % 2:
            layer.append(layer[-1])
        layer = [sha256d(layer[i] + layer[i + 1]) for i in range(0, len(layer), 2)]
    return layer[0]


def target_from_bits(bits):
    exp, mant = bits >> 24, bits & 0x007FFFFF
    return mant << (8 * (exp - 3)) if exp > 3 else mant >> (8 * (3 - exp))


# ---------------------------------------------------------------- ShbeebHash on the GPU
def expand_batch(seeds_u64, count):
    """Rows of `count` int8 values in [-64, 63], one row per 64-bit seed (same as shbeebhash.expand)."""
    i = np.arange(1, (count + 7) // 8 + 1, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        z = seeds_u64[:, None] + i * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    b = np.ascontiguousarray(z.astype("<u8")).view(np.uint8)[:, :count]
    return (b & 0x7F).astype(np.float32) - 64.0


def expand_batch_int8(seeds_u64, count):
    """Like expand_batch, as int8 (1 byte per value, so uploads to the GPU are 4x smaller)."""
    i = np.arange(1, (count + 7) // 8 + 1, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        z = seeds_u64[:, None] + i * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    b = np.ascontiguousarray(z.astype("<u8")).view(np.uint8)[:, :count]
    return (b & 0x7F).astype(np.int8) - np.int8(64)


def seed64(d):
    a, b, c, e = struct.unpack("<4Q", d)
    return a ^ b ^ c ^ e


def _s64(x):
    return x - (1 << 64) if x >= 1 << 63 else x


T_GOLDEN, T_C1, T_C2 = _s64(sh.GOLDEN), _s64(0xBF58476D1CE4E5B9), _s64(0x94D049BB133111EB)


def _lsr(z, s):
    """Logical right shift on int64 tensors (torch only has arithmetic shift)."""
    return (z >> s) & ((1 << (64 - s)) - 1)


def expand_torch(seeds, count):
    """Same as expand_batch, computed on the device. seeds: int64 tensor (bit pattern of the uint64 seeds)."""
    i = torch.arange(1, (count + 7) // 8 + 1, dtype=torch.int64, device=seeds.device)[None, :]
    z = seeds[:, None] + i * T_GOLDEN  # int64 math wraps like uint64
    z = (z ^ _lsr(z, 30)) * T_C1
    z = (z ^ _lsr(z, 27)) * T_C2
    z = z ^ _lsr(z, 31)
    b = z.contiguous().view(torch.uint8)[:, :count]  # little-endian bytes
    return (b & 0x7F).to(torch.float32) - 64.0


def make_device(name):
    if name == "dml":  # AMD/Intel/NVIDIA on Windows through DirectML (pip install torch-directml)
        import torch_directml
        return torch_directml.device()
    return torch.device(name)


class Hasher:
    def __init__(self, device, gpu_expand=True, threads=None):
        self.device = make_device(device)
        # numpy and hashlib release the GIL on big arrays, so CPU-side work spreads over threads
        self.threads = threads or os.cpu_count() or 4
        self.pool = ThreadPoolExecutor(self.threads)
        self.gpu_expand = gpu_expand  # make A on the device; falls back to numpy if the device can't
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False  # TF32 would round; ShbeebHash needs exact float32
        torch.set_float32_matmul_precision("highest")

    def set_template(self, prefix76):
        B = expand_batch(np.array([seed64(sha256d(prefix76))], dtype=np.uint64), K * M).reshape(K, M)
        self.B = torch.from_numpy(B).to(self.device)

    def low_bytes(self, headers):
        """For a list of 80-byte headers sharing the same first 76 bytes: low byte of every C value."""
        seeds = np.array([seed64(sha256d(h)) for h in headers], dtype=np.uint64)
        if self.gpu_expand:
            A = expand_torch(torch.from_numpy(seeds.view(np.int64)).to(self.device), N * K)
        else:
            parts = np.array_split(seeds, min(self.threads, len(seeds)))
            A8 = np.concatenate(list(self.pool.map(lambda p: expand_batch_int8(p, N * K), parts)))
            A = torch.from_numpy(A8).to(self.device).to(torch.float32)
        C = torch.matmul(A.reshape(len(headers), N, K), self.B)  # exact: every value is an integer below 2^22
        low = C - 256.0 * torch.floor(C / 256.0)  # low byte (two's complement), exact in float32
        return low.to(torch.uint8).cpu().numpy()

    def search(self, prefix, start, count, target):
        headers = [prefix + struct.pack("<I", (start + n) & 0xFFFFFFFF) for n in range(count)]
        return self.find(headers, target)

    def pow_hashes(self, prefix, nonces):
        headers = [prefix + struct.pack("<I", n) for n in nonces]
        self.set_template(prefix)
        return [sha256d(h + hashlib.sha256(low.tobytes()).digest()) for h, low in zip(headers, self.low_bytes(headers))]

    def find(self, headers, target):
        """Returns the first header whose ShbeebHash meets the target, or None."""
        lows = self.low_bytes(headers)

        def scan(rng):
            for i in rng:
                pw = sha256d(headers[i] + hashlib.sha256(lows[i].tobytes()).digest())
                if int.from_bytes(pw, "little") <= target:
                    return i
            return None

        step = (len(headers) + self.threads - 1) // self.threads
        for hit in self.pool.map(scan, [range(i, min(i + step, len(headers))) for i in range(0, len(headers), step)]):
            if hit is not None:
                return headers[hit]
        return None


class OpenCLHasher:
    """Everything per guess runs on the GPU (kernels in shbeebhash.cl). Works with AMD, NVIDIA, Intel, Apple."""
    gpu_expand = True

    def __init__(self, batch, platform=None, device_index=0):
        import pyopencl as cl
        self.cl = cl
        plats = cl.get_platforms()
        devs = [d for p in plats if platform is None or platform.lower() in p.name.lower()
                for d in p.get_devices(device_type=cl.device_type.GPU)]
        if not devs:
            devs = [d for p in plats for d in p.get_devices()]
        self.dev = devs[device_index]
        self.name = self.dev.name.strip()
        self.ctx = cl.Context([self.dev])
        self.q = cl.CommandQueue(self.ctx)
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shbeebhash.cl")).read()
        self.prg = cl.Program(self.ctx, src).build()
        self.batch = max(4, batch - batch % 4)  # gemm tiles are 128 rows = 4 nonces
        mf = cl.mem_flags
        self.b_seeds = cl.Buffer(self.ctx, mf.READ_WRITE, 8 * self.batch)
        self.b_A = cl.Buffer(self.ctx, mf.READ_WRITE, self.batch * N * K)
        self.b_L = cl.Buffer(self.ctx, mf.READ_WRITE, self.batch * N * M)
        self.b_found = cl.Buffer(self.ctx, mf.READ_WRITE, 4)
        self.b_hashes = cl.Buffer(self.ctx, mf.READ_WRITE, 32 * self.batch)
        self.b_B = cl.Buffer(self.ctx, mf.READ_ONLY, K * M)
        self.b_prefix = cl.Buffer(self.ctx, mf.READ_ONLY, 76)
        self.b_target = cl.Buffer(self.ctx, mf.READ_ONLY, 32)
        self.k_seeds, self.k_expand = self.prg.seeds, self.prg.expand
        self.k_gemm, self.k_finish = self.prg.gemm, self.prg.finish

    def set_template(self, prefix76):
        B = expand_batch_int8(np.array([seed64(sha256d(prefix76))], dtype=np.uint64), K * M)
        self.cl.enqueue_copy(self.q, self.b_B, np.ascontiguousarray(B))
        self.cl.enqueue_copy(self.q, self.b_prefix, np.frombuffer(prefix76, dtype=np.uint8))
        self.prefix = prefix76

    def _run(self, start, count, target, keep):
        count = max(4, count - count % 4)
        self.cl.enqueue_copy(self.q, self.b_target, np.frombuffer(target.to_bytes(32, "little"), dtype=np.uint8))
        self.cl.enqueue_copy(self.q, self.b_found, np.array([0xFFFFFFFF], dtype=np.uint32))
        st = np.uint32(start & 0xFFFFFFFF)
        cnt = np.uint32(count)
        self.k_seeds(self.q, (count,), None, self.b_prefix, st, self.b_seeds, cnt)
        self.k_expand(self.q, (count * (N * K // 8),), None, self.b_seeds, self.b_A, cnt)
        self.k_gemm(self.q, (M // 128 * 16, count * N // 128 * 16), (16, 16), self.b_A, self.b_B, self.b_L)
        self.k_finish(self.q, (count,), None, self.b_prefix, st, self.b_L, self.b_target, self.b_found,
                      self.b_hashes, np.uint32(1 if keep else 0), cnt)
        found = np.empty(1, dtype=np.uint32)
        self.cl.enqueue_copy(self.q, found, self.b_found)
        return count, int(found[0])

    def search(self, prefix, start, count, target):
        if prefix != getattr(self, "prefix", None):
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
        count, _ = self._run(n0, len(nonces), 0, True)
        out = np.empty(32 * count, dtype=np.uint8)
        self.cl.enqueue_copy(self.q, out, self.b_hashes)
        return [out[32 * i:32 * i + 32].tobytes() for i in range(len(nonces))]


class CudaHasher(OpenCLHasher):
    """NVIDIA: the same kernels compiled by CuPy (NVRTC, no CUDA toolkit needed), matrix multiply by cuBLAS.

    pip install cupy-cuda12x  (or cupy-cuda11x for older drivers)
    """

    def __init__(self, batch, device_index=0):
        os.environ.setdefault("CUPY_TF32", "0")  # TF32 would round; float32 SGEMM is exact for ShbeebHash values
        import cupy as cp
        self.cp = cp
        cp.cuda.Device(device_index).use()
        self.device_index = device_index
        props = cp.cuda.runtime.getDeviceProperties(device_index)
        self.name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shbeebhash.cl")).read()
        mod = cp.RawModule(code=src, options=("--std=c++14",))
        self.k_seeds, self.k_expand, self.k_finish = (mod.get_function(n) for n in ("seeds", "expand", "finish"))
        self.batch = max(4, batch - batch % 4)
        self.d_seeds = cp.empty(self.batch, dtype=cp.uint64)
        self.d_A = cp.empty((self.batch * N, K), dtype=cp.float32)
        self.d_C = cp.empty((self.batch * N, M), dtype=cp.float32)
        self.d_found = cp.empty(1, dtype=cp.uint32)
        self.d_hashes = cp.empty(32 * self.batch, dtype=cp.uint8)
        self.d_target = cp.zeros(32, dtype=cp.uint8)

    def set_template(self, prefix76):
        cp = self.cp
        B = expand_batch_int8(np.array([seed64(sha256d(prefix76))], dtype=np.uint64), K * M).reshape(K, M)
        self.d_B = cp.asarray(B.astype(np.float32))
        self.d_prefix = cp.asarray(np.frombuffer(prefix76, dtype=np.uint8))
        self.prefix = prefix76

    def _run(self, start, count, target, keep):
        cp = self.cp
        count = max(4, min(count, self.batch) - min(count, self.batch) % 4)
        self.d_target.set(np.frombuffer(target.to_bytes(32, "little"), dtype=np.uint8))
        self.d_found.fill(0xFFFFFFFF)
        st, cnt = np.uint32(start & 0xFFFFFFFF), np.uint32(count)
        tpb = 256
        self.k_seeds(((count + tpb - 1) // tpb,), (tpb,), (self.d_prefix, st, self.d_seeds, cnt))
        items = count * (N * K // 8)
        self.k_expand(((items + tpb - 1) // tpb,), (tpb,), (self.d_seeds, self.d_A, cnt))
        rows = count * N
        cp.matmul(self.d_A[:rows], self.d_B, out=self.d_C[:rows])
        self.k_finish(((count + tpb - 1) // tpb,), (tpb,), (self.d_prefix, st, self.d_C, self.d_target, self.d_found,
                                                          self.d_hashes, np.uint32(1 if keep else 0), cnt))
        return count, int(self.d_found.get()[0])

    def pow_hashes(self, prefix, nonces):
        self.set_template(prefix)
        n0 = nonces[0]
        assert list(nonces) == [(n0 + i) & 0xFFFFFFFF for i in range(len(nonces))]
        count, _ = self._run(n0, len(nonces), 0, True)
        out = self.d_hashes.get()
        return [out[32 * i:32 * i + 32].tobytes() for i in range(len(nonces))]


def opencl_self_test(hasher):
    prefix = bytes(range(76))
    for nonces in ([0, 1, 2, 3], [2**32 - 2, 2**32 - 1, 0, 1]):
        got = hasher.pow_hashes(prefix, nonces)
        want = [sh.pow_hash(prefix + struct.pack("<I", n)) for n in nonces]
        if got != want:
            sys.exit("self-test FAILED: OpenCL ShbeebHash does not match the reference")


def passes_self_test(hasher):
    """Checks a batch of headers against the reference."""
    prefix = bytes(range(76))
    headers = [prefix + struct.pack("<I", n) for n in (0, 1, 77, 2**32 - 1)]
    try:
        hasher.set_template(prefix)
        lows = hasher.low_bytes(headers)
    except Exception as e:  # e.g. a device without 64-bit integer ops
        print(f"  ({type(e).__name__}: {str(e)[:120]})", flush=True)
        return False
    return all(sha256d(h + hashlib.sha256(low.tobytes()).digest()) == sh.pow_hash(h) for h, low in zip(headers, lows))


def self_test(hasher):
    if passes_self_test(hasher):
        return
    print("  making tables on the device failed the self-test; making them on the CPU instead", flush=True)
    hasher.gpu_expand = False
    if not passes_self_test(hasher):
        sys.exit("self-test FAILED: this device does not compute ShbeebHash exactly")


# ---------------------------------------------------------------- main loop
def default_datadir():
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Shbeeb")
    if sys.platform == "win32":
        return os.path.join(os.environ["LOCALAPPDATA"], "Shbeeb")
    return os.path.expanduser("~/.shbeeb")


def default_device():
    try:
        import cupy  # noqa: F401  (NVIDIA)
        if cupy.cuda.runtime.getDeviceCount() > 0:
            return "cuda"
    except Exception:
        pass
    try:
        import pyopencl as cl
        if any(p.get_devices(device_type=cl.device_type.GPU) for p in cl.get_platforms()):
            return "opencl"
    except Exception:
        pass
    if torch is None:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_directml  # noqa: F401
        return "dml"
    except ImportError:
        return "cpu"



def gpu_watts(a, hasher):
    """Board power right now (watts) from nvidia-smi, for NVIDIA cards; None elsewhere."""
    if a.device != "cuda" and "NVIDIA" not in getattr(hasher, "name", "").upper():
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-i", str(a.gpu)],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def card_name(a, hasher, label):
    name = getattr(hasher, "name", None)
    if name:
        return name.strip()
    if a.device == "mps":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
            return f"{chip} GPU" if chip else "Apple GPU"
        except Exception:
            return "Apple GPU"
    if a.device == "cuda" and torch is not None:
        return torch.cuda.get_device_name(a.gpu)
    return label


def bench(a, hasher, label):
    """--bench: hash a random header for a.bench seconds and print one shareable line (benchmarks page format)."""
    name, secs = card_name(a, hasher, label), max(10.0, a.bench)
    print(f"benchmarking {name} for {secs:.0f} s (batch {a.batch}); keep other GPU work closed...", flush=True)
    prefix = os.urandom(76)
    hasher.set_template(prefix)
    for s in range(0, a.batch * 2, a.batch):                  # warm-up: compile, caches, clocks
        hasher.search(prefix, s, a.batch, 0)
    watts, stop = [], threading.Event()

    def sample():
        while not stop.wait(1):
            w = gpu_watts(a, hasher)
            if w is not None:
                watts.append(w)
    threading.Thread(target=sample, daemon=True).start()
    n, start, t0 = 0, a.batch * 2, time.time()
    last = t0
    while time.time() - t0 < secs:
        hasher.search(prefix, start, a.batch, 0)
        n += a.batch
        start += a.batch
        if time.time() - last >= 10:
            last = time.time()
            print(f"  {n / (last - t0):,.0f} guesses/s so far", flush=True)
    dt = time.time() - t0
    stop.set()
    rate = n / dt
    w = watts[len(watts) // 4:] or watts                     # skip the ramp-up
    power = f"{sum(w) / len(w):.0f} W measured" if w else "power: add your card's draw (W)"
    engine = "CUDA" if label.startswith("CUDA") else "OpenCL" if label.startswith("OpenCL") else a.device
    print(f"\nShbeeb benchmark: {name} | {rate:,.0f} guesses/s | {power} | {engine}, batch {a.batch}, {dt:.0f} s", flush=True)
    print("Post that line in the Shbeeb Coin Discord to add your card to https://shbeebcoin.com/benchmarks", flush=True)


def pool_post(url, obj):
    """POST JSON to the pool, retrying while it's unreachable."""
    delay = 2
    while True:
        try:
            req = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json",
                                                                       "User-Agent": "shbeeb-gpu-miner"})
            return json.load(urllib.request.urlopen(req, timeout=30))
        except urllib.error.HTTPError as e:
            try:
                body = json.load(e)
            except ValueError:
                body = {"error": f"HTTP {e.code}"}
            if e.code == 400:
                raise SystemExit(f"pool refused: {body.get('error')}")
            err = body.get("error")
        except (OSError, ValueError) as e:
            err = e
        print(f"pool unreachable ({err}); retrying in {delay}s", flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 60)


def gpu_bus_id(hasher):
    """PCI bus number of the card, so monitors like HiveOS can match it to their GPU list (None if unknown)."""
    dev = getattr(hasher, "dev", None)
    for attr in ("topology_amd", "pci_bus_id_nv"):
        try:
            v = getattr(dev, attr)
            return int(v.bus if attr == "topology_amd" else v)
        except Exception:
            pass
    try:
        bus = hasher.cp.cuda.runtime.getDeviceProperties(getattr(hasher, "device_index", 0))["pciBusID"]
        return int(bus)
    except Exception:
        return None


def write_stats(a, hasher, label, rate, shares, rejected, found, t0):
    if not a.stats_file:
        return
    data = {"hashrate": rate, "shares": shares, "rejected": rejected, "blocks": found, "device": label,
            "gpu": a.gpu, "bus": gpu_bus_id(hasher), "uptime": int(time.time() - t0), "updated": int(time.time())}
    tmp = a.stats_file + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, a.stats_file)   # readers never see a half-written file


def pool_loop(a, hasher, label):
    """Pool mining: get work, look for shares (and blocks), send them back."""
    base = a.pool.rstrip("/")
    found, shares, rejected, hashes, t0, last_report = 0, 0, 0, 0, time.time(), time.time()
    since_hashes, since_t = 0, time.time()
    print(f"mining in the pool {base} ({a.mode} mode) as {a.address}.{a.worker} on {label}", flush=True)
    while not a.blocks or found < a.blocks:
        w = pool_post(base + "/api/work", {"address": a.address, "worker": a.worker, "mode": a.mode})
        prefix, target = bytes.fromhex(w["prefix"]), int(w["share_target"], 16)
        hasher.set_template(prefix)
        started, start = time.time(), 0
        while start < 2**32 and time.time() - started < 15:
            count = min(a.batch, 2**32 - start)
            solved = hasher.search(prefix, start, count, target)
            if solved:
                nonce = struct.unpack("<I", solved[76:80])[0]
                hashes += nonce + 1 - start
                start = nonce + 1
                r = pool_post(base + "/api/submit", {"job": w["job"], "nonce": nonce})
                if r.get("block"):
                    found += 1
                    print(f"BLOCK {w['height']} found by this miner: {r['block'][:16]}…", flush=True)
                elif r.get("ok"):
                    shares += 1
                elif "stale" in str(r.get("error")):
                    break
                else:
                    rejected += 1
                    print(f"share rejected: {r.get('error') or r.get('block_rejected')}", flush=True)
            else:
                hashes += count
                start += count
        if time.time() - last_report > a.report_every:
            now = time.time()
            rate = (hashes - since_hashes) / (now - since_t)   # speed over the last interval, not since start
            since_hashes, since_t, last_report = hashes, now, now
            print(f"{rate:,.0f} hashes/s on {label}; {shares} shares accepted, "
                  f"{found} blocks", flush=True)
            write_stats(a, hasher, label, rate, shares, rejected, found, t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--address", help="your Shbeeb address (rewards go here); not needed with --bench")
    net = ap.add_mutually_exclusive_group()
    net.add_argument("--testnet4", action="store_true")
    net.add_argument("--regtest", action="store_true")
    ap.add_argument("--rpchost", default="127.0.0.1")
    ap.add_argument("--rpcport", type=int)
    ap.add_argument("--rpcuser")
    ap.add_argument("--rpcpassword")
    ap.add_argument("--datadir", help="read the .cookie file from here instead of --rpcuser/--rpcpassword")
    ap.add_argument("--device",
                    help="cuda (NVIDIA, CuPy), opencl (any GPU), mps (Mac), dml (Windows DirectML), cpu "
                         "(default: the best one found; if it fails to start, the next one is tried)")
    ap.add_argument("--torch", action="store_true", help="use the PyTorch engine for cuda instead of CuPy")
    ap.add_argument("--platform", help="OpenCL platform name to use, e.g. AMD (default: first with a GPU)")
    ap.add_argument("--batch", type=int, help="nonces per GPU call (default 16384 on CUDA, 4096 otherwise)")
    ap.add_argument("--blocks", type=int, default=0, help="stop after this many blocks (0 = forever)")
    ap.add_argument("--pool", help="mine in a pool instead of with your own node, e.g. https://shbeebpool.com/coin")
    ap.add_argument("--mode", choices=("solo", "public"), default="solo",
                    help="pool mode: solo (a block you find pays you) or public (every block pays everyone's shares)")
    ap.add_argument("--worker", default=socket.gethostname().split(".")[0][:32], help="worker name shown on the pool")
    ap.add_argument("--gpu", type=int, default=0, help="which graphics card to use with opencl/cuda (0 = first)")
    ap.add_argument("--stats-file", help="write speed and share counts here as JSON (for HiveOS and other monitors)")
    ap.add_argument("--report-every", type=int, default=60, help="seconds between speed reports (default 60)")
    ap.add_argument("--bench", type=float, nargs="?", const=60, metavar="SECONDS",
                    help="measure this card's speed (default 60 s) and print one line to share; no node or pool needed")
    a = ap.parse_args()
    if not a.bench and not a.address:
        ap.error("--address is required (or use --bench to only measure speed)")

    port = a.rpcport or (19743 if a.regtest else 19732 if a.testnet4 else 9732)
    if a.rpcuser:
        auth = "Basic " + base64.b64encode(f"{a.rpcuser}:{a.rpcpassword}".encode()).decode()
    else:
        sub = "regtest" if a.regtest else "testnet4" if a.testnet4 else ""
        cookie = os.path.join(a.datadir or default_datadir(), sub, ".cookie")

        def auth():   # re-read: the node writes a new cookie every time it starts
            try:
                return "Basic " + base64.b64encode(open(cookie).read().strip().encode()).decode()
            except OSError:
                return ""
    if not a.pool and not a.bench:
        node = Node(f"http://{a.rpchost}:{port}/", auth)
        payout = bytes.fromhex(node.call("validateaddress", a.address)["scriptPubKey"])

    auto_device, auto_batch = a.device is None, a.batch is None
    if auto_device:
        a.device = default_device()
    if a.batch is None:
        a.batch = 16384 if a.device == "cuda" and not a.torch else 4096  # NVIDIA L4: 263k/s at 16384 vs 158k at 4096
    hasher = None
    if a.device == "cuda" and not a.torch:
        try:
            hasher = CudaHasher(a.batch, a.gpu)
            opencl_self_test(hasher)
            print(f"CUDA on {hasher.name}: self-test passed (matches the ShbeebHash reference; all work on the GPU)", flush=True)
            label = f"CUDA {hasher.name}"
        except Exception as e:
            if not auto_device:
                raise
            # e.g. a rented box whose CuPy can't find the CUDA headers: try the next engine instead of crashing
            hasher = None
            print(f"CUDA (CuPy) could not start: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", flush=True)
            a.device = "opencl"
            try:
                import pyopencl as cl
                if not any(p.get_devices(device_type=cl.device_type.GPU) for p in cl.get_platforms()):
                    raise RuntimeError("no OpenCL GPU")
            except Exception:
                if torch is None:
                    raise e  # nothing else to run this card on: show the CUDA error
                a.device = "cuda" if torch.cuda.is_available() else "cpu"
                a.torch = a.device == "cuda"
            print(f"trying {a.device}{' (PyTorch)' if a.torch else ''} instead", flush=True)
            if auto_batch:
                a.batch = 4096
    if hasher is not None:
        pass  # CUDA started above
    elif a.device == "opencl":
        hasher = OpenCLHasher(a.batch, a.platform, a.gpu)
        opencl_self_test(hasher)
        print(f"OpenCL on {hasher.name}: self-test passed (matches the ShbeebHash reference; all work on the GPU)", flush=True)
        label = f"OpenCL {hasher.name}"
    else:
        hasher = Hasher(a.device)
        self_test(hasher)
        where = "on the device" if hasher.gpu_expand else "on the CPU"
        print(f"device {a.device}: self-test passed (matches the ShbeebHash reference; tables made {where})", flush=True)
        label = a.device

    if a.bench:
        return bench(a, hasher, label)
    if a.pool:
        return pool_loop(a, hasher, label)
    found, extranonce, hashes, t0 = 0, 0, 0, time.time()
    while not a.blocks or found < a.blocks:
        tpl = node.call("getblocktemplate", {"rules": ["segwit"]})
        extranonce += 1
        cb_txid_bytes, cb_full = build_coinbase(tpl, payout, extranonce)
        txids = [sha256d(cb_txid_bytes)] + [bytes.fromhex(t["txid"])[::-1] for t in tpl["transactions"]]
        bits, ntime = int(tpl["bits"], 16), max(tpl["curtime"], tpl["mintime"])
        target = target_from_bits(bits)
        prefix = (struct.pack("<i", tpl["version"]) + bytes.fromhex(tpl["previousblockhash"])[::-1]
                  + merkle_root(txids) + struct.pack("<II", ntime, bits))
        hasher.set_template(prefix)
        started, solved = time.time(), None
        for start in range(0, 2**32, a.batch):
            count = min(a.batch, 2**32 - start)
            solved = hasher.search(prefix, start, count, target)
            hashes += count
            if solved or time.time() - started > 15:  # refresh work so new transactions and blocks get picked up
                break
        if solved:
            block = solved + varint(1 + len(tpl["transactions"])) + cb_full + b"".join(bytes.fromhex(t["data"]) for t in tpl["transactions"])
            res = node.call("submitblock", block.hex())
            rate = hashes / (time.time() - t0)
            if res is None:
                found += 1
                print(f"block {tpl['height']} accepted  id {sha256d(solved)[::-1].hex()[:16]}…  "
                      f"{rate:,.0f} hashes/s on {label}", flush=True)
            else:
                print(f"block {tpl['height']} rejected: {res}", flush=True)


if __name__ == "__main__":
    main()
