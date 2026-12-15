# Shbeeb turbo miner (NVIDIA and Mac)

A faster engine for ShbeebHash v1, plugged into the stock public miner (`gpu_miner.py` and `shbeebhash.py`
are unmodified MIT copies from the shbeeb-chain repo, `contrib/shbeeb/`). Pool, solo and `--bench` modes are
unchanged.

Works on **Windows and Linux** with any **NVIDIA RTX 30, 40 or 50 series** card (compute capability 8.0+;
also A100/H100/L4/L40). Needs Python 3.10–3.13, an up-to-date NVIDIA driver, PyTorch with CUDA and NumPy.
No CUDA toolkit, CuPy or Visual Studio needed: `turbo.cu` is compiled for your card on first start by NVRTC,
which ships with PyTorch (or by `nvcc` if it is on PATH), and cached in the temp folder.

## Download and install

Download the zip from the [latest release](https://github.com/shbeebsloan-cyber/shbeeb-turbo-miner/releases/latest)
and unpack it, or clone the repo with git. Then install PyTorch (CUDA build) and NumPy in a virtual environment.

**Linux** (tested: RTX 3060, 4090 and 5090 on Ubuntu):

```bash
git clone https://github.com/shbeebsloan-cyber/shbeeb-turbo-miner && cd shbeeb-turbo-miner
python3 -m venv venv
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install numpy
venv/bin/python shbeeb_turbo_torch.py --bench 30
```

**Windows (beta):** the code is the same, but the Windows-specific parts (loading `nvcuda.dll`, the temp-folder
cache) have not been run on a Windows machine yet. If it fails, the self-test falls back to the stock engine or
stops; please report what it prints in `#mining-help` on the Shbeeb Coin Discord.

```powershell
cd shbeeb-turbo-miner          # the unpacked zip folder
py -m venv venv
venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\pip install numpy
venv\Scripts\python shbeeb_turbo_torch.py --bench 30
```

(If `py` is missing, install Python 3.10–3.13 from python.org first.)

**Mac (Apple silicon M1 or newer), Terminal:**

```bash
brew install gh
gh auth login
gh repo clone shbeebsloan-cyber/shbeeb-turbo-miner && cd shbeeb-turbo-miner
python3 -m venv venv
venv/bin/pip install numpy pyobjc-framework-Metal
venv/bin/python shbeeb_turbo_metal.py --bench 30
```

(no Homebrew? install the GitHub CLI from https://cli.github.com instead.) Mining on a Mac:
`venv/bin/python shbeeb_turbo_metal.py --pool https://shbeebpool.com/coin --mode public --address shb1...`

## Mining

```
python shbeeb_turbo_torch.py --pool https://shbeebpool.com/coin --mode public --address shb1...
```

(use `venv\Scripts\python` on Windows or `venv/bin/python` on Linux). Optional `--chunk 32768` (RTX 3060) or
`--chunk 65536` (RTX 5090) gave 2–3% more. `TURBO_COMPILER=nvrtc` or `nvcc` forces a compiler. The stock miner
for comparison: `python gpu_miner.py --device cuda --bench 30` (needs `cupy-cuda12x` too).

`TURBO_V=5`, `4` or `1` selects older kernels; if a version fails the start-up self-test the launcher falls back to the next one. `shbeeb_turbo.py` is the first CuPy launcher (v1 kernels only).

## Where the speed comes from

The stock CUDA engine expands A into float32 (64 KB per guess) in memory, multiplies with cuBLAS SGEMM
(FP32), writes C back as float32 (another 64 KB), and then a one-thread-per-nonce SHA pass reads it one
float per byte.

ShbeebHash keeps only `C & 0xFF`, so C only matters mod 256, and A and B fit exactly in int8 ([-64, 63]).
`turbo.cu` therefore:

1. multiplies on **int8 tensor cores** (`mma.sync m16n8k32 s8`), which are 8–30× the FP32 rate depending on
   the card;
2. builds the A tiles **in shared memory straight from the seed**, so A never goes to DRAM;
3. stores **1 byte per result** (16 KB per guess);
4. (v4) stages each 128×128 output tile in shared memory and writes it out as 16-byte chunks
   **interleaved by nonce** (`L[chunk][nonce]`), so the GEMM's stores are coalesced, and so is the SHA-256
   pass, where lane *n* reads chunk *c* of nonce *n* right next to lane *n+1*;
5. (v5) loads MMA fragments with `ldmatrix`, double-buffers B with `cp.async` while A for the next stage is
   generated, and runs the SHA pass of one chunk on a second stream alongside the next chunk's GEMM;
6. (v6) streams **row by row**: SHA-256 eats each nonce's string in order, 512 bytes (one C row) at a time, so
   for each of the 32 rows the GEMM makes that row for every nonce in the chunk (16 MB, inside the 72 MB L2)
   and the SHA pass absorbs it into a running state. The 16 KB per guess never goes out to DRAM.

## Measured (RunPod RTX 4090, 2026-12-15)

| | guesses/s | vs stock |
|---|---|---|
| Stock `gpu_miner.py --device cuda --bench 30` | 1,468,922 | 1.0× |
| Turbo, first version (L2-sized chunks of 1,728 nonces) | ~5,160,000 | 3.5× |
| Turbo, chunk 32,768 (`--bench 20`) | **10,195,392** | **6.9×** |
| Turbo v1 in pool mode (stock pool loop) | ~8,300,000 | 5.6× |
| **Turbo v4**, chunk 32,768 (`--bench 15`, 449 W) | **15,458,907** | **10.5×** |
| Turbo v4 in pool mode (17 shares accepted, 0 rejected) | ~15,000,000 | 10.2× |
| Turbo v5, chunk 131,072, batch 524,288 (`--bench 10`) | 16,343,606 | 11.1× |
| **Turbo v6**, chunk 32,768, batch 524,288 (`--bench 10`, 448 W) | **17,198,800** | **11.7×** |
| Turbo v6 in pool mode (14 shares accepted, 0 rejected) | ~16,100,000–16,500,000 | 11.0–11.2× |

Per-kernel profile at chunk 32,768 (M nonces/s):

| kernel | v1 | v4 |
|---|---|---|
| int8 GEMM | 15.9 | 23.8 |
| SHA-256 pass | 27.8 | 54.0 |
| whole batch | 10.2–10.6 | 15.8 |

Round 3 profile (M nonces/s, chunk 32,768): v5 GEMM 26.1, v6 GEMM 23.1 per full pass, v6 SHA 48–50 (with its
data in L2). v4's SHA pass speeds up with chunk size (14 → 28 → 53 → 56 M/s at 8K → 16K → 32K → 128K), but it
runs at the same ~50 M/s even with its data in L2. So it is **compute-bound**, not memory-bound: 258 SHA-256
compressions per guess are the floor. Generating A from SplitMix64 inside the GEMM (four times per guess,
once per column tile) costs about as many integer operations as the SHA pass does.

The v1 GEMM was held back by its scattered 2-byte stores, not by the math. Two dead ends: v2 (all of A
generated once into 88 KB of shared memory, one block per SM) and v3 (v1 tiling with 4-byte nonce-interleaved
stores) each ran the GEMM at only 7.7 M/s. The 65,536 chunk fails the self-test in the torch launcher, so the
chunk is capped at 32,768. **20× is still not reached.** The next steps would be to:

- generate A once per guess instead of four times (keep a 64×512 A slice in shared memory and loop over the
  column tiles), which frees about a third of the integer work;
- fuse the two passes into one kernel with specialized warps (tensor-core warps make row *i+1* while
  SHA warps hash row *i*), so the tensor-core and integer work truly overlap;
- make pool share submits asynchronous (the stock loop blocks about 0.6 s on every pool request).

Theoretical int8 ceiling: about 39 M/s on a 4090 (24× stock).

## Safety

Every start runs the reference self-test (including nonce wrap-around and multi-chunk batches). If the turbo
engine fails it or the card is older than compute capability 8.0 (Turing/Pascal), the stock engine runs
instead, so the miner never submits wrong hashes.

`emulate_check.py` checks the kernel's indexing on a CPU (no GPU needed). It replays one 128×128 tile lane
by lane, using the PTX fragment layouts, and compares the result with the reference.

Apple and AMD cards have no int8 tensor cores of this kind. The best possible there is about 2–4× over
stock, never 20×.

### Round 4: v7 (A generated once per guess) did not help

v7 makes each guess's A matrix once: the hashing pass generates the next A row into an L2 buffer, and the
multiply step copies it in with cp.async. It passes the self-test but runs at **9.7 M/s vs v6's 16.9 M/s** on the
same 4090. Profile at chunk 32768: v7 multiply x32 is 11.1 M/s (v6: 23.1), and v7 hash+A-gen is 37.7 M/s (v6 hash: 48.7).
Generating A inside the GEMM was effectively free: it overlaps the tensor-core work. Loading A from memory instead
leaves the double-buffered pipeline waiting on memory, and the extra work in the hash pass slows the compute-bound SHA.
v6 stays the default; v7 remains selectable with `TURBO_V=7`. The real remaining lever is the SHA pass itself.

### Round 5: v8 (GEMM and SHA side by side) and where the ceiling is

v8 runs a persistent copy of the v6 GEMM (`gemm_v8`, a few blocks per SM) on one stream and the SHA pass on another,
with two row buffers so the SHA of row r can overlap the GEMM of row r+1 on the same SMs (`TURBO_V=8`, `TURBO_G8`).
It passes the self-test but is not faster (4090, chunk 32768):

| | M/s |
|---|---|
| v6 whole batch | 17.34 |
| v8, 1 GEMM block/SM | 12.45 (GEMM alone at 1/SM: 17.96) |
| v8, 2-3 GEMM blocks/SM | 16.96-17.04 |
| v6 with SplitMix A generation replaced by `seed ^ w` (timing only, wrong hashes) | 18.82 |

So the two passes do not overlap: both are limited by instruction issue, not by separate units, and the A generation
is only about 8% of the total. With the GEMM at ~23-27 M/s and SHA at ~50-55 M/s the exact pipeline sits near
1/(1/25 + 1/52) ~ 17-19 M/s on a 4090. A much better GEMM (3-stage pipeline, larger warp tiles, fewer address/ldmatrix
instructions) would be the only lever left, worth perhaps 10%; 20x stock (29 M/s) is beyond this card for exact ShbeebHash.
v6 stays the default. Pods now get the code with `runpodctl send`/`receive` instead of pasted base64.

## RTX 5090 (round 6, 2026-12-15)

Secure 5090 (EUR-NO-1), image runpod/pytorch:2.8.0-py3.11-cuda12.8.1 (sm_120 needs nvcc 12.8+; runpodctl not preinstalled there).

| test | result |
|---|---|
| prof chunk 64K: v6 gemm / sha | 36.1 / 57.9 M nonces/s |
| prof chunk 64K: v6 whole batch | 24.1 M guesses/s |
| --bench 30, default chunk 32K | 21.97 M guesses/s (575 W) |
| --bench 30, --chunk 65536 | **22.51 M guesses/s** |
| --bench 30, --chunk 131072 | 22.10 M |
| v8 g8=2 bench | 20.32 M |
| pool mining, --chunk 65536 | 21.3 M hashes/s, 3 shares accepted, block 7152 found |

GEMM scaled ~1.5x over the 4090, SHA only ~1.07x, so SHA is now the limit. Use `--chunk 65536` on a 5090.

## RTX 3060 (2026-12-15)

Ubuntu 24.04, driver 595, no CUDA toolkit: venv + torch cu128 + cupy-cuda12x, `cuda-nvcc-12-8` from NVIDIA's apt repo (pip's nvidia-cuda-nvcc-cu12 ships no nvcc). Stock needs shbeebhash.cl next to gpu_miner.py.

| test | result |
|---|---|
| stock gpu_miner.py --device cuda --bench 30 | 305,535 guesses/s (151 W) |
| turbo v6, default chunk 7168 | 2,776,482 (clean install, NVRTC, no CUDA toolkit: 2,776,561) |
| turbo v6, --chunk 32768 | **2,842,383** (170 W), **9.3x stock on the same card** |
| prof: v6 gemm / sha | 3.98 / 8.66 M nonces/s |
| pool, --chunk 32768 | ~2.6-2.7M hashes/s, 2 shares accepted, 0 rejected |

## Mac / Apple silicon (Metal), 2026-12-15

`shbeeb_turbo_metal.py` + `turbo.metal`: same plug-in design (stock pool/solo/bench code), Metal through PyObjC.
Apple GPUs have no int8 tensor cores, but every partial sum of ShbeebHash is an integer below 2^22, so half
inputs (exact for -64..63) with float32 accumulators on `simdgroup_matrix` are exact. Kernels: seeds, expand
(A as half), gemm (4 simdgroups x 16 rows x 64 columns, fragments loaded straight from device memory), finish
(nonce-interleaved low bytes, one thread per nonce).

Measured on a MacBook Air M4 (10-core GPU) **on battery with Low Power Mode on**, stock and turbo run back to
back (20 s each, twice):

| | guesses/s |
|---|---|
| stock `gpu_miner.py --device opencl` | 37,335 / 40,638 |
| turbo `shbeeb_turbo_metal.py --chunk 2048` | **61,444 / 55,443** (~1.5x) |

Pool mode ran at 53-56k hashes/s (no share in 2 minutes, as expected at this rate); `search()` was checked
against the reference with easy targets. What was tried on the M4: threadgroup-staged simdgroup GEMM
(0.5 TFLOPS), scalar 8x8-per-thread FMA GEMM (0.27), direct-load simdgroup tiles swept over shapes (best
16 x 64 per simdgroup: 3.0 TFLOPS in short bursts, ~0.9-1.1 sustained in Low Power Mode). Using the CPU's
matrix unit (Accelerate sgemm, ~49k nonces/s alone) at the same time as the GPU only added ~8k in Low Power
Mode, so it is not in the miner. Plugged in with Low Power Mode off it should be noticeably faster; not yet
measured.
