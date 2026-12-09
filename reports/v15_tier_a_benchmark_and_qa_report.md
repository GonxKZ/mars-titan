# MARS-TITAN V15 Tier A — Bare-Metal Performance, Precision & Static QA Report

- **Generated (UTC):** `2026-12-06T13:32:35.403378+00:00`
- **Git Branch / SHA:** `v15-tier-a-foundations` @ `5c5ce7305f5d`
- **Host / Architecture:** `gx10-f17a` (`aarch64`, `20` logical CPUs, `OMP_NUM_THREADS=4`, `CUDA_VISIBLE_DEVICES=""`)
- **Runtime Stack:** Python `3.12.3`, NumPy `2.5.3`, PyTorch `2.14.0+cu130` (strict IEEE FP32/FP64, TF32/autocast disabled)

---

## 1. Bare-Metal C++20 `libv15_world_sim_core.so` vs Python Exact Mirror (`0-Bit` Parity)

| `N` Assets | C++20 Median (ms) | C++20 `steps/sec` | C++20 `ns/asset-step` | Python Median (ms) | Python `ns/asset-step` | Speedup (C++20 / Py) | `0-Bit` SHA-256 Parity |
|---:|---:|---:|---:|---:|---:|---:|---|
| `64` | `0.0354` | `28,209.9` | `553.9` | `81.006` | `1,265,713.0` | **`2285.2x`** | `PASS` (`7a180911972570ba...`) |
| `512` | `0.2466` | `4,055.9` | `481.5` | `695.577` | `1,358,549.6` | **`2821.2x`** | `PASS` (`505850a24d7a734c...`) |
| `2,048` | `1.1963` | `835.9` | `584.1` | `3308.885` | `1,615,666.5` | **`2766.0x`** | `PASS` (`5b4617e43e95e1e8...`) |
| `10,370` | `7.3087` | `136.8` | `704.8` | `14033.855` | `1,353,312.9` | **`1920.1x`** | `PASS` (`d94782622f263c2a...`) |

- **Canonical 10-Step 3-Market L2-Book + Corp-Action Golden SHA-256 (C++20 == Python):** `08152b1b39337f940b8b9426778da1e31e140e376241565ee6d422eb0de2fd77` (`EXACT=True`)

---

## 2. Exhaustive `exp_neg_q32` 100,000-Point Stratified Sweep (`max_ulp <= 1`)

- **Points Evaluated:** `100,000` stratified across `[0, 33*ln(2)]` + overflow
- **Max ULP Error (IEEE FP64 + 60-digit `Decimal` confirmed):** **`1`** (`0-ULP`: `88,196`, `1-ULP`: `11,804`, `>1-ULP`: `0`, `Decimal-60` confirmed: `11,818`)
- **C++20 Bare-Metal Throughput:** **`16.78 Mops/sec`** (`59.61 ns/op`, `200x` sweep)
- **`ctypes` Bridge / Python Mirror Throughput:** `0.85` / `0.35 Mops/sec` (**`48.3x`** C++20 native speedup; 100,000/100,000 `0-bit` match)

| Vector | Input Hex | Expected Hex | C++20 Hex | Python Hex | Match |
|---|---|---|---|---|---|
| `0.25` | `0x40000000` | `0xc75f7cf6` | `0xc75f7cf6` | `0xc75f7cf6` | `EXACT` |
| `0.50` | `0x80000000` | `0x9b4597e4` | `0x9b4597e4` | `0x9b4597e4` | `EXACT` |
| `ln(2)` | `0xb17217f8` | `0x80000000` | `0x80000000` | `0x80000000` | `EXACT` |
| `1.00` | `0x100000000` | `0x5e2d58d9` | `0x5e2d58d9` | `0x5e2d58d9` | `EXACT` |
| `2.50` | `0x280000000` | `0x150385c1` | `0x150385c1` | `0x150385c1` | `EXACT` |
| `23.00` | `0x1700000000` | `0x0` | `0x0` | `0x0` | `EXACT` |

---

## 3. `CrossAssetAttention` Patched Tiled Path (`N = 10,370` OOM Elimination & `N <= 2048` Regression)

- **Legacy Dense `N=10,370` (`H=4`, logits + weights FP32):** `3,281.77 MiB` (`3.205 GiB`)
- **Patched Tiled `N=10,370` (`H=4, D=256`) Standalone Peak RSS (`VmHWM`):** **`670.34 MiB`** (`ru_maxrss=1494.73 MiB`, RSS delta=`48.20 MiB`, `tracemalloc` peak=`0.357 MiB`)
- **Patched Tiled `N=10,370` Median Latency:** **`9087.04 ms`** (OOM eliminated: `True`)
- **Partial-Tile `N=2,049` Max Abs Err vs Dense FP32 Reference:** `4.768e-07` (`<= 1e-5` PASS)
- **`N <= 2048` Regression (`N in {1, 17, 64, 512, 2048}`):** **`0.00e+00`** bit-exact (`all_bit_exact=True`)

---

## 4. Dual-Axis SSA (`T-SSA` & `CS-SSA`) Latency, Memory & FP64 Parity (`<= 1e-6`)

| Kernel | Shape | Mode | Median (ms) | `tracemalloc` (MiB) | `max_abs_err` vs FP64 | `W_out=0` / `enabled=False` |
|---|---|---|---:|---:|---:|---|
| `T-SSA` | `B=1, T=129, D=128` | `dense` | `3.60` | `0.009` | `4.990e-08` | `0.0e+00` / `0.0e+00` |
| `T-SSA` | `B=1, T=385, D=128` | `sparse` | `99.96` | `0.038` | `2.980e-08` | `0.0e+00` / `0.0e+00` |
| `T-SSA` | `B=1, T=2048, D=128` | `sparse` | `5617.27` | `0.107` | N/A (perf) | `0.0e+00` / `0.0e+00` |
| `CS-SSA` | `N=97, D=128` | `dense` | `107.44` | `0.018` | `2.973e-08` | `0.0e+00` / `0.0e+00` |
| `CS-SSA` | `N=513, D=128` | `sparse` | `262.78` | `0.035` | `2.997e-08` | `0.0e+00` / `0.0e+00` |
| `CS-SSA` (Peak Isolated) | `N=10,370, D=256, H=4` | `sparse` | **`4583.86`** | `0.537` (Standalone `VmHWM=1149.20 MiB`) | `OOM-free` | `PASS` |

---

## 5. `CausalDerivedIndices` (Real Read-Only Slice), `StatCertificationEngineV15` & `Fredholm` KKT

- **Real Read-Only US Panel Slice (`256 sessions x 512 assets` = `131,072` asset-sessions, strictly `< 2024-01-01`):** **`2107.77 ms`** (**`62,185` asset-sessions/sec**, `tracemalloc` peak=`153.55 MiB`, LOO self-leakage=`0.0e+00`)
- **Zero-`arch` Proof (`StatCertificationEngineV15`):** `'arch' not in sys.modules == True`

| Engine / Estimator | Workload | Median (ms) | Key Output / Invariant |
|---|---|---:|---|
| `Lo-2002` Sharpe | `T=1000, q=252` | `297.348` | `SR_lo=1.335`, `eta=35.07` |
| `DSR-EO` (Exact Atom) | `M=100` trials + atom | `0.241` | `DSR=1.9136e-05`, `p=1.0000` |
| `Hansen SPA` | `T=1000, K=16, B=1000` | `154.89` | `p_l/p_c/p_u=0.0010/0.0010/0.0010` |
| `White RC` | `T=1000, K=16, B=1000` | `107.19` | `p=0.0010` |
| `Romano-Wolf StepM` | `T=1000, K=16, B=1000` | `161.54` | `rejected=1` |
| `WWZ26` E-Backtest | `T=1000, p_tail=0.05` | `124.760` | `max_wealth=1.8301`, `rejected=False` |
| `FZ0` Joint `(VaR, ES)` | `T=1000, L_min=-10` | `1.690` | `c0=11.0`, `min_ES_shift=11.028 >= 1.0` |
| `RCPS` / `LTT` | `600` obs, `17` grid | `59.888` / `80.563` | Embargoed block Empirical-Bernstein |
| `Fredholm` Joint KKT | `H=3, N=12, M=40` | `256.06` | `max_kkt_res=3.83e-14 <= 1e-12` |

---

## 6. `intraday_1m_rescue`, `MultiScaleContextRouter` (12 Horizons) & `ZeroNoisePurifier`

- **`intraday_1m_rescue` Causal FP64 Extractor (`25 x 390` = `9,750` 1m bars, `36` features/bar):** **`1,627.9` `1m` bars/sec** (`5989.18 ms`, causal prefix afternoon-mutation drift=`0.0e+00`)
- **`Hawkes` `O(T)` Intensity (`10,000` events):** `4562.32 ms` (**`2,192` events/sec**)
- **`MultiScaleContextRouter` (`12` horizons x `36` channels):** `270.317 ms`
- **`ZeroNoisePurifier`:** `RMT MP (500x64)` = `142.66 ms` (`tr_err=0.0e+00`), `FFD (2,000)` = `1.231 ms`, `Causal Hampel (2,000x16)` = `1910.06 ms`

---

## 7. Static Zero-Stub, Zero-`arch`, `#1934` Precision & Transversal E2E QA Summary

- **Tier A Static Audit (excluding `tier_b/`):** `37` Python files + `3` C++20 files (`83,146` lines scanned) -> **`0` stub/marker violations**, **`0` `arch` import violations**, **`0` `#1934` low-precision violations** (`PASSED=True`)
- **`intraday_1m_rescue` Full-Disk Rescue Manifest:** `3,932,326,404` raw `1m` bars across `55` archives (`bar_conservation_exact=True`, `19` non-master SHA-256 artifacts) rescued in `2612.4s` (`140,072,749` B / `133.584 MiB`)
- **Transversal E2E Suite (`tests/v15/test_transversal_e2e_invariants.py`):** `14 passed in 15.72s`
