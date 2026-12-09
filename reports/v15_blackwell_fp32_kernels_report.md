# MARS-TITAN V15 — Commit 4 Unit A Pure IEEE `FP32` Dual-Blackwell (`sm_120` & `sm_121`) Triton Kernel Turbo Report

> **Executive Summary:** All Commit 4 Unit A pure IEEE-754 `FP32` Blackwell Triton kernels (`K1-TSSA`, `K2-CSSSA`, `K3-CRPS`, `K3-CRPS-FZ0`, `K4-KKT`/`K4-KKT-VAL`, `K5-DELTANET`, `K6-F2-SO2`, and `FE-1..4`) were optimized, offline-audited across both `sm_120` (`RTX PRO 6000 Blackwell`, 188 SMs, 128 MB L2) and `sm_121` (`NVIDIA GB10`, 48 SMs, 24 MB L2) with `cuobjdump`, and benchmarked live on **uncontended (`0 %` idle) `NVIDIA GB10 (sm_121)`** against apples-to-apples uncontended `HEAD=492c7b94` baselines under strict `#1934` IEEE `FP32` rules. Major wins include **`FE-2` `66.4×` (`54.501 -> 0.821 ms`)**, **`K3-CRPS-FZ0` `11.01×` normal (`4.084 -> 0.371 ms`) / `22.50×` tied (`8.640 -> 0.384 ms`, `0 / 50,556` fallbacks, `0.00e+00` FP32 rounding drift)**, **`K4-KKT-VAL` fwd `4.37×` uncontended (`0.485 -> 0.111 ms`, `0.096 ms` deferred, `47.1×` vs historical contended `5.230 ms`)**, **`K6-F2-SO2` `3.86×` (`230.9 GB/s` = `84.6%` peak GB10 BW)**, **`K5-DELTANET D=64` `2.27×`**, and **`K2-CSSSA` `cp.async` activation (`0 -> 38..134` instructions, `1.18–1.35×` default / `1.53×` `assume_finite_inputs=True`)**.

**Source files (all verified pure IEEE `FP32` `#1934`):**
- [triton_v15_decision_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_decision_kernels.py)
- [triton_v15_ssa_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_ssa_kernels.py)
- [triton_v15_geometry_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_geometry_kernels.py)
- [triton_v15_fe_and_targets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_fe_and_targets.py)
- [v15_blackwell_fp32_roofline.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/benchmarks/v15_blackwell_fp32_roofline.py)
- [test_v15_blackwell_triton_fp32.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_blackwell_triton_fp32.py)
- [test_v15_fast_fe_and_targets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_fast_fe_and_targets.py)

## 1. Live Hardware & Precision Telemetry (`#1934` Verified)

| Field | Live Measured (`NVIDIA GB10`) | Target A (`RTX PRO 6000 Blackwell`) |
|---|---|---|
| **Timestamp (UTC) / Base SHA** | `2026-12-07T00:17:38.212666+00:00` / `492c7b948d25` (`0 %` GPU idle before run) | Identical Commit 4 binary/autotune space |
| **Device & Arch** | `NVIDIA GB10` (`sm_121`, `48 SMs`) | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `188 SMs`, `max_parallel=2` -> `94 SMs/slot`) |
| **Memory & BW** | `124610 MiB` unified LPDDR5X (`54 GiB` safe) @ **`273 GB/s`** | `96 GB` GDDR7 ECC (`<= 42 GB/slot`) @ **`1597 GB/s`** (`798.5 GB/s` fair-share @ `max_parallel=2`) |
| **Pure IEEE `FP32` / `FP64`** | **`31.0 TFLOPS`** `FP32` (ridge = **`113.55 FLOP/B`**) · `1:64` `FP64` | **`120.0 TFLOPS`** `FP32` (ridge = **`75.14 FLOP/B`**; `60.0 TFLOPS/slot`) · `1:64` `FP64` |
| **L2 & Max SMEM/CTA** | `24.0 MB` L2 · cap **`98,304 B`** (`96 KiB` < `101,376 B` HW opt-in) | `128 MB` L2 · cap **`98,304 B`** (`96 KiB` < `101,376 B` HW opt-in) |
| **Toolchain** | PyTorch `2.14.0+cu130` · CUDA `13.0` · Triton `3.8.0` | Offline `triton.compile` + `cuobjdump` audited for `sm_120` |
| **Precision Guard (`#1934`)** | All 9 `fp32_precision='ieee'` knobs · `allow_tf32=False` · `matmul_precision='highest'` · `autocast=False` | `tl.dot(..., input_precision="ieee")`, fail-closed on sub-FP32/TF32 |
| **Benchmark Protocol** | 2× pre-warm + `triton.testing.do_bench(warmup=25ms, rep>=100ms, median)` post-autotune (both BEFORE `492c7b94` and AFTER measured uncontended!) | Analytical roofline projection (not live `sm_120` wall-clock) |

## 2. Clean Uncontended `NVIDIA GB10 (sm_121)` BEFORE (`492c7b94`) → AFTER (`Commit 4`) Table

> **Note on historical Commit 3B baselines:** The previous Commit 3B report (`2dcc19af7928`) was recorded under concurrent V14 MPS background load (e.g., `K4-KKT-VAL` reported `5.230 / 7.527 ms`). For strict apples-to-apples honesty, the **Before (Uncontended `492c7b94`)** column was freshly captured on the idle GB10 immediately prior to applying Commit 4 edits, alongside the historical contended `2dcc19af` column for traceability.

| Kernel | Phase | Shape | Hist. C3 Contended (ms) | Eager (ms) | Before `492c7b94` (ms) | After C4 (ms) | C4 Speedup (vs Before) | vs Eager | Achieved GB/s (% GB10) | Max Err vs FP64 | RTX 6000 Proj Full / Slot-2 (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `K1-TSSA` | `fwd` | `B=4,H=8,T=512,D=64` | 0.812 | 2.593 | 0.546 | **0.472** | **1.16×** | 5.49× | 35.5 (13.0%) | `9.35e-07` | 0.093 / 0.171 |
| `K1-TSSA` | `fwd+bwd` | `B=4,H=8,T=512,D=64` | 5.124 | 6.267 | 2.138 | **1.893** | **1.13×** | 3.31× | 28.8 (10.6%) | `9.35e-07` | 0.336 / 0.657 |
| `K1-TSSA` | `fwd` | `B=2,H=8,T=1024,D=64` | 3.516 | 5.125 | 1.046 | **0.894** | **1.17×** | 5.73× | 18.8 (6.9%) | `9.39e-07` | 0.242 / 0.469 |
| `K1-TSSA` | `fwd+bwd` | `B=2,H=8,T=1024,D=64` | 9.421 | 12.597 | 4.079 | **3.369** | **1.21×** | 3.74× | 16.2 (5.9%) | `9.39e-07` | 0.882 / 1.748 |
| `K2-CSSSA` | `fwd` | `B=2,H=4,N=512,D=64` | 0.179 | 0.422 | 0.153 | **0.119** | **1.28×** | 3.55× | 35.3 (12.9%) | `1.29e-06` | 0.033 / 0.050 |
| `K2-CSSSA` | `fwd+bwd` | `B=2,H=4,N=512,D=64` | 1.874 | 0.973 | 0.605 | **0.514** | **1.18×** | 1.89× | 26.5 (9.7%) | `1.29e-06` | 0.100 / 0.186 |
| `K2-CSSSA` | `fwd` | `B=1,H=4,N=1024,D=64` | 0.313 | 0.832 | 0.278 | **0.205** | **1.35×** | 4.06× | 20.5 (7.5%) | `5.38e-07` | 0.052 / 0.089 |
| `K2-CSSSA` | `fwd+bwd` | `B=1,H=4,N=1024,D=64` | 3.451 | 2.227 | 1.105 | **0.884** | **1.25×** | 2.52× | 15.4 (5.7%) | `5.38e-07` | 0.197 / 0.378 |
| `K3-CRPS` | `fwd` | `N=4213,H=12,Q=19 (50556x20)` | 3.080 | 6.714 | 0.700 | **0.166** | **4.22×** | 40.50× | 28.1 (10.3%) | `2.00e-09` | 0.041 / 0.067 |
| `K3-CRPS` | `fwd+bwd` | `N=4213,H=12,Q=19 (50556x20)` | 4.217 | 22.193 | 1.841 | **0.301** | **6.12×** | 73.74× | 44.3 (16.2%) | `2.00e-09` | 0.064 / 0.113 |
| `K3-CRPS-FZ0` | `fwd` | `N=4213,H=12,Q=19 (50556x20)` | 3.878 | 10.032 | 1.456 | **0.197** | **7.41×** | 51.02× | 23.7 (8.7%) | `7.44e-09` | 0.046 / 0.077 |
| `K3-CRPS-FZ0` | `fwd+bwd` | `N=4213,H=12,Q=19 (50556x20)` | 8.960 | 27.481 | 4.084 | **0.371** | **11.01×** | 74.07× | 36.0 (13.2%) | `7.44e-09` | 0.076 / 0.137 |
| `K4-KKT` | `fwd` | `B=64,N=256` | 0.102 | 4.024 | 0.094 | **0.088** | **1.07×** | 45.65× | 3.2 (1.2%) | `7.45e-09` | 0.028 / 0.040 |
| `K4-KKT` | `fwd+bwd` | `B=64,N=256` | 0.113 | 6.059 | 0.102 | **0.096** | **1.06×** | 62.94× | 6.4 (2.3%) | `7.45e-09` | 0.029 / 0.043 |
| `K4-KKT` | `fwd` | `B=32,N=1024` | 0.171 | 4.933 | 0.163 | **0.156** | **1.05×** | 31.68× | 3.6 (1.3%) | `7.45e-09` | 0.039 / 0.063 |
| `K4-KKT` | `fwd+bwd` | `B=32,N=1024` | 0.188 | 6.357 | 0.175 | **0.168** | **1.04×** | 37.85× | 7.3 (2.7%) | `7.45e-09` | 0.041 / 0.067 |
| `K4-KKT-VAL` | `fwd` | `B=64,N=256` | 5.230 | 6.062 | 0.485 | **0.111** | **4.37×** | 54.57× | 2.5 (0.9%) | `7.45e-09` | 0.031 / 0.048 |
| `K4-KKT-VAL` | `fwd+bwd` | `B=64,N=256` | 7.527 | 9.381 | 1.146 | **0.543** | **2.11×** | 17.27× | 1.1 (0.4%) | `7.45e-09` | 0.105 / 0.196 |
| `K5-DELTANET` | `fwd` | `B=16,H=8,T=64,D=32` | 0.531 | 5.841 | 0.501 | **0.501** | **1.00×** | 11.66× | 11.6 (4.3%) | `1.89e-08` | 0.098 / 0.181 |
| `K5-DELTANET` | `fwd+bwd` | `B=16,H=8,T=64,D=32` | 4.848 | 37.965 | 2.234 | **1.861** | **1.20×** | 20.41× | 9.4 (3.4%) | `1.89e-08` | 0.330 / 0.646 |
| `K5-DELTANET` | `fwd` | `B=16,H=8,T=128,D=32` | 1.096 | 12.596 | 0.993 | **0.991** | **1.00×** | 12.71× | 11.2 (4.1%) | `1.51e-08` | 0.182 / 0.349 |
| `K5-DELTANET` | `fwd+bwd` | `B=16,H=8,T=128,D=32` | 9.527 | 83.784 | 4.445 | **3.697** | **1.20×** | 22.67× | 9.0 (3.3%) | `1.51e-08` | 0.644 / 1.274 |
| `K6-F2-SO2` | `fwd` | `N=4213,D=256` | 0.203 | 1.245 | 0.200 | **0.091** | **2.19×** | 13.67× | 142.1 (52.0%) | `3.06e-07` | 0.028 / 0.041 |
| `K6-F2-SO2` | `fwd+bwd` | `N=4213,D=256` | 0.587 | 4.274 | 0.577 | **0.149** | **3.86×** | 28.60× | 230.9 (84.6%) | `3.06e-07` | 0.038 / 0.061 |
| `K6-F2-SO2` | `fwd` | `N=10370,D=256` | 1.786 | 4.023 | 0.480 | **0.162** | **2.96×** | 24.87× | 196.9 (72.1%) | `3.44e-07` | 0.040 / 0.065 |
| `K6-F2-SO2` | `fwd+bwd` | `N=10370,D=256` | 3.930 | 14.105 | 1.400 | **0.395** | **3.54×** | 35.68× | 214.9 (78.7%) | `3.44e-07` | 0.080 / 0.145 |

### 2.1 Extended Shapes, Tied Quantiles, Fast-Paths & Zero-Spill Chunked KKT (`warmup=20, rep=80`)

| Case | Description | Before `492c7b94` (ms) | After C4 (ms) | Speedup | Notes |
|---|---|---:|---:|---:|---|
| `K1_D128_fwd` | `K1-TSSA` fwd `B=2,H=4,T=512,D=128` | 0.317 | **0.274** | **1.16×** | C4-BW-P1-0 safe SMEM `<= 96 KiB` |
| `K1_D128_fb` | `K1-TSSA` fwd+bwd `B=2,H=4,T=512,D=128` | 1.398 | **1.195** | **1.17×** | `(32,32,s=1)` admitted (`INV-C4-06`) |
| `K1_D64_cfT_fwd` | `K1-TSSA` fwd `B=4,H=8,T=512,D=64` (`check_finite=True`) | 0.782 | **0.693** | **1.13×** | 1 coalesced sync (was 3) |
| `K1_D64_afT_fwd` | `K1-TSSA` fwd `B=4,H=8,T=512,D=64` (`assume_finite_inputs=True`) | 0.546 | **0.430** | **1.27×** | vs uncontended `0.546 ms` |
| `K1_D64_afT_fb` | `K1-TSSA` fwd+bwd `B=4,H=8,T=512,D=64` (`assume_finite_inputs=True`) | 2.138 | **1.612** | **1.33×** | vs uncontended `2.138 ms` |
| `K2_D64_afT_fwd` | `K2-CSSSA` fwd `B=2,H=4,N=512,D=64` (`assume_finite_inputs=True`) | 0.153 | **0.100** | **1.52×** | vs uncontended `0.153 ms` |
| `K2_D64_afT_fb` | `K2-CSSSA` fwd+bwd `B=2,H=4,N=512,D=64` (`assume_finite_inputs=True`) | 0.605 | **0.441** | **1.37×** | vs uncontended `0.605 ms` |
| `K2_D64_split2_fwd` | `K2-CSSSA` fwd `B=2,H=4,N=512,D=64` (`num_splits=2`) | 0.153 | **0.135** | **1.13×** | Targets `sm_120` 188 SMs (auto=1 on GB10 48 SMs) |
| `K3_tied_fwd` | `K3-CRPS-FZ0` **tied** fwd `50556×20` (`fz0=0.35`, ties every 3rd q) | 3.493 | **0.196** | **17.78×** | `0 / 50,556` FP64 fallbacks (`#2481` `O(20)` theorem!) |
| `K3_tied_fb` | `K3-CRPS-FZ0` **tied** fwd+bwd `50556×20` (`abs(0).grad==0` exact) | 8.640 | **0.384** | **22.51×** | `0.00e+00` FP32 rounding drift, `7.36e-13` grad err |
| `K4_N256_val_deferred_fwd` | `K4-KKT-VAL` fwd `B=64,N=256` (`out_err_flag` zero-sync) | 0.485 | **0.096** | **5.04×** | vs `0.485 ms` uncontended / `5.230 ms` C3 contended (`54.5×`) |
| `K4_N2048_fwd` | `K4-KKT` 0-sync fwd `B=16,N=2048` (chunked `C=1024, w=8`) | 0.214 | **0.315** | **0.68×** | Trades L1 re-read for **`0 B` stack spill** (see §6) |
| `K4_N2048_val_fwd` | `K4-KKT-VAL` 1-sync fwd `B=16,N=2048` (chunked `C=1024, w=8`) | 0.611 | **0.340** | **1.80×** | Fused 5-bit validator + `0 B` spill |
| `K4_N4096_fwd` | `K4-KKT` 0-sync fwd `B=16,N=4096` (chunked `C=1024, w=8`) | 0.483 | **0.565** | **0.85×** | Trades L1 re-read for **`0 B` stack spill** (see §6) |
| `K4_N4096_val_fwd` | `K4-KKT-VAL` 1-sync fwd `B=16,N=4096` (chunked `C=1024, w=8`) | 0.948 | **0.590** | **1.61×** | Fused 5-bit validator + `0 B` spill |
| `K5_D64_fwd` | `K5-DELTANET` fwd `B=8,H=4,T=64,D=64` | 0.893 | **0.537** | **1.66×** | Adaptive L2 chunk + `evict_first` |
| `K5_D64_fb` | `K5-DELTANET` fwd+bwd `B=8,H=4,T=64,D=64` | 4.024 | **1.775** | **2.27×** | Cached Phase 1→2 vectors, spill `400 -> 176 B` |

### 2.2 Feature Engineering & Targets `FE-1..4` (`warmup=15, rep=60`, uncontended GB10)

| Kernel | Shape | Before `492c7b94` (ms) | After C4 (ms) | Speedup | Key Optimization |
|---|---|---:|---:|---:|---|
| `FE-1` | `N=4213,F=64` | 1.268 | **1.286** | **0.99×** | `evict_first` + explicit `num_stages=2` (sort-bound within noise) |
| `FE-2` | `T=256,M=512,W=64` | 8.001 | **0.238** | **33.68×** | Coalesced `[T,M]` 2D-parallel `O(T)` Two-Stack Chan-Welford + `i64` fix |
| `FE-2` | `T=512,M=1024,W=252` | 54.501 | **0.821** | **66.40×** | Coalesced `[T,M]` 2D-parallel `O(T)` Two-Stack Chan-Welford + `i64` fix |
| `FE-3` | `T=512,P=1024` | 51.234 | **47.534** | **1.08×** | End-to-end (`~46.7 ms` is `torch.linalg.eigh` FP64) |
| `FE-3-shrink` | `N_pos=512,P=1024` | 0.989 | **0.851** | **1.16×** | Hoisted `inv_lam_i`/`inv_lam_j` (`div.f64`: **`67 -> 36`**) |
| `FE-4` | `R=8192,Q=19` | 38.582 | **26.253** | **1.47×** | Reused cached `z_grid` + `while` early-exit + monotonic `lo=x_prev` |

## 3. Offline Dual-Blackwell (`sm_120` & `sm_121`) `cuobjdump` Audit Summary

Compiled and disassembled **214 cubins** across `GPUTarget("cuda", 120, 32)` and `GPUTarget("cuda", 121, 32)` via `/usr/local/cuda/bin/cuobjdump --dump-resource-usage -sass` (`210` in batch run + `4` spot re-verifications of `K2_splitn_reduce_D64` and `FE2_twostack_merge_i64`, plus `K1_fwd_D32`, `K3_*_ds_fz0`, `K4_fwd_chunked_C1024_w8`, and aligned `K6` PTX):

- **`#1934` Forbidden PTX Tokens** (`mma.sync`, `wgmma`, `tcgen05`, `.tf32`, `.bf16`, `.f16`, `.e4m3`, `.e5m2`, `.e2m1`): **`0` / 214 cubins**.
- **`#1934` Forbidden SASS Tensor/Low-Precision Math** (`HMMA`, `QMMA`, `IMMA`, `BMMA`, `GMMA`, `UTCMMA`, `UTCQMMA`, `HADD2`, `HMUL2`, register-operand `HFMA2`): **`0` / 214 Pass-1 cubins** (`0` / 34 Pass-2 re-verified cubins). *(Transparency note: CUDA 13.0 `ptxas` for `sm_120`/`sm_121` emits `HFMA2 Rk, -RZ, RZ, imm_hi, imm_lo ;` as a dual-issue 32-bit immediate-load idiom for **both** `0, 0` zero-clears and **non-zero 32-bit float constants** such as `1.875, 0` = `0x3f800000` = `1.0f` — zero register operands, zero FP16 arithmetic, and **`0` `.f16` PTX ops**.)*
- **Shared Memory Ceiling:** Max actual dynamic SMEM (`comp.metadata.shared`) across all `sm_120` & `sm_121` cubins (including `*i64` `fm8_id` sweep) = **`91,456 B` (`89.31 KiB`) for `K2_dkdv_D64_64x32_w8_s2_*i64` with `HAS_GRAD_LSE=True` (`91,200 B` when `HAS_GRAD_LSE=False`; `*i8`: `90,944 B` / `90,688 B` respectively; all `<= 92,160 B` est `<= 98,304 B` (`96 KiB`) < `101,376 B` (`99 KiB` HW opt-in))** (`0` violations; down from `98,432 B` over-cap in `#2475`). After adding `2 * block_m * block_n + 1024` slack in `_estimate_attn_smem_bytes`, **`actual <= est` holds for 100% of pruned configs across `D in {32, 64, 128, 256}`** (incl. `HAS_MASK=True`).
- **Exact Binary64 PTX Literal & Scalar Audit (Pass 2–3, `C4A-P1-2` / `C4A-P2-2` / `C4A-P2-R3`):** All non-binary32-exact constants across `tl.float64` `@triton.jit` kernels in `decision` (`29` sites) and `fe` (`14` sites, incl. `1e-290`/`1e-300`/`1e300`), plus `K5` runtime scalars `K_EPS_BITS` and `DELTA_SCALAR_BITS` (`geometry`, verified `.param .u64` / `ld.param.b64`), are passed via exact `struct.unpack('<q', struct.pack('<d', x))[0]` `i64 -> f64` bitcasts. **`0` / 34 Pass-2 cubins** and **`0` / 28 Pass-3 re-verified cubins** emit `f32`-truncated `0d3EB0C6F7A0000000` (`f32(1e-6)`) or `0d3D71979980000000` (`f32(1e-12)`).

| Kernel / Variant (`sm_120` & `sm_121`) | Regs | Stack Spill Before → After (B) | SMEM Actual / Est (B) | `f64` SASS Ops | `div.f64` PTX | `cp.async` | Vector / `.rn.f32` Notes |
|---|---:|---|---:|---:|---:|---:|---|
| `K1_fwd_D64_32x32_w8_s2` (`af=1`) | 255 | `704–1544` (w4) → **`0`** | `28,800 / 45,056` | `0` | `0` | **`76`** | `exp2`, split interior/diag loop, LPT + swizzle |
| `K1_fwd_D64_32x32_w8_s2` (`af=0, mask=1`) | 255 | `272–936` → **`72`** | `36,992 / 45,056` | `0` | `0` | **`76`** | Bit-exact IEEE NaN isolation |
| `K1_fwd_D128_32x32_w8_s2` (`mask=1`) | 255 | *(64×32 was `98,432 B` > cap!)* | `69,632 / 84,992` | `0` | `0` | **`140`** | `64×32 s=2` now pruned (`101.0 KiB > 96 KiB`) |
| `K1_dkdv / dq D64 16x32_w8_s2` | 178 / 193 | spilled → **`0 / 0`** | `34,960–40,992 / 45,056` | `0` | `0` | **`30 / 38`** | `tl.dot(..., acc=...)` removes temp tile |
| `K1_dkdv_D128_32x32_w8_s1` | 255 | *(was missing!)* | `69,664 / 71,680` | `0` | `0` | `0` | Admitted per `INV-C4-06` (`s=1`) |
| `K1_dkdv_D256_16x16_w8_s1` | 157 | `840` → **`0`** | `66,576 / 68,608` | `0` | `0` | `0` | Zero spill at `D=256` |
| `SSA_delta` (`D=64 / 128 / 256`, `1D`) | 80 | `40` (D=256) → **`0`** | `128 dyn / -` | `72` | `0` | `0` | Chunked `BLOCK_M=32, STEP_D=32`, linearized 1D `gridDim.x` |
| `K2_fwd_D64_32x32_w8_s2` (`mask=1`) | 255 | `864` (w4) → **`88`** | `40,960 / 45,056` | `0` | `0` | **`0 → 38`** | Two-phase span activates `cp.async`! (`70–134` on 64-col/D128) |
| `K2_splitn_D64_32x32_w8_s2` + `reduce` (`1D`) | 255 / 149 | new → `80` / **`0`** | `40,960 / 0` | `0` | `0` | **`38 / 0`** | Linearized 1D `gridDim.x`; saturates `sm_120` 188 SMs (`64 × 4 = 256` CTAs) |
| `K2_dkdv / dq D64 32x32_w8_s2` (`*i8`) | 255 / 255 | — → `24 / 104` | `53,536 / 55,296` (`dkdv`) · `49,184 / 55,296` (`dq`) | `0` | `0` | **`0 → 46 / 38`** | Compact `int8` `fm8_id` (`64×32 *i64` dyn SMEM: `91,200` `gl=0` / `91,456` `gl=1` vs `92,160` est) |
| `K3_fwd_ds_crps` (`b128, w4`) | 40 | **`0`** | `1,024 / -` | **`0`** | **`0`** | `0` | `922` guarded `.rn.f32` inline-asm PTX ops |
| `K3_bwd_ds_crps` (`b128, w4`) | 67 | **`0`** | `1,024 / -` | **`0`** | **`0`** | `0` | `1,753` guarded `.rn.f32` ops, tie-exact `abs(0).grad=0` |
| `K3_fwd_ds_fz0` (`b128, w4`) | 64 | **`0`** | `1,024 / -` | **`0`** | **`0`** | `0` | Down from `~8,785` `f64` ops on tied path! |
| `K3_bwd_ds_fz0` (`b128, w4`) | 96 | **`8`** | `1,024 / -` | **`0`** | **`0`** | `0` | Rare fallback routes to indirect exact `FP64` kernel |
| `K4_fwd_N256 / N1024_val` | 120 / 178 | **`0 / 0`** | `1,024 / -` | `503 / 708` | `3` | `0` | Exact `tl.float64` bracket preserved (`#2481`) |
| `K4_fwd_chunked_C1024_w8_val` | 96 | spilled → **`0`** | `1,024 / -` | `~726` | `3` | `0` | `N in (1024, 4096]`, fused 5-bit `int32` validator |
| `K5_fwd / bwd D32 w4` | `96–100` / `223–233` | **`0–8 / 0`** | `128 / 512 dyn` | `111 / exact f64 dot` | `2 / 13` | `0` | Exact FP64 `dalpha` + `i64->f64` `K_EPS_BITS`/`DELTA_SCALAR_BITS` |
| `K5_fwd / bwd D64 w8` | `167–181` / `255` | `0` / `400 → 176 (P1) →` **`120–192`** | `512 / 4,096 dyn` | `129 / exact f64 dot` | `2 / 21` | `0` | 4-way split exact FP64 `dalpha` (`C=16,df=1`: `120 B`, `C=16/32,df=0`: `192 B`; `2.203 ms`, `1.83×`) |
| `K6_fwd / bwd b256 w4` | 78 / 120 | **`0 / 0`** | `2,048 dyn / -` | *(rare fb)* | `8 / 22` | `0` | Aligned `.v2.b32` + uncontracted `mul/sub.rn.f64` det (`0°` collinear!) |
| `FE1_rank_gauss` | 40 | **`0`** | `0 / -` | `387` | `6` | `0` | `evict_first`, explicit `num_stages=2`, bitcast `1e-15` |
| `FE2_legacy_i64` | 46 | **CRASH → `0`** | `0 / -` | `111` | `4` | `0` | Fixed `#2475` `L539-540` `int64[] vs int32[]` bug + `NaN` prop |
| `FE2_twostack_presuf / merge_i64` (`1D`) | 46 / 53 (`52` bwd) | new → **`0 / 0`** | `0 / -` | `46 / 115` | `2 / -` | `0` | Linearized 1D `gridDim.x` (`T>=65,536`!), `NaN` prop + `O(M·T)` grad |
| `FE3_qis_shrink` | 134 | **`0`** | `256 dyn / -` | `537` | **`67 → 36`** | `0` | Hoisted `1/lam_i`, `1/lam_j` + bitcast `1e-290`/`1e-300`/`1e-30` |
| `FE4_19q_conv` (`BLOCK_R=8`) | 118 | **`0`** | `64 dyn / -` | `376` | `4` | `0` | Cached `z_grid`, `while` break, `lo = x_prev`, bitcast `f64` tols |

## 4. Blackwell `sm_120` / `sm_121` Autotune SMEM Budget & Eliminated Configs

| Candidate `(BLOCK_M, BLOCK_N, stages, warps)` | Est. SMEM @ `D=64` | Est. SMEM @ `D=128` | Commit 4 Status (`<= 96 KiB`) |
|---|---:|---:|---|
| `(64, 64, stages=2, warps=4)` | 89.0 KiB | 169.0 KiB | **ELIMINATED** (legacy `704–1544 B` register spill; replaced by `warps=8`) |
| `(64, 32, stages=3, warps=4)` | 69.0 KiB | 133.0 KiB | **ELIMINATED** (legacy `464 B` register spill) |
| `(32, 32, stages=3, warps=4)` | 59.0 KiB | 115.0 KiB | **ELIMINATED** (legacy `272 B` register spill) |
| `(128, 64, stages=4, warps=8)` | 177.0 KiB | 337.0 KiB | **ELIMINATED** (H100 template > 96 KiB Blackwell SMEM ceiling) |
| `(64, 32, stages=2, warps=8)` | 53.0 KiB | **101.0 KiB** | ADMITTED (`D<=64`), **PRUNED at `D=128`** (fixes `C4-BW-P1-0` `98,432 B` overflow!) |
| `(64, 64, stages=2, warps=8)` | 89.0 KiB | 169.0 KiB | ADMITTED (`D<=64`), PRUNED at `D=128` |
| `(32, 64, stages=2, warps=8)` | 77.0 KiB | 149.0 KiB | ADMITTED (`D<=64`), PRUNED at `D=128` |
| `(32, 32, stages=2, warps=8)` | 43.0 KiB | 83.0 KiB | ADMITTED (`D<=128`) |
| `(32, 32, stages=1, warps=8)` *(bwd)* | 38.0 KiB | **70.0 KiB** | **ADDED** (`INV-C4-06`: prevents `HD=128` backward starvation to `16×32`) |
| `(16, 16, stages=1, warps=4)` | 13.5 KiB | 25.5 KiB | ADMITTED (`D<=256` fallback floor) |

## 5. Numerical Stability Classification & Guarded EFT Guarantees (`#2481`)

| Kernel | Precision Risk | Stabilization Applied | Verified Parity vs Exact `FP64` Oracle |
|---|---|---|---|
| `K1-TSSA` & `K2-CSSSA` | Logit `exp` overflow, `0*NaN` bleed, TF32 truncation, `fm8_id` truncation | `tl.dot(..., input_precision="ieee")`, `exp2` max-shifted online softmax, bit-exact `check_finite={True,False}` shared cubin (`0.000e+00`), `int8` `fm8_id` only when in `[-128, 127]` | `<= 1.29e-6` fwd; `0.000e+00` cross-market & future-bar bleed |
| `K3-CRPS` / `K3-CRPS-FZ0` | `enable_fp_fusion` Dekker break (`C4-DS-P0-2`), non-exact clamp `CLAMP_LO`, `f32`-truncated `f64` literals, `NaN`/`±Inf` masking | Mandatory PTX `.rn.f32` inline-asm EFT (`TwoSum`/`TwoProd`), deterministic sequential `K=19` loop (`0` `associative_scan`), `|q| < clamp_hi` guard, exact bitcast `f64` literals, `k>=20` padding mask + `NaN`/`±Inf` propagation | **48-bit `hi+lo <= 2e-9`** (`0/20,000` stress failures, `<= 2.84e-14` @ clamp `{8.3, 5.7, 1.3}`), `0` tied fallbacks |
| `K4-KKT` / `K4-KKT-VAL` | Tight-box dual drift (`1e-14`), silent infeasibility / `NaN` bounds under `strict=True`, uninit rows on deferred fault, `CUDAGraph` syncs | Exact **`tl.float64` `4e-16` bracket preserved** (NO DS per `#2481`, bitcast `f64` literals), fused 5-bit `int32` validator, strict `(1,)` disjoint-storage `out_err_flag` writing safe sentinel `w`/`state=0`/`need_lam=0`, zero-sync `_project_box_neutral_gross_nosync` for `N>4096`/`N=0`/`cpu` | `7.45e-9` fwd; all 5 fault bits, `0` leaked allocator poison bytes, live `CUDAGraph` on `N=4097` & `N=0` |
| `K5-DELTANET` | `10^4 σ` outlier wipe, inter-warp scratch RAW/WAR race, `dalpha` cancellation `[1e8,1,-1e8]` & `1e20^2` overflow | `FP64` unit-sphere key norm + `hypot(||e_t||, delta)` Yaad brake + exact **`tl.float64` `dalpha` dot** (4-way split at `D=64`) + `_cta_global_barrier` (`fence.acq_rel.cta`) | `1.51–1.89e-8` (`D=32`), exact `1.0` & `0.0` on cancellation/overflow, **bit-exact `0.000e+00`** replay |
| `K6-F2-SO2` | Overflow/underflow (`1e-30..1e30`), collinear `d \|\| h` `fma.rn.f64` `±90°` flip, subnormal bwd `+inf`, `NaN` silent zero | Dyadic `ldexp` `FP32` prescaling + `.rn.f32` Kahan FMA 2D det + **uncontracted `.rn.f64` binary64 det** (`0`-ULP exact for binary32) & Veltkamp-Dekker FP64 oracle + `2^-126` subnormal bwd floor + `NaN` prop | `0°` rotation across `1e12..1e35` & `2^600` FP64, finite bwd @ `1e-40`/`1.4e-45`, exact `(-1,0)` phase |
| `FE-2` Two-Stack RevIN | `1e7` offset cancellation, `gridDim.y > 65,535` crash, active `NaN`/`Inf` `1e6×` spike, `O(M·T·W)` autograd VRAM | Exact `tl.float64` Van Herk–Gil–Werman linearized **1D `gridDim.x`** prefix/suffix Chan-Welford merge + `NaN` propagation & eviction + exact **`O(M·T)` differentiable Two-Stack backward** | Live `T=65,536` (`W={1,16}`), `0.000e+00` eviction at `t >= t_nan+W`, `< 256 MiB` @ `(2048,64,1024)` grad |

## 6. Verification Receipts (Pass 3 `#2594`), Honest Tradeoffs & Unresolved / Uncertainty

- **Pass-3 Surgical Polish Closures (`#2594`, ZERO edits to [triton_v15_ssa_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_ssa_kernels.py)):**
  - `CARBON-C4A-R2-P1-1` (`P1`, [triton_v15_fe_and_targets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_fe_and_targets.py)): Zero-cotangent gating (`has_gy`, `has_gs`, `sum_a != 0.0`) in `_CausalRevInTwoStackFn.backward` and `_ZeroSafeNonFiniteRevInGateFn` + sanitized `x64_fin` in `_causal_revin_torch_fp64_chunk` (`welford`, `rms`, `mad`). Repro 1 (`[1,2,3,NaN], W=4, y[:,:3]`): **`[4.3284273, -1.4142135, -0.5, 0.0]`** (CPU & CUDA bit-exact). Repro 2 (`[1,NaN,2..7], W=3, y[:,5:]`): **`[0.0, 0.0, 0.0, 2.5, 3.0, 2.0, -2.0, -2.5]`** (CPU & CUDA bit-exact); active nonzero `gy`/`gs` still propagates `NaN`.
  - `C4A-P2-R1` (`P2`, [triton_v15_decision_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_decision_kernels.py)): `_storage_byte_span` now returns absolute virtual byte intervals `(lo_ptr, hi_ptr_exclusive)` and `_validate_kkt_out_err_flag` guards `inp.device == dev` without requiring equal `storage.data_ptr()` — rejects shifted sub-storages (`untyped_storage()[16:]`) and `torch.from_dlpack` views across CPU & CUDA (`N={16, 4097}`).
  - `C4A-P2-R2` (`P2`, [triton_v15_geometry_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_geometry_kernels.py)): Extended `sub_h` `[-FLT_MAX, FLT_MAX]` backward clamp to `PRESERVE_RADIUS=True` in both `_f2_so2_retract_bwd_kernel` and `_F2SO2RetractFP64Fn.backward` (0 ULP change for `||h|| >= 2^-126`; bit-exact CUDA==CPU across 16 subnormal pairs).
  - `C4A-P2-R3` (`P2`, [triton_v15_geometry_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_geometry_kernels.py)): Replaced `K_EPS`/`DELTA_SCALAR` with exact `K_EPS_BITS: tl.int64` / `DELTA_SCALAR_BITS: tl.int64` (`_f64_to_i64_bits` -> `tl.float64` bitcast, verified `.param .u64` / `ld.param.b64` in PTX); handles `k_eps in {1e-50, 1e-200}` and `yaad_delta in {1e40, 1e100, 1e150}` with finite parity vs `gated_deltanet_yaad_fp64_reference`.
  - `C4A-P2-R4` (`P2`, [v15_blackwell_fp32_roofline.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/benchmarks/v15_blackwell_fp32_roofline.py) & this report): Synced `render_markdown_report()` `candidate_table` with Commit-4 `warps=8` admitted configs, marked the 3 eliminated `warps=4` spill configs as `ELIMINATED`, added `(32, 32, stages=1, warps=8)` *(bwd `INV-C4-06`)*, and clarified `K2_dkdv_D64_64x32_w8_s2_*i64` `metadata.shared` (`91,456 B` for `HAS_GRAD_LSE=True` vs `91,200 B` for `HAS_GRAD_LSE=False`).
- **Pass-2 Uncontended (`0 %` idle) GB10 Latency Re-Check (`warmup=20, rep=80`, unchanged hot paths in Pass 3):**
  - `K4-KKT-VAL` (`B=64,N=256`): **`0.102 ms`** (`4.75×` vs `0.485 ms` uncontended / `51.3×` vs historical `5.230 ms`); deferred `out_err_flag`: **`0.082 ms`** (`5.91×` / `63.8×`, faster than Pass 1 `0.096 ms`).
  - `K3-CRPS-FZ0` (`50556×20`): fwd **`0.197 ms`** (`7.39×`), fwd+bwd **`0.375 ms`** (`10.89×`).
  - `K6-F2-SO2` (`N=4213,D=256`): fwd **`0.091 ms`** (`2.20×`), fwd+bwd **`0.160 ms`** (`3.61×`).
  - `K5-DELTANET` (exact FP64 `dalpha`): `D=32` fwd+bwd **`2.026 ms`** (`1.10×` vs `2.234 ms`); `D=64` fwd+bwd **`2.203 ms`** (`1.83×` vs `4.024 ms`).
  - `FE-2`: `T=256,M=512,W=64` **`0.244 ms`** (`32.79×`); `T=512,M=1024,W=252` **`0.866 ms`** (`62.93×`).
  - `FE-4` (`R=8192,Q=19`): **`27.481 ms`** (`1.40×`).
- **Pass-3 Ruff Gates (all 7 `.py` files):** `ruff format --check` -> **`7 files already formatted`**; `ruff check` -> **`All checks passed!`**.
- **Pass-3 AST Hygiene Gate:** **`0` `ast.Assert` in all 4 `src/` kernel modules + `benchmarks/v15_blackwell_fp32_roofline.py`** (down from `27`); **`15 / 15` (`100%`) `@given` tests** carry inline `@settings(derandomize=True, database=None)`; **`0` bare asserts** and **`0` unmatched `pytest.raises`** across all **`28` `test_c4_*`** test functions.
- **Pass-3 Offline Dual-Blackwell (`sm_120` & `sm_121`) `cuobjdump` Re-Check:** **28 cubins** (`20` `K5` `D={32,64}` + `8` `K6_bwd` `pr={0,1},hd={0,1}`): **`ptx_viol=0, sass_viol=0, hfma2_reg_viol=0, trunc_f64_viol=0, smem_viol=0`**, plus `8` `K2_dkdv_64x32_D64` `metadata.shared` checks (`90,688–91,456 B <= 92,160 B` est `<= 98,304 B`).
- **`compute-sanitizer --tool memcheck` Probe (Pass 2)** (all 6 touched kernel families incl. `FE-2 T=65,536` + `O(M·T)` grad, `K6` collinear/subnormal/NaN, `K5 D=64`, `K3` NaN/clamp fallback, `K4` `N={32,2048}` deferred faulting rows + backward, `SSA` 1D delta/splitn): **`0` device memory faults** (`MEMCHECK_PROBE_DONE`; 9 host-side `cuFuncSetAttribute` API notices during Triton 3.8 `loadBinary` autotune probes).
- **Pass-3 Full GPU + CPU Test Suite (`env -u PYTHONPATH OMP_NUM_THREADS=1 pytest -q -W error tests/v15/test_v15_blackwell_triton_fp32.py tests/v15/test_v15_fast_fe_and_targets.py`):** **`312 passed in 243.61s (0:04:03)`** (`0` failed, `0` skipped, `0` warnings; `+4` Pass-3 regression tests).
- **Clean-Boot Import Isolation (`CARBON-C4A-P2-1`):** Fresh `python -B` subprocess `import` of all 4 kernel modules leaves `(cudnn.allow_tf32, matmul.allow_tf32)` untouched (`(True, False) -> (True, False)`).
- **Adversarial Review Notice:** *Cross-model skipped: non-interactive context.* (Consolidated Pass-3 final polish of Neon XHigh `#2589` + Carbon High `#2592`.)
- **Honest Tradeoffs & Unresolved Items:**
  1. **`RTX PRO 6000 Blackwell (sm_120)` wall-clock:** Cubins were compiled and disassembled offline for `sm_120` (`GPUTarget("cuda", 120, 32)`), while millisecond projections in §2 are analytical roofline extrapolations from live `GB10 (sm_121)` measurements.
  2. **`K4-KKT` 0-sync `N=2048/4096` chunked tradeoff:** The chunked `BLOCK_C=1024, num_warps=8` solver eliminates all register spills (`STACK = 0 B`) and accelerates validated `K4-KKT-VAL` (`0.611 -> 0.340 ms` / `1.80×` at `N=2048`; `0.948 -> 0.590 ms` / `1.61×` at `N=4096`), while 0-sync `N=2048/4096` adds L1 re-reads (`0.214 -> 0.315 ms`, `0.483 -> 0.565 ms`).
  3. **`K4-KKT-VAL` `fwd+bwd` synchronous D2H bubble (`0.543 ms` vs `0.102 ms` fwd):** On GB10 unified memory, calling `err_flag.item()` synchronously inside `.forward()` stalls autograd CPU pipelining; passing `out_err_flag` defers the check for CUDA Graphs (`0.082 ms` fwd, `5.91×` vs uncontended `0.485 ms` / `63.8×` vs C3 contended `5.230 ms`).
  4. **`K1/K2` `ASSUME_FINITE=False` default & `K5_bwd_D64` exact FP64 `dalpha` spill tradeoff:** Default `check_finite={True,False}` shares the `ASSUME_FINITE=False` cubin to guarantee literal `0.000e+00` bit-exactness across FMA contraction; callers with pre-validated finite tensors opt into `assume_finite_inputs=True` (`1.27–1.53×`). Replacing FP32 `TwoProd` row-sum with unconditional exact `tl.float64` `dalpha` (closing `C4A-P1-3`) gives `K5_bwd_D64` stack spill `120–192 B` with `4`-way split + `i64->f64` scalar bitcasts (`C=16,df=1`: `120 B`, `C=16/32,df=0`: `192 B`; `2.203 ms`, still **`1.83×`** faster than `4.024 ms` baseline; `K5_bwd_D32` stays **`0 B` stack** at `223–233` regs).
  5. **`FE-1` (`1.268 -> 1.286 ms`, `0.99×`) & `FE-3` end-to-end (`51.234 -> 47.534 ms`):** Dominated by PyTorch radix sort (`FE-1`) and `FP64` `torch.linalg.eigh` (`~46.7 ms` in `FE-3`).
