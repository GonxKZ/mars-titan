# MARS-TITAN V15 — Commit 3B Pure IEEE `FP32` Blackwell Triton Kernels Roofline Report

> **Executive Summary:** All 6 Commit-3B pure IEEE-754 `FP32` Blackwell Triton kernels (`T-SSA`, `FM-8 CS-SSA`, `20-Atom CRPS_mix`, `20-Atom CRPS_mix + FZ0`, `Box-Neutral KKT Projection`, `Chunk-32 Gated DeltaNet + MIRAS-Yaad`, and `F2 Pairwise SO(2) Retraction`) were compiled, verified against independent `FP64` reference oracles (`max_abs_err <= 1e-5` fwd & analytical bwd, `0.000e+00` future & FM-8 isolation), and benchmarked LIVE on local **`NVIDIA GB10 (sm_121)`** with `allow_tf32=False` and `tl.dot(..., input_precision="ieee")`. Eliminating intermediate LPDDR5X materializations delivers real measured speedups while strictly respecting the `<= 96 KiB/CTA` Blackwell shared-memory ceiling for both `GB10 (sm_121)` and `RTX PRO 6000 Blackwell (sm_120, max_parallel=2)`.

## 1. Live Hardware & Precision Telemetry (`#1934` Verified)

| Field | Live Measured (`NVIDIA GB10`) | Target A (`RTX PRO 6000 Blackwell`) |
|---|---|---|
| **Timestamp (UTC) / Git SHA** | `2026-12-06T16:44:59.375813+00:00` / `2dcc19af7928` | Same Commit 3B binary/autotune space |
| **Device & Arch** | `NVIDIA GB10` (`sm_121`, `48 SMs`) | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `188 SMs`, `max_parallel=2` -> `94 SMs/slot`) |
| **Memory & BW** | `124610 MiB` LPDDR5X (`54 GiB` safe) @ **`273 GB/s`** | `96 GB` GDDR7 ECC (`<= 42 GB/slot`) @ **`1597 GB/s`** (`798.5 GB/s` fair-share @ `max_parallel=2`) |
| **Pure IEEE `FP32`** | **`31.0 TFLOPS`** (ridge = **`113.55 FLOP/B`**) | **`120.0 TFLOPS`** (ridge = **`75.14 FLOP/B`**; `60.0 TFLOPS/slot`) |
| **L2 & Max SMEM/CTA** | `24.0 MB` L2 · `<= 96 KiB/CTA` | `128 MB` L2 · `<= 96 KiB/CTA` |
| **Toolchain** | PyTorch `2.14.0+cu130` · CUDA `13.0` · Triton `3.8.0` | Identical pure-`ieee` Triton kernels |
| **Precision Guard (`#1934`)** | `allow_tf32=False` · `matmul_precision='highest'` · `autocast=False` | Fail-closed on sub-FP32 / TF32 / mixed-precision context |
| **Benchmark Protocol** | 2x pre-warm + `triton.testing.do_bench(warmup=25ms, rep>=100ms, median)` post-autotune | Analytical roofline projection (not live `sm_120` run) |

## 2. Live Measured `NVIDIA GB10 (sm_121)` Latency, Speedup, VRAM, & Roofline Table

> **Methodology notes (`P2-2` / `P2-3`):** `K1-TSSA` and `K2-CSSSA` eager baselines pre-allocate their boolean masks outside the timed region. `K3-CRPS*` FLOPs reflect the active `O(20)` `tl.cumsum` fast-path (`250` / `420` FLOPs/row; tied/unsorted rows fall back to `O(20^2) ~= 1200 / 1550`). `K4-KKT` compares zero-host-sync Triton (`check_finite=False, strict_feasibility=False`) against zero-host-sync eager `_project_box_neutral_gross_nosync`; `K4-KKT-VAL` compares default validated Triton (1 coalesced GPU->CPU sync) against `project_box_neutral_gross_exact`. Transition-zone `RTX PRO 6000` projections (`75.14 < AI < 113.55 FLOP/B`) use the exact roofline ratio `Peak_rtx / (BW_gb10 * AI)`.

| Kernel | Phase | Shape | Eager (ms) | Triton FP32 (ms) | Speedup | Eager->Triton VRAM (MiB) | AI (FLOP/B) | Achieved GB/s (% GB10) | Achieved TFLOPS (% GB10) | Max Err vs FP64 | RTX 6000 Proj Full / Slot-2 (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `K1-TSSA` Causal T-SSA (IEEE FP32) | `fwd` | `B=4,H=8,T=512,D=64` | 5.775 | **0.812** | **7.11x** | 156.2 -> 64.3 | 64.0 | 20.7 (7.6%) | 1.32 (4.3%) | `9.35e-07` | 0.151 / 0.288 |
| `K1-TSSA` Causal T-SSA (IEEE FP32) | `fwd+bwd` | `B=4,H=8,T=512,D=64` | 16.696 | **5.124** | **3.26x** | 260.5 -> 108.4 | 68.9 | 10.6 (3.9%) | 0.73 (2.4%) | `9.35e-07` | 0.888 / 1.762 |
| `K1-TSSA` Causal T-SSA (IEEE FP32) | `fwd` | `B=2,H=8,T=1024,D=64` | 13.310 | **3.516** | **3.79x** | 285.0 -> 97.1 | 128.0 | 4.8 (1.7%) | 0.61 (2.0%) | `9.39e-07` | 0.919 / 1.824 |
| `K1-TSSA` Causal T-SSA (IEEE FP32) | `fwd+bwd` | `B=2,H=8,T=1024,D=64` | 30.768 | **9.421** | **3.27x** | 422.0 -> 109.2 | 137.8 | 5.8 (2.1%) | 0.80 (2.6%) | `9.39e-07` | 2.445 / 4.875 |
| `K2-CSSSA` FM-8 CS-SSA (3 Markets) | `fwd` | `B=2,H=4,N=512,D=64` | 0.461 | **0.179** | **2.57x** | 95.5 -> 72.5 | 42.7 | 23.4 (8.6%) | 1.00 (3.2%) | `1.29e-06` | 0.043 / 0.071 |
| `K2-CSSSA` FM-8 CS-SSA (3 Markets) | `fwd+bwd` | `B=2,H=4,N=512,D=64` | 2.380 | **1.874** | **1.27x** | 114.0 -> 75.6 | 45.9 | 7.3 (2.7%) | 0.33 (1.1%) | `1.29e-06` | 0.333 / 0.651 |
| `K2-CSSSA` FM-8 CS-SSA (3 Markets) | `fwd` | `B=1,H=4,N=1024,D=64` | 2.127 | **0.313** | **6.80x** | 120.0 -> 73.0 | 85.3 | 13.4 (4.9%) | 1.14 (3.7%) | `5.68e-07` | 0.073 / 0.131 |
| `K2-CSSSA` FM-8 CS-SSA (3 Markets) | `fwd+bwd` | `B=1,H=4,N=1024,D=64` | 5.236 | **3.451** | **1.52x** | 155.0 -> 76.1 | 91.9 | 4.0 (1.4%) | 0.36 (1.2%) | `5.68e-07` | 0.733 / 1.451 |
| `K3-CRPS` 20-Atom CRPS_mix (FP64-acc) | `fwd` | `N=4213,H=12,Q=19 (50556x20)` | 21.742 | **3.080** | **7.06x** | 574.5 -> 72.5 | 2.7 | 1.5 (0.6%) | 0.00 (0.0%) | `2.00e-09` | 0.539 / 1.063 |
| `K3-CRPS` 20-Atom CRPS_mix (FP64-acc) | `fwd+bwd` | `N=4213,H=12,Q=19 (50556x20)` | 56.203 | **4.217** | **13.33x** | 889.6 -> 76.2 | 2.3 | 3.2 (1.2%) | 0.01 (0.0%) | `2.00e-09` | 0.733 / 1.452 |
| `K3-CRPS-FZ0` 20-Atom CRPS_mix + FZ0 | `fwd` | `N=4213,H=12,Q=19 (50556x20)` | 25.301 | **3.878** | **6.52x** | 567.6 -> 72.5 | 4.6 | 1.2 (0.4%) | 0.01 (0.0%) | `7.44e-09` | 0.675 / 1.336 |
| `K3-CRPS-FZ0` 20-Atom CRPS_mix + FZ0 | `fwd+bwd` | `N=4213,H=12,Q=19 (50556x20)` | 63.840 | **8.960** | **7.12x** | 905.0 -> 76.2 | 3.8 | 1.5 (0.5%) | 0.01 (0.0%) | `7.44e-09` | 1.544 / 3.073 |
| `K4-KKT` Box-Neutral KKT (0-sync vs nosync) | `fwd` | `B=64,N=256` | 13.560 | **0.102** | **132.50x** | 76.7 -> 72.4 | 14.7 | 2.7 (1.0%) | 0.04 (0.1%) | `7.45e-09` | 0.030 / 0.045 |
| `K4-KKT` Box-Neutral KKT (0-sync vs nosync) | `fwd+bwd` | `B=64,N=256` | 13.918 | **0.113** | **123.60x** | 76.7 -> 72.6 | 8.0 | 5.4 (2.0%) | 0.04 (0.1%) | `7.45e-09` | 0.032 / 0.048 |
| `K4-KKT` Box-Neutral KKT (0-sync vs nosync) | `fwd` | `B=32,N=1024` | 13.888 | **0.171** | **81.35x** | 81.5 -> 72.9 | 14.7 | 3.3 (1.2%) | 0.05 (0.2%) | `7.45e-09` | 0.042 / 0.068 |
| `K4-KKT` Box-Neutral KKT (0-sync vs nosync) | `fwd+bwd` | `B=32,N=1024` | 28.734 | **0.188** | **152.58x** | 81.5 -> 73.3 | 8.0 | 6.5 (2.4%) | 0.05 (0.2%) | `7.45e-09` | 0.045 / 0.074 |
| `K4-KKT-VAL` Box-Neutral KKT (1-sync vs exact) | `fwd` | `B=64,N=256` | 29.465 | **5.230** | **5.63x** | 77.2 -> 73.4 | 14.7 | 0.1 (0.0%) | 0.00 (0.0%) | `7.45e-09` | 0.907 / 1.798 |
| `K4-KKT-VAL` Box-Neutral KKT (1-sync vs exact) | `fwd+bwd` | `B=64,N=256` | 37.955 | **7.527** | **5.04x** | 77.2 -> 73.4 | 8.0 | 0.1 (0.0%) | 0.00 (0.0%) | `7.45e-09` | 1.299 / 2.583 |
| `K5-DELTANET` Chunk-32 Gated DeltaNet+Yaad | `fwd` | `B=16,H=8,T=64,D=32` | 11.641 | **0.531** | **21.90x** | 83.0 -> 82.5 | 9.2 | 11.0 (4.0%) | 0.10 (0.3%) | `1.89e-08` | 0.103 / 0.192 |
| `K5-DELTANET` Chunk-32 Gated DeltaNet+Yaad | `fwd+bwd` | `B=16,H=8,T=64,D=32` | 256.911 | **4.848** | **53.00x** | 122.6 -> 102.0 | 12.2 | 3.6 (1.3%) | 0.04 (0.1%) | `1.89e-08` | 0.841 / 1.667 |
| `K5-DELTANET` Chunk-32 Gated DeltaNet+Yaad | `fwd` | `B=16,H=8,T=128,D=32` | 21.273 | **1.096** | **19.41x** | 91.6 -> 91.5 | 9.6 | 10.2 (3.7%) | 0.10 (0.3%) | `1.51e-08` | 0.200 / 0.384 |
| `K5-DELTANET` Chunk-32 Gated DeltaNet+Yaad | `fwd+bwd` | `B=16,H=8,T=128,D=32` | 128.864 | **9.527** | **13.53x** | 171.4 -> 114.2 | 12.8 | 3.5 (1.3%) | 0.04 (0.1%) | `1.51e-08` | 1.641 / 3.267 |
| `K6-F2-SO2` F2 Pairwise SO(2) Retract | `fwd` | `N=4213,D=256` | 3.777 | **0.203** | **18.63x** | 175.3 -> 100.7 | 0.8 | 63.8 (23.4%) | 0.05 (0.2%) | `2.98e-08` | 0.047 / 0.079 |
| `K6-F2-SO2` F2 Pairwise SO(2) Retract | `fwd+bwd` | `N=4213,D=256` | 9.367 | **0.587** | **15.96x** | 254.0 -> 108.9 | 0.7 | 58.8 (21.5%) | 0.04 (0.1%) | `2.98e-08` | 0.113 / 0.211 |
| `K6-F2-SO2` F2 Pairwise SO(2) Retract | `fwd` | `N=10370,D=256` | 9.481 | **1.786** | **5.31x** | 326.7 -> 142.8 | 0.8 | 17.8 (6.5%) | 0.01 (0.0%) | `2.98e-08` | 0.318 / 0.620 |
| `K6-F2-SO2` F2 Pairwise SO(2) Retract | `fwd+bwd` | `N=10370,D=256` | 33.345 | **3.930** | **8.49x** | 521.0 -> 163.1 | 0.7 | 21.6 (7.9%) | 0.02 (0.0%) | `2.98e-08` | 0.684 / 1.353 |

## 3. Blackwell `sm_120` / `sm_121` Autotune SMEM Budget & Eliminated Configs

Both `RTX PRO 6000 Blackwell (sm_120)` and `NVIDIA GB10 (sm_121)` enforce a strict ~`96-100 KiB` configurable dynamic SMEM ceiling per CTA (unlike H100/B200 at 228 KiB). Every candidate config is explicitly pruned against `MAX_DYNAMIC_SMEM_BYTES_SM12X = 98,304 B` (`96 KiB`) before compilation:

| Candidate `(BLOCK_M, BLOCK_N, num_stages, num_warps)` | Est. SMEM @ `D=64` (FP32) | Est. SMEM @ `D=128` (FP32) | `sm_120` / `sm_121` Status |
|---|---:|---:|---|
| `(64, 64, stages=2, warps=4)` | 72.0 KiB | 144.0 KiB | ADMITTED (`D<=64`), PRUNED at `D=128` (SMEM > 96 KiB) |
| `(64, 64, stages=2, warps=8)` | 72.0 KiB | 144.0 KiB | ADMITTED (`D<=64`), PRUNED at `D=128` (SMEM > 96 KiB) |
| `(64, 32, stages=2, warps=4)` | 40.0 KiB | 80.0 KiB | ADMITTED (`D<=128`) |
| `(64, 32, stages=3, warps=4)` | 56.0 KiB | 112.0 KiB | ADMITTED (`D<=64`), PRUNED at `D=128` (SMEM > 96 KiB) |
| `(32, 64, stages=2, warps=4)` | 68.0 KiB | 136.0 KiB | ADMITTED (`D<=64`), PRUNED at `D=128` (SMEM > 96 KiB) |
| `(32, 32, stages=2, warps=4)` | 36.0 KiB | 72.0 KiB | ADMITTED (`D<=128`) |
| `(32, 32, stages=3, warps=4)` | 52.0 KiB | 104.0 KiB | ADMITTED (`D<=64`), PRUNED at `D=128` (SMEM > 96 KiB) |
| `(16, 16, stages=1, warps=4)` | 10.0 KiB | 20.0 KiB | ADMITTED (`D<=128`) |
| `(128, 64, stages=4, warps=8)` | 144.0 KiB | 288.0 KiB | ELIMINATED (H100 template exceeds 96 KiB Blackwell SMEM ceiling) |

## 4. Numerical Stability Classification & Performance Cost

| Kernel | Precision Risk Classified | Applied Stabilization (Pure FP32 I/O + Upward FP64) | Measured Cost & Parity |
|---|---|---|---|
| `T-SSA` & `CS-SSA` | Logit `exp` overflow (`>88.7`), all-masked `-inf - (-inf) = NaN`, TF32 truncation | `tl.dot(..., input_precision="ieee")`, FP32 `tanh` softcap, max-shifted FP32 `tl.math.exp` online softmax + FP64 backward delta reduction, explicit all-masked `0.0` guard | Zero `O(T^2)` HBM write; `<= 4e-6` vs FP64 oracle |
| `20-Atom CRPS_mix + FZ0` | Catastrophic cancellation in `CRPS`, `expm1` overflow, `log(<=0)` in `FZ0`, `(R,20,20)` HBM thrash | Full `tl.float64` register-resident `O(20)` `tl.cumsum` energy score (with automatic tie/unsorted fallback) + unique-rank `(VaR, ES)` + `c_0=1-l_min` | Eliminates `~1 GB` HBM intermediates; `<= 1e-7` vs FP64 oracle |
| `Box-Neutral KKT Proj` | Dual multiplier drift on tight/tiny (`1e-14`) boxes, active-set mismatch in backward | Register-resident `tl.float64` early-exit safeguarded Newton-bisection (scale-relative `tol_s=1e-14*scale`, `gross_tol=1e-15`, exact boundary fast-paths, max 128 iters) + 1-sync coalesced validation + exact implicit cotangent bwd | 1 CTA/row vs ~150 PyTorch ops; `<= 1e-6` vs `sota_decision_models` |
| `Chunk-32 Gated DeltaNet + Yaad` | `10^4 sigma` outlier wipe, `alpha=0` singular state inversion, key norm drift | FP64 unit-sphere key norm, FP64 `hypot(||e_t||_2, delta)` `C^inf` MIRAS-Yaad brake, chunk-32 ckpts + L2 replay | `32x` less state VRAM; exact at `alpha=0`; `<= 1e-5` vs FP64 |
| `F2 Pairwise SO(2)` | Square overflow (`>1e19`) & underflow (`<1e-19`) across `1e-30..1e30` | `tl.float64` `libdevice.hypot` + exact 2D orthogonal tangent `h_perp = (-h_ui, h_ur)` | Exact `||z_k||_2 == 1.0` to `<= 1e-6` across `1e-30..1e30` |

## 5. Verification, `compute-sanitizer` Commands, & Explicit Coverage Gaps

- **GPU + CPU Unit & Property Suite:** `pytest -W error -v tests/v15/test_v15_blackwell_triton_fp32.py` (executed on BOTH live `NVIDIA GB10` CUDA and `CUDA_VISIBLE_DEVICES=""` CPU).
- **CUDA Memory & Race Sanitizer Invocations (CI Gate):**
  ```bash
  compute-sanitizer --tool memcheck /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/pytest -q tests/v15/test_v15_blackwell_triton_fp32.py -k 'tssa or crps or kkt or so2'
  compute-sanitizer --tool racecheck /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/pytest -q tests/v15/test_v15_blackwell_triton_fp32.py -k 'tssa or csssa'
  ```
- **Explicit Coverage Gaps & Unresolved Hardware Items:**
  1. `RTX PRO 6000 Blackwell (sm_120)` latencies are **analytical roofline projections** scaled from live `GB10 (sm_121)` measurements; live `sm_120` wall-clock & `ncu` profiling executes when Rung 3 opens on `RTX PRO 6000`.
  2. `fused_box_neutral_kkt_proj_fp32` runs single-CTA register-resident Triton for `N <= 4096` and cleanly delegates `N > 4096` to exact FP64 GPU `project_box_neutral_gross_exact`.
  3. `fused_gated_deltanet_yaad_fp32` runs register-resident Triton for `D_k, D_v <= 64` (covering all V15 `F1` head dims) and delegates `D > 64` to the exact FP64 reference to prevent register spilling.
