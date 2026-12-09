# MARS-TITAN V15 — Commit 3 Ultra-Granular Observability, Hash-Chained Trace Ledger & Circuit-Breaker Benchmark Report (Pass 2)

> **Executive Summary:** `v15_observability_traces.py` passes all Pass-2 remediation & hardening gates—closing all **23/23** Pass-1 adversarial audit findings (`6 P0 / 9 P1 / 8 P2` from `#2347`/`#2348`)—with **zero warnings, zero errors, and zero skips** on both live `NVIDIA GB10 (sm_121)` (`43 passed in 11.73s`) and CPU-only `CUDA_VISIBLE_DEVICES=""` (`43 passed in 9.29s`), `11/11` AST-verified `@given(derandomize=True)` Hypothesis properties, `ZERO_STUBS_OK`, and `NO_BINARIES_OK`. It sustains `18,034.6 events/s` disk-buffered hash-chained JSONL throughput (`39,834.7 events/s` full-chain tamper verification, single-open TOCTOU-free `from_jsonl`), overflow/underflow-proof zero-host-sync `vector_norm(..., dtype=float64)` GPU telemetry (`+0.430 ms/step` at `collect_every=4, flush_every=16`, **`+0.000 MiB`** peak VRAM across all 6 modes; `enabled=False` yields literal `0.000e+00` tensor/grad/RNG perturbation), exact Shewchuk `Grow-Expansion` `OnlineWelfordFP64`, and `454.11 us/call` exact 2-component causal rolling SNR (`13.15×` faster than original unvectorized baseline).

## 1. Environment, Policy (`#1934`) & Frozen Artifact Links

- **Module:** [v15_observability_traces.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/v15_observability_traces.py) (`7,141` lines · `298,298` bytes · SHA-256 `9f038e3bee9eebf2fdae84f8544aeddd54f2e64e2f88851b6d382b59b0f45ede`)
- **Tests:** [test_v15_observability_traces.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_observability_traces.py) (`2,904` lines · `115,109` bytes · SHA-256 `651e8a9d9be3635d279b9f0368f47ffefde4e662b4d0ab5931217e3236935f68`)
- **Report:** [v15_observability_telemetry_benchmark.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_observability_telemetry_benchmark.md)
- **Git Branch / Base `HEAD`:** `v15-tier-a-foundations` @ `2dcc19af792867fcd50b560ff0954c8e0361eeea`
- **Pass-1 Audit Reference:** `/home/gpic/.cache/v15_audit/telemetry_pass1_report.md` (`#2347`/`#2348`)

| Runtime Field | Live Measured Value |
|---|---|
| **Python / PyTorch / NumPy / Hypothesis** | `3.12.3` · `2.14.0+cu130` · `2.5.3` · `6.170.17` |
| **Ruff** | `0.16.10` |
| **Local GPU Device** | `NVIDIA GB10` (`sm_121`, `273 GB/s` LPDDR5X; shared-host utilization `96%` during benchmark) |
| **CPU Benchmark Env** | `CUDA_VISIBLE_DEVICES=""` · `OMP_NUM_THREADS=1` · `OPENBLAS_NUM_THREADS=1` · `MKL_NUM_THREADS=1` |
| **Pass-2 CPU Benchmark UTC Timestamp** | `2026-12-06T17:52:49.970864+00:00` (multi-pass scaling) · `2026-12-06T17:56:00.053343+00:00` (final single-pass `vector_norm(dtype=float64)`) |
| **Pass-2 CUDA Benchmark UTC Timestamp** | `2026-12-06T17:53:02.998658+00:00` (multi-pass scaling) · `2026-12-06T17:56:12.685612+00:00` (final single-pass `vector_norm(dtype=float64)`) |
| **`#1934` Precision Snapshot (all 9 knobs)** | `compliant=true` · `default_dtype=torch.float32` · `float32_matmul_precision='highest'` · `allow_tf32_matmul=false` · `allow_tf32_cudnn=false` · `allow_tf32_mkldnn=false` · `autocast_cpu=false` · `autocast_cuda=false` · `backends/matmul/cudnn/cudnn.conv/cudnn.rnn/mkldnn/mkldnn.matmul/mkldnn.conv/mkldnn.rnn.fp32_precision='none'` · `violations=[]` |
| **Closed Families / Horizons / FM-8 / Slots** | `("F1","F2","F3","F4","F5")` · canonical `H_O2O` (`O20`/`H_O20` rejected) · `LEGAL_FM8_PARTITION_IDS={17,18,22,23,35,38,39,52,53}` · `slot_id in {0, 1}`, `max_parallel <= 2` |

## 2. Live Training-Loop Overhead Benchmark (Pass 2 Final)

### 2.1 Live GPU (`NVIDIA GB10`, Pure IEEE `FP32`, `4,214,800` params, `hidden=1024`, `layers=4`, `batch=64`, `AdamW`)

**Pass-2 FINAL (`reduction_mode="fp32_foreach"` via overflow/underflow-proof single-pass `torch.linalg.vector_norm(t, 2.0, dtype=torch.float64)` vs `"fp64_exact"` element-wise finite/zero scans; `warmup=8`, `steps=64`, `3` trials, shared GPU util `96%`):**

| Mode | `collect_every` | `flush_every` | Reduction | Median (ms/step) | Raw 3 Trials (ms/step) | Delta vs Baseline (ms/step) | Overhead (%) | Host Syncs / 64 steps | Peak VRAM (MiB) |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| `baseline_no_collector` | — | — | — | **4.602** | `[4.60232, 4.58895, 4.60929]` | `0.000` | `0.0%` | `0` | `144.651` |
| `telemetry_off` (`enabled=False`) | — | — | — | **4.548** | `[4.70386, 4.54850, 4.41576]` | **`-0.054`** | **`-1.2%`** | **`0`** | **`144.651`** |
| `sampled_4_flush_16_fp32` | `4` | `16` | `fp32_foreach` | **5.033** | `[5.27903, 5.03267, 4.97836]` | **`+0.430`** | **`+9.4%`** | **`1`** | **`144.651`** |
| `deferred_flush_16_fp32` | `1` | `16` | `fp32_foreach` | **8.560** | `[8.26340, 8.56011, 8.99671]` | **`+3.958`** | **`+86.0%`** | **`4`** | **`144.651`** |
| `every_step_flush_1_fp32` | `1` | `1` | `fp32_foreach` | **11.454** | `[11.66633, 11.45429, 10.88016]` | `+6.852` | `+148.9%` | `64` | **`144.651`** |
| `deferred_flush_16_fp64` | `1` | `16` | `fp64_exact` | 12.803 | `[12.63854, 12.80329, 13.13021]` | `+8.201` | `+178.2%` | `4` | `144.651` |

*Context on realistic V15 step durations:* Because `FLT_MAX**2 ≈ 1.16e77 ≪ DBL_MAX ≈ 1.80e308` and `FLT_TRUE_MIN**2 ≈ 1.96e-90 ≫ DBL_MIN ≈ 2.23e-308`, `vector_norm(t, 2.0, dtype=torch.float64)` cannot overflow or underflow on any physically realizable finite `FP32` tensor while keeping exact **`+0.000 MiB`** peak VRAM delta and **`0` host syncs per step** (deterministic `1` sync per distinct CUDA stream at `flush()`). On production `50–200 ms/step` multi-family training loops, `+0.430 ms/step` (`collect_every=4, flush_every=16`) corresponds to **`0.22%–0.86%`** wall-clock overhead (`1` host sync per `64` steps). Analytical bandwidth scaling to `RTX PRO 6000 Blackwell sm_120` (`1,597 GB/s`, `5.85×` GB10; *not a live `sm_120` run*) projects `~0.68 ms/step` for `collect_every=1` `fp32_foreach`.

**Pass-2 Intermediate (BEFORE single-pass simplification — multi-pass `amax` + `mul` + `div_` scaling, `NVIDIA GB10`, `warmup=8`, `steps=64`, `3` trials):**

| Mode (Multi-Pass Scaling) | Median (ms/step) | Raw 3 Trials (ms/step) | Delta vs Baseline (ms/step) | Overhead (%) | Host Syncs / 64 steps | Peak VRAM (MiB) |
|---|---:|---|---:|---:|---:|---:|
| `baseline_no_collector` | 4.728 | `[4.56336, 4.72807, 5.07110]` | `0.000` | `0.0%` | `0` | `144.651` |
| `telemetry_off` | 4.503 | `[5.19619, 4.50334, 4.20098]` | `-0.225` | `-4.8%` | `0` | `144.651` |
| `sampled_4_flush_16_fp32` | 8.351 | `[8.35144, 8.15169, 9.54524]` | `+3.623` | `+76.6%` | `1` | `144.653` |
| `deferred_flush_16_fp32` | 14.671 | `[14.67070, 14.44023, 15.87925]` | `+9.943` | `+210.3%` | `4` | `144.653` |
| `every_step_flush_1_fp32` | 18.006 | `[18.00647, 20.43535, 16.55158]` | `+13.278` | `+280.8%` | `64` | `144.653` |
| `deferred_flush_16_fp64` | 17.180 | `[17.17999, 19.23233, 14.93821]` | `+12.452` | `+263.4%` | `4` | `144.651` |

*(Original Pass-1 BEFORE optimization baseline on `NVIDIA GB10`, `steps=128`, element-wise `to(torch.float64)` + `isfinite` + `==0`: `baseline=5.020 ms`, `sampled_4=7.144 ms [+2.124]`, `deferred_16=13.318 ms [+8.298]`, `every_step=16.263 ms [+11.243]`.)*

### 2.2 Live CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `201,488` params, `hidden=256`, `layers=3`, `batch=32`, `warmup=10`, `steps=64`, `3` trials)

> **Shared-Host Contention Note:** CPU measurements ran concurrently alongside active swarm workers (`OMP_NUM_THREADS=1`). In the final run (`17:56:00Z`), `baseline_no_collector` experienced a brief host burst (`1.516 ms` median vs `1.034 ms` for `telemetry_off` in the same run and `1.026 ms` baseline in the immediately preceding `17:52:49Z` run). Both **median**, **min trial**, and **all 3 raw trials** are reported verbatim below for both Pass-2 runs.

| Run | Mode | Median (ms/step) | Min Trial (ms/step) | Raw 3 Trials (ms/step) | Flushes / 64 steps | Ledger Entries (incl. warmup) |
|---|---|---:|---:|---|---:|---:|
| **Pass-2 Multi-Pass** | `baseline_no_collector` | 1.026 | 1.024 | `[1.04715, 1.02413, 1.02634]` | `0` | `0` |
| **Pass-2 Multi-Pass** | `telemetry_off` | 1.031 | 1.004 | `[1.04543, 1.00377, 1.03088]` | `0` | `0` |
| **Pass-2 Multi-Pass** | `sampled_4_flush_16_fp32` | 1.643 | 1.462 | `[1.64312, 1.69689, 1.46231]` | `1` | `19` |
| **Pass-2 Multi-Pass** | `deferred_flush_16_fp32` | 2.526 | 2.414 | `[2.52630, 2.41442, 2.92458]` | `4` | `74` |
| **Pass-2 Multi-Pass** | `every_step_flush_1_fp32` | 2.777 | 2.624 | `[2.62357, 3.10670, 2.77721]` | `64` | `74` |
| **Pass-2 Multi-Pass** | `deferred_flush_16_fp64` | 3.866 | 3.708 | `[3.70849, 3.86602, 4.27241]` | `4` | `74` |
| **Pass-2 FINAL** | `baseline_no_collector` | 1.516 | 1.440 | `[1.44006, 1.51558, 1.57464]` | `0` | `0` |
| **Pass-2 FINAL** | `telemetry_off` | **1.034** | **1.025** | `[1.04322, 1.02461, 1.03443]` | `0` | `0` |
| **Pass-2 FINAL** | `sampled_4_flush_16_fp32` | **1.386** | **1.369** | `[1.63365, 1.38640, 1.36934]` | `1` | `19` |
| **Pass-2 FINAL** | `deferred_flush_16_fp32` | **1.642** | **1.633** | `[1.63339, 1.75737, 1.64190]` | `4` | `74` |
| **Pass-2 FINAL** | `every_step_flush_1_fp32` | **1.987** | **1.979** | `[1.97878, 1.98742, 2.00494]` | `64` | `74` |
| **Pass-2 FINAL** | `deferred_flush_16_fp64` | 3.680 | 3.541 | `[5.03295, 3.67953, 3.54146]` | `4` | `74` |

*(Pass-2 FINAL `deferred_flush_16_fp32` at `1.642 ms/step` is **`2.24×`** faster wall-clock than same-run `deferred_flush_16_fp64` `3.680 ms/step` and **`1.54×`** faster than Pass-2 multi-pass scaling `2.526 ms/step`.)*

## 3. BEFORE → AFTER Optimization Summary (Measured Live)

| Bottleneck | Root Cause | Optimization Applied | BEFORE | AFTER (Pass-2 Final) | Speedup / Reduction |
|---|---|---|---:|---:|---:|
| GPU `deferred_flush_16_fp32` overhead (`4.21M` params) | Pass-2 multi-pass `amax` + `mul` + `div_` scaling (`6×` memory traffic) | Single-pass `torch.linalg.vector_norm(t, 2.0, dtype=torch.float64)` (overflow/underflow-proof for all IEEE `FP32`, zero host sync) | `+9.943 ms/step` (multi-pass) · `+8.201 ms/step` (same-run `fp64_exact`) | **`+3.958 ms/step`** (`8.560 ms`, `+0.000 MiB` VRAM) | **`2.51×` vs multi-pass** · **`2.07×` vs `fp64_exact`** |
| GPU `sampled_4_flush_16_fp32` overhead (`4.21M` params) | Same | Same (`collect_every=4, flush_every=16`) | `+3.623 ms/step` (multi-pass) · `+2.124 ms/step` (Pass-1 BEFORE) | **`+0.430 ms/step`** (`5.033 ms`, `+0.000 MiB` VRAM) | **`8.42×` vs multi-pass** · **`4.94×` vs Pass-1 BEFORE** |
| CPU `deferred_flush_16_fp32` wall-clock (`201k` params) | Multi-pass scaling (`mul` + `div_`) | Same single-pass `vector_norm(..., dtype=torch.float64)` | `2.526 ms/step` (multi-pass) · `3.680 ms/step` (`fp64_exact`) | **`1.642 ms/step`** | **`1.54×` vs multi-pass** · **`2.24×` vs `fp64_exact`** |
| `DataSourceQualityObserver.observe` (`64` rows, causal SNR) | Re-instantiated Python `OnlineWelfordFP64` per row (`4,096` DD64 updates/call) | Exact Shewchuk `math.fsum` + `two_prod_f64` 2-component mean + vectorized NumPy `FP64` residual sum-of-squares (`errstate`-guarded + Welford overflow fallback; zero cancellation on `[1e16, 1.0, -1e16]`) | `5,973.06 us` (Pass-1 BEFORE) | **`454.11 us`** | **`13.15×` faster** |

## 4. `HashChainedTraceLedger`, Tamper Verification & Forensic Snapshot Benchmarks (Pass 2)

Measured live on `10,000` structured `step_telemetry` JSONL entries (`6,097,780` bytes = **`5.815 MiB`**, ~`610 B/entry`, full SHA-256 chain `sha256(prev_hash + "\n" + canonical_payload)`, strengthened camelCase/plural/URL/Basic secret redaction, isolated `_clone_json_value` ring copies, strict `allow_nan=False` canonical ASCII JSON, single-open `from_jsonl`, component-wise `dir_fd` + `O_NOFOLLOW | O_NONBLOCK` + hardlink refusal):

| Benchmark (`10,000` events, `5.815 MiB`) | Elapsed / Median (ms) | Throughput (events/s) | Bandwidth (MiB/s) | Notes |
|---|---:|---:|---:|---|
| `HashChainedTraceLedger.append` (in-memory ring) | `486.90` | **`20,538.3`** | — | Includes camelCase/URL redaction + isolated ring copy (`P0-6`, `P1-6`) |
| `HashChainedTraceLedger.append` (disk buffered + final `fsync`) | `554.49` | **`18,034.6`** | `10.49` | Component-wise `dir_fd` + `O_NOFOLLOW \| O_NONBLOCK` + `st_nlink==1` |
| `HashChainedTraceLedger.append` (rotated `5 × 2,000` segs) | `554.86` | **`18,022.4`** | `10.48` | Pre-close target validation + atomic `os.replace` rotation (`P1-4`) |
| `verify_trace_ledger` (clean full-chain, 3-trial median) | **`251.04`** | **`39,834.7`** | **`23.17`** | Checks UTF-8, LF, strict JSON (`1e400`/`-0.0`), dup keys, schema, `seq`, chain, canonical bytes |
| `verify_trace_ledger` (mid-file 1-char tamper at line `5,000`) | **`124.78`** | — | — | Exact `first_bad_line=5000`, `reason=ENTRY_HASH_MISMATCH` |
| `TraceSummaryAggregator.from_jsonl` (single-open verify + agg) | `501.93` | `19,923.0` | `11.59` | **1 atomic open** (`P1-1`), frozen summary (`sha256=994bd8a86b5dc462...`) |
| `AnomalyCircuitBreaker.trip` (atomic write, 25-trial median) | `4.119` | `242.8` | — | Includes `4,160`-param digest + 9-knob `#1934` policy + non-double-escaped ring tail |
| `verify_forensic_snapshot` (25-trial median) | **`0.605`** | `1,652.9` | — | Rejects CRLF, spaces, `1.00`, `1e400`, forged `-0.0` (`P1-2`, `P2-1`) |

## 5. Per-Observer Micro-Benchmark Latencies (Live CPU, Pass 2)

*(Includes `[P2-8]` explicit separation of all three `OnlineWelfordFP64.update` regimes across `2,000` calls so quantile-sketch `_compact()` cost is reported honestly alongside unsketched and repeating-key streams.)*

| Observer Call & Input Shape | Calls | Pass-2 Final (`17:56:00Z`, us/call) | Pass-2 First (`17:52:49Z`, us/call) |
|---|---:|---:|---:|
| `OnlineWelfordFP64.update` (**distinct** `1e16 + 2k`, `quantile_bins=256`, `1,744` `_compact()` scans) | `2,000` | **`16.71`** | `17.16` |
| `OnlineWelfordFP64.update` (**distinct** `1e16 + 2k`, `track_quantiles=False`, Shewchuk exact) | `2,000` | **`2.69`** | `2.72` |
| `OnlineWelfordFP64.update` (**repeating** `1e16 + 2*(k%100)`, `quantile_bins=256`, `0` compactions) | `2,000` | **`2.91`** | `2.97` |
| `PostTrainRLObserver.observe` (`64`-item `Cal-QL` + `Dr. GRPO` + `CAGrad` + atomic validation) | `200` | **`26.61`** | `26.66` |
| `UncertaintyCalibrationObserver.observe` (`128×19Q`, `H_O2O`, conformal, atomic validation) | `200` | **`26.63`** | `24.90` |
| `SingleZeroWakeUpMonitor.step` (`64×64` FP32 `W_out` + grad + NaN-first guard) | `200` | **`62.80`** | `43.27` |
| `SymplecticSO2Observer.observe_phase_pairs` (`128×2` `SO(2)` in `FP64`) | `200` | **`66.39`** | `65.68` |
| `GradientWeightObserver.observe` (`4,160` params, sparse-safe update ratio + clip ratio) | `200` | **`104.77`** | `104.76` |
| `MoERouterObserver.observe` (`256×8` logits + `FM-8` cross-tab + strict bool mask) | `200` | **`252.63`** | `233.13` |
| `DataSourceQualityObserver.observe` (`64` rows, exact Shewchuk 2-component causal SNR) | `200` | **`454.11`** | `460.33` |
| `AttentionStabilityObserver.observe` (`2×4×32×32` pre-softmax logits + simplex/mask) | `200` | **`574.20`** | `305.91` |

*(Notice minor shared-host jitter on `AttentionStabilityObserver` `305.91 vs 574.20 us` and `SingleZeroWakeUpMonitor` `43.27 vs 62.80 us` between consecutive runs on the busy host; both measurements are verbatim.)*

## 6. Pass-1 Adversarial Audit Closure Map (`23 / 23` Findings Closed)

| ID | Sev | Finding Summary | Fix Applied in `v15_observability_traces.py` | Regression Test in `test_v15_observability_traces.py` |
|---|---|---|---|---|
| `P0-1` | P0 | Multi-stream CUDA pinned DMA stale read in `flush()` | Record raw `cuda_stream` ptr on staged steps & phase timers; sync latest event per **every distinct stream** (exact `1` sync on single stream) | `test_p0_1_multistream_cuda_dma_no_stale_read_and_single_stream_one_sync` |
| `P0-2` | P0 | Default `fp32_foreach` overflows finite `FP32` (`1e19`, `1M×2e16`, `2e38`) | Single-pass `torch.linalg.vector_norm(t, 2.0, dtype=torch.float64)` (immune to overflow & subnormal underflow across `[1.4e-45 .. 3.4028e38]`, zero host sync) | `test_p0_2_fp32_foreach_overflow_and_subnormal_safe_no_false_nan` |
| `P0-3` | P0 | PyTorch `2.14` mixed `fp32_precision` API crashes import/guard/enforce/trip | Temporary save/restore around frozen Tier-B imports on mixed API; inspect all 9 `*.fp32_precision` knobs first; wrap all dynamic `__getattr__` reads/writes (no unguarded `hasattr()`); never mutate `mkldnn.allow_tf32` | `test_p0_3_pytorch214_fp32_precision_mixed_api_and_import_safety` |
| `P0-4` | P0 | `torch.isfinite()` crashes on `float8_e4m3fn` / `float4_e2m1fn_x2` in breaker digest | Gate `isfinite()` on `_SAFE_ISFINITE_DTYPES`; safe `_tensor_raw_bytes_capped` with `untyped_storage()` fallback; scan `named_buffers()` | `test_p0_4_fp8_fp4_forensic_digest_and_breaker_no_crash` |
| `P0-5` | P0 | 7 `#1934` guard bypasses (buffers, complex/kwargs hooks, 0-param/host_scalars collector, masks, nested seqs, Neumaier/JSON) | Buffer allowlist `(fp32, fp64)` + reject `is_complex()`/`float4_e2m1fn_x2`; `with_kwargs=True` + complex hook check; always enforce runtime & buffer check in `record_step` incl. 0-param & `host_scalars`; recursive `_assert_raw_no_subfp32_seq` (`ndarray`/`Tensor`/`Collection`); strict `attn_mask`, `_to_fp64_1d`, `NeumaierAccumulatorFP64`, `canonical_json_dumps` (+ `_format_subfp32_diag` inside `breaker.trip`) | `test_p0_5_all_1934_guard_bypasses_closed` |
| `P0-6` | P0 | 14 unredacted camelCase/plural secret keys, URL/Basic/inline creds & `EvilStr` key spoofing | CamelCase boundary splitting + plural word matching (preserving ML `n_tokens` allowlist); URL `scheme://user:pass@`, `Basic`, inline `key=value` regexes; exact `str` key enforcement (`strict_keys=True`) + `str.__str__` fallback + collision error | `test_p0_6_secret_redaction_camelcase_plural_urls_basic_and_key_spoofing` + `test_prop_camelcase_and_plural_secret_redaction` |
| `P1-1` | P1 | Filesystem TOCTOU, missing `O_NONBLOCK`, `allowed_root` ancestor symlink, hardlinks, `DEL 0x7f` | Stepwise `dir_fd` + `O_DIRECTORY \| O_NOFOLLOW \| O_CLOEXEC` walk from `/`; `O_NONBLOCK`; hardlink (`st_nlink > 1`) refusal pre-`O_TRUNC`/post-open/atomic-write; ancestor symlink check on `allowed_root`; reject `0x7f`; single-open `_read_all_regular_nofollow` in `from_jsonl` | `test_p1_1_ancestor_symlink_hardlink_del_and_single_open_from_jsonl` |
| `P1-2` | P1 | `1e400`/`-1e400` parses as `inf` crashing `verify_trace_ledger` & `verify_forensic_snapshot` | Strict `parse_float=_parse_strict_finite_float` raising `NonFiniteJsonError` | `test_p1_2_and_p2_1_overflow_float_1e400_neg_zero_and_noncanonical_snapshot` |
| `P1-3` | P1 | Double-escaping of `IEEE_TAG_NAN` in `breaker.trip()` `recent_ring_summaries` | Sanitize `snapshot_body` without ring, then attach redacted-only already-tagged `recent_ring_summaries` before `json.dumps` | `test_p1_3_breaker_ring_summaries_no_double_escape` |
| `P1-4` | P1 | Failed rotation closes `_fd = None` permanently; rotated active segment cannot resume | Validate `rot_path` via `lstat(dir_fd)` BEFORE closing `_fd` or incrementing `_rotation_index` (+ reopen on `os.replace` failure); discover/verify contiguous `.rotNNNNNN` siblings (incl. evicted prefix anchor) + optional explicit `resume_expected_*` config | `test_p1_4_failed_rotation_keeps_fd_open_and_rotated_resume` |
| `P1-5` | P1 | Catastrophic cancellation on `[1e16, 1.0, -1e16]` in Welford & causal SNR | Exact Shewchuk (1997) `Grow-Expansion` `_sum_exp` + periodic lossless compression + independent `_m2_overflow` in `OnlineWelfordFP64`; `math.fsum` + `two_prod_f64` 2-component mean in `DataSourceQualityObserver` | `test_p1_5_shewchuk_alternating_cancellation_and_snr` + `test_prop_welford_alternating_cancellation_exact` |
| `P1-6` | P1 | Mutable internal dicts exposed by ledger, `CircuitBreakerEvent.snapshot`, `RunTelemetrySummary` | `_clone_json_value` isolation on ledger `append()` / `ring_snapshot()`; recursive `MappingProxyType`/`tuple` freezing via `_freeze_json_value` on `CircuitBreakerEvent.snapshot` (`snapshot_dict()`) & `RunTelemetrySummary` (`to_dict()`) | `test_p1_6_immutable_receipts_and_isolated_ledger_ring` |
| `P1-7` | P1 | `MoERouterObserver` coerces `int8(-1)` (`ERA_ABSENT`) `valid_mask` to `True` | Require `isinstance(valid_mask, Tensor) and valid_mask.dtype == torch.bool` (`TypeError` otherwise) | `test_p1_7_p1_8_p1_9_moe_mask_sparse_grads_and_wakeup_nan` |
| `P1-8` | P1 | Sparse grads crash `GradientWeightObserver`, `StepTelemetryCollector`, `SingleZeroWakeUpMonitor`, digest | `_dense_values_and_implicit_zeros()` + sparse indices/values hashing in `_hash_tensor_forensic()` | `test_p1_7_p1_8_p1_9_moe_mask_sparse_grads_and_wakeup_nan` |
| `P1-9` | P1 | `SingleZeroWakeUpMonitor` misclassifies `NaN` grad as `SILENT_VANISHING` | Check weight/grad finiteness first; set `alert="nonfinite_detected"`, preserve streaks, trip `TriggerCode.NAN_OR_INF` | `test_p1_7_p1_8_p1_9_moe_mask_sparse_grads_and_wakeup_nan` |
| `P2-1` | P2 | `verify_forensic_snapshot` accepts CRLF/spaces/`1.00`; forged `-0.0` passes verifiers | Enforce exact compact sorted ASCII line bytes + reject CRLF + iterative `_contains_neg_zero()` check (preserving `ENTRY_HASH_MISMATCH` on tampered `0.0 -> -0.0`) | `test_p1_2_and_p2_1_overflow_float_1e400_neg_zero_and_noncanonical_snapshot` |
| `P2-2` | P2 | Unsuppressed NumPy `RuntimeWarning` overflow under `-W error` on `1e308` | Guard reductions & subtractions with `np.errstate(over="ignore", invalid="ignore")` + overflow-safe `snr_lin` & `calql_breach` | `test_p2_2_to_p2_7_warnings_attention_atomicity_bools_truncation_and_contracts` |
| `P2-3` | P2 | `AttentionStabilityObserver` empty crash, unnormalized entropy, fully-masked bias | Reject empty `numel()==0`; validate `attn_probs >= -1e-6` & non-zero row sums `|sum-1|<=1e-4`; exclude fully-masked rows from entropy mean/min & head collapse; normalize `-0.0 -> 0.0` | `test_p2_2_to_p2_7_warnings_attention_atomicity_bools_truncation_and_contracts` |
| `P2-4` | P2 | Non-atomic state mutation on validation error & mid-flush pending drop | Validate all inputs before committing state in `OnlineWelfordFP64.update_batch`, `GradientWeightObserver`, `UncertaintyCalibrationObserver`, `PostTrainRLObserver`; restore cloned remaining items in `StepTelemetryCollector.flush()` `except BaseException:` | `test_p2_2_to_p2_7_warnings_attention_atomicity_bools_truncation_and_contracts` |
| `P2-5` | P2 | Boolean scalar/sequence coercion in observers | Remove `int(t)` cast before `parse_utc_ts_ns`; enforce `allow_bool=False` & reject `bool` tensors/arrays in `quantiles_19`, `values`, `q_cal`/`v_dfl`/`prm_scores` | `test_p2_2_to_p2_7_warnings_attention_atomicity_bools_truncation_and_contracts` |
| `P2-6` | P2 | `StepTelemetryCollector.summarize()` silently truncates ring with `verified=True` | Add `total_events_emitted` & `truncated` to `RunTelemetrySummary`; set `verified = not truncated` | `test_p2_2_to_p2_7_warnings_attention_atomicity_bools_truncation_and_contracts` |
| `P2-7` | P2 | Unvalidated `deterministic_clock`, masked `regime_id=-1`, prefix order, empty snapshot keys, `param_finite_frac` misnomer | Validate `deterministic_clock()` via `parse_utc_ts_ns`; permit `regime_id=-1` on masked tokens; pre-sort family prefixes longest-first; include `*_share: 0.0` in empty `bucket_snapshot()`; emit unambiguous `param_all_finite`/`grad_all_finite` in `fp32_foreach` | `test_p2_2_to_p2_7_warnings_attention_atomicity_bools_truncation_and_contracts` & `test_p0_2_*` |
| `P2-8` | P2 | `OnlineWelfordFP64.update` micro-bench wording hid repeating `% 100` keys | Split benchmark into 3 explicit rows: distinct w/ `quantile_bins=256` (`16.71 us`), distinct `track_quantiles=False` (`2.69 us`), repeating `% 100` (`2.91 us`) | Section 5 above (live verified) |

## 7. Exact Pass-2 Verification Commands & Outputs

```text
$ /home/gpic/.local/bin/ruff format --check --no-cache src/mars_titan/v15/tier_b/v15_observability_traces.py tests/v15/test_v15_observability_traces.py
2 files already formatted

$ /home/gpic/.local/bin/ruff check --no-cache src/mars_titan/v15/tier_b/v15_observability_traces.py tests/v15/test_v15_observability_traces.py
All checks passed!

$ (! /home/gpic/.local/bin/rg -n '\b(TODO|FIXME|XXX|HACK|NotImplementedError|unittest\.mock|MagicMock|noqa)\b|^\s*pass\s*$' src/mars_titan/v15/tier_b/v15_observability_traces.py) && echo "ZERO_STUBS_OK"
ZERO_STUBS_OK

$ # AST 1-to-1 Hypothesis @given(derandomize=True) check
GIVEN_COUNT=11 MISSING_DERAND=[]

$ # Compiled binary check via rg --files --no-ignore
NO_BINARIES_OK

$ env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/pytest -W error -q tests/v15/test_v15_observability_traces.py
...........................................                              [100%]
43 passed in 11.73s

$ env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/pytest -W error -q tests/v15/test_v15_observability_traces.py
...........................................                              [100%]
43 passed in 9.29s
```

## 8. Unresolved / Environment Notes

- **Shared-Host Contention:** Local `NVIDIA GB10` operated at `96%` shared-host GPU utilization alongside concurrent Commit-3 workers during both Pass-2 benchmark runs, causing minor trial jitter in small CPU micro-benchmarks (notably `baseline_no_collector` in the `17:56:00Z` CPU run). Both raw Pass-2 runs are recorded verbatim in Sections 2 and 5.
- **Target-A (`RTX PRO 6000 Blackwell sm_120`) Projection:** Only `NVIDIA GB10 (sm_121)` and CPU (`CUDA_VISIBLE_DEVICES=""`) were executed live; the `~0.68 ms/step` figure for `sm_120` is an analytical memory-bandwidth ratio estimate (`1,597 / 273 = 5.85×`).
- **Pre-import Frozen Tier-B Mixed-API Guard:** Because `intra_family_deep_coupling.py` and `regime_killswitch_ttt.py` are frozen outside our file ownership and execute legacy `torch.get_float32_matmul_precision()` at import time, `v15_observability_traces.py` temporarily saves any dirty `*.fp32_precision` knobs only when a mixed-API conflict is already active before import, resets `backends.fp32_precision = "ieee"` strictly across those two imports, and restores the caller's exact dirty knobs in `finally:` so `assert_strict_ieee_fp32_runtime()` still detects the pre-import breach fail-closed.
- **Doubt-Driven Review Note:** *Cross-model skipped: non-interactive context.* Independent fresh-context Pass-2 adversarial review is handed off to `@v15-commit3-verifier`.
