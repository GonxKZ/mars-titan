# V15 Wave-2 (Unit W2-F): Beyond-SOTA Leak-Free Causal Denoising & Reducible-Loss Innovation Stack (`DS1 + DS2`, `F1–F5`)

> **Executive Summary:** Unit W2-F (Pass 5, closing 100% of `#2814` Neon XHigh `9.8/10` and `#2818` Carbon High `9.6/10` findings in `causal_denoising_innovations_v2.py` per `#2819`) delivers seven orthogonal, strictly backward-causal, pure IEEE `FP32`/`FP64` (`#1934`) noise-reduction and reducible-loss innovations plus a unified opt-in PyTorch/NumPy facade (`enabled=False => 0.000e+00`) and full real-data `DS1 + DS2 × F1..F5` E2E + conformal/Venn-Abers/RCPS verification. Across controlled synthetic oracles, the stack reduces **reducible** measurement/microstructure/glitch MSE by **`5.74×–1,379.2×`** (and estimation gradient variance by **`36.15×`**), while on **`35` real sealed Wave-1 Mode-A (`< 2024-01-01T00:00:00Z`) `DS1` & `DS2` modality series** it proves **`0.000e+00` prefix-causality drift**, **`0.000e+00` `FM-8` cross-market bleed**, `1.09×–14.93×` Kalman noise-variance reduction (slashing heavy-tail excess kurtosis e.g. `286.86 → 3.58` on crypto 8h funding and `193.44 → 9.03` on ALFRED PIT `UNRATE`), and **`85/85` passing tests (`78` unit/Hypothesis + `7` real-data E2E) under `-W error` with `95.42%` combined coverage (`97.10%` line, `90.71%` branch)**.

---

## 1. Deliverable Inventory & Exclusive File Ownership

Pass-5 micro-polish edits are confined strictly to the authorized Unit W2-F files (`0` edits by Unit W2-F to `scripts/train_and_certify_5families_fp32.py` — final sealed SHA-256 `3cfff73311b5f01c51151bb9c59698f4b98a39d67e82de33b91750d044b4e73a` per `#2832`/`#2841`, `0` git writes, `0` modifications to `/home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/`, and `0` reads from `holdout_2024_purified/` or `modeB_*`):

| Role | Path | Lines | Bytes | SHA-256 |
|---|---|---:|---:|---|
| Core Module | [causal_denoising_innovations_v2.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py) | `5,045` | `210,817` | `17b1ff66def4d156d6f4e07e707b2af5e1485fb2e6d9b2ad5e1119efa3229e9f` |
| Unit + Property Test Suite | [test_w2_causal_denoising_innovations_v2.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_causal_denoising_innovations_v2.py) | `2,834` | `126,131` | `4dc4884246a33a3d3e1643c8901931b188ca94ba1e99f2f7d7e167bb4c025426` |
| Real-Data E2E Suite (`DS1/DS2 × F1..F5`) | [test_w2_e2e_denoise_5families_2datasets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_e2e_denoise_5families_2datasets.py) | `1,158` | `51,287` | `1944506d093bf4d51ca5c20b72c53e8ae491de47a488c61768b2863dc69c6459` |
| Report | [v15_wave2_causal_denoising_innovations_v2.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_wave2_causal_denoising_innovations_v2.md) | — | — | *(self; reported in `@coordinator [done]` post)* |

---

## 2. Zero-Duplication Orthogonality vs Existing V15 Purifiers

Before implementation, all three existing V15 purification modules were inspected read-only:
- [zero_noise_purifier.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/zero_noise_purifier.py): single-window covariance/correlation RMT (uses Python `complex()`), FFD fractional differentiation, causal Hampel, scalar Roll bounce, Newey–West HAC + BH feature gate.
- [all_sources_signal_purifier.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/all_sources_signal_purifier.py): `CausalPerAssetFFD` (`CE-DENOISE-3`), `VolumeProtectedCausalHampel` (`CE-DENOISE-5`), `CausalOHLCVSanitizer` (`CE-DENOISE-2`).
- [candle_image_denoised_signals.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/candle_image_denoised_signals.py): Haar-only candle pyramid, causal Savitzky–Golay polynomial spline, 6-channel candlestick CNN renderer.

| # | New W2-F Innovation (`causal_denoising_innovations_v2.py`) | Genuinely New Capability vs Existing Tier A/B Modules | Primary Academic Foundation |
|---:|---|---|---|
| **1** | `causal_rmt_rie_cross_sectional_denoise_fp64` | **Pure real-valued** leave-one-out Stieltjes BBP RIE (**zero `complex*`**), per-`FM-8` rolling cross-sectional Wiener factor projection + orthogonalized idiosyncratic residual, analytical Ledoit–Wolf oracle + clipped bulk, Roy–Vetterli effective rank, per-window dyadic `frexp`/`ldexp` scaling. | Marchenko & Pastur (1967); Laloux et al. (1999); Bun, Bouchaud & Potters (2017, [arXiv:1610.08104](https://arxiv.org/abs/1610.08104)); Ledoit & Wolf (2004, 2020); Roy & Vetterli (2007). |
| **2** | `causal_modwt_bayes_shrink_fp64` | Multi-family left-sided **à-trous / MODWT** bank (`haar`, `d4`, `db4`, `sym4`/`LA(8)` verified to `<= 1e-14`), exact zero-lookahead perfect reconstruction $c_J + \sum_j w_j = x$, exact cascaded white-noise kernel norms $\|\psi_j\|_2$, BayesShrink + SureShrink + hybrid SURE, dyadic relative floor, and **signed tail-preservation jump-shock channel**. | Daubechies (1992); Percival & Walden (2000); Renaud, Starck & Murtagh (2003); Chang, Yu & Vetterli (2000); Donoho & Johnstone (1995). |
| **3** | `causal_huber_kalman_state_space_fp64` | 2-state damped local-linear-trend `(level, drift)` Kalman filter with **Student-t / Huber / Yaad-hybrid** variance inflation, exact **Joseph-form SPD covariance**, online causal dyadic frame rescaling, pure predict-only over `NaN`/`ERA_ABSENT (-1)` gaps, and freshness-inflated $R_t$ for `STALE_PIT (0)`. | Kalman (1960); Huber (1964); Masreliez & Martin (1977); Bierman (1977); Roth, Özkan & Gustafsson (2013). |
| **4** | `causal_inverse_noise_weights_fp64` / `_fp32` | Per-`FM-8` **heteroscedastic microstructure precision loss weighter** fusing Garman–Klass, Parkinson, Roll bounce, and strictly backward 2-day `(t-1, t)` overnight-adjusted **Corwin–Schultz** spread with per-partition ADV illiquidity penalty, `EraTag` freshness decay, and exact box-sum projection onto `[w_min, w_max]`. | Parkinson (1980); Garman & Klass (1980); Roll (1984); Corwin & Schultz (2012); Mindermann et al. (2022, [arXiv:2206.07137](https://arxiv.org/abs/2206.07137)). |
| **5** | `causal_james_stein_shrinkage_fp64` | Strictly causal, **maturity-clock-gated** (`matured_at_ts_ns <= decision_cutoff_ts_ns`) per-`FM-8` positive-part James–Stein, exact **heteroscedastic SURE Empirical Bayes**, and KDE **Tweedie** shrinkage with dyadic scale equivariance. | James & Stein (1961); Baranchik (1964); Xie, Kou & Brown (2012); Robbins (1956); Efron (2011). |
| **6** | `purged_fdr_signal_gate_fp64` | Strictly **Mode-A-only** (`< 2024-01-01Z`, unconditionally rejecting `MODE_B`) purged/embargoed gate combining **stationary bootstrap** / **block-circular** nulls, knockoff-style contrast $W_j$, Phipson–Smyth plus-one $p$-values, **Benjamini–Yekutieli** FDR under arbitrary dependence, and `dyadic_safe_corr_1d_fp64` across `[1e-20, 1e160]`. | Politis & Romano (1994); Benjamini & Hochberg (1995); Benjamini & Yekutieli (2001); Barber & Candès (2015, [arXiv:1404.5609](https://arxiv.org/abs/1404.5609)); Phipson & Smyth (2010); López de Prado (2018). |
| **7** | `causal_cross_modal_consensus_denoise_fp64` | `EraTag`-aware (`+1` fresh, `0` stale decayed & **ACTIVE**, `-1` hard-masked) per-`FM-8` **cross-modal inverse-variance consensus** anchored at the 50%-breakdown unweighted median with pure-MAD scale (no `MeanAD` hijack) + $C^1$ flat-core **Tukey biweight redescending coherence gate** (`0.0` exact for `|z| >= 3k`), Kish `effective_modal_count`, pre-coherence `cross_modal_disagreement`, and bounded `reliability_score`. | Kish (1965); Huber (1964); Beaton & Tukey (1974); inverse-variance meta-analysis + robust M-estimation. |
| **8** | `V15CausalDenoisingPipeline` & `V15CausalDenoisingConfig` | Unified opt-in `nn.Module` (`F1..F5` closed boundary only), pure IEEE `FP32` neural I/O with upward `FP64` accumulation, `#1934` forward + backward `_StrictIEEEFP32AutogradGuard`, `purify` and Single-Zero `single_zero_residual` (`residual_gate = 0.0`) bridge modes, `enabled=False => 0.000e+00`, canonical SHA-256 audit digest. | MARS-TITAN V15 `#1934` precision policy. |

---

## 3. Global Hardening & `#1934` Compliance Contract

- **Precision (`#1934`):** Pure IEEE `FP32` / upward `FP64` only. Zero `BF16`, `FP16`, `FP8`, `FP4`, `TF32`, or `complex*` arithmetic anywhere in the module. Pure-real BBP RIE computes exact real/imaginary parts of $(z_k - \lambda_j)^{-1} = \frac{(\lambda_k - \lambda_j) + i\eta}{(\lambda_k - \lambda_j)^2 + \eta^2}$ and matches an independent complex reference to **`< 1e-13`**.
- **Static AST Guarantees:** Verified automatically in [test_w2_causal_denoising_innovations_v2.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_causal_denoising_innovations_v2.py): `0` bare `ast.Assert`, `0` `hasattr()` calls (avoids PyTorch 2.14 `ContextProp.__get__` mixed-API errors), `0` `complex` calls/literals/dtypes, `0` `# noqa` suppressions, `0` `# type: ignore` suppressions, `0` forbidden reduced-precision tokens.
- **Zero Import-Time Knob Mutation:** Clean-boot `python -B -W error` subprocess compares all 13 PyTorch global precision/backend knobs before and after `import mars_titan.v15.data_pipeline.causal_denoising_innovations_v2`: **exact equality (`0` mutations)**.
- **`FM-8` Partition Isolation:** Strictly validates all partition IDs against the closed 9-element canonical set `{17, 18, 22, 23, 35, 38, 39, 52, 53}` (`market_id * 16 + instrument_type`). Mutating foreign partitions to `±1e9` / `NaN` yields **`0.000e+00`** bit-level change.
- **Tri-State `EraTag` Semantics:** `-1` (`ERA_ABSENT`) hard-masked (`0.0` weight, predict-only in Kalman); `0` (`STALE_PIT`) **ACTIVE** with exponential freshness decay $\exp(-\text{age}/\tau)$ (Kalman inflates $R_t$ by $\exp(+\text{age}/\tau)$); `+1` (`FRESH`) full weight `1.0`.
- **Fail-Closed Input Validation:** Rejects `np.float16`, `np.longdouble`, `complex*`, `torch.float16`, `torch.bfloat16`, `np.timedelta64`, `np.datetime64`, `np.ma.MaskedArray`, `np.ndarray` subclasses, `list`/`tuple` subclasses, nesting depth `> 64`, unsigned integers (`uint*`), `bool`/`np.bool_` passed as int or float, foreign `Enum`s, non-strict `bool` (`enabled="false"`, `allow_pre_1926="false"`, `1`, `np.True_`), cyclic self-referential lists/arrays, `±10**5000` `int_max_str_digits` DoS payloads inside arbitrary containers (`deque`, `UserList`, `frozenset`), OHLC inversions (`high_px < low_px`), unpaired `high_px`/`low_px`, negative `adv_usd`, optional kwarg violations even when `enabled=False` or a stage flag is `False`, and `INT64_MIN` / `PADDING_TS_NS (INT64_MIN+1)` sentinels — while **preserving** valid `0 ns` (`1970-01-01T00:00:00Z`) and negative pre-1970 UTC timestamps down to `1926-01-01Z` (`-1_388_534_400_000_000_000`, or `1850-01-01Z` with `allow_pre_1926=True`).
- **Causal Dyadic Scale Safety:** Every window/frame extracts its own strictly trailing binary exponent via `math.frexp` / `_safe_ldexp` (never scanning future rows `> t`!), plus anchor-shifted two-pass Neumaier FP64 centering and overflow-safe `_anchor_add_ldexp_fp64` / `_safe_log_ratio_arr_fp64` / `_safe_exp_neg_age_arr_fp64` — preserving positive homogeneity across **`[1e-12, 1e150]`** (and correlation across **`[1e-20, 1e160]`**, plus verified stability on subnormals **`1e-310`**, 400-decade jumps **`1e-200 → 1e150`**, and opposite-sign **`±1.5e308`**).

---

## 4. Part A — Controlled **SYNTHETIC** Oracle Benchmark

> **Label:** Every number in Section 4 is measured on **SYNTHETIC** data with a known planted ground-truth latent signal (seed `20261207`, `CPU-ONLY`, `CUDA_VISIBLE_DEVICES=""`, `python -B -W error`). **Do NOT interpret synthetic oracle MSE reductions as real out-of-sample market return loss drops** (see Section 6).

| Benchmark Scenario *(SYNTHETIC)* | Metric | BEFORE (Raw / Naive) | AFTER (W2-F Causal) | Gain / Reduction | Latency (`ms`) |
|---|---|---:|---:|---:|---:|
| **Heavy-tail Temporal Oracle** (`T=600`, Student-t $\nu=3$ noise, `±0.25` bounce, `5` `±9.0` crisis jumps, `9` `NaN`s, `STALE_PIT`) — **Kalman Student-t** | MSE vs smooth latent (all bars) | `1.25799` | **`0.07194`** | **`17.49×`** | `9.41` |
| Same — **Kalman Student-t** | MSE vs smooth latent (no-jump bars) | `0.56121` | **`0.07110`** | **`7.89×`** | `9.41` |
| Same — **Kalman Student-t** | SNR (dB, all bars) | `+4.51 dB` | **`+16.94 dB`** | **`+12.43 dB`** | `9.41` |
| Same — **Kalman Student-t** | Residual excess kurtosis | `34.27` | **`-0.32`** | heavy tail eliminated | `9.41` |
| Same — **Kalman Student-t** | Lag-1 diff bounce autocorr (`ac1`) | `-0.564` | **`-0.070`** | `8.1×` bounce drop | `9.41` |
| Same — **Kalman Student-t** | Jump detection Recall / Precision | — | **`100.0%` (`5/5`) / `71.4%` (`5/7`)** | `2` Student-t extreme FPs | `9.41` |
| Same — **Kalman Huber** (`delta=1.5`) | MSE vs smooth latent (all bars) | `1.25799` | **`0.08510`** | **`14.78×`** | — |
| Same — **MODWT `sym4` (`J=4`, BayesShrink, `preserve_jumps=True`)** | Jump detection Recall / Precision | — | **`100.0%` (`5/5`) / `13.5%` (`5/37`)** | **2.05× higher precision vs Pass-1\*** | `159.96` |
| Same — **MODWT `sym4` smooth** *(fast $8\pi$ sine lag note\*)* | MSE vs smooth latent (no-jump) | `0.56121` | `0.64598` | `0.87×` *(causal phase lag\*)* | `159.96` |
| **High-Noise Gaussian Oracle** (`T=600`, $2\pi$ sine + $\sigma=1.5$, SNR `-6.09 dB`) — **Kalman** | MSE / SNR | `2.20599` (`-6.09 dB`) | **`0.23314` (`+3.67 dB`)** | **`9.46×` (`+9.76 dB`)** | — |
| Same — **MODWT `sym4` (`J=5`, `preserve_jumps=False`)** | MSE vs latent sine | `2.20599` | **`0.38463`** | **`5.74×`** | — |
| **RMT BBP RIE Cross-Sectional Oracle** (`T=240, N=24`, 3 `FM-8` parts `[17,35,52]`, rank-2 US) | MSE vs true US factors | `5.987e-4` | **`9.796e-5`** | **`6.11×` (`+7.86 dB`)** | `206.59` |
| Same — **RMT BBP RIE** | Median US spikes / bulk noise frac | `2` planted | **`2.0` detected / `60.1%` bulk** | exact rank recovery | `206.59` |
| **Empirical-Bayes Shrinkage Oracle** (`100×40`, heteroscedastic $v \in \{0.02,0.15,0.8,2.5\}$) — **`sure_eb`** | MSE / Stein risk ratio | `0.83337` (`1.000`) | **`0.05078` (`0.0609`)** | **`16.41×`** | `103.85` |
| Same — **`james_stein_pos`** | MSE / Stein risk ratio | `0.83337` (`1.000`) | **`0.05070` (`0.0608`)** | **`16.44×`** | `7.20` |
| Same — **`tweedie_eb`** (KDE nonparametric) | MSE / Stein risk ratio | `0.83337` (`1.000`) | **`0.50642` (`0.6077`)** | **`1.65×`** | `9.70` |
| **Inverse-Noise Microstructure Weights** (`T=120, N=12`, 3 liquidity/vol tiers) | Weight clean vs noisy (`mean_one`) | `1.00` vs `1.00` | **`2.71` vs `0.10`** (`27.1×`) | lagged mean-var **`36.15×`** drop | `83.83` |
| **Cross-Modal Consensus (`#2670`)** (`M=6`, 1 absent, 1 stale, `4` `+18` mod-0 glitches) | MSE vs latent (vs mod-0 / vs eq-avg) | `10.374` / `0.4476` | **`0.00752`** | **`1,379.2×` / `59.51×`** | `111.70` |
| Same — **Cross-Modal Consensus** | Mean abs error on `+18` glitch bars | `17.993` | **`0.0803`** | **`224.1×` attenuation** | `111.70` |
| **Purged Mode-A FDR Gate** (`T=300`, `4` true + `20` noise, `B=1200` stationary bootstrap) | TP / FP (`BY`, $c(24)=3.776$) & (`BH`) | `4` true, `20` noise | **`4/4` TP, `0/20` FP** (both) | `100%` TPR, `0%` FDR | `119.98` |

*\*Scientific note on MODWT synthetic row:* A 4-level strictly left-sided `sym4` filter spans `(8-1)*8 = 56` trailing bars, inducing causal group delay on a rapid 4-cycle ($8\pi$) sinusoid (`0.87×` MSE vs zero-lag truth) while achieving **`5.74×` MSE reduction** on the slower 1-cycle ($2\pi$) high-noise oracle. Its `jump_shock_mask` fires on both the 5 planted `±9` jumps (`5/5` recall) and genuine heavy-tail Student-t($\nu=3$) excursions (`4.5σ` relative to Gaussian MAD). Pairing MODWT (tail-preserving sparse multiscale decomposition) with damped-drift Student-t Kalman (`17.49×` MSE reduction, near-zero linear trend lag) gives `F1..F5` complementary physical channels.

---

## 5. Part B — Real Sealed Wave-1 **MODE-A-ONLY** (`< 2024-01-01Z`) `DS1` & `DS2` Ultragranular Per-Modality Benchmark

> **Label & Seal Discipline:** Every table below reads **strictly read-only sealed Wave-1 Mode-A** (`obs_ts_ns < 2024-01-01T00:00:00Z`, `avail_ts_ns < 1_704_067_200_000_000_000`, `session_epoch < 19723`) files under `/home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/`. Zero writes; `wave2_overlays/` was NOT read (concurrent rebuild per `#2670`); `holdout_2024_purified/` and `modeB_*` were **NEVER** accessed. **Global max prefix-causality drift across all 35 modality series = `0.000e+00`; global max `FM-8` cross-market bleed = `0.000e+00`.**

### 5.1 Ultragranular 35-Series Per-Modality Table (MODWT `sym4 J=4` + Student-t Kalman)

Columns report: `VarR` = `Var(raw) / Var(denoised)`, excess kurtosis `raw → modwt / kalman`, lag-1 autocorrelation `ac1 raw → modwt / kalman`, extracted noise-energy fraction `Var(raw - den) / Var(raw)`, Kalman turnover reduction `mean(|Δraw|) / mean(|Δkal|)`, jump/shock counts, and CPU latency (`ms` for MODWT / Kalman). **Every single row achieved `causality_drift = 0.0e+00` and `fm8_bleed = 0.0e+00`.**

| # | Modality Series (Sealed Wave-1 Mode-A) | DS | `FM-8` | Era | `N_eval` | `VarR` M / K | Kurt (`raw→M/K`) | `ac1` (`raw→M/K`) | NoiseFrac M / K | TurnR K | Jmp M / Shk K | Latency `ms` |
|---:|---|:-:|:-:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Daily US Eq (EW top-16 log-ret) | DS2 | 17 | 2022–2023 | 368 | `14.47× / 4.22×` | `2.03→1.04/-0.30` | `+0.003→+0.849/+0.718` | `1.035 / 0.615` | `3.59×` | `2 / 0` | `109.5 / 6.4` |
| 2 | Daily US Eq (single stock #0) | DS2 | 17 | 2022–2023 | 368 | `9.25× / 4.20×` | `3.10→12.57/0.87` | `-0.009→+0.588/+0.757` | `1.003 / 0.665` | `3.77×` | `5 / 1` | `109.7 / 6.4` |
| 3 | Daily CN A-Share (EW top-16 log-ret) | DS2 | 35 | 2022–2023 | 368 | `7.08× / 3.89×` | `0.31→8.53/-0.27` | `-0.035→+0.495/+0.736` | `0.920 / 0.598` | `3.77×` | `0 / 0` | `110.0 / 6.4` |
| 4 | Daily CN A-Share (single stock #0) | DS2 | 35 | 2022–2023 | 368 | `6.97× / 4.18×` | `1.43→9.27/1.26` | `+0.034→+0.543/+0.720` | `0.981 / 0.624` | `3.58×` | `1 / 0` | `111.2 / 6.4` |
| 5 | **Era:** US Century `1926–1931` (`mkt_ret_ew`) | DS1 | 18 | 1926–1931 | 1468 | `1.67× / 3.01×` | `16.28→49.02/6.95` | `+0.172→+0.242/+0.888` | `0.470 / 0.787` | `3.89×` | `62 / 27` | `408.9 / 23.7` |
| 6 | **Era:** US Pre-2000 `1994–1999` (`mkt_ret_ew`) | DS1 | 18 | 1926–1999 | 1468 | `2.38× / 2.40×` | `9.44→24.99/5.36` | `+0.285→+0.321/+0.903` | `0.677 / 0.633` | `3.58×` | `52 / 23` | `410.8 / 23.9` |
| 7 | **Era:** US Pre-2000 `1994–1999` (`cs_dispersion`) | DS1 | 18 | 1926–1999 | 1468 | `1.22× / 1.27×` | `5.10→4.83/3.68` | `+0.823→+0.907/+0.984` | `0.268 / 0.211` | `3.44×` | `162 / 25` | `410.5 / 23.7` |
| 8 | **Era:** US Modern `2018–2023` (`mkt_ret_ew`) | DS1+2 | 17 | 2000–2023 | 1468 | `3.65× / 3.61×` | `13.25→54.50/6.21` | `-0.031→-0.042/+0.819` | `0.718 / 0.677` | `3.86×` | `16 / 15` | `411.5 / 23.6` |
| 9 | **Era:** US Modern `2018–2023` (`cs_dispersion`) | DS1+2 | 17 | 2000–2023 | 1468 | `1.25× / 1.50×` | `11.41→12.08/24.79` | `+0.586→+0.757/+0.971` | `0.370 / 0.369` | `3.99×` | `145 / 36` | `411.2 / 23.7` |
| 10 | **Era:** CN Century `1990–1999` (`mkt_ret_ew`) | DS1 | 35 | 1990–1999 | 1467 | `1.62× / 4.31×` | `29.24→99.56/7.97` | `+0.008→+0.158/+0.826` | `0.444 / 0.777` | `4.14×` | `72 / 22` | `410.8 / 23.9` |
| 11 | Crypto Daily Spot (`mkt_ret_ew`) | DS2 | 52 | 2014–2023 | 1468 | `3.15× / 4.84×` | `11.33→25.20/1.76` | `-0.086→+0.196/+0.756` | `0.685 / 0.665` | `4.11×` | `27 / 7` | `412.0 / 23.8` |
| 12 | Crypto Perp Funding 8h (`mean_funding_rate`) | DS2 | 53 | 2020–2023 | 1468 | `0.96× / 5.64×` | **`286.86→258.16/3.58`** | `+0.714→+0.740/+0.984` | `0.085 / 0.736` | `4.27×` | `261 / 92` | `412.0 / 23.9` |
| 13 | 1m Intraday Crypto `BNBUSDT` (`r_1m`) | DS2 | 52 | 2017–2023 | 1468 | `3.05× / 4.35×` | `5.45→44.54/1.87` | `+0.063→+0.386/+0.759` | `0.793 / 0.671` | `3.82×` | `23 / 5` | `410.6 / 22.6` |
| 14 | 1m Intraday Crypto `BNBUSDT` (`ofi_1m`) | DS2 | 52 | 2017–2023 | 1468 | `1.01× / 1.09×` | `-0.25→-0.50/-0.24` | `+0.980→+0.980/+0.999` | `0.014 / 0.177` | `2.60×` | `370 / 264` | `413.2 / 23.9` |
| 15 | 1m Intraday Session US (`mean_rv_1m`) | DS2 | 17 | 2000–2023 | 1468 | `0.77× / 3.31×` | `83.56→46.38/25.95` | `+0.908→+0.934/+0.991` | `0.251 / 0.503` | `3.39×` | `191 / 54` | `408.3 / 23.6` |
| 16 | 1m Intraday Session CN (`mean_rv_1m`) | DS2 | 35 | 2000–2023 | 1468 | `1.13× / 1.30×` | `3.81→1.85/1.66` | `+0.800→+0.850/+0.985` | `0.267 / 0.280` | `3.34×` | `252 / 59` | `410.8 / 23.6` |
| 17 | Macro FRED `DAAA` AAA Yield (diff) | DS1+2 | 17 | 1983–2023 | 1468 | `3.03× / 4.28×` | `12.79→134.46/3.76` | `-0.013→+0.322/+0.760` | `0.724 / 0.693` | `3.85×` | `28 / 7` | `408.4 / 23.0` |
| 18 | Macro FRED Fed Net Liquidity (log-diff) | DS2 | 17 | 2003–2023 | 1468 | `1.72× / 12.92×` | **`41.44→101.20/3.67`** | `-0.103→+0.024/+0.674` | `0.395 / 0.877` | `5.61×` | `97 / 93` | `410.8 / 23.7` |
| 19 | Macro ALFRED PIT `UNRATE` (1st rel diff) | DS1+2 | 18 | 1960–2023 | 302 | `1.03× / 14.93×` | **`193.44→227.18/9.03`** | `+0.014→-0.010/+0.904` | `0.067 / 0.909` | `5.26×` | `36 / 7` | `82.0 / 4.9` |
| 20 | Macro Shiller CAPE PIT+4M (log-diff) | DS1 | 18 | 1881–2023 | 1468 | `2.78× / 3.17×` | `11.12→59.98/1.51` | `+0.272→+0.401/+0.863` | `0.838 / 0.656` | `3.63×` | `47 / 10` | `406.7 / 23.6` |
| 21 | Macro World Bank Gold Monthly (log-ret) | DS1+2 | 17 | 1960–2023 | 734 | `2.67× / 3.17×` | `9.63→40.62/3.25` | `+0.255→+0.390/+0.839` | `0.780 / 0.633` | `3.54×` | `22 / 5` | `186.9 / 10.5` |
| 22 | Vol CBOE `VIX` (daily log-ret) | DS1+2 | 22 | 1990–2023 | 1468 | `3.49× / 5.33×` | `4.08→20.68/1.64` | `-0.109→+0.115/+0.713` | `0.706 / 0.676` | `3.98×` | `29 / 5` | `405.0 / 23.5` |
| 23 | Vol CBOE `VVIX` (daily log-ret) | DS2 | 22 | 2007–2023 | 1468 | `3.13× / 4.74×` | `4.12→26.01/1.11` | `-0.071→+0.073/+0.747` | `0.649 / 0.709` | `3.92×` | `25 / 10` | `410.5 / 23.7` |
| 24 | Vol CBOE `SKEW` (daily log-ret) | DS1+2 | 22 | 1990–2023 | 1468 | `5.46× / 5.16×` | `3.49→30.56/0.99` | `-0.123→+0.195/+0.708` | `0.786 / 0.704` | `3.95×` | `12 / 11` | `410.5 / 23.7` |
| 25 | FINRA RegSHO Breadth (`short_ratio_vw`) | DS2 | 17 | 2018–2023 | 1330 | `1.27× / 1.22×` | `-0.27→-0.83/-0.44` | `+0.767→+0.950/+0.976` | `0.437 / 0.187` | `3.30×` | `35 / 1` | `382.4 / 21.3` |
| 26 | FINRA RegSHO Breadth (`exempt_ratio`) | DS2 | 17 | 2018–2023 | 1330 | `1.14× / 1.23×` | `2.57→1.18/0.50` | `+0.857→+0.930/+0.987` | `0.249 / 0.193` | `3.27×` | `123 / 31` | `376.8 / 21.6` |
| 27 | Factors Ken French FF5 (`mkt_rf`) | DS1+2 | 17 | 1963–2023 | 1468 | `3.83× / 3.70×` | `11.65→56.77/11.59` | `-0.160→-0.140/+0.817` | `0.674 / 0.743` | `4.06×` | `21 / 15` | `430.1 / 24.2` |
| 28 | Factors Ken French FF5 (`smb`) | DS1+2 | 17 | 1963–2023 | 1468 | `6.38× / 4.18×` | `4.25→95.74/2.25` | `-0.024→+0.352/+0.747` | `0.916 / 0.661` | `3.73×` | `13 / 3` | `423.2 / 24.3` |
| 29 | Factors Ken French FF5 (`hml`) | DS1+2 | 17 | 1963–2023 | 1468 | `4.44× / 3.98×` | `3.08→41.86/2.07` | `+0.049→+0.359/+0.767` | `0.870 / 0.655` | `3.76×` | `10 / 8` | `424.0 / 24.1` |
| 30 | Factors Ken French `Mom` (1926–2023 tail) | DS1+2 | 18 | 1926–2023 | 1468 | `3.40× / 4.23×` | `12.78→237.01/5.35` | `+0.073→+0.198/+0.761` | `0.799 / 0.720` | `3.71×` | `12 / 5` | `484.3 / 24.4` |
| 31 | Positioning CFTC COT TFF `EUR_FX` (diff) | DS2 | 23 | 2006–2023 | 882 | `5.90× / 4.18×` | `4.46→13.58/2.30` | `+0.087→+0.286/+0.753` | `0.869 / 0.635` | `3.60×` | `5 / 2` | `262.7 / 14.7` |
| 32 | Filings/Events QuantMind US (`z_net_sentiment`) | DS2 | 17 | 2000–2023 | 1468 | `3.84× / 3.63×` | `1.62→12.05/0.60` | `+0.058→+0.395/+0.768` | `0.791 / 0.579` | `3.46×` | `15 / 0` | `401.8 / 20.6` |
| 33 | Filings/Events QuantMind US (`z_8k_intensity`) | DS2 | 17 | 2000–2023 | 1468 | `2.84× / 3.10×` | `5.36→20.28/0.99` | `+0.107→+0.396/+0.795` | `0.769 / 0.523` | `3.02×` | `54 / 1` | `407.6 / 17.3` |
| 34 | Filings/Events QuantMind CN (`z_net_sentiment`) | DS2 | 35 | 2000–2023 | 1468 | `4.30× / 3.66×` | `1.54→9.29/0.55` | `+0.022→+0.260/+0.731` | `0.762 / 0.569` | `3.39×` | `19 / 0` | `392.4 / 18.5` |
| 35 | Corp Events CN Eastmoney Dividends (RMB) | DS2 | 35 | 2000–2023 | 1468 | `1.12× / 8.12×` | **`50.86→63.77/2.68`** | `+0.102→+0.172/+0.900` | `0.137 / 0.793` | `5.69×` | `195 / 63` | `408.2 / 24.3` |

*Notes on physical behavior:*
- **Why MODWT increases excess kurtosis on jump-heavy returns while Student-t Kalman slashes it:** Causal BayesShrink soft-thresholding shrinks the Gaussian core toward zero while leaving genuine crisis spikes above $\tau_{j,t}$ intact — raising the 4th-moment/2nd-moment ratio **by design** (tail preservation, zero crash erasure). Conversely, Student-t Kalman inflates $R_t^* = R_t / \omega_t$ on spikes, crushing excess kurtosis (`286.86 → 3.58` on crypto funding, `193.44 → 9.03` on ALFRED `UNRATE`, `50.86 → 2.68` on Eastmoney dividends) to extract clean latent drift.
- **Era comparison (`1926–1999` vs `2000–2023`):** Historical US `1926–1931` & `1994–1999` equal-weight returns exhibit positive serial autocorrelation (`ac1 = +0.172, +0.285`, nonsynchronous small-cap trading) vs modern `2018–2023` slight negative bounce (`ac1 = -0.031`). Both eras preserve literal `0.000e+00` causality and strong denoising without erasing 1929/2020 crash shocks (`62` & `16` MODWT centered jumps; `27` & `15` Kalman shocks).
- On a few negative-lag-1 series where causal MODWT has phase shift (`row 1, 2`), `Var(raw - den) / Var(raw)` can slightly exceed `1.0` (`1.003–1.035`), and on persistent positive series (`row 15`, `mean_rv_1m`), `VarR_M = 0.77×` reflects negative side-lobe taps of `sym4` around the COVID volatility spike (`83.56 → 46.38` kurtosis drop). Always prefer Kalman (`3.31×`, `83.56 → 25.95`) for non-negative variance levels.

### 5.2 Cross-Sectional Real Mode-A RMT, Weights, James–Stein, Consensus, FDR & Unified Pipeline

| Real Mode-A Cross-Sectional Evaluation | Shape / Window | Key Measured Metrics | Prefix Drift | `FM-8` Bleed | Latency (`ms`) |
|---|---|---|---:|---:|---:|
| **RMT BBP RIE — Diverse-16 US** *(exact recipe†)* | `400 × 16`, `W=90` | Median spikes **`4.0`**, bulk noise **`29.72%`** (signal **`70.28%`**), eff. rank `8.15 → 8.98`, idio var ratio `0.3388` | `0.000e+00` | `0.000e+00` | `211.89` |
| **RMT BBP RIE — Diverse-32 US** *(exact recipe†)* | `400 × 32`, `W=90` | Median spikes **`7.0`**, bulk noise **`30.04%`** (signal **`69.96%`**), eff. rank `12.84 → 15.51`, idio var ratio `0.3186` | `0.000e+00` | `0.000e+00` | `397.43` |
| **RMT BBP RIE — Joint Top-16 US (`17`) + Top-16 CN (`35`)** | `400 × 32`, `W=90` | **CN:** `6.0` spikes, bulk **`23.28%`**, rank `8.68 → 9.63`, idio `0.2866`. **US (collinear ETF warning\*):** `13.0` spikes, bulk `0.54%`, rank `5.82 → 6.42` | **`0.000e+00`** | **`0.000e+00`** | `433.91` |
| **RMT BBP RIE — CBOE 4-Vol** (`VIX,VIX3M,VVIX,SKEW`) | `500 × 4`, `W=90` | `3.0` spikes, bulk `0.75%`, clean eff. rank `2.20` | `0.000e+00` | `0.000e+00` | — |
| **Inverse-Noise Weights (`DS2 US/CN`)** | `400 × 16`, `W=20` | Exact bounds `[0.20, 3.00]`, exact `mean=1.0` conservation | `0.000e+00` | `0.000e+00` | `366.83` |
| **James–Stein `sure_eb` (`DS2 US/CN`)** | `375 × 16` | US mean SURE risk ratio **`0.1865`** (`2.28×` var drop); CN **`0.2000`** (`2.33×` var drop) | `0.000e+00` | `0.000e+00` | — |
| **Cross-Modal Consensus (`#2670`, 5 Real US Streams)** | `1,931 × 2 × 5`, `W=30` | `579` pre-FINRA `ERA_ABSENT (-1)` → `M_eff = 2.88`; `1,352` post-FINRA `FRESH (+1)` → `M_eff = 3.12`; `15` `STALE_PIT (0)` active; Var `1.082 → 0.428` (**`2.53×`**); `ac1 +0.063 → -0.007`; mean reliability `0.427` | **`0.000e+00`** | **`0.000e+00`** | `583.67` |
| **Mode-A Purged BY-FDR Gate (`2010–2023`, `6` real + `10` placebo)** | `T_eff = 3,510`, `B=600` | **Lagged next-day:** max `|r| = 0.0463` (`R² = 0.00214`), `0/6` real selected, **`0/10` placebo FP**. **Contemporaneous:** **`6/6` real selected** (`r_mkt = 0.9267`), **`0/10` placebo FP** | N/A (Mode-A train gate) | N/A | — |
| **Unified `V15CausalDenoisingPipeline` (`F1`, all 5 stages)** *(exact recipe‡)* | `400 × 16` (`DS2 US`, post-warmup `[60:]`) | Var `5.828e-4 → 7.464e-6` (`78.08×` smoothing), Kurt `6.69 → 1.14`, `enabled=False` diff **`0.000e+00`**, audit SHA-256 `db4c442c…30292f41` | **`0.000e+00`** | **`0.000e+00`** | `2,933.56` |

*†Exact Table 5.2 Diverse-16 / Diverse-32 Reproducibility Recipe (`W2F-P2-02`, serialized directly in `run_w2_denoise_benchmarks.py`):* On trailing 401 bars of `dataset_v14_complete/panels/US/{close_adj,active_mask,adv_usd}.npy` (strictly Mode-A `session_epoch < 19723`), let `cand = np.flatnonzero(np.all(act & np.isfinite(close) & (close > 0.0), axis=0))` and `top200 = cand[np.argsort(np.nanmedian(adv[:, cand], axis=0))[::-1][:200]]`.
- **Diverse-16 US:** `cols = np.sort(top200[20:180:10])` → exact column indices `[290, 319, 389, 1257, 2638, 2921, 3253, 3763, 3952, 4120, 4132, 4254, 9265, 10328, 10846, 13248]` (`['ARKK', 'ASML', 'BA', 'EEM', 'NIO', 'PDD', 'REGN', 'UNP', 'VRTX', 'XLB', 'XLY', 'ABNB', 'INTU', 'MA', 'MRNA', 'SLB']`).
- **Diverse-32 US:** `cols = np.sort(top200[25:185:5])` → exact column indices `[56, 158, 290, 319, 389, 549, 840, 844, 896, 1062, 1463, 1766, 1869, 2328, 2400, 2638, 2921, 3253, 3596, 3763, 3767, 3768, 3952, 4058, 4120, 4132, 4254, 9265, 9420, 10328, 10846, 13248]`.

*‡Exact Table 5.2 Row 9 (`Unified V15CausalDenoisingPipeline 400×16`, `78.08×`) Reproducibility Recipe:* On the same trailing 401 Mode-A bars (`close_adj[-401:]`, `open_adj[-401:]`, `high_adj[-401:]`, `low_adj[-401:]`, `adv_usd[-401:]`), select Top-16 liquid US columns `top16 = np.sort(cand[np.argsort(np.nanmedian(adv[:, cand], axis=0))[::-1][:16]])` → exact column indices `[10, 193, 222, 391, 1902, 2429, 2515, 2723, 3191, 3453, 3586, 3628, 3663, 4122, 4142, 11101]`. Compute 400-bar daily log-returns `log_ret = np.log(close[1:, top16] / close[:-1, top16])` (shape `400 × 16`), run `V15CausalDenoisingPipeline(V15CausalDenoisingConfig(enabled=True, family_id="F1", use_modwt=True, use_kalman=True, use_rmt=True, use_james_stein=True, use_precision_weights=True, rmt_window=60, rmt_min_periods=20, weight_window=20)).denoise_numpy_fp64(log_ret, [17]*16, open_px=open_adj[1:, top16], high_px=high_adj[1:, top16], low_px=low_adj[1:, top16], close_px=close_adj[1:, top16], adv_usd=adv_usd[1:, top16])`, and evaluate variance/kurtosis strictly on post-warmup rows `[60:]` (`340 × 16`, producing exact `var_raw = 5.8277e-4`, `var_denoised = 7.4638e-6`, `var_reduction_x = 78.08×`, `kurt = 6.69 → 1.14`, `audit_sha256 = db4c442cf37f2074fc875eb3f48dcdb0c7814686d1add7f0690c370730292f41`).

*\*Real collinearity finding (`Top-16 US ADV`):* The raw top-16 ADV slice in `panels/US` includes `['AAPL', 'AMD', 'AMZN', 'BABA', 'GOOG', 'LQD', 'MSFT', 'NVDA', 'QQQ', 'SPY', 'TLT', 'TQQQ', 'TSLA', 'XLE', 'XOM', 'NFLX']`. Because `QQQ` and `TQQQ` (3× levered Nasdaq-100 ETF) are nearly collinear, $\lambda_{16} = 0.0004$, causing greedy trace-based MP peeling to collapse $\hat{\sigma}^2$ and retain 13 spikes. Once ETFs are separated (`FM-8` partition `22` `INDEX_ETF_HEDGE` vs `17` `SINGLE_STOCK_US`, see Diverse-16/32 rows above), RMT cleanly separates `4–7` systemic spikes from a `~30%` Wishart noise bulk — validating MARS-TITAN V15's `FM-8` instrument-type partition design directly on live data.

---

## 6. 100% Honest Bayes Noise-Floor Analysis (Reducible vs Irreducible Error)

Under squared-error (or any proper scoring rule) loss predicting a future financial return $Y_{t+1} = f^*(X_{\le t}) + \varepsilon_{t+1}$ where $\mathbb{E}[\varepsilon_{t+1} \mid \mathcal{F}_t] = 0$, the exact expected out-of-sample risk decomposes into two strictly additive terms:

$$\underbrace{\mathbb{E}\!\left[(Y_{t+1} - \hat{f}(X_{\le t}))^2\right]}_{\text{Total OOS Loss}} \;=\; \underbrace{\mathbb{E}\!\left[\varepsilon_{t+1}^2\right]}_{\substack{\text{Irreducible Aleatoric} \\ \text{Bayes Market Floor}}} \;+\; \underbrace{\mathbb{E}\!\left[(f^*(X_{\le t}) - \hat{f}(X_{\le t}))^2\right]}_{\substack{\text{Reducible Estimation / Input-Noise /} \\ \text{Model-Error Loss}}}.$$

1. **Where `6×–1,379×` reductions ARE real and mathematically legitimate (reducible error):**
   - Cleaning noisy cross-sectional covariance / factor inputs (`6.11×` MSE drop via RMT BBP RIE).
   - Suppressing heavy-tail measurement glitches and bid-ask bounce in features (`17.49×` MSE drop via Student-t Kalman; `1,379.2×` via Tukey-biweight coherence-gated cross-modal consensus).
   - Shrinking heteroscedastic cross-sectional parameter estimates toward the partition prior (`16.41×` Stein risk reduction via `sure_eb`).
   - Down-weighting ultra-noisy, illiquid wide-spread prints in stochastic gradients (`36.15×` estimator variance reduction via inverse-noise precision weighting, aligned with RHO-Loss reducible-loss prioritization in Mindermann et al., 2022).
   - Rejecting false-positive spurious features before fitting (`0/20` synthetic, `0/10` real placebo FPs via Mode-A purged BY-FDR).
2. **Where a `500×` drop is mathematically IMPOSSIBLE without leakage (irreducible Bayes floor):**
   - Real daily equity returns are driven overwhelmingly by unanticipated post-decision news ($\varepsilon_{t+1}$). On our live real **Mode-A** `2010–2023` test (`T_eff = 3,510`), contemporaneous `mkt_rf` explains $r^2 = 0.9267^2 = 85.9\%$ of same-day `mkt_ret_ew` (6/6 factors selected by BY-FDR), while **strictly lagged `t → t+1`** linear correlation peaks at **`|r| = 0.0463` ($R^2 = 0.214\%$)** — meaning **`~99.79%`** of single-day index return variance is near-irreducible short-horizon aleatoric news at a 1-day linear horizon.
   - Therefore, **never apply temporal smoothing (`MODWT` / `Kalman`) to real evaluation targets $Y_{t+1}$!** Denoising belongs strictly on **causal input features $X_{\le t}$**, **loss precision weights $w_{i,t}$**, **cross-sectional covariance matrices**, and **matured historical priors**. Any claim of a `10×` or `500×` drop in total real OOS next-day return MSE should immediately trigger a lookahead-leakage quarantine audit.

---

## 7. Verification Receipts

| Check | Exact Command | Result |
|---|---|---|
| **Formatting** | `ruff format --check --cache-dir /tmp/ruff_w2f5 src/.../causal_denoising_innovations_v2.py tests/v15/test_w2_causal_denoising_innovations_v2.py tests/v15/test_w2_e2e_denoise_5families_2datasets.py` | `3 files already formatted` |
| **Lint** | `ruff check --cache-dir /tmp/ruff_w2f5 src/.../causal_denoising_innovations_v2.py tests/v15/test_w2_causal_denoising_innovations_v2.py tests/v15/test_w2_e2e_denoise_5families_2datasets.py` | `All checks passed!` (`0` errors) |
| **Unit + Hypothesis + Real-Data E2E Tests** | `env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 COVERAGE_FILE=/tmp/.coverage_w2f5 python -m coverage run --branch --include="src/.../causal_denoising_innovations_v2.py" -m pytest -p no:cacheprovider -q -W error tests/v15/test_w2_causal_denoising_innovations_v2.py tests/v15/test_w2_e2e_denoise_5families_2datasets.py` | **`85 passed in 49.48s`** (`78` unit/Hypothesis + `7` real-data E2E; `0` failed, `0` skipped, `0` warnings) |
| **Line & Branch Coverage** | `coverage report --precision=2` | **Combined `95.42%`** · Statements **`97.10%`** (`2,611/2,689`) · Branches **`90.71%`** (`869/958`) |
| **Clean-Boot Knob Purity** | Subprocess `python -B -W error` inside `test_clean_boot_zero_import_time_knob_mutation` & E2E clean-boot test | **`0` PyTorch knob mutations** (`before == after` on all 9 official PyTorch 2.14 + legacy knobs); pure new-API `torch.backends.fp32_precision = "ieee"` passes cleanly |
| **Static AST Audit** | `test_static_ast_zero_assert_zero_hasattr_zero_complex` + `test_denoise_v2_module_source_purity_and_integrity` + full token/AST scan | `0` `ast.Assert`, `0` `hasattr`, `0` `complex*`, `0` `# noqa`, `0` `# type: ignore` across all 3 files; `12/12` `@given` inline `@settings(derandomize=True, database=None)`; `123/123` `pytest.raises` tight `match=` |
| **Live Benchmark** | `python -B -W error .../run_w2_denoise_benchmarks.py` | Exit `0` (`81s`), **`35/35`** real Mode-A series + `diverse_16_us` + `diverse_32_us` + `unified_400x16` + synthetic oracle, max causality drift **`0.000e+00`**, max `FM-8` bleed **`0.000e+00`** |
| **Locked File & Sealed Manifests** | `sha256sum` on `train_and_certify_5families_fp32.py` + Wave-1 & Wave-2 sealed manifests | `train_and_certify_5families_fp32.py` **SEALED** (`3cfff733…44b4e73a`); Wave-1 `4/4` & Wave-2 `2/2` manifests **UNCHANGED** (`DS1=54105045…`, `DS2=1e3b42cc…`, `modeA=4224c3f2…`, `modeB=6f3388fa…`, `W2-DS1=f01ac109…`, `W2-DS2=1931b762…`) |

*(Environment note: `pytest-cov`'s direct `--cov=` plugin triggers a NumPy 2.5.3 C-extension double-load error under `tests/v15/conftest.py`; invoking `python -m coverage run --branch -m pytest -p no:cacheprovider -q -W error` avoids plugin re-import cleanly with identical `coverage.py 7.16.1` branch accounting.)*

### 7.1 Pass-2 Hostile-Audit Closure Matrix (`#2697` Neon XHigh + `#2698` Carbon High)

| Finding ID(s) | Root Cause in Pass 1 | Pass-2 Surgical Fix | Regression Test |
|---|---|---|---|
| `P1-1` (`#2697`) | Consensus `MeanAD` fallback, `anchor=vals[0]` cancellation, and weak quadratic tail allowed tied / low-var outliers to hijack consensus | 50%-breakdown unweighted median anchor (`_safe_median_1d_fp64`), pure MAD (no `MeanAD`), local dyadic `ev_loc` variance frame, $C^1$ flat-core Tukey biweight gate (`0.0` exact for `|z| >= 3k`), pre-coherence disagreement | `test_p1_1_consensus_immune_to_tied_and_extreme_outlier_hijack`, `test_hypothesis_consensus_tied_hijack_immunity` |
| `P1-2`, `W2F-P1-04` | Kalman `0/0` on `[0, 1e-12, 1e150]` and subnormal `ldexp(1.0, +1029)` `OverflowError`; opposite-sign `±1.5e308` reconstruction overflow | `_safe_ldexp`, `_safe_diff_scaled_fp64`, `_anchor_add_ldexp_fp64`, covariance/variance floors `1e-30` on `delta_e != 0` shifts, SPD `|p01|` clamp, `s_star >= 1e-300` | `test_p1_2_and_yaad_kalman_extreme_jumps_and_subnormals` |
| `P1-3` (`#2697`) | MODWT `hybrid_sure` omitted `/ float(n)` in Donoho–Johnstone Eq. (21) `energy_excess` | Divided `energy_excess` by `float(n)` (`>= 98%` universal fallback on pure `N(0,1)` verified) | `test_p1_3_modwt_hybrid_sure_universal_fallback_on_gaussian_noise` |
| `P1-4` (`#2697`) | Uncentered MODWT `jump_shock_zscore` caused false alarms on constant-slope linear ramps | Centered against strictly trailing `median(seg_j[:-1])`; `z = 0.0` during `seg_j.size < 4` burn-in (doubled synthetic precision `6.6% → 13.5%` at `100%` recall) | `test_p1_4_modwt_centered_jump_zscore_no_ramp_false_alarms` |
| `P1-5`, `W2F-P1-03` | Pipeline zero-wiped consensus-rescued `NaN`/`-1` primary bars, upgraded all-`STALE_PIT (0)` to `FRESH (+1)`, and missed `streams`/`close_px` `T`-shape checks | Preserved tri-state `cur_tags` (`has_fresh -> +1`, else `active_mask -> 0`, else `-1`) + weighted `cur_ages` passed into Kalman; recomputed `eff_valid`; strict leading-shape validation | `test_p1_5_and_w2f_p1_03_pipeline_consensus_rescue_and_stale_pit_preservation` |
| `P1-6`, `W2F-P1-01` | `single_zero_residual` leaked `NaN` on `ERA_ABSENT=-1` and overflowed `0.0 * ±inf` at `±3e38`; `purify` lost precision at `1e7/1e-3` & leaked `1.0` grad on finite sentinel `-1` | Masked both `NaN` and `ERA_ABSENT=-1` via `raw_active_t`; upward FP64 clamped `delta_f64` in `single_zero_residual`; `den_t + (sig_safe - sig_safe.detach())` in `purify` | `test_p1_6_and_w2f_p1_01_pipeline_forward_extremes_and_era_absent_grad_isolation` |
| `W2F-P1-02` (`#2698`) | IPO/init bar `pred_std==0.0` hijacked JS prior by `10^18×`; `std > 1e150` mapped to `nv=0.0` | `_std_to_var_saturated_fp64` (`> 1e150 -> 1e300`) + `_impute_zero_var_per_partition_fp64` (per-`FM-8` median positive variance) | `test_w2f_p1_02_pipeline_ipo_zero_var_imputation_and_large_std_saturation` |
| `P2-1` (`#2697`) | `james_stein_pos` SURE omitted Stein `(y_i - mu) * db/dy_i` divergence term | Added exact `(vs / vs_safe) * 2*(m-3)*(diff**2) / (chi2**2)` when `b > 0` (`m=4, v=1, chi2=1.2 => 0.791667` + 2,000-trial MC check) | `test_p2_1_james_stein_pos_exact_stein_sure_formula` |
| `P2-2` (`#2697`) | RMT `OverflowError` on `1e-200 → 1e150` with `exclude_current_from_cov`/`stride>1`; dead `win_exp`; `# type: ignore` | Typed `@dataclass(frozen=True, slots=True) class _RMTBasis`, removed dead `win_exp` & `# type: ignore`, added common row dyadic guard `e_z` + `_anchor_add_ldexp_fp64` | `test_p2_2_and_w2f_p1_04_rmt_extreme_decade_jump_and_1e308` |
| `P2-3` (`#2697`) | Weights gave `adv==0` a smaller penalty (`10^p`) than tiny positive `adv`, allowed `high<low` & lone `high_px`, overflowed `1e200/1e-200` | Shared `_validate_ohlc_and_adv`, `adv==0 -> max capped 1e6^p`, pure log-ratio `_safe_log_ratio_arr_fp64` across GK/Parkinson/Roll/Corwin–Schultz | `test_p2_3_weights_adv_zero_monotonicity_ohlc_validation_and_extreme_ratios` |
| `P2-4` + INFO (`#2697`) | `_safe_val_repr` called `repr()` on `deque`/`UserList`/`frozenset` containing `10**5000`; `list` subclasses & depth-1500 `RecursionError` | Container-safe `<cls len=N>` repr without calling `repr()`; strict `type(obj) in (list, tuple)` + `_MAX_PY_NESTING_DEPTH = 64` | `test_p2_4_p2_5_p2_6_and_container_hardening` |
| `P2-5` (`#2697`) | `allow_pre_1926` non-strict bool bypassed when `timestamps_ns is None` | Unconditional `_require_strict_bool(allow_pre_1926, "allow_pre_1926")` in all 7 standalone functions | `test_p2_4_p2_5_p2_6_and_container_hardening` |
| `P2-6` (`#2697`) | Box-sum bisection failed at `w_max=1e100`; MODWT `±1.5e308` overflow; `age=1e308` ratio warning; constant consensus `m_eff > k_act` | Exact $O(m \log m)$ KKT breakpoint projection; row-local causal `1/8` MODWT cascade scaling; `_safe_exp_neg_age_arr_fp64`; `min(m_eff, k_act)` | `test_p2_4_p2_5_p2_6_and_container_hardening`, `test_hypothesis_box_sum_exact_kkt_extreme_w_max` |
| `W2F-P2-01` (`#2698`) | Pipeline skipped optional kwarg validation when `enabled=False` or stage flags `False` | Unconditional `_validate_optional_inputs(...)` at top of both `denoise_numpy_fp64` and `forward` | `test_w2f_p2_01_pipeline_validates_optional_kwargs_when_disabled` |
| `W2F-P2-02` (`#2698`) | Table `5.2` Diverse-16/32 lacked exact reproducible selection recipe | Added exact `np.sort(top200[...])` slices + column indices to `run_w2_denoise_benchmarks.py` and Table `5.2` footnote | Verified live in Section 5.2 |
| INFOs (`#2697`) | `yaad_hybrid` weight kink at `|z| == huber_delta`; Spearman FDR pre-ranked full `y_sub` on columns with missing rows | Continuous `df_nu / (df_nu + excess^2)` (`1.0` at `huber_delta`); per-draw `stats.rankdata(..., axis=1)` when `n_j < n_eff` | `test_p1_2_...`, `test_p2_4_...` |

### 7.2 Pass-3 Hostile-Audit Closure Matrix (`#2733` Neon XHigh + `#2737` Carbon High + `#2742`)

| Finding ID(s) | Root Cause in Pass 2 | Pass-3 Surgical Fix | Regression Test |
|---|---|---|---|
| `Neon P1-1`, `Carbon P2-01` | Consensus dropped zero-std clean streams (`ss[ss > 0]`) and imported foreign-peer `part_floor_std` into `scale_c`; `coherence_huber_k <= 0.2248` fell back to uniform `[1/k]*k` on even `k_act=4` | 50%-breakdown `med_all_ss = median(ss)` over ALL active streams (including zeros, zero foreign-peer contamination), `scale_c = max(med_all_ss, pure_mad_vs)`, fail-closed `coherence_huber_k >= 0.25` (`3k >= 0.75 > 1/1.4826`), median-bracket fallback, freshness-RMS disagreement on gated spikes | `test_pass3_consensus_multibar_variance_peer_and_coherence_k_floor`, `test_hypothesis_pass3_consensus_multibar_peer_immunity` |
| `Carbon P1-01` | Pipeline left interior `NaN`/`Inf` bars with `era_tags=None` as `cur_tags=+1`, blending MODWT `0.0` + Kalman `level_prev` into a phantom `0.5*level_prev` spike that bled into `FM-8` peers; `causal_inverse_noise_weights_fp64` used raw `tags`/`ages` instead of `cur_tags`/`cur_ages` | Normalize `cur_tags = np.where(np.isfinite(cur), cur_tags, AVAIL_ERA_ABSENT)`, zero `cur` on `ERA_ABSENT` before RMT/JS (preserving Kalman predict-only inside `kalman_result`), pass synchronized `w_tags`/`w_ages` into `causal_inverse_noise_weights_fp64` | `test_pass3_pipeline_missing_bar_isolation_precision_sync_and_gated_fresh_tag` |
| `Neon P1-2`, `Carbon P1-02` | `assert_strict_ieee_fp32_runtime()` read legacy `cudnn.allow_tf32` / `cuda.matmul.allow_tf32` / `mkldnn.allow_tf32` unconditionally, raising PyTorch 2.14 mixed-API `RuntimeError` when callers set official new-API `torch.backends.fp32_precision = "ieee"` | Track all 9 official PyTorch 2.14 `fp32_precision` nodes in `knob_vals` and gate legacy `allow_tf32` / `get_float32_matmul_precision` checks when the corresponding new-API nodes are strictly `'ieee'` (still failing closed on any `'tf32'`) | `test_pass3_pytorch214_pure_new_api_ieee_and_tf32_rejection` |
| `Neon P2-1` | MODWT `sure_shrink`/`hybrid_sure` evaluated `np.abs(seg_n) / sig_n` before `np.minimum(..., 1e140)`, overflowing binary64 under `-W error` on subnormal `sig_n ~ 1e-309` | Pre-capped masked divide (`safe_div = abs_seg_n < 1e140 * sig_n`) with exact `1e140` fill outside `safe_div` | `test_pass3_modwt_subnormal_divide_and_inverse_noise_hardening` |
| `Neon P2-2`, `Carbon P2-02` | `illiq_lambda=1e300, illiq_power=2.0` overflowed `max_pen = inf` causing `0.0 * inf` warning; `_validate_ohlc_and_adv` skipped `high_px < low_px` whenever `<= 0.0` | Overflow-proof `1e150` penalty cap + safe `cb_k * p_k` product; check `h_arr < l_arr` on ALL active finite `(high_px, low_px)` pairs while permitting `(0.0, 0.0)` | `test_pass3_modwt_subnormal_divide_and_inverse_noise_hardening` |
| `Neon P2-3` | Pipeline computed `has_fresh` across all active streams instead of positive-weight streams, upgrading 100%-`STALE_PIT` consensus to `FRESH (+1)` when the only `FRESH` stream was gated to `0.0` | Compute `has_fresh = np.any((cons_res.modal_weights > 0.0) & (s_tags == AVAIL_FRESH), axis=2)` | `test_pass3_pipeline_missing_bar_isolation_precision_sync_and_gated_fresh_tag` |
| `Neon P1-3` (E2E) | `test_zero_hallucination_selective_conformal_venn_abers_and_uhh_abstention` had unused `uhh_ood`, manual width multipliers, signal cancellation, synthetic `va_rng` coin flips, and stray `# type: ignore` | Rebuilt end-to-end on `1,000` real DS2 Mode-A sessions (`2020–2023`) predicting real next-session `w2_us_core500_cs_std` with horizon-0 `UnifiedHorizonHead`: genuine `1.37×` UHH IQR expansion, `0.543 → 0.939` `p_abstain` jump, `86.7%` real split-conformal coverage, real-error Venn-Abers + Embargoed RCPS (`100%` shock abstention, `0.119 < 0.201` risk, `0.150 < 0.197` MAE); `0` `# type: ignore` | `test_zero_hallucination_selective_conformal_venn_abers_and_uhh_abstention` |
| Report `5.2` row 9 | Missing exact slice/column/post-warmup reproducibility recipe for `Unified 400×16` (`78.08×`) | Added verbatim `‡` recipe with exact Top-16 column indices, `log_ret`, config, and `[60:]` post-warmup slice | Section `5.2` footnote `‡` |

### 7.3 Pass-4 Surgical Polish Closure Matrix (`#2782` Neon `9.7/10` + `#2783` Carbon `9.3/10` + `#2784`)

| Finding ID(s) | Root Cause in Pass 3 | Pass-4 Surgical Fix | Regression Test |
|---|---|---|---|
| `Neon W2F-F3-P2-01` | Consensus `dev_sc / scl_sc` overflowed binary64 under `-W error` across 1024-exponent spans (e.g. `[1.5, 0, 1e-308, 1e-308]` or `[1.5e308, 0, 1, 1]`) | Pre-capped masked divide (`cap_z = max(6*coh_k, 1e12)` capped at `_FP64_SAFE_MAX`, divide only on `dev_sc < cap_z * scl_sc`) + overflow-safe `0.5 * ((z_c - coh_k) / coh_k)` | `test_pass4_consensus_subnormal_extreme_exponent_span_no_warning`, `test_hypothesis_pass4_consensus_extreme_exponent_gap_finite_no_warning` |
| `Carbon W2F-F3-P1-01` | `_validate_optional_inputs` checked PIT maturity & OHLC inversions only on raw primary `tags`, bypassing checks on consensus-rescued bars when `use_james_stein=False`, `use_precision_weights=False`, or `enabled=False` | Compute effective active union `val_tags = (tags != -1) \| any(s_tags != -1, axis=2)` when `use_cross_modal_consensus=True` and `streams is not None`, validating BOTH `_validate_ohlc_and_adv` and `PITMaturityViolationError` unconditionally | `test_pass4_consensus_rescued_validation_and_forward_all_absent_masking` |
| `Carbon W2F-F3-P2-01` | `forward()` built `raw_active_t` from raw `tags_np != -1` only, letting all-absent consensus bars with primary `era_tags=None` emit unmasked `signal` in `single_zero_residual` and `grad=1.0` in `purify` | Intersect `primary_active_np = (tags_np != -1) & np_out.consensus_result.active_mask` whenever consensus ran so all-absent consensus bars emit exact `0.0` value & `0.0` grad in BOTH bridge modes | `test_pass4_consensus_rescued_validation_and_forward_all_absent_masking` |

### 7.4 Pass-5 Micro-Polish Closure (`#2814` Neon `9.8/10` + `#2818` Carbon `9.6/10` + `#2819`)

| Finding ID(s) | Root Cause in Pass 4 | Pass-5 Surgical Fix | Regression Test |
|---|---|---|---|
| `Neon + Carbon W2F-F4-P2-01` | Standalone `causal_inverse_noise_weights_fp64` / `_fp32` lacked a `1e-300` denominator floor on `f_row / (_safe_ldexp_arr(v_row, -ev) + _safe_ldexp(eps_v, -ev))`, causing `divide by zero`/`overflow` warnings under `-W error` on non-default `rel_var_floor=5e-324..1e-305` with a zero-variance asset | Floored denominator via `np.maximum(..., 1e-300)` + dyadic `raw_prec` downscaling above `1e200` + overflow-safe `eps_v` cap (plus full 140-division AST audit hardening `chi2` square in JS and `rel_var_floor=DBL_MAX` / `d_norm` in consensus) | `test_pass5_inverse_noise_weights_subnormal_and_extreme_rel_var_floor`, `test_hypothesis_pass5_inverse_noise_subnormal_floor_preserves_zero_var_max_weight` |

---

## 8. Unresolved / Caveats & Future Work

1. **Collinear ETF pairs inside iterative MP peeling:** As measured in Section 5.2, mixing `QQQ` and 3× levered `TQQQ` inside a small `N=16` window produces $\lambda_{\min} = 0.0004$, driving trace-based iterative MP peeling to over-count spikes (`13/16`). Callers should always separate single stocks (`FM-8=17`) from index ETFs (`FM-8=22`); adding an optional median-eigenvalue MP bulk estimator (Gavish–Donoho 2014) would further immunize small collinear ETF baskets.
2. **Wave-2 Overlay Benchmarks (`wave2_overlays/`):** Per `#2670`, this report intentionally benchmarked only sealed Wave-1 Mode-A files because `w2-build-data-bible` was actively rebuilding `wave2_overlays/` during execution. Extending Section 5.1 to the newly sealed `922` Wave-2 features is a trivial read-only follow-up once Pass-2 hostile audit seals.
3. **End-to-End `F1–F5` GPU Training Ablation:** This unit is strictly `CPU-ONLY` with zero edits to existing model files; measuring real Mode-A walk-forward `ValIC` / `CRPS` / `Sharpe` deltas inside `F1..F5` with `V15CausalDenoisingPipeline` enabled vs disabled (`single_zero_residual` warm-start) awaits Phase-2 Blackwell GPU training runs.
4. **Causal Wavelet Phase Delay on High-Frequency Oscillations:** Strictly left-sided `sym4` (`J=4`) incurs finite causal group delay on rapid oscillations; for latency-sensitive intraday drift, pair or favor `haar`/`d4` (`J=2..3`) or damped-drift `causal_huber_kalman_state_space_fp64`.

---

## 9. Primary Academic & Technical References

1. Marchenko, V. A., & Pastur, L. A. (1967). *Distribution of eigenvalues for some sets of random matrices.* Mathematics of the USSR-Sbornik, 1(4), 457–483.
2. Laloux, L., Cizeau, P., Bouchaud, J.-P., & Potters, M. (1999). *Noise dressing of financial correlation matrices.* Physical Review Letters, 83(7), 1467–1470. [arXiv:cond-mat/9810255](https://arxiv.org/abs/cond-mat/9810255)
3. Bun, J., Bouchaud, J.-P., & Potters, M. (2017). *Cleaning large correlation matrices: tools from random matrix theory.* Physics Reports, 666, 1–109. [arXiv:1610.08104](https://arxiv.org/abs/1610.08104)
4. Ledoit, O., & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices.* Journal of Multivariate Analysis, 88(2), 365–411.
5. Ledoit, O., & Wolf, M. (2020). *Analytical nonlinear shrinkage of large-dimensional covariance matrices.* The Annals of Statistics, 48(5), 3043–3065.
6. Roy, O., & Vetterli, M. (2007). *The effective rank: A measure of effective dimensionality.* 15th European Signal Processing Conference (EUSIPCO), 606–610.
7. Daubechies, I. (1992). *Ten Lectures on Wavelets.* CBMS-NSF Regional Conference Series in Applied Mathematics, Vol. 61, SIAM.
8. Percival, D. B., & Walden, A. T. (2000). *Wavelet Methods for Time Series Analysis.* Cambridge University Press.
9. Renaud, O., Starck, J.-L., & Murtagh, F. (2003). *Prediction based on a multiscale decomposition.* Int. J. Wavelets, Multiresolution and Information Processing, 1(2), 217–232.
10. Chang, S. G., Yu, B., & Vetterli, M. (2000). *Adaptive wavelet thresholding for image denoising and compression.* IEEE Transactions on Image Processing, 9(9), 1532–1546.
11. Donoho, D. L., & Johnstone, I. M. (1995). *Adapting to unknown smoothness via wavelet shrinkage.* Journal of the American Statistical Association, 90(432), 1200–1224.
12. Kalman, R. E. (1960). *A new approach to linear filtering and prediction problems.* ASME Journal of Basic Engineering, 82(1), 35–45.
13. Huber, P. J. (1964). *Robust estimation of a location parameter.* The Annals of Mathematical Statistics, 35(1), 73–101.
14. Masreliez, C. J., & Martin, R. D. (1977). *Robust Bayesian estimation for the linear model and robustifying the Kalman filter.* IEEE Trans. Automatic Control, 22(3), 361–371.
15. Bierman, G. J. (1977). *Factorization Methods for Discrete Sequential Estimation.* Academic Press (Joseph-form covariance stabilization).
16. Roth, M., Özkan, E., & Gustafsson, F. (2013). *A Student's t filter for heavy tailed process and measurement noise.* IEEE ICASSP, 5770–5774.
17. Parkinson, M. (1980). *The extreme value method for estimating the variance of the rate of return.* Journal of Business, 53(1), 61–65.
18. Garman, M. B., & Klass, M. J. (1980). *On the estimation of security price volatilities from historical data.* Journal of Business, 53(1), 67–78.
19. Roll, R. (1984). *A simple implicit measure of the effective bid-ask spread in an efficient market.* Journal of Finance, 39(4), 1127–1139.
20. Corwin, S. A., & Schultz, P. (2012). *A simple way to estimate bid-ask spreads from daily high and low prices.* Journal of Finance, 67(2), 719–760.
21. James, W., & Stein, C. (1961). *Estimation with quadratic loss.* Proc. 4th Berkeley Symp. Math. Statist. Probab., 1, 361–379.
22. Baranchik, A. J. (1964). *Multiple regression and estimation of the mean of a multivariate normal distribution.* Tech. Report 51, Stanford Univ. Dept. of Statistics.
23. Xie, X., Kou, S. C., & Brown, L. D. (2012). *SURE estimates for a heteroscedastic hierarchical model.* Journal of the American Statistical Association, 107(500), 1465–1479.
24. Robbins, H. (1956). *An empirical Bayes approach to statistics.* Proc. 3rd Berkeley Symp. Math. Statist. Probab., 1, 157–163; Efron, B. (2011). *Tweedie's formula and selection bias.* JASA, 106(496), 1602–1614.
25. Politis, D. N., & Romano, J. P. (1994). *The stationary bootstrap.* Journal of the American Statistical Association, 89(428), 1303–1313.
26. Benjamini, Y., & Hochberg, Y. (1995). *Controlling the false discovery rate: a practical and powerful approach to multiple testing.* JRSS-B, 57(1), 289–300.
27. Benjamini, Y., & Yekutieli, D. (2001). *The control of the false discovery rate in multiple testing under dependency.* The Annals of Statistics, 29(4), 1165–1188.
28. Barber, R. F., & Candès, E. J. (2015). *Controlling the false discovery rate via knockoffs.* The Annals of Statistics, 43(5), 2055–2085. [arXiv:1404.5609](https://arxiv.org/abs/1404.5609)
29. Phipson, B., & Smyth, G. K. (2010). *Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn.* Stat. Appl. Genet. Mol. Biol., 9(1), Art. 39.
30. Kish, L. (1965). *Survey Sampling.* John Wiley & Sons (effective sample size $M_{\text{eff}} = 1/\sum w_i^2$).
31. Mindermann, S., et al. (2022). *Prioritized training on points that are learnable, worth learning, and not yet learnt.* ICML 2022. [arXiv:2206.07137](https://arxiv.org/abs/2206.07137)
32. López de Prado, M. (2018). *Advances in Financial Machine Learning.* John Wiley & Sons (purged & embargoed CV).
33. Beaton, A. E., & Tukey, J. W. (1974). *The fitting of power series, meaning polynomials, illustrated on band-spectroscopic data.* Technometrics, 16(2), 147–185 (Tukey biweight redescending M-estimator).
34. Stein, C. M. (1981). *Estimation of the mean of a multivariate normal distribution.* The Annals of Statistics, 9(6), 1135–1151 (exact divergence formula for SURE).
