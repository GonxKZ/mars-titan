# MARS-TITAN V15 — Formal Invariants, Algebraic Proofs & Bug-to-Property Ledger (Tier A + Tier B)

> **Executive Summary:** Across **44** non-`__init__` V15 production modules under `src/mars_titan/v15/` (**34** directly imported and exercised across Tier A and Tier B), we extracted **33 explicit and implicit mathematical invariants** spanning clock algebra, canonical 62-bit asset identity, hard FM-8 / causal isolation, exact rational / floating-point arithmetic conservation, and execution / cryptographic soundness, backed by formal algebraic proof sketches and **31 non-vacuous deterministic `hypothesis` (`derandomize=True`) universal property suites** in [test_v15_formal_invariants_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_formal_invariants_properties.py). Active adversarial shrinking exposed **23 genuine production counterexamples** across 5 waves (`9` Wave-1, `5` Wave-2, `3` Wave-3, `4` Wave-4, `2` Wave-5) — including 50–60% box-neutrality collapse at `±1e20`, `NaN` overflow in `smooth_prox_l1_impact32`, 33–58% coherent smooth-CVaR cash-translation violations under `2^48` shifts, `±1e100` outliers, `p_tail=1e-20`, wide-gap integer-split catastrophic cancellation, and `tau=1e308` constant-row `NaN`/`Inf`, multi-scale factor-neutralization Cholesky failure, and `WWZ26` / Shiryaev–Roberts subnormal/infinity crashes — **ALL 23/23 are CLOSED, permanently locked in regression properties across B4/B5/B6/Tier A, and independently verified (`31/31` PASS under `pytest -W error`)**.

---

## 0. Verification Methodology & Epistemic Boundaries

To prevent "test-only theater" and maintain strict separation between deductive certainty and bounded empirical stress testing, every invariant in this ledger is verified across four layers:

1. **Algebraic / Exact-Arithmetic Proof ($\mathbb{Z}, \mathbb{Q}, \mathbb{R}$, IEEE-754 binary64, SHA-256):** Closed-form proofs or constructive reductions established directly over the implemented equations (Knuth `TwoSum` / Dekker `TwoProd` error-free transformations in `fractions.Fraction`, Farkas Mutual Exclusion, Rockafellar–Uryasev order-statistic bracket bounds, KKT variational inequality, RFC 9162 domain-separated Merkle collision reduction, integer femto-NAV conservation).
2. **Non-Vacuous Deterministic Property Verification (`Hypothesis`, `derandomize=True`):** Automated adversarial input generation over extreme corners (`2^-1074` subnormals, `±1e300` / `±1e308`, `±2^52` binary64 ULP boundary shifts, `INT64_MIN` / `uint64` wrap boundaries, `±1e100` outliers, `p_tail = 1e-20`, `tau = 1e308`, `>64` non-contiguous corporate events, single-bit wire flips, permutations, and prefix extensions) in [test_v15_formal_invariants_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_formal_invariants_properties.py).
3. **Anti-Vacuousness & Inner-Leak Mutation Discipline:** All Single-Zero neural modules (`TemporalSSA`, `CrossSectionalSSA`, `OrthogonalRegimeMoERouter`, `V15IntraFamilyCoupling`, `DistributionalSpectralKellyHead`, `CausalSupplyChainMessagePasser`) have their terminal output projections (`w_out.weight`, `decision_score_w_out.weight`, `jepa_w_out.weight`, `trunk_w_out.weight`, `out_proj.weight`) deterministically activated via `_activate_terminal_weight(...)` with mandatory non-zero residual delta (`> 1e-4`) and active gradient (`> 1e-6`) preconditions BEFORE checking `0.000e+00` zero-bleed, prefix invariance, permutation equivariance, or `enabled=False` bypass. Market-neutral portfolio layers are differentiated via quadratic loss `(w**2).sum().backward()` (never `.sum().backward()`, which vanishes identically under $\sum w_i = 0$).
4. **Differential & Bit-Exact Oracles:** Exact cross-language C++20 ↔ Python full-state SHA-256 parity (`WorldStepperV3` and `V15MultiAgentNativeBridge`), exact `fractions.Fraction` / `Decimal` reference arithmetic, and analytic reference solvers (`DifferentiableMultiHorizonOWScheduler` ↔ `solve_fredholm_joint_kkt`).

**Scope & Commit Boundary:** This document and [test_v15_formal_invariants_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_formal_invariants_properties.py) belong cleanly to **Commit 2 (Tier B + Formal Proof Suite)** and keep Tier A Commit 1 untouched.

---

## 1. Pillar I — Time, Clock & Identity Algebra (`INV-T1` – `INV-T9`)

### `INV-T1` — Signed `int64` Epoch Closure `[1926-01-01Z, 2^62)` & Non-Aliasing
- **Modules:** [types.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/types.py), [horizon_labels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/horizon_labels.py), [unified_2dataset_tape.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/unified_2dataset_tape.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py).
- **Statement:** Let $\mathcal{T}_{\text{valid}} = [T_{\min}, 2^{62}) \cap \mathbb{Z}$ where $T_{\min} = -1{,}388{,}534{,}400 \times 10^9$ (`1926-01-01T00:00:00Z`). Every clock validator `assert_utc_ns_int64(t)` accepts $t$ if and only if $t$ is an exact signed integer in $\mathcal{T}_{\text{valid}}$, and strictly rejects:
  1. `INT64_MIN` ($-2^{63}$) and any $t < T_{\min}$ or $t \ge 2^{62}$;
  2. Unsigned integers (`np.uint64`, e.g., $2^{64}-1 \equiv -1 \pmod{2^{64}}$) before any narrowing cast;
  3. Booleans (`bool`, `np.bool_`), floating-point values (`NaN`, `±inf`, `100.9`), `np.timedelta64`, and foreign `Enum`/`IntEnum` subclasses.
- **Proof:** Because $2^{62} - T_{\min} \approx 6.00 \times 10^{18} < 2^{63} - 1 \approx 9.22 \times 10^{18}$, for every $t_1, t_2 \in \mathcal{T}_{\text{valid}}$, $t_2 - t_1 \in (-2^{63}, 2^{63}-1)$ NEVER overflows signed 64-bit arithmetic. Rejecting `bool`/`np.bool_`/`uint64`/`timedelta64`/floats prior to integer conversion prevents wraparound aliasing ($2^{64}-1 \mapsto -1$) and truncation aliasing. $\square$
- **Property Tests:** `test_prop_ta1_signed_int64_closure_and_non_aliasing`, `test_prop_ta2_overflow_free_monotonicity_across_1926_to_2023`.

### `INV-T2` — Overflow-Free Monotonicity Without Signed-Difference Wraparound
- **Modules:** [types.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/types.py), [ssa_temporal.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/ssa_temporal.py), [exact_math_py.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/exact_math_py.py).
- **Statement:** Monotonicity over an `int64` timestamp vector $t[0..n-1]$ MUST be checked via direct order comparison $t[i+1] \ge t[i]$ (strict: $t[i+1] > t[i]$), NEVER via `np.diff(t) >= 0`.
- **Proof:** For $a = 2^{62} + 1$ and $b = -2^{62} - 1$, mathematically $b < a$ (a backwards clock jump), yet in signed 64-bit modular arithmetic $(b - a) \bmod 2^{64} > 0$, causing `np.diff([a, b]) >= 0` to emit a false positive. Direct comparison `t[1:] >= t[:-1]` evaluates the exact total order on $[-2^{63}, 2^{63}-1]$ without overflow. $\square$
- **Property Test:** `test_prop_ta2_overflow_free_monotonicity_across_1926_to_2023`.

### `INV-T3` — Strict Bitemporal Causal Ordering
- **Modules:** [horizon_labels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/horizon_labels.py), [unified_2dataset_tape.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/unified_2dataset_tape.py), [market_physics_jepa.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/market_physics_jepa.py), [preopen_audit_ledger.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/preopen_audit_ledger.py).
- **Statement:** Every supervised sample and causal feature obeys the bitemporal chain:
  $$t_{\text{obs}} \le t_{\text{pub\_avail}} \le t_{\text{decision}} < t_{\text{exit}} \le t_{\text{label\_maturity}}.$$
  In cross-sample training/validation splits, a training sample $i$ is eligible for a fold whose earliest validation decision is $t_{\text{val}}$ ONLY IF $t_{\text{label\_maturity}}(i) \le t_{\text{val}}$ and $t_{\text{pub\_avail}}(i) \le t_{\text{train\_cutoff}}$ AND session embargo $s_{\text{val}} - s_i > \text{purge} + \text{embargo}$ holds.
- **Proof:** Any event published strictly after $t_{\text{decision}}$ lies outside the filtration $\mathcal{F}_{t_{\text{decision}}}$; any training label maturing after $t_{\text{val}}$ leaks post-$t_{\text{val}}$ outcomes into parameter estimation. Enforcing these inequalities across `HorizonLabelSpec`, `infer_horizon_maturity_mask_v15`, `validate_temporal_separation`, `PurgedScalerV15`, and `PurgedGBDTResidualTeacher` guarantees measurability w.r.t. $\mathcal{F}_{t_{\text{decision}}}$. $\square$
- **Property Test:** `test_prop_ta3_bitemporal_ordering_and_mode_a_full_window_closure`.

### `INV-T4` — Mode A Full-Window Pre-2024 Seal Closure (`< 2024-01-01T00:00:00Z`)
- **Modules:** [types.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/types.py), [horizon_labels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/horizon_labels.py), [intraday_1m_rescue.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/intraday_1m_rescue.py), [market_physics_jepa.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/market_physics_jepa.py), [preopen_audit_ledger.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/preopen_audit_ledger.py).
- **Statement:** Let $S_A = 1{,}704{,}067{,}200 \times 10^9$ (`2024-01-01T00:00:00Z`). Under `DataMode.MODE_A_PRE2024`, EVERY timestamp touching any bar, context, JEPA target end, label maturity, settlement, or commitment MUST satisfy strict $t < S_A$:
  - A `1m` US/CRYPTO `BAR_START` bar opened at $t_{\text{open}} = S_A - 60\text{s}$ (`2023-12-31T23:59:00Z`) completes at $t_{\text{avail}} = S_A \not< S_A$ and is excluded.
  - Every multi-horizon label $h \in \mathcal{H}_{12}$ and JEPA target block $[t_{\text{target\_start}}, t_{\text{target\_end}}]$ enforces $\max(t_{\text{decision}}, t_{\text{target\_end}}, t_{\text{label\_maturity}}) < S_A$.
- **Proof:** Requiring the supremum over all read and target endpoints to lie strictly below $S_A$ closes Mode A as a sub-$\sigma$-algebra of $\mathcal{F}_{S_A^-}$ with zero 2024 holdout breach. $\square$
- **Property Tests:** `test_prop_ta3_bitemporal_ordering_and_mode_a_full_window_closure`, `test_prop_ta8_intraday_1m_eastmoney_quantmind_causality`.

### `INV-T5` — Exchange-Calendar Landmarks, DST Transitions & Open-Session Non-Backdating
- **Modules:** [unified_2dataset_tape.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/unified_2dataset_tape.py), [ssa_temporal.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/ssa_temporal.py), [ssa_cross_sectional.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/ssa_cross_sectional.py), [narrative_surprise_fusion.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/narrative_surprise_fusion.py).
- **Statement:**
  1. Exchange calendars enforce exact historical landmarks: XNYS DST transitions (`America/New_York` 13:30Z vs 14:30Z open; 17:00Z/18:00Z early closes, e.g. `2023-11-24`), XSHG historical close shifts (1992 vs modern 15:00 CST = 07:00Z), and the pre-1996 options boundary (`obs_ts < 1996-01-01Z => options_presence == ERA_ABSENT`, rejecting `FRESH`).
  2. In `TemporalSSA` (with active non-zero `w_out`), open-session short leaves (`final_block_complete=False`) NEVER backdate when future sessions append (`0.000e+00` drift), `final_block_complete=True` without `session_ids` fails closed, and `CrossSectionalSSA` (with active `w_out`) excludes `INT64_MIN` (`NaT`) peers with literal `0.000e+00` drift.
- **Proof:** Exact calendar regime lookup maps each trading session bijectively to its UTC open/close instant; session-boundary masking inside `TemporalSSA` prevents open-session leaf completion from reading any key with `session_id > current_session` or `ts_avail == INT64_MIN`. $\square$
- **Property Tests:** `test_prop_ta5_exchange_calendar_landmarks_dst_and_early_closes`, `test_prop_ta6_open_session_leaf_non_backdating_and_int64_min_nat_exclusion`, `test_prop_iso8_dynamic_graph_dual_state_staggered_clock_and_surprise_quarantine`.

### `INV-T6` — Delayed-Maturity Future Payload Zero-Bleed & Monotonic Clock
- **Modules:** [regime_killswitch_ttt.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/regime_killswitch_ttt.py), [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py).
- **Statement:** For any online streaming controller (`RegimeShiftKillSwitch`, `CausalAdaHedgeFixedShareAggregator`, `ConformalDecisionEValueGovernor`), submitting an outcome with maturity $t_{\text{mat}} > t_0$ and arbitrary payload $y \in \mathbb{R} \cup \{\text{NaN}, \pm\infty, 10^{200}\}$ produces bit-identical state and decisions (`0.000e+00` drift) at every timestamp $t < t_{\text{mat}}$, and monotonic clocks reject any backward jump $t_{k+1} < t_k$.
- **Proof:** Immature payloads are held opaquely by reference in pending queues keyed by maturity/delivery timestamp and NEVER inspected before $t \ge \max(t_{\text{mat}}, t_{\text{delivered}})$, rendering every state transition $F_t$ algebraically independent of $\{y_j : t_{\text{mat}}(j) > t\}$. $\square$
- **Property Test:** `test_prop_ta7_immature_future_payload_zero_bleed_and_monotonic_clock`.

### `INV-T7` — Dual-State Self-Future Isolation, Staggered-Clock Reverse Precedence & Surprise Quarantine
- **Modules:** [dynamic_economic_graph.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/dynamic_economic_graph.py), [narrative_surprise_fusion.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/narrative_surprise_fusion.py).
- **Statement:**
  1. In `DynamicEconomicGraphV15`, lead-lag pair $(t-\ell, t)$ is admitted ONLY IF $t_{\text{avail}}(u, t-\ell) \le t_{\text{avail}}(v, t)$; when $t_{\text{avail}}(u, t-\ell) > t_{\text{avail}}(v, t)$ for all $t$, the pure lead-lag graph emits **0** directed edges $u \to v$.
  2. In `CausalSupplyChainMessagePasser` (with active non-zero `w_out`), perturbing a destination node's future source-side state (`avail > decision`) by arbitrary `future_shock` produces literal **`0.000e+00`** drift in destination output while valid causal edges transmit non-vacuous residual updates (`> 1e-4`), and future `dest_state_avail_ts_ns > decision_ts_ns` raises `ReverseTimeEdgeError` even when `enabled=False` (`P0-B3-1`).
  3. In `SurpriseResidualDecomposer.decompose_stream`, post-decision events (`arrival_ts_ns > decision_ts_ns`) carrying arbitrary `future_shock` are quarantined with `0.000e+00` drift (and raise when `reject_post_decision=True`).
- **Proof:** Point-wise temporal masking $M_{u\to v,\ell}(t) = \mathbb{1}[t_{\text{avail}}(u, t-\ell) \le t_{\text{avail}}(v, t)]$ forces $n_{\text{eff}} = 0$ under reverse precedence; validating destination clocks prior to both enabled and disabled return paths enforces strict dual-state separation. $\square$
- **Property Test:** `test_prop_iso8_dynamic_graph_dual_state_staggered_clock_and_surprise_quarantine`.

### `INV-T8` — Intraday `1m` Contractual Clock, Eastmoney Denylist & QuantMind Metric / UID Parity
- **Modules:** [intraday_1m_rescue.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/intraday_1m_rescue.py), [eastmoney_allowlist.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/eastmoney_allowlist.py), [quantmind_causal_v15.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/quantmind_causal_v15.py), [asset_uid.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/asset_uid.py).
- **Statement:**
  1. `bar_avail_ts_ns(market, ts_ns)` returns exact `ts_ns + 60_000_000_000` for `"US"` / `"CRYPTO"` (`BAR_START`) and exact `ts_ns` for `"CN"` (`BAR_END`).
  2. Eastmoney denylist (`match_denylist_reason`, `assert_no_lookahead_columns`) unconditionally rejects mutable/post-announcement outcome columns (`REPURPROGRESS`, `FINISHDATE`, `UPDATEDATE`, `ASSIGN_PROGRESS`, `D1_CLOSE_ADJCHRATE`, `EX_DIVIDEND_DAYS`).
  3. QuantMind 64-bit SimHash Hamming distance $d_H(x, y) = \operatorname{popcount}(x \oplus y)$ satisfies exact metric axioms ($d_H(x, x) = 0$, symmetry, exact bit-flip count), and `compute_event_asset_uid("US", "EQUITY_CS", "AAPL")` matches Tier A `build_equity_asset_descriptor("US", "AAPL").asset_uid == 0x1192001181e8213c` bit-for-bit.
- **Proof:** `popcount(x ^ y)` over $\{0,1\}^{64}$ is the exact $\ell_1$ Hamming metric; `compute_event_asset_uid` delegates directly to canonical Tier A UID construction. $\square$
- **Property Test:** `test_prop_ta8_intraday_1m_eastmoney_quantmind_causality`.

### `INV-T9` — 62-Bit Canonical Asset UID Grammar, Bijectivity & Delimiter Non-Aliasing
- **Modules:** [asset_uid.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/asset_uid.py).
- **Statement:** Every canonical asset UID computed by `compute_asset_uid` / `build_equity_asset_descriptor` / `build_crypto_asset_descriptor` / `AssetRegistryV15`:
  1. Lies strictly in $(0, 2^{62})$ (positive non-zero 62-bit integer, never colliding with `PADDING_ASSET_UID = 0` or signed `int64` sign bit);
  2. Is invariant to benign ticker casing/whitespace normalization while strictly separating distinct markets (`US_EQ` vs `CN_A`), distinct instrument types (`CRYPTO_SPOT` vs `CRYPTO_PERP`), and delimiter-injected preimages (length-prefixed / grammar-checked fields prevent `("AB", "C")` ↔ `("A", "BC")` collisions).
- **Proof:** Masking SHA-256 preimages with `ASSET_UID_MASK_62 = (1 << 62) - 1` (remapping `0 -> 1`) guarantees $u \in [1, 2^{62}-1]$; injecting canonical field grammars into `build_asset_uid_preimage` makes the preimage map injective, reducing UID collision resistance to SHA-256 truncation ($2^{-62}$). $\square$
- **Property Test:** `test_prop_ta4_asset_uid_canonical_grammar_bijection_and_62bit_closure`.

---

## 2. Pillar II — Isolation, Prefix & Equivariance Algebra (`INV-I1` – `INV-I8`)

### `INV-I1` — Hard FM-8 `(market_id, instrument_type)` Forward + Backward `0.000e+00` Zero-Bleed
- **Modules:** [ssa_cross_sectional.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/ssa_cross_sectional.py), [regime_killswitch_ttt.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/regime_killswitch_ttt.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py).
- **Statement:** Let $\mathcal{P}_k = \{i : (\text{market}_i, \text{inst}_i) = k\}$ partition a batch over the 9 canonical legal FM-8 partition codes (`LEGAL_FM8_PARTITION_IDS`; illegal combinations such as `(CN_A, US_ETF) = 34` fail closed). With terminal output weights **actively non-zero**:
  1. **Forward zero-bleed:** Perturbing $x_j \mapsto x_j + \Delta$ for $j \in \mathcal{P}_{k'}$ ($k' \ne k$) produces literal **`0.000e+00`** drift in $f(x)_i$ for all $i \in \mathcal{P}_k$ while active partition residuals stay strictly non-vacuous (`> 1e-4`).
  2. **Backward zero-bleed:** Differentiating a non-vacuous scalar loss on $\mathcal{P}_k$ (`oa[:2].sum()`, `om1.output[0,0].sum() + lb_loss`, and quadratic `(oc1.weights[0, :2] ** 2).sum()` on strictly interior neutral weights) produces strictly non-zero active gradients (`> 1e-6`) and literal **`0.000e+00`** cross-partition gradients $\partial \mathcal{L} / \partial x_j \equiv \mathbf{0}$ for $j \in \mathcal{P}_{k'}$.
- **Proof:** Applying block-diagonal partition masks $M_{ij} = \mathbb{1}[p(i) = p(j)]$ via `torch.where` BEFORE cross-asset reductions makes the Jacobian $\mathbf{J}_f$ strictly block-diagonal, decoupling forward evaluation and reverse-mode VJP $\mathbf{J}_f^\top g$ with exact `0.000e+00` cross-block sensitivity. $\square$
- **Property Tests:** `test_prop_iso1_fm8_forward_and_backward_zero_bleed`, `test_prop_iso7_era_absent_masked_nan_zero_fwd_and_bwd_contamination`.

### `INV-I2` — Partition-Independent BLAKE2b Seed Derivation & Rank Zero-Sum Conservation
- **Modules:** [gbdt_neural_residual.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/gbdt_neural_residual.py), [unified_2dataset_tape.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/unified_2dataset_tape.py).
- **Statement:**
  1. In `PurgedGBDTResidualTeacher`, the PRNG seed for partition $p = (\text{market}, \text{inst})$ and fold $f$ is derived as keyed `BLAKE2b(base_seed, market_id, instrument_type, role, fold_idx)`, so adding an earlier-sorting `US_EQ` partition with arbitrary shock changes `CN_A` OOF predictions by literal **`0.000e+00`** (with verified exchange-calendar session binding per `P0-B1-New`).
  2. `compute_fm8_cross_sectional_ranks` requires exact `decision_ts_ns`, isolates `(market, inst, decision_ts_ns)` slices with `0.000e+00` bleed, maps singletons to `0.0`, and satisfies exact zero-sum $\sum_{i \in S} r_i = 0$.
- **Proof:** Keyed cryptographic seed derivation decouples partition iteration order; centered fractional ranks $r_i = 2\frac{\operatorname{rank}(x_i)-1}{|S|-1}-1$ satisfy $\sum_{i \in S} r_i = 0$ identically (including ties). $\square$
- **Property Test:** `test_prop_iso2_fm8_partition_seed_and_scaler_rank_isolation`.

### `INV-I3` — Cross-Asset Permutation Equivariance
- **Modules:** [ssa_cross_sectional.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/ssa_cross_sectional.py), [multiagent_selfplay_env.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/multiagent_selfplay_env.py), [capacity_niche_router.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/capacity_niche_router.py).
- **Statement:** For every permutation $\pi \in S_N$ of distinct canonical `asset_uid` rows:
  1. `CrossSectionalSSA` (with active non-zero `w_out`, `|o1 - x| > 1e-4`) satisfies **literal `0.000e+00`** permutation equivariance $f(\pi\cdot X, \pi\cdot u) = \pi\cdot f(X, u)$ via internal canonical ascending `asset_uid` sorting prior to reductions;
  2. `DifferentiableDFLPortfolioLayer.project_weights` satisfies permutation equivariance within `<= 1e-12`;
  3. `CapacityAwareLiquidityRouter.route_capital` (including zero-impact tied assets) satisfies permutation equivariance within `<= 1e-9`.
- **Proof:** Sorting into canonical ascending `asset_uid` order fixes the IEEE-754 reduction tree identically across all $\pi \in S_N$ (exact `0.000e+00`); symmetric KKT projection and tie-splitting water-filling are permutation-invariant convex programs whose unique solutions satisfy equivariance up to solver tolerance. $\square$
- **Property Test:** `test_prop_iso3_literal_permutation_equivariance`.

### `INV-I4` — Exact Causal Prefix Invariance Across Threshold & Length Extensions
- **Modules:** [ssa_temporal.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/ssa_temporal.py), [zero_noise_purifier.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/zero_noise_purifier.py), [causal_derived_indices.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/causal_derived_indices.py), [multiscale_phd_context.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/multiscale_phd_context.py).
- **Statement:** Appending future observations carrying arbitrary `future_shock` leaves prefix outputs literally invariant (`0.000e+00` drift):
  1. `TemporalSSA` (with active non-zero `w_out`, `|y_pref - x_pref| > 1e-4`) crossing `dense_threshold = 8 -> 8 + ext_len`;
  2. `fracdiff_ffd_causal_fp64` (`d=0.4, thresh=1e-4`, prefix length `320 > FFD window = 282`, asserting `>= 16` finite verified outputs!) and `causal_rolling_zscore_1d` (`>= 16` finite outputs);
  3. `bvc_volume_clock_toxicity_fp64` (`completed_buckets_cum` exact array match and `>= 1` finite `vpin_volume_clock` verified at `0.000e+00` drift).
- **Proof:** Every verified operator computes $y_t = g_t(x_0, \dots, x_t)$ strictly from causal prefixes with zero dependence on enclosing array length $T$. $\square$
- **Property Test:** `test_prop_iso4_exact_prefix_invariance_across_extensions`.

### `INV-I5` — Strict `enabled=False => 0.000e+00` Bypass, Global RNG Isolation & Single-Zero `W_out=0` Gradient Theorem
- **Modules:** [gbdt_neural_residual.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/gbdt_neural_residual.py), [multiagent_selfplay_env.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/multiagent_selfplay_env.py), [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py).
- **Statement:**
  1. **Bypass & RNG Isolation:** Constructing disabled modules leaves global `torch.get_rng_state()` bit-identical, and even after activating non-zero terminal weights (`trunk_w_out.weight`, `out_proj.weight` — verified non-zero on enabled copies!), `enabled=False` emits literal **`0.000e+00`** pass-through across `V15IntraFamilyCoupling`, `DistributionalSpectralKellyHead`, `SmoothProximalFactorNeutralDFLLayer` (standalone and wrapping `base_dfl`), `DifferentiableDFLPortfolioLayer`, `DifferentiableMultiHorizonOWScheduler`, and `DifferentiableEntropicNashLayer`.
  2. **Single-Zero Law (Anti-Double-Zero Deadlock):** Let $y = x + W_{\text{out}} \, \phi(x; \theta)$ with $W_{\text{out}}^{(0)} = \mathbf{0}$ and $\phi(x; \theta^{(0)}) \ne \mathbf{0}$. At step 0, $y^{(0)} \equiv x$ (`0.000e+00` drift) while $\nabla_{W_{\text{out}}} \mathcal{L} = (\nabla_y \mathcal{L}) \phi(x; \theta^{(0)})^\top \ne \mathbf{0}$ (verified on `TabularNeuralResidualModel.tree_branch.w_out.weight`).
- **Proof:** A double-zero product $\alpha \cdot W_{\text{out}}$ with $\alpha^{(0)} = W_{\text{out}}^{(0)} = 0$ creates a permanent zero-gradient saddle; setting strictly one terminal linear weight to zero achieves both exact step-0 identity and strictly non-zero step-0 gradient. $\square$
- **Property Test:** `test_prop_iso5_disabled_zero_drift_single_zero_and_rng_isolation`.

### `INV-I6` — Strict 5-Family Canonical Closure (`F1`–`F5` ONLY)
- **Modules:** [adapter_registry.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/adapter_registry.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py), [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py).
- **Statement:** The canonical family universe is the exact 5-element closed set $\mathcal{F} = \{\text{"F1"}, \text{"F2"}, \text{"F3"}, \text{"F4"}, \text{"F5"}\}$. Every registry, coupling hook, AdaHedge expert config, and conformal governor rejects any string $s \notin \mathcal{F}$ (including `"F6"`, `"GBDT"`, `"JEPA"`, `"MACRO"`, empty/whitespace variants) fail-closed with `ValueError`/`KeyError`.
- **Proof:** Exhaustive membership checks against frozen `CANONICAL_FAMILY_IDS = ("F1", "F2", "F3", "F4", "F5")` enforce closure by construction. $\square$
- **Property Test:** `test_prop_iso6_strict_five_family_closure_f1_to_f5_only`.

### `INV-I7` — `ERA_ABSENT` / Masked `NaN`/`±Inf` Zero Forward & Backward Contamination
- **Modules:** [market_physics_jepa.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/market_physics_jepa.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py).
- **Statement:** Placing `NaN` or `±inf` on any masked (`valid_mask=False`, canonical inactive partition `-1`) or `ERA_ABSENT` (`-1`) row NEVER leaks `NaN` into either forward outputs or backward gradients (`vicreg_anticollapse_loss_fp64`, `sigreg_anticollapse_loss_fp64`, and `V15IntraFamilyCoupling.apply_jepa_physics_conditioning` with **`jepa_w_out.weight` explicitly activated** so valid rows exhibit `> 1e-4` modulation and `> 1e-6` physics grad while masked rows remain exact `0.000e+00`!).
- **Proof:** `torch.where(valid, x, 0.0)` before arithmetic prevents IEEE-754 `0.0 * NaN = NaN` in both forward pass and reverse-mode VJP. $\square$
- **Property Test:** `test_prop_iso7_era_absent_masked_nan_zero_fwd_and_bwd_contamination`.

### `INV-I8` — Log-Space Exponential Decay & Pre-1996 Options Boundary
- **Modules:** [dynamic_economic_graph.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/dynamic_economic_graph.py), [narrative_surprise_fusion.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/narrative_surprise_fusion.py).
- **Statement:** Exponential decay `_apply_exponential_decay_fp64(1e308, age=1200.0, half_life=1.0)` evaluates in log-space (`exp(ln|w| - (age/hl)*ln 2)`), yielding exact $10^{308} \cdot 2^{-1200} \approx 5.83 \times 10^{-54}$ (never premature underflow or clamped bogus constants); pre-1996 `PreEventMarketObservation` defaults to `EraTag.ERA_ABSENT` and rejects `EraTag.FRESH`.
- **Proof:** $\ln(10^{308}) - 1200\ln 2 \approx -122.581 \in [-708, 709]$, so evaluating in log-space stays strictly inside normal binary64 range with full 53-bit precision. $\square$
- **Property Test:** `test_prop_iso8_dynamic_graph_dual_state_staggered_clock_and_surprise_quarantine`.

---

## 3. Pillar III — Exact Arithmetic, Fixed-Point & Conservation Laws (`INV-A1` – `INV-A10`)

### `INV-A1` — Knuth `TwoSum`, Dekker `TwoProd` Exact $\mathbb{Q}$ EFTs & Sealed `exp_neg_q32`
- **Modules:** [exact_numerics.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/exact_numerics.py), [exact_math_py.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/exact_math_py.py).
- **Statement:**
  1. For all finite binary64 $a, b$ with $|a+b| < \text{DBL\_MAX}$, $(s, e) = \text{two\_sum\_f64}(a, b)$ satisfies $\mathbb{Q}(a) + \mathbb{Q}(b) = \mathbb{Q}(s) + \mathbb{Q}(e)$ in exact `fractions.Fraction`.
  2. For all finite binary64 $a, b$ with $|ab| \in \{0\} \cup [2^{-969}, 2^{1023})$, $(p, e) = \text{two\_prod\_f64}(a, b)$ satisfies $\mathbb{Q}(a) \cdot \mathbb{Q}(b) = \mathbb{Q}(p) + \mathbb{Q}(e)$.
  3. `exp_neg_q32_py(x)` satisfies $0 \le f(x+1) \le f(x) \le 2^{32}$ and $|f(x) - 2^{32}e^{-x/2^{32}}| \le 1.5$ ULP.
- **Proof:** Knuth (TAOCP Vol. 2, §4.2.2 Thm. B) and Dekker (1971) exact error-free transformations in IEEE-754 round-to-nearest-even arithmetic. $\square$
- **Property Test:** `test_prop_arith1_error_free_transforms_and_exp_neg_q32`.

### `INV-A2` — Integer Femto-NAV Conservation, Contiguous Settled-Event Range, Missing-Close & Relist Transitions
- **Modules:** [corporate_actions.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/corporate_actions.py), [v15_world_sim_core.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/native/src/v15_world_sim_core.cpp), [exact_math_py.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/exact_math_py.py), [world_stepper_v3.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/world_stepper_v3.py).
- **Statement:**
  1. **Exact Integer Conservation:** $\text{cash\_femto} + \text{receivable\_femto} + \sum_i \text{qty\_micro}_i \cdot \text{last\_valid\_mark\_px\_i64}_i \equiv \text{nav\_femto}$ holds identically across trades, ex-dividends, pay-dates, splits, missing-close stale marks (`close_px_i64=0`), terminal delists, and explicit `allow_relist=1` epoch bumps (`listing_epoch_id: 1 -> 2`).
  2. **Contiguous Settled-Event Range:** Across $> 64$ settled corporate actions, compaction absorbs settled IDs ONLY into closed contiguous range `[settled_range_lo, settled_range_hi]` on matching `settled_range_ccy` (settling `1001..1066` leaves `settled_range_lo == 1001` so unseen `1` still credits, while replaying any compacted ID is a 100% idempotent no-op).
  3. **Atomic Overflow Rollback:** Any `int64` split overflow (`2^62 * 2`) fails closed leaving position and ledger unchanged.
- **Proof:** Every balance-sheet transfer moves an identical integer $\Delta = q_{\text{micro}} \cdot d_{\text{nano}}$ between mark MTM, receivable, and cash; closed-interval membership preserves exact set semantics without false positives below `settled_range_lo`. $\square$
- **Property Test:** `test_prop_arith2_corporate_actions_nav_conservation_relist_and_unlimited_dividends`.

### `INV-A3` — 0-Bit Cross-Language C++20 ↔ Python Full-State SHA-256 Parity & Atomic Error Rollback
- **Modules:** [v15_world_sim_core.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/native/src/v15_world_sim_core.cpp), [exact_math_py.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/exact_math_py.py), [world_stepper_v3.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/world_stepper_v3.py), [v15_multiagent_sim.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/native/src/v15_multiagent_sim.cpp), [multiagent_selfplay_env.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/multiagent_selfplay_env.py).
- **Statement:** Across valid steps (including `bool` wire flags and `UINT32_MAX` streak saturation to `1_000_000`), C++20 and Python produce 0-bit identical 256-bit full-state SHA-256 digests (`WorldStepperV3` `verify_parity` and `V15MultiAgentNativeBridge`), and any rejected step (`target_delta_qty_micro = INT64_MIN` or non-zero `TRAD_BITS_RESERVED_MASK`) fails closed identically AND preserves exact pre-step `account` and `assets` state (transactional rollback).
- **Proof:** Both backends implement identical deterministic integer/fixed-point recurrences with canonical little-endian serialization and copy-on-commit state transitions. $\square$
- **Property Test:** `test_prop_arith3_cpp20_python_zero_bit_sha256_parity_and_rollback`.

### `INV-A4` — Exact Rational Farkas Mutual Exclusion Theorem
- **Modules:** [fredholm_kkt.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/fredholm_kkt.py).
- **Statement:** For any linear constraint system $Aw \le b$ ($A \in \mathbb{Q}^{m\times n}, b \in \mathbb{Q}^m$):
  $$\big(\exists w \in \mathbb{Q}^n : Aw \le b\big) \iff \neg\big(\exists y \in \mathbb{Q}^m_{\ge 0} : A^\top y = \mathbf{0} \;\wedge\; b^\top y < 0\big).$$
  Every infeasibility certificate emitted by `fredholm_kkt` is validated in exact `fractions.Fraction` (`validate_farkas_certificate` / `_fraction_validate_farkas`) with exact rational/outward derived box bounds.
- **Proof:** Farkas' Lemma over $\mathbb{Q}$: existence of both $w$ and $y$ yields $0 = (A^\top y)^\top w = y^\top(Aw) \le y^\top b < 0$, contradiction. $\square$
- **Property Test:** `test_prop_arith4_farkas_exact_soundness_and_fredholm_kkt_feasibility`.

### `INV-A5` — `+2^53` Shift Invariance & `2^-1074 .. 1e300` Scale Invariance Across Statistical & Neural Kernels
- **Modules:** [zero_noise_purifier.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/zero_noise_purifier.py), [market_physics_jepa.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/market_physics_jepa.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py), [gbdt_neural_residual.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/gbdt_neural_residual.py), [narrative_surprise_fusion.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/narrative_surprise_fusion.py), [dynamic_economic_graph.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/dynamic_economic_graph.py), [causal_derived_indices.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/causal_derived_indices.py).
- **Statement:**
  1. **Shift invariance (`+2^53`):** `kpss_test_fp64` and `vicreg_anticollapse_loss_fp64` are invariant to additive constants via two-pass anchor-shifted centering.
  2. **Scale invariance (`2^-1074 .. 1e300`):** `scale_invariant_sphere_retract_fp64`, `fp64_safe_rmsnorm`, `entmax15`, `_dgks_orthogonal_decomposition_fp64`, `rmt_marchenko_pastur_denoise_corr_fp64`, and Fisher/real-rate algebra pre-normalize by $\|x\|_\infty$ or `frexp`/`ldexp` before squaring, eliminating both $x^2$ overflow ($|x| > 10^{154}$) and subnormal underflow ($|x| < 10^{-154}$).
- **Proof:** Writing $x = s \cdot u$ with $s = \|x\|_\infty$ maps $u \in [-1, 1]^d$ with $1 \le \|u\|_2^2 \le d$ across the entire binary64 exponent range $[-1074, +1023]$. $\square$
- **Property Test:** `test_prop_arith5_shift_2p53_and_extreme_scale_invariance`.

### `INV-A6` — WWZ26 Power-of-2 Scale Invariance, Uncapped Log-Space Shiryaev–Roberts & Subnormal DSR
- **Modules:** [certification_v15.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/stats/certification_v15.py), [regime_killswitch_ttt.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/regime_killswitch_ttt.py).
- **Statement:**
  1. **WWZ26 Scale Invariance (`CE-TA-1`):** `wwz26_e_value` aligns exponents via `frexp`/`ldexp`, preserving exact scale invariance from subnormal $2^{-1074}$ to $10^{308}$ (zero `ZeroDivisionError`, zero `inf/inf = NaN`).
  2. **Uncapped Log-Space Shiryaev–Roberts (`CE-TA-2`):** `shiryaev_roberts_e_detector` and `RegimeShiftKillSwitch` track $\log R_t = \operatorname{logaddexp}(0, \log R_{t-1}) + \log e_t$ with exact absorbing-zero transition ($e_t = 0 \implies R_t = 0$, never `inf*0 = NaN`) and no artificial `1e300` saturation (`[1e250, 1e250, 1e-495] -> 1e5`).
  3. **Subnormal DSR:** `dsr_eo` is monotonically non-increasing in $z$ and retains positive subnormal tail probability at $z = 38.483$.
- **Proof:** Radix-2 exponent shifting by $2^{-e_{\max}}$ is rounding-error-free in IEEE-754 binary64 and places $\max(|L'|, |v'|, |\text{ES}'|) \in [0.5, 1.0)$. $\square$
- **Property Test:** `test_prop_arith6_wwz26_scale_invariance_uncapped_sr_and_dsr_subnormal`.

### `INV-A7` — Row-Weighted LTT Population Coverage, CA-OCRC Atomicity & Pre-1970 `PurgedScalerV15`
- **Modules:** [selective_conformal.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/stats/selective_conformal.py), [purged_scaler_v15.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/stats/purged_scaler_v15.py).
- **Statement:**
  1. `LTTCalibrator` computes exact row-weighted population coverage $\sum_b s_b / \sum_b n_b$ with a-priori `max_block_rows`, never certifying above the true row fraction.
  2. `CAOCRCController.record_outcome` rolls back atomically on invalid inputs (`NaN` loss or non-integer `matured_ts_ns=float('nan')`), preserving `decision_id` for exactly one corrected retry and rejecting duplicate reuse.
  3. `PurgedScalerV15` certifies negative pre-1970 timestamps (`1960-01-01Z`), enforces `embargo_sessions >= 5`, and rejects relaxed `GATE_QM3` saturation thresholds (`> 0.005`).
- **Proof:** Scaling block totals by deterministic a-priori $N_{\max} \ge n_b$ yields bounded variables in $[0, 1]$ whose expectation equals row-weighted coverage divided by $N_{\max}$; validating all arguments prior to mutating `_recorded_decisions` ensures transactional atomicity. $\square$
- **Property Test:** `test_prop_arith7_row_weighted_ltt_coverage_caocrc_atomicity_and_scaler_bounds`.

### `INV-A8` — Exact $O(N\log N)$ Box-Neutral Gross-Capped Projection, Scale-Normalized Smooth-Prox & Shifted Game-Theoretic Solvers
- **Modules:** [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py).
- **Statement:**
  1. **Exact Box-Neutral Projection (`CE-B5-1`, `CE-B6-1`):** Sorted $2N$-breakpoint interpolation (`project_box_neutral_gross_exact`, `project_box_neutral_exact_fp64`) achieves exact $\sum_i w_i = 0$ up to `±1e250`/`±1e300`.
  2. **Scale-Normalized Smooth-Prox (`CE-B5-2`, `CE-B6-2`):** `smooth_prox_l1_impact32` / `smooth_prox_l1_impact32_fp64` use `torch.hypot` + rationalized radical with finite forward & backward grads across `±1e250`.
  3. **Shift/Scale-Invariant Game Solvers (`CE-B5-3..5`):** `CausalAdaHedgeFixedShareAggregator` (`+2^52` shift invariance), `DifferentiableEntropicNashLayer` (`+2^50` shift invariance), and `PDCFRPlusPSROMetaSolver` (`10^-12..10^+12` scale invariance + minimax sandwich).
- **Proof:** $S(\lambda) = \sum_i \operatorname{clip}(z_i - \lambda, -u_i, u_i)$ is piecewise-linear and strictly decreasing between its $2N$ sorted breakpoints, so locating the straddling interval solves $\lambda^*$ in exact finite arithmetic independent of $\|z\|_\infty$. $\square$
- **Property Test:** `test_prop_arith8_b5_b6_extreme_scale_and_shift_invariants`.

### `INV-A9` — Coherent Smooth Rockafellar–Uryasev CVaR Cash-Translation Axiom, Tight Analytical Order-Statistic Bracket & Constant-Row Entropy Law
- **Modules:** [multiagent_selfplay_env.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/multiagent_selfplay_env.py), [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py).
- **Theorem (Exact Quantile-Order-Statistic Bracket, Non-Cancelling Wide-Gap Lock & Constant-Row Entropy):**
  For any finite $L \in \mathbb{R}^m$, $p \in (0, 1)$, and $\tau > 0$:
  $$\operatorname{CVaR}_{p,\tau}(L) = \min_{\zeta \in \mathbb{R}} \left\{ \zeta + \frac{1}{p m} \sum_{i=0}^{m-1} \tau \log\!\left(1 + e^{(L_i - \zeta)/\tau}\right) \right\}.$$
  1. **Envelope Coherence:** Unique minimizer $\zeta^*$ satisfies $F(\zeta^*) \equiv \frac{1}{m}\sum_i \sigma((L_i - \zeta^*)/\tau) = p$, giving $\sum_i \partial \operatorname{CVaR}_{p,\tau}/\partial L_i = F(\zeta^*)/p \equiv 1$ and $\operatorname{CVaR}_{p,\tau}(L + c\mathbf{1}) = \operatorname{CVaR}_{p,\tau}(L) + c$.
  2. **Outlier-Immune Analytical Bracket & Wide-Gap Lock:** Discrete binary search over the $m$ sorted atoms localizes $[L_{(j^*)}, L_{(j^*+1)}]$; strict `<`/`>` boundary tests (`g(L_{(j^*)} + \text{pad}) < p` and `g(L_{(j^*+1)} - \text{pad}) > p`) separate left/right boundary roots from flat integer-split plateaus, where anchoring at the smaller-magnitude endpoint eliminates catastrophic binary64 cancellation on `[-1e20, 0, 2, 4] @ 0.75` and `[-1e308, +1e308] @ 0.50`.
  3. **Constant-Row Exact Binary Entropy:** When $\max L = \min L = c$, $\zeta^* = c - \tau \operatorname{logit}(p)$ yields exact $\operatorname{CVaR}_{p,\tau}(c\mathbf{1}) = c + \tau \, H_2(p) / p$ (where $H_2(p) = -(p\ln p + (1-p)\ln(1-p))$), remaining finite and exact at both $\tau = 10^{308}$ (`2 ln(2) * 1e308 = 1.3862943611e+308`) and subnormal $\tau = 2^{-1074}$ with uniform gradient $1/m$.
- **Proof:** Monotonicity of $\sigma$ proves $F(L_{(k_{\text{lo}})} - \text{pad}) > p > F(L_{(k_{\text{hi}})} + \text{pad})$; substituting $\zeta^* = c - \tau\ln\frac{p}{1-p}$ into the constant-row objective gives $c - \tau\ln\frac{p}{1-p} + \frac{\tau}{p}\ln\frac{1}{1-p} = c + \frac{\tau}{p}\big(-p\ln p - (1-p)\ln(1-p)\big) = c + \tau H_2(p)/p$. $\square$
- **Property Test:** `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact` (locked across ALL THREE: `mse._envelope_smooth_cvar`, `sdm.envelope_smooth_cvar_cinf`, `idc.envelope_smooth_cvar_fp64`!).

### `INV-A10` — Multi-Scale Column-Normalized Factor Neutralization, Exact Rational BVC & Exact Triple-Barrier Floor
- **Modules:** [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py), [multiscale_phd_context.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/multiscale_phd_context.py), [exchange_laws.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/exchange_laws.py).
- **Statement:**
  1. **Multi-Scale Factor Neutralization (`CE-B5-6`, `CE-B6-3`):** Per-column infinity-norm scaling $B = \tilde{B} D$ yields $B(B^\top B + \lambda I)^{-1} B^\top = \tilde{B}(\tilde{B}^\top \tilde{B} + \lambda D^{-2})^{-1} \tilde{B}^\top$, remaining Cholesky-safe and accurate across 200+ decades (`Col0 = 10^200`, `Col1 = 1.0`).
  2. **Exact Rational BVC Non-Promotion:** Volumes $[0.5 - 2^{-54}, 0.5]$ (sum strictly $< 1.0$) emit `[0, 0]` completed buckets.
  3. **Exact Triple-Barrier Floor:** `evaluate_triple_barrier_policy` enforces exact `Fraction(tp) >= Fraction(sl) * Fraction(min_r)` with zero `1e-12` fuzz (`tp = 1 - 2^-53, sl = 1 => approved=False`).
- **Proof:** Direct algebraic cancellation of $D$ in the ridge projector; dyadic binary64 values convert without rounding error into exact `fractions.Fraction`. $\square$
- **Property Test:** `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact`.

---

## 4. Pillar IV — Execution, Capacity, Decision Models & Cryptographic Integrity (`INV-E1` – `INV-E6`)

### `INV-E1` — Indifference Bounds Non-Trading Equilibrium & Missing/Invalid ADV Closure
- **Modules:** [indifference.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/indifference.py).
- **Statement:** When expected edge lies inside the total cost no-trade band, optimal trade is `0.0`; `adv_base_primary=None` fails closed to zero capacity (`q_star_rec == 0.0`, `q_max == 0.0`, never defaulting impact to zero), while non-positive or non-finite ADV (`<= 0`, `NaN`, `±inf`) raises `ValueError`.
- **Proof:** Subdifferential optimality $0 \in -\mu + c\,\partial|\Delta w|$ at $\Delta w = 0 \iff |\mu| \le c$; `compute_indifference_bounds` branches explicitly on `adv_base_primary is None` to return zero size and validates positive finiteness otherwise. $\square$
- **Property Test:** `test_prop_exec1_indifference_bounds_and_waterfilling_budget_monotonicity`.

### `INV-E2` — Water-Filling Capacity Budget Conservation & AUM Monotonicity
- **Modules:** [capacity_niche_router.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/capacity_niche_router.py).
- **Statement:** Across all non-negative candidate niches and AUM levels $0 \le A_1 \le A_2$: $\sum_i a_i(A) \le A$ (`math.fsum` exact), $0 \le a_i(A) \le C_i^{\max}$, and coordinate-wise monotonicity $a_i(A_1) \le a_i(A_2)$.
- **Proof:** Marginal net-alpha curves $g_i(a_i)$ are strictly decreasing on $[0, C_i^{\max}]$, so $a_i(\lambda) = \operatorname{clip}(g_i^{-1}(\lambda), 0, C_i^{\max})$ is non-increasing in shadow price $\lambda$; increasing $A$ lowers $\lambda^*(A)$ and weakly raises every $a_i$. $\square$
- **Property Test:** `test_prop_exec1_indifference_bounds_and_waterfilling_budget_monotonicity`.

### `INV-E3` — KKT Euclidean Projection Variational Inequality, Dual CVaR Capped Simplex, CCCA Conservation & OW ↔ Fredholm Parity
- **Modules:** [multiagent_selfplay_env.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/multiagent_selfplay_env.py), [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py), [fredholm_kkt.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/fredholm_kkt.py).
- **Statement:**
  1. **Variational Inequality:** $w^* = \Pi_{\mathcal{C}}(z)$ satisfies $\langle w^* - z, v - w^* \rangle \ge 0$ for every feasible $v \in \mathcal{C}$.
  2. **Capped-Simplex Dual CVaR:** `dual_cvar_regret_weights(L, alpha=p_tail)` produces $q \in \Delta^B$ with $0 \le q_i \le \frac{1}{B \cdot p_{\text{tail}}}$, $\sum q_i = 1$, and monotone tail ordering.
  3. **CCCA 4-Channel Conservation:** The 4-channel attribution decomposition sums identically to the total decision signal.
  4. **OW ↔ Fredholm KKT Parity:** Unconstrained multi-horizon `DifferentiableMultiHorizonOWScheduler` matches Tier A `solve_fredholm_joint_kkt` to machine precision (`<= 1e-9`).
- **Proof:** Hilbert-space projection theorem; Rockafellar–Uryasev dual LP KKT conditions; identical quadratic Euler–Lagrange linear system for Toeplitz OW kernel $G_{ts} = \lambda_{\text{ow}} \rho^{|t-s|}$. $\square$
- **Property Test:** `test_prop_exec2_kkt_variational_inequality_dual_cvar_ccca_and_ow_parity`.

### `INV-E4` — Coherent Spectral Risk Axioms & Governor Permanent Latch
- **Modules:** [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py).
- **Statement:**
  1. **Coherent Spectral Risk (`DistributionalSpectralKellyHead`):** Over simple-return quantile distribution $r = \operatorname{expm1}(q_{\log})$, loss spectral risk satisfies strict Monotonicity ($q_{\log} + u \implies \text{SR} < \text{SR}_0$), **exact Cash-Translation Equivariance** ($\operatorname{SR}(r + c) \equiv \operatorname{SR}(r) - c$ to `<= 1e-11`, killing scaling mutations!), **exact Positive Homogeneity** ($\operatorname{SR}(\lambda r) \equiv \lambda \operatorname{SR}(r)$ to `<= 1e-11`), and fail-closed rejection of non-monotonic quantiles.
  2. **Governor Min-Cap & Permanent Latch (`ConformalDecisionEValueGovernor`):** `effective_gross_cap == min(ks_cap, cdt_gross_cap)` at every step, and once `degradation_latched` fires under severe losses it stays permanently `True` across subsequent positive recovery ticks.
- **Proof:** Acerbi (2002) representation theorem for coherent spectral risk measures over simple-return quantiles; monotone latch flag with no automatic unlatch path. $\square$
- **Property Test:** `test_prop_exec3_spectral_kelly_coherent_risk_and_governor_cap_invariants`.

### `INV-E5` — MT15 TLV Canonical Bijectivity, CRC32C/HMAC Tamper Resistance & Non-Finite Quarantine
- **Modules:** [mt15_tlv.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/mt15_tlv.py).
- **Statement:** `decode(encode(ticket)) == ticket` identically, flipping ANY single bit anywhere in the frame is unconditionally rejected by CRC32C / HMAC-SHA256, and any `NaN`/`±inf` floating-point field is rejected on both encode and decode.
- **Proof:** Castagnoli CRC32C (`0x1EDC6F41`) has $d_{\min} \ge 4$ (100% 1-, 2-, 3-bit error detection); HMAC-SHA256 provides EUF-CMA integrity. $\square$
- **Property Test:** `test_prop_exec4_mt15_tlv_canonical_roundtrip_and_tamper_resistance`.

### `INV-E6` — RFC 9162 Domain-Separated Merkle Soundness, Pre-Open TSA Strict Inequality, DER Nonce Injectivity & Resumable JSONL Rollback
- **Modules:** [preopen_audit_ledger.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/preopen_audit_ledger.py).
- **Statement:**
  1. **RFC 9162 Second-Preimage Soundness:** Leaf hashes prepend `0x00` and internal nodes prepend `0x01`, blocking leaf-vs-node confusion and odd-leaf duplication attacks.
  2. **Pre-Open TSA Strict Inequality & Canonical Session Clocks:** Pre-open commitment requires strict $t_{\text{commit}} + \delta_{\text{tsa\_accuracy}} < t_{\text{market\_open}}$, canonical exchange open/close clocks (`LedgerClockError` on non-canonical open), and all 12 canonical horizons $\mathcal{H}_{12}$.
  3. **DER Nonce Injectivity & Transactional JSONL Rollback:** Distinct non-negative nonces encode to distinct canonical ASN.1 DER `INTEGER` encodings (negative nonces fail closed), and failed appends/verifies leave ledger disk state and in-memory index unchanged.
- **Proof:** Prefix-free domain separation $\{0x00\}\cdot\Sigma^* \cap \{0x01\}\cdot\Sigma^{64} = \emptyset$ reduces Merkle tree forgery to SHA-256 collision resistance ($2^{-128}$ birthday bound). $\square$
- **Property Tests:** `test_prop_exec5_rfc9162_merkle_domain_separation_and_proof_soundness`, `test_prop_exec6_preopen_tsa_ledger_invariants_and_resumable_rollback`.

---

## 5. Master Bug-to-Property Traceability Matrix (1-for-1 AST-Verified Mapping)

| Audit Pass / Bug Class | Owner | Invariant(s) | Proof § | Exact Hypothesis Property Test (`test_v15_formal_invariants_properties.py`) | Status |
|---|---|---|---|---|---|
| Tier A `P0-1`, `P0-2`, `P0-3`, `P0-11`, `P1-20` (int64/uint64/bool clocks, Mode A seal, 62-bit UID) | `v15-tier-a-contracts` | `INV-T1`–`T4`, `INV-T9` | §1.1–1.4, §1.9 | `test_prop_ta1_signed_int64_closure_and_non_aliasing`, `test_prop_ta2_overflow_free_monotonicity_across_1926_to_2023`, `test_prop_ta3_bitemporal_ordering_and_mode_a_full_window_closure`, `test_prop_ta4_asset_uid_canonical_grammar_bijection_and_62bit_closure` | **CLOSED & Verified** |
| Tier A `P1-2`, `P1-4`, `P1-5` (split overflow, Farkas $\mathbb{Q}$, MT15 TLV, indifference) | `v15-tier-a-contracts` | `INV-A2`, `INV-A4`, `INV-E1`, `INV-E5` | §3.2, §3.4, §4.1, §4.5 | `test_prop_arith2_corporate_actions_nav_conservation_relist_and_unlimited_dividends`, `test_prop_arith4_farkas_exact_soundness_and_fredholm_kkt_feasibility`, `test_prop_exec1_indifference_bounds_and_waterfilling_budget_monotonicity`, `test_prop_exec4_mt15_tlv_canonical_roundtrip_and_tamper_resistance` | **CLOSED & Verified** |
| Tier A `P0-8`, `P0-9`, `P1-10`, `P1-18`, `P1-19`, `3A-P0-1` (causal rolling z-score, Eastmoney denylist, QuantMind SimHash & UID parity) | `v15-real-data-macro` | `INV-T8`, `INV-I4`, `INV-A5` | §1.8, §2.4, §3.5 | `test_prop_ta8_intraday_1m_eastmoney_quantmind_causality`, `test_prop_iso4_exact_prefix_invariance_across_extensions`, `test_prop_arith5_shift_2p53_and_extreme_scale_invariance` | **CLOSED & Verified** |
| Tier A `P0-4` (`1m` `+60s` US/CRYPTO, `CN` `BAR_END`, Dec-31 23:59Z seal) | `v15-intraday-1m-rescue` | `INV-T4`, `INV-T8` | §1.4, §1.8 | `test_prop_ta8_intraday_1m_eastmoney_quantmind_causality` | **CLOSED & Verified** |
| Tier A `P0-3`, `P0-4`, `P0-8`, `2B-P0-5`, `3B-P1-2`, `3B-P2-1`, `4B-P1-1` (NAV, missing-close, relist, `[lo,hi,ccy]` range, 0-bit C++20↔Py SHA-256, rollback, reserved bits, exact `Fraction` barrier) | `v15-baremetal-rl-core` | `INV-A1`–`A3`, `INV-A10` | §3.1–3.3, §3.10 | `test_prop_arith1_error_free_transforms_and_exp_neg_q32`, `test_prop_arith2_corporate_actions_nav_conservation_relist_and_unlimited_dividends`, `test_prop_arith3_cpp20_python_zero_bit_sha256_parity_and_rollback`, `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact` | **CLOSED & Verified** |
| Tier A `P0-9`, `P0-10`, `P0-14`, `3B-P0-1`, `4B-P0-1`, `P1-8..10`, `3B-P1-1`, **`CE-TA-1`**, **`CE-TA-2`** (SSA open-session/NaT/FM-8/perm/prefix, EFTs, WWZ26 `frexp`, log-SR, DSR, row-weighted LTT, CA-OCRC, pre-1970 scaler) | `v15-ssa-stats-kernels` | `INV-T5`, `INV-I1`, `INV-I3`–`I4`, `INV-A1`, `INV-A6`–`A7` | §1.5, §2.1, §2.3–2.4, §3.1, §3.6–3.7 | `test_prop_ta6_open_session_leaf_non_backdating_and_int64_min_nat_exclusion`, `test_prop_iso1_fm8_forward_and_backward_zero_bleed`, `test_prop_iso3_literal_permutation_equivariance`, `test_prop_iso4_exact_prefix_invariance_across_extensions`, `test_prop_arith1_error_free_transforms_and_exp_neg_q32`, `test_prop_arith6_wwz26_scale_invariance_uncapped_sr_and_dsr_subnormal`, `test_prop_arith7_row_weighted_ltt_coverage_caocrc_atomicity_and_scaler_bounds` | **CLOSED & Verified** |
| Tier A `5families` (`F1–F5` canonical closure) | `v15-5families-adapters` | `INV-I6` | §2.6 | `test_prop_iso6_strict_five_family_closure_f1_to_f5_only` | **CLOSED & Verified** |
| Tier A `P1-18` (BVC exact rational non-promotion & volume-clock prefix invariance) | `v15-phd-multiscale` | `INV-I4`, `INV-A10` | §2.4, §3.10 | `test_prop_iso4_exact_prefix_invariance_across_extensions`, `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact` | **CLOSED & Verified** |
| Tier A `zero-noise` (`fracdiff_ffd_causal_fp64` prefix invariance & KPSS `+2^53` shift invariance) | `v15-zero-noise-purifier` | `INV-I4`, `INV-A5` | §2.4, §3.5 | `test_prop_iso4_exact_prefix_invariance_across_extensions`, `test_prop_arith5_shift_2p53_and_extreme_scale_invariance` | **CLOSED & Verified** |
| Tier B1 `P0-B1-1..7`, `P1-B1-1..10`, `P0-B1-New` (BLAKE2b partition seed, exchange-session binding, Single-Zero tree branch, RMSNorm/Entmax15, calendar landmarks, snapshot ranks) | `v15-b1-unified-2ds` | `INV-T1`, `INV-T5`, `INV-I2`, `INV-I5`, `INV-A5` | §1.1, §1.5, §2.2, §2.5, §3.5 | `test_prop_ta1_signed_int64_closure_and_non_aliasing`, `test_prop_ta5_exchange_calendar_landmarks_dst_and_early_closes`, `test_prop_iso2_fm8_partition_seed_and_scaler_rank_isolation`, `test_prop_iso5_disabled_zero_drift_single_zero_and_rng_isolation`, `test_prop_arith5_shift_2p53_and_extreme_scale_invariance` | **CLOSED & Verified** |
| Tier B2 `P0-B2-1..5`, `P0-B2-Add2`, `P1-B2-1..15`, `P1-B2-Add2` (JEPA `target_end` Mode A seal, VICReg/SIGReg `+2^53` & masked `NaN`/`-1`, delayed-maturity zero-bleed, MoE active FM-8 + illegal code `34` rejection, uncapped log-SR) | `v15-b2-jepa-killswitch` | `INV-T4`, `INV-T6`, `INV-I1`, `INV-I7`, `INV-A5`–`A6` | §1.4, §1.6, §2.1, §2.7, §3.5–3.6 | `test_prop_ta3_bitemporal_ordering_and_mode_a_full_window_closure`, `test_prop_ta7_immature_future_payload_zero_bleed_and_monotonic_clock`, `test_prop_iso1_fm8_forward_and_backward_zero_bleed`, `test_prop_iso7_era_absent_masked_nan_zero_fwd_and_bwd_contamination`, `test_prop_arith5_shift_2p53_and_extreme_scale_invariance`, `test_prop_arith6_wwz26_scale_invariance_uncapped_sr_and_dsr_subnormal` | **CLOSED & Verified** |
| Tier B3 `P0-B3-1`, `P1-B3-1..9`, `P2-B3-2` (dual-state `CausalSupplyChainMessagePasser` active `w_out` + disabled clock gate, staggered-clock 0-edges, pre-1996 options, `SurpriseResidualDecomposer` quarantine, DGKS, MP RMT, log-space decay) | `v15-b3-surprise-graph` | `INV-T5`, `INV-T7`, `INV-I8`, `INV-A5` | §1.5, §1.7, §2.8, §3.5 | `test_prop_iso8_dynamic_graph_dual_state_staggered_clock_and_surprise_quarantine`, `test_prop_arith5_shift_2p53_and_extreme_scale_invariance` | **CLOSED & Verified** |
| Tier B4 `P0-B4-1..7`, `P1-B4-1..15`, **`CE-B4-1..3`** (0-bit C++20↔Py SHA-256, water-filling budget/monotonicity/equivariance, KKT VI, dual CVaR, RFC 9162 Merkle, Pre-Open TSA & canonical NYSE clocks, DER nonce, JSONL rollback, smooth CVaR) | `v15-b4-multiagent-cap` | `INV-I3`, `INV-A3`, `INV-A9`, `INV-E2`–`E3`, `INV-E6` | §2.3, §3.3, §3.9, §4.2–4.3, §4.6 | `test_prop_iso3_literal_permutation_equivariance`, `test_prop_arith3_cpp20_python_zero_bit_sha256_parity_and_rollback`, `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact`, `test_prop_exec1_indifference_bounds_and_waterfilling_budget_monotonicity`, `test_prop_exec2_kkt_variational_inequality_dual_cvar_ccca_and_ow_parity`, `test_prop_exec5_rfc9162_merkle_domain_separation_and_proof_soundness`, `test_prop_exec6_preopen_tsa_ledger_invariants_and_resumable_rollback` | **CLOSED & Verified** |
| Tier B5 **`CE-B5-1..11`** (exact $O(N\log N)$ box-neutral, `hypot` smooth-prox, shifted AdaHedge, centered Entropic Nash, relative-span PDCFR+, smooth CVaR across all 5 waves, multi-scale factor neut, OW↔Fredholm, coherent spectral risk, Governor latch) | `v15-b5-sota-decision` | `INV-T6`, `INV-I5`–`I6`, `INV-A8`–`A10`, `INV-E3`–`E4` | §1.6, §2.5–2.6, §3.8–3.10, §4.3–4.4 | `test_prop_ta7_immature_future_payload_zero_bleed_and_monotonic_clock`, `test_prop_iso5_disabled_zero_drift_single_zero_and_rng_isolation`, `test_prop_iso6_strict_five_family_closure_f1_to_f5_only`, `test_prop_arith8_b5_b6_extreme_scale_and_shift_invariants`, `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact`, `test_prop_exec2_kkt_variational_inequality_dual_cvar_ccca_and_ow_parity`, `test_prop_exec3_spectral_kelly_coherent_risk_and_governor_cap_invariants` | **ALL 11 CLOSED & Verified** |
| Tier B6 **`CE-B6-1..7`** (active FM-8 interior decision head, active JEPA `jepa_w_out` `ERA_ABSENT` masking, active non-coincidental `enabled=False`, sphere retraction, exact $O(N\log N)$ box-neutral, `hypot` smooth-prox, multi-scale factor neut, smooth CVaR across all 5 waves, CCCA 4-channel conservation, `F1–F5` closure) | `v15-b6-deep-coupling` | `INV-I1`, `INV-I5`–`I7`, `INV-A5`, `INV-A8`–`A10`, `INV-E3` | §2.1, §2.5–2.7, §3.5, §3.8–3.10, §4.3 | `test_prop_iso1_fm8_forward_and_backward_zero_bleed`, `test_prop_iso5_disabled_zero_drift_single_zero_and_rng_isolation`, `test_prop_iso6_strict_five_family_closure_f1_to_f5_only`, `test_prop_iso7_era_absent_masked_nan_zero_fwd_and_bwd_contamination`, `test_prop_arith5_shift_2p53_and_extreme_scale_invariance`, `test_prop_arith8_b5_b6_extreme_scale_and_shift_invariants`, `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact`, `test_prop_exec2_kkt_variational_inequality_dual_cvar_ccca_and_ow_parity` | **ALL 7 CLOSED & Verified** |

---

## 6. Active Adversarial Counterexample Hunt & Closure Ledger (**23/23 CLOSED & VERIFIED**)

Every counterexample below was discovered via formal invariant analysis + `Hypothesis` adversarial shrinking, reported immediately on the swarm board, patched by its owner, permanently locked in [test_v15_formal_invariants_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_formal_invariants_properties.py), and independently re-verified.

### Wave 1 (`#1706`, `#1708` — 9/9 CLOSED & VERIFIED)
| ID | Owner & Function | Minimal Shrunk Counterexample | Violated Invariant & Observed Failure | Algebraic Fix & Closure Receipt |
|---|---|---|---|---|
| **`CE-B5-1`** | `v15-b5` `project_box_neutral_gross_exact` | `z = [[1e20, -1e20, 0.0, 1.0]]`, `u = 0.5`, `G = 1.0` | `INV-A8` market neutrality: `sum(w) = -0.50` (**50% error** from 44 fixed bisections) | Exact $O(N\log N)$ sorted breakpoint solver (`0.000e+00` up to `±1e300`) — **Closed `#1719`** |
| **`CE-B5-2`** | `v15-b5` `smooth_prox_l1_impact32` | `z = ±1e200` | `INV-A8` scale safety: `NaN` forward & backward from `d * d` overflow | `torch.hypot` + scale-normalized radical — **Closed `#1719`** |
| **`CE-B5-3`** | `v15-b5` `CausalAdaHedgeFixedShareAggregator` | 3 matured steps of `+2^52`-shifted expert losses | `INV-A8` shift invariance: `max_diff = 0.0625` (**6.25% weight drift**) | Shifted `h_shift`/`m_shift`/`cum_loss` re-centering (`0.000e+00` drift) — **Closed `#1719`** |
| **`CE-B5-4`** | `v15-b5` `DifferentiableEntropicNashLayer` | Payoff matrix shifted by `+2^50` | `INV-A8` payoff-shift invariance: `x_diff = 7.06e-3`, `fp_res = 0.117` | Detached two-step anchor centering (`0.000e+00` drift, `fp_res = 1.67e-16`) — **Closed `#1719`** |
| **`CE-B5-5`** | `v15-b5` `PDCFRPlusPSROMetaSolver.solve` | Payoff `A * 1e12` and `A + 2^50` | `INV-A8` scale/shift invariance: `converged=False` despite `nash_conv_rel=6.87e-17` | Center + span normalization & dual abs/rel convergence — **Closed `#1719`** |
| **`CE-B6-1`** | `v15-b6` `project_box_neutral_exact_fp64` | `z = [[1e300, -1e300, 0.0, 1.0]]` (failed from `±1e25`) | `INV-A8` market neutrality: `sum(w) = -0.60` (**60% error**) | Exact $O(N\log N)$ sorted breakpoint solver (`sum == 0.0`) — **Closed `#1707`** |
| **`CE-B6-2`** | `v15-b6` `smooth_prox_l1_impact32_fp64` | `z = ±1e200` | `INV-A8` scale safety: `NaN` forward & backward from `d * d` overflow | `torch.hypot` + rationalized scale-invariant radical — **Closed `#1707`** |
| **`CE-TA-1`** | `v15-ssa-stats-kernels` `wwz26_e_value` | `loss=es=2^-1074, v=0` (`ZeroDivisionError`); `(1e308, -1e308, 1e308)` (`NaN`) | `INV-A6` exact power-of-2 scale invariance (exact value `20.0` at `p=0.05, gamma=1`) | Exact `frexp`/`ldexp` common exponent alignment — **Closed `#1725`** |
| **`CE-TA-2`** | `v15-ssa-stats-kernels` `shiryaev_roberts_e_detector` | `[1e250, 1e250, 0.0]` (`NaN`); `[1e250, 1e250, 1e-495]` (`+inf` instead of `1e5`) | `INV-A6` uncapped log-space SR monotonicity & absorbing zero | Exact log-space `logaddexp` recurrence with absorbing zero — **Closed `#1725`** |

### Wave 2 (`#1720` — 5/5 CLOSED & VERIFIED)
| ID | Owner & Function | Minimal Shrunk Counterexample | Violated Invariant & Observed Failure | Algebraic Fix & Closure Receipt |
|---|---|---|---|---|
| **`CE-B4-1`** | `v15-b4` `_envelope_smooth_cvar` | `L = [2^48, 2^48 + 2, 2^48 + 4]`, `p_tail=0.25, tau=0.01` | `INV-A9` coherent cash-translation: `sum(dCVaR/dL) = 0.666667` (**-33.3%**) | Quantile order-statistic anchor + `F.softplus(threshold=40.0)` — **Closed `#1727`** |
| **`CE-B5-7`** | `v15-b5` `envelope_smooth_cvar_cinf` | `L = [2^48, 2^48 + 2, 2^48 + 4]`, `p_tail=0.25, tau=0.01` | `INV-A9` coherent cash-translation: `sum(dCVaR/dL) = 0.666667` (**-33.3%**) | Detached `(1-p)` quantile order-statistic anchoring — **Closed `#1728`** |
| **`CE-B6-4`** | `v15-b6` `envelope_smooth_cvar_fp64` | `L = [2^48, 2^48 + 2, 2^48 + 4]`, `p_tail=0.25, tau=0.01` | `INV-A9` coherent cash-translation: `sum(dCVaR/dL) = 0.666667` (**-33.3%**) | Detached anchor centering (`sum_grad == 1.0`) — **Closed `#1722`** |
| **`CE-B5-6`** | `v15-b5` `differentiable_factor_neutralize_fp64` | 2-factor `B` with `Col0 = ±1e200`, `Col1 = ±1..2` | `INV-A10` multi-scale factor neutrality: `linalg.cholesky` `_LinAlgError` crash | Per-column detached unit-infinity scaling + two-step ridge — **Closed `#1728`** |
| **`CE-B6-3`** | `v15-b6` `_differentiable_factor_neutralize_fp64` | 2-factor `B` with `Col0 = ±1e200`, `Col1 = ±1..2` | `INV-A10` multi-scale factor neutrality: silently dropped Col 1 (`dot = -0.40`) | Per-column detached unit-infinity scaling — **Closed `#1722`** |

### Wave 3 (`#1733` — 3/3 CLOSED & VERIFIED)
| ID | Owner & Function | Minimal Shrunk Counterexample | Violated Invariant & Observed Failure | Algebraic Fix & Closure Receipt |
|---|---|---|---|---|
| **`CE-B5-8`** | `v15-b5` `envelope_smooth_cvar_cinf` | `L = [0, 0, 0, 0]`, `p_tail = 1e-20`, `tau = 0.01` | `INV-A9` extreme-tail coherence: `y = 0.45`, **`sum_g = 0.000000`** (`100%` grad collapse) | Analytical bracket pad + `-745*tau` safe softplus — **Closed `#1736`** |
| **`CE-B6-5`** | `v15-b6` `envelope_smooth_cvar_fp64` | `[-1e100, 0, 2, 4]` (`y = 1.03e+75`, `sum_g = 1.25`); `[0, 2, 4, 2^48]` (`sum_g = 1.0417`); `p=1e-10` (`sum_g = 9.54e9`) | `INV-A9` outlier immunity & sign-correct bracket | Quantile order-statistic anchor + analytical bracket + overflow-safe softplus — **Closed `#1739`** |
| **`CE-B4-2`** | `v15-b4` `_envelope_smooth_cvar` | `[-1e100, 0, 2, 4], p=0.6` (`y = 9.40e+62`, `sum_g = 1.25`); `[0, 2, 4, 1e100]` (`sum_g = 0.4167`) | `INV-A9` outlier-immune analytical bracket | Analytical `(1-p)` quantile order-statistic bracket + `-745*tau` safe softplus — **Closed `#1767`** |

### Wave 4 (`#1772`, `#1776`, `#1848` — 4/4 CLOSED & VERIFIED)
| ID | Owner & Function | Minimal Shrunk Counterexample | Violated Invariant & Observed Failure | Algebraic Fix & Closure Receipt |
|---|---|---|---|---|
| **`CE-B4-3`** | `v15-b4` `_envelope_smooth_cvar` | `[-1e20, 0, 2, 4], p=0.75` (exact `2.0`); `[-1e20, -1e20, 2, 4], p=0.50` (exact `3.0`) | `INV-A9` wide-gap plateau cancellation: `y = 0.0` (`-100%`) and `y = 2.0` (`-33.3%`) | Strict `<`/`>` discrete-atom wide-gap classifier + exact `Fraction` rank split + max-scaled tail mean — **Closed `#1842`** |
| **`CE-B5-9`** | `v15-b5` `envelope_smooth_cvar_cinf` | `[-1e20, 0, 2, 4], p=0.75` (`y=0.0, sum_g=1.1667`); `[-1e20, -1e20, 2, 4], p=0.50` (`y=2.0, sum_g=1.5000`) | `INV-A9` wide-gap plateau cancellation & coherence violation | Strict `<`/`>` discrete-atom wide-gap classifier + 3-way trichotomy — **Closed & Verified** |
| **`CE-B6-6`** | `v15-b6` `envelope_smooth_cvar_fp64` | `[-1e20, 0, 2, 4], p=0.75` (`y=0.0`); `[-1e20, -1e20, 2, 4], p=0.50` (`y=0.0`) | `INV-A9` live regression from `<= p` / `>= p` plateau misclassification | 2-character strict `<`/`>` fix — **Closed & Verified** |
| **`CE-B5-10`** | `v15-b5` `envelope_smooth_cvar_cinf` | Singleton `L = [0.0], p_tail = 1e-250, tau = 1e100` (exact `5.766463e+102`) | `INV-A9` singleton `tau / p_tail` overflow -> `y = inf` | Closed-form / log-space singleton scaling — **Closed & Verified** |

### Wave 5 (`#1912` — 2/2 CLOSED & VERIFIED)
| ID | Owner & Function | Minimal Shrunk Counterexample | Violated Invariant & Observed Failure | Algebraic Fix & Closure Receipt |
|---|---|---|---|---|
| **`CE-B5-11`** | `v15-b5` `envelope_smooth_cvar_cinf` | `L = [0.0], p_tail = 0.5, tau = 1e308` (exact `2*ln(2)*1e308 = 1.3862943611e+308`) | `INV-A9` constant-row representable `tau`: **`y = nan, sum_g = nan`** | Closed-form constant-row binary entropy `c + tau * H_binary(p) / p` + uniform `1/M` grad — **Closed & Verified** (locked in `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact`) |
| **`CE-B6-7`** | `v15-b6` `envelope_smooth_cvar_fp64` | `L = [0.0], p_tail = 0.5, tau = 1e308` (exact `1.3862943611e+308`) | `INV-A9` constant-row representable `tau`: **`y = inf, sum_g = nan`** | Closed-form constant-row binary entropy `c + tau * H_binary(p) / p` + uniform `1/M` grad — **Closed & Verified** (locked in `test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact`) |

---

## 7. Verification Scope Boundaries

1. **Zero Open Counterexamples (`23/23` Closed & Locked):** Every formal counterexample discovered across Waves 1–5 (`CE-TA-1..2`, `CE-B4-1..3`, `CE-B5-1..11`, `CE-B6-1..7`) is closed in production and permanently locked inside [test_v15_formal_invariants_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_formal_invariants_properties.py).
2. **Coverage Boundary (`34 / 44` Modules):** Of the 44 non-`__init__` modules under `src/mars_titan/v15/`, 34 core algorithmic, contract, kernel, stats, RL-world, and Tier B modules are directly imported and verified in [test_v15_formal_invariants_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_formal_invariants_properties.py); the remaining 10 modules (e.g., disk harvesters, CLI materializers, standalone benchmarks, and adapter wrappers such as `multires_10tf_vectorized_v13`) carry their own domain-specific `hypothesis` suites in their respective Tier A / Tier B test files.
3. **Deductive vs. Bounded Empirical Verification:** Algebraic proofs in §§1–4 hold universally over their stated mathematical domains ($\mathbb{Z}, \mathbb{Q}, \mathbb{R}$, IEEE-754 binary64) under the assumption that compiled code implements the stated formulas. Deterministic `Hypothesis` (`derandomize=True`) sweeps provide reproducible falsification over finite budgets (`FAST`/`MED`/`HEAVY`), NOT exhaustive model-checking over the full $2^{64N}$ floating-point state space; hence every future bug fix MUST continue to be encoded as a permanent non-vacuous regression property per `#1694`.
