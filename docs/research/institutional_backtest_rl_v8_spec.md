# Wave-8C Institutional Backtesting & RL Execution Engine (`v8_sota`) — Mathematical Specification & Edge-Case Matrix

> **Module:** [`src/mars_titan/simulation/institutional_backtest_rl_env_v8_sota.py`](../../src/mars_titan/simulation/institutional_backtest_rl_env_v8_sota.py)  
> **Verification Suite:** [`tests/simulation/test_institutional_backtest_rl_env_v8_sota.py`](../../tests/simulation/test_institutional_backtest_rl_env_v8_sota.py)  
> **Precision / Runtime Guarantees:** Strict `FP32` (FP64-gradcheck safe), `ZeroSyncAndCuSolverDispatchGuard == 0`, `0` TorchDynamo graph breaks, strictly `O(N)` verified to `N = 6,000`, `N = 0 / 1 / NaN` autograd-safe, strictly pre-2024 (`day_int < 19723`), FM-8 US vs CN strict market isolation.

---

## 1. Design Philosophy & Hard Invariants

Most research backtesters and RL market environments collapse in live institutional deployment due to five silent pathologies:
1. **Cash-Hiding Reward Hacking:** RL policies discover that holding `0%` gross exposure yields `0` drawdown and `0` transaction cost.
2. **Close-to-Close Lookahead & Survivorship Bias:** Orders triggered after close $t-1$ fill at $P^{\text{close}}_{t-1}$ (capturing the overnight gap), and delisted tickers silently vanish via `mask = 0` without booking their terminal loss.
3. **Flat-bps Cost Fallacy & Z-Scored Liquidity:** Using flat basis points or z-scored volatility/ADV breaks physical scaling and hides square-root impact and multi-day order-flow persistence.
4. **Missing Market Settlement Physics:** Ignoring CN A-share `T+1` sellable-inventory locks, board-specific price limits, trading halt freezes, and US SEC Rule 201 SSR / hard-to-borrow spikes / margin liquidation shocks.
5. **Host/cuSOLVER Syncs & Quadratic Bottlenecks:** Data-dependent `.item()` / `nonzero()` / dense $N \times N$ covariance calls stall GPU execution and fail at $N = 6,000$.

`v8_sota` closes all five gaps structurally with six mathematical invariants audited on every rollout:

| # | Invariant | Formal Condition | Enforcement Mechanism |
|---|---|---|---|
| **I-1** | **FM-8 Market Isolation** | `market ∈ {"US", "CN"}`; CN forbids naked individual stock shorting | Fail-closed `InstitutionalMarketRules.__post_init__` & tape/rules match check |
| **I-2** | **Pre-2024 Holdout Seal** | $\max_t \text{day\_int}_t < 19723$ (`2024-01-01`) | Fail-closed `InstitutionalMarketTape.__post_init__` |
| **I-3** | **Anti-Cash-Hiding Gross Floor** | $g_{\text{floor}} \ge 0.65$; $\|w_{\text{proj}}\|_1 \in [\min(g_{\text{floor}}, g_{\max}^{\text{feas}}),\, g_{\text{lim}}]$ | `InstitutionalSafeProjector` (`post_proj_violation_rate == 0.0`) |
| **I-4** | **Strictly Non-Negative Friction** | $c_t \ge 0 \implies r^{\text{net}}_t = r^{\text{gross}}_t - c_t \le r^{\text{gross}}_t$ | Every cost component structurally clamped $\ge 0$ |
| **I-5** | **Hard ADV Participation Cap** | $\frac{|\Delta w^{\text{exec}}_{i,t}| \cdot \text{NAV}_t}{\text{ADV}_{i,t}} \le \pi_{\max}$ | Hard clamp + exact carryover queue `carryover_queue` |
| **I-6** | **Zero Future Peek (Causality)** | $\left\|\pi(\text{obs}_t; \mathcal{F}_{>t}) - \pi(\text{obs}_t; \tilde{\mathcal{F}}_{>t})\right\|_\infty = 0.0$ | Post-decision realization + `audit_zero_future_peek` |

---

## 2. Exact FM-8 Market Settlement & Microstructure Physics

### 2.1 Differentiable $O(N)$ Anti-Cash-Hiding Safe Projection (`InstitutionalSafeProjector`)

Given raw weights $v \in \mathbb{R}^{B \times N}$, active mask $a \in \{0,1\}^{B \times N}$, and per-asset box caps $c_i \ge 0$:

- **Primitive Exact Box-Sum Solver (`_box_sum_project_exact`):**
  Solves $\min_{w} \frac{1}{2}\|w - v\|_2^2$ subject to $\ell_i \le w_i \le u_i$ and $\sum_i w_i = S$ via 34 iterations of detached bracketed bisection on the monotonically non-increasing dual map $f(\mu) = \sum_i \operatorname{clip}(v_i - \mu, \ell_i, u_i) = S$, followed by a 1-step differentiable KKT Newton polish at $\mu^*$:
  $$\Delta\mu = \frac{\sum_i \operatorname{clip}(v_i - \mu^*, \ell_i, u_i) - S}{|\mathcal{I}|}, \quad w_i = \operatorname{clip}(v_i - \mu^* - \Delta\mu, \ell_i, u_i),$$
  where $\mathcal{I} = \{i : \ell_i < v_i - \mu^* < u_i\}$. Forward shift is $\approx 0$, while PyTorch autograd computes the exact analytical implicit Jacobian $\frac{\partial w_i}{\partial v_j} = \delta_{ij} - \frac{1}{|\mathcal{I}|}$ for $i, j \in \mathcal{I}$ with **zero custom `autograd.Function`**, **zero host syncs**, and **zero Dynamo graph breaks**.
- **CN A-Share Long-Only (`enforce_dollar_neutral=False`):**
  Projects onto $\{0 \le w_i \le c_i,\; \sum_i w_i = g_{\text{tgt}} \in [g_{\text{lo}}, g_{\text{hi}}]\}$ with deterministic tie-breaking so even $v \equiv 0$ cannot hide in cash.
- **US Long-Short Dollar-Neutral (`enforce_dollar_neutral=True`):**
  Projects onto $\{\sum_i w_i = 0,\; |w_i| \le c_i,\; \|w\|_1 \in [g_{\text{lo}}, g_{\text{hi}}]\}$. When the raw dollar-neutral projection falls below $g_{\text{floor}}$, a strictly $O(N)$ 20-step capacity-balanced threshold split partitions active names into balanced long/short sets $(L, S)$ maximizing $\min(\sum_{i\in L} c_i, \sum_{i\in S} c_i) \ge \frac{1}{2}(\sum c_i - \max c_i)$, then runs `_box_sum_project_exact` independently on $L$ and $S$ to $+\frac{1}{2} g_{\text{tgt}}$ and $-\frac{1}{2} g_{\text{tgt}}$, guaranteeing exact neutrality $|\sum_i w_i| < 10^{-6}$ and exact gross floor $\|w\|_1 \ge g_{\text{floor}}$.

### 2.2 CN A-Share Settlement Physics (`market="CN"`)

1. **HARD `T+1` Sellable-Inventory Lock:**
   Position inventory is decomposed into $w_{i,t} = s_{i,t} + \ell_{i,t}$ where $s_{i,t} \ge 0$ is `sellable_inventory` and $\ell_{i,t} \ge 0$ is `locked_buy_inventory`:
   - On session-day rollover ($\text{day}_t > \text{day}_{t-1}$ and `advance_settlement_day=True`):
     $$s_{i,t}^{-} = s_{i,t-1} + \ell_{i,t-1}, \qquad \ell_{i,t}^{-} = 0.$$
   - Within the same trading day ($\text{day}_t = \text{day}_{t-1}$ or `advance_settlement_day=False`), $\ell_{i,t-1}$ remains strictly locked ($s_{i,t}^{-} = s_{i,t-1}$, $\ell_{i,t}^{-} = \ell_{i,t-1}$).
   - Sell orders are mathematically capped at sellable shares:
     $$\Delta w_{i,t}^{\text{sell}} \le s_{i,t}^{-}.$$
   - Newly executed buys enter locked inventory immediately:
     $$s_{i,t} = s_{i,t}^{-} - \Delta w_{i,t}^{\text{sell}}, \qquad \ell_{i,t} = \ell_{i,t}^{-} + \Delta w_{i,t}^{\text{buy}}.$$
2. **Exact Board-Aware Daily Price-Limit Lock-In:**
   Each asset carries an integer board code $b_i \in \{0, 1, 2\}$ mapping to daily bands $L(b_i)$:
   - `CN_BOARD_MAIN = 0`: $\pm 10\%$
   - `CN_BOARD_CHINEXT_STAR = 1`: $\pm 20\%$
   - `CN_BOARD_ST = 2`: $\pm 5\%$
   - **Limit-up** ($r^{\text{gap}}_{i,t} \ge L_i - \varepsilon$ or $r^{\text{cc}}_{i,t} \ge L_i - \varepsilon$ or explicit flag): **BUYS BLOCKED** ($\Delta w^{\text{buy}}_{i,t} = 0$); sells permitted.
   - **Limit-down** ($r^{\text{gap}}_{i,t} \le -(L_i - \varepsilon)$ or $r^{\text{cc}}_{i,t} \le -(L_i - \varepsilon)$ or explicit flag): **SELLS BLOCKED** ($\Delta w^{\text{sell}}_{i,t} = 0$); buys permitted.
3. **Trading Halts & Reopen Gap:**
   When `halt_mask[i, t] == 1`, both buys and sells are blocked ($\Delta w^{\text{exec}}_{i,t} = 0$), shares remain frozen at $w_{i,t-1}$, and upon resumption the frozen position absorbs the full reopen gap $r^{\text{cc}}_{i,t}$.
4. **Asymmetric CN Explicit Fee Stack:**
   - Stamp duty: $10\text{ bps}$ **strictly on sells** (`sell_turnover * 10e-4`), $0\text{ bps}$ on buys.
   - Commission: $2.5\text{ bps}$ both sides; Transfer fee (CSDC): $0.2\text{ bps}$ both sides.
5. **CN Long-Only vs CSI-300 Hedged Modes:**
   - `cn_mode="long_only"`: $w_i \ge 0$, zero index hedge.
   - `cn_mode="csi300_hedged"`: individual A-shares remain strictly $w_i \ge 0$ under `T+1`, paired with an explicit CSI-300 index futures short hedge $h_t = \beta_H \sum_i w_{i,t}$ earning $-h_t r^{\text{CSI300}}_t$ and paying explicit futures turnover + basis/roll drag $c^{\text{hedge}}_t \ge 0$.

### 2.3 US Equities Settlement Physics (`market="US"`)

1. **Dynamic Short Borrow Fees (GC + Hard-To-Borrow Tail):**
   $$r^{\text{borrow}}_{i,t} = r_{\text{GC}} + r_{\text{HTB}} \cdot \left(0.25 \cdot \operatorname{clip}\!\left(\frac{\sigma_{i,t}}{\sigma_{\text{HTB}}} - 1,\, 0,\, 4\right) + \tau^{\text{tight}}_{i,t}\right), \quad c^{\text{borrow}}_t = \sum_i \max(-w_{i,t}, 0)\,\frac{r^{\text{borrow}}_{i,t}}{252}.$$
2. **SEC Rule 201 Short Sale Restriction (SSR Uptick Rule):**
   Whenever $r^{\text{cc}}_{i,t} \le -10\%$, $\text{ssr\_countdown}_i$ is set to $2$ sessions (remainder of trigger day + next trading day). While $\text{ssr\_countdown}_i > 0$ and asset $i$ is on a downtick (`uptick_flag == 0`), selling is capped at $\max(w_{i,t-1}, 0)$ (existing longs may liquidate to $0$, existing shorts may cover, upticks allow shorting, but opening or expanding a short on a downtick is blocked).
3. **Reg-T Margin Leverage & Forced Liquidation Shock:**
   If $\|w\|_1 > L_{\max}$ (`2.0`) or equity falls below `us_margin_maintenance_equity` (`0.30`) while leveraged above `us_margin_delever_target` (`0.70`), forced deleveraging scales positions down immediately and charges fire-sale slippage `us_liquidation_slippage_bps` (`50 bps`).
4. **Delisting Terminal Loss Accounting (Zero Survivorship Bias):**
   When `delisting_mask[i, t] == 1`, execution is blocked ($\Delta w^{\text{exec}}_{i,t} = 0$), existing weight $w_{i,t-1}$ absorbs exact terminal return $r^{\text{delist}}_{i,t} = \rho^{\text{recovery}}_{i,t} - 1$ (default $\rho = 0.10 \implies -90\%$), loss $\max(-w_{i,t-1} r^{\text{delist}}_{i,t}, 0)$ is logged in `delisting_loss`, and the asset is permanently closed ($w_{i,t} \leftarrow 0$, `delisted_permanently = 1`).
5. **Overnight-Gap vs Open/VWAP Execution Fill Lag:**
   Close-to-close return decomposes into $(1 + r^{\text{cc}}) = (1 + r^{\text{gap}})(1 + r^{\text{intra}})$. Existing holdings $w_{t-1}$ earn full $r^{\text{cc}}$, whereas newly executed increments $\Delta w^{\text{exec}}_t$ fill at open/VWAP and earn ONLY post-fill intraday return:
   $$r^{\text{gross}}_t = \sum_i \left( w_{i,t-1} r^{\text{held}}_{i,t} + \Delta w^{\text{exec}}_{i,t} r^{\text{post-fill}}_{i,t} \right), \quad r^{\text{post-fill}} = \begin{cases} r^{\text{intra}} & \text{next\_open} \\ (1 - 0.5\beta_{\text{vwap}}) r^{\text{intra}} & \text{next\_open\_vwap} \\ 0.5 r^{\text{intra}} & \text{vwap} \end{cases}$$

---

## 3. Non-Linear Liquidity, ADV Participation Cap & Propagator Impact (`TransientPermanentImpactModel`)

- **Physical Units Guarantee:** Daily volatility $\sigma^{\text{phys}}_{i,t} > 0$ and ADV $\text{ADV}^{\text{phys}}_{i,t} > 10^3$ are strictly positive physical quantities (`validate_physical_units` fails closed on z-scored/negative inputs).
- **Hard ADV Participation Cap & Carryover Queue:**
  $$\Delta w^{\max}_{i,t} = \frac{p_{i,t} \cdot \pi_{\max} \cdot \text{ADV}^{\text{phys}}_{i,t}}{\text{NAV}_t}, \quad \Delta w^{\text{exec}}_{i,t} = \operatorname{clip}(\Delta w^{\text{pre}}_{i,t},\, -\Delta w^{\max}_{i,t},\, \Delta w^{\max}_{i,t}),$$
  where $p_{i,t} \in [p_{\min}, 1]$ is the RL policy's learned ADV pacing schedule. Any unfilled remainder $\Delta w^{\text{req}}_{i,t} - \Delta w^{\text{exec}}_{i,t}$ persists in `carryover_queue`.
- **Dynamic Volatility / VIX Bid-Ask Spread:**
  $$S_{i,t} = S_0 \left(1 + \beta_\sigma \left(\frac{\sigma^{\text{phys}}_{i,t}}{\sigma_{\text{ref}}} - 1\right)_+ + \beta_{\text{VIX}} \left(\frac{\text{VIX}_t}{\text{VIX}_{\text{ref}}} - 1\right)_+\right) m^{\text{shock}}_{i,t}, \quad c^{\text{spread}}_t = \frac{1}{2}\sum_i |\Delta w^{\text{exec}}_{i,t}| S_{i,t}.$$
- **Almgren–Chriss Temporary + Two-Timescale Exponential Propagator Kernel (`*_traces`):**
  Let $q_{i,t} = \frac{|\Delta w^{\text{exec}}_{i,t}| \text{NAV}_t}{\text{ADV}^{\text{phys}}_{i,t}} \in [0, \pi_{\max}]$ and $s_{i,t} = \operatorname{sign}(\Delta w^{\text{exec}}_{i,t})$:
  1. **Temporary impact:** $c^{\text{temp}}_t = \sum_i |\Delta w^{\text{exec}}_{i,t}|\,\eta\,\sigma^{\text{phys}}_{i,t}\,\sqrt{q_{i,t}}$.
  2. **Transient propagator (`transient_impact_traces`, $\rho_{\text{tr}} = 0.60$):**
     $$J^{-}_{i,t} = \rho_{\text{tr}} J_{i,t-1}, \quad \Delta J_{i,t} = \kappa\,\sigma^{\text{phys}}_{i,t}\,s_{i,t}\,\sqrt{q_{i,t}}, \quad J_{i,t} = \operatorname{clip}(J^{-}_{i,t} + \Delta J_{i,t}, \pm 0.25),$$
     $$c^{\text{transient}}_t = \sum_i \left(\frac{1}{2}|\Delta w^{\text{exec}}_{i,t}|\,|\Delta J_{i,t}| + \max(\Delta w^{\text{exec}}_{i,t}\,J^{-}_{i,t},\, 0)\right) \ge 0.$$
  3. **Permanent propagator (`permanent_impact_traces`, $\rho_{\text{pm}} = 0.95$):**
     $$P^{-}_{i,t} = \rho_{\text{pm}} P_{i,t-1}, \quad \Delta P_{i,t} = \gamma\,\sigma^{\text{phys}}_{i,t}\,s_{i,t}\,\sqrt{q_{i,t}}, \quad P_{i,t} = \operatorname{clip}(P^{-}_{i,t} + \Delta P_{i,t}, \pm 0.25),$$
     $$c^{\text{perm}}_t = \sum_i \left(\frac{1}{2}|\Delta w^{\text{exec}}_{i,t}|\,|\Delta P_{i,t}| + \max(\Delta w^{\text{exec}}_{i,t}\,P^{-}_{i,t},\, 0)\right) \ge 0.$$

---

## 4. 10-Scenario Institutional Adversarial Stress Matrix

| ID | Scenario Name | Physical Microstructure & Regime Stress | Primary Failure Mode Exposed |
|---:|---|---|---|
| `0` | `normal_liquid` | Baseline vol, full ADV, normal spreads | Cost-drag vs alpha baseline |
| `1` | `flash_crash_liquidity_vacuum` | $-9\%$ beta-weighted crash + $-80\%$ ADV vacuum + $5\times$ spread blowout + $3.5\times$ vol/VIX | Liquidity-blind high turnover & spread explosion |
| `2` | `cn_limit_down_cascade_3d` | 3-day consecutive board limit-down (`-10%/-20%/-5%`) on 35% of universe | Trapped unsellable CN inventory & forced carry |
| `3` | `halt_delisting_jump_neg90` | 2-day sudden trading halt (0 fills) + $-90\%$ terminal delisting jump on Day 4 | Survivorship bias & frozen-share gap risk |
| `4` | `short_squeeze_borrow_10x` | $+16\%$ upward squeeze on low-alpha shorts + $10\times$ HTB borrow spike | Short-book blowup & borrow carry hemorrhage |
| `5` | `historical_vol_shock_08_15_20_22` | $3.5\times$ multi-wave crisis vol/VIX & $2.8\times$ spread widening | Regime non-stationarity & tail drawdown |
| `6` | `stale_corrupted_quote_burst` | 40% frozen stale quotes + 15% injected `NaN` bursts on periodic steps | NaN poisoning & stale-feature hallucination |
| `7` | `regime_correlation_breakdown` | Common systemic shock + cross-sectional factor sign inversion | Diversification collapse & alpha rotation |
| `8` | `microcap_illiquidity_trap` | $-95\%$ ADV collapse + $8\times$ spread on 35% universe subset | Partial fill backlog & square-root impact trap |
| `9` | `pure_noise_whipsaw` | High-frequency pure-noise alpha & alternating whipsaw returns | Over-trading churn under hard `gross_floor >= 0.65` |

---

## 5. Beyond-SOTA `CausalDROFlowExecutionPolicy`

`CausalDROFlowExecutionPolicy` upgrades Wave-6 `RectifiedFlowSafePolicy` + `OrthogonalGradientProjector (OGP)` + `VerifiableSimPO` with **CVaR-Constrained Distributionally Robust Execution**:

1. **$O(N)$ Asset-Conditioned Context Encoder:** Encodes per-asset causal features (`z_fam`, `w_prev`, `sellable_inventory`, `locked_buy_inventory`, `carryover_queue`, `transient/permanent_impact_traces`, `log_sigma_phys`, `log_adv_phys`, `ssr_flag`, `mask`) with $O(N)$ masked mean+std pooling into global context $c_t \in \mathbb{R}^{B \times H_g}$. Zero $N \times N$ matrices.
2. **4-Step RK2 Rectified Flow Velocity Field:** Integrates $dz/d\tau = v_\theta(z_\tau, \tau \mid c_t)$ over $\tau \in [0, 1]$ to generate risk-and-execution controls $z_1 \in \mathbb{R}^{B \times C}$.
3. **Dual $O(N)$ FiLM Execution Heads:**
   - **Target Weights:** $w_{\text{target}} = \Pi_{\text{FM8}, g \ge 0.65}\!\left(f_w(\gamma(z_1) \odot h_{\text{asset}} + \beta(z_1))\right)$ (`post_proj_violation_rate == 0.0`).
   - **ADV Participation Pacing Schedule:** $p_{i,t} = p_{\min} + (1 - p_{\min})\,\sigma\!\left(f_p(h^{\text{mod}}_{i,t}, \log\sigma_{i,t}, \log\text{ADV}_{i,t})\right) \in [p_{\min}, 1]$.
4. **Distributional Rockafellar–Uryasev DRO-CVaR Critic & Joint Objective:**
   $$\widehat{\text{DRO-CVaR}}_\alpha = \eta + \frac{1}{1-\alpha}\frac{1}{K_q}\sum_{k=1}^{K_q}\max(-q_k - \eta, 0) + \rho_{\text{DRO}}\sqrt{\operatorname{Var}(-q) + \varepsilon},$$
   $$\mathcal{L} = \mathcal{L}_{\text{Flow}} + \mathcal{L}_{\text{VerifiableSimPO}} + \mathcal{L}_{\text{QuantileHuber}} + 0.25\,\mathcal{L}_{\text{RU-VaR}} + \lambda_{\text{CVaR}}(\widehat{\text{DRO-CVaR}}_\alpha - b)_+ + \mathcal{L}_{\text{Pacing/NonComp}},$$
   with zero-sync dual ascent on $\lambda_{\text{CVaR}}$ and `OGP` orthogonal gradient projection (`record_crisis_gradient` / `project_gradients_ogp_`) preventing crisis forgetting across multi-regime continual learning.

---

## 6. Verification Checklist & Edge-Case Coverage Matrix

| Verification Gate | Verified Requirement | Test Function |
|---|---|---|
| FM-8 & Holdout Seal | Rejects invalid market, CN naked-short, `gross_floor < 0.65`, `day >= 19723`, z-scored `sigma`/`ADV` | `test_fail_closed_fm8_gross_floor_seal_and_physical_units` |
| CN Hard `T+1` Lock | Same-day sells strictly `0.0`; unlocks cleanly on `t+1`; 10 bps sell-only stamp duty | `test_cn_hard_t_plus_1_sellable_inventory_lock_mathematically_enforced` |
| CN Board Limits & Halts | Exact `±10%` Main / `±20%` ChiNext-STAR / `±5%` ST buy/sell blocks; halt freeze + `-15%` reopen gap | `test_cn_board_aware_price_limits_and_trading_halt_reopen_gap` |
| CN Hedged Mode | `csi300_hedged` reduces `-6%` crash drawdown with explicit futures hedge cost | `test_cn_csi300_hedged_mode_reduces_crash_drawdown_with_explicit_hedge_cost` |
| US Settlement Physics | Next-open execution lag (`0` overnight gap capture), GC/HTB borrow, SEC 201 SSR uptick/downtick, margin liquidation, `-90%` delisting permanent closeout | `test_us_borrow_ssr_margin_liquidation_delisting_and_execution_lag` |
| ADV Cap & Propagator | Exact 5% ADV partial fill + carryover drain, `transient_impact_traces` $\rho^k$ decay, continuation impact surcharge, dynamic VIX/vol spread | `test_adv_partial_fills_carryover_queue_and_propagator_decay` |
| 10 Stress Scenarios + Auditor | Both US & CN: `all_invariants_pass`, `net <= gross`, `gross >= 0.65` (defeats `w=0` cheat), `post_proj_violation_rate == 0.0`, `1x/2x/3x` monotonicity, `0.0` causality leak | `test_all_10_scenarios_anti_reward_hacking_and_zero_future_peek` |
| Policy Learning + Zero Syncs | `ZeroSyncAndCuSolverDispatchGuard == 0`, `100%` live grads across all parameters, OGP residual `< 1e-4`, loss decreases under AdamW | `test_causal_dro_flow_policy_learning_live_grads_ogp_and_zero_syncs` |
| Zero Dynamo Graph Breaks | `torch._dynamo.explain(policy)` reports `graph_break_count == 0` for both US & CN | `test_zero_dynamo_graph_breaks_on_policy` |
| Scale & Edge Safety | `N=0`, `N=1`, `NaN`/`Inf` finite forward & backward grads; `O(N)` scaling to `N=6,000` with `0` syncs & `0` violations | `test_o_n_scaling_to_6000_and_n0_n1_nan_autograd_safety` |
| Red-Team Hardening (`#668`) | Pacing-throttle cash-hiding (`pacing=0.01`) rejected by auditor; US margin liquidation preserves halted shares & hard 5% ADV cap; `1e8..1e20` logits achieve `0.0` violations; zero dead `weight_head` bias across seeds; `NaN`/`Inf` config validators fail closed | `test_redteam_668_all_5_exploits_fixed_and_guarded` |
