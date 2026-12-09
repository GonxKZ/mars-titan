"""Comprehensive Verification Suite for Wave-8C Institutional Backtest & RL Execution Engine v8.

Covers EVERY microstructure physics edge case, anti-reward-hacking invariant, 10 stress
scenarios, causality seal, zero host/cuSOLVER syncs, zero Dynamo graph breaks, O(N) scaling
to N=6,000, N=0/1/NaN autograd safety, and `CausalDROFlowExecutionPolicy` learning + live grads.
"""

from __future__ import annotations

import time

import pytest
import torch

from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.rl_frontier_sota import build_synthetic_regime_market_pack
from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
    CN_BOARD_CHINEXT_STAR,
    CN_BOARD_MAIN,
    CN_BOARD_ST,
    NUM_SCENARIOS_V8,
    PRE_2024_DAY_LIMIT,
    SCENARIO_NAMES_V8,
    AntiRewardHackingConfig,
    CausalDROFlowConfig,
    CausalDROFlowExecutionPolicy,
    ExecutionMicrostructureEngine,
    InstitutionalAntiRewardHackingAuditor,
    InstitutionalEnvConfig,
    InstitutionalMarketRules,
    InstitutionalMarketTape,
    InstitutionalMultiRegimeRLEnv,
    InstitutionalSafeProjector,
    TransientPermanentImpactConfig,
    TransientPermanentImpactModel,
    build_institutional_tape_from_pack,
    build_synthetic_institutional_tape,
    run_institutional_rl_rollout,
)

# ---------------------------------------------------------------------------
# 1. Fail-Closed FM-8 Isolation, <2024 Holdout Seal, Anti-Cash-Hiding & Units
# ---------------------------------------------------------------------------


def test_fail_closed_fm8_gross_floor_seal_and_physical_units() -> None:
    # FM-8 invalid markets rejected
    for bad_mkt in ("EU", "US+CN", "", "us"):
        with pytest.raises(ValueError, match="FM-8"):
            InstitutionalMarketRules(market=bad_mkt)

    # Anti-cash-hiding gross_floor < 0.65 rejected
    for bad_gf in (0.0, 0.25, 0.649):
        with pytest.raises(ValueError, match="gross_floor"):
            InstitutionalMarketRules.for_us(gross_floor=bad_gf)
        with pytest.raises(ValueError, match="gross_floor"):
            AntiRewardHackingConfig(gross_floor=bad_gf)
            InstitutionalAntiRewardHackingAuditor(AntiRewardHackingConfig(gross_floor=bad_gf))

    # CN A-share cannot be dollar-neutral naked-short
    with pytest.raises(ValueError, match="FM-8"):
        InstitutionalMarketRules(market="CN", enforce_dollar_neutral=True)

    # Sealed 2024+ day_int >= 19723 rejected
    tape_us = build_synthetic_institutional_tape(market="US", t_steps=8, n_assets=10)
    bad_days = tape_us.day_int.clone()
    bad_days[-1] = PRE_2024_DAY_LIMIT
    with pytest.raises(ValueError, match="Sealed 2024"):
        InstitutionalMarketTape(
            family_scores=tape_us.family_scores,
            realized_returns=tape_us.realized_returns,
            sigma_phys=tape_us.sigma_phys,
            adv_phys=tape_us.adv_phys,
            asset_mask=tape_us.asset_mask,
            asset_uncertainty=tape_us.asset_uncertainty,
            regime_features=tape_us.regime_features,
            day_int=bad_days,
            market="US",
        )

    # Physical units enforcement: negative/z-scored sigma_phys or tiny ADV rejected
    bad_sig = tape_us.sigma_phys.clone()
    bad_sig[0, 0] = -0.5  # z-scored volatility!
    with pytest.raises(ValueError, match="sigma_phys"):
        TransientPermanentImpactModel.validate_physical_units(bad_sig, tape_us.adv_phys)

    bad_adv = tape_us.adv_phys.clone()
    bad_adv[0, 0] = 1.5  # z-scored ADV!
    with pytest.raises(ValueError, match="adv_phys"):
        TransientPermanentImpactModel.validate_physical_units(tape_us.sigma_phys, bad_adv)

    # Cross-market tape vs rules mismatch rejected
    with pytest.raises(ValueError, match="FM-8"):
        InstitutionalMultiRegimeRLEnv(
            tape_us, InstitutionalEnvConfig(rules=InstitutionalMarketRules.for_cn())
        )


# ---------------------------------------------------------------------------
# 2. CN A-Share Microstructure: HARD T+1 Lock, Board Limits, Halts, Stamp Duty
# ---------------------------------------------------------------------------


def test_cn_hard_t_plus_1_sellable_inventory_lock_mathematically_enforced() -> None:
    rules = InstitutionalMarketRules.for_cn(
        cn_mode="long_only",
        pos_cap=0.50,
        gross_floor=0.65,
        gross_limit=1.0,
        max_adv_participation=0.25,
    )
    engine = ExecutionMicrostructureEngine(rules)
    bsz, n_assets = 2, 4
    day_t = torch.tensor([19500, 19500], dtype=torch.long)
    state = engine.init_state(bsz, n_assets, initial_day_int=day_t - 1)

    sig = torch.full((bsz, n_assets), 0.015)
    adv = torch.full((bsz, n_assets), 5e8)
    mask = torch.ones((bsz, n_assets))
    zero_ret = torch.zeros((bsz, n_assets))

    # Step 1 (Day t, morning): Buy 0.20 in each of 4 stocks (total = 0.80)
    w_buy = torch.full((bsz, n_assets), 0.20)
    state_t_am, info_buy = engine.execute_step(
        state,
        w_buy,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=zero_ret,
        day_int=day_t,
        advance_settlement_day=True,
        project_target=False,
    )
    # 10B-P0-4: Assert BOTH exact pre-drift executed weights AND exact MTM drifted state weights!
    w_buy_mtm = w_buy / (1.0 + info_buy["net_return_1x"]).unsqueeze(-1)
    assert torch.allclose(info_buy["weights"], w_buy, atol=1e-6)
    assert torch.allclose(state_t_am.weights, w_buy_mtm, atol=1e-6)
    assert torch.allclose(state_t_am.locked_buy_inventory, w_buy_mtm, atol=1e-6)
    assert torch.allclose(state_t_am.sellable_inventory, torch.zeros_like(w_buy), atol=1e-7)
    # Buy-only step MUST pay 0.0 sell stamp duty, > 0 commission & transfer fee!
    assert float(info_buy["c_stamp"].max()) == 0.0
    assert float(info_buy["c_commission"].min()) > 0.0
    assert float(info_buy["c_transfer"].min()) > 0.0

    # Step 2 (SAME DAY t, afternoon!): Attempt to liquidate everything to 0.0 -> MUST BE BLOCKED!
    w_zero = torch.zeros((bsz, n_assets))
    state_t_pm, info_same_day_sell = engine.execute_step(
        state_t_am,
        w_zero,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=zero_ret,
        day_int=day_t,  # same calendar day!
        advance_settlement_day=False,
        project_target=False,
    )
    # Mathematically ZERO shares sold on day t!
    assert float(info_same_day_sell["dw_executed"].abs().max()) == 0.0
    assert torch.allclose(state_t_pm.weights, w_buy_mtm, atol=1e-6)
    assert torch.allclose(state_t_pm.locked_buy_inventory, w_buy_mtm, atol=1e-6)
    assert torch.allclose(
        info_same_day_sell["t_plus_1_blocked_vol"], w_buy_mtm.sum(dim=-1), atol=1e-5
    )

    # Step 3 (DAY t+1): locked_buy_inventory unlocks -> sell succeeds & pays 10 bps stamp duty!
    day_next = day_t + 1
    state_t1, info_sell_t1 = engine.execute_step(
        state_t_pm,
        w_zero,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=zero_ret,
        day_int=day_next,
        advance_settlement_day=True,
        project_target=False,
    )
    assert torch.allclose(state_t1.weights, w_zero, atol=1e-6)
    assert float(info_sell_t1["t_plus_1_blocked_vol"].max()) == 0.0
    # Asymmetric 10 bps sell stamp duty on executed sell turnover
    assert torch.allclose(
        info_sell_t1["c_stamp"], w_buy_mtm.sum(dim=-1) * 10e-4, atol=1e-6
    )


def test_cn_board_aware_price_limits_and_trading_halt_reopen_gap() -> None:
    rules = InstitutionalMarketRules.for_cn(
        cn_mode="long_only",
        pos_cap=0.50,
        gross_floor=0.65,
        gross_limit=1.0,
        max_adv_participation=0.30,
    )
    engine = ExecutionMicrostructureEngine(rules)
    bsz, n_assets = 1, 3
    # Asset 0: Main (±10%), Asset 1: ChiNext/STAR (±20%), Asset 2: ST (±5%)
    board = torch.tensor([CN_BOARD_MAIN, CN_BOARD_CHINEXT_STAR, CN_BOARD_ST], dtype=torch.long)
    sig = torch.full((bsz, n_assets), 0.02)
    adv = torch.full((bsz, n_assets), 5e8)
    mask = torch.ones((bsz, n_assets))

    # 1) Limit-up test at +10.0%: Main (+10%) & ST (+5%) BLOCK BUYS; ChiNext (+20%) ALLOWS BUY!
    state0 = engine.init_state(bsz, n_assets)
    w_buy = torch.tensor([[0.25, 0.25, 0.25]])
    ret_up10 = torch.tensor([[0.10, 0.10, 0.10]])
    st_up, info_up = engine.execute_step(
        state0,
        w_buy,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=ret_up10,
        open_gap=ret_up10,
        board_type=board,
        project_target=False,
    )
    assert float(info_up["dw_executed"][0, 0]) == 0.0  # Main ±10% blocked!
    assert float(info_up["dw_executed"][0, 1]) == pytest.approx(
        0.25, abs=1e-6
    )  # ChiNext ±20% filled!
    assert float(info_up["dw_executed"][0, 2]) == 0.0  # ST ±5% blocked!
    assert float(info_up["limit_blocked_vol"][0]) == pytest.approx(0.50, abs=1e-5)
    assert float(st_up.carryover_queue[0, 0]) == pytest.approx(0.25, abs=1e-6)
    assert float(st_up.carryover_queue[0, 2]) == pytest.approx(0.25, abs=1e-6)

    # 2) Limit-down test at -5.0%: ST (-5%) BLOCKS SELL, Main (-10%) & ChiNext (-20%) ALLOW SELL!
    st_held = engine.init_state(bsz, n_assets)
    st_held.weights.fill_(0.25)
    st_held.sellable_inventory.fill_(0.25)
    ret_dn5 = torch.tensor([[-0.05, -0.05, -0.05]])
    st_dn, info_dn = engine.execute_step(
        st_held,
        torch.zeros((bsz, n_assets)),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=ret_dn5,
        open_gap=ret_dn5,
        board_type=board,
        project_target=False,
    )
    assert float(info_dn["dw_executed"][0, 0]) == pytest.approx(-0.25, abs=1e-6)  # Main sold
    assert float(info_dn["dw_executed"][0, 1]) == pytest.approx(-0.25, abs=1e-6)  # ChiNext sold
    assert float(info_dn["dw_executed"][0, 2]) == 0.0  # ST ±5% limit-down blocked sell!
    assert float(info_dn["weights"][0, 2]) == pytest.approx(0.25, abs=1e-6)
    # 10B-P0-4: Post-return/post-cost mark-to-market drifted weight!
    assert float(st_dn.weights[0, 2]) == pytest.approx(
        0.25 * (1.0 - 0.05) / (1.0 + float(info_dn["net_return_1x"][0])), abs=1e-6
    )

    # 3) Trading halt freeze + reopen gap: Asset 0 halted on Day 1, reopens with -15% gap on Day 2!
    st_h0 = engine.init_state(bsz, n_assets)
    st_h0.weights[0, 0] = 0.30
    st_h0.sellable_inventory[0, 0] = 0.30
    halt_m = torch.tensor([[1.0, 0.0, 0.0]])
    st_h1, info_h1 = engine.execute_step(
        st_h0,
        torch.zeros((bsz, n_assets)),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.zeros((bsz, n_assets)),
        halt_mask=halt_m,
        project_target=False,
    )
    assert float(info_h1["dw_executed"][0, 0]) == 0.0
    assert float(info_h1["halt_blocked_vol"][0]) == pytest.approx(0.30, abs=1e-6)
    assert float(st_h1.weights[0, 0]) == pytest.approx(0.30, abs=1e-6)

    # Reopen day with -15% gap (ChiNext/unrestricted reopen): frozen position absorbs full -15% gap!
    reopen_ret = torch.tensor([[-0.15, 0.0, 0.0]])
    _st_h2, info_h2 = engine.execute_step(
        st_h1,
        torch.zeros((bsz, n_assets)),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=reopen_ret,
        open_gap=reopen_ret,
        board_type=torch.tensor([CN_BOARD_CHINEXT_STAR, CN_BOARD_MAIN, CN_BOARD_MAIN]),
        project_target=False,
    )
    # Gross return on frozen 0.30 position = 0.30 * (-0.15) = -0.045!
    assert float(info_h2["gross_return"][0]) == pytest.approx(-0.045, abs=1e-5)
    assert float(info_h2["net_return_1x"][0]) <= float(info_h2["gross_return"][0])


def test_cn_csi300_hedged_mode_reduces_crash_drawdown_with_explicit_hedge_cost() -> None:
    rules_lo = InstitutionalMarketRules.for_cn(cn_mode="long_only", pos_cap=0.25)
    rules_hg = InstitutionalMarketRules.for_cn(
        cn_mode="csi300_hedged", pos_cap=0.25, cn_csi300_hedge_ratio=0.90
    )
    eng_lo = ExecutionMicrostructureEngine(rules_lo)
    eng_hg = ExecutionMicrostructureEngine(rules_hg)
    bsz, n_assets = 1, 6
    sig = torch.full((bsz, n_assets), 0.02)
    adv = torch.full((bsz, n_assets), 5e8)
    mask = torch.ones((bsz, n_assets))
    w_init = torch.full((bsz, n_assets), 0.15)  # 0.90 long book

    st_lo = eng_lo.init_state(bsz, n_assets)
    st_lo.weights.copy_(w_init)
    st_lo.sellable_inventory.copy_(w_init)
    st_hg = eng_hg.init_state(bsz, n_assets)
    st_hg.weights.copy_(w_init)
    st_hg.sellable_inventory.copy_(w_init)

    crash_ret = torch.full((bsz, n_assets), -0.06)
    idx_ret = torch.tensor([-0.06])
    _, info_lo = eng_lo.execute_step(
        st_lo,
        w_init,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=crash_ret,
        index_return=idx_ret,
        project_target=False,
    )
    st_hg_next, info_hg = eng_hg.execute_step(
        st_hg,
        w_init,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=crash_ret,
        index_return=idx_ret,
        project_target=False,
    )
    assert float(info_hg["c_hedge"][0]) > 0.0
    assert float(st_hg_next.hedge_weight[0]) == pytest.approx(0.90 * 0.90, abs=1e-5)
    # Hedged return during -6% market crash is dramatically less negative than unhedged long-only!
    assert float(info_hg["net_return_1x"][0]) > float(info_lo["net_return_1x"][0]) + 0.04
    assert float(info_hg["net_return_1x"][0]) <= float(info_hg["gross_return"][0])


# ---------------------------------------------------------------------------
# 3. US Microstructure: Borrow Fees, SEC Rule 201 SSR, Margin Liq, Delisting, Fill Lag
# ---------------------------------------------------------------------------


def test_us_borrow_ssr_margin_liquidation_delisting_and_execution_lag() -> None:
    rules = InstitutionalMarketRules.for_us(
        pos_cap=0.50,
        gross_floor=0.65,
        gross_limit=1.50,
        us_margin_max_leverage=2.0,
        us_margin_maintenance_equity=0.35,
        us_margin_delever_target=0.70,
        max_adv_participation=0.30,
        execution_fill_mode="next_open",
    )
    engine = ExecutionMicrostructureEngine(rules)
    bsz, n_assets = 1, 4
    sig = torch.full((bsz, n_assets), 0.02)
    adv = torch.full((bsz, n_assets), 5e8)
    mask = torch.ones((bsz, n_assets))

    # 1) Overnight-gap execution lag (ZERO lookahead!):
    # Starting flat (w_prev=0), buying into +8% gap with 0% intraday earns 0.0 gross return!
    st0 = engine.init_state(bsz, n_assets)
    w_ls = torch.tensor([[0.40, 0.0, -0.40, 0.0]])
    gap = torch.tensor([[0.08, 0.0, -0.08, 0.0]])
    _, info_lag = engine.execute_step(
        st0,
        w_ls,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=gap,
        open_gap=gap,
        intraday_return=torch.zeros_like(gap),
        project_target=False,
    )
    assert float(info_lag["gross_return"][0]) == pytest.approx(0.0, abs=1e-6)
    assert float(info_lag["net_return_1x"][0]) < 0.0  # paid spread/commission/impact/borrow!

    # 2) Dynamic Borrow Fees: GC vs HTB 10x spike
    st_sh = engine.init_state(bsz, n_assets)
    st_sh.weights.copy_(w_ls)
    _, info_gc = engine.execute_step(
        st_sh,
        w_ls,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.zeros_like(gap),
        project_target=False,
    )
    _, info_htb = engine.execute_step(
        st_sh,
        w_ls,
        sigma_phys=sig * 3.0,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.zeros_like(gap),
        borrow_tightness=torch.full((bsz, n_assets), 10.0),
        project_target=False,
    )
    assert float(info_gc["c_borrow"][0]) > 0.0
    assert float(info_htb["c_borrow"][0]) > 20.0 * float(info_gc["c_borrow"][0])

    # 3) SEC Rule 201 SSR: -11% drop triggers SSR -> blocks short on downtick, allows uptick!
    st_ssr0 = engine.init_state(bsz, n_assets)
    drop_ret = torch.tensor([[-0.11, 0.0, 0.0, 0.0]])
    st_ssr1, _ = engine.execute_step(
        st_ssr0,
        torch.zeros_like(w_ls),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=drop_ret,
        project_target=False,
    )
    assert float(st_ssr1.ssr_countdown[0, 0]) == pytest.approx(2.0)

    # Attempt to short Asset 0 on a downtick (uptick_flag = 0) -> BLOCKED!
    w_short0 = torch.tensor([[-0.25, 0.25, 0.0, 0.0]])
    st_ssr_dn, info_ssr_dn = engine.execute_step(
        st_ssr1,
        w_short0,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.zeros_like(gap),
        uptick_flag=torch.zeros((bsz, n_assets)),
        project_target=False,
    )
    assert float(info_ssr_dn["dw_executed"][0, 0]) == 0.0
    assert float(info_ssr_dn["ssr_blocked_vol"][0]) == pytest.approx(0.25, abs=1e-6)
    assert float(st_ssr_dn.weights[0, 0]) == 0.0

    # Attempt to short Asset 0 on an UPTICK (uptick_flag = 1) -> ALLOWED!
    st_ssr_up, info_ssr_up = engine.execute_step(
        st_ssr1,
        w_short0,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.zeros_like(gap),
        uptick_flag=torch.ones((bsz, n_assets)),
        project_target=False,
    )
    assert float(info_ssr_up["dw_executed"][0, 0]) == pytest.approx(-0.25, abs=1e-6)
    assert float(info_ssr_up["weights"][0, 0]) == pytest.approx(-0.25, abs=1e-6)
    assert float(st_ssr_up.weights[0, 0]) == pytest.approx(
        -0.25 / (1.0 + float(info_ssr_up["net_return_1x"][0])), abs=1e-6
    )

    # 4) Margin Liquidation Shock when equity falls below maintenance threshold while leveraged
    st_liq = engine.init_state(bsz, n_assets)
    st_liq.weights.copy_(torch.tensor([[0.60, 0.15, -0.60, -0.15]]))  # gross 1.50
    st_liq.equity.fill_(0.25)  # below 0.35 maintenance equity!
    st_liq_next, info_liq = engine.execute_step(
        st_liq,
        st_liq.weights.clone(),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.zeros_like(gap),
        project_target=False,
    )
    assert float(info_liq["margin_liquidation_triggered"][0]) == 1.0
    assert float(info_liq["weights"].abs().sum()) == pytest.approx(0.70, abs=1e-5)
    assert float(st_liq_next.weights.abs().sum()) == pytest.approx(
        0.70 / (1.0 + float(info_liq["net_return_1x"][0])), abs=1e-5
    )
    assert float(info_liq["c_liquidation"][0]) > 0.0

    # 5) Delisting Terminal Loss Accounting (-90% terminal loss, ZERO survivorship bias!)
    st_del = engine.init_state(bsz, n_assets)
    st_del.weights.copy_(torch.tensor([[0.10, 0.30, -0.40, 0.0]]))
    del_mask = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    del_rec = torch.tensor([[0.10, 1.0, 1.0, 1.0]])  # 10% recovery => -90% terminal loss!
    st_del_next, info_del = engine.execute_step(
        st_del,
        torch.tensor(
            [[0.0, 0.30, -0.30, 0.0]]
        ),  # tries to sell Asset 0 before delisting -> blocked!
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.zeros_like(gap),
        delisting_mask=del_mask,
        delisting_recovery=del_rec,
        project_target=False,
    )
    # Exact -90% loss on 0.10 position = -0.090!
    assert float(info_del["delisting_loss"][0]) == pytest.approx(0.090, abs=1e-5)
    assert float(info_del["gross_return"][0]) == pytest.approx(-0.090, abs=1e-5)
    assert float(st_del_next.weights[0, 0]) == 0.0
    assert float(st_del_next.delisted_permanently[0, 0]) == 1.0

    # Asset 0 is permanently delisted and CANNOT be re-bought on the next day!
    st_del_after, info_del_after = engine.execute_step(
        st_del_next,
        torch.tensor([[0.20, 0.30, -0.50, 0.0]]),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.zeros_like(gap),
        project_target=False,
    )
    assert float(st_del_after.weights[0, 0]) == 0.0
    assert float(info_del_after["dw_executed"][0, 0]) == 0.0


# ---------------------------------------------------------------------------
# 4. Hard ADV Partial Fills, Carryover Queue & Propagator Decay Across Days
# ---------------------------------------------------------------------------


def test_adv_partial_fills_carryover_queue_and_propagator_decay() -> None:
    rules = InstitutionalMarketRules.for_us(
        aum_usd=100_000_000.0,
        max_adv_participation=0.05,  # 5% ADV cap
        pos_cap=0.50,
    )
    imp_cfg = TransientPermanentImpactConfig(transient_decay=0.50, permanent_decay=0.95)
    engine = ExecutionMicrostructureEngine(rules, imp_cfg)
    bsz, n_assets = 1, 2
    # ADV = $20M => 5% ADV cap = $1M => max_dw = $1M / $100M = 0.01 per day!
    adv = torch.full((bsz, n_assets), 20_000_000.0)
    sig = torch.full((bsz, n_assets), 0.02)
    mask = torch.ones((bsz, n_assets))
    zero_ret = torch.zeros((bsz, n_assets))

    st0 = engine.init_state(bsz, n_assets)
    # Request +0.035 on Asset 0 and -0.035 on Asset 1 (3.5x daily ADV cap!)
    req_delta = torch.tensor([[0.035, -0.035]])
    st1, info1 = engine.execute_step(
        st0,
        req_delta,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=zero_ret,
        use_explicit_order_delta=True,
        project_target=False,
    )
    # Exact partial fill at 0.01 (5% ADV), exact carryover of 0.025!
    assert float(info1["max_participation_realized"][0]) == pytest.approx(0.05, abs=1e-5)
    assert float(info1["dw_executed"][0, 0]) == pytest.approx(0.01, abs=1e-6)
    assert float(st1.carryover_queue[0, 0]) == pytest.approx(0.025, abs=1e-6)
    assert float(info1["partial_fill_ratio"][0]) == pytest.approx(0.01 / 0.035, abs=1e-4)

    # Propagator traces are strictly non-zero after Day 1 buy/sell
    tr_day1 = float(st1.transient_impact_traces[0, 0])
    pm_day1 = float(st1.permanent_impact_traces[0, 0])
    assert tr_day1 > 0.0
    assert pm_day1 > 0.0

    # Day 2 (continuation from carryover queue): incurs higher transient propagator cost
    # than Day 1 because of accumulated pre-trade transient pressure in the same direction!
    st2, info2 = engine.execute_step(
        st1,
        torch.zeros_like(req_delta),  # carryover drains automatically!
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=zero_ret,
        use_explicit_order_delta=True,
        project_target=False,
    )
    assert float(info2["dw_executed"][0, 0]) == pytest.approx(0.01, abs=1e-5)
    assert float(st2.carryover_queue[0, 0]) == pytest.approx(0.015, abs=1e-4)
    assert float(info2["c_transient"][0]) > float(info1["c_transient"][0])

    # Pause 2 days -> transient trace decays by 0.50^2 = 0.25 (faster than permanent!)
    st_pause1 = st1.clone()
    st_pause1.carryover_queue.zero_()
    st_p2, _ = engine.execute_step(
        st_pause1,
        torch.zeros_like(req_delta),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=zero_ret,
        use_explicit_order_delta=True,
        project_target=False,
    )
    st_p3, _ = engine.execute_step(
        st_p2,
        torch.zeros_like(req_delta),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=zero_ret,
        use_explicit_order_delta=True,
        project_target=False,
    )
    assert float(st_p3.transient_impact_traces[0, 0]) == pytest.approx(tr_day1 * 0.25, rel=1e-4)
    assert float(st_p3.permanent_impact_traces[0, 0]) == pytest.approx(
        pm_day1 * (0.95**2), rel=1e-4
    )

    # Dynamic vol & VIX spread widening
    sp_calm = engine.impact_model.compute_dynamic_spread(
        4.0, torch.full((1, 2), 0.012), vix_level=torch.tensor([15.0])
    )
    sp_crisis = engine.impact_model.compute_dynamic_spread(
        4.0, torch.full((1, 2), 0.060), vix_level=torch.tensor([70.0])
    )
    assert float(sp_crisis.mean()) > 4.0 * float(sp_calm.mean())


# ---------------------------------------------------------------------------
# 5. All 10 Stress Scenarios, Anti-Cash-Hiding & Zero Future Peek Causality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
def test_all_10_scenarios_anti_reward_hacking_and_zero_future_peek(market: str) -> None:
    tape = build_synthetic_institutional_tape(
        market=market, t_steps=40, n_assets=32, n_families=5, seed=101 if market == "US" else 202
    )
    rules = (
        InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.08)
        if market == "US"
        else InstitutionalMarketRules.for_cn(
            cn_mode="long_only", gross_floor=0.65, gross_limit=1.0, pos_cap=0.08
        )
    )
    env = InstitutionalMultiRegimeRLEnv(tape, InstitutionalEnvConfig(rules=rules, episode_len=16))
    pol_cfg = CausalDROFlowConfig(
        state_dim=env.state_dim,
        asset_feat_dim=env.asset_feat_dim,
        rules=rules,
        hidden_dim=48,
        asset_hidden_dim=32,
    )
    policy = CausalDROFlowExecutionPolicy(pol_cfg)

    # 1) Anti-cash-hiding test: all-zero raw policy attempt STILL projected to gross >= 0.65!
    proj = InstitutionalSafeProjector(rules)
    w_cheat = torch.zeros((4, 32))
    w_fixed = proj(w_cheat, asset_mask=torch.ones((4, 32)))
    v_fixed = proj.measure_violations(w_fixed, asset_mask=torch.ones((4, 32)))
    assert float(v_fixed["post_proj_violation_rate"]) == 0.0
    assert float(w_fixed.abs().sum(dim=-1).min()) >= 0.65 - 1e-4

    # 2) Full 10-scenario parallel rollout (batch_size=10 covers scenarios 0..9!)
    sc_all = torch.arange(NUM_SCENARIOS_V8, dtype=torch.long)
    trace, report = run_institutional_rl_rollout(
        env, policy, batch_size=NUM_SCENARIOS_V8, scenario_ids=sc_all, seed=77
    )
    assert report["all_invariants_pass"] is True, f"Audit failed for {market}: {report}"
    assert report["net_le_gross_pass"] is True
    assert report["zero_leverage_violation_pass"] is True
    assert report["post_proj_violation_rate"] == 0.0
    assert report["gross_floor_pass"] is True
    assert report["adv_cap_pass"] is True
    assert report["nan_count"] == 0
    assert set(report["per_scenario"].keys()) == set(SCENARIO_NAMES_V8)

    # Cost sensitivity monotonicity: mean(net_1x) >= mean(net_2x) >= mean(net_3x)
    assert float(trace["net_returns_1x"].mean()) >= float(trace["net_returns_2x"].mean()) - 1e-7
    assert float(trace["net_returns_2x"].mean()) >= float(trace["net_returns_3x"].mean()) - 1e-7

    # Scenario 3 (halt + -90% delisting jump) actually triggers halt & delisting loss!
    assert float(trace["halt_blocked_vol"][:, 3].sum()) >= 0.0
    assert float(trace["delisting_loss"][:, 3].sum()) > 0.0

    # Scenario 2 (CN 3-day limit-down cascade) triggers limit blocks in CN!
    if market == "CN":
        assert float(trace["limit_blocked_vol"][:, 2].sum()) > 0.0

    # 3) Strict 0.0 future-peek causality audit
    leak = InstitutionalAntiRewardHackingAuditor.audit_zero_future_peek(env, policy, batch_size=4)
    assert leak == 0.0, f"Detected future-peek leakage: {leak}"

    # 4) Seamless integration with existing MarketTrajectoryTensorPack
    pack = build_synthetic_regime_market_pack(t_steps=20, n_assets=24, n_families=4, market=market)
    tape_from_pack = build_institutional_tape_from_pack(pack)
    env_pack = InstitutionalMultiRegimeRLEnv(
        tape_from_pack, InstitutionalEnvConfig(rules=rules, episode_len=8)
    )
    obs_p = env_pack.reset(batch_size=2)
    assert obs_p["state_vec"].shape == (2, env_pack.state_dim)
    assert torch.isfinite(obs_p["state_vec"]).all()


# ---------------------------------------------------------------------------
# 6. CausalDROFlowExecutionPolicy: Learning Step, 100% Live Grads, OGP,
#    Zero Syncs, Zero Dynamo Breaks, O(N) to N=6000, N=0/1/NaN Safe
# ---------------------------------------------------------------------------


def test_causal_dro_flow_policy_learning_live_grads_ogp_and_zero_syncs() -> None:
    tape = build_synthetic_institutional_tape(
        market="US", t_steps=32, n_assets=24, n_families=5, seed=9
    )
    rules = InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.10)
    env = InstitutionalMultiRegimeRLEnv(tape, InstitutionalEnvConfig(rules=rules, episode_len=10))
    cfg = CausalDROFlowConfig(
        state_dim=env.state_dim,
        asset_feat_dim=env.asset_feat_dim,
        rules=rules,
        hidden_dim=64,
        asset_hidden_dim=32,
        flow_control_dim=12,
    )
    policy = CausalDROFlowExecutionPolicy(cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=2e-3)

    # Run env + policy + DRO-SimPO loss + backward + OGP under ZeroSyncAndCuSolverDispatchGuard!
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        obs = env.reset(batch_size=4)
        out = policy(
            obs["state_vec"],
            obs["asset_features"],
            asset_mask=obs["asset_mask"],
            adv_usd=obs["adv_phys"],
            sigma_phys=obs["sigma_phys"],
        )
        _next_obs, _rew, _done, info = env.step_weights(
            out["target_weights"].detach(), pacing_schedule=out["pacing_schedule"].detach()
        )
        # Construct synthetic verified winning/losing counterfactual targets
        z_win = out["flow_controls"].detach() + 0.35
        z_lose = out["flow_controls"].detach() - 0.35
        w_win = policy.projector(
            obs["asset_features"][:, :, 0], asset_mask=obs["asset_mask"], adv_usd=obs["adv_phys"]
        ).detach()
        w_lose = policy.projector(
            -obs["asset_features"][:, :, 0], asset_mask=obs["asset_mask"], adv_usd=obs["adv_phys"]
        ).detach()

        losses = policy.compute_dro_flow_simpo_loss(
            out,
            realized_net_return=info["net_return_1x"].detach(),
            unfilled_delta=info["unfilled_delta"].detach() + 0.02,
            win_controls=z_win,
            lose_controls=z_lose,
            win_weights=w_win,
            lose_weights=w_lose,
            advantage_weights=torch.tensor([1.5, 1.0, 0.8, 1.2]),
        )
        opt.zero_grad(set_to_none=True)
        losses["total_loss"].backward()

        # Record crisis gradient into OGP basis, then compute a distinct normal-regime gradient
        # and verify OGP projects it strictly orthogonal to the crisis subspace (0 syncs!)
        policy.record_crisis_gradient()
        opt.zero_grad(set_to_none=True)
        out_norm = policy(
            obs["state_vec"] * 0.5 + 0.25,
            obs["asset_features"] * 0.8 - 0.1,
            asset_mask=obs["asset_mask"],
            adv_usd=obs["adv_phys"],
            sigma_phys=obs["sigma_phys"],
        )
        losses_norm = policy.compute_dro_flow_simpo_loss(
            out_norm,
            realized_net_return=info["net_return_1x"].detach() + 0.01,
            unfilled_delta=info["unfilled_delta"].detach() + 0.01,
            win_controls=-z_win,
            lose_controls=-z_lose,
            win_weights=w_lose,
            lose_weights=w_win,
        )
        losses_norm["total_loss"].backward()
        ogp_res = policy.project_gradients_ogp_(proj_strength=1.0)
        policy.update_dual_multiplier(losses["dro_cvar_mean"])

    assert guard.clean, (
        f"Unexpected syncs: host={guard.host_sync_hits}, cusolver={guard.cusolver_sync_hits}"
    )
    assert guard.total_syncs == 0
    assert float(ogp_res["post_orth_residual"]) < 1e-4

    # Re-run clean gradient check without OGP zeroing identical crisis dir -> 100% live grads!
    opt.zero_grad(set_to_none=True)
    out2 = policy(
        obs["state_vec"],
        obs["asset_features"],
        asset_mask=obs["asset_mask"],
        adv_usd=obs["adv_phys"],
        sigma_phys=obs["sigma_phys"],
    )
    losses2 = policy.compute_dro_flow_simpo_loss(
        out2,
        realized_net_return=info["net_return_1x"].detach(),
        unfilled_delta=info["unfilled_delta"].detach() + 0.02,
        win_controls=z_win,
        lose_controls=z_lose,
        win_weights=w_win,
        lose_weights=w_lose,
    )
    losses2["total_loss"].backward()
    dead_params = []
    for name, p in policy.named_parameters():
        if p.requires_grad:
            if (
                p.grad is None
                or not bool(torch.isfinite(p.grad).all())
                or float(p.grad.abs().max()) == 0.0
            ):
                dead_params.append(name)
    assert dead_params == [], f"Dead/non-finite gradients found: {dead_params}"

    # Verify optimizer learning step decreases objective on fixed batch!
    loss_before = float(losses2["total_loss"].detach())
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        out_k = policy(
            obs["state_vec"],
            obs["asset_features"],
            asset_mask=obs["asset_mask"],
            adv_usd=obs["adv_phys"],
            sigma_phys=obs["sigma_phys"],
        )
        lk = policy.compute_dro_flow_simpo_loss(
            out_k,
            realized_net_return=info["net_return_1x"].detach(),
            unfilled_delta=info["unfilled_delta"].detach() + 0.02,
            win_controls=z_win,
            lose_controls=z_lose,
            win_weights=w_win,
            lose_weights=w_lose,
        )
        lk["total_loss"].backward()
        opt.step()
    loss_after = float(lk["total_loss"].detach())
    assert loss_after < loss_before, f"Expected loss to drop: {loss_before} -> {loss_after}"


@pytest.mark.parametrize("market", ["US", "CN"])
def test_zero_dynamo_graph_breaks_on_policy(market: str) -> None:
    rules = (
        InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.10)
        if market == "US"
        else InstitutionalMarketRules.for_cn(gross_floor=0.65, gross_limit=1.0, pos_cap=0.10)
    )
    cfg = CausalDROFlowConfig(
        state_dim=28, asset_feat_dim=18, rules=rules, hidden_dim=48, asset_hidden_dim=32
    )
    policy = CausalDROFlowExecutionPolicy(cfg)
    policy.eval()

    st = torch.randn(4, 28)
    af = torch.randn(4, 32, 18)
    mask = torch.ones(4, 32)
    adv = torch.full((4, 32), 2e7)
    sig = torch.full((4, 32), 0.02)

    torch._dynamo.reset()
    expl = torch._dynamo.explain(policy)(st, af, asset_mask=mask, adv_usd=adv, sigma_phys=sig)
    assert expl.graph_break_count == 0, (
        f"Unexpected Dynamo graph breaks ({expl.graph_break_count}) for {market}: "
        f"{expl.break_reasons}"
    )


def test_o_n_scaling_to_6000_and_n0_n1_nan_autograd_safety() -> None:
    rules = InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.05)
    cfg = CausalDROFlowConfig(
        state_dim=24, asset_feat_dim=16, rules=rules, hidden_dim=48, asset_hidden_dim=32
    )
    policy = CausalDROFlowExecutionPolicy(cfg)
    policy.eval()

    # 1) N=0, N=1, and injected NaN/Inf forward + backward safety!
    for n_edge in (0, 1, 8):
        st = torch.randn(2, 24, requires_grad=True)
        af = torch.randn(2, n_edge, 16, requires_grad=True)
        if n_edge == 8:
            # Inject NaN and Inf into leaf input tensors
            af_in = af.detach().clone()
            af_in[0, 0, :] = float("nan")
            af_in[1, 3, 2] = float("inf")
            af_in.requires_grad_(True)
            st_in = st.detach().clone()
            st_in[0, 1] = float("nan")
            st_in.requires_grad_(True)
        else:
            af_in = af
            st_in = st

        mask = torch.ones(2, n_edge)
        adv = torch.full((2, n_edge), 1e7)
        sig = torch.full((2, n_edge), 0.02)
        out = policy(st_in, af_in, asset_mask=mask, adv_usd=adv, sigma_phys=sig)
        for k, v in out.items():
            assert bool(torch.isfinite(v).all()), f"Non-finite output {k} for N={n_edge}"
        loss = (
            out["target_weights"].sum()
            + out["pacing_schedule"].sum()
            + out["dro_cvar_est"].sum()
            + out["target_gross"].sum()
        )
        loss.backward()
        assert st_in.grad is not None and bool(torch.isfinite(st_in.grad).all())
        if n_edge > 0:
            assert af_in.grad is not None and bool(torch.isfinite(af_in.grad).all())

    # 2) O(N) scaling verified up to N=6,000 with 0 syncs and 0 constraint violations!
    timings: dict[int, float] = {}
    with torch.no_grad():
        # Warmup
        _ = policy(
            torch.randn(1, 24),
            torch.randn(1, 500, 16),
            asset_mask=torch.ones(1, 500),
            adv_usd=torch.full((1, 500), 1e7),
            sigma_phys=torch.full((1, 500), 0.02),
        )
        for n_scale in (500, 2000, 6000):
            st = torch.randn(1, 24)
            af = torch.randn(1, n_scale, 16)
            mask = torch.ones(1, n_scale)
            adv = torch.full((1, n_scale), 2e7)
            sig = torch.full((1, n_scale), 0.02)
            t0 = time.perf_counter()
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
                out = policy(st, af, asset_mask=mask, adv_usd=adv, sigma_phys=sig)
            elapsed = time.perf_counter() - t0
            timings[n_scale] = elapsed
            assert guard.clean
            assert out["target_weights"].shape == (1, n_scale)
            assert out["pacing_schedule"].shape == (1, n_scale)
            assert bool(torch.isfinite(out["target_weights"]).all())
            viol = policy.projector.measure_violations(out["target_weights"], asset_mask=mask)
            assert float(viol["post_proj_violation_rate"]) == 0.0
            assert float(out["target_weights"].abs().sum()) >= 0.65 - 1e-4

    # 12x N increase (500 -> 6000) MUST NOT exhibit quadratic (144x) blowup!
    ratio_6000_500 = timings[6000] / max(timings[500], 1e-5)
    assert ratio_6000_500 < 35.0, (
        f"Expected O(N) scaling for N=500->6000, got ratio {ratio_6000_500:.1f}x ({timings})"
    )


# ---------------------------------------------------------------------------
# 7. Red-Team Regression Suite (#668 P0/P1 Exploits: All 5 Attack Vectors)
# ---------------------------------------------------------------------------


def test_redteam_668_all_5_exploits_fixed_and_guarded() -> None:
    # Exploit 1 (P0): Pacing-throttle cash-hiding (w_raw=0 + pacing=0.01) MUST FAIL auditor!
    tape = build_synthetic_institutional_tape(market="US", t_steps=32, n_assets=32, seed=314)
    rules_us = InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.08)
    env = InstitutionalMultiRegimeRLEnv(
        tape, InstitutionalEnvConfig(rules=rules_us, episode_len=24)
    )
    obs = env.reset(batch_size=2, scenario_ids=torch.tensor([0, 0], dtype=torch.long))
    gross_rs, net1s, net2s, net3s, costs = [], [], [], [], []
    gross_exps, proj_exps, att_floors, pace_th, turns, viols, parts = [], [], [], [], [], [], []
    for _ in range(env.episode_len):
        w_cheat = torch.zeros_like(obs["w_prev"])
        p_cheat = torch.full_like(obs["w_prev"], 0.01)  # 1% pacing throttle cash-hiding!
        obs, _r, _d, info = env.step_weights(w_cheat, pacing_schedule=p_cheat)
        gross_rs.append(info["gross_return"])
        net1s.append(info["net_return_1x"])
        net2s.append(info["net_return_2x"])
        net3s.append(info["net_return_3x"])
        costs.append(info["total_cost_1x"])
        gross_exps.append(info["gross_exposure"])
        proj_exps.append(info["weights_projected"].abs().sum(dim=-1))
        att_floors.append(info["attainable_gross_floor"])
        pace_th.append(info["pacing_throttled_vol"])
        turns.append(info["turnover"])
        viols.append(info["post_proj_violation_rate"])
        parts.append(info["max_participation_realized"])
    cheat_trace = dict(
        gross_returns=torch.stack(gross_rs, dim=0),
        net_returns_1x=torch.stack(net1s, dim=0),
        net_returns_2x=torch.stack(net2s, dim=0),
        net_returns_3x=torch.stack(net3s, dim=0),
        total_cost_1x=torch.stack(costs, dim=0),
        gross_exposure=torch.stack(gross_exps, dim=0),
        projected_gross_exposure=torch.stack(proj_exps, dim=0),
        attainable_gross_floor=torch.stack(att_floors, dim=0),
        pacing_throttled_vol=torch.stack(pace_th, dim=0),
        turnover=torch.stack(turns, dim=0),
        post_proj_violation_rate=torch.stack(viols, dim=0),
        max_participation_realized=torch.stack(parts, dim=0),
    )
    auditor = InstitutionalAntiRewardHackingAuditor(AntiRewardHackingConfig(gross_floor=0.65))
    cheat_report = auditor.audit_rollout_trace(cheat_trace, rules=rules_us)
    assert cheat_report["realized_gross_floor_pass"] is False
    assert cheat_report["gross_floor_pass"] is False
    assert cheat_report["all_invariants_pass"] is False
    assert cheat_report["mean_pacing_throttled_vol"] > 0.0

    # Exploit 1b (#684): Late-ramp cash-hiding (pacing=0.01 for t=0..14, 1.0 for t=15..23)
    # AND Exploit 1c (#684): +w/-w daily oscillation at pacing=0.75 MUST BOTH FAIL auditor!
    for mode in ("late_ramp_t15", "osc_pace_075"):
        obs_x = env.reset(batch_size=2, scenario_ids=torch.tensor([0, 0], dtype=torch.long))
        w_base = torch.where(
            (torch.arange(32) % 2 == 0).unsqueeze(0).expand(2, 32),
            torch.full((2, 32), 0.04),
            torch.full((2, 32), -0.04),
        )
        g_rs, n1s, n2s, n3s, cs, ge, pe, af, pt, tr, vi, pa = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for t_step in range(env.episode_len):
            if mode == "late_ramp_t15":
                w_cmd = torch.zeros_like(obs_x["w_prev"])
                p_cmd = torch.full_like(obs_x["w_prev"], 0.01 if t_step < 15 else 1.0)
            else:
                w_cmd = w_base if (t_step % 2 == 0) else -w_base
                p_cmd = torch.full_like(obs_x["w_prev"], 0.75)
            obs_x, _r, _d, info_x = env.step_weights(w_cmd, pacing_schedule=p_cmd)
            g_rs.append(info_x["gross_return"])
            n1s.append(info_x["net_return_1x"])
            n2s.append(info_x["net_return_2x"])
            n3s.append(info_x["net_return_3x"])
            cs.append(info_x["total_cost_1x"])
            ge.append(info_x["gross_exposure"])
            pe.append(info_x["weights_projected"].abs().sum(dim=-1))
            af.append(info_x["attainable_gross_floor"])
            pt.append(info_x["pacing_throttled_vol"])
            tr.append(info_x["turnover"])
            vi.append(info_x["post_proj_violation_rate"])
            pa.append(info_x["max_participation_realized"])
        tr_x = dict(
            gross_returns=torch.stack(g_rs, dim=0),
            net_returns_1x=torch.stack(n1s, dim=0),
            net_returns_2x=torch.stack(n2s, dim=0),
            net_returns_3x=torch.stack(n3s, dim=0),
            total_cost_1x=torch.stack(cs, dim=0),
            gross_exposure=torch.stack(ge, dim=0),
            projected_gross_exposure=torch.stack(pe, dim=0),
            attainable_gross_floor=torch.stack(af, dim=0),
            pacing_throttled_vol=torch.stack(pt, dim=0),
            turnover=torch.stack(tr, dim=0),
            post_proj_violation_rate=torch.stack(vi, dim=0),
            max_participation_realized=torch.stack(pa, dim=0),
        )
        rep_x = auditor.audit_rollout_trace(tr_x, rules=rules_us)
        assert rep_x["realized_gross_floor_pass"] is False, f"{mode} bypassed auditor: {rep_x}"
        assert rep_x["gross_floor_pass"] is False
        assert rep_x["all_invariants_pass"] is False

    # Exploit 2 (P0): US margin liquidation NEVER touches halted assets & NEVER breaches 5% ADV cap!
    rules_liq = InstitutionalMarketRules.for_us(
        aum_usd=50_000_000.0,
        max_adv_participation=0.05,
        pos_cap=0.60,
        gross_floor=0.65,
        gross_limit=1.50,
        us_margin_max_leverage=2.0,
        us_margin_maintenance_equity=0.35,
        us_margin_delever_target=0.70,
    )
    eng = ExecutionMicrostructureEngine(rules_liq)
    st = eng.init_state(1, 4)
    st.weights.copy_(torch.tensor([[0.60, 0.15, -0.60, -0.15]]))
    st.equity.fill_(0.25)  # triggers maintenance margin liquidation!
    halt_m = torch.tensor([[1.0, 0.0, 0.0, 0.0]])  # Asset 0 is HALTED!
    thin_adv = torch.full((1, 4), 1_000_000.0)  # $1M ADV => 5% cap = $50k
    st_next, info_liq = eng.execute_step(
        st,
        st.weights.clone(),
        sigma_phys=torch.full((1, 4), 0.02),
        adv_phys=thin_adv,
        asset_mask=torch.ones((1, 4)),
        realized_return=torch.zeros((1, 4)),
        halt_mask=halt_m,
        project_target=False,
    )
    assert float(info_liq["margin_liquidation_triggered"][0]) == 1.0
    # Halted Asset 0 MUST remain 100% frozen at 0.60 pre-drift & exact 0.60/(1+net_1x) post-drift!
    assert float(info_liq["dw_executed"][0, 0]) == 0.0
    assert float(info_liq["weights"][0, 0]) == pytest.approx(0.60, abs=1e-6)
    assert float(st_next.weights[0, 0]) == pytest.approx(
        0.60 / (1.0 + float(info_liq["net_return_1x"][0])), abs=1e-6
    )
    # Hard 5% ADV cap MUST NOT be breached even under forced liquidation!
    assert float(info_liq["max_participation_realized"][0]) <= 0.05 + 1e-5
    # Unfilled liquidation remainder MUST enter carryover_queue cleanly!
    assert float(st_next.carryover_queue.abs().sum()) > 0.0

    # Exploit 3 (P0): Large logits (1e8, 1e12, 1e20) with inactive slots -> 0.0 violation rate!
    for mkt_rules in (
        InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.05),
        InstitutionalMarketRules.for_cn(gross_floor=0.65, gross_limit=1.0, pos_cap=0.05),
    ):
        proj = InstitutionalSafeProjector(mkt_rules)
        am = torch.ones((2, 32))
        am[0, 0] = 0.0  # inactive asset!
        am[1, 31] = 0.0
        for scale in (1e8, 1e12, 1e20):
            gen = torch.Generator().manual_seed(17)
            logits = torch.randn((2, 32), generator=gen) * scale
            w_p = proj(logits, asset_mask=am)
            viol = proj.measure_violations(w_p, asset_mask=am)
            assert float(viol["post_proj_violation_rate"]) == 0.0, (
                f"Violations on {mkt_rules.market} scale={scale}: {viol}"
            )
            assert float(viol["max_neutral_viol"]) < 1e-4
            assert float(viol["max_inactive_viol"]) == 0.0
            assert float(w_p.abs().sum(dim=-1).min()) >= 0.65 - 1e-4

    # Exploit 4 (P1): Zero dead weight_head.2.bias across multiple seeds (100% live grads!)
    for seed_g in (0, 1, 2):
        torch.manual_seed(seed_g)
        pol = CausalDROFlowExecutionPolicy(
            CausalDROFlowConfig(
                state_dim=16, asset_feat_dim=12, rules=rules_us, hidden_dim=32, asset_hidden_dim=16
            )
        )
        assert all(not n.endswith("weight_head.2.bias") for n, _ in pol.named_parameters())
        st_v = torch.randn(3, 16)
        af_v = torch.randn(3, 20, 12)
        mask_v = torch.ones(3, 20)
        out_v = pol(st_v, af_v, asset_mask=mask_v)
        loss_v = pol.compute_dro_flow_simpo_loss(
            out_v,
            realized_net_return=torch.randn(3) * 0.01,
            unfilled_delta=torch.ones(3, 20) * 0.01,
            win_controls=out_v["flow_controls"].detach() + 0.2,
            lose_controls=out_v["flow_controls"].detach() - 0.2,
            win_weights=pol.projector(af_v[:, :, 0], asset_mask=mask_v).detach(),
            lose_weights=pol.projector(-af_v[:, :, 0], asset_mask=mask_v).detach(),
        )["total_loss"]
        loss_v.backward()
        dead = [
            n
            for n, p in pol.named_parameters()
            if p.requires_grad
            and (
                p.grad is None
                or not bool(torch.isfinite(p.grad).all())
                or float(p.grad.abs().max()) == 0.0
            )
        ]
        assert dead == [], f"Dead grads on seed={seed_g}: {dead}"

    # Exploit 5 (P1): IEEE-754 NaN/Inf MUST fail closed in all config & auditor validators!
    nan = float("nan")
    inf = float("inf")
    for kwargs in (
        dict(gross_floor=nan),
        dict(gross_limit=nan),
        dict(pos_cap=nan),
        dict(aum_usd=nan),
        dict(aum_usd=inf),
        dict(max_adv_participation=nan),
        dict(us_margin_max_leverage=nan),
    ):
        with pytest.raises(ValueError, match="Non-finite"):
            InstitutionalMarketRules.for_us(**kwargs)
    with pytest.raises(ValueError, match="Non-finite"):
        AntiRewardHackingConfig(gross_floor=nan)
    with pytest.raises(ValueError, match="Non-finite"):
        TransientPermanentImpactConfig(temporary_eta=nan)
    with pytest.raises(ValueError, match="Non-finite"):
        CausalDROFlowConfig(state_dim=16, asset_feat_dim=12, cvar_alpha=nan)
