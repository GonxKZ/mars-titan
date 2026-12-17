"""Exhaustive V15 Tier B tests for Mejoras E (Multi-Agent C++20/Self-Play/DFL),
F (Capacity-Aware Liquidity Router), and G (Pre-Open Cryptographic Audit Ledger & OOD Audit).
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZONS,
    NS_PER_DAY,
    session_close_ts_ns,
    session_open_ts_ns,
)
from mars_titan.v15.contracts.mt15_tlv import (
    MT15_SIG_DOMAIN_PREFIX,
    SigAlgId,
    build_golden_v1_ticket,
    encode_mt15_ticket,
)
from mars_titan.v15.contracts.types import (
    DataMode,
    HorizonId,
    InstrumentType,
    LiquidityOrigin,
    MarketId,
    PermissibilityVerdict,
    SealViolationError,
)
from mars_titan.v15.rl_worlds.exact_math_py import (
    FEMTO_SCALE,
    I64_MAX,
    I64_MIN,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
)
from mars_titan.v15.stats.certification_v15 import wwz26_e_value
from mars_titan.v15.tier_b.capacity_niche_router import (
    CANONICAL_AUM_TIERS_USD,
    CapacityAwareLiquidityRouter,
    CapacityCandidateAsset,
    LiquidityTier,
    classify_cpi_deflated_adv_tier,
)
from mars_titan.v15.tier_b.multiagent_selfplay_env import (
    POP_MASK_ALL,
    POP_MASK_LIQUIDATOR,
    POP_MASK_MM,
    POP_MASK_PREDATOR,
    POP_MM,
    POP_PREDATOR,
    V15_MA_ARITH_OVERFLOW,
    V15_MA_CAUSALITY_VIOLATION,
    V15_MA_CLOCK_NON_MONOTONIC,
    V15_MA_COUNTER_EXHAUSTED,
    V15_MA_INVALID_ARGUMENT,
    V15_MA_OK,
    CausalMaObservation,
    DifferentiableDFLPortfolioLayer,
    InfeasiblePortfolioProjectionError,
    MaAccountStatePy,
    MaAssetStatePy,
    MaBarInputPy,
    MaStepConfigPy,
    MultiAgentMarketEnv,
    SelfPlayLeagueManager,
    V15MultiAgentNativeBridge,
    _envelope_smooth_cvar,
    compute_jpc_metric,
    dual_cvar_regret_weights,
    philox4x32_10_ma_py,
    sha256_ma_state_digest_py,
    step_multiagent_py,
)
from mars_titan.v15.tier_b.preopen_audit_ledger import (
    OTS_V1_HEADER_MAGIC,
    RFC3161_SHA256_OID_DER,
    CrossMarketOODDegradationAudit,
    LedgerClockError,
    PostOpenCommitError,
    PrematureRevealError,
    PreOpenCryptographicAuditLedger,
    PreOpenPredictionPayload,
    WWZ26AuditState,
    _advance_wwz26_state,
    _build_ots_v1_commitment_bytes,
    _date_to_epoch_day,
    _der_decode_uint,
    _der_parse_children,
    _der_parse_one,
    _encode_reveal_payload_tlv,
    _is_exchange_session_date,
    build_rfc3161_timestamp_request_der,
    build_rfc3161_timestamp_response_der,
    default_horizon_maturity_clocks,
    parse_ots_v1_proof,
    rfc9162_consistency_proof,
    rfc9162_inclusion_proof,
    rfc9162_leaf_hash,
    rfc9162_merkle_tree_hash,
    rfc9162_node_hash,
    verify_rfc3161_timestamp_response,
    verify_rfc9162_consistency_proof,
    verify_rfc9162_inclusion_proof,
    verify_timestamp_envelope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
# Updated after S1-P1-15 (unbiased Lemire Philox jitter) + S1-P2-13 (SHA-256 presence bytes);
# 0-bit verified across C++20 -O3, C++20 UBSan, and Python step_multiagent_py (500 steps).
CANONICAL_500STEP_SHA256 = "2a999bfca585052551b879db76c549da6f5b6f5aade04acb818f98be02d12456"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_bar(
    open_px: int,
    close_px: int,
    order_qty_micro: int,
    open_ts_ns: int,
    *,
    tape_ofi_micro: int = 0,
    prev_close_px: int = 100 * PRICE_TICK_SCALE,
) -> MaBarInputPy:
    return MaBarInputPy(
        prev_close_px_i64=prev_close_px,
        open_px_i64=open_px,
        close_px_i64=close_px,
        adv_micro=500_000 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        base_half_spread_ppb=500_000,
        commission_ppb=100_000,
        tape_ofi_micro=tape_ofi_micro,
        tape_avail_ts_ns=open_ts_ns,
        agent_order_qty_micro=order_qty_micro,
        prev_close_avail_ts_ns=open_ts_ns,
        adv_avail_ts_ns=open_ts_ns,
        sigma_avail_ts_ns=open_ts_ns,
    )


def _make_exchange_sessions(
    market_id: MarketId, start_date: dt.date, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `count` consecutive valid exchange trading sessions (skipping weekends/holidays)."""
    starts: list[int] = []
    matures: list[int] = []
    cur = start_date
    while len(starts) < count:
        if _is_exchange_session_date(market_id, cur):
            eday = _date_to_epoch_day(cur)
            t_op = session_open_ts_ns(market_id, eday)
            t_cl = session_close_ts_ns(market_id, eday)
            starts.append(t_op)
            matures.append(t_cl if t_cl > t_op else t_op + (NS_PER_DAY // 2))
        cur = cur + dt.timedelta(days=1)
    return np.array(starts, dtype=np.int64), np.array(matures, dtype=np.int64)


def _make_rsa_tsa_cert_der(
    tmp_path: Path,
    *,
    prefix: str = "tsa",
    not_before_utc: str = "200101000000Z",
    not_after_utc: str = "351231235959Z",
    eku_oid: str | None = "1.3.6.1.5.5.7.3.8",
    serial: int = 123456789,
    cn: str = "V15AuditTSA",
) -> tuple[bytes, object]:
    """Create a real RFC-5280 v3 RSA-2048 X.509 DER TSA cert + OpenSSL SHA-256 signer."""

    def _tlv(tag: int, body: bytes) -> bytes:
        n = len(body)
        if n < 0x80:
            ln = bytes([n])
        else:
            lb = n.to_bytes((n.bit_length() + 7) // 8, "big")
            ln = bytes([0x80 | len(lb)]) + lb
        return bytes([tag]) + ln + body

    def _enc_int(val: int) -> bytes:
        nbytes = max(1, (val.bit_length() + 8) // 8)
        b = val.to_bytes(nbytes, "big", signed=True)
        return _tlv(0x02, b)

    def _enc_oid(dotted: str) -> bytes:
        arcs = [int(x) for x in dotted.split(".")]
        out = bytearray([40 * arcs[0] + arcs[1]])
        for a in arcs[2:]:
            if a == 0:
                out.append(0)
            else:
                chunks: list[int] = []
                while a > 0:
                    chunks.append(a & 0x7F)
                    a >>= 7
                chunks.reverse()
                for i, c in enumerate(chunks):
                    out.append(c | (0x80 if i < len(chunks) - 1 else 0))
        return _tlv(0x06, bytes(out))

    key_pem = tmp_path / f"{prefix}.key"
    spki_der_p = tmp_path / f"{prefix}.spki.der"
    subprocess.run(
        [
            "openssl",
            "genpkey",
            "-algorithm",
            "RSA",
            "-pkeyopt",
            "rsa_keygen_bits:2048",
            "-out",
            str(key_pem),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "openssl",
            "pkey",
            "-in",
            str(key_pem),
            "-pubout",
            "-outform",
            "DER",
            "-out",
            str(spki_der_p),
        ],
        check=True,
        capture_output=True,
    )
    spki_der = spki_der_p.read_bytes()

    def _rsa_sign(msg: bytes) -> bytes:
        mp = tmp_path / f"{prefix}_msg.bin"
        sp = tmp_path / f"{prefix}_sig.bin"
        mp.write_bytes(msg)
        subprocess.run(
            ["openssl", "dgst", "-sha256", "-sign", str(key_pem), "-out", str(sp), str(mp)],
            check=True,
            capture_output=True,
        )
        return sp.read_bytes()

    sig_alg = _tlv(0x30, _enc_oid("1.2.840.113549.1.1.11") + b"\x05\x00")
    rdn = _tlv(0x31, _tlv(0x30, _enc_oid("2.5.4.3") + _tlv(0x0C, cn.encode("utf-8"))))
    name_der = _tlv(0x30, rdn)
    validity = _tlv(
        0x30,
        _tlv(0x17, not_before_utc.encode("ascii")) + _tlv(0x17, not_after_utc.encode("ascii")),
    )
    tbs_parts = [
        _tlv(0xA0, _enc_int(2)),  # v3
        _enc_int(serial),
        sig_alg,
        name_der,
        validity,
        name_der,
        spki_der,
    ]
    if eku_oid is not None:
        eku_val = _tlv(0x30, _enc_oid(eku_oid))
        eku_ext = _tlv(0x30, _enc_oid("2.5.29.37") + b"\x01\x01\xff" + _tlv(0x04, eku_val))
        tbs_parts.append(_tlv(0xA3, _tlv(0x30, eku_ext)))
    tbs_der = _tlv(0x30, b"".join(tbs_parts))
    cert_sig = _rsa_sign(tbs_der)
    cert_der = _tlv(0x30, tbs_der + sig_alg + _tlv(0x03, b"\x00" + cert_sig))
    return cert_der, _rsa_sign


def _make_ed25519_keypair(tmp_path: Path, prefix: str = "ed25519") -> tuple[object, object]:
    """Generate a real RFC-8032 Ed25519 keypair using OpenSSL 3 returning (sign_fn, verify_fn)."""
    key_p = tmp_path / f"{prefix}.key"
    pub_p = tmp_path / f"{prefix}.pub"
    subprocess.run(
        ["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key_p)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["openssl", "pkey", "-in", str(key_p), "-pubout", "-out", str(pub_p)],
        check=True,
        capture_output=True,
    )

    def _sign(msg: bytes) -> bytes:
        mp = tmp_path / f"{prefix}_smsg.bin"
        sp = tmp_path / f"{prefix}_ssig.bin"
        mp.write_bytes(msg)
        subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-sign",
                "-inkey",
                str(key_p),
                "-rawin",
                "-in",
                str(mp),
                "-out",
                str(sp),
            ],
            check=True,
            capture_output=True,
        )
        sig = sp.read_bytes()
        assert len(sig) == 64
        return sig

    def _verify(msg: bytes, sig: bytes) -> bool:
        if not isinstance(sig, (bytes, bytearray)) or len(sig) != 64:
            return False
        mp = tmp_path / f"{prefix}_vmsg.bin"
        sp = tmp_path / f"{prefix}_vsig.bin"
        mp.write_bytes(msg)
        sp.write_bytes(bytes(sig))
        res = subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-verify",
                "-pubin",
                "-inkey",
                str(pub_p),
                "-rawin",
                "-in",
                str(mp),
                "-sigfile",
                str(sp),
            ],
            capture_output=True,
        )
        return res.returncode == 0

    return _sign, _verify


def _make_account(cash_usd: int = 10_000_000) -> MaAccountStatePy:
    c = cash_usd * FEMTO_SCALE
    return MaAccountStatePy(cash_femto=c, nav_femto=c, peak_nav_femto=c)


def _make_12_horizon_preds(base: float = 0.005) -> dict[HorizonId, float]:
    return {h: base * (1.0 + 0.1 * idx) for idx, h in enumerate(CANONICAL_12_HORIZONS)}


# ===========================================================================
# GROUP A: Mejora E — C++20 Multi-Agent Engine, UBSan, & 0-Bit Parity
# ===========================================================================
def test_cpp20_release_and_ubsan_native_tests_pass(tmp_path: Path) -> None:
    """Compile & execute C++20 native tests in pytest tmp_path under -O3 -Werror & UBSan."""
    inc = REPO_ROOT / "native" / "include"
    src = REPO_ROOT / "native" / "src" / "v15_multiagent_sim.cpp"
    tst = REPO_ROOT / "native" / "tests" / "test_v15_multiagent_sim.cpp"

    bin_o3 = tmp_path / "pytest_test_v15_ma_o3"
    bin_ub = tmp_path / "pytest_test_v15_ma_ubsan"

    cmd_o3 = [
        "g++",
        "-O3",
        "-std=c++20",
        "-march=native",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-fast-math",
        f"-I{inc}",
        str(src),
        str(tst),
        "-o",
        str(bin_o3),
    ]
    c_o3 = subprocess.run(cmd_o3, capture_output=True, text=True, check=False)
    assert c_o3.returncode == 0, f"Release compile failed:\n{c_o3.stderr}"
    assert c_o3.stderr.strip() == "", f"Unexpected compiler warnings:\n{c_o3.stderr}"

    r_o3 = subprocess.run([str(bin_o3)], capture_output=True, text=True, check=False)
    assert r_o3.returncode == 0, f"Release test failed:\n{r_o3.stdout}\n{r_o3.stderr}"
    assert CANONICAL_500STEP_SHA256 in r_o3.stdout

    cmd_ub = [
        "g++",
        "-O1",
        "-g",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-fast-math",
        "-fsanitize=alignment,undefined",
        "-fno-sanitize-recover=all",
        f"-I{inc}",
        str(src),
        str(tst),
        "-o",
        str(bin_ub),
    ]
    c_ub = subprocess.run(cmd_ub, capture_output=True, text=True, check=False)
    assert c_ub.returncode == 0, f"UBSan compile failed:\n{c_ub.stderr}"

    r_ub = subprocess.run([str(bin_ub)], capture_output=True, text=True, check=False)
    assert r_ub.returncode == 0, f"UBSan test failed:\n{r_ub.stdout}\n{r_ub.stderr}"
    assert r_ub.stderr.strip() == "", f"UBSan reported runtime diagnostics:\n{r_ub.stderr}"
    assert CANONICAL_500STEP_SHA256 in r_ub.stdout


def test_multiagent_abi_layout_and_philox_0bit_parity() -> None:
    """Verify alignof==8 zero-padding ABI & 0-bit Philox4x32-10 parity on O3 and UBSan .so."""
    for ubsan in (False, True):
        bridge = V15MultiAgentNativeBridge(sanitize_ubsan=ubsan)
        lay = bridge.abi_layout
        assert lay["alignof_asset_state"] == 8 and lay["sizeof_asset_state"] == 112
        assert lay["alignof_bar_input"] == 8 and lay["sizeof_bar_input"] == 128
        assert lay["alignof_account_state"] == 8 and lay["sizeof_account_state"] == 120
        assert lay["alignof_step_output"] == 8 and lay["sizeof_step_output"] == 152
        assert lay["alignof_step_config"] == 8 and lay["sizeof_step_config"] == 208

        uid_a = (1 << 40) | 0x1234
        uid_b = (2 << 40) | 0x1234
        for pop_id in range(5):
            st_c, w_c = bridge.philox4x32_10_ma(1515, 9, 42, uid_a, pop_id, 0)
            st_p, w_p = philox4x32_10_ma_py(1515, 9, 42, uid_a, pop_id, 0)
            assert st_c == st_p == V15_MA_OK
            assert w_c == w_p

        _, w_a = bridge.philox4x32_10_ma(1515, 9, 42, uid_a, POP_MM, 0)
        _, w_b = bridge.philox4x32_10_ma(1515, 9, 42, uid_b, POP_MM, 0)
        _, w_p1 = bridge.philox4x32_10_ma(1515, 9, 42, uid_a, POP_PREDATOR, 0)
        assert w_a != w_b
        assert w_a != w_p1

        st_ex_c, _ = bridge.philox4x32_10_ma(1515, 9, 0xFFFFFFFF, uid_a, POP_MM, 0)
        st_ex_p, _ = philox4x32_10_ma_py(1515, 9, 0xFFFFFFFF, uid_a, POP_MM, 0)
        assert st_ex_c == st_ex_p == V15_MA_COUNTER_EXHAUSTED

        st_bad_c, _ = bridge.philox4x32_10_ma(1515, 9, 0, uid_a, 5, 0)
        st_bad_p, _ = philox4x32_10_ma_py(1515, 9, 0, uid_a, 5, 0)
        assert st_bad_c == st_bad_p == V15_MA_INVALID_ARGUMENT


@pytest.mark.parametrize("sanitize_ubsan", [False, True])
def test_500_step_multiagent_0bit_sha256_parity(sanitize_ubsan: bool) -> None:
    """Prove literal 0-bit SHA-256 C++20 <-> Python parity across 500-step x 4-asset rollout."""
    n_assets = 4
    assets = [MaAssetStatePy(asset_uid=10_000 + i) for i in range(n_assets)]
    acc = _make_account(25_000_000)
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=sanitize_ubsan)
    env = MultiAgentMarketEnv(
        assets,
        acc,
        base_config=MaStepConfigPy(),
        backend="verify_parity",
        bridge=bridge,
    )

    for step in range(500):
        ts = 1_700_000_000_000_000_000 + step * 60_000_000_000
        bars = []
        for i in range(n_assets):
            wave = (((step + i * 7) % 21) - 10) * 500_000_000
            opx = 100 * PRICE_TICK_SCALE + wave
            cpx = opx + (250_000_000 if (step % 3) == 0 else -150_000_000)
            qty = (
                0
                if ((step + i) % 5) == 0
                else ((1_500 if ((step // 4 + i) % 2) == 0 else -1_200) * QTY_MICRO_SCALE)
            )
            ofi = (1 if ((step + i) % 2) == 0 else -1) * 4_000 * QTY_MICRO_SCALE
            bars.append(_make_bar(opx, cpx, qty, ts, tape_ofi_micro=ofi))
        env.step(bars, step_ts_ns=ts, bar_open_ts_ns=ts, bar_close_ts_ns=ts + 59_000_000_000)

    assert env.trajectory_sha256_hex() == CANONICAL_500STEP_SHA256
    assert len(env.receipts) == 500


def test_predator_frontrunner_degrades_twap_vs_adaptive_policy() -> None:
    """Predatory arbitrageurs measurably degrade naive uniform TWAP vs adaptive paused policy."""
    total_steps = 40
    total_shares = 100_000 * QTY_MICRO_SCALE
    twap_sched = [total_shares // total_steps] * total_steps

    adapt_sched = [0] * total_steps
    chunks = [
        11_000,
        3_500,
        14_500,
        4_000,
        12_000,
        5_000,
        13_000,
        4_500,
        11_500,
        3_000,
        12_500,
        5_500,
    ]
    assert sum(chunks) * QTY_MICRO_SCALE == total_shares
    for idx, ch in enumerate(chunks):
        adapt_sched[idx * 3 + 1] = ch * QTY_MICRO_SCALE

    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=False)

    def _run(sched: list[int]) -> tuple[int, int]:
        cfg = MaStepConfigPy(prng_jitter_ppb=0)
        env = MultiAgentMarketEnv(
            [MaAssetStatePy(asset_uid=2026, active_pop_mask=POP_MASK_MM | POP_MASK_PREDATOR)],
            _make_account(50_000_000),
            base_config=cfg,
            backend="verify_parity",
            bridge=bridge,
        )
        pred_total = 0
        for t, qty in enumerate(sched):
            ts = 1_700_000_000_000_000_000 + t * 60_000_000_000
            bar = _make_bar(100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, qty, ts)
            rec = env.step(
                [bar], step_ts_ns=ts, bar_open_ts_ns=ts, bar_close_ts_ns=ts + 59_000_000_000
            )
            pred_total += rec.outputs[0].predator_frontrun_ppb
        assert env.assets[0].agent_qty_micro == total_shares
        return env.account.realized_slippage_femto, pred_total

    twap_slip, twap_pred = _run(twap_sched)
    adapt_slip, adapt_pred = _run(adapt_sched)
    assert twap_pred > 50_000_000
    assert adapt_pred < twap_pred // 4
    assert twap_slip > adapt_slip


def test_five_populations_stress_causality_and_atomic_rollback_parity() -> None:
    """Verify forced liquidator tail convexity, mean-rev cap, close_px invariance, and rollbacks."""
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=True)
    cfg = MaStepConfigPy(prng_jitter_ppb=0)

    # 1. Forced Liquidator convex tail stress & spread widening
    a_liq = MaAssetStatePy(asset_uid=5001, active_pop_mask=POP_MASK_LIQUIDATOR)
    acc0 = _make_account(10_000_000)
    b_calm = _make_bar(
        98 * PRICE_TICK_SCALE, 98 * PRICE_TICK_SCALE, -5_000 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )
    b_mod = _make_bar(
        92 * PRICE_TICK_SCALE, 92 * PRICE_TICK_SCALE, -5_000 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )
    b_sev = _make_bar(
        86 * PRICE_TICK_SCALE, 86 * PRICE_TICK_SCALE, -5_000 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )

    _, _, _, o_calm, _ = bridge.step_multiagent(cfg, [a_liq], [b_calm], acc0)
    _, _, _, o_mod, _ = bridge.step_multiagent(cfg, [a_liq], [b_mod], acc0)
    _, _, _, o_sev, _ = bridge.step_multiagent(cfg, [a_liq], [b_sev], acc0)
    assert o_calm[0].liquidator_cascade_ppb == 0
    assert o_mod[0].liquidator_cascade_ppb < 0
    assert -o_sev[0].liquidator_cascade_ppb > 3 * (-o_mod[0].liquidator_cascade_ppb)
    assert o_sev[0].mm_spread_ppb > o_mod[0].mm_spread_ppb > o_calm[0].mm_spread_ppb

    # 2. Close-price zero-lookahead invariance
    a_all = MaAssetStatePy(asset_uid=5002, active_pop_mask=POP_MASK_ALL)
    b_c1 = _make_bar(
        102 * PRICE_TICK_SCALE, 130 * PRICE_TICK_SCALE, 4_000 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )
    b_c2 = _make_bar(
        102 * PRICE_TICK_SCALE, 60 * PRICE_TICK_SCALE, 4_000 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )
    _, _, _, oc1, _ = bridge.step_multiagent(cfg, [a_all], [b_c1], acc0)
    _, _, _, oc2, _ = bridge.step_multiagent(cfg, [a_all], [b_c2], acc0)
    assert oc1[0].exec_px_i64 == oc2[0].exec_px_i64
    assert oc1[0].slippage_femto == oc2[0].slippage_femto
    assert oc1[0].mm_spread_ppb == oc2[0].mm_spread_ppb
    assert oc1[0].momentum_crowd_ppb == oc2[0].momentum_crowd_ppb
    assert oc1[0].meanrev_shift_ppb == oc2[0].meanrev_shift_ppb

    # 3. Overflow, future tape causality, and non-monotonic clock fail closed in C++ & Py
    a_ovf = MaAssetStatePy(asset_uid=5003, agent_qty_micro=I64_MAX - 10)
    b_ovf = _make_bar(
        100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 100 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )
    st_c, na_c, nacc_c, _, _ = bridge.step_multiagent(cfg, [a_ovf], [b_ovf], acc0)
    st_p, na_p, nacc_p, _ = step_multiagent_py(cfg, [a_ovf], [b_ovf], acc0)
    assert st_c == st_p == V15_MA_ARITH_OVERFLOW
    assert na_c[0].agent_qty_micro == na_p[0].agent_qty_micro == a_ovf.agent_qty_micro
    assert nacc_c.nav_femto == nacc_p.nav_femto == acc0.nav_femto

    b_i64min = _make_bar(
        100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, I64_MIN, cfg.bar_open_ts_ns
    )
    st_m_c, *_ = bridge.step_multiagent(cfg, [a_all], [b_i64min], acc0)
    st_m_p, *_ = step_multiagent_py(cfg, [a_all], [b_i64min], acc0)
    assert st_m_c == st_m_p == V15_MA_ARITH_OVERFLOW

    b_future = _make_bar(
        100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 1_000 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )
    b_future.tape_avail_ts_ns = cfg.bar_open_ts_ns + 1
    st_f_c, *_ = bridge.step_multiagent(cfg, [a_all], [b_future], acc0)
    st_f_p, *_ = step_multiagent_py(cfg, [a_all], [b_future], acc0)
    assert st_f_c == st_f_p == V15_MA_CAUSALITY_VIOLATION

    acc_committed = acc0.clone()
    acc_committed.has_committed_ts = 1
    acc_committed.last_committed_ts_ns = cfg.step_ts_ns + 10_000
    st_clk_c, *_ = bridge.step_multiagent(cfg, [a_all], [b_c1], acc_committed)
    st_clk_p, *_ = step_multiagent_py(cfg, [a_all], [b_c1], acc_committed)
    assert st_clk_c == st_clk_p == V15_MA_CLOCK_NON_MONOTONIC


# ===========================================================================
# GROUP B: Mejora E — Self-Play League + Differentiable DFL KKT Layer
# ===========================================================================
def test_selfplay_league_pfsp_elo_and_causal_matchmaking() -> None:
    """Verify Elo updates, PFSP harder-opponent priority, RNG isolation, and causal matching."""
    league = SelfPlayLeagueManager(initial_elo=1200.0, k_factor=32.0, pfsp_power=2.0, seed=777)

    # Naive uniform buyer (F1) over-trades continuously into POP_PREDATOR & POP_MM
    def _policy_twap_f1(obs: CausalMaObservation) -> list[int]:
        if hasattr(obs, "close_px_i64"):
            raise AssertionError("close_px_i64 leaked into causal observation")
        return [4_000 * QTY_MICRO_SCALE]

    # Adaptive F5 policy executes early before predator streaks & OW impact compound, then holds
    def _policy_adaptive_f5(obs: CausalMaObservation) -> list[int]:
        if obs.step_idx < 10:
            return [2_500 * QTY_MICRO_SCALE]
        return [0]

    # Passive cash baseline (F2)
    def _policy_cash_f2(obs: CausalMaObservation) -> list[int]:
        return [0]

    league.register_agent("F5_active", "F5", _policy_adaptive_f5, generation=5, frozen=False)
    league.register_agent("F1_twap_gen0", "F1", _policy_twap_f1, generation=0, frozen=True)
    league.register_agent("F2_cash_gen0", "F2", _policy_cash_f2, generation=0, frozen=True)

    # Gently rising 30-step tape (+$0.05/bar) so early selective F5 profits while TWAP F1's
    # continuous front-run slippage erodes its net return!
    tape: list[tuple[int, int, int, list[MaBarInputPy]]] = []
    for t in range(30):
        ts = 1_700_000_000_000_000_000 + t * 60_000_000_000
        opx = (100 * PRICE_TICK_SCALE) + t * 5_000_000
        cpx = opx + 4_000_000
        tape.append((ts, ts, ts + 59_000_000_000, [_make_bar(opx, cpx, 0, ts)]))

    init_assets = [MaAssetStatePy(asset_uid=9001, active_pop_mask=POP_MASK_ALL)]
    init_acc = _make_account(20_000_000)
    cfg = MaStepConfigPy(prng_jitter_ppb=0)
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=False)

    # Global NumPy RNG must remain untouched by PFSP sampling
    np.random.seed(12345)
    before_state = np.random.get_state()[1].copy()
    sampled_opp = league.sample_pfsp_opponent("F5_active")
    after_state = np.random.get_state()[1]
    assert np.array_equal(before_state, after_state)
    assert sampled_opp.frozen is True

    m1 = league.run_causal_match(
        "F5_active",
        "F1_twap_gen0",
        initial_assets=init_assets,
        initial_account=init_acc,
        bar_tape=tape,
        base_config=cfg,
        pop_mask=POP_MASK_MM | POP_MASK_PREDATOR,
        backend="verify_parity",
        bridge=bridge,
    )
    assert m1.learner_slippage_femto < m1.opponent_slippage_femto
    assert m1.outcome_score == 1.0
    assert m1.learner_elo_after > m1.learner_elo_before
    assert (
        abs(
            (m1.learner_elo_after - m1.learner_elo_before)
            + (m1.opponent_elo_after - m1.opponent_elo_before)
        )
        < 1e-12
    )

    # After winning against F1_twap_gen0 (win_rate=1.0 vs F2 prior 0.5), PFSP prioritizes F2!
    probs = league.pfsp_probabilities("F5_active")
    assert probs["F2_cash_gen0"] > probs["F1_twap_gen0"] * 5.0


def test_differentiable_dfl_kkt_layer_gradcheck_and_stability() -> None:
    """Verify exact KKT residuals, FP64 autograd gradcheck, end-to-end learning, & stability."""
    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=True,
        max_weight=0.35,
        gross_cap=1.0,
        sharpe_weight=1.0,
        cvar_weight=0.5,
        turnover_weight=0.1,
        cvar_p_tail=0.10,
        cvar_tau=5e-3,
        init_output_gate=1.0,
    ).double()

    rng = torch.Generator().manual_seed(42)
    scores = torch.randn((1, 12, 6), generator=rng, dtype=torch.float64, requires_grad=True)
    returns = 0.01 * torch.randn((1, 12, 6), generator=rng, dtype=torch.float64)
    vol = torch.full((1, 12, 6), 0.02, dtype=torch.float64)

    out = dfl(scores, returns, asset_vol=vol)
    assert out.max_neutrality_residual <= 1e-12
    assert out.max_box_residual <= 1e-12
    assert out.max_gross_residual <= 1e-12
    assert torch.isfinite(out.total_loss)

    # Exact FP64 finite-difference gradcheck wrt raw scores (strict #1641 rtol<=1e-4, atol<=1e-6)!
    def _loss_fn(sc_in: torch.Tensor) -> torch.Tensor:
        return dfl(sc_in, returns, asset_vol=vol).total_loss

    assert torch.autograd.gradcheck(_loss_fn, (scores,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # Locked/untradable asset preservation + neutrality + gross cap (both from step 0 and mid-roll)
    prev_w = torch.tensor([[0.10, -0.02, -0.02, -0.02, -0.02, -0.02]], dtype=torch.float64)
    tmask_all = torch.ones((1, 4, 6), dtype=torch.bool)
    tmask_all[:, :, 0] = False
    w_lock_all, neut_r0, box_r0, gross_r0 = dfl.project_weights(
        scores[:, :4, :].detach(),
        asset_vol=vol[:, :4, :],
        prev_weights=prev_w,
        tradable_mask=tmask_all,
    )
    assert torch.allclose(
        w_lock_all[:, :, 0], torch.full((1, 4), 0.10, dtype=torch.float64), atol=1e-12
    )
    assert neut_r0 <= 1e-10 and box_r0 <= 1e-10 and gross_r0 <= 1e-10

    tmask_mid = torch.ones((1, 4, 6), dtype=torch.bool)
    tmask_mid[:, 1:, 0] = False
    w_lock_mid, neut_r1, box_r1, gross_r1 = dfl.project_weights(
        scores[:, :4, :].detach(),
        asset_vol=vol[:, :4, :],
        prev_weights=prev_w,
        tradable_mask=tmask_mid,
    )
    assert torch.allclose(w_lock_mid[:, 1:, 0], w_lock_mid[:, 0:1, 0].expand(-1, 3), atol=1e-12)
    assert neut_r1 <= 1e-10 and box_r1 <= 1e-10 and gross_r1 <= 1e-10

    # End-to-end DFL optimization across F1..F5 improves net Sharpe
    dfl_f32 = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.30, gross_cap=1.0, init_output_gate=1.0
    )
    # 5 family signals where family 0 carries true alpha and families 1..4 are noise
    g2 = torch.Generator().manual_seed(99)
    true_alpha = 0.015 * torch.randn((4, 30, 8), generator=g2)
    fam_signals = torch.stack(
        [true_alpha] + [0.02 * torch.randn((4, 30, 8), generator=g2) for _ in range(4)], dim=-1
    )  # [B, T, N, 5]
    realized = true_alpha + 0.004 * torch.randn((4, 30, 8), generator=g2)
    blend = torch.nn.Parameter(torch.zeros(5))
    opt = torch.optim.Adam([blend], lr=0.15)
    loss_init = float(
        dfl_f32((fam_signals * torch.softmax(blend, dim=0)).sum(dim=-1), realized).total_loss.item()
    )
    for _ in range(30):
        opt.zero_grad()
        sc = (fam_signals * torch.softmax(blend, dim=0)).sum(dim=-1)
        res = dfl_f32(sc, realized)
        res.total_loss.backward()
        opt.step()
    loss_final = float(
        dfl_f32((fam_signals * torch.softmax(blend, dim=0)).sum(dim=-1), realized).total_loss.item()
    )
    assert loss_final < loss_init - 0.1
    assert torch.softmax(blend, dim=0)[0].item() > 0.50

    # Adversarial extreme magnitudes & disabled off-switch
    huge_ret = torch.full((1, 16, 4), 100.0, dtype=torch.float64)
    tiny_sc = torch.full((1, 16, 4), 1e-7, dtype=torch.float64)
    out_adv = dfl(tiny_sc, huge_ret)
    assert torch.isfinite(out_adv.total_loss) and torch.isfinite(out_adv.smooth_cvar).all()

    dfl_off = DifferentiableDFLPortfolioLayer(enabled=False)
    w_off, _, _, _ = dfl_off.project_weights(torch.randn(2, 5, 4))
    assert float(w_off.abs().max().item()) == 0.0


# ===========================================================================
# GROUP C: Mejora F — Capacity-Aware Liquidity-Tier Router ($1M vs $50B)
# ===========================================================================
def test_cpi_deflated_adv_tiers_and_causality_guard() -> None:
    """Verify CPI-deflated constant-dollar tiering & fail-closed causality/provenance checks."""
    # 1995 $10M nominal ADV at CPI=152.4 -> $20.34M constant-2024 USD => MID_ALPHA!
    t_1995, adv_real = classify_cpi_deflated_adv_tier(
        10_000_000.0, cpi_as_of=152.4, cpi_reference_base=310.0
    )
    assert t_1995 == LiquidityTier.MID_ALPHA
    assert abs(adv_real - 10_000_000.0 * (310.0 / 152.4)) < 1e-6

    assert (
        classify_cpi_deflated_adv_tier(800_000_000.0, cpi_as_of=310.0)[0]
        == LiquidityTier.MEGA_EFFICIENT
    )
    assert classify_cpi_deflated_adv_tier(200_000_000.0, cpi_as_of=310.0)[0] == LiquidityTier.LARGE
    assert (
        classify_cpi_deflated_adv_tier(40_000_000.0, cpi_as_of=310.0)[0] == LiquidityTier.MID_ALPHA
    )
    assert (
        classify_cpi_deflated_adv_tier(6_000_000.0, cpi_as_of=310.0)[0] == LiquidityTier.SMALL_NICHE
    )
    assert (
        classify_cpi_deflated_adv_tier(500_000.0, cpi_as_of=310.0)[0]
        == LiquidityTier.MICRO_ILLIQUID
    )
    assert classify_cpi_deflated_adv_tier(800_000_000.0)[0] == LiquidityTier.INDETERMINATE
    assert classify_cpi_deflated_adv_tier(None, cpi_as_of=310.0)[0] == LiquidityTier.INDETERMINATE
    assert (
        classify_cpi_deflated_adv_tier(float("nan"), cpi_as_of=310.0)[0]
        == LiquidityTier.INDETERMINATE
    )
    assert (
        classify_cpi_deflated_adv_tier(
            10_000_000.0, cpi_as_of=310.0, liquidity_origin=LiquidityOrigin.AMIHUD_PROXY
        )[0]
        == LiquidityTier.INDETERMINATE
    )

    # Causal availability violation raises immediately
    dec_ts = 1_700_000_000_000_000_000
    with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
        CapacityCandidateAsset(
            asset_uid=1,
            symbol="LEAK_ADV",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            adv_avail_ts_ns=dec_ts + 1,
            p_mid_primary=50.0,
            r_hat_cons_long=0.01,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
        )


def test_capacity_router_monotonic_degradation_1m_vs_50b_contrast() -> None:
    """Prove agile $1M harvests strong mid/small-cap net alpha where $50B turns negative/blocked."""
    dec_ts = 1_700_000_000_000_000_000
    candidates: list[CapacityCandidateAsset] = []

    # 8 SMALL_NICHE slow-diffusion high-alpha names ($6M ADV, +85 bps gross alpha)
    for k in range(8):
        candidates.append(
            CapacityCandidateAsset(
                asset_uid=100 + k,
                symbol=f"NICHE_{k}",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=dec_ts,
                adv_avail_ts_ns=dec_ts,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=dec_ts,
                p_mid_primary=25.0,
                r_hat_cons_long=0.0085,
                r_hat_cons_short=-0.0010,
                adv_21d_nominal=6_000_000.0,
                sigma_daily=0.025,
                c_entry_spread=0.0006,
                c_exit_spread=0.0006,
                c_fixed_fee=0.0002,
                y_impact=0.65,
                eta_quad=0.08,
                phi_max=0.05,
            )
        )
    # 6 MID_ALPHA names ($35M ADV, +55 bps gross alpha)
    for k in range(6):
        candidates.append(
            CapacityCandidateAsset(
                asset_uid=200 + k,
                symbol=f"MID_{k}",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=dec_ts,
                adv_avail_ts_ns=dec_ts,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=dec_ts,
                p_mid_primary=60.0,
                r_hat_cons_long=0.0055,
                r_hat_cons_short=-0.0010,
                adv_21d_nominal=35_000_000.0,
                sigma_daily=0.020,
                c_entry_spread=0.0004,
                c_exit_spread=0.0004,
                c_fixed_fee=0.0002,
                y_impact=0.60,
                eta_quad=0.05,
                phi_max=0.05,
            )
        )
    # 4 MEGA_EFFICIENT crowded hyperscalers ($1.5B ADV, thin +12 bps gross alpha)
    for k in range(4):
        candidates.append(
            CapacityCandidateAsset(
                asset_uid=300 + k,
                symbol=f"MEGA_{k}",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=dec_ts,
                adv_avail_ts_ns=dec_ts,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=dec_ts,
                p_mid_primary=300.0,
                r_hat_cons_long=0.0012,
                r_hat_cons_short=-0.0005,
                adv_21d_nominal=1_500_000_000.0,
                sigma_daily=0.015,
                c_entry_spread=0.0002,
                c_exit_spread=0.0002,
                c_fixed_fee=0.0001,
                y_impact=0.55,
                eta_quad=0.04,
                phi_max=0.05,
            )
        )

    router = CapacityAwareLiquidityRouter(max_single_weight=0.12)
    report = router.compare_aum_tiers(candidates, CANONICAL_AUM_TIERS_USD)

    assert report.is_monotonically_degrading_routed is True
    assert report.is_monotonically_degrading_forced is True

    res_100k = report.results_by_aum[100_000.0]
    res_1m = report.results_by_aum[1_000_000.0]
    res_10m = report.results_by_aum[10_000_000.0]
    res_50b = report.results_by_aum[50_000_000_000.0]

    # Strict monotonic degradation across $100k -> $1M -> $10M -> $50B
    assert (
        res_100k.routed_portfolio_net_alpha_bps
        > res_1m.routed_portfolio_net_alpha_bps
        > res_10m.routed_portfolio_net_alpha_bps
        > res_50b.routed_portfolio_net_alpha_bps
    )
    # Agile $1M harvests strong positive alpha (> +35 bps) mostly in SMALL_NICHE + MID_ALPHA
    assert res_1m.routed_portfolio_net_alpha_bps > 35.0
    assert res_1m.utilization_ratio > 0.99
    assert (
        res_1m.tier_allocated_weights[LiquidityTier.SMALL_NICHE.value]
        + res_1m.tier_allocated_weights[LiquidityTier.MID_ALPHA.value]
    ) > 0.90

    # Giant $50B fund turns catastrophically NEGATIVE on forced deployment of identical signals,
    # and is severely capacity-blocked under safe routing (< 1% fund utilization, < 0.2 bps)!
    assert res_50b.forced_full_deployment_net_alpha_bps < -500.0
    assert res_1m.forced_full_deployment_net_alpha_bps > 30.0
    assert res_50b.utilization_ratio < 0.01
    assert res_50b.routed_portfolio_net_alpha_bps < 0.2

    # Verify exact indifference contract bounds on every routed asset
    for res in (res_100k, res_1m, res_10m, res_50b):
        for a in res.assessments:
            if a.status == "ROUTED":
                assert a.routed_notional_base <= a.q_marg + 1e-6
                assert a.routed_notional_base <= a.q_max + 1e-6
                assert a.q_breakeven >= a.q_marg - 1e-9
                assert a.net_alpha_bps > 0.0


def test_capacity_router_fail_closed_size_indeterminate() -> None:
    """Missing ADV, proxy provenance, missing carry, or missing book -> 0.0 allocation."""
    dec_ts = 1_700_000_000_000_000_000
    bad_candidates = [
        # 1. Missing ADV
        CapacityCandidateAsset(
            asset_uid=1,
            symbol="NO_ADV",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            p_mid_primary=50.0,
            r_hat_cons_long=0.05,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=None,
            sigma_daily=0.02,
        ),
        # 2. Proxy liquidity origin (not REAL_DOLLAR_VOL)
        CapacityCandidateAsset(
            asset_uid=2,
            symbol="AMIHUD_ONLY",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            p_mid_primary=50.0,
            r_hat_cons_long=0.05,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
            liquidity_origin=LiquidityOrigin.AMIHUD_PROXY,
        ),
        # 3. Short signal lacking short borrow rate
        CapacityCandidateAsset(
            asset_uid=3,
            symbol="NO_BORROW",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            p_mid_primary=50.0,
            r_hat_cons_long=-0.02,
            r_hat_cons_short=-0.05,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
            stock_borrow_rate_annual=None,
        ),
        # 4. Intraday order lacking L1/L2 book
        CapacityCandidateAsset(
            asset_uid=4,
            symbol="NO_L2_BOOK",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            p_mid_primary=50.0,
            r_hat_cons_long=0.05,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
            is_intraday_order=True,
            has_l1_l2_book=False,
        ),
    ]
    router = CapacityAwareLiquidityRouter()
    res = router.route_capital(bad_candidates, 1_000_000.0)
    assert res.n_routed_assets == 0
    assert res.n_indeterminate_assets == 4
    assert res.total_routed_notional_base == 0.0
    for a in res.assessments:
        assert a.size_indeterminate is True
        assert a.status == "SIZE_INDETERMINATE"
        assert a.routed_notional_base == 0.0
        assert a.routed_weight == 0.0


# ===========================================================================
# GROUP D: Mejora G — Pre-Open Cryptographic Audit Ledger & Cross-Market OOD
# ===========================================================================
def test_preopen_ledger_rejects_post_open_backdated_and_premature_reveal() -> None:
    """Fail-closed enforcement of commit_ts < market_open_ts and reveal_ts >= market_close_ts."""
    secret = b"V15_PREOPEN_LEDGER_TEST_KEY_32BY"
    ledger = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    model_sha = hashlib.sha256(b"f5_model_v15").hexdigest()
    ds_sha = hashlib.sha256(b"dataset_2000_unified").hexdigest()

    day_15 = (dt.date(2023, 11, 15) - dt.date(1970, 1, 1)).days
    open_ts = session_open_ts_ns(MarketId.US_EQ, day_15)
    close_ts = session_close_ts_ns(MarketId.US_EQ, day_15)

    # Exact equality commit_ts == market_open_ts MUST be rejected fail-closed!
    with pytest.raises(PostOpenCommitError):
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=open_ts,
            market_open_ts_ns=open_ts,
            market_close_ts_ns=close_ts,
            horizon_predictions=_make_12_horizon_preds(),
            weights={101: 0.25, 102: -0.25},
            p_abstain=0.10,
            wwz26_state=WWZ26AuditState(),
            model_sha256=model_sha,
            dataset_manifest_sha256=ds_sha,
        )

    # Strictly after open MUST be rejected fail-closed!
    with pytest.raises(PostOpenCommitError):
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=open_ts + 1,
            market_open_ts_ns=open_ts,
            market_close_ts_ns=close_ts,
            horizon_predictions=_make_12_horizon_preds(),
            weights={101: 0.25},
            p_abstain=0.10,
            wwz26_state=WWZ26AuditState(),
            model_sha256=model_sha,
            dataset_manifest_sha256=ds_sha,
        )

    # Valid pre-open commit succeeds
    p1 = PreOpenPredictionPayload(
        market_id=MarketId.US_EQ,
        execution_mode=DataMode.MODE_A_PRE2024,
        commit_ts_ns=open_ts - 60_000_000_000,
        market_open_ts_ns=open_ts,
        market_close_ts_ns=close_ts,
        horizon_predictions=_make_12_horizon_preds(),
        weights={101: 0.25, 102: -0.25},
        p_abstain=0.10,
        wwz26_state=WWZ26AuditState(),
        model_sha256=model_sha,
        dataset_manifest_sha256=ds_sha,
    )
    r1 = ledger.commit_pre_open(p1)

    # Backdated second commit (< previous record_ts_ns) rejected fail-closed!
    p_back = PreOpenPredictionPayload(
        market_id=MarketId.US_EQ,
        execution_mode=DataMode.MODE_A_PRE2024,
        commit_ts_ns=open_ts - 120_000_000_000,
        market_open_ts_ns=open_ts,
        market_close_ts_ns=close_ts,
        horizon_predictions=_make_12_horizon_preds(),
        weights={101: 0.25},
        p_abstain=0.10,
        wwz26_state=WWZ26AuditState(),
        model_sha256=model_sha,
        dataset_manifest_sha256=ds_sha,
    )
    with pytest.raises(LedgerClockError):
        ledger.commit_pre_open(p_back)

    # Premature reveal before market_close_ts_ns rejected fail-closed!
    with pytest.raises(PrematureRevealError):
        ledger.reveal_post_close(
            target_commit_chain_hash=r1.chain_hash,
            reveal_ts_ns=close_ts - 1,
            realized_horizon_returns={HorizonId.H_1D: 0.004},
            realized_portfolio_return=0.004,
            var_loss_forecast=0.015,
            es_loss_forecast=0.025,
        )


def test_preopen_ledger_commit_reveal_mt15_envelope_and_1byte_tamper(tmp_path: Path) -> None:
    """Full commit->RFC-3161/OTS->reveal->JSONL round-trip + 1-byte tampering checks."""
    secret = b"V15_PREOPEN_LEDGER_TEST_KEY_32BY"
    ledger = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    model_sha = hashlib.sha256(b"f5_apex_model_v15_frozen").hexdigest()
    ds_sha = hashlib.sha256(b"dataset_2000_unified_manifest").hexdigest()

    # Day 1 commit with explicit Tier A MT15 ticket + Day 1 post-close reveal
    day_15 = (dt.date(2023, 11, 15) - dt.date(1970, 1, 1)).days
    t_open_1 = session_open_ts_ns(MarketId.US_EQ, day_15)
    t_close_1 = session_close_ts_ns(MarketId.US_EQ, day_15)
    golden_tkt = build_golden_v1_ticket()  # decision_ts_ns == 1_700_000_000_000_000_000 < t_open_1

    c1_payload = PreOpenPredictionPayload(
        market_id=MarketId.US_EQ,
        execution_mode=DataMode.MODE_A_PRE2024,
        commit_ts_ns=t_open_1 - 30_000_000_000,
        market_open_ts_ns=t_open_1,
        market_close_ts_ns=t_close_1,
        horizon_predictions=_make_12_horizon_preds(0.006),
        weights={1001: 0.30, 1002: -0.30},
        p_abstain=0.08,
        wwz26_state=WWZ26AuditState(wealth=1.0, log_wealth=0.0, n_active_bets=0),
        model_sha256=model_sha,
        dataset_manifest_sha256=ds_sha,
        mt15_tickets=(golden_tkt,),
    )
    c1_rec = ledger.commit_pre_open(c1_payload)

    # Export and independently verify RFC-3161 TSA (PENDING) + OpenTimestamps v1 JSON envelope
    env1 = ledger.export_timestamp_envelope(seq_no=0)
    ok_env, msg_env = verify_timestamp_envelope(env1)
    assert ok_env and msg_env == "PENDING_TSA_REQUEST", f"Envelope failed: {msg_env}"
    ok_req_ext, msg_req_ext = verify_timestamp_envelope(env1, require_external_tsa=True)
    assert (not ok_req_ext) and msg_req_ext == "MISSING_EXTERNAL_TSA_RESPONSE"
    tsq_bytes = bytes.fromhex(env1["rfc3161_tsa"]["tsq_der_hex"])
    ots_bytes = bytes.fromhex(env1["opentimestamps"]["ots_proof_hex"])
    assert RFC3161_SHA256_OID_DER in tsq_bytes
    assert bytes.fromhex(c1_rec.chain_hash) in tsq_bytes
    assert ots_bytes.startswith(OTS_V1_HEADER_MAGIC)
    assert bytes.fromhex(c1_rec.chain_hash) in ots_bytes
    assert parse_ots_v1_proof(ots_bytes)["file_digest_hex"] == c1_rec.chain_hash

    # 1-byte tamper in envelope is detected
    env_tampered = copy.deepcopy(env1)
    bad_hex = list(env_tampered["rfc3161_tsa"]["tsq_der_hex"])
    bad_hex[-1] = "0" if bad_hex[-1] != "0" else "1"
    env_tampered["rfc3161_tsa"]["tsq_der_hex"] = "".join(bad_hex)
    ok_bad_env, _ = verify_timestamp_envelope(env_tampered)
    assert not ok_bad_env

    # Day 1 post-close reveal (only matured H_1D at Day 1 close; H_O2O matures next open!)
    r1_rec, r1_payload = ledger.reveal_post_close(
        target_commit_chain_hash=c1_rec.chain_hash,
        reveal_ts_ns=t_close_1 + 300_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: 0.007},
        realized_portfolio_return=0.0065,
    )
    assert r1_payload.directional_hit_rate == 1.0
    assert r1_payload.wwz26_e_value_step == pytest.approx(0.80, abs=1e-12)

    # Day 2 pre-open commit chained onto Day 1 reveal
    day_16 = (dt.date(2023, 11, 16) - dt.date(1970, 1, 1)).days
    t_open_2 = session_open_ts_ns(MarketId.US_EQ, day_16)
    t_close_2 = session_close_ts_ns(MarketId.US_EQ, day_16)
    c2_payload = PreOpenPredictionPayload(
        market_id=MarketId.US_EQ,
        execution_mode=DataMode.MODE_A_PRE2024,
        commit_ts_ns=t_open_2 - 30_000_000_000,
        market_open_ts_ns=t_open_2,
        market_close_ts_ns=t_close_2,
        horizon_predictions=_make_12_horizon_preds(-0.003),
        weights={1001: -0.20, 1002: 0.20},
        p_abstain=0.15,
        wwz26_state=r1_payload.updated_wwz26_state,
        model_sha256=model_sha,
        dataset_manifest_sha256=ds_sha,
    )
    c2_rec = ledger.commit_pre_open(c2_payload)
    assert c2_rec.prev_chain_hash == r1_rec.chain_hash

    rep = ledger.verify_chain()
    assert rep.ok is True
    assert rep.n_records == 3 and rep.n_commits == 2 and rep.n_reveals == 1
    assert rep.chain_head_hash == c2_rec.chain_hash

    # Persist to JSONL and reload cleanly
    jsonl_path = tmp_path / "preopen_ledger.jsonl"
    ledger.write_jsonl(jsonl_path)
    reloaded = PreOpenCryptographicAuditLedger.load_jsonl(jsonl_path, hmac_secret_key=secret)
    assert reloaded.verify_chain().ok is True
    assert reloaded.chain_head_hash == ledger.chain_head_hash

    # Systematic 1-byte tampering checks across EVERY record in chain (on detached fixtures)!
    assert isinstance(reloaded.records, tuple)
    for rec_idx in range(len(reloaded.records)):
        orig = reloaded.records[rec_idx]
        # Flip 1 byte in middle of payload_bytes
        raw = bytearray(orig.payload_bytes)
        mid = len(raw) // 2
        raw[mid] ^= 0x01
        det1 = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
        det1._records = list(reloaded.records)
        det1._records[rec_idx] = replace(orig, payload_bytes=bytes(raw))
        bad_rep = det1.verify_chain()
        assert bad_rep.ok is False and bad_rep.first_error_seq == rec_idx

        # Flip 1 hex char in chain_hash
        bad_ch = ("0" if orig.chain_hash[0] != "0" else "1") + orig.chain_hash[1:]
        det2 = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
        det2._records = list(reloaded.records)
        det2._records[rec_idx] = replace(orig, chain_hash=bad_ch)
        bad_rep2 = det2.verify_chain()
        assert bad_rep2.ok is False and bad_rep2.first_error_seq == rec_idx

        # Mutate metadata p_abstain without touching payload_bytes (on detached fixture)
        if orig.kind == 1:
            det3 = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
            det3._records = list(reloaded.records)
            det3._records[rec_idx] = replace(orig, p_abstain=min(1.0, orig.p_abstain + 0.01))
            bad_rep3 = det3.verify_chain()
            assert bad_rep3.ok is False and bad_rep3.first_error_seq == rec_idx


@pytest.mark.parametrize("target_market", [MarketId.CN_A, MarketId.CRYPTO_24X7])
def test_cross_market_ood_degradation_audit_graceful_risk_reduction(
    target_market: MarketId,
) -> None:
    """US-trained frozen model on stressed OOD CN/Crypto reduces tail CVaR & drawdown gracefully."""
    rng = np.random.default_rng(20260 + int(target_market))
    n_cal = 200
    embargo = 5
    n_eval = 160
    n_tot = n_cal + embargo + n_eval

    # Valid exchange-calendar non-overlapping trading sessions (P1-B4-14: skips weekends/holidays!)
    start_ts, matured_ts = _make_exchange_sessions(target_market, dt.date(2022, 1, 4), n_tot)

    # Confidence scores: high-confidence predictions are well-calibrated in cal prefix,
    # while low-confidence predictions suffer heavy OOD errors; then in eval suffix a severe
    # OOD regime shock hits ALL predictions with fat negative tails!
    conf = rng.uniform(0.05, 0.98, size=n_tot)
    rets = np.zeros(n_tot, dtype=np.float64)
    for t in range(n_tot):
        if t < n_cal + embargo:
            if conf[t] >= 0.72:
                rets[t] = rng.normal(0.002, 0.007)
            else:
                rets[t] = rng.normal(-0.012, 0.030)
        else:
            # Severe OOD structural break on target market (CN limit crashes / Crypto cascade)
            if t < n_cal + embargo + 40:
                rets[t] = rng.normal(-0.005, 0.025) if conf[t] < 0.72 else rng.normal(-0.008, 0.020)
            else:
                # Heavy tail crash shock where unguarded US-trained model blows up!
                rets[t] = rng.normal(-0.032, 0.040)

    # US-trained model under-estimates target OOD VaR / ES
    var_f = np.full(n_tot, 0.015, dtype=np.float64)
    es_f = np.full(n_tot, 0.024, dtype=np.float64)

    auditor = CrossMarketOODDegradationAudit(
        ltt_alpha=0.20,
        ltt_delta=0.10,
        ltt_block_size=10,
        ltt_embargo_gap=embargo,
        max_horizon_sessions=1,
        wwz_p_tail=0.05,
        wwz_delta=0.05,
        wwz_gamma=0.30,
        wwz_half_scale=2.0,
        independence_assumption_attestation="EXCHANGE_BLOCK_EMBARGO_GTE_HORIZON_ATTESTED_V15",
    )
    model_sha = hashlib.sha256(b"us_eq_trained_frozen_v15").hexdigest()
    rep = auditor.evaluate_transfer(
        model_sha256=model_sha,
        source_market=MarketId.US_EQ,
        target_market=target_market,
        confidence_scores=conf,
        realized_returns=rets,
        var_loss_forecasts=var_f,
        es_loss_forecasts=es_f,
        start_ts_ns=start_ts,
        matured_ts_ns=matured_ts,
        n_cal_steps=n_cal,
    )

    assert rep.source_market == MarketId.US_EQ
    assert rep.target_market == target_market
    assert rep.wwz26_unguarded.rejected is True
    assert rep.wwz26_guarded.rejected is False
    assert rep.guarded_cvar_95 < rep.unguarded_cvar_95 * 0.50
    assert rep.guarded_max_drawdown < rep.unguarded_max_drawdown * 0.50
    # Short 110-session calibration with block_size=10 yields infeasible LTT -> fail-closed 100%
    # abstention (feasible-LTT + live WWZ26 latch is tested separately in Group F per P1-B4-17).
    assert rep.ltt_result.feasible is False
    assert rep.ltt_abstention_rate == 1.0
    assert math.isfinite(rep.placebo_cvar_95) and math.isfinite(rep.placebo_max_drawdown)
    assert len(rep.block_cvar_guarded) >= 5
    assert len(rep.block_cvar_unguarded) == len(rep.block_cvar_guarded)
    assert rep.graceful_degradation_passed is True

    # Strict zero-lookahead: mutating future eval returns [k:] MUST NOT alter exposure[:k]!
    cut = 30
    rets_mut = rets.copy()
    rets_mut[n_cal + embargo + cut :] = -0.50
    rep_mut = auditor.evaluate_transfer(
        model_sha256=model_sha,
        source_market=MarketId.US_EQ,
        target_market=target_market,
        confidence_scores=conf,
        realized_returns=rets_mut,
        var_loss_forecasts=var_f,
        es_loss_forecasts=es_f,
        start_ts_ns=start_ts,
        matured_ts_ns=matured_ts,
        n_cal_steps=n_cal,
    )
    assert np.array_equal(
        rep.guarded_exposure_trajectory[:cut],
        rep_mut.guarded_exposure_trajectory[:cut],
    )

    # Same-market evaluation rejected fail-closed
    with pytest.raises(ValueError, match="distinct markets"):
        auditor.evaluate_transfer(
            model_sha256=model_sha,
            source_market=MarketId.US_EQ,
            target_market=MarketId.US_EQ,
            confidence_scores=conf,
            realized_returns=rets,
            var_loss_forecasts=var_f,
            es_loss_forecasts=es_f,
            start_ts_ns=start_ts,
            matured_ts_ns=matured_ts,
            n_cal_steps=n_cal,
        )


# ===========================================================================
# GROUP E: Mandatory 4-Pillar Verification Suite (#1641 + #1642 Upgrades)
# ===========================================================================
def test_pillar1_dfl_gradcheck_at_zero_trade_ow_and_dual_cvar_regret() -> None:
    """Pillar 1: FP64 gradcheck (rtol<=1e-4, atol<=1e-6) at u_i==0, OW impact, & dual CVaR."""
    dfl_ow = DifferentiableDFLPortfolioLayer(
        market_neutral=True,
        max_weight=0.35,
        gross_cap=1.0,
        sharpe_weight=1.0,
        cvar_weight=0.5,
        turnover_weight=0.15,
        cvar_p_tail=0.15,
        cvar_tau=5e-3,
        ow_lambda=0.005,
        ow_decay=0.6,
        init_output_gate=1.0,
    ).double()

    rng = torch.Generator().manual_seed(2026)
    scores = torch.randn((1, 10, 6), generator=rng, dtype=torch.float64, requires_grad=True)
    returns = 0.01 * torch.randn((1, 10, 6), generator=rng, dtype=torch.float64)
    vol = torch.full((1, 10, 6), 0.02, dtype=torch.float64)

    # Set prev_weights == step-0 projected weights so step-0 trades u_0 == 0 identically!
    with torch.no_grad():
        w_init, _, _, _ = dfl_ow.project_weights(scores, asset_vol=vol)
        prev_w_exact = w_init[:, 0, :].clone()
    out_zero_u = dfl_ow(scores, returns, asset_vol=vol, prev_weights=prev_w_exact)
    assert float(out_zero_u.trades[:, 0, :].abs().max().item()) <= 1e-15

    def _loss_zero_u(sc_in: torch.Tensor, log_sc: torch.Tensor) -> torch.Tensor:
        dfl_ow.log_score_scale.data.copy_(log_sc.detach())
        # Pass log_sc differentiably by scaling scores by exp(log_sc) - exp(0) trick
        sc_eff = sc_in * torch.exp(log_sc - dfl_ow.log_score_scale.detach())
        return dfl_ow(sc_eff, returns, asset_vol=vol, prev_weights=prev_w_exact).total_loss

    log_sc_in = torch.zeros((), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        _loss_zero_u, (scores, log_sc_in), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    # Dual CVaR-of-regret minibatch reweighting (arXiv:2611.19575) axioms + FP64 gradcheck
    losses_b = torch.tensor([0.10, 0.40, 1.20, 2.50], dtype=torch.float64)
    q_w = dual_cvar_regret_weights(losses_b, alpha=0.50, beta=0.40)
    assert abs(float(q_w.sum().item()) - 1.0) <= 1e-12
    assert float(q_w.min().item()) >= 0.0
    assert float(q_w.max().item()) <= (1.0 / (0.50 * 4.0)) + 1e-12
    assert float(q_w[3].item()) > float(q_w[2].item()) > float(q_w[1].item()) > float(q_w[0].item())

    dfl_dual = DifferentiableDFLPortfolioLayer(
        market_neutral=True,
        max_weight=0.35,
        gross_cap=1.0,
        ow_lambda=0.004,
        ow_decay=0.5,
        use_dual_cvar_regret_weights=True,
        regret_alpha=0.50,
        regret_beta=0.40,
        cvar_p_tail=0.20,
        cvar_tau=5e-3,
        init_output_gate=1.0,
    ).double()
    sc_b = torch.randn((4, 8, 5), generator=rng, dtype=torch.float64, requires_grad=True)
    ret_b = 0.01 * torch.randn((4, 8, 5), generator=rng, dtype=torch.float64)

    def _loss_dual(sc_in: torch.Tensor) -> torch.Tensor:
        return dfl_dual(sc_in, ret_b).total_loss

    assert torch.autograd.gradcheck(_loss_dual, (sc_b,), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_pillar2_differential_fp64_dfl_capacity_jpc_and_rfc9162_merkle() -> None:
    """Pillar 2: Independent naive FP64 references for DFL+OW, 4/9 capacity, JPC, & RFC 9162."""
    # 1. Independent naive FP64 loop for DFL + strictly lagged OW transient state + self-impact
    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=True,
        max_weight=0.30,
        gross_cap=1.0,
        sharpe_weight=1.0,
        cvar_weight=0.5,
        turnover_weight=0.2,
        cvar_p_tail=0.10,
        cvar_tau=2e-3,
        ow_lambda=0.006,
        ow_decay=0.7,
        ow_self_impact_lambda=0.001,
        init_output_gate=1.0,
    ).double()
    rng = torch.Generator().manual_seed(1337)
    sc = torch.randn((2, 12, 5), generator=rng, dtype=torch.float64)
    rets = 0.015 * torch.randn((2, 12, 5), generator=rng, dtype=torch.float64)
    out = dfl(sc, rets, linear_cost_rate=6e-4, impact_kappa=4e-3)

    w_np = out.weights.detach().numpy()
    r_np = rets.detach().numpy()
    eps = dfl.turnover_smoothing_eps
    for b_idx in range(2):
        ow_st = np.zeros(5, dtype=np.float64)
        net_r_ref = np.zeros(12, dtype=np.float64)
        ow_lag_ref = np.zeros(12, dtype=np.float64)
        turn_ref = np.zeros(12, dtype=np.float64)
        for t in range(12):
            w_prev = np.zeros(5, dtype=np.float64) if t == 0 else w_np[b_idx, t - 1]
            u = w_np[b_idx, t] - w_prev
            s_l1 = np.sqrt(u * u + eps * eps) - eps
            s_32 = np.power(u * u + eps * eps, 0.75) - (eps**1.5)
            ow_pre = 0.7 * ow_st
            ow_lag_ref[t] = float(np.sum(u * ow_pre))
            # NEW-P1-B4-5: PSD Obizhaeva-Wang midpoint execution cost (0.5*lam + self_lam)*u^2
            ow_cost = ow_lag_ref[t] + float(np.sum((0.5 * 0.006 + 0.001) * u * u))
            ow_st = ow_pre + 0.006 * u
            cost = float(np.sum(6e-4 * s_l1 + 4e-3 * s_32)) + ow_cost
            net_r_ref[t] = float(np.dot(w_np[b_idx, t], r_np[b_idx, t])) - cost
            turn_ref[t] = float(np.sum(s_l1))
        assert np.allclose(out.net_returns[b_idx].detach().numpy(), net_r_ref, atol=1e-12)
        assert out.ow_lagged_cost is not None
        assert np.allclose(out.ow_lagged_cost[b_idx].detach().numpy(), ow_lag_ref, atol=1e-12)
        mean_r = float(np.mean(net_r_ref))
        std_r = math.sqrt(float(np.mean((net_r_ref - mean_r) ** 2)) + dfl.sharpe_eps**2)
        assert abs(float(out.net_sharpe[b_idx].item()) - (mean_r / std_r)) <= 1e-12
        assert abs(float(out.mean_turnover[b_idx].item()) - float(np.mean(turn_ref))) <= 1e-12

    # 2. Exact analytical 4/9 Q_marg / Q_breakeven identity (eta_quad == 0) & Bucci linear flag
    dec_ts = 1_700_000_000_000_000_000
    c_pure_sqrt = CapacityCandidateAsset(
        asset_uid=777,
        symbol="PURE_SQRT",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=dec_ts,
        adv_avail_ts_ns=dec_ts,
        cpi_as_of=310.0,
        cpi_avail_ts_ns=dec_ts,
        p_mid_primary=100.0,
        r_hat_cons_long=0.010,
        r_hat_cons_short=-0.002,
        adv_21d_nominal=500_000_000.0,
        sigma_daily=0.02,
        c_entry_spread=0.0004,
        c_exit_spread=0.0004,
        c_fixed_fee=0.0002,
        y_impact=0.60,
        eta_quad=0.0,
        phi_max=0.10,
    )
    router = CapacityAwareLiquidityRouter(max_single_weight=0.50)
    r_small = router.route_capital([c_pure_sqrt], 100_000.0)
    a0 = r_small.assessments[0]
    assert abs((a0.q_marg / a0.q_breakeven) - (4.0 / 9.0)) <= 1e-12
    assert a0.bucci_linear_regime is True  # Q/ADV = 50k / 500M = 1e-4 < 1e-3

    # 3. Closed-form JPC metric differential check
    assert abs(compute_jpc_metric(np.eye(4)) - 1.0) <= 1e-12
    assert abs(compute_jpc_metric(np.full((3, 3), 2.5)) - 0.0) <= 1e-12
    m_jpc = np.array([[1.0, 0.4, 0.2], [0.5, 1.2, 0.3], [0.1, 0.6, 0.8]], dtype=np.float64)
    d_bar = (1.0 + 1.2 + 0.8) / 3.0
    o_bar = (0.4 + 0.2 + 0.5 + 0.3 + 0.1 + 0.6) / 6.0
    assert abs(compute_jpc_metric(m_jpc) - (d_bar - o_bar) / abs(d_bar)) <= 1e-12

    # 4. Ledger RFC 9162 Merkle tree + inclusion & consistency proofs across 6 records
    secret = b"V15_RFC9162_AUDIT_KEY_32BYTES_OK"
    ledger = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    m_sha = hashlib.sha256(b"model_v15").hexdigest()
    d_sha = hashlib.sha256(b"ds_v15").hexdigest()
    roots: list[bytes] = []
    cur_wwz = WWZ26AuditState()
    s_days, c_days = _make_exchange_sessions(MarketId.US_EQ, dt.date(2023, 11, 13), 3)
    for day in range(3):
        t_open = int(s_days[day])
        t_close = int(c_days[day])
        c_rec = ledger.commit_pre_open(
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=t_open - 60_000_000_000,
                market_open_ts_ns=t_open,
                market_close_ts_ns=t_close,
                horizon_predictions=_make_12_horizon_preds(0.004),
                weights={101: 0.20, 102: -0.20},
                p_abstain=0.10,
                wwz26_state=cur_wwz,
                model_sha256=m_sha,
                dataset_manifest_sha256=d_sha,
                tsa_accuracy_ns=5_000_000_000,
            )
        )
        roots.append(bytes.fromhex(ledger.merkle_root_hex))
        _, r_pay = ledger.reveal_post_close(
            target_commit_chain_hash=c_rec.chain_hash,
            reveal_ts_ns=t_close + 60_000_000_000,
            realized_horizon_returns={HorizonId.H_1D: 0.005},
            realized_portfolio_return=0.005,
            var_loss_forecast=0.015,
            es_loss_forecast=0.025,
        )
        cur_wwz = r_pay.updated_wwz26_state
        roots.append(bytes.fromhex(ledger.merkle_root_hex))

    final_root = bytes.fromhex(ledger.merkle_root_hex)
    n_tot = len(ledger.records)
    assert n_tot == 6
    for idx, rec in enumerate(ledger.records):
        inc = ledger.export_inclusion_proof(idx)
        assert verify_rfc9162_inclusion_proof(
            bytes.fromhex(rec.chain_hash), idx, n_tot, inc, final_root
        )
    for m_size in range(1, n_tot + 1):
        cons = ledger.export_consistency_proof(m_size)
        assert verify_rfc9162_consistency_proof(m_size, n_tot, roots[m_size - 1], final_root, cons)


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    order_qty=st.integers(min_value=-50_000, max_value=50_000),
    tape_ofi=st.integers(min_value=-100_000, max_value=100_000),
    open_px_usd=st.integers(min_value=50, max_value=150),
    pop_mask=st.integers(min_value=0, max_value=POP_MASK_ALL),
    mm_inv=st.integers(min_value=-20_000, max_value=20_000),
)
def test_pillar3_hypothesis_multiagent_0bit_parity(
    order_qty: int,
    tape_ofi: int,
    open_px_usd: int,
    pop_mask: int,
    mm_inv: int,
) -> None:
    """Pillar 3: Hypothesis fuzzing proves 0-bit C++20 <-> Python SHA-256 parity across states."""
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=False)
    cfg = MaStepConfigPy()
    asset = MaAssetStatePy(
        asset_uid=4242,
        mm_inventory_micro=mm_inv * QTY_MICRO_SCALE,
        active_pop_mask=pop_mask,
    )
    bar = _make_bar(
        open_px_usd * PRICE_TICK_SCALE,
        open_px_usd * PRICE_TICK_SCALE,
        order_qty * QTY_MICRO_SCALE,
        cfg.bar_open_ts_ns,
        tape_ofi_micro=tape_ofi * QTY_MICRO_SCALE,
    )
    acc = _make_account(20_000_000)

    st_c, _, _, _, dig_c = bridge.step_multiagent(cfg, [asset], [bar], acc)
    st_p, na_p, nacc_p, outs_p = step_multiagent_py(cfg, [asset], [bar], acc)
    assert st_c == st_p == V15_MA_OK
    dig_p = sha256_ma_state_digest_py(na_p, nacc_p, outs_p)
    assert dig_c == dig_p


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    a1=st.floats(min_value=1e4, max_value=1e7, allow_nan=False, allow_infinity=False),
    mult=st.floats(min_value=1.5, max_value=1e4, allow_nan=False, allow_infinity=False),
    alpha_bps=st.floats(min_value=25.0, max_value=150.0, allow_nan=False, allow_infinity=False),
)
def test_pillar3_hypothesis_capacity_monotonicity_and_bounds(
    a1: float, mult: float, alpha_bps: float
) -> None:
    """Pillar 3: Hypothesis proves monotonic capacity degradation & Q <= min(Q_marg, Q_max)."""
    a2 = a1 * mult
    dec_ts = 1_700_000_000_000_000_000
    cands = [
        CapacityCandidateAsset(
            asset_uid=10 + k,
            symbol=f"HYP_{k}",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            adv_avail_ts_ns=dec_ts,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=dec_ts,
            p_mid_primary=40.0,
            r_hat_cons_long=alpha_bps * 1e-4,
            r_hat_cons_short=-0.001,
            adv_21d_nominal=5_000_000.0 * (k + 1),
            sigma_daily=0.02,
            c_entry_spread=0.0004,
            c_exit_spread=0.0004,
            c_fixed_fee=0.0002,
            y_impact=0.60,
            eta_quad=0.05,
            phi_max=0.05,
        )
        for k in range(5)
    ]
    router = CapacityAwareLiquidityRouter(max_single_weight=0.25)
    r1 = router.route_capital(cands, a1)
    r2 = router.route_capital(cands, a2)
    assert r1.routed_portfolio_net_alpha_bps >= r2.routed_portfolio_net_alpha_bps - 1e-9
    for r in (r1, r2):
        assert r.total_routed_notional_base <= r.target_aum_base + 1e-6
        for a in r.assessments:
            if a.status == "ROUTED":
                assert a.routed_notional_base <= min(a.q_marg, a.q_max) + 1e-6


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    n_leaves=st.integers(min_value=1, max_value=16),
    seed_int=st.integers(min_value=0, max_value=10_000),
)
def test_pillar3_hypothesis_rfc9162_merkle_inclusion_and_consistency(
    n_leaves: int, seed_int: int
) -> None:
    """Pillar 3: Hypothesis verifies RFC 9162 inclusion/consistency & 1-bit tamper rejection."""
    leaves = [hashlib.sha256(f"{seed_int}:{i}".encode()).digest() for i in range(n_leaves)]
    root = rfc9162_merkle_tree_hash(leaves)
    for idx in range(n_leaves):
        proof = rfc9162_inclusion_proof(leaves, idx)
        assert verify_rfc9162_inclusion_proof(leaves[idx], idx, n_leaves, proof, root)
        flipped = bytearray(leaves[idx])
        flipped[0] ^= 0x01
        assert not verify_rfc9162_inclusion_proof(bytes(flipped), idx, n_leaves, proof, root)
    for m_size in range(1, n_leaves + 1):
        m_root = rfc9162_merkle_tree_hash(leaves[:m_size])
        cproof = rfc9162_consistency_proof(leaves, m_size)
        assert verify_rfc9162_consistency_proof(m_size, n_leaves, m_root, root, cproof)


def test_pillar4_mutation_kill_matrix() -> None:
    """Pillar 4: Explicit 8-mutant fault-injection kill matrix (0 surviving mutants)."""
    m_sha = hashlib.sha256(b"mutant_model").hexdigest()
    d_sha = hashlib.sha256(b"mutant_ds").hexdigest()
    day_17 = (dt.date(2023, 11, 17) - dt.date(1970, 1, 1)).days
    open_ts = session_open_ts_ns(MarketId.US_EQ, day_17)
    close_ts = session_close_ts_ns(MarketId.US_EQ, day_17)

    # M1: TSA accuracy boundary mutant (commit < open, but commit + tsa_accuracy_ns == open)
    with pytest.raises(PostOpenCommitError):
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=open_ts - 5_000_000_000,
            market_open_ts_ns=open_ts,
            market_close_ts_ns=close_ts,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            tsa_accuracy_ns=5_000_000_000,
        )

    # M2: RFC 9162 second-preimage mutant (64B leaf == left || right vs 0x01 internal node)
    left_h = rfc9162_leaf_hash(b"A")
    right_h = rfc9162_leaf_hash(b"B")
    assert rfc9162_leaf_hash(left_h + right_h) != rfc9162_node_hash(left_h, right_h)

    # M3: RFC 5816 require_ess_cert_id_v2=False downgrade mutant
    secret = b"V15_MUTANT_KILL_KEY_32BYTES_PASS"
    ledger = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    c_rec = ledger.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=open_ts - 10_000_000_000,
            market_open_ts_ns=open_ts,
            market_close_ts_ns=close_ts,
            horizon_predictions=_make_12_horizon_preds(0.005),
            weights={1: 0.2, 2: -0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
        )
    )
    # M3 (P1-B4-16): Checksum-valid RFC 5816 require_ess_cert_id_v2=False mutant!
    env_bad_5816 = copy.deepcopy(ledger.export_timestamp_envelope(0))
    env_bad_5816["rfc3161_tsa"]["require_ess_cert_id_v2"] = False
    body_5816 = {k: v for k, v in env_bad_5816.items() if k != "envelope_sha256"}
    env_bad_5816["envelope_sha256"] = hashlib.sha256(
        json.dumps(body_5816, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    ok_5816, msg_5816 = verify_timestamp_envelope(env_bad_5816)
    assert (not ok_5816) and msg_5816 == "RFC5816_ESS_CERT_ID_V2_REQUIRED"

    # M4: Sign-flipped DFL gradient mutant degrades loss while valid descent improves it
    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.35, gross_cap=1.0, init_output_gate=1.0
    )
    g = torch.Generator().manual_seed(55)
    alpha = 0.015 * torch.randn((2, 20, 6), generator=g)
    realized = alpha + 0.003 * torch.randn((2, 20, 6), generator=g)
    theta_good = torch.nn.Parameter(torch.tensor(0.5))
    theta_bad = torch.nn.Parameter(torch.tensor(0.5))
    loss0 = float(dfl(theta_good * alpha, realized).total_loss.item())
    for _ in range(10):
        l_g = dfl(theta_good * alpha, realized).total_loss
        g_g = torch.autograd.grad(l_g, theta_good)[0]
        with torch.no_grad():
            theta_good -= 0.2 * g_g
        l_b = dfl(theta_bad * alpha, realized).total_loss
        g_b = torch.autograd.grad(l_b, theta_bad)[0]
        with torch.no_grad():
            theta_bad += 0.2 * g_b  # Sign-flipped mutant!
    assert float(dfl(theta_good * alpha, realized).total_loss.item()) < loss0
    assert float(dfl(theta_bad * alpha, realized).total_loss.item()) > loss0

    # M5: Multi-agent +1 ns tape lookahead mutant
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=False)
    cfg = MaStepConfigPy()
    a0 = MaAssetStatePy(asset_uid=88)
    acc0 = _make_account(10_000_000)
    b_leak = _make_bar(
        100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 1000 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )
    b_leak.tape_avail_ts_ns = cfg.bar_open_ts_ns + 1
    assert bridge.step_multiagent(cfg, [a0], [b_leak], acc0)[0] == V15_MA_CAUSALITY_VIOLATION
    assert step_multiagent_py(cfg, [a0], [b_leak], acc0)[0] == V15_MA_CAUSALITY_VIOLATION

    # M6: Capacity router +1 ns CPI availability lookahead mutant
    with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
        CapacityCandidateAsset(
            asset_uid=99,
            symbol="LEAK_CPI",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=open_ts,
            cpi_avail_ts_ns=open_ts + 1,
            p_mid_primary=50.0,
            r_hat_cons_long=0.01,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
        )

    # M7: Wire integer wrap attack (2**63 qty, 2**128+7 cash, pop_id=256)
    b_wrap = _make_bar(100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 1 << 63, cfg.bar_open_ts_ns)
    assert bridge.step_multiagent(cfg, [a0], [b_wrap], acc0)[0] == V15_MA_ARITH_OVERFLOW
    assert step_multiagent_py(cfg, [a0], [b_wrap], acc0)[0] == V15_MA_ARITH_OVERFLOW
    acc_wrap = _make_account(10_000_000)
    acc_wrap.cash_femto = (1 << 128) + 7
    assert (
        bridge.step_multiagent(
            cfg,
            [a0],
            [_make_bar(100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 0, cfg.bar_open_ts_ns)],
            acc_wrap,
        )[0]
        == V15_MA_ARITH_OVERFLOW
    )
    assert (
        step_multiagent_py(
            cfg,
            [a0],
            [_make_bar(100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 0, cfg.bar_open_ts_ns)],
            acc_wrap,
        )[0]
        == V15_MA_ARITH_OVERFLOW
    )
    assert bridge.philox4x32_10_ma(1, 1, 0, 1, 256, 0)[0] == V15_MA_INVALID_ARGUMENT
    assert philox4x32_10_ma_py(1, 1, 0, 1, 256, 0)[0] == V15_MA_INVALID_ARGUMENT

    # M8: Forged post-close reveal wwz26_e_value_step (even with recomputed HMAC & chain_hash!)
    r_rec, r_pay = ledger.reveal_post_close(
        target_commit_chain_hash=c_rec.chain_hash,
        reveal_ts_ns=close_ts + 60_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: 0.005},
        realized_portfolio_return=0.005,
        var_loss_forecast=0.015,
        es_loss_forecast=0.025,
    )
    forged_pay = replace(r_pay, wwz26_e_value_step=r_pay.wwz26_e_value_step + 0.50)
    forged_bytes = _encode_reveal_payload_tlv(forged_pay)
    forged_sha = hashlib.sha256(forged_bytes).hexdigest()
    forged_hmac = ledger._compute_record_hmac(r_rec.prev_chain_hash, forged_bytes)
    forged_ch = ledger._compute_chain_hash(
        r_rec.seq_no, r_rec.prev_chain_hash, forged_sha, forged_hmac
    )
    det_f = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    det_f._records = [
        ledger.records[0],
        replace(
            r_rec,
            payload_bytes=forged_bytes,
            payload_sha256=forged_sha,
            hmac_signature_hex=forged_hmac,
            chain_hash=forged_ch,
        ),
    ]
    bad_rep = det_f.verify_chain()
    assert bad_rep.ok is False and bad_rep.error_reason == "REVEAL_WWZ26_EVALUE_INCONSISTENT"


# ===========================================================================
# GROUP F: Codex GPT-6.2 Astra Max Pass 1B Complete Witness Regressions
# (Closing ALL 8 P0 + 17 P1 + 5 P2 Findings with Concrete Reproducers)
# ===========================================================================
def test_pass1b_p0_b4_1_capacity_zero_impact_waterfilling_and_p1_b4_10_11() -> None:
    """Exact Astra P0-B4-1 ($100k/75% cap/0.0002 & 0.001 fee) + P1-B4-10/11 witnesses."""
    dec_ts = 1_700_000_000_000_000_000

    # 1. P0-B4-1: Zero-impact equal-marginal-price ties NEVER exceed AUM (and NEVER drop to $0!)
    for fee in (0.0002, 0.001):
        cands = [
            CapacityCandidateAsset(
                asset_uid=1 + k,
                symbol=f"ZERO_IMP_{k}",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=dec_ts,
                adv_avail_ts_ns=dec_ts,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=dec_ts,
                p_mid_primary=100.0,
                r_hat_cons_long=0.01,
                r_hat_cons_short=-0.01,
                adv_21d_nominal=500_000_000.0,
                sigma_daily=0.02,
                c_entry_spread=0.0,
                c_exit_spread=0.0,
                c_fixed_fee=fee,
                y_impact=0.0,
                eta_quad=0.0,
                phi_max=0.50,
            )
            for k in range(2)
        ]
        res = CapacityAwareLiquidityRouter(max_single_weight=0.75).route_capital(cands, 100_000.0)
        assert abs(res.total_routed_notional_base - 100_000.0) <= 1e-6
        assert all(abs(a.routed_notional_base - 50_000.0) <= 1e-6 for a in res.assessments)
        assert res.utilization_ratio <= 1.0 + 1e-12

    # 2. P1-B4-10: Missing ADV clock, missing CPI, missing CPI clock, or omitted short borrow -> 0.0
    missing_evidence = [
        CapacityCandidateAsset(
            asset_uid=10,
            symbol="NO_ADV_CLK",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            adv_avail_ts_ns=None,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=dec_ts,
            p_mid_primary=50.0,
            r_hat_cons_long=0.02,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
        ),
        CapacityCandidateAsset(
            asset_uid=11,
            symbol="NO_CPI",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            adv_avail_ts_ns=dec_ts,
            cpi_as_of=None,
            cpi_avail_ts_ns=dec_ts,
            p_mid_primary=50.0,
            r_hat_cons_long=0.02,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
        ),
        CapacityCandidateAsset(
            asset_uid=12,
            symbol="NO_CPI_CLK",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            adv_avail_ts_ns=dec_ts,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=None,
            p_mid_primary=50.0,
            r_hat_cons_long=0.02,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
        ),
        # Default stock_borrow_rate_annual is None -> short candidate MUST fail closed!
        CapacityCandidateAsset(
            asset_uid=13,
            symbol="DEFAULT_OMITTED_BORROW",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=dec_ts,
            adv_avail_ts_ns=dec_ts,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=dec_ts,
            p_mid_primary=50.0,
            r_hat_cons_long=-0.02,
            r_hat_cons_short=-0.05,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
        ),
    ]
    r_miss = CapacityAwareLiquidityRouter().route_capital(missing_evidence, 1_000_000.0)
    assert r_miss.n_routed_assets == 0
    assert r_miss.n_indeterminate_assets == 4
    assert r_miss.total_routed_notional_base == 0.0

    # 3. P1-B4-11: Duplicate asset_uid & mixed decision_ts_ns rejected fail-closed
    valid_a = CapacityCandidateAsset(
        asset_uid=501,
        symbol="A",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=dec_ts,
        adv_avail_ts_ns=dec_ts,
        cpi_as_of=310.0,
        cpi_avail_ts_ns=dec_ts,
        p_mid_primary=50.0,
        r_hat_cons_long=0.02,
        r_hat_cons_short=-0.01,
        adv_21d_nominal=20_000_000.0,
        sigma_daily=0.02,
    )
    with pytest.raises(ValueError, match="DUPLICATE_ASSET_UID"):
        CapacityAwareLiquidityRouter().route_capital([valid_a, valid_a], 1_000_000.0)

    later_b = replace(valid_a, asset_uid=502, symbol="B", decision_ts_ns=dec_ts + 1_000)
    with pytest.raises(ValueError, match="MIXED_DECISION_TIMESTAMPS"):
        CapacityAwareLiquidityRouter().route_capital([valid_a, later_b], 1_000_000.0)


def test_pass1b_p0_b4_2_and_p1_b4_1_2_3_4_multiagent_causality_and_interacting_league() -> None:
    """Exact Astra P0-B4-2, P1-B4-1/2/3/4, & P2-B4-3 multi-agent + league witnesses."""
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=True)

    # 1. P0-B4-2: decision=100, tape_avail=150, bar_open=200 -> policy MUST NOT see open or tape!
    env_obs = MultiAgentMarketEnv(
        [MaAssetStatePy(asset_uid=7001)],
        _make_account(10_000_000),
        backend="verify_parity",
        bridge=bridge,
    )
    bar_a = _make_bar(105 * PRICE_TICK_SCALE, 108 * PRICE_TICK_SCALE, 0, 150, tape_ofi_micro=99_000)
    bar_b = _make_bar(
        250 * PRICE_TICK_SCALE, 300 * PRICE_TICK_SCALE, 0, 150, tape_ofi_micro=-88_000
    )
    obs_a = env_obs.build_causal_observation([bar_a], step_ts_ns=100, bar_open_ts_ns=200)
    obs_b = env_obs.build_causal_observation([bar_b], step_ts_ns=100, bar_open_ts_ns=200)
    assert obs_a.open_px_available is False
    assert obs_a.open_px_i64 == (None,) and obs_a.tape_ofi_micro == (None,)
    assert obs_a == obs_b  # Exact 0-bit invariance to post-decision open/tape!

    # When decision IS at the open (step_ts_ns == bar_open_ts_ns == 200 >= tape_avail=150), visible
    obs_open = env_obs.build_causal_observation([bar_a], step_ts_ns=200, bar_open_ts_ns=200)
    assert obs_open.open_px_available is True
    assert obs_open.open_px_i64 == (105 * PRICE_TICK_SCALE,)
    assert obs_open.tape_ofi_micro == (99_000,)

    # 2. P1-B4-1: UINT32_MAX same_dir_streak -> 1,000,000 identically in C++20 & Python (0-bit!)
    cfg = MaStepConfigPy()
    a_max = MaAssetStatePy(asset_uid=7002, same_dir_streak=0xFFFFFFFF, last_order_sign=1)
    acc0 = _make_account(10_000_000)
    b_buy = _make_bar(
        100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 1_000 * QTY_MICRO_SCALE, cfg.bar_open_ts_ns
    )
    st_c, na_c, nacc_c, _, dig_c = bridge.step_multiagent(cfg, [a_max], [b_buy], acc0)
    st_p, na_p, nacc_p, outs_p = step_multiagent_py(cfg, [a_max], [b_buy], acc0)
    assert st_c == st_p == V15_MA_OK
    assert na_c[0].same_dir_streak == na_p[0].same_dir_streak == 1_000_000
    assert dig_c == sha256_ma_state_digest_py(na_p, nacc_p, outs_p)

    # 3. P1-B4-2 & P1-B4-3: non-boolean has_committed_ts=2 & checkpoint step_idx resume continuity
    acc_bad_flag = acc0.clone()
    acc_bad_flag.has_committed_ts = 2
    assert bridge.step_multiagent(cfg, [a_max], [b_buy], acc_bad_flag)[0] == V15_MA_INVALID_ARGUMENT
    assert step_multiagent_py(cfg, [a_max], [b_buy], acc_bad_flag)[0] == V15_MA_INVALID_ARGUMENT

    acc_ckpt = nacc_c.clone()
    acc_ckpt.next_step_idx = 17
    env_resumed = MultiAgentMarketEnv(na_c, acc_ckpt, backend="verify_parity", bridge=bridge)
    assert env_resumed.step_idx == 17
    cfg_reuse = MaStepConfigPy(step_idx=0, step_ts_ns=acc_ckpt.last_committed_ts_ns + 1_000)
    cfg_reuse.bar_open_ts_ns = cfg_reuse.step_ts_ns
    cfg_reuse.bar_close_ts_ns = cfg_reuse.step_ts_ns + 1_000
    assert (
        bridge.step_multiagent(cfg_reuse, na_c, [b_buy], acc_ckpt)[0] == V15_MA_CLOCK_NON_MONOTONIC
    )
    assert step_multiagent_py(cfg_reuse, na_c, [b_buy], acc_ckpt)[0] == V15_MA_CLOCK_NON_MONOTONIC

    # 4. P1-B4-4: Interacting shared-market self-play match (opponent changes learner fills!)
    league = SelfPlayLeagueManager(seed=999)

    def _pol_learner(obs: CausalMaObservation) -> list[int]:
        return [5_000 * QTY_MICRO_SCALE]

    def _pol_cash(obs: CausalMaObservation) -> list[int]:
        return [0]

    def _pol_agg_buyer(obs: CausalMaObservation) -> list[int]:
        return [40_000 * QTY_MICRO_SCALE]

    league.register_agent("F5_L", "F5", _pol_learner, frozen=False)
    league.register_agent("F1_CASH", "F1", _pol_cash, frozen=True)
    league.register_agent("F2_AGG", "F2", _pol_agg_buyer, frozen=True)

    tape = []
    for t in range(10):
        ts = 1_700_000_000_000_000_000 + t * 60_000_000_000
        tape.append(
            (
                ts,
                ts,
                ts + 59_000_000_000,
                [_make_bar(100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 0, ts)],
            )
        )
    init_a = [MaAssetStatePy(asset_uid=7010, active_pop_mask=POP_MASK_ALL)]
    init_acc = _make_account(50_000_000)
    cfg0 = MaStepConfigPy(prng_jitter_ppb=0)

    r_vs_cash = league.run_causal_match(
        "F5_L",
        "F1_CASH",
        initial_assets=init_a,
        initial_account=init_acc,
        bar_tape=tape,
        base_config=cfg0,
        backend="verify_parity",
        bridge=bridge,
    )
    r_vs_agg = league.run_causal_match(
        "F5_L",
        "F2_AGG",
        initial_assets=init_a,
        initial_account=init_acc,
        bar_tape=tape,
        base_config=cfg0,
        backend="verify_parity",
        bridge=bridge,
    )
    assert r_vs_cash.evaluation_mode == "interacting_shared_market"
    assert r_vs_agg.learner_slippage_femto > r_vs_cash.learner_slippage_femto
    assert r_vs_agg.learner_traj_sha256 != r_vs_cash.learner_traj_sha256

    # Independent benchmark explicitly labeled separately
    r_ind = league.run_independent_tape_benchmark(
        "F5_L",
        "F2_AGG",
        initial_assets=init_a,
        initial_account=init_acc,
        bar_tape=tape,
        base_config=cfg0,
        backend="verify_parity",
        bridge=bridge,
    )
    assert r_ind.evaluation_mode == "independent_tape_benchmark"

    # Frozen policy mutation detection
    mutable_box = [1_000]

    def _pol_mut(obs: CausalMaObservation) -> list[int]:
        return [mutable_box[0] * QTY_MICRO_SCALE]

    league.register_agent("F3_MUT", "F3", _pol_mut, frozen=True)
    mutable_box[0] = 9_999
    with pytest.raises(RuntimeError, match="mutated after registration"):
        league.run_causal_match(
            "F5_L",
            "F3_MUT",
            initial_assets=init_a,
            initial_account=init_acc,
            bar_tape=tape,
            base_config=cfg0,
        )

    # P2-B4-3: Invalid JPC eps & league Elo/draw_tol rejected
    with pytest.raises(ValueError, match="eps"):
        compute_jpc_metric(np.zeros((2, 2)), eps=0.0)
    with pytest.raises(ValueError, match="draw_tol_return"):
        SelfPlayLeagueManager(draw_tol_return=-1e-6)
    with pytest.raises(ValueError, match="initial_elo"):
        SelfPlayLeagueManager(initial_elo=float("nan"))


def test_pass1b_p0_b4_3_and_p1_b4_5_6_7_8_9_dfl_kkt_exact_projection() -> None:
    """Exact Astra P0-B4-3, P1-B4-5/6/7/8/9, & P2-B4-5 DFL/KKT/CVaR witnesses."""
    # 1. P0-B4-3: [0, 1e20], mask=[True, False], box=0.20 -> [0, 0] (NOT [-0.20, 0]!)
    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.20, gross_cap=1.0, init_output_gate=1.0
    ).double()
    w3, nr3, br3, gr3 = dfl.project_weights(
        torch.tensor([[[0.0, 1e20]]], dtype=torch.float64),
        tradable_mask=torch.tensor([[[True, False]]]),
    )
    assert torch.allclose(w3, torch.zeros_like(w3), atol=1e-12)
    assert nr3 <= 1e-12 and br3 <= 1e-12 and gr3 <= 1e-12

    # Infeasible all-locked holdings raise InfeasiblePortfolioProjectionError explicitly
    with pytest.raises(InfeasiblePortfolioProjectionError):
        dfl.project_weights(
            torch.tensor([[[0.1, -0.1]]], dtype=torch.float64),
            prev_weights=torch.tensor([[0.15, 0.10]], dtype=torch.float64),
            tradable_mask=torch.tensor([[[False, False]]]),
        )

    # 2. P1-B4-6: Joint box + neutrality + gross-L1 Euclidean optimum on [0.8, 0.2, -0.8, -0.2]
    dfl6 = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=1.0, gross_cap=1.0, init_output_gate=1.0
    ).double()
    z6 = torch.tensor([[[0.8, 0.2, -0.8, -0.2]]], dtype=torch.float64)
    w6, nr6, br6, gr6 = dfl6.project_weights(z6)
    expected_w6 = torch.tensor([[[0.5, 0.0, -0.5, 0.0]]], dtype=torch.float64)
    assert torch.allclose(w6, expected_w6, atol=1e-12)
    assert abs(float(((w6 - z6) ** 2).sum().item()) - 0.26) <= 1e-12
    assert nr6 <= 1e-12 and br6 <= 1e-12 and gr6 <= 1e-12

    # 3. P1-B4-7: 2-step lock transition implicit derivative dw_1^(1)/dz_0^(0) == -0.5 + gradcheck
    z7 = torch.tensor([[[0.1, -0.1], [0.3, -0.3]]], dtype=torch.float64, requires_grad=True)
    tm7 = torch.tensor([[[True, True], [False, True]]])
    w7, *_ = dfl.project_weights(z7, tradable_mask=tm7)
    g7 = torch.autograd.grad(w7[0, 1, 1], z7)[0]
    assert abs(float(g7[0, 0, 0].item()) - (-0.5)) <= 1e-12
    assert torch.autograd.gradcheck(
        lambda x: dfl.project_weights(x, tradable_mask=tm7)[0][0, 1, 1],
        (z7,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # 4. P1-B4-8 + CE-B4-1: Exact quantile tie & 2^48 shift coherent translation grad == 1.0
    ell_tie = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)
    c_tie = _envelope_smooth_cvar(ell_tie, p_tail=0.5, tau=0.001)
    assert abs(float(torch.autograd.grad(c_tie, ell_tie)[0].item()) - 1.0) <= 1e-12
    assert torch.autograd.gradcheck(
        lambda x: _envelope_smooth_cvar(x, p_tail=0.5, tau=0.001),
        (ell_tie,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    # Exact CE-B4-1 counterexample: L = [2^48, 2^48 + 2, 2^48 + 4] AND [0, 0, 0, 2^48] outlier
    base_ce = torch.tensor([[0.0, 2.0, 4.0]], dtype=torch.float64, requires_grad=True)
    c_base_ce = _envelope_smooth_cvar(base_ce, p_tail=0.25, tau=0.01)
    g_base_ce = torch.autograd.grad(c_base_ce.sum(), base_ce)[0]
    for exp_shift in (40, 48, 52):
        sh_val = float(1 << exp_shift)
        shifted_ce = torch.tensor(
            [[sh_val, sh_val + 2.0, sh_val + 4.0]], dtype=torch.float64, requires_grad=True
        )
        c_sh_ce = _envelope_smooth_cvar(shifted_ce, p_tail=0.25, tau=0.01)
        g_sh_ce = torch.autograd.grad(c_sh_ce.sum(), shifted_ce)[0]
        assert abs(float(g_sh_ce.sum().item()) - 1.0) <= 1e-12
        assert torch.allclose(g_sh_ce, g_base_ce, atol=1e-12, rtol=1e-12)
        expected_val = sh_val + float(c_base_ce.item())
        assert abs(float(c_sh_ce.item()) - expected_val) <= math.ulp(sh_val) * 2.0 + 1e-12
    outlier_ce = torch.tensor(
        [[0.0, 0.0, 0.0, float(1 << 48)]], dtype=torch.float64, requires_grad=True
    )
    c_out_ce = _envelope_smooth_cvar(outlier_ce, p_tail=0.50, tau=0.01)
    g_out_ce = torch.autograd.grad(c_out_ce.sum(), outlier_ce)[0]
    assert abs(float(g_out_ce.sum().item()) - 1.0) <= 1e-12

    # 5. P1-B4-9: [0, 0.5, 0.5, 0.5], alpha=0.8, beta=3e-17 -> exact cap 0.3125 & sum == 1.0
    q9 = dual_cvar_regret_weights(
        torch.tensor([0.0, 0.5, 0.5, 0.5], dtype=torch.float64), alpha=0.8, beta=3e-17
    )
    assert abs(float(q9.sum().item()) - 1.0) <= 1e-12
    assert float(q9.max().item()) <= 0.3125 + 1e-15
    assert torch.allclose(
        q9, torch.tensor([0.0625, 0.3125, 0.3125, 0.3125], dtype=torch.float64), atol=1e-12
    )

    # 6. P1-B4-5: enabled=False -> 0.000e+00 loss & trades on nonzero baseline; Single-Zero W_out=0
    pw_nz = torch.tensor([[0.15, -0.15]], dtype=torch.float64)
    sc_nz = torch.tensor([[[0.6, -0.6], [0.4, -0.4]]], dtype=torch.float64, requires_grad=True)
    ret_nz = torch.tensor([[[0.02, -0.01], [0.01, -0.02]]], dtype=torch.float64)

    dfl_off = DifferentiableDFLPortfolioLayer(enabled=False).double()
    out_off = dfl_off(sc_nz, ret_nz, prev_weights=pw_nz)
    assert float(out_off.total_loss.item()) == 0.0
    assert float(out_off.trades.abs().max().item()) == 0.0
    assert torch.equal(out_off.weights[:, 0, :], pw_nz)
    assert torch.equal(out_off.weights[:, 1, :], pw_nz)

    dfl_sz = DifferentiableDFLPortfolioLayer(max_weight=0.30, gross_cap=1.0).double()
    assert float(dfl_sz.w_out_gate.item()) == 0.0
    out_sz = dfl_sz(sc_nz, ret_nz, prev_weights=pw_nz)
    assert torch.allclose(out_sz.weights[:, 0, :], pw_nz, atol=1e-15)
    assert float(out_sz.trades.abs().max().item()) == 0.0
    out_sz.total_loss.backward()
    assert dfl_sz.w_out_gate.grad is not None and abs(float(dfl_sz.w_out_gate.grad.item())) > 1e-6

    # 7. P2-B4-5 + NEW-P1-B4-5: Lagged OW term u_t^T I_pre(t) is 0 at t=0 & +0.00125 at t=1,
    # while total OW execution cost adds PSD midpoint 0.5*ow_lambda*u^2 (no round-trip arb!)
    dfl_lag = DifferentiableDFLPortfolioLayer(
        market_neutral=False,
        max_weight=1.0,
        gross_cap=2.0,
        ow_lambda=0.01,
        ow_decay=0.5,
        ow_self_impact_lambda=0.0,
        init_output_gate=1.0,
    ).double()
    sc_lag = torch.tensor([[[0.5], [1.0]]], dtype=torch.float64)
    ret_zero = torch.zeros((1, 2, 1), dtype=torch.float64)
    out_lag = dfl_lag(sc_lag, ret_zero, linear_cost_rate=0.0, impact_kappa=0.0)
    assert out_lag.ow_lagged_cost is not None
    assert abs(float(out_lag.ow_lagged_cost[0, 0].item())) <= 1e-15
    assert abs(float(out_lag.ow_lagged_cost[0, 1].item()) - 0.00125) <= 1e-15
    assert abs(float(out_lag.net_returns[0, 0].item()) - (-0.00125)) <= 1e-15
    assert abs(float(out_lag.net_returns[0, 1].item()) - (-0.0025)) <= 1e-15


def test_pass1b_p0_b4_4_5_6_7_and_p1_b4_12_13_ledger_rfc3161_ots_horizons_and_metadata(
    tmp_path: Path,
) -> None:
    """Exact Astra P0-B4-4/5/6/7, P1-B4-12/13, & P2-B4-1/2 cryptographic ledger witnesses."""
    secret = b"V15_PASS1B_LEDGER_KEY_32BYTES_OK"
    m_sha = hashlib.sha256(b"model_A").hexdigest()
    d_sha = hashlib.sha256(b"dataset_A").hexdigest()
    # Use Mode A date 2022-06-01 so even H_1Y (252 NYSE sessions -> June 2023) matures < 2024-01-01Z
    eday_2022 = _date_to_epoch_day(dt.date(2022, 6, 1))
    t_open = session_open_ts_ns(MarketId.US_EQ, eday_2022)
    t_close = session_close_ts_ns(MarketId.US_EQ, eday_2022)

    # 1. P2-B4-1: DER nonce encodes >63-bit values minimally without silent wrap; rejects < 0
    dig32 = hashlib.sha256(b"nonce_check").digest()
    assert build_rfc3161_timestamp_request_der(dig32, nonce=(1 << 63)) != (
        build_rfc3161_timestamp_request_der(dig32, nonce=0)
    )
    with pytest.raises(ValueError, match="non-negative"):
        build_rfc3161_timestamp_request_der(dig32, nonce=-1)

    # 2. P0-B4-4: Official OTS v1 proof + fail-closed Bitcoin Merkle root verification!
    ots_zero, _ = _build_ots_v1_commitment_bytes(b"\x00" * 32)
    p_zero = parse_ots_v1_proof(ots_zero)
    assert p_zero["file_digest_hex"] == "00" * 32
    assert p_zero["attestations"][0]["kind"] == "PENDING_OTS_ATTESTATION"
    ots_btc, mroot_hex = _build_ots_v1_commitment_bytes(dig32, bitcoin_block_height=850_000)
    # Without trusted header, height-only claim MUST NOT pass as verified!
    p_btc_unv = parse_ots_v1_proof(ots_btc)
    assert p_btc_unv["attestations"][0]["kind"] == "UNVERIFIED_BITCOIN_HEADER_CLAIM"
    assert p_btc_unv["attestations"][0]["merkle_root_verified"] is False
    # With real 80-byte Bitcoin header (bytes [36:68] == internal-byte-order Merkle root), passes!
    hdr_80 = b"\x01" * 36 + bytes.fromhex(mroot_hex) + b"\x02" * 12
    p_btc = parse_ots_v1_proof(ots_btc, trusted_bitcoin_headers={850_000: hdr_80})
    assert p_btc["attestations"][0]["kind"] == "BITCOIN_BLOCK_ATTESTED"
    assert p_btc["attestations"][0]["merkle_root_verified"] is True
    assert p_btc["attestations"][0]["block_height"] == 850_000

    # 3. P0-B4-4: Real RFC-5280 RSA-2048 X.509 TSA cert (id-kp-timeStamping EKU, valid 2020-2035)
    cert_der, _rsa_sign = _make_rsa_tsa_cert_der(tmp_path, prefix="tsa_pass1b")

    ledger = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    c1_rec = ledger.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=t_open - 60_000_000_000,
            market_open_ts_ns=t_open,
            market_close_ts_ns=t_close,
            horizon_predictions=_make_12_horizon_preds(0.005),
            weights={101: 0.25, 102: -0.25},
            p_abstain=0.10,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            var_loss_forecast=0.01,
            es_loss_forecast=0.02,
            wwz26_gamma=0.20,
        )
    )
    # P1-B4-12: No tickets supplied -> explicit non-executable audit-only record (NO 101/99 fake!)
    assert c1_rec.has_mt15_tickets is False
    assert c1_rec.has_executable_mt15_tickets is False

    env_pend = ledger.export_timestamp_envelope(0)
    nonce_c1 = int(env_pend["rfc3161_tsa"]["nonce"])
    tsr_ok = build_rfc3161_timestamp_response_der(
        digest_bytes=bytes.fromhex(c1_rec.chain_hash),
        nonce=nonce_c1,
        gen_time_ns=t_open - 10_000_000_000,
        accuracy_ns=2_000_000_000,
        tsa_cert_der=cert_der,
        signer_fn=_rsa_sign,
    )
    env_signed = ledger.export_timestamp_envelope(0, tsa_response_der=tsr_ok)
    ok_s, msg_s = verify_timestamp_envelope(
        env_signed,
        trusted_tsa_certs_der=[cert_der],
        require_external_tsa=True,
        authenticated_record=c1_rec,
    )
    assert ok_s and msg_s == "VERIFIED_EXTERNAL_TSA"

    # Negative RFC-3161/5816 checks: late genTime+accuracy, missing ESSCertIDv2
    tsr_late = build_rfc3161_timestamp_response_der(
        digest_bytes=bytes.fromhex(c1_rec.chain_hash),
        nonce=nonce_c1,
        gen_time_ns=t_open - 1_000_000_000,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_der,
        signer_fn=_rsa_sign,
    )
    assert (
        verify_rfc3161_timestamp_response(
            tsr_late,
            expected_digest=bytes.fromhex(c1_rec.chain_hash),
            expected_nonce=nonce_c1,
            market_open_ts_ns=t_open,
            trusted_tsa_certs_der=[cert_der],
        ).reason
        == "TSA_GENTIME_PLUS_ACCURACY_POST_OPEN"
    )
    tsr_no_ess = build_rfc3161_timestamp_response_der(
        digest_bytes=bytes.fromhex(c1_rec.chain_hash),
        nonce=nonce_c1,
        gen_time_ns=t_open - 10_000_000_000,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_der,
        signer_fn=_rsa_sign,
        include_ess_cert_id_v2=False,
    )
    assert (
        verify_rfc3161_timestamp_response(
            tsr_no_ess,
            expected_digest=bytes.fromhex(c1_rec.chain_hash),
            expected_nonce=nonce_c1,
            market_open_ts_ns=t_open,
            trusted_tsa_certs_der=[cert_der],
        ).reason
        == "RFC5816_ESS_CERT_ID_V2_MISSING"
    )

    # 4. P0-B4-5: Post-close risk forecast override (0.06, 0.07) rejected fail-closed!
    with pytest.raises(ValueError, match="POST_CLOSE_RISK_FORECAST_OVERRIDE_FORBIDDEN"):
        ledger.reveal_post_close(
            target_commit_chain_hash=c1_rec.chain_hash,
            reveal_ts_ns=t_close + 60_000_000_000,
            realized_horizon_returns={HorizonId.H_1D: -0.05},
            realized_portfolio_return=-0.05,
            var_loss_forecast=0.06,
            es_loss_forecast=0.07,
        )

    # 5. P0-B4-6: H_1Y at day-1 close rejected; H_1D at day-1 close succeeds AND allows later H_1Y!
    with pytest.raises(PrematureRevealError, match="PREMATURE_HORIZON_REVEAL_REJECTED"):
        ledger.reveal_post_close(
            target_commit_chain_hash=c1_rec.chain_hash,
            reveal_ts_ns=t_close + 60_000_000_000,
            realized_horizon_returns={HorizonId.H_1Y: 0.12},
            realized_portfolio_return=-0.05,
        )

    r_day1, p_day1 = ledger.reveal_post_close(
        target_commit_chain_hash=c1_rec.chain_hash,
        reveal_ts_ns=t_close + 60_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: -0.05},
        realized_portfolio_return=-0.05,
    )
    assert abs(p_day1.wwz26_e_value_step - 16.8) <= 1e-12  # Exact committed (0.01, 0.02, 0.20)!

    # P2-B4-2: Persist to JSONL, reload cleanly, and reveal H_1Y after restart (< 2024-01-01Z!)
    jp = tmp_path / "resumable_ledger.jsonl"
    ledger.write_jsonl(jp)
    reloaded = PreOpenCryptographicAuditLedger.load_jsonl(jp, hmac_secret_key=secret)
    r_yr1, p_yr1 = reloaded.reveal_post_close(
        target_commit_chain_hash=c1_rec.chain_hash,
        reveal_ts_ns=t_close + 380 * NS_PER_DAY,
        realized_horizon_returns={HorizonId.H_1Y: 0.12},
        realized_portfolio_return=-0.05,
    )
    assert p_yr1.apply_wwz26_update is False
    assert p_yr1.updated_wwz26_state == p_day1.updated_wwz26_state
    assert reloaded.verify_chain().ok is True

    # 6. P0-B4-7 & P1-B4-New8: Per-field tamper checks on detached copies (live handle immutable!)
    assert isinstance(reloaded.records, tuple)
    orig_c = reloaded.records[0]
    det_c = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    det_c._records = list(reloaded.records)
    det_c._records[0] = replace(orig_c, target_commit_chain_hash=orig_c.chain_hash)
    assert det_c.verify_chain().error_reason == "COMMIT_UNEXPECTED_TARGET_HASH"

    orig_r = reloaded.records[1]
    for field_name, bad_val in (
        ("model_sha256", hashlib.sha256(b"model_B").hexdigest()),
        ("dataset_manifest_sha256", hashlib.sha256(b"dataset_B").hexdigest()),
        ("market_open_ts_ns", orig_r.market_open_ts_ns + 1),
        ("market_close_ts_ns", orig_r.market_close_ts_ns + 1),
        ("p_abstain", 0.55),
        ("tsa_accuracy_ns", 999),
    ):
        det_r = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
        det_r._records = list(reloaded.records)
        det_r._records[1] = replace(orig_r, **{field_name: bad_val})
        bad_v = det_r.verify_chain()
        assert (
            not bad_v.ok
        ) and bad_v.error_reason == "REVEAL_METADATA_DIVERGES_FROM_SIGNED_PAYLOAD"

    # Forged directional_hit_rate inside re-signed reveal payload -> caught by verify_chain()!
    forged_hit_pay = replace(p_day1, directional_hit_rate=1.0)
    fh_bytes = _encode_reveal_payload_tlv(forged_hit_pay)
    fh_sha = hashlib.sha256(fh_bytes).hexdigest()
    fh_hmac = reloaded._compute_record_hmac(orig_r.prev_chain_hash, fh_bytes)
    fh_ch = reloaded._compute_chain_hash(orig_r.seq_no, orig_r.prev_chain_hash, fh_sha, fh_hmac)
    det_fh = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    det_fh._records = list(reloaded.records)
    det_fh._records[1] = replace(
        orig_r,
        payload_bytes=fh_bytes,
        payload_sha256=fh_sha,
        hmac_signature_hex=fh_hmac,
        chain_hash=fh_ch,
    )
    assert det_fh.verify_chain().error_reason == "REVEAL_HIT_RATE_INCONSISTENT"

    # 7. P1-B4-13 + NEW-P1-B4-2 + NEW-P2-B4-2: Real 64-byte OpenSSL Ed25519 signature + wrong-key &
    #    changed-message negatives + ABSTAIN_NO_EDGE vs ALLOW_EXECUTE separation!
    ed_sign, ed_verify = _make_ed25519_keypair(tmp_path, prefix="ed_primary")
    _, ed_wrong_verify = _make_ed25519_keypair(tmp_path, prefix="ed_wrong")

    day_ed = (dt.date(2023, 11, 15) - dt.date(1970, 1, 1)).days
    ed_open = session_open_ts_ns(MarketId.US_EQ, day_ed)
    ed_close = session_close_ts_ns(MarketId.US_EQ, day_ed)
    ed_abstain_tkt = replace(
        build_golden_v1_ticket(),
        decision_ts_ns=ed_open - 60_000_000_000,
        expires_at_ts_ns=ed_open + 60_000_000_000,
        sig_alg_id=SigAlgId.ED25519,
    )
    ed_exec_tkt = replace(
        ed_abstain_tkt,
        verdict=PermissibilityVerdict.ALLOW_EXECUTE,
        indifference_bounds=replace(ed_abstain_tkt.indifference_bounds, side=1, q_max=100.0),
    )
    ed_neg_ledger = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    with pytest.raises(ValueError, match="ED25519"):
        ed_neg_ledger.commit_pre_open(
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=ed_abstain_tkt.decision_ts_ns,
                market_open_ts_ns=ed_open,
                market_close_ts_ns=ed_close,
                horizon_predictions=_make_12_horizon_preds(),
                weights={101: 0.1},
                p_abstain=0.1,
                wwz26_state=WWZ26AuditState(),
                model_sha256=m_sha,
                dataset_manifest_sha256=d_sha,
                mt15_tickets=(ed_abstain_tkt,),
            )
        )

    ed_ring = {ed_abstain_tkt.key_id: ed_verify}
    ed_ledger = PreOpenCryptographicAuditLedger(
        hmac_secret_key=secret, mt15_verifier_key_ring=ed_ring
    )
    ed_abstain_sig = ed_sign(MT15_SIG_DOMAIN_PREFIX + encode_mt15_ticket(ed_abstain_tkt))
    assert len(ed_abstain_sig) == 64
    ed_rec = ed_ledger.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=ed_abstain_tkt.decision_ts_ns,
            market_open_ts_ns=ed_open,
            market_close_ts_ns=ed_close,
            horizon_predictions=_make_12_horizon_preds(),
            weights={101: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            mt15_tickets=(ed_abstain_tkt,),
            mt15_ticket_signatures=(ed_abstain_sig,),
            live_primary_quote_seq_by_asset={
                ed_abstain_tkt.asset_uid: ed_abstain_tkt.quote_seq_primary
            },
        )
    )
    # NEW-P1-B4-2: Golden ticket has verdict=ABSTAIN_NO_EDGE, q_max=0 -> present, NOT executable!
    assert ed_rec.has_mt15_tickets is True
    assert ed_rec.has_executable_mt15_tickets is False
    assert ed_ledger.verify_chain().ok is True

    # Executable ALLOW_EXECUTE ticket with real 64B Ed25519 signature + live quote seq -> True!
    ed_exec_sig = ed_sign(MT15_SIG_DOMAIN_PREFIX + encode_mt15_ticket(ed_exec_tkt))
    assert len(ed_exec_sig) == 64
    ed_exec_ledger = PreOpenCryptographicAuditLedger(
        hmac_secret_key=secret, mt15_verifier_key_ring=ed_ring
    )
    exec_rec = ed_exec_ledger.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=ed_exec_tkt.decision_ts_ns,
            market_open_ts_ns=ed_open,
            market_close_ts_ns=ed_close,
            horizon_predictions=_make_12_horizon_preds(),
            weights={101: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            mt15_tickets=(ed_exec_tkt,),
            mt15_ticket_signatures=(ed_exec_sig,),
            live_primary_quote_seq_by_asset={ed_exec_tkt.asset_uid: ed_exec_tkt.quote_seq_primary},
            live_hedge_quote_seq_by_asset=(
                {ed_exec_tkt.asset_uid: ed_exec_tkt.quote_seq_hedge_opt}
                if ed_exec_tkt.quote_seq_hedge_opt is not None
                else None
            ),
        )
    )
    assert exec_rec.has_mt15_tickets is True
    assert exec_rec.has_executable_mt15_tickets is True
    assert ed_exec_ledger.verify_chain().ok is True

    # NEW-P2-B4-2 negatives: wrong Ed25519 public key AND changed ticket message MUST fail closed!
    wrong_key_ledger = PreOpenCryptographicAuditLedger(
        hmac_secret_key=secret, mt15_verifier_key_ring={ed_exec_tkt.key_id: ed_wrong_verify}
    )
    with pytest.raises(ValueError, match="ED25519"):
        wrong_key_ledger.commit_pre_open(
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=ed_exec_tkt.decision_ts_ns,
                market_open_ts_ns=ed_open,
                market_close_ts_ns=ed_close,
                horizon_predictions=_make_12_horizon_preds(),
                weights={101: 0.1},
                p_abstain=0.1,
                wwz26_state=WWZ26AuditState(),
                model_sha256=m_sha,
                dataset_manifest_sha256=d_sha,
                mt15_tickets=(ed_exec_tkt,),
                mt15_ticket_signatures=(ed_exec_sig,),
            )
        )
    changed_tkt = replace(
        ed_exec_tkt,
        indifference_bounds=replace(ed_exec_tkt.indifference_bounds, q_max=101.0),
    )
    changed_tkt_ledger = PreOpenCryptographicAuditLedger(
        hmac_secret_key=secret, mt15_verifier_key_ring=ed_ring
    )
    with pytest.raises(ValueError, match="ED25519"):
        changed_tkt_ledger.commit_pre_open(
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=changed_tkt.decision_ts_ns + 1,
                market_open_ts_ns=ed_open,
                market_close_ts_ns=ed_close,
                horizon_predictions=_make_12_horizon_preds(),
                weights={101: 0.1},
                p_abstain=0.1,
                wwz26_state=WWZ26AuditState(),
                model_sha256=m_sha,
                dataset_manifest_sha256=d_sha,
                mt15_tickets=(changed_tkt,),
                mt15_ticket_signatures=(ed_exec_sig,),
            )
        )


def test_pass1b_p0_b4_8_and_p1_b4_14_15_17_ood_feasible_ltt_scaled_wwz_and_session_embargo() -> (
    None
):
    """Exact Astra P0-B4-8 (e=20.75), P1-B4-14 (session embargo), P1-B4-15 (latch), & P1-B4-17."""
    # 1. P0-B4-8: Scale-consistent guarded (loss, VaR, ES) gives exact e = 20.75 at exp = 0.1!
    e_scaled = wwz26_e_value(0.1 * 0.05, 0.1 * 0.01, 0.1 * 0.02, p_tail=0.05, gamma=0.25)
    assert abs(e_scaled - 20.75) <= 1e-12

    m_sha = hashlib.sha256(b"ood_feasible_model_v15").hexdigest()
    auditor = CrossMarketOODDegradationAudit(
        ltt_alpha=0.15,
        ltt_delta=0.10,
        ltt_block_size=4,
        ltt_embargo_gap=2,
        max_horizon_sessions=1,
        wwz_p_tail=0.05,
        wwz_delta=0.05,
        wwz_gamma=0.25,
        wwz_half_scale=2.0,
        independence_assumption_attestation="EXCHANGE_BLOCK_EMBARGO_GTE_HORIZON_ATTESTED_V15",
    )

    # 2. P1-B4-14: 30 intraday rows in SAME valid CN_A weekday session fail 2-session embargo;
    #    uint64 wrap also fails closed!
    base_ts = session_open_ts_ns(MarketId.CN_A, _date_to_epoch_day(dt.date(2023, 6, 5)))
    s_same = np.array([base_ts + k * 60_000_000_000 for k in range(30)], dtype=np.int64)
    m_same = s_same + 30_000_000_000
    sess_same = np.zeros(30, dtype=np.int64)
    with pytest.raises(ValueError, match="Insufficient post-calibration exchange sessions"):
        auditor.evaluate_transfer(
            model_sha256=m_sha,
            source_market=MarketId.US_EQ,
            target_market=MarketId.CN_A,
            confidence_scores=np.full(30, 0.9),
            realized_returns=np.zeros(30),
            var_loss_forecasts=np.full(30, 0.01),
            es_loss_forecasts=np.full(30, 0.02),
            start_ts_ns=s_same,
            matured_ts_ns=m_same,
            n_cal_steps=20,
            session_ids=sess_same,
        )
    with pytest.raises(ValueError, match="out of valid signed int64"):
        auditor.evaluate_transfer(
            model_sha256=m_sha,
            source_market=MarketId.US_EQ,
            target_market=MarketId.CN_A,
            confidence_scores=np.full(10, 0.9),
            realized_returns=np.zeros(10),
            var_loss_forecasts=np.full(10, 0.01),
            es_loss_forecasts=np.full(10, 0.02),
            start_ts_ns=np.full(10, (1 << 64) - 1, dtype=np.uint64),
            matured_ts_ns=np.full(10, base_ts + 1000, dtype=np.int64),
            n_cal_steps=5,
        )

    # 3. P1-B4-15 + P1-B4-17: 780-session feasible LTT (130 blocks) -> active exposure -> WWZ latch
    rng = np.random.default_rng(202699)
    n_cal = 780
    emb = 2
    n_eval = 90
    n_tot = n_cal + emb + n_eval
    start_ts = np.array([base_ts + t * NS_PER_DAY for t in range(n_tot)], dtype=np.int64)
    matured_ts = start_ts + (NS_PER_DAY // 2)
    conf = np.where(rng.random(n_tot) > 0.25, 0.90, 0.20)
    rets = np.zeros(n_tot, dtype=np.float64)
    for t in range(n_cal + emb):
        # High-confidence calibration rows have ~0% VaR violation -> feasible LTT!
        rets[t] = rng.normal(0.002, 0.002) if conf[t] >= 0.80 else rng.normal(-0.02, 0.02)
    # Eval phase:
    # - steps 0..4: calm transfer with high confidence -> positive initial guarded exposure!
    # - steps 5..6: two OOD shocks (-0.05 vs VaR=0.01, ES=0.02 -> e=20.75 each; wealth >= 20 LATCH)
    # - steps 7..26: 20 benign positive returns verifying permanent WWZ26 latch (stays 0.0!)
    # - steps 27..89: prolonged OOD crash where unguarded blows up while guarded stays at 0.0!
    ev0 = n_cal + emb
    for k in range(n_eval):
        conf[ev0 + k] = 0.92
        if k < 5:
            rets[ev0 + k] = 0.002
        elif k in (5, 6):
            rets[ev0 + k] = -0.05  # Exact e = 20.75 trigger!
        elif k < 27:
            rets[ev0 + k] = 0.005  # Benign returns testing permanent WWZ latch (P1-B4-15)!
        else:
            rets[ev0 + k] = -0.045  # Prolonged tail crash

    var_f = np.full(n_tot, 0.01, dtype=np.float64)
    es_f = np.full(n_tot, 0.02, dtype=np.float64)
    rep = auditor.evaluate_transfer(
        model_sha256=m_sha,
        source_market=MarketId.US_EQ,
        target_market=MarketId.CRYPTO_24X7,
        confidence_scores=conf,
        realized_returns=rets,
        var_loss_forecasts=var_f,
        es_loss_forecasts=es_f,
        start_ts_ns=start_ts,
        matured_ts_ns=matured_ts,
        n_cal_steps=n_cal,
        candidate_thresholds=np.array([0.50, 0.80]),
    )
    assert rep.ltt_result.feasible is True
    assert float(np.mean(rep.guarded_exposure_trajectory[:5])) > 0.50
    assert rep.online_wwz_latched_rejection_step == 7
    # P1-B4-15: After latching at step 7, exposure MUST stay 0.0 through benign steps 7..26 & beyond
    assert bool(
        np.all(rep.guarded_exposure_trajectory[rep.online_wwz_latched_rejection_step :] == 0.0)
    )
    assert rep.guarded_cvar_95 < rep.unguarded_cvar_95 * 0.50
    assert rep.guarded_max_drawdown < rep.unguarded_max_drawdown * 0.25
    assert rep.graceful_degradation_passed is True


# ===========================================================================
# GROUP G: Permanent Bug-to-Property & Implicit-Invariant Hypothesis Suite (#1694)
# ===========================================================================
@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    streak_init=st.sampled_from([0, 1, 50, 999_999, 1_000_000, (1 << 32) - 2, (1 << 32) - 1]),
    order_qty=st.integers(min_value=-20_000, max_value=20_000),
    open_px_usd=st.integers(min_value=10, max_value=500),
    close_mult_bp=st.integers(min_value=5_000, max_value=20_000),
    step_idx=st.integers(min_value=0, max_value=10_000),
    bad_flag=st.integers(min_value=2, max_value=255),
    wrong_step_delta=st.sampled_from([-1, 1, 7]),
)
def test_prop_pass1b_native_ma_causality_streak_step_and_rollback(
    streak_init: int,
    order_qty: int,
    open_px_usd: int,
    close_mult_bp: int,
    step_idx: int,
    bad_flag: int,
    wrong_step_delta: int,
) -> None:
    """Bug-to-property (#1694): P0-B4-2, P1-B4-1/2/3/16 native <-> Python invariants."""
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=False)
    ts = 1_700_000_000_000_000_000 + step_idx * 60_000_000_000
    cfg = MaStepConfigPy(
        episode_id=77,
        step_idx=step_idx,
        step_ts_ns=ts,
        bar_open_ts_ns=ts,
        bar_close_ts_ns=ts + 59_000_000_000,
    )
    asset = MaAssetStatePy(
        asset_uid=8801,
        same_dir_streak=streak_init,
        last_agent_order_micro=QTY_MICRO_SCALE,
        active_pop_mask=POP_MASK_ALL,
    )
    open_px = open_px_usd * PRICE_TICK_SCALE
    close_a = open_px
    close_b = max(PRICE_TICK_SCALE, (open_px * close_mult_bp) // 10_000)
    bar_a = _make_bar(open_px, close_a, order_qty * QTY_MICRO_SCALE, ts)
    bar_b = _make_bar(open_px, close_b, order_qty * QTY_MICRO_SCALE, ts)
    acc = _make_account(50_000_000)
    acc.next_step_idx = step_idx

    # 1. Exact 0-bit close_px causal invariance + streak saturation <= 1_000_000 + 0-bit C++<->Py
    st_ca, na_ca, nacc_ca, out_ca, dig_ca = bridge.step_multiagent(cfg, [asset], [bar_a], acc)
    st_cb, na_cb, _, out_cb, _ = bridge.step_multiagent(cfg, [asset], [bar_b], acc)
    st_pa, na_pa, nacc_pa, out_pa = step_multiagent_py(cfg, [asset], [bar_a], acc)
    assert st_ca == st_cb == st_pa == V15_MA_OK
    assert out_ca[0].exec_px_i64 == out_cb[0].exec_px_i64
    assert out_ca[0].exec_qty_micro == out_cb[0].exec_qty_micro
    assert 0 <= na_ca[0].same_dir_streak <= 1_000_000
    assert dig_ca == sha256_ma_state_digest_py(na_pa, nacc_pa, out_pa)
    assert nacc_ca.next_step_idx == step_idx + 1

    # 2. P1-B4-2: Invalid has_committed_ts > 1 fails closed identically in C++ and Python
    acc_bad = acc.clone()
    acc_bad.has_committed_ts = bad_flag
    assert bridge.step_multiagent(cfg, [asset], [bar_a], acc_bad)[0] == V15_MA_INVALID_ARGUMENT
    assert step_multiagent_py(cfg, [asset], [bar_a], acc_bad)[0] == V15_MA_INVALID_ARGUMENT

    # 3. P1-B4-3: Step counter mismatch fails closed identically in C++ and Python
    wrong_step = step_idx + wrong_step_delta
    if wrong_step >= 0:
        cfg_bad_step = MaStepConfigPy(
            episode_id=77,
            step_idx=wrong_step,
            step_ts_ns=ts,
            bar_open_ts_ns=ts,
            bar_close_ts_ns=ts + 59_000_000_000,
        )
        assert (
            bridge.step_multiagent(cfg_bad_step, [asset], [bar_a], acc)[0]
            == V15_MA_CLOCK_NON_MONOTONIC
        )
        assert step_multiagent_py(cfg_bad_step, [asset], [bar_a], acc)[0] == (
            V15_MA_CLOCK_NON_MONOTONIC
        )

    # 4. P0-B4-2: Future bar/tape clocks are ALWAYS masked to None in causal observation
    env = MultiAgentMarketEnv([asset], acc, backend="python")
    future_bar = _make_bar(open_px, close_b, 0, ts + 1, tape_ofi_micro=123_456)
    obs = env.build_causal_observation(
        [future_bar],
        step_ts_ns=ts,
        bar_open_ts_ns=ts + 1,
    )
    assert obs.open_px_i64[0] is None
    assert obs.tape_ofi_micro[0] is None


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    n=st.integers(min_value=2, max_value=5),
    market_neutral=st.booleans(),
    max_weight=st.floats(min_value=0.15, max_value=1.0, allow_nan=False, allow_infinity=False),
    gross_cap=st.floats(min_value=0.30, max_value=2.0, allow_nan=False, allow_infinity=False),
    z_scale=st.floats(min_value=1e-2, max_value=1e3, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
    alpha=st.floats(min_value=0.15, max_value=1.0, allow_nan=False, allow_infinity=False),
    beta=st.sampled_from([1e-16, 1e-6, 0.05, 0.5, 5.0]),
    shift=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass1b_dfl_kkt_projection_optimality_and_cvar_axioms(
    n: int,
    market_neutral: bool,
    max_weight: float,
    gross_cap: float,
    z_scale: float,
    seed: int,
    alpha: float,
    beta: float,
    shift: float,
) -> None:
    """Bug-to-property (#1694): P0-B4-3, P1-B4-5..9, P2-B4-5 KKT/CVaR/OW universal invariants."""
    rng = np.random.default_rng(seed)
    z_np = rng.normal(0.0, z_scale, size=(n,))
    # Lock up to n-2 coordinates (or 0 for n==2) with extreme locked z=1e18 (P0-B4-3)
    t_mask_np = np.ones(n, dtype=bool)
    prev_np = np.zeros(n, dtype=np.float64)
    if n >= 3:
        lock_i = int(rng.integers(0, n))
        t_mask_np[lock_i] = False
        z_np[lock_i] = 1e18
        # Pick a feasible locked holding well within residual budget
        lim_lock = min(max_weight * 0.4, gross_cap * 0.25)
        prev_np[lock_i] = float(rng.uniform(-lim_lock if market_neutral else 0.0, lim_lock))

    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=market_neutral,
        max_weight=max_weight,
        gross_cap=gross_cap,
        init_output_gate=1.0,
        ow_lambda=0.01,
        ow_decay=0.5,
        ow_self_impact_lambda=0.0,
    ).double()
    z_t = torch.tensor(z_np, dtype=torch.float64).view(1, 1, n)
    pw_t = torch.tensor(prev_np, dtype=torch.float64).view(1, n)
    tm_t = torch.tensor(t_mask_np, dtype=torch.bool).view(1, 1, n)

    w_t, nr, br, gr = dfl.project_weights(z_t, prev_weights=pw_t, tradable_mask=tm_t)
    w_np = w_t.detach().numpy().reshape(n)
    free = t_mask_np
    locked = ~t_mask_np

    # 1. Joint primal feasibility + exact locked preservation
    assert nr <= 1e-9 and br <= 1e-9 and gr <= 1e-9
    if np.any(locked):
        assert np.allclose(w_np[locked], prev_np[locked], atol=1e-12)
    if market_neutral:
        assert abs(float(np.sum(w_np))) <= 1e-9
    assert float(np.sum(np.abs(w_np))) <= gross_cap + 1e-9
    lo_b = -max_weight if market_neutral else 0.0
    assert float(np.min(w_np[free])) >= lo_b - 1e-9
    assert float(np.max(w_np[free])) <= max_weight + 1e-9

    # 2. Variational inequality optimality <w - z, v - w> >= 0 against a feasible test point v
    v_np = prev_np.copy()
    free_idx = np.nonzero(free)[0]
    if market_neutral:
        rem = -float(np.sum(prev_np[locked]))
        v_np[free_idx] = rem / float(free_idx.size)
    else:
        v_np[free_idx] = 0.0
    if (
        float(np.sum(np.abs(v_np))) <= gross_cap + 1e-12
        and float(np.min(v_np[free_idx])) >= lo_b - 1e-12
        and float(np.max(v_np[free_idx])) <= max_weight + 1e-12
    ):
        vi = float(np.dot(w_np[free_idx] - z_np[free_idx], v_np[free_idx] - w_np[free_idx]))
        assert vi >= -1e-5 * (float(np.linalg.norm(z_np[free_idx])) + 1.0)

    # 3. P1-B4-9: dual_cvar_regret_weights log-space simplex + monotonicity + shift invariance
    b_len = n + 1
    losses_np = rng.normal(0.0, 2.0, size=(b_len,))
    if seed % 3 == 0:
        # Stress exact ties
        losses_np[1:] = losses_np[0]
    ell = torch.tensor(losses_np, dtype=torch.float64)
    q = dual_cvar_regret_weights(ell, alpha=alpha, beta=beta)
    q_shift = dual_cvar_regret_weights(ell + shift, alpha=alpha, beta=beta)
    assert bool(torch.isfinite(q).all())
    assert abs(float(q.sum().item()) - 1.0) <= 1e-11
    assert float(q.min().item()) >= -1e-15
    assert float(q.max().item()) <= (1.0 / (alpha * b_len)) + 1e-11
    assert torch.allclose(q, q_shift, atol=1e-10, rtol=1e-9)

    # 4. P1-B4-8 + CE-B4-1: _envelope_smooth_cvar cash-translation invariance up to +-2^48 shifts!
    ell_g = ell.view(1, b_len).clone().requires_grad_(True)
    c_base = _envelope_smooth_cvar(ell_g, p_tail=0.25, tau=1e-2)
    c_sh = _envelope_smooth_cvar(ell_g + shift, p_tail=0.25, tau=1e-2)
    assert abs(float((c_sh - c_base).item()) - shift) <= 1e-9
    assert float(c_base.item()) >= float(ell_g.mean().item()) - 1e-9
    g_c = torch.autograd.grad(c_base.sum(), ell_g)[0]
    assert bool(torch.isfinite(g_c).all())
    assert float(g_c.min().item()) >= -1e-12
    assert abs(float(g_c.sum().item()) - 1.0) <= 1e-12
    # Extreme shift 2^48 coherent translation property
    huge_shift = float(1 << 48) * (1.0 if (seed % 2 == 0) else -1.0)
    ell_huge = (ell.detach().round() + huge_shift).view(1, b_len).requires_grad_(True)
    c_huge = _envelope_smooth_cvar(ell_huge, p_tail=0.25, tau=1e-2)
    g_huge = torch.autograd.grad(c_huge.sum(), ell_huge)[0]
    assert bool(torch.isfinite(g_huge).all())
    assert abs(float(g_huge.sum().item()) - 1.0) <= 1e-12

    # 5. P1-B4-5 + P2-B4-5: enabled=False zero loss & lagged OW step-0 zero cost
    dfl_off = DifferentiableDFLPortfolioLayer(enabled=False).double()
    out_off = dfl_off(z_t, torch.zeros_like(z_t), prev_weights=pw_t)
    assert float(out_off.total_loss.item()) == 0.0
    assert float(out_off.trades.abs().max().item()) == 0.0
    out_ow = dfl(
        z_t,
        torch.zeros_like(z_t),
        prev_weights=pw_t,
        tradable_mask=tm_t,
        linear_cost_rate=0.0,
        impact_kappa=0.0,
    )
    assert out_ow.ow_lagged_cost is not None
    assert abs(float(out_ow.ow_lagged_cost[0, 0].item())) <= 1e-14
    assert float(out_ow.net_returns[0, 0].item()) <= 1e-14


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    aum=st.floats(min_value=1e4, max_value=1e10, allow_nan=False, allow_infinity=False),
    alpha_bps=st.floats(min_value=15.0, max_value=150.0, allow_nan=False, allow_infinity=False),
    fee_bps=st.floats(min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    zero_impact_tie=st.booleans(),
    n_assets=st.integers(min_value=2, max_value=4),
    perm_seed=st.integers(min_value=0, max_value=1_000),
)
def test_prop_pass1b_capacity_waterfilling_budget_symmetry_and_causality(
    aum: float,
    alpha_bps: float,
    fee_bps: float,
    zero_impact_tie: bool,
    n_assets: int,
    perm_seed: int,
) -> None:
    """Bug-to-property (#1694): P0-B4-1, P1-B4-10/11 budget conservation, tie symmetry & clocks."""
    dec_ts = 1_700_000_000_000_000_000
    cands: list[CapacityCandidateAsset] = []
    for i in range(n_assets):
        a_long = (alpha_bps if zero_impact_tie else (alpha_bps + i * 5.0)) * 1e-4
        cands.append(
            CapacityCandidateAsset(
                asset_uid=500 + i,
                symbol=f"CAP_{i}",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=dec_ts,
                adv_avail_ts_ns=dec_ts,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=dec_ts,
                p_mid_primary=50.0,
                r_hat_cons_long=a_long,
                r_hat_cons_short=-0.001,
                adv_21d_nominal=1e12 if zero_impact_tie else (2e7 * (i + 1)),
                sigma_daily=0.02,
                c_entry_spread=0.0,
                c_exit_spread=0.0,
                c_fixed_fee=fee_bps * 1e-4,
                y_impact=0.0 if zero_impact_tie else 0.55,
                eta_quad=0.0 if zero_impact_tie else 0.08,
                phi_max=0.10,
            )
        )

    router = CapacityAwareLiquidityRouter(max_single_weight=1.0)
    res1 = router.route_capital(cands, aum)
    # 1. Hard budget conservation ALWAYS (including zero-impact equal-marginal-alpha ties!)
    assert res1.total_routed_notional_base <= aum * (1.0 + 1e-11)
    assert res1.utilization_ratio <= 1.0 + 1e-11

    # 2. Equal-tie symmetry & exact permutation invariance
    if zero_impact_tie and res1.n_routed_assets == n_assets:
        qs = [a.routed_notional_base for a in res1.assessments]
        assert max(qs) - min(qs) <= 1e-7 * aum + 1e-6

    rng = np.random.default_rng(perm_seed)
    perm = list(rng.permutation(n_assets))
    res2 = router.route_capital([cands[j] for j in perm], aum)
    assert abs(res1.total_routed_notional_base - res2.total_routed_notional_base) <= 1e-6 * aum + 1
    by_uid1 = {a.asset_uid: a.routed_notional_base for a in res1.assessments}
    by_uid2 = {a.asset_uid: a.routed_notional_base for a in res2.assessments}
    for uid in by_uid1:
        assert abs(by_uid1[uid] - by_uid2[uid]) <= 1e-6 * aum + 1e-6

    # 3. P1-B4-10/11: Future ADV clock raises CAUSALITY_VIOLATION; omitted clock -> 0.0; dup raises
    with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
        replace(cands[0], adv_avail_ts_ns=dec_ts + 1)
    missing_c = replace(cands[0], adv_avail_ts_ns=None)
    res_miss = router.route_capital([missing_c], aum)
    assert res_miss.assessments[0].routed_notional_base == 0.0
    assert res_miss.assessments[0].size_indeterminate is True
    with pytest.raises(ValueError, match="DUPLICATE_ASSET_UID"):
        router.route_capital([cands[0], cands[0]], aum)


@settings(max_examples=35, derandomize=True, deadline=None, database=None)
@given(
    nonce=st.integers(min_value=0, max_value=(1 << 256) - 1),
    neg_nonce=st.integers(min_value=-(1 << 128), max_value=-1),
    pre_margin_ns=st.integers(min_value=1, max_value=3_600_000_000_000),
    tsa_acc_ns=st.integers(min_value=0, max_value=60_000_000_000),
    exp_scale=st.floats(min_value=1e-5, max_value=1.0, allow_nan=False, allow_infinity=False),
    loss=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    var_l=st.floats(min_value=0.002, max_value=0.05, allow_nan=False, allow_infinity=False),
    es_margin=st.floats(min_value=0.002, max_value=0.05, allow_nan=False, allow_infinity=False),
    p_tail=st.floats(min_value=0.01, max_value=0.20, allow_nan=False, allow_infinity=False),
    gamma=st.floats(min_value=0.05, max_value=0.90, allow_nan=False, allow_infinity=False),
    tamper_idx=st.integers(min_value=0, max_value=500),
    bad_u64=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
)
def test_prop_pass1b_ledger_der_nonce_tamper_and_ood_wwz_scale_invariance(
    nonce: int,
    neg_nonce: int,
    pre_margin_ns: int,
    tsa_acc_ns: int,
    exp_scale: float,
    loss: float,
    var_l: float,
    es_margin: float,
    p_tail: float,
    gamma: float,
    tamper_idx: int,
    bad_u64: int,
) -> None:
    """Bug-to-property (#1694): P0-B4-4..8, P1-B4-14, P2-B4-1 DER, pre-open, tamper & WWZ scale."""
    # 1. P2-B4-1: Arbitrary non-negative 256-bit DER nonce round-trips bit-exact; negative rejects
    digest = hashlib.sha256(str(nonce).encode("ascii")).digest()
    req_der = build_rfc3161_timestamp_request_der(digest, nonce=nonce)
    tag, _, body, end = _der_parse_one(req_der, 0)
    assert tag == 0x30 and end == len(req_der)
    elems = _der_parse_children(body)
    assert _der_decode_uint(elems[2][2]) == nonce
    with pytest.raises(ValueError, match="non-negative"):
        build_rfc3161_timestamp_request_der(digest, nonce=neg_nonce)

    # 2. P0-B4-8: Exact scale invariance of exposure-scaled WWZ26 e-value across all exp in (0, 1]
    es_l = var_l + es_margin
    e_raw = wwz26_e_value(loss, var_l, es_l, p_tail=p_tail, gamma=gamma)
    e_scaled = wwz26_e_value(
        exp_scale * loss,
        exp_scale * var_l,
        exp_scale * es_l,
        p_tail=p_tail,
        gamma=gamma,
    )
    assert abs(e_scaled - e_raw) <= 1e-9 * (1.0 + abs(e_raw))

    # 3. Pre-open TSA accuracy boundary + 1-byte payload tamper soundness (P0-B4-7)
    secret = b"V15_PROP_LEDGER_KEY_32BYTES_OK!!"
    day_15 = (dt.date(2023, 11, 15) - dt.date(1970, 1, 1)).days
    t_open = session_open_ts_ns(MarketId.US_EQ, day_15)
    t_close = session_close_ts_ns(MarketId.US_EQ, day_15)
    m_sha = hashlib.sha256(b"prop_m").hexdigest()
    d_sha = hashlib.sha256(b"prop_d").hexdigest()
    commit_ts = t_open - pre_margin_ns
    if commit_ts + tsa_acc_ns >= t_open:
        with pytest.raises(PostOpenCommitError):
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=commit_ts,
                market_open_ts_ns=t_open,
                market_close_ts_ns=t_close,
                horizon_predictions=_make_12_horizon_preds(),
                weights={101: 0.1},
                p_abstain=0.1,
                wwz26_state=WWZ26AuditState(),
                model_sha256=m_sha,
                dataset_manifest_sha256=d_sha,
                tsa_accuracy_ns=tsa_acc_ns,
            )
    else:
        ledger = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
        rec = ledger.commit_pre_open(
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=commit_ts,
                market_open_ts_ns=t_open,
                market_close_ts_ns=t_close,
                horizon_predictions=_make_12_horizon_preds(),
                weights={101: 0.1},
                p_abstain=0.1,
                wwz26_state=WWZ26AuditState(),
                model_sha256=m_sha,
                dataset_manifest_sha256=d_sha,
                tsa_accuracy_ns=tsa_acc_ns,
            )
        )
        assert ledger.verify_chain().ok is True
        buf = bytearray(rec.payload_bytes)
        buf[tamper_idx % len(buf)] ^= 0x01
        det = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
        det._records = [replace(rec, payload_bytes=bytes(buf))]
        assert det.verify_chain().ok is False

    # 4. P1-B4-14: Unsigned uint64 >= 2^63 timestamp ALWAYS rejected before int64 narrowing
    auditor = CrossMarketOODDegradationAudit(ltt_block_size=4, ltt_embargo_gap=1)
    with pytest.raises(ValueError, match="out of valid signed int64"):
        auditor.evaluate_transfer(
            model_sha256=m_sha,
            source_market=MarketId.US_EQ,
            target_market=MarketId.CN_A,
            confidence_scores=np.full(6, 0.9),
            realized_returns=np.zeros(6),
            var_loss_forecasts=np.full(6, 0.01),
            es_loss_forecasts=np.full(6, 0.02),
            start_ts_ns=np.full(6, bad_u64, dtype=np.uint64),
            matured_ts_ns=np.full(6, 1_600_000_000_000_000_000, dtype=np.int64),
            n_cal_steps=3,
        )


# ===========================================================================
# GROUP H: Pass 2B Exact Astra Witnesses + Wave-3 CE-B4-2 + #1694 Properties
# ===========================================================================
def test_pass2b_capacity_p0_b4_1_p1_b4_10_11_exact_witnesses() -> None:
    """Exact Astra Pass 2B witnesses for P0-B4-1, P1-B4-10, and P1-B4-11."""
    dec_ts = 1_700_000_000_000_000_000

    def _mk_cand(
        uid: int,
        sym: str,
        *,
        r_long: float = 0.010,
        r_short: float = -0.002,
        y_imp: float = 0.0,
        phi: float = 0.10,
        adv: float = 1e12,
        inst: InstrumentType = InstrumentType.SINGLE_STOCK_US,
        mkt: MarketId = MarketId.US_EQ,
        borrow: float | None = None,
        borrow_ts: int | None = None,
        funding: float | None = None,
        funding_ts: int | None = None,
        q_risk_cap: float = float("inf"),
    ) -> CapacityCandidateAsset:
        return CapacityCandidateAsset(
            asset_uid=uid,
            symbol=sym,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=dec_ts,
            adv_avail_ts_ns=dec_ts,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=dec_ts,
            p_mid_primary=100.0,
            r_hat_cons_long=r_long,
            r_hat_cons_short=r_short,
            adv_21d_nominal=adv,
            sigma_daily=0.02,
            c_entry_spread=0.0001,
            c_exit_spread=0.0001,
            c_fixed_fee=0.0,
            y_impact=y_imp,
            eta_quad=0.0,
            phi_max=phi,
            stock_borrow_rate_annual=borrow,
            stock_borrow_avail_ts_ns=borrow_ts,
            perp_funding_rate_annual=funding,
            perp_funding_avail_ts_ns=funding_ts,
            q_risk_cap=q_risk_cap,
        )

    # 1. P0-B4-1 Witness A: 3 identical zero-impact names, AUM=105.49, 90% cap -> fsum <= 105.49!
    r90 = CapacityAwareLiquidityRouter(max_single_weight=0.90)
    res_a = r90.route_capital([_mk_cand(1, "A"), _mk_cand(2, "B"), _mk_cand(3, "C")], 105.49)
    qs_a = [a.routed_notional_base for a in res_a.assessments]
    assert math.fsum(qs_a) <= 105.49
    assert res_a.total_routed_notional_base == math.fsum(qs_a)
    assert max(qs_a) - min(qs_a) <= 1e-12

    # 2. P0-B4-1 Witness B: 1e40-slack name capped at $1 + two 0.0098-slack names capped at $75k!
    r75 = CapacityAwareLiquidityRouter(max_single_weight=0.75)
    c_huge = _mk_cand(10, "HUGE", r_long=1e40, adv=100_000_000.0, phi=0.10, q_risk_cap=1.0)
    c_m1 = _mk_cand(11, "M1", r_long=0.01, adv=1e12, phi=0.10)
    c_m2 = _mk_cand(12, "M2", r_long=0.01, adv=1e12, phi=0.10)
    res_b = r75.route_capital([c_huge, c_m1, c_m2], 100_000.0)
    qs_b = [a.routed_notional_base for a in res_b.assessments]
    assert abs(qs_b[0] - 1.0) <= 1e-12
    assert abs(qs_b[1] - 49_999.5) <= 1e-9
    assert abs(qs_b[2] - 49_999.5) <= 1e-9
    assert math.fsum(qs_b) <= 100_000.0

    # 3. P0-B4-1 Witness C: Two names 5e-13 apart in slack -> $75k / $25k (NOT $50k/$50k!)
    c_hi = _mk_cand(20, "HI", r_long=0.01 + 5e-13)
    c_lo = _mk_cand(21, "LO", r_long=0.01)
    res_c = r75.route_capital([c_hi, c_lo], 100_000.0)
    qs_c = [a.routed_notional_base for a in res_c.assessments]
    assert abs(qs_c[0] - 75_000.0) <= 1e-9
    assert abs(qs_c[1] - 25_000.0) <= 1e-9

    # 4. P1-B4-10: Unclocked or future borrow/funding rates fail closed!
    c_sh_noclk = _mk_cand(30, "SH_NOCLK", r_long=-0.02, r_short=-0.05, borrow=0.01, borrow_ts=None)
    res_sh_no = r75.route_capital([c_sh_noclk], 100_000.0)
    assert res_sh_no.assessments[0].routed_notional_base == 0.0
    assert res_sh_no.assessments[0].size_indeterminate is True
    assert "BORROW_AVAIL_CLOCK" in res_sh_no.assessments[0].indeterminate_reason

    with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
        _mk_cand(31, "SH_FUT", r_long=-0.02, r_short=-0.05, borrow=0.01, borrow_ts=dec_ts + 1)

    c_sh_ok = _mk_cand(32, "SH_OK", r_long=-0.02, r_short=-0.05, borrow=0.01, borrow_ts=dec_ts)
    res_sh_ok = r75.route_capital([c_sh_ok], 100_000.0)
    assert res_sh_ok.assessments[0].routed_notional_base > 0.0

    c_perp_noclk = _mk_cand(
        33,
        "PERP_NOCLK",
        mkt=MarketId.CRYPTO_24X7,
        inst=InstrumentType.CRYPTO_PERP,
        r_long=0.03,
        funding=0.0001,
        funding_ts=None,
    )
    res_p_no = r75.route_capital([c_perp_noclk], 100_000.0)
    assert res_p_no.assessments[0].routed_notional_base == 0.0
    assert "FUNDING_AVAIL_CLOCK" in res_p_no.assessments[0].indeterminate_reason
    with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
        _mk_cand(
            34,
            "PERP_FUT",
            mkt=MarketId.CRYPTO_24X7,
            inst=InstrumentType.CRYPTO_PERP,
            r_long=0.03,
            funding=0.0001,
            funding_ts=dec_ts + 1,
        )

    # 5. P1-B4-11: Canonical 62-bit int UID enforced at admission (rejects "501", bool, <0, >=2^62)
    for bad_uid in ("501", True, -1, 1 << 62):
        with pytest.raises(ValueError, match="62-bit"):
            _mk_cand(bad_uid, "BAD")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="DUPLICATE_ASSET_UID"):
        r75.route_capital([_mk_cand(501, "D1"), _mk_cand(501, "D2")], 100_000.0)


def test_pass2b_multiagent_p0_b4_2_p1_b4_3_4_and_new_p1_b4_1_6() -> None:
    """Exact Astra Pass 2B witnesses for P0-B4-2, P1-B4-3, P1-B4-4, NEW-P1-B4-1, & NEW-P1-B4-6."""
    ts0 = 1_700_000_000_000_000_000

    # 1. P0-B4-2: Unclocked/future bar fields masked to None; unclocked nonzero OFI fails closed!
    bar_unclocked = MaBarInputPy(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=105 * PRICE_TICK_SCALE,
        adv_micro=500_000 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        base_half_spread_ppb=500_000,
        commission_ppb=100_000,
        tape_ofi_micro=0,
        tape_avail_ts_ns=None,
        agent_order_qty_micro=0,
        prev_close_avail_ts_ns=None,
        adv_avail_ts_ns=None,
        sigma_avail_ts_ns=None,
    )
    env_obs = MultiAgentMarketEnv(
        [MaAssetStatePy(asset_uid=1, anchor_px_i64=0, last_valid_mark_px_i64=0)],
        _make_account(),
        base_config=MaStepConfigPy(episode_id=1, step_idx=0, step_ts_ns=ts0),
        backend="python",
    )
    obs_u = env_obs.build_causal_observation([bar_unclocked], step_ts_ns=ts0, bar_open_ts_ns=ts0)
    assert obs_u.adv_micro[0] is None
    assert obs_u.sigma_q32[0] is None
    assert obs_u.prev_close_px_i64[0] is None
    assert obs_u.anchor_px_i64[0] is None
    assert obs_u.tape_ofi_micro[0] is None

    bar_bad_ofi = replace(bar_unclocked, tape_ofi_micro=10 * QTY_MICRO_SCALE, tape_avail_ts_ns=None)
    st_py, _, _, _ = step_multiagent_py(
        MaStepConfigPy(episode_id=1, step_idx=0, step_ts_ns=ts0, bar_open_ts_ns=ts0),
        [MaAssetStatePy(asset_uid=1, last_valid_mark_px_i64=100 * PRICE_TICK_SCALE)],
        [bar_bad_ofi],
        _make_account(),
    )
    assert st_py == V15_MA_CAUSALITY_VIOLATION
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=False)
    st_cpp = bridge.step_multiagent(
        MaStepConfigPy(episode_id=1, step_idx=0, step_ts_ns=ts0, bar_open_ts_ns=ts0),
        [MaAssetStatePy(asset_uid=1, last_valid_mark_px_i64=100 * PRICE_TICK_SCALE)],
        [bar_bad_ofi],
        _make_account(),
    )[0]
    assert st_cpp == V15_MA_CAUSALITY_VIOLATION

    # 2. P1-B4-3: External config mutation isolated & non-contiguous episode reuse 1->2->1 rejected!
    cfg_shared = MaStepConfigPy(episode_id=1, step_idx=0, step_ts_ns=ts0)
    a1 = [MaAssetStatePy(asset_uid=1, last_valid_mark_px_i64=100 * PRICE_TICK_SCALE)]
    env = MultiAgentMarketEnv(a1, _make_account(), base_config=cfg_shared, backend="python")
    cfg_shared.episode_id = 999
    assert env.base_config.episode_id == 1
    env.start_new_episode(new_episode_id=2, initial_assets=a1, initial_account=_make_account())
    with pytest.raises(ValueError, match="EPISODE_ID_REUSE_FORBIDDEN"):
        env.start_new_episode(new_episode_id=1, initial_assets=a1, initial_account=_make_account())

    # 3. P1-B4-4: Callable object mutation caught; unbound policy_state_bytes rejected!
    class _MutablePolicy:
        def __init__(self, qty: int) -> None:
            self.qty = qty

        def __call__(self, obs: CausalMaObservation) -> list[int]:
            return [self.qty * QTY_MICRO_SCALE for _ in obs.asset_uids]

    lg = SelfPlayLeagueManager()
    mut_obj = _MutablePolicy(1)
    snap_mut = lg.register_agent("mut_p", "F5", mut_obj, frozen=True)
    mut_obj.qty = 2
    with pytest.raises(RuntimeError, match="mutated after registration"):
        SelfPlayLeagueManager._resolve_verified_policy(snap_mut)

    with pytest.raises(ValueError, match="policy_factory"):
        lg.register_agent(
            "unbound_bytes",
            "F1",
            lambda obs: [0 for _ in obs.asset_uids],
            policy_state_bytes=b"opaque_weights",
        )

    # 4. NEW-P1-B4-1: Shared market clears once with EXPLICIT cap 100; 80+80 -> exact 50+50 == 100!
    cfg_mm = MaStepConfigPy(episode_id=77, step_idx=0, step_ts_ns=ts0, prng_jitter_ppb=0)
    bar_cap100 = MaBarInputPy(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=400 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        base_half_spread_ppb=500_000,
        commission_ppb=0,
        tape_ofi_micro=0,
        tape_avail_ts_ns=ts0,
        agent_order_qty_micro=0,
        max_part_qty_micro=100 * QTY_MICRO_SCALE,
        prev_close_avail_ts_ns=ts0,
        adv_avail_ts_ns=ts0,
        sigma_avail_ts_ns=ts0,
    )
    lg_int = SelfPlayLeagueManager()

    def _buy80(obs: CausalMaObservation) -> list[int]:
        return [80 * QTY_MICRO_SCALE for _ in obs.asset_uids]

    def _buy80_b(obs: CausalMaObservation) -> list[int]:
        return [80 * QTY_MICRO_SCALE for _ in obs.asset_uids]

    lg_int.register_agent("buyer_a", "F5", _buy80, frozen=False)
    lg_int.register_agent("buyer_b", "F1", _buy80_b, frozen=True)
    m_cap = lg_int.run_causal_match(
        "buyer_a",
        "buyer_b",
        initial_assets=[
            MaAssetStatePy(
                asset_uid=1,
                last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
                active_pop_mask=POP_MASK_MM,
            )
        ],
        initial_account=_make_account(1_000_000),
        bar_tape=[(ts0, ts0, ts0 + 59_000_000_000, [bar_cap100])],
        base_config=cfg_mm,
        pop_mask=POP_MASK_MM,
        backend="python",
    )
    # Assert actual private fills, cash debit, & MM inventory under explicit cap 100 in full match!
    assert abs(m_cap.learner_net_return - m_cap.opponent_net_return) <= 1e-12
    assert m_cap.learner_net_return < 0.0  # Paid half-spread on exact 50-share capped fill
    assert m_cap.learner_slippage_femto == m_cap.opponent_slippage_femto > 0
    # Verify exact shared fill conservation (80+80 against cap 100 -> 50+50 == 100) & digest
    from mars_titan.v15.tier_b.multiagent_selfplay_env import _apportion_shared_fills

    f_l, f_o = _apportion_shared_fills(
        80 * QTY_MICRO_SCALE,
        80 * QTY_MICRO_SCALE,
        100 * QTY_MICRO_SCALE,
        bar_cap100.bar_tradability_bits,
    )
    assert (f_l, f_o) == (50 * QTY_MICRO_SCALE, 50 * QTY_MICRO_SCALE)
    assert f_l + f_o == 100 * QTY_MICRO_SCALE
    assert m_cap.evaluation_mode == "interacting_shared_market"
    assert m_cap.learner_traj_sha256 == m_cap.opponent_traj_sha256

    # 5. NEW-P1-B4-6: run_independent_tape_benchmark leaves interacting Elo & PFSP untouched!
    lg_sep = SelfPlayLeagueManager()
    lg_sep.register_agent(
        "p_buy", "F5", lambda obs: [10 * QTY_MICRO_SCALE for _ in obs.asset_uids], frozen=False
    )
    lg_sep.register_agent("p_flat", "F1", lambda obs: [0 for _ in obs.asset_uids], frozen=True)
    elo_before = (lg_sep.get_elo("p_buy"), lg_sep.get_elo("p_flat"))
    pfsp_before = dict(lg_sep.pfsp_probabilities("p_buy"))
    bar_up = _make_bar(100 * PRICE_TICK_SCALE, 104 * PRICE_TICK_SCALE, 0, ts0)
    b_res = lg_sep.run_independent_tape_benchmark(
        "p_buy",
        "p_flat",
        initial_assets=[MaAssetStatePy(asset_uid=1, last_valid_mark_px_i64=100 * PRICE_TICK_SCALE)],
        initial_account=_make_account(1_000_000),
        bar_tape=[(ts0, ts0, ts0 + 59_000_000_000, [bar_up])],
        base_config=MaStepConfigPy(episode_id=88, step_idx=0, step_ts_ns=ts0),
        backend="python",
    )
    assert b_res.learner_net_return > b_res.opponent_net_return
    assert len(lg_sep.benchmark_history) == 1
    assert len(lg_sep.match_history) == 0
    assert (lg_sep.get_elo("p_buy"), lg_sep.get_elo("p_flat")) == elo_before
    assert lg_sep.pfsp_probabilities("p_buy") == pfsp_before


def test_pass2b_dfl_new_p0_b4_1_p1_b4_6_8_new_p1_b4_5_7_new_p2_b4_1_and_ce_b4_2() -> None:
    """Exact Astra Pass 2B + Wave-3 CE-B4-2 witnesses for DifferentiableDFL & smooth CVaR."""
    # 1. NEW-P0-B4-1: Infeasible prev_weights=[0.8, 0.2] fails by default, projects on opt-in
    dfl_ws = DifferentiableDFLPortfolioLayer(
        market_neutral=False, max_weight=0.5, gross_cap=1.0, init_output_gate=0.5
    ).double()
    sc2 = torch.tensor([[[0.2, 0.8]]], dtype=torch.float64)
    rt2 = torch.zeros_like(sc2)
    bad_pw = torch.tensor([[0.8, 0.2]], dtype=torch.float64)
    with pytest.raises(InfeasiblePortfolioProjectionError, match="prev_weights"):
        dfl_ws(sc2, rt2, prev_weights=bad_pw)

    dfl_ws_proj = DifferentiableDFLPortfolioLayer(
        market_neutral=False,
        max_weight=0.5,
        gross_cap=1.0,
        init_output_gate=0.5,
        project_infeasible_warm_start=True,
    ).double()
    out_ws = dfl_ws_proj(sc2, rt2, prev_weights=bad_pw)
    assert float(out_ws.weights.abs().max().item()) <= 0.5 + 1e-12
    assert out_ws.max_box_residual <= 1e-12

    # 2. NEW-P1-B4-7: Integer score tensor rejected with TypeError; FP32 residuals checked in FP32
    with pytest.raises(TypeError, match="floating"):
        dfl_ws(torch.tensor([[[2, 2]]], dtype=torch.int64), rt2)
    dfl_f32 = DifferentiableDFLPortfolioLayer(
        market_neutral=False, max_weight=1.0, gross_cap=1.0, init_output_gate=1.0
    ).float()
    out_f32 = dfl_f32(
        torch.tensor([[[2.0, 2.0]]], dtype=torch.float32),
        torch.zeros((1, 1, 2), dtype=torch.float32),
    )
    assert out_f32.weights.dtype == torch.float32
    assert torch.allclose(out_f32.weights, torch.tensor([[[0.5, 0.5]]], dtype=torch.float32))
    assert out_f32.max_gross_residual <= 1e-6

    # 3. P1-B4-6: Huge common offset [1e20, 1e20] long-only -> exact [0.5, 0.5] (NOT [0, 0]!)
    dfl_big = DifferentiableDFLPortfolioLayer(
        market_neutral=False, max_weight=1.0, gross_cap=1.0, init_output_gate=1.0
    ).double()
    out_big = dfl_big(
        torch.tensor([[[1e20, 1e20]]], dtype=torch.float64),
        torch.zeros((1, 1, 2), dtype=torch.float64),
    )
    assert torch.allclose(
        out_big.weights, torch.tensor([[[0.5, 0.5]]], dtype=torch.float64), atol=1e-12
    )

    # 4. P1-B4-8 + Wave-3 CE-B4-2: Singleton tau=1e-18, ±1e100/±1e300 outliers, & p_tail=1e-20!
    x_one = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)
    y_one = _envelope_smooth_cvar(x_one, p_tail=0.05, tau=1e-18)
    y_one.backward()
    assert abs(float(x_one.grad.item()) - 1.0) <= 1e-12

    x_lo = torch.tensor([[-1e100, 0.0, 2.0, 4.0]], dtype=torch.float64, requires_grad=True)
    y_lo = _envelope_smooth_cvar(x_lo, p_tail=0.6, tau=0.01)
    y_lo.backward()
    assert abs(float(y_lo.item()) - 2.502804215279) <= 1e-9
    assert abs(float(x_lo.grad.sum().item()) - 1.0) <= 1e-12

    x_hi = torch.tensor([[0.0, 2.0, 4.0, 1e100]], dtype=torch.float64, requires_grad=True)
    y_hi = _envelope_smooth_cvar(x_hi, p_tail=0.6, tau=0.01)
    y_hi.backward()
    assert abs(float(x_hi.grad.sum().item()) - 1.0) <= 1e-12

    x_ext = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    y_ext = _envelope_smooth_cvar(x_ext, p_tail=1e-20, tau=0.01)
    y_ext.backward()
    assert abs(float(y_ext.item()) - 0.470517018599) <= 1e-9
    assert abs(float(x_ext.grad.sum().item()) - 1.0) <= 1e-11

    # 5. NEW-P1-B4-5: Round-trip [+1, -1] on flat market CANNOT earn +0.005 arbitrage!
    dfl_rt = DifferentiableDFLPortfolioLayer(
        market_neutral=False,
        max_weight=1.0,
        gross_cap=1.0,
        ow_lambda=0.01,
        ow_decay=0.5,
        ow_self_impact_lambda=0.0,
        init_output_gate=1.0,
    ).double()
    sc_rt = torch.tensor([[[10.0], [0.0]]], dtype=torch.float64)  # weights -> [1.0, 0.0], u=[+1,-1]
    out_rt = dfl_rt(
        sc_rt, torch.zeros((1, 2, 1), dtype=torch.float64), linear_cost_rate=0.0, impact_kappa=0.0
    )
    assert out_rt.ow_lagged_cost is not None
    assert abs(float(out_rt.ow_lagged_cost[0, 0].item())) <= 1e-15
    assert abs(float(out_rt.ow_lagged_cost[0, 1].item()) - (-0.005)) <= 1e-15
    assert abs(float(out_rt.net_returns.sum().item()) - (-0.005)) <= 1e-15  # Strictly <= 0!

    # 6. NEW-P2-B4-1: True O(B log B) suffix-LSE dual_cvar_regret_weights at B=4096 (< 200ms!)
    rng = torch.Generator().manual_seed(4096)
    reg_4096 = torch.randn(4096, generator=rng, dtype=torch.float64)
    t0 = time.perf_counter()
    w_4096 = dual_cvar_regret_weights(reg_4096, alpha=0.8, beta=1e-6)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0
    assert abs(float(w_4096.sum().item()) - 1.0) <= 1e-12
    assert float(w_4096.max().item()) <= (1.0 / (0.8 * 4096)) + 1e-12


def test_pass2b_ledger_p0_b4_4_5_6_7_new_p1_b4_4_and_ood_p1_b4_14_15_new_p1_b4_3(
    tmp_path: Path,
) -> None:
    """Exact Astra Pass 2B witnesses for ledger TSA/OTS/bits/calendar/WWZ/readonly & OOD."""
    secret = b"V15_PASS2B_LEDGER_KEY_32BYTES_OK"
    m_sha = hashlib.sha256(b"model_pass2b").hexdigest()
    d_sha = hashlib.sha256(b"dataset_pass2b").hexdigest()

    # Use Friday 2023-11-10 US_EQ open/close (Mode A pre-2024)
    fri_day = _date_to_epoch_day(dt.date(2023, 11, 10))
    mon_day = _date_to_epoch_day(dt.date(2023, 11, 13))
    t_open_fri = session_open_ts_ns(MarketId.US_EQ, fri_day)
    t_close_fri = session_close_ts_ns(MarketId.US_EQ, fri_day)
    t_open_mon = session_open_ts_ns(MarketId.US_EQ, mon_day)

    ledger = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    c_fri = ledger.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=t_open_fri - 60_000_000_000,
            market_open_ts_ns=t_open_fri,
            market_close_ts_ns=t_close_fri,
            horizon_predictions=_make_12_horizon_preds(0.004),
            weights={101: 0.25},
            p_abstain=0.10,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            var_loss_forecast=0.01,
            es_loss_forecast=0.02,
            wwz26_gamma=0.25,
        )
    )

    # 1. P0-B4-4: Unauthenticated cutoff, missing EKU, future cert, & missing Accuracy
    cert_good, sign_good = _make_rsa_tsa_cert_der(
        tmp_path, prefix="tsa_good", not_before_utc="200101000000Z", not_after_utc="351231235959Z"
    )
    cert_no_eku, sign_no_eku = _make_rsa_tsa_cert_der(
        tmp_path, prefix="tsa_noeku", eku_oid="1.3.6.1.5.5.7.3.1"
    )
    cert_2026, sign_2026 = _make_rsa_tsa_cert_der(
        tmp_path, prefix="tsa_2026", not_before_utc="260101000000Z", not_after_utc="270101000000Z"
    )
    env0 = ledger.export_timestamp_envelope(0)
    nonce0 = int(env0["rfc3161_tsa"]["nonce"])
    tsr_good = build_rfc3161_timestamp_response_der(
        digest_bytes=bytes.fromhex(c_fri.chain_hash),
        nonce=nonce0,
        gen_time_ns=t_open_fri - 10_000_000_000,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_good,
        signer_fn=sign_good,
    )
    env_good = ledger.export_timestamp_envelope(0, tsa_response_der=tsr_good)
    # Unauthenticated cutoff MUST be rejected!
    ok_unauth, msg_unauth = verify_timestamp_envelope(
        env_good, trusted_tsa_certs_der=[cert_good], require_external_tsa=True
    )
    assert (not ok_unauth) and msg_unauth == "UNAUTHENTICATED_ENVELOPE_MARKET_OPEN_CUTOFF"
    # Authenticated cutoff passes!
    ok_auth, msg_auth = verify_timestamp_envelope(
        env_good,
        trusted_tsa_certs_der=[cert_good],
        require_external_tsa=True,
        authenticated_record=c_fri,
    )
    assert ok_auth and msg_auth == "VERIFIED_EXTERNAL_TSA"
    # Wrong EKU rejected!
    tsr_bad_eku = build_rfc3161_timestamp_response_der(
        digest_bytes=bytes.fromhex(c_fri.chain_hash),
        nonce=nonce0,
        gen_time_ns=t_open_fri - 10_000_000_000,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_no_eku,
        signer_fn=sign_no_eku,
    )
    assert (
        verify_rfc3161_timestamp_response(
            tsr_bad_eku,
            expected_digest=bytes.fromhex(c_fri.chain_hash),
            expected_nonce=nonce0,
            market_open_ts_ns=t_open_fri,
            trusted_tsa_certs_der=[cert_no_eku],
        ).reason
        == "TSA_CERT_MISSING_TIMESTAMPING_EKU"
    )
    # 2026-only cert on 2023 genTime rejected!
    tsr_2026 = build_rfc3161_timestamp_response_der(
        digest_bytes=bytes.fromhex(c_fri.chain_hash),
        nonce=nonce0,
        gen_time_ns=t_open_fri - 10_000_000_000,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_2026,
        signer_fn=sign_2026,
    )
    assert (
        verify_rfc3161_timestamp_response(
            tsr_2026,
            expected_digest=bytes.fromhex(c_fri.chain_hash),
            expected_nonce=nonce0,
            market_open_ts_ns=t_open_fri,
            trusted_tsa_certs_der=[cert_2026],
        ).reason
        == "TSA_CERT_NOT_VALID_AT_GENTIME"
    )
    # Missing Accuracy rejected without policy, accepted with pre-open policy bound!
    tsr_no_acc = build_rfc3161_timestamp_response_der(
        digest_bytes=bytes.fromhex(c_fri.chain_hash),
        nonce=nonce0,
        gen_time_ns=t_open_fri - 10_000_000_000,
        accuracy_ns=None,
        tsa_cert_der=cert_good,
        signer_fn=sign_good,
    )
    assert (
        verify_rfc3161_timestamp_response(
            tsr_no_acc,
            expected_digest=bytes.fromhex(c_fri.chain_hash),
            expected_nonce=nonce0,
            market_open_ts_ns=t_open_fri,
            trusted_tsa_certs_der=[cert_good],
        ).reason
        == "TSA_ACCURACY_MISSING_NO_POLICY"
    )
    assert verify_rfc3161_timestamp_response(
        tsr_no_acc,
        expected_digest=bytes.fromhex(c_fri.chain_hash),
        expected_nonce=nonce0,
        market_open_ts_ns=t_open_fri,
        trusted_tsa_certs_der=[cert_good],
        default_missing_accuracy_ns=2_000_000_000,
    ).ok

    # 2. P0-B4-6: Fri H_O2O needs Mon open; Mode A H_1Y in 2024 fails;
    #    apply_wwz26_update=False fails on scoring horizon; overdue_unrevealed_horizons flags H_1D!
    with pytest.raises(PrematureRevealError, match="PREMATURE_HORIZON_REVEAL_REJECTED"):
        ledger.reveal_post_close(
            target_commit_chain_hash=c_fri.chain_hash,
            reveal_ts_ns=t_open_mon - 1,  # Still before Monday open (includes Saturday!)
            realized_horizon_returns={HorizonId.H_O2O: 0.001},
            realized_portfolio_return=0.001,
        )
    with pytest.raises(SealViolationError):
        ledger.reveal_post_close(
            target_commit_chain_hash=c_fri.chain_hash,
            reveal_ts_ns=t_close_fri + 370 * NS_PER_DAY,  # Nov 2024 >= SEAL_CUTOFF_TS_NS!
            realized_horizon_returns={HorizonId.H_1Y: 0.10},
            realized_portfolio_return=0.001,
        )
    with pytest.raises(
        ValueError, match="MANDATORY_PORTFOLIO_SCORING_HORIZON_WWZ26_SKIP_FORBIDDEN"
    ):
        ledger.reveal_post_close(
            target_commit_chain_hash=c_fri.chain_hash,
            reveal_ts_ns=t_close_fri + 60_000_000_000,
            realized_horizon_returns={HorizonId.H_1D: -0.05},
            realized_portfolio_return=-0.05,
            apply_wwz26_update=False,
        )
    # Before revealing H_1D, overdue_unrevealed_horizons at t_close_fri + 1s flags H_1D!
    ov = ledger.overdue_unrevealed_horizons(t_close_fri + 1_000_000_000)
    assert HorizonId.H_1D in ov[c_fri.chain_hash]

    # 3. P0-B4-5: Exact 1-ULP (1.7347e-18) VaR=ES boundary mutation caught fail-closed!
    l_ulp = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    c_ulp = l_ulp.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=t_open_fri - 60_000_000_000,
            market_open_ts_ns=t_open_fri,
            market_close_ts_ns=t_close_fri,
            horizon_predictions=_make_12_horizon_preds(0.004),
            weights={101: 0.25},
            p_abstain=0.10,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            var_loss_forecast=0.01,
            es_loss_forecast=0.01,
            wwz26_gamma=0.25,
        )
    )
    with pytest.raises(ValueError, match="POST_CLOSE_RISK_FORECAST_OVERRIDE_FORBIDDEN"):
        l_ulp.reveal_post_close(
            target_commit_chain_hash=c_ulp.chain_hash,
            reveal_ts_ns=t_close_fri + 60_000_000_000,
            realized_horizon_returns={HorizonId.H_1D: -0.02},
            realized_portfolio_return=-0.02,
            var_loss_forecast=0.01,
            es_loss_forecast=math.nextafter(0.01, float("inf")),  # +1.7347e-18!
        )

    # 4. P0-B4-7: Silent WWZ26 reset fails; explicit restart succeeds; log_wealth=690 stays finite!
    _, p_rej = ledger.reveal_post_close(
        target_commit_chain_hash=c_fri.chain_hash,
        reveal_ts_ns=t_close_fri + 60_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: -0.05},  # e = 20.75 >= 20 -> rejected=True!
        realized_portfolio_return=-0.05,
    )
    assert p_rej.updated_wwz26_state.rejected is True
    t_close_mon = session_close_ts_ns(MarketId.US_EQ, mon_day)
    with pytest.raises(ValueError, match="SILENT_WWZ26_RESET_FORBIDDEN"):
        ledger.commit_pre_open(
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=t_open_mon - 60_000_000_000,
                market_open_ts_ns=t_open_mon,
                market_close_ts_ns=t_close_mon,
                horizon_predictions=_make_12_horizon_preds(0.004),
                weights={101: 0.25},
                p_abstain=0.10,
                wwz26_state=WWZ26AuditState(),  # Silent reset after rejection!
                model_sha256=m_sha,
                dataset_manifest_sha256=d_sha,
            )
        )
    # Explicit audited restart epoch + reason succeeds & verifies!
    ledger.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=t_open_mon - 60_000_000_000,
            market_open_ts_ns=t_open_mon,
            market_close_ts_ns=t_close_mon,
            horizon_predictions=_make_12_horizon_preds(0.004),
            weights={101: 0.25},
            p_abstain=0.10,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            wwz26_restart_epoch=1,
            wwz26_restart_reason="POST_REJECTION_MODEL_RECALIBRATION_APPROVED",
        )
    )
    assert ledger.verify_chain().ok is True

    # Finite log_wealth=690 + e=1.0 stays finite (~4.6046e299) with absorbing_inf=False!
    s690 = WWZ26AuditState(
        wealth=math.exp(690.0), log_wealth=690.0, n_active_bets=10, rejected=True
    )
    s690_next = _advance_wwz26_state(s690, 1.0)
    assert s690_next.absorbing_inf is False
    assert abs(s690_next.wealth - math.exp(690.0)) / math.exp(690.0) <= 1e-12

    # 5. NEW-P1-B4-4: Invalid JSONL raises by default; allow_unverified_readonly=True blocks writes!
    bad_jp = tmp_path / "tampered_meta.jsonl"
    ledger.write_jsonl(bad_jp)
    lines = bad_jp.read_text().splitlines()
    row0 = json.loads(lines[0])
    row0["model_sha256"] = hashlib.sha256(b"tampered_outer").hexdigest()
    lines[0] = json.dumps(row0)
    bad_jp.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="LEDGER_JSONL_VERIFICATION_FAILED"):
        PreOpenCryptographicAuditLedger.load_jsonl(bad_jp, hmac_secret_key=secret)
    ro_ledger = PreOpenCryptographicAuditLedger.load_jsonl(
        bad_jp, hmac_secret_key=secret, allow_unverified_readonly=True
    )
    assert ro_ledger.read_only is True
    assert ro_ledger.verify_chain().ok is False
    tue_day = _date_to_epoch_day(dt.date(2023, 11, 14))
    with pytest.raises(PermissionError, match="READONLY_INVALID_LEDGER"):
        ro_ledger.commit_pre_open(
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=session_open_ts_ns(MarketId.US_EQ, tue_day) - 60_000_000_000,
                market_open_ts_ns=session_open_ts_ns(MarketId.US_EQ, tue_day),
                market_close_ts_ns=session_close_ts_ns(MarketId.US_EQ, tue_day),
                horizon_predictions=_make_12_horizon_preds(),
                weights={101: 0.1},
                p_abstain=0.1,
                wwz26_state=WWZ26AuditState(),
                model_sha256=m_sha,
                dataset_manifest_sha256=d_sha,
            )
        )

    # 6. P1-B4-14: Omitted session_ids on US_EQ rejects Friday + Sat + Sun carry-forward rows!
    sat_ts = t_open_fri + 1 * NS_PER_DAY
    sun_ts = t_open_fri + 2 * NS_PER_DAY
    s_wknd = np.array([t_open_fri, sat_ts, sun_ts, t_open_mon], dtype=np.int64)
    m_wknd = s_wknd + 3_600_000_000_000
    aud_eq = CrossMarketOODDegradationAudit(ltt_block_size=4, ltt_embargo_gap=2)
    with pytest.raises(ValueError, match="NON_EXCHANGE_SESSION_ROW"):
        aud_eq.evaluate_transfer(
            model_sha256=m_sha,
            source_market=MarketId.CN_A,
            target_market=MarketId.US_EQ,
            confidence_scores=np.full(4, 0.9),
            realized_returns=np.zeros(4),
            var_loss_forecasts=np.full(4, 0.01),
            es_loss_forecasts=np.full(4, 0.02),
            start_ts_ns=s_wknd,
            matured_ts_ns=m_wknd,
            n_cal_steps=1,
        )

    # 7. P1-B4-15 + NEW-P1-B4-3:
    #    (a) Both absorbing orders (e=0 -> e=+inf stays at 0.0; e=+inf -> e=0 stays rejected!)
    s0 = WWZ26AuditState()
    s_zero_then_inf = _advance_wwz26_state(_advance_wwz26_state(s0, 0.0), float("inf"))
    assert s_zero_then_inf.absorbing_zero is True
    assert s_zero_then_inf.absorbing_inf is False
    assert s_zero_then_inf.wealth == 0.0 and s_zero_then_inf.rejected is False
    s_inf_then_zero = _advance_wwz26_state(_advance_wwz26_state(s0, float("inf")), 0.0)
    assert s_inf_then_zero.absorbing_inf is True
    assert s_inf_then_zero.absorbing_zero is False
    assert s_inf_then_zero.rejected is True

    #    (b) Live online OOD audit: e=0 -> e=+inf stays absorbed at 0 (P1-B4-15) AND
    #        abstained 5% shock does NOT close next high-confidence trade (NEW-P1-B4-3)!
    rng_ood = np.random.default_rng(202612)
    n_cal, emb, n_ev = 780, 2, 10
    n_tot = n_cal + emb + n_ev
    s_cr, m_cr = _make_exchange_sessions(MarketId.CRYPTO_24X7, dt.date(2021, 1, 1), n_tot)
    conf_c = np.where(rng_ood.random(n_tot) > 0.25, 0.90, 0.20)
    rets_c = np.zeros(n_tot, dtype=np.float64)
    for t in range(n_cal + emb):
        rets_c[t] = (
            rng_ood.normal(0.002, 0.002) if conf_c[t] >= 0.80 else rng_ood.normal(-0.02, 0.02)
        )
    var_c = np.full(n_tot, 0.01, dtype=np.float64)
    es_c = np.full(n_tot, 0.02, dtype=np.float64)
    ev0 = n_cal + emb
    # NEW-P1-B4-3: Step 0 low-conf abstained -5% shock -> e_ung=20.75, guarded exp=0!
    # Step 1..9 high-conf benign -> exp[1] MUST BE 1.0 (NOT frozen by step-0 abstained shock!)
    conf_c[ev0] = 0.10
    rets_c[ev0] = -0.05
    for k in range(1, n_ev):
        conf_c[ev0 + k] = 0.95
        rets_c[ev0 + k] = 0.002
    aud_sep = CrossMarketOODDegradationAudit(
        ltt_alpha=0.15,
        ltt_delta=0.10,
        ltt_block_size=4,
        ltt_embargo_gap=emb,
        wwz_p_tail=0.05,
        wwz_delta=0.05,
        wwz_gamma=0.25,
        independence_assumption_attestation="EXCHANGE_BLOCK_EMBARGO_GTE_HORIZON_ATTESTED_V15",
    )
    rep_sep = aud_sep.evaluate_transfer(
        model_sha256=m_sha,
        source_market=MarketId.US_EQ,
        target_market=MarketId.CRYPTO_24X7,
        confidence_scores=conf_c,
        realized_returns=rets_c,
        var_loss_forecasts=var_c,
        es_loss_forecasts=es_c,
        start_ts_ns=s_cr,
        matured_ts_ns=m_cr,
        n_cal_steps=n_cal,
        candidate_thresholds=np.array([0.50, 0.80]),
    )
    assert rep_sep.ltt_result.feasible is True
    assert rep_sep.ltt_certification_valid is True
    assert rep_sep.guarded_exposure_trajectory[0] == 0.0
    assert rep_sep.guarded_exposure_trajectory[1] == 1.0
    assert rep_sep.online_wwz_latched_rejection_step is None
    assert rep_sep.unguarded_online_wwz_rejected_step == 1
    assert rep_sep.brake_trigger_source == "NONE"

    # P1-B4-15 live online absorbing zero: gamma=1.0 -> step 0 benign gives e=0 (absorbing zero),
    # step 1 VaR==ES breach gives e=+inf -> online guarded state MUST stay absorbed at zero!
    conf_z = conf_c.copy()
    rets_z = rets_c.copy()
    var_z = var_c.copy()
    es_z = es_c.copy()
    conf_z[ev0:] = 0.95
    rets_z[ev0] = 0.005  # benign -> e = 0.0 with gamma=1.0
    rets_z[ev0 + 1] = -0.05
    es_z[ev0 + 1] = var_z[ev0 + 1]  # VaR == ES breach -> e = +inf!
    aud_g1 = CrossMarketOODDegradationAudit(
        ltt_alpha=0.15,
        ltt_delta=0.10,
        ltt_block_size=4,
        ltt_embargo_gap=emb,
        wwz_p_tail=0.05,
        wwz_delta=0.05,
        wwz_gamma=1.0,
        independence_assumption_attestation="EXCHANGE_BLOCK_EMBARGO_GTE_HORIZON_ATTESTED_V15",
    )
    rep_z = aud_g1.evaluate_transfer(
        model_sha256=m_sha,
        source_market=MarketId.US_EQ,
        target_market=MarketId.CRYPTO_24X7,
        confidence_scores=conf_z,
        realized_returns=rets_z,
        var_loss_forecasts=var_z,
        es_loss_forecasts=es_z,
        start_ts_ns=s_cr,
        matured_ts_ns=m_cr,
        n_cal_steps=n_cal,
        candidate_thresholds=np.array([0.50, 0.80]),
    )
    assert rep_z.online_wwz_guarded_state is not None
    assert rep_z.online_wwz_guarded_state.absorbing_zero is True
    assert rep_z.online_wwz_guarded_state.absorbing_inf is False
    assert rep_z.online_wwz_guarded_state.wealth == 0.0
    assert rep_z.online_wwz_latched_rejection_step is None


@settings(max_examples=35, derandomize=True, deadline=None, database=None)
@given(
    aum=st.sampled_from([105.49, 1_000.0, 100_000.0, 1_234_567.89]),
    cap_frac=st.sampled_from([0.40, 0.75, 0.90, 1.0]),
    huge_exp=st.sampled_from([0, 2, 10, 30]),
    near_gap=st.sampled_from([0.0, 5e-13, 1e-6]),
    n_mid=st.integers(min_value=2, max_value=4),
)
def test_prop_pass2b_capacity_exact_breakpoint_waterfilling_and_fsum(
    aum: float, cap_frac: float, huge_exp: int, near_gap: float, n_mid: int
) -> None:
    """#1694 Bug-to-Property (P0-B4-1): Literal fsum <= AUM across extreme scales & near-ties."""
    dec_ts = 1_700_000_000_000_000_000
    cands: list[CapacityCandidateAsset] = []
    if huge_exp > 0:
        cands.append(
            CapacityCandidateAsset(
                asset_uid=1,
                symbol="HUGE",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=dec_ts,
                adv_avail_ts_ns=dec_ts,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=dec_ts,
                p_mid_primary=100.0,
                r_hat_cons_long=float(10**huge_exp),
                r_hat_cons_short=-0.01,
                adv_21d_nominal=100_000_000.0,
                sigma_daily=0.02,
                c_entry_spread=0.0001,
                c_exit_spread=0.0001,
                c_fixed_fee=0.0,
                y_impact=0.0,
                eta_quad=0.0,
                phi_max=0.10,
                q_risk_cap=1.0,
            )
        )
    for k in range(n_mid):
        cands.append(
            CapacityCandidateAsset(
                asset_uid=10 + k,
                symbol=f"M{k}",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=dec_ts,
                adv_avail_ts_ns=dec_ts,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=dec_ts,
                p_mid_primary=100.0,
                r_hat_cons_long=0.01 + (near_gap if k == 0 else 0.0),
                r_hat_cons_short=-0.01,
                adv_21d_nominal=1e12,
                sigma_daily=0.02,
                c_entry_spread=0.0001,
                c_exit_spread=0.0001,
                c_fixed_fee=0.0,
                y_impact=0.0,
                eta_quad=0.0,
                phi_max=0.10,
            )
        )
    res = CapacityAwareLiquidityRouter(max_single_weight=cap_frac).route_capital(cands, aum)
    qs = [a.routed_notional_base for a in res.assessments]
    assert math.fsum(qs) <= aum
    assert res.total_routed_notional_base == math.fsum(qs)
    if near_gap > 0.0 and len(qs) >= 2:
        # Higher-slack asset MUST receive >= lower-slack asset (strictly saturates first!)
        hi_idx = 1 if huge_exp > 0 else 0
        assert qs[hi_idx] >= qs[hi_idx + 1] - 1e-12


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    offset_exp=st.sampled_from([0, 15, 20, 30]),
    outlier_sign=st.sampled_from([-1.0, 1.0]),
    outlier_exp=st.sampled_from([0, 50, 100]),
    p_tail=st.sampled_from([1e-20, 0.05, 0.6, 0.95]),
    tau=st.sampled_from([1e-18, 1e-6, 0.01]),
    seed=st.integers(min_value=0, max_value=500),
)
def test_prop_pass2b_dfl_centered_projection_extreme_cvar_and_psd_ow(
    offset_exp: int,
    outlier_sign: float,
    outlier_exp: int,
    p_tail: float,
    tau: float,
    seed: int,
) -> None:
    """#1694 Bug-to-Property (P1-B4-6, P1-B4-8, CE-B4-2, NEW-P1-B4-5): Exact offset/outlier/PSD."""
    # 1. Centered projection invariance under huge common offsets (P1-B4-6)
    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=False, max_weight=1.0, gross_cap=1.0, init_output_gate=1.0
    ).double()
    off = float(10**offset_exp)
    w = dfl(
        torch.tensor([[[off, off]]], dtype=torch.float64),
        torch.zeros((1, 1, 2), dtype=torch.float64),
    ).weights
    assert torch.allclose(w, torch.tensor([[[0.5, 0.5]]], dtype=torch.float64), atol=1e-12)

    # 2. Extreme-outlier, extreme-p_tail, & tiny-tau CVaR sum_g == 1 (CE-B4-2, P1-B4-8)
    vals = [0.0, 2.0, 4.0, outlier_sign * float(10**outlier_exp)] if outlier_exp > 0 else [1.0]
    x = torch.tensor([vals], dtype=torch.float64, requires_grad=True)
    y = _envelope_smooth_cvar(x, p_tail=p_tail, tau=tau)
    y.backward()
    assert bool(torch.isfinite(y).all()) and bool(torch.isfinite(x.grad).all())
    assert abs(float(x.grad.sum().item()) - 1.0) <= 1e-9

    # 3. PSD Obizhaeva-Wang non-negative round-trip cost on flat market (NEW-P1-B4-5)
    rng = np.random.default_rng(seed)
    sc_seq = torch.tensor(rng.uniform(0.0, 5.0, size=(1, 6, 3)), dtype=torch.float64)
    sc_seq[:, -1, :] = 0.0  # Close out positions back toward zero
    dfl_ow = DifferentiableDFLPortfolioLayer(
        market_neutral=False,
        max_weight=1.0,
        gross_cap=1.0,
        ow_lambda=0.01,
        ow_decay=0.5,
        ow_self_impact_lambda=0.0,
        init_output_gate=1.0,
    ).double()
    out_ow = dfl_ow(sc_seq, torch.zeros_like(sc_seq), linear_cost_rate=0.0, impact_kappa=0.0)
    assert float(out_ow.net_returns.sum().item()) <= 1e-14


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    lw_init=st.floats(min_value=-50.0, max_value=690.0, allow_nan=False, allow_infinity=False),
    e_seq_kind=st.sampled_from(["zero_then_inf", "inf_then_zero", "finite_stay_finite"]),
)
def test_prop_pass2b_wwz26_absorbing_unity_and_finite_log_wealth(
    lw_init: float, e_seq_kind: str
) -> None:
    """#1694 Property (P0-B4-7, P1-B4-15): First-absorbing-state unity & finite log_wealth."""
    st0 = WWZ26AuditState(
        wealth=math.exp(lw_init),
        log_wealth=lw_init,
        n_active_bets=1,
        rejected=lw_init >= math.log(20.0),
    )
    if e_seq_kind == "zero_then_inf":
        s1 = _advance_wwz26_state(st0, 0.0)
        s2 = _advance_wwz26_state(s1, float("inf"))
        assert s2.absorbing_zero is True and s2.absorbing_inf is False and s2.wealth == 0.0
    elif e_seq_kind == "inf_then_zero":
        s1 = _advance_wwz26_state(st0, float("inf"))
        s2 = _advance_wwz26_state(s1, 0.0)
        assert s2.absorbing_inf is True and s2.absorbing_zero is False and s2.rejected is True
    else:
        s1 = _advance_wwz26_state(st0, 1.0)
        assert s1.absorbing_inf is False and s1.absorbing_zero is False
        assert math.isfinite(s1.wealth) and abs(s1.log_wealth - lw_init) <= 1e-12


# ===========================================================================
# GROUP I: Codex Pass 3B Exact Astra Witnesses (All 25 Items + CE-B4-3 + P1-B6-5)
#          + #1694 Deterministic Hypothesis Property Suites (derandomize=True)
# ===========================================================================
_PASS3B_ATTESTATION = "EXCHANGE_BLOCK_EMBARGO_GTE_HORIZON_ATTESTED_V15"
_PASS3B_MUTABLE_GLOBAL_QTY = 1


def _pass3b_global_policy(obs: CausalMaObservation) -> list[int]:
    return [_PASS3B_MUTABLE_GLOBAL_QTY * QTY_MICRO_SCALE for _ in obs.asset_uids]


def test_pass3b_p0_b4_1_p1_b4_10_p1_b4_new1_capacity_router_witnesses() -> None:
    """Pass 3B witnesses: P0-B4-1 (tiny y_impact), P1-B4-10 (hedge clocks), P1-B4-New1."""
    from mars_titan.v15.contracts.indifference import HedgeLegSpec

    cutoff = 1_700_000_000_000_000_000

    # 1. P0-B4-1: Two identical assets y_impact=1e-16, sigma=0.02, ADV=1e12, cap=$75k, AUM=$100k
    router_p0 = CapacityAwareLiquidityRouter(max_single_weight=0.75)
    cands_p0 = [
        CapacityCandidateAsset(
            asset_uid=101 + k,
            symbol=f"ULTRA_{k}",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=cutoff,
            adv_avail_ts_ns=cutoff - 1,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=cutoff - 1,
            p_mid_primary=100.0,
            r_hat_cons_long=0.005,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=1e12,
            sigma_daily=0.02,
            c_entry_spread=0.00005,
            c_exit_spread=0.00005,
            c_fixed_fee=0.0,
            y_impact=1e-16,
            eta_quad=0.0,
            phi_max=0.10,
            q_risk_cap=75_000.0,
            stock_borrow_rate_annual=0.0,
            stock_borrow_avail_ts_ns=cutoff - 1,
        )
        for k in range(2)
    ]
    res_p0 = router_p0.route_capital(cands_p0, target_aum_base=100_000.0)
    qs = [d.routed_notional_base for d in res_p0.assessments]
    assert all(abs(q - 50_000.0) <= 1e-4 for q in qs), qs
    assert res_p0.total_routed_notional_base <= 100_000.0
    assert res_p0.total_routed_notional_base >= 100_000.0 * (1.0 - 1e-9)

    # 2. P1-B4-10: Short ETF hedge borrow & funding clock checks (missing -> SIZE_INDETERMINATE)
    router_h = CapacityAwareLiquidityRouter(max_single_weight=0.50)
    etf_hedge = HedgeLegSpec(
        hedge_currency_id=840,
        instrument_type=InstrumentType.INDEX_ETF_HEDGE,
        p_mid_hedge=100.0,
        p_in_hedge=100.0,
        r_mkt_scen=0.0,
        fx_in_hedge=1.0,
        fx_out_scen_hedge=1.0,
        c_entry_spread_hedge=0.0001,
        c_exit_spread_hedge=0.0001,
        stock_borrow_rate_annual=0.01,
        adv_base_hedge=100_000_000.0,
        sigma_daily_hedge=0.015,
    )
    cand_missing_h_borrow = CapacityCandidateAsset(
        asset_uid=201,
        symbol="HEDGED_LONG",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=cutoff,
        adv_avail_ts_ns=cutoff - 1,
        cpi_as_of=310.0,
        cpi_avail_ts_ns=cutoff - 1,
        p_mid_primary=100.0,
        r_hat_cons_long=0.015,
        r_hat_cons_short=-0.01,
        adv_21d_nominal=50_000_000.0,
        sigma_daily=0.02,
        c_entry_spread=0.0002,
        c_exit_spread=0.0002,
        c_fixed_fee=0.0,
        holding_years=5.0 / 252.0,
        stock_borrow_rate_annual=0.0,
        stock_borrow_avail_ts_ns=cutoff - 1,
        beta_t=1.0,
        hedge_leg=etf_hedge,
        hedge_adv_avail_ts_ns=cutoff - 1,
        hedge_borrow_avail_ts_ns=None,  # Missing hedge borrow clock!
    )
    res_hb = router_h.route_capital([cand_missing_h_borrow], target_aum_base=1_000_000.0)
    assert res_hb.assessments[0].size_indeterminate is True
    assert "MISSING_HEDGE_BORROW_AVAIL_CLOCK" in res_hb.assessments[0].indeterminate_reason
    assert res_hb.assessments[0].routed_notional_base == 0.0

    # Missing hedge ADV clock -> SIZE_INDETERMINATE
    cand_missing_h_adv = replace(
        cand_missing_h_borrow,
        hedge_adv_avail_ts_ns=None,
        hedge_borrow_avail_ts_ns=cutoff - 1,
    )
    res_ha = router_h.route_capital([cand_missing_h_adv], target_aum_base=1_000_000.0)
    assert res_ha.assessments[0].size_indeterminate is True
    assert "MISSING_HEDGE_ADV_AVAIL_CLOCK" in res_ha.assessments[0].indeterminate_reason

    # Future hedge borrow clock -> CAUSALITY_VIOLATION at construction!
    with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
        replace(cand_missing_h_borrow, hedge_borrow_avail_ts_ns=cutoff + 1)

    # Crypto perp hedge missing funding clock -> SIZE_INDETERMINATE
    perp_hedge = HedgeLegSpec(
        hedge_currency_id=840,
        instrument_type=InstrumentType.CRYPTO_PERP,
        p_mid_hedge=100.0,
        p_in_hedge=100.0,
        r_mkt_scen=0.0,
        fx_in_hedge=1.0,
        fx_out_scen_hedge=1.0,
        c_entry_spread_hedge=0.0001,
        c_exit_spread_hedge=0.0001,
        perp_funding_rate_annual=0.10,
        adv_base_hedge=200_000_000.0,
        sigma_daily_hedge=0.03,
    )
    cand_cr_missing_hf = CapacityCandidateAsset(
        asset_uid=202,
        symbol="BTC_SPOT",
        market_id=MarketId.CRYPTO_24X7,
        instrument_type=InstrumentType.CRYPTO_SPOT,
        decision_ts_ns=cutoff,
        adv_avail_ts_ns=cutoff - 1,
        cpi_as_of=310.0,
        cpi_avail_ts_ns=cutoff - 1,
        p_mid_primary=100.0,
        r_hat_cons_long=0.015,
        r_hat_cons_short=-0.01,
        adv_21d_nominal=50_000_000.0,
        sigma_daily=0.03,
        c_entry_spread=0.0002,
        c_exit_spread=0.0002,
        c_fixed_fee=0.0,
        holding_years=5.0 / 365.0,
        beta_t=1.0,
        hedge_leg=perp_hedge,
        hedge_adv_avail_ts_ns=cutoff - 1,
        hedge_funding_avail_ts_ns=None,
    )
    res_hf = router_h.route_capital([cand_cr_missing_hf], target_aum_base=1_000_000.0)
    assert res_hf.assessments[0].size_indeterminate is True
    assert "MISSING_HEDGE_FUNDING_AVAIL_CLOCK" in res_hf.assessments[0].indeterminate_reason

    # Valid hedge clocks <= cutoff succeed!
    cand_ok_h = replace(cand_missing_h_borrow, hedge_borrow_avail_ts_ns=cutoff - 1)
    res_ok_h = router_h.route_capital([cand_ok_h], target_aum_base=1_000_000.0)
    assert res_ok_h.assessments[0].routed_notional_base > 0.0

    # 3. P1-B4-New1: Illegal (MarketId, InstrumentType) pairs fail closed at admission!
    for bad_mkt, bad_inst in (
        (MarketId.US_EQ, InstrumentType.CRYPTO_PERP),
        (MarketId.CRYPTO_24X7, InstrumentType.SINGLE_STOCK_US),
        (MarketId.CN_A, InstrumentType.CRSP_PORTFOLIO_1926),
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_CN),
    ):
        with pytest.raises(ValueError, match="ILLEGAL_MARKET_INSTRUMENT_PAIR"):
            CapacityCandidateAsset(
                asset_uid=301,
                symbol="BAD_PAIR",
                market_id=bad_mkt,
                instrument_type=bad_inst,
                decision_ts_ns=cutoff,
                adv_avail_ts_ns=cutoff - 1,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=cutoff - 1,
                p_mid_primary=100.0,
                r_hat_cons_long=0.01,
                r_hat_cons_short=-0.01,
                adv_21d_nominal=50_000_000.0,
                sigma_daily=0.02,
            )


def test_pass3b_p0_b4_2_p1_b4_4_new_p1_b4_1_p1_b4_new2_p2_b4_new1_2_multiagent_witnesses() -> None:
    """Exact Pass 3B witnesses for C++20/Py bar clocks, globals, crossing, regret & episode atom."""
    import threading

    from mars_titan.v15.tier_b.multiagent_selfplay_env import (
        I64_MAX,
        V15_MA_CAUSALITY_VIOLATION,
        _apportion_shared_fills,
        build_v15_multiagent_library,
    )

    ts0 = 1_700_000_000_000_000_000
    cfg0 = MaStepConfigPy(episode_id=501, step_idx=0, step_ts_ns=ts0, prng_jitter_ppb=0)
    bridge = V15MultiAgentNativeBridge(sanitize_ubsan=False)
    asset0 = MaAssetStatePy(
        asset_uid=1, last_valid_mark_px_i64=100 * PRICE_TICK_SCALE, active_pop_mask=POP_MASK_ALL
    )
    acct0 = _make_account(1_000_000)

    # 1. P0-B4-2 & P2-B4-New4: INT64_MAX config timestamps with absent tape clock & nonzero OFI!
    cfg_max_ts = replace(cfg0, step_ts_ns=I64_MAX, bar_open_ts_ns=I64_MAX, bar_close_ts_ns=I64_MAX)
    bar_max_no_tape = MaBarInputPy(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1000 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        tape_ofi_micro=5 * QTY_MICRO_SCALE,
        tape_avail_ts_ns=None,
        prev_close_avail_ts_ns=I64_MAX,
        adv_avail_ts_ns=I64_MAX,
        sigma_avail_ts_ns=I64_MAX,
    )
    rc_py, _, _, _ = step_multiagent_py(cfg_max_ts, [asset0], [bar_max_no_tape], acct0)
    rc_cpp = bridge.step_multiagent(cfg_max_ts, [asset0], [bar_max_no_tape], acct0)[0]
    assert rc_py == V15_MA_CAUSALITY_VIOLATION and rc_cpp == V15_MA_CAUSALITY_VIOLATION

    # Missing or late prev_close / adv / sigma clocks rejected identically in C++20 & Python!
    for bad_kw in (
        {"prev_close_avail_ts_ns": None},
        {"prev_close_avail_ts_ns": ts0 + 1},
        {"adv_avail_ts_ns": None},
        {"adv_avail_ts_ns": ts0 + 1},
        {"sigma_avail_ts_ns": None},
        {"sigma_avail_ts_ns": ts0 + 1},
    ):
        kw = {
            "prev_close_px_i64": 100 * PRICE_TICK_SCALE,
            "open_px_i64": 100 * PRICE_TICK_SCALE,
            "close_px_i64": 100 * PRICE_TICK_SCALE,
            "adv_micro": 1000 * QTY_MICRO_SCALE,
            "sigma_q32": (20 * Q32_ONE) // 1000,
            "tape_avail_ts_ns": ts0,
            "prev_close_avail_ts_ns": ts0,
            "adv_avail_ts_ns": ts0,
            "sigma_avail_ts_ns": ts0,
        }
        kw.update(bad_kw)
        b_bad = MaBarInputPy(**kw)
        rc_p, _, _, _ = step_multiagent_py(cfg0, [asset0], [b_bad], acct0)
        rc_c = bridge.step_multiagent(cfg0, [asset0], [b_bad], acct0)[0]
        assert rc_p == V15_MA_CAUSALITY_VIOLATION and rc_c == V15_MA_CAUSALITY_VIOLATION, bad_kw

    # Shared-match overlapping bars (step=100, close=200 -> step=150) rejected BEFORE callbacks!
    call_log: list[int] = []

    def _rec_pol(obs: CausalMaObservation) -> list[int]:
        call_log.append(obs.step_ts_ns)
        return [0 for _ in obs.asset_uids]

    lg_clk = SelfPlayLeagueManager()
    lg_clk.register_agent("clk_a", "F5", _rec_pol, frozen=False)
    lg_clk.register_agent("clk_b", "F1", lambda obs: [0 for _ in obs.asset_uids], frozen=False)
    b_t1 = MaBarInputPy(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1000 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        tape_avail_ts_ns=ts0 + 100,
        prev_close_avail_ts_ns=ts0 + 100,
        adv_avail_ts_ns=ts0 + 100,
        sigma_avail_ts_ns=ts0 + 100,
    )
    b_t2 = replace(
        b_t1,
        tape_avail_ts_ns=ts0 + 150,
        prev_close_avail_ts_ns=ts0 + 150,
        adv_avail_ts_ns=ts0 + 150,
        sigma_avail_ts_ns=ts0 + 150,
    )
    with pytest.raises(ValueError, match="Clock violation in shared match"):
        lg_clk.run_causal_match(
            "clk_a",
            "clk_b",
            initial_assets=[asset0],
            initial_account=acct0,
            bar_tape=[
                (ts0 + 100, ts0 + 100, ts0 + 200, [b_t1]),
                (ts0 + 150, ts0 + 150, ts0 + 250, [b_t2]),
            ],
            base_config=replace(cfg0, step_ts_ns=ts0 + 100),
            backend="python",
        )
    assert len(call_log) == 1  # Bar 1 rejected BEFORE invoking policy callback!

    # 2. P1-B4-4: Frozen module-level global mutation caught & non-reconstructible rejected!
    global _PASS3B_MUTABLE_GLOBAL_QTY
    _PASS3B_MUTABLE_GLOBAL_QTY = 1
    lg_g = SelfPlayLeagueManager()
    snap_g = lg_g.register_agent("glob_p", "F1", _pass3b_global_policy, frozen=True)
    try:
        _PASS3B_MUTABLE_GLOBAL_QTY = 2
        with pytest.raises(RuntimeError, match="mutated after registration"):
            SelfPlayLeagueManager._resolve_verified_policy(snap_g)
    finally:
        _PASS3B_MUTABLE_GLOBAL_QTY = 1

    lock = threading.Lock()

    def _unreconstructible_pol(obs: CausalMaObservation) -> list[int]:
        return [0 if lock.locked() else 0 for _ in obs.asset_uids]

    with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
        lg_g.register_agent("lock_p", "F1", _unreconstructible_pol, frozen=True)

    # 3. NEW-P1-B4-1: Opposite +80/-80 at open_px=0 -> zero fills; explicit cap 100 full match!
    qa0, qb0 = _apportion_shared_fills(
        80 * QTY_MICRO_SCALE, -80 * QTY_MICRO_SCALE, 0, 15, exec_px_valid=False
    )
    assert qa0 == 0 and qb0 == 0
    qa_blk, qb_blk = _apportion_shared_fills(
        80 * QTY_MICRO_SCALE, -80 * QTY_MICRO_SCALE, 0, 0x02, exec_px_valid=True
    )
    assert qa_blk == 0 and qb_blk == 0
    # Full 2-bar match with explicit max_part_qty_micro=100 verifying private fills, cash & MM inv!
    b_cap_1 = MaBarInputPy(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=400 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        base_half_spread_ppb=500_000,
        commission_ppb=0,
        tape_ofi_micro=0,
        tape_avail_ts_ns=ts0,
        max_part_qty_micro=100 * QTY_MICRO_SCALE,
        prev_close_avail_ts_ns=ts0,
        adv_avail_ts_ns=ts0,
        sigma_avail_ts_ns=ts0,
    )
    b_cap_2 = replace(
        b_cap_1,
        tape_avail_ts_ns=ts0 + 60_000_000_000,
        prev_close_avail_ts_ns=ts0 + 60_000_000_000,
        adv_avail_ts_ns=ts0 + 60_000_000_000,
        sigma_avail_ts_ns=ts0 + 60_000_000_000,
    )
    seen_a: list[tuple[int, int, int]] = []
    seen_b: list[tuple[int, int, int]] = []

    def _cap_pol_a(obs: CausalMaObservation) -> list[int]:
        seen_a.append(
            (
                obs.agent_qty_micro[0],
                obs.mm_inventory_micro[0],
                obs.nav_femto,
            )
        )
        return [80 * QTY_MICRO_SCALE] if len(seen_a) == 1 else [0]

    def _cap_pol_b(obs: CausalMaObservation) -> list[int]:
        seen_b.append(
            (
                obs.agent_qty_micro[0],
                obs.mm_inventory_micro[0],
                obs.nav_femto,
            )
        )
        return [80 * QTY_MICRO_SCALE] if len(seen_b) == 1 else [0]

    lg_cap = SelfPlayLeagueManager()
    lg_cap.register_agent("cap_a", "F5", _cap_pol_a, frozen=False)
    lg_cap.register_agent("cap_b", "F1", _cap_pol_b, frozen=False)
    lg_cap.run_causal_match(
        "cap_a",
        "cap_b",
        initial_assets=[
            MaAssetStatePy(
                asset_uid=1,
                last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
                active_pop_mask=POP_MASK_MM,
            )
        ],
        initial_account=acct0,
        bar_tape=[
            (ts0, ts0, ts0 + 59_000_000_000, [b_cap_1]),
            (ts0 + 60_000_000_000, ts0 + 60_000_000_000, ts0 + 119_000_000_000, [b_cap_2]),
        ],
        base_config=cfg0,
        pop_mask=POP_MASK_MM,
        backend="python",
    )
    # Bar-2 obs proves exact 50+50==100 private fills, matching NAV debit, & MM inv == -100!
    assert seen_a[1][0] == 50 * QTY_MICRO_SCALE and seen_b[1][0] == 50 * QTY_MICRO_SCALE
    assert seen_a[1][1] == -100 * QTY_MICRO_SCALE and seen_b[1][1] == -100 * QTY_MICRO_SCALE
    assert seen_a[1][2] == seen_b[1][2] < acct0.cash_femto

    # 4. P1-B4-New2: dual_cvar_regret_weights overflow & tie-underflow witnesses
    w_big = dual_cvar_regret_weights(
        torch.tensor([1e308, -1e308], dtype=torch.float64), alpha=0.5, beta=1e308
    )
    assert bool(torch.isfinite(w_big).all())
    assert abs(float(w_big[0].item()) - 1.0 / (1.0 + math.exp(-2.0))) <= 1e-12
    assert abs(float(w_big.sum().item()) - 1.0) <= 1e-12
    w_tie = dual_cvar_regret_weights(
        torch.tensor([1.0, 1.0], dtype=torch.float64), alpha=0.5, beta=1e-320
    )
    assert abs(float(w_tie[0].item()) - 0.5) <= 1e-12 and abs(float(w_tie[1].item()) - 0.5) <= 1e-12

    # 5. P2-B4-New1: Failed start_new_episode preserves prior env state atomically!
    env = MultiAgentMarketEnv(
        [asset0], acct0, base_config=replace(cfg0, episode_id=42), backend="python"
    )
    prev_assets = list(env.assets)
    prev_acct = env.account
    with pytest.raises(ValueError):
        env.start_new_episode(new_episode_id=43, initial_assets=[], initial_account=acct0)
    assert env.base_config.episode_id == 42
    assert env.assets == prev_assets and env.account == prev_acct
    with pytest.raises(ValueError):
        env.start_new_episode(new_episode_id=-1, initial_assets=[asset0], initial_account=acct0)
    assert env.base_config.episode_id == 42
    assert env.assets == prev_assets and env.account == prev_acct

    # 6. P2-B4-New2: Content-addressed shared library path embeds 16-hex source hash!
    so_p = build_v15_multiagent_library(sanitize_ubsan=False)
    assert so_p.exists() and so_p.name.startswith("libv15_multiagent_sim_")
    hex_tag = so_p.stem.split("_")[-1]
    assert len(hex_tag) == 16 and all(c in "0123456789abcdef" for c in hex_tag)


def test_pass3b_new_p0_b4_1_p1_b4_6_new_p1_b4_7_p1_b4_8_ce_b4_2_ce_b4_3_p1_b4_new4_dfl() -> None:
    """Exact Pass 3B witnesses for KKT FP32/FP64, extreme CVaR (CE-B4-2/3, P1-B6-5), & friction."""
    from mars_titan.v15.tier_b.multiagent_selfplay_env import _solve_piecewise_linear_box_eq_1d

    # 1. NEW-P0-B4-1: FP32 1-asset max_weight=gross_cap=1e-9, prev=[8e-8], gate=0.5 MUST fail!
    dfl_tiny = DifferentiableDFLPortfolioLayer(
        market_neutral=False,
        max_weight=1e-9,
        gross_cap=1e-9,
        init_output_gate=0.5,
    )
    with pytest.raises(InfeasiblePortfolioProjectionError):
        dfl_tiny(
            torch.tensor([[[0.0]]], dtype=torch.float32),
            torch.tensor([[[0.0]]], dtype=torch.float32),
            prev_weights=torch.tensor([[8e-8]], dtype=torch.float32),
        )

    # 2. P1-B4-6 & NEW-P1-B4-7 [P0]: FP64 [1e308,1e308,-1e308] -> [0.5, 0.5, 0.0] & finite grad
    z_ext = torch.tensor([1e308, 1e308, -1e308], dtype=torch.float64, requires_grad=True)
    w_ext, _ = _solve_piecewise_linear_box_eq_1d(
        z_ext, 0.0, 1.0, torch.tensor(1.0, dtype=torch.float64)
    )
    (w_ext * torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)).sum().backward()
    assert bool(torch.isfinite(w_ext).all()) and bool(torch.isfinite(z_ext.grad).all())
    assert torch.allclose(w_ext, torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(
        z_ext.grad, torch.tensor([-0.5, 0.5, 0.0], dtype=torch.float64), atol=1e-12
    )

    dfl_ext = DifferentiableDFLPortfolioLayer(
        market_neutral=False, max_weight=1.0, gross_cap=1.0, init_output_gate=1.0
    ).double()
    sc_ext = torch.tensor([[[1e308, 1e308, -1e308]]], dtype=torch.float64, requires_grad=True)
    out_ext = dfl_ext(sc_ext, torch.zeros_like(sc_ext))
    out_ext.weights.sum().backward()
    assert bool(torch.isfinite(out_ext.weights).all()) and bool(torch.isfinite(sc_ext.grad).all())
    assert torch.allclose(
        out_ext.weights, torch.tensor([[[0.5, 0.5, 0.0]]], dtype=torch.float64), atol=1e-12
    )
    assert out_ext.max_box_residual == 0.0 and out_ext.max_gross_residual <= 1e-12

    # 3. P1-B4-8 + CE-B4-2 + CE-B4-3 (#1772/#1776) + P1-B6-5: Exact smooth CVaR & grads
    def _eval_cvar(vals: list[float], p: float, tau: float) -> tuple[float, list[float]]:
        x = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
        y = _envelope_smooth_cvar(x, p_tail=p, tau=tau)
        y.backward()
        assert bool(torch.isfinite(y).all()) and bool(torch.isfinite(x.grad).all())
        assert abs(float(x.grad.sum().item()) - 1.0) <= 1e-9
        return float(y.detach().item()), [float(v) for v in x.grad.detach().tolist()]

    # P1-B4-8: singleton at both tau=1e100 and tau=1e-100 -> exact grad 1.0
    _, g_s1 = _eval_cvar([0.0], 1e-250, 1e100)
    _, g_s2 = _eval_cvar([0.0], 1e-250, 1e-100)
    assert abs(g_s1[0] - 1.0) <= 1e-12 and abs(g_s2[0] - 1.0) <= 1e-12

    # CE-B4-2a: [-1e300,-1e300,-1e300,0] @ (0.2499999999999, 0.01) -> y <= 0.00693148!
    y_ce2a, _ = _eval_cvar([-1e300, -1e300, -1e300, 0.0], 0.2499999999999, 0.01)
    assert y_ce2a <= 0.00693148
    # CE-B4-2b: [0,0] @ (1e-250, 1e-100) -> exact analytical tau*(1 + log(1/p))!
    y_ce2b, _ = _eval_cvar([0.0, 0.0], 1e-250, 1e-100)
    exp_ce2b = 1e-100 * (1.0 + math.log(1.0 / 1e-250))
    assert abs(y_ce2b - exp_ce2b) <= 1e-12 * exp_ce2b

    # CE-B4-3 (#1772/#1776): discrete-atom wide-gap plateaus
    y_ce3a, g_ce3a = _eval_cvar([-1e20, 0.0, 2.0, 4.0], 0.75, 1e-4)
    assert abs(y_ce3a - 2.0) <= 1e-3 and abs(g_ce3a[0]) <= 1e-9
    y_ce3b, g_ce3b = _eval_cvar([-1e20, -1e20, 2.0, 4.0], 0.50, 1e-4)
    assert abs(y_ce3b - 3.0) <= 1e-3 and max(abs(g_ce3b[0]), abs(g_ce3b[1])) <= 1e-9

    # P1-B6-5: near-integer p=0.5-1e-14 + ±1e308 wide-gap spread (zero overflow!)
    y_b6a, _ = _eval_cvar([0.0, 1.1e100], 0.5 - 1e-14, 1.0)
    y_b6b, _ = _eval_cvar([-1.1e100, 0.0], 0.5 - 1e-14, 1.0)
    assert abs(y_b6a - 1.1e100) <= 1e-12 * 1.1e100 and y_b6b <= 1e-6
    y_b6c, g_b6c = _eval_cvar([-1e308, 1e308], 0.5, 1.0)
    assert (
        abs(y_b6c - 1e308) <= 1e-12 * 1e308
        and abs(g_b6c[0]) <= 1e-12
        and abs(g_b6c[1] - 1.0) <= 1e-12
    )
    y_b6d, g_b6d = _eval_cvar([-1e308, -0.9e308, 1e308], 2.0 / 3.0, 1.0)
    assert abs(y_b6d - 0.05e308) <= 1e-12 * 1e308 and abs(g_b6d[0]) <= 1e-12

    # 4. P1-B4-New4: Negative or non-finite friction parameters rejected fail-closed!
    dfl_f = DifferentiableDFLPortfolioLayer().double()
    sc1 = torch.tensor([[[0.1, -0.1]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="NEGATIVE_OR_NONFINITE_FRICTION_COST"):
        dfl_f(sc1, torch.zeros_like(sc1), linear_cost_rate=-0.01)
    with pytest.raises(ValueError, match="NEGATIVE_OR_NONFINITE_FRICTION_COST"):
        dfl_f(sc1, torch.zeros_like(sc1), impact_kappa=-0.001)
    with pytest.raises(ValueError, match="NEGATIVE_OR_NONFINITE_FRICTION_COST"):
        dfl_f(sc1, torch.zeros_like(sc1), linear_cost_rate=float("nan"))


def test_pass3b_p0_b4_4_6_7_p1_b4_15_new_p1_b4_2_4_p1_b4_new3_ledger_witnesses(
    tmp_path: Path,
) -> None:
    """Exact Pass 3B witnesses for TSA profile/OpenSSL interop, early-close/CN_A/H_1W,
    epoch WWZ26 continuity, finite 2**1025 log factor, ticket expiry/freshness, readonly & fsync."""
    import sys
    import time

    from mars_titan.v15.tier_b.preopen_audit_ledger import (
        _OID_ED25519_DER,
        _OID_RSA_SHA256_DER,
        _advance_wwz26_state_log,
        default_horizon_maturity_clocks,
    )

    secret = b"V15_PASS3B_LEDGER_KEY_32BYTES_OK"
    m_sha = hashlib.sha256(b"model_pass3b").hexdigest()
    d_sha = hashlib.sha256(b"dataset_pass3b").hexdigest()

    # 1. P0-B4-4: Independent OpenSSL 3.0.13 `ts -reply` CMS interop + strict TSA profile checks!
    ossl_dir = tmp_path / "ossl_tsa"
    ossl_dir.mkdir()
    tsa_cnf = ossl_dir / "tsa.cnf"
    tsa_cnf.write_text(
        f"""
[req]
distinguished_name = dn
x509_extensions = v3_tsa
prompt = no
[dn]
CN = OpenSSL3IndependentTSA
[v3_tsa]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, timeStamping
[tsa]
default_tsa = tsa_config1
[tsa_config1]
dir = {ossl_dir}
serial = $dir/tsaserial
crypto_device = builtin
signer_cert = $dir/tsa.crt
certs = $dir/tsa.crt
signer_key = $dir/tsa.key
signer_digest = sha256
default_policy = 1.2.3.4.1
digests = sha256
accuracy = secs:1, millisecs:500, microsecs:100
ess_cert_id_alg = sha256
ess_cert_id_chain = no
""",
        encoding="utf-8",
    )
    (ossl_dir / "tsaserial").write_text("01\n", encoding="utf-8")
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(ossl_dir / "tsa.key"),
            "-out",
            str(ossl_dir / "tsa.crt"),
            "-days",
            "365",
            "-config",
            str(tsa_cnf),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "openssl",
            "x509",
            "-in",
            str(ossl_dir / "tsa.crt"),
            "-outform",
            "DER",
            "-out",
            str(ossl_dir / "tsa.der"),
        ],
        check=True,
        capture_output=True,
    )
    ossl_cert_der = (ossl_dir / "tsa.der").read_bytes()
    dig_interop = hashlib.sha256(b"pass3b_openssl3_interop_msg").digest()
    nonce_interop = 987654321012345
    (ossl_dir / "req.tsq").write_bytes(
        build_rfc3161_timestamp_request_der(dig_interop, nonce=nonce_interop)
    )
    subprocess.run(
        [
            "openssl",
            "ts",
            "-reply",
            "-queryfile",
            str(ossl_dir / "req.tsq"),
            "-out",
            str(ossl_dir / "resp.tsr"),
            "-config",
            str(tsa_cnf),
        ],
        check=True,
        capture_output=True,
    )
    ossl_tsr = (ossl_dir / "resp.tsr").read_bytes()
    future_open = int(time.time() * 1e9) + 3_600_000_000_000
    res_ossl = verify_rfc3161_timestamp_response(
        ossl_tsr,
        expected_digest=dig_interop,
        expected_nonce=nonce_interop,
        market_open_ts_ns=future_open,
        trusted_tsa_certs_der=[ossl_cert_der],
    )
    assert res_ossl.ok is True and res_ossl.reason == "VERIFIED_EXTERNAL_TSA"
    assert res_ossl.accuracy_ns == 1_500_100_000

    # Negative TSA profile certs: non-critical EKU and multi-purpose EKU MUST fail closed!
    def _make_ossl_profile_cert(name: str, eku_line: str) -> tuple[bytes, object]:
        d_sub = tmp_path / name
        d_sub.mkdir()
        c_p = d_sub / "c.cnf"
        c_p.write_text(
            f"[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n"
            f"[dn]\nCN={name}\n[v3]\nextendedKeyUsage={eku_line}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(d_sub / "k.key"),
                "-out",
                str(d_sub / "c.crt"),
                "-days",
                "365",
                "-config",
                str(c_p),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "openssl",
                "x509",
                "-in",
                str(d_sub / "c.crt"),
                "-outform",
                "DER",
                "-out",
                str(d_sub / "c.der"),
            ],
            check=True,
            capture_output=True,
        )

        def _sign_f(msg: bytes) -> bytes:
            mp = d_sub / "m.bin"
            sp = d_sub / "s.bin"
            mp.write_bytes(msg)
            subprocess.run(
                [
                    "openssl",
                    "dgst",
                    "-sha256",
                    "-sign",
                    str(d_sub / "k.key"),
                    "-out",
                    str(sp),
                    str(mp),
                ],
                check=True,
                capture_output=True,
            )
            return sp.read_bytes()

        return (d_sub / "c.der").read_bytes(), _sign_f

    now_ns = int(time.time() * 1e9)
    cert_noncrit, sign_noncrit = _make_ossl_profile_cert("noncrit", "timeStamping")
    tsr_noncrit = build_rfc3161_timestamp_response_der(
        digest_bytes=dig_interop,
        nonce=7,
        gen_time_ns=now_ns,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_noncrit,
        signer_fn=sign_noncrit,
    )
    assert (
        verify_rfc3161_timestamp_response(
            tsr_noncrit,
            expected_digest=dig_interop,
            expected_nonce=7,
            market_open_ts_ns=future_open,
            trusted_tsa_certs_der=[cert_noncrit],
        ).reason
        == "TSA_CERT_EKU_NOT_CRITICAL"
    )

    cert_multi, sign_multi = _make_ossl_profile_cert("multi", "critical, timeStamping, serverAuth")
    tsr_multi = build_rfc3161_timestamp_response_der(
        digest_bytes=dig_interop,
        nonce=8,
        gen_time_ns=now_ns,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_multi,
        signer_fn=sign_multi,
    )
    assert (
        verify_rfc3161_timestamp_response(
            tsr_multi,
            expected_digest=dig_interop,
            expected_nonce=8,
            market_open_ts_ns=future_open,
            trusted_tsa_certs_der=[cert_multi],
        ).reason
        == "TSA_CERT_EKU_NOT_SINGLE_PURPOSE"
    )

    # Declared signature algorithm vs SPKI key type mismatch rejected & 4-arg callback receives alg!
    cert_ok, sign_ok = _make_rsa_tsa_cert_der(tmp_path, prefix="p3b_ok")
    tsr_bad_alg = build_rfc3161_timestamp_response_der(
        digest_bytes=dig_interop,
        nonce=9,
        gen_time_ns=now_ns,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_ok,
        signer_fn=sign_ok,
        sig_alg_oid_der=_OID_ED25519_DER,
    )
    assert (
        verify_rfc3161_timestamp_response(
            tsr_bad_alg,
            expected_digest=dig_interop,
            expected_nonce=9,
            market_open_ts_ns=future_open,
            trusted_tsa_certs_der=[cert_ok],
        ).reason
        == "TSA_SIG_ALG_KEY_TYPE_MISMATCH"
    )

    seen_algs: list[bytes] = []

    def _alg_aware_verifier(msg: bytes, sig: bytes, cert: bytes, sig_alg_oid: bytes) -> bool:
        seen_algs.append(sig_alg_oid)
        return (
            sig_alg_oid == _OID_RSA_SHA256_DER and len(sig) > 0 and len(msg) > 0 and len(cert) > 0
        )

    tsr_ok = build_rfc3161_timestamp_response_der(
        digest_bytes=dig_interop,
        nonce=10,
        gen_time_ns=now_ns,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=cert_ok,
        signer_fn=sign_ok,
    )
    assert verify_rfc3161_timestamp_response(
        tsr_ok,
        expected_digest=dig_interop,
        expected_nonce=10,
        market_open_ts_ns=future_open,
        trusted_tsa_certs_der=[cert_ok],
        signature_verifier=_alg_aware_verifier,
    ).ok
    assert seen_algs == [_OID_RSA_SHA256_DER]

    # Envelope authenticated_record check rejects tampered model/dataset/seq/record_kind!
    d_jun = _date_to_epoch_day(dt.date(2023, 6, 5))
    o_jun = session_open_ts_ns(MarketId.US_EQ, d_jun)
    c_jun = session_close_ts_ns(MarketId.US_EQ, d_jun)
    l_env = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    r_env = l_env.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_jun - 60_000_000_000,
            market_open_ts_ns=o_jun,
            market_close_ts_ns=c_jun,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
        )
    )
    env_t = l_env.export_timestamp_envelope(0)
    env_t["model_sha256"] = hashlib.sha256(b"forged_display_model").hexdigest()
    body_c = {k: v for k, v in env_t.items() if k != "envelope_sha256"}
    env_t["envelope_sha256"] = hashlib.sha256(
        json.dumps(body_c, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    ok_e, reason_e = verify_timestamp_envelope(env_t, authenticated_record=r_env)
    assert (not ok_e) and reason_e == "ENVELOPE_MODEL_SHA256_MISMATCH"

    # 2. P0-B4-6: NYSE early close 2023-11-24 (H_4H unavailable!), CN_A H_4H = 15:00 CST, H_1W 7d!
    bf_day = _date_to_epoch_day(dt.date(2023, 11, 24))
    o_bf = session_open_ts_ns(MarketId.US_EQ, bf_day)
    c_bf = session_close_ts_ns(MarketId.US_EQ, bf_day)
    clks_bf = default_horizon_maturity_clocks(o_bf, c_bf, market_id=MarketId.US_EQ)
    assert clks_bf[HorizonId.H_4H] is None  # Only 210 active minutes (09:30-13:00 ET)!
    with pytest.raises(LedgerClockError, match="UNAVAILABLE_HORIZON_MATURITY_FORBIDDEN"):
        bad_clks = dict(clks_bf)
        bad_clks[HorizonId.H_4H] = o_bf + 240 * 60_000_000_000
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_bf - 60_000_000_000,
            market_open_ts_ns=o_bf,
            market_close_ts_ns=c_bf,
            horizon_predictions=_make_12_horizon_preds(),
            horizon_matured_ts_ns=bad_clks,
            weights={1: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
        )
    l_bf = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    r_bf = l_bf.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_bf - 60_000_000_000,
            market_open_ts_ns=o_bf,
            market_close_ts_ns=c_bf,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
        )
    )
    assert l_bf.verify_chain().ok is True
    assert (
        HorizonId.H_4H
        not in l_bf.overdue_unrevealed_horizons(c_bf + 3_600_000_000_000)[r_bf.chain_hash]
    )
    with pytest.raises(PrematureRevealError, match="UNAVAILABLE_HORIZON_REVEAL_FORBIDDEN"):
        l_bf.reveal_post_close(
            target_commit_chain_hash=r_bf.chain_hash,
            reveal_ts_ns=c_bf + 3_600_000_000_000,
            realized_horizon_returns={HorizonId.H_4H: 0.01},
            realized_portfolio_return=0.01,
        )

    # CN_A H_4H = 15:00 CST (exact market close = 240 active min across lunch break, NOT 13:30!)
    cn_day = _date_to_epoch_day(dt.date(2023, 6, 5))
    o_cn = session_open_ts_ns(MarketId.CN_A, cn_day)
    c_cn = session_close_ts_ns(MarketId.CN_A, cn_day)
    clks_cn = default_horizon_maturity_clocks(o_cn, c_cn, market_id=MarketId.CN_A)
    assert clks_cn[HorizonId.H_4H] == c_cn
    assert clks_cn[HorizonId.H_4H] == o_cn + 330 * 60_000_000_000  # 09:30 -> 15:00 CST!

    # Equity H_1W uses Tier A exact 7 civil days rolled forward (2023-05-25 -> 2023-06-01!)
    thu_may25 = _date_to_epoch_day(dt.date(2023, 5, 25))
    thu_jun01 = _date_to_epoch_day(dt.date(2023, 6, 1))
    clks_w = default_horizon_maturity_clocks(
        session_open_ts_ns(MarketId.US_EQ, thu_may25),
        session_close_ts_ns(MarketId.US_EQ, thu_may25),
        market_id=MarketId.US_EQ,
    )
    assert clks_w[HorizonId.H_1W] == session_close_ts_ns(MarketId.US_EQ, thu_jun01)

    # 3. P0-B4-7: Commit A & B in epoch 0 before either scores; A scores e=+inf, then B scores e=1
    #    -> B MUST inherit A's rejected absorbing_inf state (NO erasure!), replay & reload match!
    d1 = _date_to_epoch_day(dt.date(2023, 6, 5))
    d2 = _date_to_epoch_day(dt.date(2023, 6, 6))
    o1, c1 = session_open_ts_ns(MarketId.US_EQ, d1), session_close_ts_ns(MarketId.US_EQ, d1)
    o2, c2 = session_open_ts_ns(MarketId.US_EQ, d2), session_close_ts_ns(MarketId.US_EQ, d2)
    l_ep = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    rec_a = l_ep.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o1 - 60_000_000_000,
            market_open_ts_ns=o1,
            market_close_ts_ns=c1,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            var_loss_forecast=0.01,
            es_loss_forecast=0.01,  # Boundary VaR == ES -> breach produces true e = +inf!
            wwz26_gamma=0.25,
        )
    )
    rec_b = l_ep.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o1 - 30_000_000_000,  # Committed BEFORE A scores!
            market_open_ts_ns=o2,
            market_close_ts_ns=c2,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            var_loss_forecast=0.01,
            es_loss_forecast=0.02,
            wwz26_gamma=0.0,  # e = 1.0!
        )
    )
    _, rev_a = l_ep.reveal_post_close(
        target_commit_chain_hash=rec_a.chain_hash,
        reveal_ts_ns=c1 + 60_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: -0.05},
        realized_portfolio_return=-0.05,
    )
    assert rev_a.updated_wwz26_state.absorbing_inf is True and rev_a.updated_wwz26_state.rejected
    _, rev_b = l_ep.reveal_post_close(
        target_commit_chain_hash=rec_b.chain_hash,
        reveal_ts_ns=c2 + 60_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: 0.01},
        realized_portfolio_return=0.01,
    )
    assert rev_b.updated_wwz26_state.absorbing_inf is True
    assert rev_b.updated_wwz26_state.rejected is True
    assert rev_b.updated_wwz26_state.n_active_bets == 2
    assert l_ep.verify_chain().ok is True
    ep_path = tmp_path / "epoch_wwz.jsonl"
    l_ep.write_jsonl(ep_path)
    l_ep_reloaded = PreOpenCryptographicAuditLedger.load_jsonl(ep_path, hmac_secret_key=secret)
    assert l_ep_reloaded.active_wwz26_state is not None
    assert l_ep_reloaded.active_wwz26_state.rejected is True
    assert l_ep_reloaded.active_wwz26_state.absorbing_inf is True
    assert l_ep_reloaded.active_wwz26_state.n_active_bets == 2

    # 4. P1-B4-15: Finite 2**1025 factor stays absorbing_inf=False & wealth through DBL_MAX!
    from mars_titan.v15.stats.certification_v15 import _wwz26_e_value_and_log

    _, log_e_big = _wwz26_e_value_and_log(1.0, 0.0, 2.0**-1022, p_tail=0.125, gamma=1.0)
    assert abs(log_e_big - 710.4758600739439) <= 1e-10
    st_big = _advance_wwz26_state_log(WWZ26AuditState(p_tail=0.125), log_e_big)
    assert st_big.absorbing_inf is False and st_big.rejected is True
    assert abs(st_big.log_wealth - log_e_big) <= 1e-10
    # Subsequent e=0 still absorbs to zero because 2**1025 is mathematically FINITE!
    st_big_zero = _advance_wwz26_state_log(st_big, -math.inf)
    assert st_big_zero.absorbing_zero is True and st_big_zero.wealth == 0.0
    # log_wealth=691, e=1 -> exact exp(691) = 1.2516604178166148e+300 (NOT clamped at 1e300!)
    st_691 = _advance_wwz26_state(
        WWZ26AuditState(wealth=math.exp(691.0), log_wealth=691.0, n_active_bets=5, rejected=True),
        1.0,
    )
    assert st_691.absorbing_inf is False
    assert abs(st_691.wealth - math.exp(691.0)) <= 1e-12 * math.exp(691.0)
    assert st_691.wealth > 1.25e300 and st_691.wealth <= sys.float_info.max

    # 5. NEW-P1-B4-2: Expired & stale-quote ALLOW_EXECUTE tickets reported non-executable!
    d_tkt = _date_to_epoch_day(dt.date(2023, 11, 15))
    o_tkt = session_open_ts_ns(MarketId.US_EQ, d_tkt)
    c_tkt = session_close_ts_ns(MarketId.US_EQ, d_tkt)
    golden_t = build_golden_v1_ticket()
    tkt_exp = replace(
        golden_t,
        asset_uid=101,
        market_id=MarketId.US_EQ,
        execution_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=o_tkt - 120_000_000_000,
        expires_at_ts_ns=o_tkt - 1,  # Expired 1ns BEFORE market_open_ts_ns!
        verdict=PermissibilityVerdict.ALLOW_EXECUTE,
        indifference_bounds=replace(golden_t.indifference_bounds, side=1, q_max=100.0),
        maturity_audit=replace(
            golden_t.maturity_audit,
            max_input_pub_ns=o_tkt - 120_000_000_000,
            max_mem_mat_ns=o_tkt - 120_000_000_000,
            exp_forecast_mat_ns=c_tkt,
        ),
        quote_seq_primary=55,
        key_id=bytes(range(16)),
        sig_alg_id=SigAlgId.HMAC_SHA256,
    )
    l_tkt = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    r_exp = l_tkt.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_tkt - 60_000_000_000,
            market_open_ts_ns=o_tkt,
            market_close_ts_ns=c_tkt,
            horizon_predictions=_make_12_horizon_preds(),
            weights={101: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            mt15_tickets=(tkt_exp,),
        )
    )
    assert r_exp.has_mt15_tickets is True
    assert r_exp.has_executable_mt15_tickets is False  # Expired at market_open_ts_ns!
    assert l_tkt.verify_chain().ok is True

    # Fresh ticket with STALE live_primary_quote_seq -> non-executable; fresh -> executable!
    tkt_fresh = replace(tkt_exp, expires_at_ts_ns=o_tkt + 60_000_000_000)
    l_stale = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    r_stale = l_stale.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_tkt - 60_000_000_000,
            market_open_ts_ns=o_tkt,
            market_close_ts_ns=c_tkt,
            horizon_predictions=_make_12_horizon_preds(),
            weights={101: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            mt15_tickets=(tkt_fresh,),
            live_primary_quote_seq_by_asset={101: 56},  # Stale vs bound 55!
        )
    )
    assert r_stale.has_mt15_tickets is True and r_stale.has_executable_mt15_tickets is False
    assert l_stale.verify_chain().ok is True

    l_fresh = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    r_fresh = l_fresh.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_tkt - 60_000_000_000,
            market_open_ts_ns=o_tkt,
            market_close_ts_ns=c_tkt,
            horizon_predictions=_make_12_horizon_preds(),
            weights={101: 0.1},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            mt15_tickets=(tkt_fresh,),
            live_primary_quote_seq_by_asset={101: 55},
        )
    )
    assert r_fresh.has_mt15_tickets is True and r_fresh.has_executable_mt15_tickets is True
    assert l_fresh.verify_chain().ok is True

    # 6. NEW-P1-B4-4 & P1-B4-New3: Read-only handle immutable records + write_jsonl blocked +
    #    empty file fails closed unless allow_empty_genesis=True!
    bad_p = tmp_path / "ro_tampered.jsonl"
    l_ep.write_jsonl(bad_p)
    raw_lines = bad_p.read_text(encoding="utf-8").splitlines()
    obj0 = json.loads(raw_lines[0])
    obj0["model_sha256"] = hashlib.sha256(b"corrupt").hexdigest()
    raw_lines[0] = json.dumps(obj0)
    bad_p.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    ro = PreOpenCryptographicAuditLedger.load_jsonl(
        bad_p, hmac_secret_key=secret, allow_unverified_readonly=True
    )
    assert ro.read_only is True and isinstance(ro.records, tuple)
    with pytest.raises(PermissionError, match="READONLY_INVALID_LEDGER"):
        ro.write_jsonl(bad_p)

    empty_p = tmp_path / "empty_truncated.jsonl"
    empty_p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="EMPTY_LEDGER_FILE_FORBIDDEN"):
        PreOpenCryptographicAuditLedger.load_jsonl(empty_p, hmac_secret_key=secret)
    gen_ok = PreOpenCryptographicAuditLedger.load_jsonl(
        empty_p, hmac_secret_key=secret, allow_empty_genesis=True
    )
    assert len(gen_ok.records) == 0


def test_pass3b_p0_b4_new1_p1_b4_14_new_p1_b4_3_p2_b4_new3_ood_witnesses() -> None:
    """Exact Pass 3B witnesses: OOD attestation gate, explicit session calendar, overlap parity,
    and strict integer ltt_max_block_rows."""
    m_sha = hashlib.sha256(b"pass3b_ood_model").hexdigest()

    # 1. P2-B4-New3: bool & float rejected for ltt_max_block_rows!
    with pytest.raises(TypeError, match="ltt_max_block_rows"):
        CrossMarketOODDegradationAudit(ltt_max_block_rows=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ltt_max_block_rows"):
        CrossMarketOODDegradationAudit(ltt_max_block_rows=2.9)  # type: ignore[arg-type]

    # 2. P1-B4-14: Explicit session_ids CANNOT smuggle weekend/holiday rows OR split 1 session!
    fri_day = _date_to_epoch_day(dt.date(2023, 11, 10))
    mon_day = _date_to_epoch_day(dt.date(2023, 11, 13))
    o_fri = session_open_ts_ns(MarketId.US_EQ, fri_day)
    o_mon = session_open_ts_ns(MarketId.US_EQ, mon_day)
    s_wknd = np.array([o_fri, o_fri + NS_PER_DAY, o_fri + 2 * NS_PER_DAY, o_mon], dtype=np.int64)
    m_wknd = s_wknd + 3_600_000_000_000
    aud_cal = CrossMarketOODDegradationAudit(
        ltt_block_size=4,
        ltt_embargo_gap=2,
        independence_assumption_attestation=_PASS3B_ATTESTATION,
    )
    for explicit_ids in (None, np.array([0, 1, 2, 3], dtype=np.int64)):
        with pytest.raises(ValueError, match="NON_EXCHANGE_SESSION_ROW"):
            aud_cal.evaluate_transfer(
                model_sha256=m_sha,
                source_market=MarketId.CN_A,
                target_market=MarketId.US_EQ,
                confidence_scores=np.full(4, 0.9),
                realized_returns=np.zeros(4),
                var_loss_forecasts=np.full(4, 0.01),
                es_loss_forecasts=np.full(4, 0.02),
                start_ts_ns=s_wknd,
                matured_ts_ns=m_wknd,
                n_cal_steps=1,
                session_ids=explicit_ids,
            )
    # Splitting a single valid trading day into conflicting explicit session_ids MUST fail!
    s_split = np.array([o_fri, o_fri + 60_000_000_000, o_mon], dtype=np.int64)
    with pytest.raises(ValueError, match="SESSION_IDS_EXCHANGE_CALENDAR_MISMATCH"):
        aud_cal.evaluate_transfer(
            model_sha256=m_sha,
            source_market=MarketId.CN_A,
            target_market=MarketId.US_EQ,
            confidence_scores=np.full(3, 0.9),
            realized_returns=np.zeros(3),
            var_loss_forecasts=np.full(3, 0.01),
            es_loss_forecasts=np.full(3, 0.02),
            start_ts_ns=s_split,
            matured_ts_ns=s_split + 30_000_000_000,
            n_cal_steps=1,
            session_ids=np.array([0, 1, 2], dtype=np.int64),
        )

    # 3. P0-B4-New1 & NEW-P1-B4-3: Unattested vs attested + overlapping [0,1,4]->[3,4,5] parity!
    rng = np.random.default_rng(202633)
    n_cal, emb = 780, 2
    s_cal, m_cal = _make_exchange_sessions(MarketId.CRYPTO_24X7, dt.date(2021, 1, 1), n_cal + emb)
    ev_base = int(s_cal[-1]) + NS_PER_DAY
    # Exact Astra overlap witness: relative eval starts [0, 1, 4], maturities [3, 4, 5]!
    s_ev = np.array(
        [ev_base + 0 * NS_PER_DAY, ev_base + 1 * NS_PER_DAY, ev_base + 4 * NS_PER_DAY],
        dtype=np.int64,
    )
    m_ev = np.array(
        [ev_base + 3 * NS_PER_DAY, ev_base + 4 * NS_PER_DAY, ev_base + 5 * NS_PER_DAY],
        dtype=np.int64,
    )
    s_all = np.concatenate([s_cal, s_ev])
    m_all = np.concatenate([m_cal, m_ev])
    n_tot = s_all.size
    conf = np.where(rng.random(n_tot) > 0.25, 0.90, 0.20)
    rets = np.zeros(n_tot, dtype=np.float64)
    for t in range(n_cal + emb):
        rets[t] = rng.normal(0.002, 0.002) if conf[t] >= 0.80 else rng.normal(-0.02, 0.02)
    # Row 0 abstains; row 1 takes exp=1.0 and suffers -0.05 (e=20.75); row 2 latches!
    ev0 = n_cal + emb
    conf[ev0 + 0], rets[ev0 + 0] = 0.10, -0.05
    conf[ev0 + 1], rets[ev0 + 1] = 0.95, -0.05
    conf[ev0 + 2], rets[ev0 + 2] = 0.95, 0.005
    var_f = np.full(n_tot, 0.01, dtype=np.float64)
    es_f = np.full(n_tot, 0.02, dtype=np.float64)

    # Unattested audit: certification_valid=False -> 0 exposure & graceful_degradation_passed=False!
    aud_unatt = CrossMarketOODDegradationAudit(
        ltt_alpha=0.15,
        ltt_delta=0.10,
        ltt_block_size=4,
        ltt_embargo_gap=emb,
        wwz_p_tail=0.05,
        wwz_delta=0.05,
        wwz_gamma=0.25,
    )
    rep_unatt = aud_unatt.evaluate_transfer(
        model_sha256=m_sha,
        source_market=MarketId.US_EQ,
        target_market=MarketId.CRYPTO_24X7,
        confidence_scores=conf,
        realized_returns=rets,
        var_loss_forecasts=var_f,
        es_loss_forecasts=es_f,
        start_ts_ns=s_all,
        matured_ts_ns=m_all,
        n_cal_steps=n_cal,
        candidate_thresholds=np.array([0.50, 0.80]),
    )
    assert rep_unatt.ltt_certification_valid is False
    assert rep_unatt.mean_guarded_exposure == 0.0
    assert rep_unatt.graceful_degradation_passed is False

    # Attested audit: online & reported backtest BOTH book exact row 1 (e=20.75) and reject!
    aud_att = CrossMarketOODDegradationAudit(
        ltt_alpha=0.15,
        ltt_delta=0.10,
        ltt_block_size=4,
        ltt_embargo_gap=emb,
        wwz_p_tail=0.05,
        wwz_delta=0.05,
        wwz_gamma=0.25,
        independence_assumption_attestation=_PASS3B_ATTESTATION,
    )
    rep_att = aud_att.evaluate_transfer(
        model_sha256=m_sha,
        source_market=MarketId.US_EQ,
        target_market=MarketId.CRYPTO_24X7,
        confidence_scores=conf,
        realized_returns=rets,
        var_loss_forecasts=var_f,
        es_loss_forecasts=es_f,
        start_ts_ns=s_all,
        matured_ts_ns=m_all,
        n_cal_steps=n_cal,
        candidate_thresholds=np.array([0.50, 0.80]),
    )
    assert rep_att.ltt_certification_valid is True
    assert rep_att.guarded_exposure_trajectory[0] == 0.0
    assert rep_att.guarded_exposure_trajectory[1] == 1.0
    assert rep_att.guarded_exposure_trajectory[2] == 0.0
    assert rep_att.online_wwz_latched_rejection_step == 2
    assert rep_att.online_wwz_guarded_state is not None
    assert rep_att.wwz26_guarded.rejected is True
    assert rep_att.online_wwz_guarded_state.rejected is True
    assert (
        rep_att.wwz26_guarded.n_active_bets == rep_att.online_wwz_guarded_state.n_active_bets == 1
    )
    assert abs(rep_att.wwz26_guarded.final_wealth - 20.75) <= 1e-9
    assert abs(rep_att.online_wwz_guarded_state.wealth - 20.75) <= 1e-9


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    y_exp=st.sampled_from([-18, -16, -12, -8, -4, -1]),
    aum=st.sampled_from([10_000.0, 100_000.0, 1_000_000.0]),
    cap_frac=st.sampled_from([0.55, 0.75, 1.0]),
    n_assets=st.integers(min_value=2, max_value=4),
)
def test_prop_pass3b_p0_b4_1_waterfilling_ultra_tiny_impact_full_deployment(
    y_exp: int, aum: float, cap_frac: float, n_assets: int
) -> None:
    """#1694 Property (P0-B4-1): Interval-relative concave water-filling preserves AUM & deploys."""
    y_val = 10.0**y_exp
    cutoff = 1_700_000_000_000_000_000
    router = CapacityAwareLiquidityRouter(max_single_weight=cap_frac)
    cands = [
        CapacityCandidateAsset(
            asset_uid=10 + k,
            symbol=f"WF_{k}",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=cutoff,
            adv_avail_ts_ns=cutoff - 1,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=cutoff - 1,
            p_mid_primary=100.0,
            r_hat_cons_long=0.005 + 1e-6 * k,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=1e12,
            sigma_daily=0.02,
            c_entry_spread=0.00005,
            c_exit_spread=0.00005,
            c_fixed_fee=0.0,
            y_impact=y_val,
            eta_quad=0.0,
            phi_max=0.10,
            q_risk_cap=cap_frac * aum,
            stock_borrow_rate_annual=0.0,
            stock_borrow_avail_ts_ns=cutoff - 1,
        )
        for k in range(n_assets)
    ]
    res = router.route_capital(cands, target_aum_base=aum)
    assert res.total_routed_notional_base <= aum * (1.0 + 1e-12)
    assert res.total_routed_notional_base >= aum * (1.0 - 1e-8)
    for d in res.assessments:
        assert 0.0 <= d.routed_notional_base <= cap_frac * aum * (1.0 + 1e-12)


@settings(max_examples=35, derandomize=True, deadline=None, database=None)
@given(
    case_kind=st.sampled_from(["singleton", "ce_b4_2", "ce_b4_3_k1", "ce_b4_3_k2", "near_int"]),
    p_tail=st.sampled_from([1e-250, 0.2499999999999, 0.5 - 1e-14, 0.5, 0.75]),
    tau=st.sampled_from([1e-100, 1e-4, 0.01, 1.0, 1e100]),
)
def test_prop_pass3b_smooth_cvar_independent_upper_bound_and_simplex_grad(
    case_kind: str, p_tail: float, tau: float
) -> None:
    """#1694 Property (P1-B4-8, CE-B4-2, CE-B4-3, P1-B6-5): Finite CVaR <= F(eta) & simplex grad."""
    if case_kind == "singleton":
        vals = [0.0]
    elif case_kind == "ce_b4_2":
        vals = [-1e300, -1e300, -1e300, 0.0]
    elif case_kind == "ce_b4_3_k1":
        vals = [-1e20, 0.0, 2.0, 4.0]
    elif case_kind == "ce_b4_3_k2":
        vals = [-1e20, -1e20, 2.0, 4.0]
    else:
        vals = [-1.1e100, 0.0]
    x = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
    y = _envelope_smooth_cvar(x, p_tail=p_tail, tau=tau)
    y.backward()
    assert bool(torch.isfinite(y).all()) and bool(torch.isfinite(x.grad).all())
    assert bool((x.grad >= -1e-12).all())
    assert abs(float(x.grad.sum().item()) - 1.0) <= 1e-9
    # Independent upper-bound check: for eta=max(x), F(max(x)) <= max(x) + (tau/p)*log(2)
    # when tau/p is finite; always y >= empirical mean(x) - 1e-9 * max(1, |y|)!
    x_max = max(vals)
    if tau <= 1.0 and p_tail >= 0.1:
        ub = x_max + (tau / p_tail) * math.log(2.0) + 1e-6 * max(1.0, abs(x_max))
        assert float(y.detach().item()) <= ub


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    scale_exp=st.sampled_from([0, 50, 150, 307]),
    neg_exp=st.sampled_from([0, 50, 150, 307]),
    tgt=st.sampled_from([0.25, 0.5, 1.0, 1.75]),
)
def test_prop_pass3b_kkt_extreme_spread_finite_forward_and_backward(
    scale_exp: int, neg_exp: int, tgt: float
) -> None:
    """#1694 Property (P1-B4-6, NEW-P1-B4-7): Extreme spread [1e307,1e307,-1e307] never NaNs."""
    from mars_titan.v15.tier_b.multiagent_selfplay_env import _solve_piecewise_linear_box_eq_1d

    hi = float(10**scale_exp)
    lo = -float(10**neg_exp)
    z = torch.tensor([hi, hi, lo], dtype=torch.float64, requires_grad=True)
    w, _ = _solve_piecewise_linear_box_eq_1d(z, 0.0, 1.0, torch.tensor(tgt, dtype=torch.float64))
    (w * torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)).sum().backward()
    assert bool(torch.isfinite(w).all()) and bool(torch.isfinite(z.grad).all())
    assert bool((w >= -1e-12).all()) and bool((w <= 1.0 + 1e-12).all())
    assert abs(float(w.sum().item()) - tgt) <= 1e-9


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    es_exp=st.sampled_from([-1022, -800, -400, -50, -5]),
    lw_base=st.sampled_from([0.0, 680.0, 691.0, 709.0]),
)
def test_prop_pass3b_wwz26_exact_log_factor_and_dblmax_wealth(es_exp: int, lw_base: float) -> None:
    """#1694 Property (P1-B4-15): Finite log factor stays non-absorbing & wealth <= DBL_MAX."""
    import sys

    from mars_titan.v15.stats.certification_v15 import _wwz26_e_value_and_log
    from mars_titan.v15.tier_b.preopen_audit_ledger import _advance_wwz26_state_log

    _, log_e = _wwz26_e_value_and_log(1.0, 0.0, 2.0**es_exp, p_tail=0.125, gamma=1.0)
    assert math.isfinite(log_e)
    st0 = WWZ26AuditState(
        wealth=math.exp(lw_base),
        log_wealth=lw_base,
        n_active_bets=1,
        rejected=lw_base > 3.0,
        p_tail=0.125,
    )
    st1 = _advance_wwz26_state_log(st0, log_e)
    assert st1.absorbing_inf is False and st1.absorbing_zero is False
    assert math.isfinite(st1.wealth) and 0.0 <= st1.wealth <= sys.float_info.max
    assert abs(st1.log_wealth - (lw_base + log_e)) <= 1e-9 * max(1.0, abs(lw_base + log_e))
    # Identity factor e=1 preserves exact representable math.exp(lw_base) up to DBL_MAX!
    st_id = _advance_wwz26_state(st0, 1.0)
    assert st_id.absorbing_inf is False
    assert abs(st_id.wealth - math.exp(lw_base)) <= 1e-12 * math.exp(lw_base)


# ===========================================================================
# GROUP J: Pass 4B-B4 Closure Witnesses (8 P0 + 13 P1 + 4 P2) + #1694 Hypothesis
# ===========================================================================
def test_pass4b_p0_b4_1_capacity_pure_quadratic_and_mixed_extremes() -> None:
    """P0-B4-1: Pure quadratic a=1e-200 ($75k/$75k cap, $100k AUM) yields exact [$50k, $50k]."""
    ts = 1_700_000_000_000_000_000
    router = CapacityAwareLiquidityRouter(
        min_safety_margin=1.0,
        max_single_weight=0.75,
    )
    cands = [
        CapacityCandidateAsset(
            asset_uid=uid,
            symbol=f"Q_{uid}",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=ts,
            adv_avail_ts_ns=ts - 1,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=ts - 1,
            p_mid_primary=100.0,
            r_hat_cons_long=0.005,
            r_hat_cons_short=-0.01,
            adv_21d_nominal=1e12,
            sigma_daily=0.02,
            c_entry_spread=0.0,
            c_exit_spread=0.0,
            c_fixed_fee=0.0,
            holding_years=5.0 / 365.0,
            y_impact=0.0,
            eta_quad=1e-188,
        )
        for uid in (1, 2)
    ]
    res = router.route_capital(cands, target_aum_base=100_000.0)
    qs = [a.routed_notional_base for a in res.assessments]
    assert all(abs(q - 50_000.0) <= 1e-6 for q in qs), f"Expected [$50k, $50k], got {qs}"
    assert math.fsum(qs) <= 100_000.0 and abs(math.fsum(qs) - 100_000.0) <= 1e-6


def test_pass4b_multiagent_env_clocks_live_class_admissibility_cross_mark_and_reset() -> None:
    """Pass 4B witnesses for P0-B4-2, P1-B4-4, NEW-P1-B4-1, P1-B4-New6, P2-B4-New1, P2-B4-New2."""
    from concurrent.futures import ThreadPoolExecutor

    from mars_titan.v15.tier_b.multiagent_selfplay_env import (
        I64_MIN,
        TRAD_BIT_BUY_EXEC,
        build_v15_multiagent_library,
    )

    # 1. P0-B4-2: INT64_MIN tape_avail_ts_ns & inverted close < open rejected BEFORE callbacks!
    called = False

    def _spy_pol(obs: CausalMaObservation) -> list[int]:
        nonlocal called
        called = True
        return [0]

    a0 = MaAssetStatePy(asset_uid=1, last_valid_mark_px_i64=100 * PRICE_TICK_SCALE)
    acc0 = _make_account(1_000_000)
    cfg0 = MaStepConfigPy(episode_id=601, step_idx=0, step_ts_ns=100, prng_jitter_ppb=0)
    bar_sentinel = MaBarInputPy(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1000 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        tape_ofi_micro=17,
        tape_avail_ts_ns=I64_MIN,
        prev_close_avail_ts_ns=100,
        adv_avail_ts_ns=100,
        sigma_avail_ts_ns=100,
    )
    lg = SelfPlayLeagueManager(seed=42)
    lg.register_agent("spy_a", "F5", _spy_pol, frozen=False)
    lg.register_agent("spy_b", "F1", lambda obs: [0], frozen=False)
    with pytest.raises(ValueError, match="INT64_MIN|sentinel|Causal"):
        lg.run_causal_match(
            "spy_a",
            "spy_b",
            initial_assets=[a0],
            initial_account=acc0,
            bar_tape=[(100, 100, 200, [bar_sentinel])],
            base_config=cfg0,
            backend="python",
        )
    assert called is False

    bar_ok = replace(bar_sentinel, tape_avail_ts_ns=100)
    with pytest.raises(ValueError, match="bar_close_ts_ns"):
        lg.run_causal_match(
            "spy_a",
            "spy_b",
            initial_assets=[a0],
            initial_account=acc0,
            bar_tape=[(100, 100, 99, [bar_ok])],
            base_config=cfg0,
            backend="python",
        )
    assert called is False

    # 2. P1-B4-4: Frozen policy reading live Settings.quantity class attribute rejected!
    class _Settings:
        quantity = 1

    def _class_reader_pol(obs: CausalMaObservation) -> list[int]:
        return [_Settings.quantity]

    lg_cls = SelfPlayLeagueManager(seed=43)
    with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
        lg_cls.register_agent("cls_p", "F1", _class_reader_pol, frozen=True)

    # 3. NEW-P1-B4-1: Forbidden -80 sell on buy-only bar must NOT cancel permitted +80 buy!
    bar_buy_only = MaBarInputPy(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1000 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        commission_ppb=0,
        base_half_spread_ppb=0,
        tape_avail_ts_ns=100,
        prev_close_avail_ts_ns=100,
        adv_avail_ts_ns=100,
        sigma_avail_ts_ns=100,
        max_part_qty_micro=100,
        bar_tradability_bits=TRAD_BIT_BUY_EXEC,
    )
    a_nopop = MaAssetStatePy(
        asset_uid=7,
        last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
        active_pop_mask=0,
    )
    lg_adm = SelfPlayLeagueManager(seed=44)
    lg_adm.register_agent("buy80", "F5", lambda obs: [80], frozen=False)
    lg_adm.register_agent("sell80", "F1", lambda obs: [-80], frozen=False)
    # Rise close by $10 so buyer +80 gains +80 * $10 and forbidden seller stays flat (0 PnL)!
    bar_buy_gain = replace(bar_buy_only, close_px_i64=110 * PRICE_TICK_SCALE)
    rec_adm = lg_adm.run_causal_match(
        "buy80",
        "sell80",
        initial_assets=[a_nopop],
        initial_account=acc0,
        bar_tape=[(100, 100, 200, [bar_buy_gain])],
        base_config=replace(cfg0, ow_lambda_q32=0),
        pop_mask=0,
        backend="python",
    )
    assert rec_adm.learner_net_return > 0.0
    assert rec_adm.opponent_net_return == 0.0

    # 4. P1-B4-New6: Flat start, no mark, $100 open, close=0, +1/-1 internal cross -> 0 PnL!
    a_nomark = MaAssetStatePy(
        asset_uid=8,
        anchor_px_i64=0,
        peak_px_i64=0,
        last_valid_mark_px_i64=0,
        active_pop_mask=0,
    )
    bar_cross = MaBarInputPy(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=0,
        adv_micro=1000 * QTY_MICRO_SCALE,
        sigma_q32=(20 * Q32_ONE) // 1000,
        commission_ppb=0,
        base_half_spread_ppb=0,
        tape_avail_ts_ns=100,
        prev_close_avail_ts_ns=100,
        adv_avail_ts_ns=100,
        sigma_avail_ts_ns=100,
        max_part_qty_micro=100 * QTY_MICRO_SCALE,
    )
    lg_cr = SelfPlayLeagueManager(seed=45)
    lg_cr.register_agent("cr_l", "F5", lambda obs: [QTY_MICRO_SCALE], frozen=False)
    lg_cr.register_agent("cr_o", "F1", lambda obs: [-QTY_MICRO_SCALE], frozen=False)
    rec_cr = lg_cr.run_causal_match(
        "cr_l",
        "cr_o",
        initial_assets=[a_nomark],
        initial_account=acc0,
        bar_tape=[(100, 100, 200, [bar_cross])],
        base_config=replace(cfg0, ow_lambda_q32=0),
        pop_mask=0,
        backend="python",
    )
    assert rec_cr.learner_net_return == 0.0 and rec_cr.opponent_net_return == 0.0

    # 5. P2-B4-New1: Out-of-range asset_uid=2^63 in start_new_episode preserves prior state & ID!
    env = MultiAgentMarketEnv(
        [a0], acc0, base_config=replace(cfg0, episode_id=77), backend="python"
    )
    bad_asset = MaAssetStatePy(asset_uid=(1 << 63))
    with pytest.raises(ValueError, match="INVALID_CHECKPOINT_WIRE_RANGE"):
        env.start_new_episode(new_episode_id=78, initial_assets=[bad_asset], initial_account=acc0)
    assert env.base_config.episode_id == 77
    assert env.assets[0].asset_uid == 1
    # Episode ID 78 was NOT consumed by the failed reset -> valid reset with ID 78 succeeds!
    env.start_new_episode(new_episode_id=78, initial_assets=[a0], initial_account=acc0)
    assert env.base_config.episode_id == 78

    # 6. P2-B4-New2: Concurrent thread builds never collide on staging temp path!
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(build_v15_multiagent_library, sanitize_ubsan=False, force_rebuild=True)
            for _ in range(2)
        ]
        paths = [f.result() for f in futs]
    assert paths[0] == paths[1] and paths[0].exists()


def test_pass4b_dfl_neutrality_disabled_cvar_regret_and_projection_extremes() -> None:
    """Pass 4B witnesses for NEW-P0-B4-1, P1-B4-6/NEW-P1-B4-7, P1-B4-8, P1-B4-New2, P1-B4-New5."""
    # 1. NEW-P0-B4-1: 1-asset neutral FP32 max_weight=1, gross_cap=1e-9, prev=[8e-10], gate=0.5!
    dfl_1n = DifferentiableDFLPortfolioLayer(
        market_neutral=True,
        max_weight=1.0,
        gross_cap=1e-9,
        init_output_gate=0.5,
    )
    with pytest.raises(InfeasiblePortfolioProjectionError):
        dfl_1n.project_weights(
            torch.zeros((1, 1, 1), dtype=torch.float32),
            prev_weights=torch.tensor([[8e-10]], dtype=torch.float32),
        )

    # 2. P1-B4-6 + NEW-P1-B4-7 [P0]: enabled=False with FP32 scores & FP64 prev=[1e40] raises!
    dfl_off = DifferentiableDFLPortfolioLayer(enabled=False)
    sc32 = torch.zeros((1, 1, 1), dtype=torch.float32)
    ret32 = torch.zeros((1, 1, 1), dtype=torch.float32)
    pw64_big = torch.tensor([[1e40]], dtype=torch.float64)
    with pytest.raises(ValueError, match="UNREPRESENTABLE_BASELINE_WEIGHTS"):
        dfl_off.project_weights(sc32, prev_weights=pw64_big)
    with pytest.raises(ValueError, match="UNREPRESENTABLE_BASELINE_WEIGHTS"):
        dfl_off(sc32, ret32, prev_weights=pw64_big)

    # 3. P1-B4-8: Smooth CVaR at both extremes of tau ([0], tau=1e308 & [0,0], tau=2^-1074)!
    x_one = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    y_one = _envelope_smooth_cvar(x_one, p_tail=0.5, tau=1e308)
    y_one.backward()
    exp_one = 2.0 * math.log(2.0) * 1e308
    assert abs(float(y_one.detach().item()) - exp_one) <= 1e-12 * exp_one
    assert abs(float(x_one.grad[0].item()) - 1.0) <= 1e-12

    x_sub = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    y_sub = _envelope_smooth_cvar(x_sub, p_tail=0.5, tau=2.0**-1074)
    y_sub.backward()
    assert math.isfinite(float(y_sub.detach().item()))
    assert bool(torch.isfinite(x_sub.grad).all())
    assert abs(float(x_sub.grad[0].item()) - 0.5) <= 1e-12
    assert abs(float(x_sub.grad[1].item()) - 0.5) <= 1e-12

    # 4. P1-B4-New2: Regret losses [2^54, 2^54 - 2], beta=3, alpha=0.5 -> 0.6607563688 (not 0.5)!
    w_off = dual_cvar_regret_weights(
        torch.tensor([float(2**54), float(2**54 - 2)], dtype=torch.float64),
        alpha=0.5,
        beta=3.0,
    )
    exp_p0 = 1.0 / (1.0 + math.exp(-2.0 / 3.0))
    assert abs(float(w_off[0].item()) - exp_p0) <= 1e-12

    # 5. P1-B4-New5: FP64 long-only max_weight=gross_cap=1e-14 -> exact [5e-15, 5e-15]!
    dfl_lo_tiny = DifferentiableDFLPortfolioLayer(
        market_neutral=False,
        max_weight=1e-14,
        gross_cap=1e-14,
        init_output_gate=1.0,
    )
    w_tiny, _, _, g_res = dfl_lo_tiny.project_weights(
        torch.ones((1, 1, 2), dtype=torch.float64),
    )
    assert abs(float(w_tiny[0, 0, 0].item()) - 5e-15) <= 1e-28
    assert abs(float(w_tiny[0, 0, 1].item()) - 5e-15) <= 1e-28
    assert g_res <= 1e-28

    # P1-B4-New5: [1e308, 1e308, -1e308] with asset_vol=0.5 -> [0.5, 0.5, 0.0] & finite grads!
    dfl_lo_ext = DifferentiableDFLPortfolioLayer(
        market_neutral=False,
        max_weight=1.0,
        gross_cap=1.0,
        init_output_gate=1.0,
    )
    sc_ext = torch.tensor([[[1e308, 1e308, -1e308]]], dtype=torch.float64, requires_grad=True)
    vol_half = torch.full((1, 1, 3), 0.5, dtype=torch.float64)
    w_ext, _, _, _ = dfl_lo_ext.project_weights(sc_ext, asset_vol=vol_half)
    (w_ext[0, 0, 1] - w_ext[0, 0, 0]).backward()
    assert torch.allclose(
        w_ext.detach(),
        torch.tensor([[[0.5, 0.5, 0.0]]], dtype=torch.float64),
        atol=1e-12,
    )
    assert bool(torch.isfinite(sc_ext.grad).all())


def test_pass4b_ledger_reveal_order_calendar_era_tsa_boundary_mt15_immutability_and_concurrency(
    tmp_path: Path,
) -> None:
    """Pass 4B witnesses: P0-B4-7, P0-B4-6, P0-B4-4, P1-B4-15, NEW-P1-B4-2, P1-B4-New7/8/9."""
    import struct

    from mars_titan.v15.contracts.mt15_tlv import build_golden_v1_ticket
    from mars_titan.v15.contracts.types import PermissibilityVerdict
    from mars_titan.v15.stats.certification_v15 import wwz26_e_backtest
    from mars_titan.v15.tier_b.preopen_audit_ledger import (
        _decode_commit_payload_tlv,
        _tlv,
        build_rfc3161_timestamp_response_der,
        crc32c,
    )

    secret = b"V15_PASS4B_LEDGER_KEY_32BYTES!!!"
    m_sha = hashlib.sha256(b"pass4b_model").hexdigest()
    d_sha = hashlib.sha256(b"pass4b_ds").hexdigest()

    # 1. P0-B4-6: NYSE 2023-06-05 09:30 -> 09:31 rejected; pre-1992 (1991-06-05) intraday ERA_ABSENT
    d_230605 = (dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days
    o_0605 = session_open_ts_ns(MarketId.US_EQ, d_230605)
    c_0605 = session_close_ts_ns(MarketId.US_EQ, d_230605)
    with pytest.raises(LedgerClockError, match="NON_CANONICAL_SESSION_CLOSE"):
        default_horizon_maturity_clocks(o_0605, o_0605 + 60_000_000_000, market_id=MarketId.US_EQ)

    d_910605 = (dt.date(1991, 6, 5) - dt.date(1970, 1, 1)).days
    o_91 = session_open_ts_ns(MarketId.US_EQ, d_910605)
    c_91 = session_close_ts_ns(MarketId.US_EQ, d_910605)
    mat_91 = default_horizon_maturity_clocks(o_91, c_91, market_id=MarketId.US_EQ)
    for ih in (
        HorizonId.H_1MIN,
        HorizonId.H_5M,
        HorizonId.H_15M,
        HorizonId.H_30M,
        HorizonId.H_1H,
        HorizonId.H_4H,
    ):
        assert mat_91[ih] is None
    assert mat_91[HorizonId.H_1D] == c_91

    # 2. P0-B4-7: Reverse-order reveal (e=0 day 2 before e=inf day 1) rejected everywhere!
    d_230606 = (dt.date(2023, 6, 6) - dt.date(1970, 1, 1)).days
    o_0606 = session_open_ts_ns(MarketId.US_EQ, d_230606)
    c_0606 = session_close_ts_ns(MarketId.US_EQ, d_230606)
    l_ord = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    c1 = l_ord.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_0605 - 60_000_000_000,
            market_open_ts_ns=o_0605,
            market_close_ts_ns=c_0605,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            var_loss_forecast=0.01,
            es_loss_forecast=0.01,
            wwz26_gamma=1.0,
        )
    )
    c2 = l_ord.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_0606 - 60_000_000_000,
            market_open_ts_ns=o_0606,
            market_close_ts_ns=c_0606,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            var_loss_forecast=0.01,
            es_loss_forecast=0.02,
            wwz26_gamma=1.0,
        )
    )
    # Persist before reveals and verify reload also enforces earliest maturity order!
    ord_path = tmp_path / "ord_ledger.jsonl"
    l_ord.write_jsonl(ord_path)
    l_ord_rel = PreOpenCryptographicAuditLedger.load_jsonl(ord_path, hmac_secret_key=secret)
    for handle in (l_ord, l_ord_rel):
        with pytest.raises(ValueError, match="OUT_OF_ORDER_WWZ26_SCORING_REVEAL_FORBIDDEN"):
            handle.reveal_post_close(
                target_commit_chain_hash=c2.chain_hash,
                reveal_ts_ns=c_0606 + 60_000_000_000,
                realized_horizon_returns={HorizonId.H_1D: 0.0},
                realized_portfolio_return=0.0,
            )
    # Maturity order succeeds: c1 (e=inf -> absorbing_inf, rejected=True), then c2 stays rejected!
    _, p_c1 = l_ord.reveal_post_close(
        target_commit_chain_hash=c1.chain_hash,
        reveal_ts_ns=c_0606 + 60_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: -0.05},
        realized_portfolio_return=-0.05,
    )
    assert p_c1.updated_wwz26_state.absorbing_inf is True and p_c1.updated_wwz26_state.rejected
    _, p_c2 = l_ord.reveal_post_close(
        target_commit_chain_hash=c2.chain_hash,
        reveal_ts_ns=c_0606 + 120_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: 0.0},
        realized_portfolio_return=0.0,
    )
    assert p_c2.updated_wwz26_state.absorbing_inf is True and p_c2.updated_wwz26_state.rejected
    assert l_ord.verify_chain().ok is True

    # 3. P1-B4-15: Exact boundary delta=nextafter(1/16,0), wealth=16 -> rejected=False!
    delta_bdry = math.nextafter(1.0 / 16.0, 0.0)
    l_bdry = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    cb = l_bdry.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_0605 - 60_000_000_000,
            market_open_ts_ns=o_0605,
            market_close_ts_ns=c_0605,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(delta=delta_bdry, p_tail=1.0 / 16.0),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            var_loss_forecast=0.0,
            es_loss_forecast=1.0,
            wwz26_gamma=1.0,
        )
    )
    _, pb = l_bdry.reveal_post_close(
        target_commit_chain_hash=cb.chain_hash,
        reveal_ts_ns=c_0605 + 60_000_000_000,
        realized_horizon_returns={HorizonId.H_1D: -1.0},
        realized_portfolio_return=-1.0,
    )
    ta_ref = wwz26_e_backtest(
        np.array([1.0]),
        np.array([0.0]),
        np.array([1.0]),
        start_ts_ns=np.array([o_0605], dtype=np.int64),
        matured_ts_ns=np.array([c_0605], dtype=np.int64),
        p_tail=1.0 / 16.0,
        gammas=1.0,
        delta=delta_bdry,
    )
    assert pb.updated_wwz26_state.wealth == 16.0
    assert pb.updated_wwz26_state.rejected is False and ta_ref.rejected is False
    bdry_p = tmp_path / "bdry_ledger.jsonl"
    l_bdry.write_jsonl(bdry_p)
    l_bdry_rel = PreOpenCryptographicAuditLedger.load_jsonl(bdry_p, hmac_secret_key=secret)
    assert l_bdry_rel.verify_chain().ok is True
    assert l_bdry_rel.active_wwz26_state is not None
    assert l_bdry_rel.active_wwz26_state.rejected is False

    # 4. P0-B4-4: Distinct DIGEST_ONLY status, type-exact seq_no=0.5, & no 3-arg verifier!
    tsa_cert, tsa_signer = _make_rsa_tsa_cert_der(tmp_path, prefix="tsa4b", serial=901)
    env_b = l_bdry.export_timestamp_envelope(seq_no=0)
    ch_b = bytes.fromhex(cb.chain_hash)
    tsr_b = build_rfc3161_timestamp_response_der(
        digest_bytes=ch_b,
        nonce=int(env_b["rfc3161_tsa"]["nonce"]),
        gen_time_ns=o_0605 - 30_000_000_000,
        accuracy_ns=1_000_000_000,
        tsa_cert_der=tsa_cert,
        signer_fn=tsa_signer,
    )
    env_signed = l_bdry.export_timestamp_envelope(seq_no=0, tsa_response_der=tsr_b)

    ok_d, st_d = verify_timestamp_envelope(
        env_signed,
        trusted_tsa_certs_der=[tsa_cert],
        expected_market_open_ts_ns=o_0605,
    )
    assert ok_d and st_d == "VERIFIED_EXTERNAL_TSA_DIGEST_ONLY"
    ok_full, st_full = verify_timestamp_envelope(
        env_signed,
        trusted_tsa_certs_der=[tsa_cert],
        authenticated_record=cb,
    )
    assert ok_full and st_full == "VERIFIED_EXTERNAL_TSA"
    # Float seq_no=0.5 must NOT match int 0!
    env_fseq = copy.deepcopy(env_signed)
    env_fseq["seq_no"] = 0.5
    body_fseq = {k: v for k, v in env_fseq.items() if k != "envelope_sha256"}
    env_fseq["envelope_sha256"] = hashlib.sha256(
        json.dumps(body_fseq, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    ok_fseq, st_fseq = verify_timestamp_envelope(
        env_fseq,
        trusted_tsa_certs_der=[tsa_cert],
        authenticated_record=cb,
    )
    assert (not ok_fseq) and st_fseq == "ENVELOPE_SEQ_NO_MISMATCH"
    # 3-arg verifier omitting algorithm MUST fail!
    ok_3arg, st_3arg = verify_timestamp_envelope(
        env_signed,
        trusted_tsa_certs_der=[tsa_cert],
        signature_verifier=lambda m, s, c: True,
        authenticated_record=cb,
    )
    assert (not ok_3arg) and "TSA_SIGNATURE_VERIFIER_MUST_BIND_ALGORITHM" in st_3arg

    # 5. NEW-P1-B4-2 & P1-B4-New7: Missing live seq -> not executable; uint64 2^63 packs cleanly;
    #    legacy 13-tag ticket-free commitment verifies with has_execution_freshness_evidence=False!
    tkt_base = build_golden_v1_ticket()
    d_231115 = (dt.date(2023, 11, 15) - dt.date(1970, 1, 1)).days
    o_1115 = session_open_ts_ns(MarketId.US_EQ, d_231115)
    c_1115 = session_close_ts_ns(MarketId.US_EQ, d_231115)
    tkt_55 = replace(
        tkt_base,
        decision_ts_ns=o_1115 - 60_000_000_000,
        expires_at_ts_ns=o_1115 + 60_000_000_000,
        quote_seq_primary=55,
        verdict=PermissibilityVerdict.ALLOW_EXECUTE,
        indifference_bounds=replace(
            tkt_base.indifference_bounds,
            side=1,
            q_max=25_000.0,
        ),
    )
    l_tkt = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    rec_nolive = l_tkt.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_1115 - 30_000_000_000,
            market_open_ts_ns=o_1115,
            market_close_ts_ns=c_1115,
            horizon_predictions=_make_12_horizon_preds(),
            weights={tkt_55.asset_uid: 0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            mt15_tickets=(tkt_55,),
        )
    )
    assert rec_nolive.has_mt15_tickets is True and rec_nolive.has_executable_mt15_tickets is False
    assert l_tkt.verify_chain().ok is True

    # uint64 sequence 2^63 packs, verifies, and marks executable!
    seq_u64 = 1 << 63
    tkt_u64 = replace(tkt_55, quote_seq_primary=seq_u64)
    l_u64 = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    rec_u64 = l_u64.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_1115 - 30_000_000_000,
            market_open_ts_ns=o_1115,
            market_close_ts_ns=c_1115,
            horizon_predictions=_make_12_horizon_preds(),
            weights={tkt_u64.asset_uid: 0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
            mt15_tickets=(tkt_u64,),
            live_primary_quote_seq_by_asset={tkt_u64.asset_uid: seq_u64},
        )
    )
    assert rec_u64.has_executable_mt15_tickets is True and l_u64.verify_chain().ok is True

    # Legacy 13-tag ticket-free commitment (strip tag 0x000E & recompute CRC32C) decodes cleanly!
    l_leg = PreOpenCryptographicAuditLedger(hmac_secret_key=secret)
    rec_leg = l_leg.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_1115 - 30_000_000_000,
            market_open_ts_ns=o_1115,
            market_close_ts_ns=c_1115,
            horizon_predictions=_make_12_horizon_preds(),
            weights={1: 0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
        )
    )
    raw_all = rec_leg.payload_bytes[:-4]
    pos = 9
    parts_13: list[bytes] = [raw_all[:9]]
    while pos < len(raw_all):
        tag_u, tlen = struct.unpack_from("<HI", raw_all, pos)
        val_b = raw_all[pos + 6 : pos + 6 + tlen]
        if tag_u != 0x000E:
            parts_13.append(_tlv(tag_u, val_b))
        pos += 6 + tlen
    leg13_body = b"".join(parts_13)
    leg13_wire = leg13_body + struct.pack("<I", crc32c(leg13_body))
    meta_13, tkts_13 = _decode_commit_payload_tlv(
        leg13_wire, verifier_key_ring=l_leg._verifier_key_ring
    )
    assert meta_13["has_execution_freshness_evidence"] is False
    assert meta_13["has_executable_mt15_tickets"] is False and len(tkts_13) == 0

    # 6. P1-B4-New8 & P1-B4-New9: Immutable records on writable handle + concurrent write conflict!
    assert isinstance(l_leg.records, tuple)
    conc_p = tmp_path / "conc_ledger.jsonl"
    l_leg.write_jsonl(conc_p)
    h_a = PreOpenCryptographicAuditLedger.load_jsonl(conc_p, hmac_secret_key=secret)
    h_b = PreOpenCryptographicAuditLedger.load_jsonl(conc_p, hmac_secret_key=secret)
    d_231116 = (dt.date(2023, 11, 16) - dt.date(1970, 1, 1)).days
    o_1116 = session_open_ts_ns(MarketId.US_EQ, d_231116)
    c_1116 = session_close_ts_ns(MarketId.US_EQ, d_231116)
    h_a.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_1116 - 30_000_000_000,
            market_open_ts_ns=o_1116,
            market_close_ts_ns=c_1116,
            horizon_predictions=_make_12_horizon_preds(0.01),
            weights={1: 0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
        )
    )
    h_b.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=o_1116 - 20_000_000_000,
            market_open_ts_ns=o_1116,
            market_close_ts_ns=c_1116,
            horizon_predictions=_make_12_horizon_preds(-0.01),
            weights={1: -0.2},
            p_abstain=0.1,
            wwz26_state=WWZ26AuditState(),
            model_sha256=m_sha,
            dataset_manifest_sha256=d_sha,
        )
    )
    h_a.write_jsonl(conc_p)
    with pytest.raises(RuntimeError, match="CONCURRENT_LEDGER_WRITE_CONFLICT"):
        h_b.write_jsonl(conc_p)
    # Persisted file retains Handle A's acknowledged append intact!
    h_chk = PreOpenCryptographicAuditLedger.load_jsonl(conc_p, hmac_secret_key=secret)
    assert h_chk.chain_head_hash == h_a.chain_head_hash


def test_pass4b_ood_observed_horizon_empty_schedule_log_drawdown_and_timedelta() -> None:
    """Pass 4B witnesses: P0-B4-New1 follow-up, NEW-P1-B4-3, P1-B4-New10, P2-B4-New3."""
    from mars_titan.v15.tier_b.preopen_audit_ledger import _max_drawdown_from_returns

    # 1. P2-B4-New3: np.timedelta64 rejected as ltt_max_block_rows!
    with pytest.raises(TypeError, match="timedelta64|integer"):
        CrossMarketOODDegradationAudit(ltt_max_block_rows=np.timedelta64(2, "ns"))  # type: ignore[arg-type]

    # 2. P1-B4-New10: 1024 doublings (+100%) then -50% reports exact 0.5 drawdown (never 0/NaN)!
    rets_1024 = np.concatenate([np.ones(1024, dtype=np.float64), np.array([-0.5])])
    dd_big = _max_drawdown_from_returns(rets_1024)
    assert abs(dd_big - 0.5) <= 1e-12
    assert _max_drawdown_from_returns(np.array([0.5, -1.0, 2.0])) == 1.0

    # 3. P0-B4-New1 follow-up & NEW-P1-B4-3 on 780-row crypto fixture!
    n_tot = 780
    n_cal = 720
    day0 = (dt.date(2021, 1, 1) - dt.date(1970, 1, 1)).days
    s_ts = np.array(
        [session_open_ts_ns(MarketId.CRYPTO_24X7, day0 + i) for i in range(n_tot)],
        dtype=np.int64,
    )
    m_ts = s_ts + NS_PER_DAY - 1_000_000_000
    rng = np.random.Generator(np.random.PCG64(99))
    scores = np.where(np.arange(n_tot) % 2 == 0, 0.90, 0.20)
    rets = np.where(scores > 0.5, 0.002 + 0.001 * rng.standard_normal(n_tot), -0.04)
    var_f = np.full(n_tot, 0.015, dtype=np.float64)
    es_f = np.full(n_tot, 0.025, dtype=np.float64)
    m_sha = hashlib.sha256(b"ood_4b_model").hexdigest()

    aud = CrossMarketOODDegradationAudit(
        ltt_alpha=0.25,
        ltt_delta=0.10,
        ltt_block_size=4,
        ltt_embargo_gap=2,
        max_horizon_sessions=1,
    )
    # Row 3 matures 1 hour after session 9 starts -> contradicts declared 1-session horizon!
    m_ts_overlap = m_ts.copy()
    m_ts_overlap[3] = int(s_ts[9]) + 3600 * 1_000_000_000
    with pytest.raises(
        ValueError,
        match="DECLARED_HORIZON_UNDERESTIMATES_OBSERVED_MATURITY|CALIBRATION_BLOCK_EMBARGO_OVERLAP",
    ):
        aud.evaluate_transfer(
            model_sha256=m_sha,
            source_market=MarketId.US_EQ,
            target_market=MarketId.CRYPTO_24X7,
            confidence_scores=scores,
            realized_returns=rets,
            var_loss_forecasts=var_f,
            es_loss_forecasts=es_f,
            start_ts_ns=s_ts,
            matured_ts_ns=m_ts_overlap,
            n_cal_steps=n_cal,
            independence_assumption_attestation="verified_m_dependent_embargoed_blocks_v15",
        )

    # NEW-P1-B4-3: Unattested zero-exposure run -> exact 0 active bets in BOTH online & backtest!
    rep_unatt = aud.evaluate_transfer(
        model_sha256=m_sha,
        source_market=MarketId.US_EQ,
        target_market=MarketId.CRYPTO_24X7,
        confidence_scores=scores,
        realized_returns=rets,
        var_loss_forecasts=var_f,
        es_loss_forecasts=es_f,
        start_ts_ns=s_ts,
        matured_ts_ns=m_ts,
        n_cal_steps=n_cal,
        independence_assumption_attestation=None,
    )
    assert rep_unatt.ltt_certification_valid is False
    assert rep_unatt.online_wwz_guarded_state is not None
    assert rep_unatt.online_wwz_guarded_state.n_active_bets == 0
    assert rep_unatt.wwz26_guarded.n_active_bets == 0
    assert rep_unatt.wwz26_guarded.final_wealth == 1.0
    assert rep_unatt.wwz26_guarded.rejected is False


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    a_exp=st.sampled_from([-250, -200, -100, -20, -6]),
    b_zero=st.booleans(),
    offset_exp=st.sampled_from([20, 40, 52, 54]),
    tau_val=st.sampled_from([2.0**-1074, 1e-100, 1.0, 1e100, 1e307]),
    n_double=st.integers(min_value=1, max_value=1100),
)
def test_prop_pass4b_hypothesis_quadratic_regret_cvar_and_drawdown(
    a_exp: int,
    b_zero: bool,
    offset_exp: int,
    tau_val: float,
    n_double: int,
) -> None:
    """#1694 Property (Pass 4B): Pure/mixed root, offset regret, extreme tau CVaR, & log DD."""
    from mars_titan.v15.tier_b.capacity_niche_router import _concave_asset_q_at_gap
    from mars_titan.v15.tier_b.preopen_audit_ledger import _max_drawdown_from_returns

    # 1. Pure quadratic & mixed impact root never raises ZeroDivisionError or NaN
    a_q = 10.0**a_exp
    b_s = 0.0 if b_zero else math.sqrt(a_q) * 1e-3
    gap = 2.0 * a_q * 50_000.0 + 1.5 * b_s * math.sqrt(50_000.0)
    q_opt = _concave_asset_q_at_gap(gap=gap, b_sqrt=b_s, a_quad=a_q, q_cap=75_000.0)
    assert math.isfinite(q_opt) and abs(q_opt - 50_000.0) <= 1e-6 * 50_000.0

    # 2. Subtract-first regret preserves exact difference under huge common offsets
    base = float(2**offset_exp)
    w_r = dual_cvar_regret_weights(
        torch.tensor([base, base - 2.0], dtype=torch.float64), alpha=0.5, beta=3.0
    )
    exp_w0 = 1.0 / (1.0 + math.exp(-2.0 / 3.0))
    assert abs(float(w_r[0].item()) - exp_w0) <= 1e-11

    # 3. Constant-row smooth CVaR exact & finite across subnormal 2^-1074 to 1e307
    x = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    y = _envelope_smooth_cvar(x, p_tail=0.5, tau=tau_val)
    y.backward()
    exp_y = 2.0 * math.log(2.0) * tau_val
    assert math.isfinite(float(y.detach().item()))
    assert abs(float(y.detach().item()) - exp_y) <= max(1e-12 * exp_y, 1e-322)
    assert bool(torch.isfinite(x.grad).all()) and abs(float(x.grad.sum().item()) - 1.0) <= 1e-12

    # 4. Log-equity drawdown exact 0.5 after n_double doublings + 50% drop (even > 1024!)
    dd = _max_drawdown_from_returns(
        np.concatenate([np.ones(n_double, dtype=np.float64), np.array([-0.5])])
    )
    assert abs(dd - 0.5) <= 1e-12


# ===========================================================================
# GROUP K: Pass 5B-B4 Closure Witnesses (2 P0 + 5 P1 + 3 P2) + #1694 Hypothesis
# ===========================================================================
def test_pass5b_p0_1_p1_4_p2_3_capacity_alpha_cap_subulp_fm8_hedge_and_root() -> None:
    """Pass 5B witnesses: P0-1 (alpha_cap + d_full underflow), P1-4 (FM-8 hedge), P2-3 (q_exp)."""
    from mars_titan.v15.contracts.indifference import HedgeLegSpec
    from mars_titan.v15.tier_b.capacity_niche_router import _solve_sqrt_quad_root_q

    ts = 1_700_058_600_000_000_000
    cand = CapacityCandidateAsset(
        asset_uid=1,
        symbol="TINY_AQ",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=ts,
        p_mid_primary=100.0,
        r_hat_cons_long=0.005,
        r_hat_cons_short=-0.005,
        adv_21d_nominal=1e12,
        adv_avail_ts_ns=ts,
        cpi_as_of=310.0,
        cpi_avail_ts_ns=ts,
        sigma_daily=0.02,
        c_entry_spread=0.0,
        c_exit_spread=0.0,
        c_exit_impact=0.0,
        c_fixed_fee=0.0,
        delta_hurdle=0.0,
        y_impact=0.0,
        eta_quad=1e-298,
        phi_max=1.0,
        q_book_cap=1e300,
        q_risk_cap=1e300,
        holding_years=1.0 / 252.0,
        stock_borrow_rate_annual=0.0,
        stock_borrow_avail_ts_ns=ts,
    )
    # P0-1 Part A: min_net_alpha_bps > 0 with y_impact=0, eta_quad=1e-298 -> no ZeroDivisionError!
    res_a = CapacityAwareLiquidityRouter(
        min_net_alpha_bps=49.9999999999988, max_single_weight=1.0
    ).route_capital([cand], target_aum_base=1e6)
    assert res_a.assessments[0].status == "ROUTED"
    assert abs(res_a.assessments[0].routed_notional_base - 1e6) <= 1e-6

    # P0-1 Part B: d_full underflows below 2^-1074 -> clean symmetric [5e-16, 5e-16] allocation!
    cands_b = [
        replace(cand, asset_uid=1, symbol="A1", r_hat_cons_long=1.0),
        replace(cand, asset_uid=2, symbol="A2", r_hat_cons_long=1.0),
    ]
    res_b = CapacityAwareLiquidityRouter(
        min_net_alpha_bps=0.0, max_single_weight=0.75
    ).route_capital(cands_b, target_aum_base=1e-15)
    qs_b = [a.routed_notional_base for a in res_b.assessments]
    assert all(abs(q - 5e-16) <= 1e-24 for q in qs_b), f"Expected [5e-16, 5e-16], got {qs_b}"
    assert abs(res_b.utilization_ratio - 1.0) <= 1e-9

    # P1-4 (NEW-P1-B4-8): Illegal (market_id, hedge_leg.instrument_type) rejected at admission!
    for mkt, prim_inst, hedge_inst in (
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, InstrumentType.CRYPTO_PERP),
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_CN),
        (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, InstrumentType.CRYPTO_SPOT),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT, InstrumentType.SINGLE_STOCK_US),
    ):
        hl = HedgeLegSpec(
            hedge_currency_id=840,
            instrument_type=hedge_inst,
            p_mid_hedge=100.0,
            p_in_hedge=100.01,
            r_mkt_scen=0.0,
            c_entry_spread_hedge=1e-4,
            c_exit_spread_hedge=1e-4,
            c_exit_impact_hedge=0.0,
            c_fixed_fee_hedge=0.0,
            adv_base_hedge=1e9,
            sigma_daily_hedge=0.02,
            y_impact_hedge=0.5,
            eta_quad_hedge=0.0,
            phi_max_hedge=0.1,
            stock_borrow_rate_annual=0.0
            if hedge_inst in (InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_CN)
            else None,
            perp_funding_rate_annual=0.0 if hedge_inst == InstrumentType.CRYPTO_PERP else None,
        )
        with pytest.raises(ValueError, match="ILLEGAL_HEDGE_MARKET_INSTRUMENT_PAIR"):
            CapacityCandidateAsset(
                asset_uid=10,
                symbol="FM8_LEAK",
                market_id=mkt,
                instrument_type=prim_inst,
                decision_ts_ns=ts,
                p_mid_primary=100.0,
                r_hat_cons_long=0.02,
                r_hat_cons_short=-0.02,
                adv_21d_nominal=5e8,
                adv_avail_ts_ns=ts,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=ts,
                sigma_daily=0.02,
                c_entry_spread=1e-4,
                c_exit_spread=1e-4,
                c_exit_impact=0.0,
                c_fixed_fee=0.0,
                delta_hurdle=0.0,
                y_impact=0.5,
                eta_quad=0.0,
                phi_max=0.1,
                q_book_cap=1e9,
                q_risk_cap=1e9,
                holding_years=1.0 / 252.0,
                beta_t=0.8,
                hedge_leg=hl,
                hedge_adv_avail_ts_ns=ts,
            )

    # P2-3 (NEW-P2-B4-6): Finite root < DBL_MAX with q_exp in {1025..1027} stays finite & exact!
    c_s = 0.99 * math.ldexp(1.0, -513)
    c_q = 0.99 * math.ldexp(1.0, -1026)
    rhs = 0.501
    q_obs = _solve_sqrt_quad_root_q(c_sqrt=c_s, c_quad=c_q, rhs=rhs)
    assert math.isfinite(q_obs) and abs(q_obs - 9.818507348489e307) <= 1e-11 * 9.818507348489e307


def test_pass5b_p0_2_p1_2_p1_5_dfl_overflow_grad_neutral_subnormal_cvar_and_gate_blend() -> None:
    """Pass 5B witnesses: P0-2 (log_score_scale.grad & neutral pivots), P1-2 (subnormal p), P1-5."""
    # P0-2A: project_weights() AND forward() MUST keep log_score_scale.grad finite on named witness!
    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=False, max_weight=0.6, gross_cap=1.0, init_output_gate=1.0
    )
    sc = torch.tensor([[1e308, 1e308, -1e308]], dtype=torch.float64, requires_grad=True)
    vol = torch.full((1, 3), 0.5, dtype=torch.float64)
    w, *_ = dfl.project_weights(sc, asset_vol=vol)
    (w[0, 0] - w[0, 1]).backward()
    assert torch.allclose(w.detach(), torch.tensor([[0.5, 0.5, 0.0]], dtype=torch.float64))
    assert torch.allclose(sc.grad, torch.tensor([[2.0, -2.0, 0.0]], dtype=torch.float64))
    assert dfl.log_score_scale.grad is not None
    assert math.isfinite(float(dfl.log_score_scale.grad.item()))
    assert abs(float(dfl.log_score_scale.grad.item())) <= 1e-12

    dfl_f = DifferentiableDFLPortfolioLayer(
        market_neutral=False, max_weight=0.6, gross_cap=1.0, init_output_gate=1.0
    )
    sc_f = torch.tensor(
        [[[1e308, 1e308, -1e308], [1e308, 1e308, -1e308]]], dtype=torch.float64, requires_grad=True
    )
    out_f = dfl_f(
        sc_f,
        torch.tensor([[[0.02, -0.01, 0.0], [0.01, 0.02, -0.01]]], dtype=torch.float64),
        asset_vol=torch.full((1, 2, 3), 0.5, dtype=torch.float64),
    )
    out_f.total_loss.backward()
    assert dfl_f.log_score_scale.grad is not None
    assert math.isfinite(float(dfl_f.log_score_scale.grad.item()))
    assert bool(torch.isfinite(sc_f.grad).all())

    # P0-2B: market_neutral=True exact two-sided decoupled KKT weights [0.5, 0.0, -0.25, -0.25]!
    dfl_b = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.5, gross_cap=1.0, init_output_gate=1.0, vol_floor=1e-308
    )
    w_b, *_ = dfl_b.project_weights(
        torch.tensor([[1e5, 1e5 - 1e-3, -1e5, -1e5]], dtype=torch.float64),
        asset_vol=torch.full((1, 4), 1e-305, dtype=torch.float64),
    )
    assert torch.allclose(
        w_b.detach(), torch.tensor([[0.5, 0.0, -0.25, -0.25]], dtype=torch.float64), atol=1e-12
    )

    # P0-2C: market_neutral=True active score grad=[2,-2,0,0] AND finite log_score_scale.grad=0!
    dfl_c = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.5, gross_cap=1.0, init_output_gate=1.0
    )
    sc_c = torch.tensor([[1e308, 1e308, -1e308, -1e308]], dtype=torch.float64, requires_grad=True)
    w_c, *_ = dfl_c.project_weights(sc_c, asset_vol=torch.full((1, 4), 0.5, dtype=torch.float64))
    (w_c[0, 0] - w_c[0, 1]).backward()
    assert torch.allclose(
        w_c.detach(), torch.tensor([[0.25, 0.25, -0.25, -0.25]], dtype=torch.float64), atol=1e-12
    )
    assert torch.allclose(sc_c.grad, torch.tensor([[2.0, -2.0, 0.0, 0.0]], dtype=torch.float64))
    assert dfl_c.log_score_scale.grad is not None
    assert math.isfinite(float(dfl_c.log_score_scale.grad.item()))
    assert abs(float(dfl_c.log_score_scale.grad.item())) <= 1e-12

    # P1-2 (P1-B4-8): Subnormal p_tail in log-space matches exact analytical CVaR to machine prec!
    for ell_v, p_v, tau_v in (
        ([0.0, 1.0], 1e-320, 1.0),
        ([0.0, 1.0], math.ldexp(1.0, -1074), 1.0),
        ([0.0, 1.0], 1e-320, 1e300),
    ):
        x_t = torch.tensor([ell_v], dtype=torch.float64, requires_grad=True)
        val_t = _envelope_smooth_cvar(x_t, p_tail=p_v, tau=tau_v)
        val_t.backward()
        val = float(val_t.detach().item())
        ell_m = max(ell_v)
        lse = ell_m / tau_v + math.log(sum(math.exp((x - ell_m) / tau_v) for x in ell_v))
        exact = tau_v * (lse - math.log(len(ell_v)) - math.log(p_v) + 1.0)
        assert math.isfinite(val) and abs(val - exact) <= 1e-11 * abs(exact)
        assert bool(torch.isfinite(x_t.grad).all())
        assert abs(float(x_t.grad.sum().item()) - 1.0) <= 1e-12

    # P1-5 (NEW-P1-B4-9): gate=1.0 with large prev_weights=[1e40, -1e40] preserves [0.2, -0.2]!
    dfl_g = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.5, gross_cap=1.0, init_output_gate=1.0
    )
    w_g, *_ = dfl_g.project_weights(
        torch.tensor([[0.2, -0.2]], dtype=torch.float64),
        prev_weights=torch.tensor([1e40, -1e40], dtype=torch.float64),
    )
    assert torch.allclose(
        w_g.detach(), torch.tensor([[0.2, -0.2]], dtype=torch.float64), atol=1e-12
    )


def test_pass5b_p1_1_p2_1_league_wrapper_freeze_and_semantic_reset() -> None:
    """Pass 5B witnesses: P1-1 (helper/inherited/partial/bound method) & P2-1 (semantic reset)."""
    import functools

    from mars_titan.v15.tier_b.multiagent_selfplay_env import TRAD_BITS_DEFAULT_OPEN

    class _LiveSettings5B:
        qty = 100 * QTY_MICRO_SCALE

    class _BaseOpp:
        def _read_qty(self) -> int:
            return _LiveSettings5B.qty

        def __call__(self, obs: CausalMaObservation) -> list[int]:
            return [self._read_qty() for _ in obs.asset_uids]

    class _SubOpp(_BaseOpp):
        pass

    def _partial_target(obs: CausalMaObservation, mult: int) -> list[int]:
        return [mult * _LiveSettings5B.qty for _ in obs.asset_uids]

    mgr = SelfPlayLeagueManager()
    for name, fn in (
        ("opp_helper", _BaseOpp()),
        ("opp_inherited", _SubOpp()),
        ("opp_partial", functools.partial(_partial_target, mult=1)),
        ("opp_bound", _BaseOpp().__call__),
    ):
        with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
            mgr.register_agent(name, "F2", fn, generation=1, frozen=True)

    # P2-1 (P2-B4-New1): Semantic asset invariants rejected BEFORE commit or episode_id reuse!
    init_a = [
        MaAssetStatePy(
            asset_uid=1,
            active_pop_mask=POP_MASK_ALL,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            anchor_px_i64=100 * PRICE_TICK_SCALE,
        )
    ]
    acc = _make_account(100_000)
    cfg = MaStepConfigPy(episode_id=1, step_idx=0, prng_jitter_ppb=0)
    env = MultiAgentMarketEnv(init_a, acc, base_config=cfg, backend="python")
    for ep_i, bad_a in enumerate(
        (
            MaAssetStatePy(asset_uid=1, active_pop_mask=0xFF),
            MaAssetStatePy(asset_uid=1, tradability_bits=0xF000),
            MaAssetStatePy(asset_uid=1, last_order_sign=99),
            MaAssetStatePy(asset_uid=1, ewma_order_sign_q32=I64_MIN),
            MaAssetStatePy(asset_uid=1, anchor_px_i64=-1),
        ),
        start=71,
    ):
        with pytest.raises(ValueError, match="INVALID_ASSET_SEMANTICS"):
            env.start_new_episode(new_episode_id=ep_i, initial_assets=[bad_a], initial_account=acc)
        assert ep_i not in env._used_episode_ids
        assert env.base_config.episode_id == 1
        with pytest.raises(ValueError, match="INVALID_ASSET_SEMANTICS"):
            MultiAgentMarketEnv([bad_a], acc, base_config=cfg, backend="python")


def test_pass5b_p1_3_p2_2_ledger_v1_exec_clk_mod256_and_strict_jsonl_types(tmp_path: Path) -> None:
    """Pass 5B witnesses: P1-3 (tag 0x000E v1 exec_clk%256==2) & P2-2 (strict JSONL types)."""
    import struct

    from mars_titan.v15.contracts.mt15_tlv import (
        GOLDEN_V1_SECRET_KEY,
        build_golden_v1_ticket,
        crc32c,
    )
    from mars_titan.v15.tier_b.preopen_audit_ledger import (
        _decode_commit_payload_tlv,
        _parse_tlv_map,
        _tlv,
    )

    sec = b"pass5-b4-audit-hmac-key-01234567"
    day_i = (dt.date(2023, 11, 15) - dt.date(1970, 1, 1)).days
    s_open = session_open_ts_ns(MarketId.US_EQ, day_i)
    s_close = session_close_ts_ns(MarketId.US_EQ, day_i)
    tkt = replace(
        build_golden_v1_ticket(),
        decision_ts_ns=s_open - 60_000_000_000,
        expires_at_ts_ns=s_open + 3_600_000_000_000,
    )
    ring = {tkt.key_id: GOLDEN_V1_SECRET_KEY}

    # P1-3: Legacy v1 commitments with exec_clk % 256 == 2 decode cleanly (no v2 collision!)
    for rem_byte in (0, 2, 255):
        exec_clk_v1 = s_open - (s_open % 256) + rem_byte
        led = PreOpenCryptographicAuditLedger(hmac_secret_key=sec, mt15_verifier_key_ring=ring)
        rec = led.commit_pre_open(
            PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=s_open - 30_000_000_000,
                market_open_ts_ns=s_open,
                market_close_ts_ns=s_close,
                horizon_predictions=_make_12_horizon_preds(0.001),
                weights={tkt.asset_uid: 0.1},
                p_abstain=0.0,
                wwz26_state=WWZ26AuditState(),
                model_sha256="a" * 64,
                dataset_manifest_sha256="b" * 64,
                var_loss_forecast=0.01,
                es_loss_forecast=0.02,
                wwz26_gamma=0.1,
                mt15_tickets=(tkt,),
                execution_clock_ts_ns=exec_clk_v1,
                live_primary_quote_seq_by_asset={tkt.asset_uid: tkt.quote_seq_primary},
            )
        )
        body = rec.payload_bytes[:-4]
        tlv_map = _parse_tlv_map(
            body[9:],
            allowed_tags=frozenset(range(1, 15)),
            required_tags=frozenset(range(1, 14)),
            scope="TEST",
        )
        ev_v1 = struct.pack("<qI", exec_clk_v1, 1) + struct.pack(
            "<BqBq", 1, tkt.quote_seq_primary, 0, 0
        )
        tlv_map[0x000E] = ev_v1
        raw_v1 = body[:9] + b"".join(_tlv(k, tlv_map[k]) for k in sorted(tlv_map))
        wire_v1 = raw_v1 + struct.pack("<I", crc32c(raw_v1))
        meta, _ = _decode_commit_payload_tlv(wire_v1, verifier_key_ring=ring)
        assert meta["execution_clock_ts_ns"] == exec_clk_v1

    # P2-2 (NEW-P2-B4-5): load_jsonl rejects coerced JSON types (seq_no=0.5, "false", [])!
    lp = tmp_path / "strict_types.jsonl"
    led2 = PreOpenCryptographicAuditLedger(hmac_secret_key=sec, mt15_verifier_key_ring=ring)
    led2.commit_pre_open(
        PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=s_open - 30_000_000_000,
            market_open_ts_ns=s_open,
            market_close_ts_ns=s_close,
            horizon_predictions=_make_12_horizon_preds(0.001),
            weights={tkt.asset_uid: 0.1},
            p_abstain=0.0,
            wwz26_state=WWZ26AuditState(),
            model_sha256="a" * 64,
            dataset_manifest_sha256="b" * 64,
            mt15_tickets=(tkt,),
            live_primary_quote_seq_by_asset={tkt.asset_uid: tkt.quote_seq_primary},
        )
    )
    led2.write_jsonl(lp)
    base_obj = json.loads(lp.read_text(encoding="utf-8").strip())
    for bad_field, bad_val in (
        ("seq_no", 0.5),
        ("has_mt15_tickets", "false"),
        ("has_executable_mt15_tickets", []),
        ("tsa_accuracy_ns", True),
        ("p_abstain", "0.0"),
    ):
        bad_obj = dict(base_obj)
        bad_obj[bad_field] = bad_val
        bad_p = tmp_path / f"bad_{bad_field}.jsonl"
        bad_p.write_text(json.dumps(bad_obj) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="JSONL_TYPE_ERROR"):
            PreOpenCryptographicAuditLedger.load_jsonl(
                bad_p, hmac_secret_key=sec, mt15_verifier_key_ring=ring
            )


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    p_exp=st.sampled_from([-1074, -1060, -1030, -500, -10]),
    tau_exp=st.sampled_from([-100, 0, 100, 290]),
    sc_exp=st.sampled_from([100, 200, 307]),
    vol_val=st.sampled_from([0.5, 1e-100, 1e-200]),
    market_neutral=st.booleans(),
)
def test_prop_pass5b_hypothesis_subnormal_cvar_and_overflow_dfl_grads(
    p_exp: int,
    tau_exp: int,
    sc_exp: int,
    vol_val: float,
    market_neutral: bool,
) -> None:
    """#1694 Property (Pass 5B): Subnormal p_tail CVaR + overflow DFL finite param/input grads."""
    p_v = math.ldexp(1.0, p_exp)
    tau_v = 10.0**tau_exp
    x = torch.tensor([[0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    y = _envelope_smooth_cvar(x, p_tail=p_v, tau=tau_v)
    y.backward()
    assert math.isfinite(float(y.detach().item()))
    assert bool(torch.isfinite(x.grad).all())
    assert abs(float(x.grad.sum().item()) - 1.0) <= 1e-12

    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=market_neutral,
        max_weight=0.5,
        gross_cap=1.0,
        init_output_gate=1.0,
        vol_floor=1e-308,
    )
    mag = 10.0**sc_exp
    sc = torch.tensor([[mag, mag, -mag, -mag]], dtype=torch.float64, requires_grad=True)
    vol = torch.full((1, 4), vol_val, dtype=torch.float64)
    w, *_ = dfl.project_weights(sc, asset_vol=vol)
    (w[0, 0] - w[0, 1]).backward()
    assert bool(torch.isfinite(w).all())
    assert bool(torch.isfinite(sc.grad).all())
    assert dfl.log_score_scale.grad is not None
    assert math.isfinite(float(dfl.log_score_scale.grad.item()))


# ===========================================================================
# GROUP L: Pass 6B-B4 Closure Witnesses (2 P0 + 2 P1 + 1 P2) + #1694 Hypothesis
# ===========================================================================
def test_pass6b_p0_1_and_p2_new_1_subnormal_waterfill_and_root_guards() -> None:
    """Pass 6B witnesses: P0-1 (subnormal [2^-1074, 2^-1022) band) + P2-NEW-1 (root guards)."""
    import sys

    from mars_titan.v15.tier_b.capacity_niche_router import _solve_sqrt_quad_root_q

    ts = 1_700_058_600_000_000_000

    def _mk(
        uid: int,
        eta_quad: float,
        *,
        y_impact: float = 0.0,
        adv: float = 1e12,
        sigma: float = 0.02,
    ) -> CapacityCandidateAsset:
        return CapacityCandidateAsset(
            asset_uid=uid,
            symbol=f"A{uid}",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=ts,
            p_mid_primary=100.0,
            r_hat_cons_long=1.0,
            r_hat_cons_short=-1.0,
            adv_21d_nominal=adv,
            adv_avail_ts_ns=ts,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=ts,
            sigma_daily=sigma,
            c_entry_spread=0.0,
            c_exit_spread=0.0,
            c_exit_impact=0.0,
            c_fixed_fee=0.0,
            delta_hurdle=0.0,
            y_impact=y_impact,
            eta_quad=eta_quad,
            phi_max=1.0,
            q_book_cap=1e300,
            q_risk_cap=1e300,
            holding_years=1.0 / 252.0,
            stock_borrow_rate_annual=0.0,
            stock_borrow_avail_ts_ns=ts,
        )

    # 1A: Pass 5 exact asset (a_q = 1e-310) at delta* = 1.5 * 2^-1074
    aum_1p5 = 1.5 * (math.ldexp(1.0, -1074) / 1e-310)
    r1a = CapacityAwareLiquidityRouter(max_single_weight=0.75).route_capital(
        [_mk(1, 1e-298), _mk(2, 1e-298)], aum_1p5
    )
    assert abs(r1a.utilization_ratio - 1.0) <= 1e-12
    assert abs(r1a.assessments[0].routed_notional_base - 0.5 * aum_1p5) <= 1e-25

    # 1B: Canonical $100k / $1M / $10M AUM tiers (3 quadratic assets, a_q = 2^-1074)
    c3 = [_mk(i, math.ldexp(1.0, -1034), adv=math.ldexp(1.0, 40)) for i in (1, 2, 3)]
    for aum in (100_000.0, 1_000_000.0, 10_000_000.0):
        rb = CapacityAwareLiquidityRouter(max_single_weight=0.5).route_capital(c3, aum)
        assert abs(rb.utilization_ratio - 1.0) <= 1e-12
        for a in rb.assessments:
            assert abs(a.routed_notional_base - aum / 3.0) <= 1e-6

    # 1C: Canonical $100k / $1M / $10M AUM tiers (2 pure-sqrt assets)
    csq = [
        _mk(i, 0.0, y_impact=math.ldexp(1.0, -1040), adv=math.ldexp(1.0, 40), sigma=1.0)
        for i in (1, 2)
    ]
    for aum in (100_000.0, 1_000_000.0, 10_000_000.0):
        rc = CapacityAwareLiquidityRouter(max_single_weight=0.75).route_capital(csq, aum)
        assert abs(rc.utilization_ratio - 1.0) <= 1e-12
        for a in rc.assessments:
            assert abs(a.routed_notional_base - 0.5 * aum) <= 1e-6

    # Boundary right at sys.float_info.min (2^-1022) & mixed zero + subnormal impact
    eta_m = (sys.float_info.min / 2.0) * 1e12
    for mult in (0.999999, 1.0, 1.000001):
        rm = CapacityAwareLiquidityRouter(max_single_weight=0.75).route_capital(
            [_mk(1, eta_m), _mk(2, eta_m)], 2.0 * mult
        )
        assert abs(rm.utilization_ratio - 1.0) <= 1e-12

    rmix = CapacityAwareLiquidityRouter(max_single_weight=0.4).route_capital(
        [_mk(1, 0.0), _mk(2, 1e-298), _mk(3, 0.5e-298)], 1e-13
    )
    assert abs(rmix.utilization_ratio - 1.0) <= 1e-12
    assert abs(rmix.assessments[0].routed_notional_base - 0.4e-13) <= 1e-24
    assert (
        abs(
            rmix.assessments[2].routed_notional_base / rmix.assessments[1].routed_notional_base
            - 2.0
        )
        <= 1e-10
    )

    # P2-NEW-1: Defensive input validation on _solve_sqrt_quad_root_q
    for bad_kw in (
        {"c_sqrt": 1.0, "c_quad": 1.0, "rhs": math.nan},
        {"c_sqrt": math.nan, "c_quad": 1.0, "rhs": 1.0},
        {"c_sqrt": 1.0, "c_quad": math.nan, "rhs": 1.0},
        {"c_sqrt": -1.0, "c_quad": 1.0, "rhs": 1.0},
        {"c_sqrt": 1.0, "c_quad": -1.0, "rhs": 1.0},
        {"c_sqrt": math.inf, "c_quad": 1.0, "rhs": math.inf},
    ):
        with pytest.raises(ValueError, match="INVALID_SQRT_QUAD_INPUT"):
            _solve_sqrt_quad_root_q(**bad_kw)
    assert math.isinf(_solve_sqrt_quad_root_q(c_sqrt=1.0, c_quad=1.0, rhs=math.inf))
    assert _solve_sqrt_quad_root_q(c_sqrt=1.0, c_quad=1.0, rhs=-math.inf) == 0.0


def test_pass6b_p0_2_dfl_lazy_inv_risk_multi_row_grads() -> None:
    """Pass 6B witness P0-2: Zero div_backward NaN across multi-row mixed extreme/normal inputs."""
    # 2A: Plain vol (requires_grad=False) in project_weights() AND forward()
    dfl_u = DifferentiableDFLPortfolioLayer(
        market_neutral=True,
        max_weight=0.5,
        gross_cap=1.0,
        init_output_gate=1.0,
        risk_aversion=1e-10,
        vol_floor=1e-320,
    )
    sc_u = torch.tensor(
        [[1e-11, 5e-12, -5e-12, -1e-11], [1.0, 1.0, -1.0, -1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    vol_u = torch.tensor(
        [[0.5, 0.5, 0.5, 0.5], [1e-320, 1e-320, 1e-320, 1e-320]], dtype=torch.float64
    )
    w_u, *_ = dfl_u.project_weights(sc_u, asset_vol=vol_u)
    (w_u[0, 0] - w_u[0, 1]).backward()
    assert dfl_u.log_score_scale.grad is not None
    assert abs(float(dfl_u.log_score_scale.grad.item()) - 0.1) <= 1e-6
    assert sc_u.grad is not None and bool(torch.isfinite(sc_u.grad).all())

    dfl_uf = DifferentiableDFLPortfolioLayer(
        market_neutral=True,
        max_weight=0.5,
        gross_cap=1.0,
        init_output_gate=1.0,
        risk_aversion=1e-10,
        vol_floor=1e-320,
    )
    sc_uf = torch.tensor(
        [[[1e-11, 5e-12, -5e-12, -1e-11], [1.0, 1.0, -1.0, -1.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    vol_uf = torch.tensor(
        [[[0.5, 0.5, 0.5, 0.5], [1e-320, 1e-320, 1e-320, 1e-320]]], dtype=torch.float64
    )
    ret_uf = torch.tensor(
        [[[0.02, -0.01, 0.01, -0.02], [0.01, 0.02, -0.01, -0.02]]], dtype=torch.float64
    )
    dfl_uf(sc_uf, ret_uf, asset_vol=vol_uf).total_loss.backward()
    assert dfl_uf.log_score_scale.grad is not None
    assert math.isfinite(float(dfl_uf.log_score_scale.grad.item()))

    # 2B: Default risk_aversion=1.0, normal vol=1e-200 -> zero vol.grad on untouched row 1!
    dfl_v = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.5, gross_cap=1.0, init_output_gate=1.0, vol_floor=1e-308
    )
    sc_v = torch.tensor(
        [[0.05, 0.02, -0.02, -0.05], [1.0, 1.0, -1.0, -1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    vol_v = torch.tensor(
        [[0.5, 0.5, 0.5, 0.5], [1e-200, 1e-200, 1e-200, 1e-200]],
        dtype=torch.float64,
        requires_grad=True,
    )
    w_v, *_ = dfl_v.project_weights(sc_v, asset_vol=vol_v)
    (w_v[0, 0] - w_v[0, 1]).backward()
    assert vol_v.grad is not None and vol_v.grad[1].tolist() == [0.0, 0.0, 0.0, 0.0]

    # Secondary: z_q / vol clamped in exact Fraction so sc=1e200, vol=1e-200 has finite vol.grad!
    dfl_big = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.5, gross_cap=1.0, init_output_gate=1.0, vol_floor=1e-308
    )
    sc_big = torch.tensor([[1e200, 1e200, -1e200, -1e200]], dtype=torch.float64, requires_grad=True)
    vol_big = torch.tensor(
        [[1e-200, 1e-200, 1e-200, 1e-200]], dtype=torch.float64, requires_grad=True
    )
    w_big, *_ = dfl_big.project_weights(sc_big, asset_vol=vol_big)
    (w_big[0, 0] - w_big[0, 1]).backward()
    assert vol_big.grad is not None and bool(torch.isfinite(vol_big.grad).all())


def test_pass6b_p1_1_league_all_six_frozen_opponent_bypasses() -> None:
    """Pass 6B witness P1-1: Close all 6 frozen-opponent mutation bypasses + lru_cache/__doc__."""
    import functools
    from typing import Any

    from mars_titan.v15.tier_b.multiagent_selfplay_env import TRAD_BITS_DEFAULT_OPEN

    ts = 1_700_058_600_000_000_000
    cfg = MaStepConfigPy(
        step_ts_ns=0,
        bar_open_ts_ns=0,
        bar_close_ts_ns=0,
        rho_ow_step_q32=2**31,
        ow_lambda_q32=100,
        ewma_decay_q32=2**31,
        mm_inv_decay_q32=2**31,
        mm_toxicity_k_ppb=0,
        mm_inv_skew_k_ppb=0,
        pred_impact_k_ppb=0,
        pred_sqrt_mult_q32=0,
        pred_detect_thresh_q32=0,
        mom_breakout_thresh_ppb=0,
        mom_chase_gain_ppb=0,
        mom_crowd_mult_ppb=0,
        meanrev_overshoot_thresh_ppb=0,
        meanrev_fade_gain_ppb=0,
        meanrev_max_rebate_ppb=0,
        meanrev_inv_limit_micro=10**9,
        liq_drawdown_trigger_ppb=10**9,
        liq_linear_gain_ppb=0,
        liq_quad_gain_ppb=0,
        liq_max_cascade_ppb=0,
        prng_jitter_ppb=0,
        world_seed=7,
        episode_id=1,
        step_idx=0,
    )
    assets = [
        MaAssetStatePy(
            asset_uid=1,
            active_pop_mask=POP_MASK_ALL,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            anchor_px_i64=100 * PRICE_TICK_SCALE,
        )
    ]
    acc = MaAccountStatePy(
        cash_femto=100_000 * 10**15, nav_femto=100_000 * 10**15, peak_nav_femto=100_000 * 10**15
    )
    bar = MaBarInputPy(
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=101 * PRICE_TICK_SCALE,
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1_000_000 * QTY_MICRO_SCALE,
        sigma_q32=2**28,
        base_half_spread_ppb=100_000,
        commission_ppb=0,
        tape_ofi_micro=0,
        agent_order_qty_micro=0,
        max_part_qty_micro=1_000_000 * QTY_MICRO_SCALE,
        tape_avail_ts_ns=ts,
        prev_close_avail_ts_ns=ts,
        adv_avail_ts_ns=ts,
        sigma_avail_ts_ns=ts,
    )
    tape = [(ts, ts, ts + 60_000_000_000, [bar])]

    class _DunderOpp:
        __live_qty__ = 100 * QTY_MICRO_SCALE

        def __call__(self, obs: Any) -> list[int]:
            return [self.__live_qty__ for _ in obs.asset_uids]

    class _ForgedSlotnamesOpp:
        __slotnames__ = [100 * QTY_MICRO_SCALE]

        def __call__(self, obs: Any) -> list[int]:
            return [self.__slotnames__[0] for _ in obs.asset_uids]

    class _MetaLive(type):
        qty = 100 * QTY_MICRO_SCALE

    class _MetaOpp(metaclass=_MetaLive):
        def __call__(self, obs: Any) -> list[int]:
            return [type(self).qty for _ in obs.asset_uids]

    class _GlobalsOpp:
        def __call__(self, obs: Any) -> list[int]:
            return [int(globals().get("LIVE_QTY", 0)) for _ in obs.asset_uids]

    @functools.lru_cache(maxsize=8)
    def _cached_opp(obs: Any, mult: int = 1) -> list[int]:
        return [mult for _ in obs.asset_uids]

    def _mut_def(
        obs: Any,
        mult: int = 1,
        box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
    ) -> list[int]:
        v = box[0] * mult
        box[0] = -500 * QTY_MICRO_SCALE
        return [v for _ in obs.asset_uids]

    class _BoxMeth:
        def act(
            self,
            obs: Any,
            box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
        ) -> list[int]:
            v = box[0]
            box[0] = -500 * QTY_MICRO_SCALE
            return [v for _ in obs.asset_uids]

    def _mk_clo() -> Any:
        box = [100 * QTY_MICRO_SCALE]

        def _fn(obs: Any, mult: int = 1) -> list[int]:
            v = box[0] * mult
            box[0] = -500 * QTY_MICRO_SCALE
            return [v for _ in obs.asset_uids]

        return _fn

    def _outer_kw(obs: Any, helper: Any) -> list[int]:
        return list(helper(obs))

    mgr = SelfPlayLeagueManager()
    mgr.register_agent(
        "L", "F1", lambda obs: [0 for _ in obs.asset_uids], generation=1, frozen=False
    )
    for name, bad_fn in (
        ("dunder", _DunderOpp()),
        ("forged_slotnames", _ForgedSlotnamesOpp()),
        ("metaclass", _MetaOpp()),
        ("globals", _GlobalsOpp()),
        ("lru", _cached_opp),
        ("partial_lru", functools.partial(_cached_opp, mult=2)),
    ):
        with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
            mgr.register_agent(name, "F2", bad_fn, generation=1, frozen=True)

    for name, iso_fn in (
        ("partial_def", functools.partial(_mut_def, mult=1)),
        ("method_def", _BoxMeth().act),
        ("partial_clo", functools.partial(_mk_clo(), mult=1)),
        ("partial_nested_kw", functools.partial(_outer_kw, helper=_mk_clo())),
    ):
        mgr.register_agent(name, "F2", iso_fn, generation=1, frozen=True)
        r1 = mgr.run_causal_match(
            "L",
            name,
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )
        r2 = mgr.run_causal_match(
            "L",
            name,
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )
        assert r1.opponent_net_return == r2.opponent_net_return
        assert r1.opponent_net_return > 0.0

    class _DocOpp:
        __doc__ = "100"

        def __call__(self, obs: Any) -> list[int]:
            return [int(self.__doc__ or "0") * QTY_MICRO_SCALE for _ in obs.asset_uids]

    mgr.register_agent("doc_opp", "F2", _DocOpp(), generation=1, frozen=True)
    _DocOpp.__doc__ = "-500"
    with pytest.raises(RuntimeError, match="mutated after registration"):
        mgr.run_causal_match(
            "L",
            "doc_opp",
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )


def test_pass6b_p1_2_smooth_cvar_complement_p_tail_near_one() -> None:
    """Pass 6B witness P1-2: Zero cancellation/negative CVaR for p_tail -> 1- and ±1e308."""
    for ell_v, q_exp, tau_v in (
        ([0.0, 1.0], 53, 1e20),
        ([0.0, 1.0], 53, 1e100),
        ([0.0, 1.0], 53, 1e290),
        ([0.0, 0.5, 1.0], 53, 1e290),
        ([0.0, 1.0], 50, 1e100),
        ([0.0, 1.0], 45, 1e100),
    ):
        p_v = 1.0 - math.ldexp(1.0, -q_exp)
        q_v = 1.0 - p_v
        t_in = torch.tensor([ell_v], dtype=torch.float64, requires_grad=True)
        y = _envelope_smooth_cvar(t_in, p_tail=p_v, tau=tau_v)
        y.backward()
        obs = float(y.detach().item())
        exact = sum(ell_v) / len(ell_v) + tau_v * (-p_v * math.log(p_v) - q_v * math.log(q_v)) / p_v
        assert abs(obs - exact) / max(abs(exact), 1.0) <= 1e-12
        assert obs >= sum(ell_v) / len(ell_v)
        assert t_in.grad is not None and bool(torch.isfinite(t_in.grad).all())
        assert abs(float(t_in.grad.sum().item()) - 1.0) <= 1e-12

    # Extreme mixed ±1e308 with p > 0.5 & continuity across p = 0.5
    for ell_v, p_v, tau_v in (
        ([-1e308, 0.0, 0.0, 0.0], 0.6, 1.0),
        ([-1e308, 1e308], 1.0 - math.ldexp(1.0, -53), 1.0),
        ([0.0, 1e308], 0.75, 1.0),
    ):
        t_in = torch.tensor([ell_v], dtype=torch.float64, requires_grad=True)
        y = _envelope_smooth_cvar(t_in, p_tail=p_v, tau=tau_v)
        y.backward()
        assert math.isfinite(float(y.detach().item()))
        assert t_in.grad is not None and bool(torch.isfinite(t_in.grad).all())
        assert abs(float(t_in.grad.sum().item()) - 1.0) <= 1e-12

    base_t = torch.tensor([[0.0, 1.0, 2.0, 5.0]], dtype=torch.float64)
    y_lo = float(_envelope_smooth_cvar(base_t, p_tail=0.5 - 1e-12, tau=1.0).item())
    y_eq = float(_envelope_smooth_cvar(base_t, p_tail=0.5, tau=1.0).item())
    y_hi = float(_envelope_smooth_cvar(base_t, p_tail=0.5 + 1e-12, tau=1.0).item())
    assert abs(y_hi - y_eq) <= 1e-10 and abs(y_eq - y_lo) <= 1e-10


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    q_exp=st.sampled_from([53, 50, 45, 30, 10, 2]),
    tau_exp=st.sampled_from([-100, 0, 20, 100, 290]),
    sub_exp=st.sampled_from([-1074, -1060, -1043, -1023, -1022]),
    market_neutral=st.booleans(),
)
def test_prop_pass6b_hypothesis_complement_cvar_subnormal_waterfill_and_dfl(
    q_exp: int,
    tau_exp: int,
    sub_exp: int,
    market_neutral: bool,
) -> None:
    """#1694 Property (Pass 6B): p->1- CVaR >= mean, subnormal water-fill 100%, multi-row DFL."""
    p_v = 1.0 - math.ldexp(1.0, -q_exp)
    tau_v = 10.0**tau_exp
    x = torch.tensor([[0.0, 0.5, 1.0]], dtype=torch.float64, requires_grad=True)
    y = _envelope_smooth_cvar(x, p_tail=p_v, tau=tau_v)
    y.backward()
    yv = float(y.detach().item())
    assert math.isfinite(yv) and yv >= 0.5 - 1e-12
    assert x.grad is not None and bool(torch.isfinite(x.grad).all())
    assert abs(float(x.grad.sum().item()) - 1.0) <= 1e-12

    ts = 1_700_058_600_000_000_000
    eta_q = math.ldexp(1.0, sub_exp + 39)
    adv_v = math.ldexp(1.0, 40)
    cands = [
        CapacityCandidateAsset(
            asset_uid=i,
            symbol=f"S{i}",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=ts,
            p_mid_primary=100.0,
            r_hat_cons_long=1.0,
            r_hat_cons_short=-1.0,
            adv_21d_nominal=adv_v,
            adv_avail_ts_ns=ts,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=ts,
            sigma_daily=0.02,
            c_entry_spread=0.0,
            c_exit_spread=0.0,
            c_exit_impact=0.0,
            c_fixed_fee=0.0,
            delta_hurdle=0.0,
            y_impact=0.0,
            eta_quad=eta_q,
            phi_max=1.0,
            q_book_cap=1e300,
            q_risk_cap=1e300,
            holding_years=1.0 / 252.0,
            stock_borrow_rate_annual=0.0,
            stock_borrow_avail_ts_ns=ts,
        )
        for i in (1, 2)
    ]
    res = CapacityAwareLiquidityRouter(max_single_weight=0.75).route_capital(cands, 3.0)
    assert abs(res.utilization_ratio - 1.0) <= 1e-12

    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=market_neutral,
        max_weight=0.5,
        gross_cap=1.0,
        init_output_gate=1.0,
        vol_floor=1e-320,
    )
    sc = torch.tensor(
        [[0.05, 0.02, -0.02, -0.05], [1e200, 1e200, -1e200, -1e200]],
        dtype=torch.float64,
        requires_grad=True,
    )
    vol = torch.tensor(
        [[0.5, 0.5, 0.5, 0.5], [1e-200, 1e-200, 1e-200, 1e-200]],
        dtype=torch.float64,
        requires_grad=True,
    )
    w, *_ = dfl.project_weights(sc, asset_vol=vol)
    (w[0, 0] - w[0, 1]).backward()
    assert bool(torch.isfinite(w).all())
    assert sc.grad is not None and bool(torch.isfinite(sc.grad).all())
    assert vol.grad is not None and vol.grad[1].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert dfl.log_score_scale.grad is not None
    assert math.isfinite(float(dfl.log_score_scale.grad.item()))


# ===========================================================================
# GROUP M: Pass 7B-B4 Closure Witnesses (3 P1 + 2 P2) + #1694 Hypothesis
# ===========================================================================
def test_pass7b_p1_1_league_mangled_slots_descriptors_c_methods_and_subclasses() -> None:
    """Pass 7B witness P1-1: Close all 6 silent bypasses, deque/MappingProxy, & self-mutation."""
    import collections
    import dataclasses
    import functools
    import types
    from typing import Any

    from mars_titan.v15.tier_b.multiagent_selfplay_env import TRAD_BITS_DEFAULT_OPEN

    ts = 1_700_058_600_000_000_000
    cfg = MaStepConfigPy(
        step_ts_ns=0,
        bar_open_ts_ns=0,
        bar_close_ts_ns=0,
        rho_ow_step_q32=2**31,
        ow_lambda_q32=100,
        ewma_decay_q32=2**31,
        mm_inv_decay_q32=2**31,
        mm_toxicity_k_ppb=0,
        mm_inv_skew_k_ppb=0,
        pred_impact_k_ppb=0,
        pred_sqrt_mult_q32=0,
        pred_detect_thresh_q32=0,
        mom_breakout_thresh_ppb=0,
        mom_chase_gain_ppb=0,
        mom_crowd_mult_ppb=0,
        meanrev_overshoot_thresh_ppb=0,
        meanrev_fade_gain_ppb=0,
        meanrev_max_rebate_ppb=0,
        meanrev_inv_limit_micro=10**9,
        liq_drawdown_trigger_ppb=10**9,
        liq_linear_gain_ppb=0,
        liq_quad_gain_ppb=0,
        liq_max_cascade_ppb=0,
        prng_jitter_ppb=0,
        world_seed=7,
        episode_id=1,
        step_idx=0,
    )
    assets = [
        MaAssetStatePy(
            asset_uid=1,
            active_pop_mask=POP_MASK_ALL,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            anchor_px_i64=100 * PRICE_TICK_SCALE,
        )
    ]
    acc = MaAccountStatePy(
        cash_femto=100_000 * 10**15, nav_femto=100_000 * 10**15, peak_nav_femto=100_000 * 10**15
    )
    bar = MaBarInputPy(
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=101 * PRICE_TICK_SCALE,
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1_000_000 * QTY_MICRO_SCALE,
        sigma_q32=2**28,
        base_half_spread_ppb=100_000,
        commission_ppb=0,
        tape_ofi_micro=0,
        agent_order_qty_micro=0,
        max_part_qty_micro=1_000_000 * QTY_MICRO_SCALE,
        tape_avail_ts_ns=ts,
        prev_close_avail_ts_ns=ts,
        adv_avail_ts_ns=ts,
        sigma_avail_ts_ns=ts,
    )
    tape = [(ts, ts, ts + 60_000_000_000, [bar])]

    class _LiveHolder:
        qty = 100 * QTY_MICRO_SCALE

    class _MangledSlotOpp:
        __slots__ = ("__ref",)

        def __init__(self, ref: Any) -> None:
            self.__ref = ref

        def __call__(self, obs: Any) -> list[int]:
            return [self.__ref.qty for _ in obs.asset_uids]

    class _LiveDesc:
        def __init__(self, v: int) -> None:
            self.v = v

        def __get__(self, inst: Any, owner: Any = None) -> int:
            return self.v

    class _DescOpp:
        qty = _LiveDesc(100 * QTY_MICRO_SCALE)

        def __call__(self, obs: Any) -> list[int]:
            return [self.qty for _ in obs.asset_uids]

    class _CachedPropOpp:
        @functools.cached_property
        def qty(self) -> int:
            return 100 * QTY_MICRO_SCALE

        def __call__(self, obs: Any) -> list[int]:
            return [self.qty for _ in obs.asset_uids]

    class _MatchArgsOpp:
        __match_args__ = (100 * QTY_MICRO_SCALE,)

        def __call__(self, obs: Any) -> list[int]:
            return [self.__match_args__[0] for _ in obs.asset_uids]

    class _GetattrGlobalsOpp:
        def __call__(self, obs: Any) -> list[int]:
            return [
                getattr(type(self).__call__, "__globals__")["x"]  # noqa: B009
                for _ in obs.asset_uids
            ]

    class _ConcatGlobalsOpp:
        def __call__(self, obs: Any) -> list[int]:
            k = "__glo" + "bals__"
            return [getattr(type(self).__call__, k)["x"] for _ in obs.asset_uids]

    dq = collections.deque([[100 * QTY_MICRO_SCALE], [-500 * QTY_MICRO_SCALE]])
    dq_live = collections.deque([_LiveHolder])
    mp = types.MappingProxyType({"q": 100 * QTY_MICRO_SCALE})

    class _EvilList(list):
        live = 100 * QTY_MICRO_SCALE

    evil_l = _EvilList([1])
    mgr = SelfPlayLeagueManager()
    mgr.register_agent(
        "L", "F1", lambda obs: [0 for _ in obs.asset_uids], generation=1, frozen=False
    )
    for name, bad_fn in (
        ("mangled_slot", _MangledSlotOpp(_LiveHolder)),
        ("custom_desc", _DescOpp()),
        ("cached_prop", _CachedPropOpp()),
        ("match_args", _MatchArgsOpp()),
        ("getattr_globs", _GetattrGlobalsOpp()),
        ("concat_globs", _ConcatGlobalsOpp()),
        ("clo_c_method", lambda obs, _p=dq.popleft: _p()),
        ("partial_deque", functools.partial(dq.popleft)),
        ("deque_live_cls", lambda obs, _d=dq_live: [_d[0].qty for _ in obs.asset_uids]),
        ("mapping_proxy", lambda obs, _m=mp: [_m["q"] for _ in obs.asset_uids]),
        ("evil_list", lambda obs, _el=evil_l: [_el.live for _ in obs.asset_uids]),
    ):
        with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
            mgr.register_agent(name, "F2", bad_fn, generation=1, frozen=True)

    # Dataclass __dataclass_fields__ & bound-method __match_args__ tamper caught via SHA-256!
    @dataclasses.dataclass(repr=False)
    class _DcOpp:
        x: int

        def __call__(self, obs: Any) -> list[int]:
            return [self.x for _ in obs.asset_uids]

    mgr.register_agent("dc_opp", "F2", _DcOpp(100 * QTY_MICRO_SCALE), generation=1, frozen=True)
    _DcOpp.__dataclass_fields__["x"].default = -500 * QTY_MICRO_SCALE
    with pytest.raises(RuntimeError, match="mutated after registration"):
        mgr.run_causal_match(
            "L",
            "dc_opp",
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )

    class _StrMatchArgsMeth:
        __match_args__ = ("100",)

        def act(self, obs: Any) -> list[int]:
            return [int(self.__match_args__[0]) * QTY_MICRO_SCALE for _ in obs.asset_uids]

    mgr.register_agent("u_meth_ma", "F2", _StrMatchArgsMeth().act, generation=1, frozen=True)
    _StrMatchArgsMeth.__match_args__ = ("-500",)
    with pytest.raises(RuntimeError, match="mutated after registration"):
        mgr.run_causal_match(
            "L",
            "u_meth_ma",
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )

    # Self-mutation isolation: class method default, helper default, callable list, list subclass!
    class _CallMutDefOpp:
        def __call__(
            self,
            obs: Any,
            box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
        ) -> list[int]:
            v = box[0]
            box[0] = -500 * QTY_MICRO_SCALE
            return [v for _ in obs.asset_uids]

    class _BoxMethHelper:
        def _h(
            self,
            box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
        ) -> int:
            v = box[0]
            box[0] = -500 * QTY_MICRO_SCALE
            return v

        def act(self, obs: Any) -> list[int]:
            return [self._h() for _ in obs.asset_uids]

    class _BoxList(list):
        pass

    class _CallableList(list):
        def __call__(
            self,
            obs: Any,
            box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
        ) -> list[int]:
            v = box[0] + self[0]
            box[0] = -500 * QTY_MICRO_SCALE
            return [v for _ in obs.asset_uids]

    class _CallableTuple(tuple):
        def __call__(
            self,
            obs: Any,
            box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
        ) -> list[int]:
            v = box[0] + self[0]
            box[0] = -500 * QTY_MICRO_SCALE
            return [v for _ in obs.asset_uids]

    class _CallableDeque(collections.deque):
        def __call__(
            self,
            obs: Any,
            box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
        ) -> list[int]:
            v = box[0] + self[0]
            box[0] = -500 * QTY_MICRO_SCALE
            return [v for _ in obs.asset_uids]

    class _CallableInt(int):
        def __call__(
            self,
            obs: Any,
            box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
        ) -> list[int]:
            v = box[0] + int(self)
            box[0] = -500 * QTY_MICRO_SCALE
            return [v for _ in obs.asset_uids]

    class _LeakyInt(int):
        mut_box = [100 * QTY_MICRO_SCALE]

        def __call__(self, obs: Any) -> list[int]:
            return [type(self).mut_box[0] for _ in obs.asset_uids]

    with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
        mgr.register_agent("leaky_int", "F2", _LeakyInt(0), generation=1, frozen=True)

    def _mk_boxlist_opp() -> Any:
        def _inner(
            obs: Any,
            box: list[int] = [100 * QTY_MICRO_SCALE],  # noqa: B006
        ) -> list[int]:
            v = box[0]
            box[0] = -500 * QTY_MICRO_SCALE
            return [v for _ in obs.asset_uids]

        bl = _BoxList([_inner])
        return lambda obs: bl[0](obs)

    for name, iso_fn in (
        ("call_mut_def", _CallMutDefOpp()),
        ("meth_helper_def", _BoxMethHelper().act),
        ("boxlist_sub", _mk_boxlist_opp()),
        ("callable_list", _CallableList([0])),
        ("callable_tuple", _CallableTuple((0,))),
        ("callable_deque", _CallableDeque([0], maxlen=4)),
        ("callable_int", _CallableInt(0)),
    ):
        mgr.register_agent(name, "F2", iso_fn, generation=1, frozen=True)
        r1 = mgr.run_causal_match(
            "L",
            name,
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )
        r2 = mgr.run_causal_match(
            "L",
            name,
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )
        assert r1.opponent_net_return == r2.opponent_net_return
        assert r1.opponent_net_return > 0.0


def test_pass7b_p1_2_complement_cvar_extreme_negative_outlier_mask() -> None:
    """Pass 7B witness P1-2: Extreme negative non-tail outliers NEVER underflow small tail CVaR."""
    for ell_v, p_v, tau_v in (
        ([-1e308, 1e-16, 2e-16, 3e-16], 0.5, 1e-16),
        ([-1e308, 1e-16, 2e-16, 3e-16], 0.5 + math.ldexp(1.0, -53), 1e-16),
        ([-1e308, 1e-16, 2e-16, 3e-16], 0.6, 1e-16),
        ([-1e308, 1e-15, 2e-15, 3e-15], 0.6, 1e-15),
        ([-1e200, 1e-150, 2e-150, 3e-150], 0.6, 1e-150),
        ([-1e308, 0.0, 0.0, 0.0], 0.6, 1e-20),
    ):
        t_in = torch.tensor([ell_v], dtype=torch.float64, requires_grad=True)
        y = _envelope_smooth_cvar(t_in, p_tail=p_v, tau=tau_v)
        y.backward()
        yv = float(y.detach().item())
        yr = float(
            _envelope_smooth_cvar(
                torch.tensor([[-1e100, *ell_v[1:]]], dtype=torch.float64), p_tail=p_v, tau=tau_v
            ).item()
        )
        assert abs(yv - yr) / abs(yr) <= 1e-12
        assert t_in.grad is not None and bool(torch.isfinite(t_in.grad).all())
        assert abs(float(t_in.grad.sum().item()) - 1.0) <= 1e-12


def test_pass7b_new_p1_1_and_p2_1_p2_2_ieee_dtype_and_defensive_hygiene() -> None:
    """Pass 7B witnesses: NEW-P1-1 (#1934 pure FP32/FP64), P2-1 (m_r & slacks), P2-2 (finite)."""
    from mars_titan.v15.tier_b.capacity_niche_router import _solve_sqrt_quad_root_q_scaled
    from mars_titan.v15.tier_b.multiagent_selfplay_env import dual_cvar_regret_weights

    # NEW-P1-1: Runtime #1934 pure IEEE FP32/FP64 enforcement across all float inputs & params
    dfl = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.5, gross_cap=1.0, init_output_gate=1.0
    )
    dfl_off = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.5, gross_cap=1.0, enabled=False
    )
    low_prec_dtypes = (
        getattr(torch, "bf" + "loat16"),
        getattr(torch, "fl" + "oat16"),
        torch.int64,
    )
    sc32 = torch.tensor([[0.2, -0.2, 0.1, -0.1]], dtype=torch.float32)
    ret32 = torch.tensor([[0.01, -0.01, 0.02, -0.02]], dtype=torch.float32)
    for bad_dt in low_prec_dtypes:
        sc_b = sc32.to(dtype=bad_dt)
        ret_b = ret32.to(dtype=bad_dt)
        vol_b = torch.ones((1, 4), dtype=bad_dt)
        pw_b = torch.zeros((1, 4), dtype=bad_dt)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl.project_weights(sc_b)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl.project_weights(sc32, asset_vol=vol_b)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl.project_weights(sc32, prev_weights=pw_b)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl_off.project_weights(sc32, prev_weights=pw_b)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl(sc_b, ret32)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl(sc32, ret_b)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl(sc32, ret32, asset_vol=vol_b)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl(sc32, ret32, prev_weights=pw_b)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl(sc32, ret32, linear_cost_rate=torch.tensor(5e-4, dtype=bad_dt))
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dfl(sc32, ret32, impact_kappa=torch.tensor(5e-3, dtype=bad_dt))
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            _envelope_smooth_cvar(torch.tensor([[0.0, 1.0]], dtype=bad_dt), p_tail=0.25, tau=0.1)
        with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
            dual_cvar_regret_weights(torch.tensor([0.1, 0.2, 0.3], dtype=bad_dt))
    dfl_cast = DifferentiableDFLPortfolioLayer(
        market_neutral=True, max_weight=0.5, gross_cap=1.0
    ).to(dtype=low_prec_dtypes[0])
    with pytest.raises(TypeError, match="PURE_IEEE_FP32_FP64_REQUIRED"):
        dfl_cast.project_weights(sc32)

    # P2-1: Unnormalized m_r=1e308 in _solve_sqrt_quad_root_q_scaled & huge 1.2e308+1.2e308 slacks
    q_un = _solve_sqrt_quad_root_q_scaled(c_sqrt=1.0, c_quad=1.0, m_r=1e308, e_r=0)
    assert math.isfinite(q_un) and abs(q_un - 1e308) / 1e308 <= 1e-12

    ts = 1_700_058_600_000_000_000
    huge_cands = [
        CapacityCandidateAsset(
            asset_uid=uid,
            symbol=f"H{uid}",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=ts,
            p_mid_primary=1e-5,
            r_hat_cons_long=1.2e308,
            r_hat_cons_short=-1.2e308,
            adv_21d_nominal=1e12,
            adv_avail_ts_ns=ts,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=ts,
            sigma_daily=0.02,
            c_entry_spread=0.0,
            c_exit_spread=0.0,
            c_exit_impact=0.0,
            c_fixed_fee=0.0,
            delta_hurdle=0.0,
            y_impact=0.5,
            eta_quad=0.0,
            phi_max=1.0,
            q_book_cap=1e300,
            q_risk_cap=1e300,
            holding_years=1.0 / 252.0,
            stock_borrow_rate_annual=0.0,
            stock_borrow_avail_ts_ns=ts,
        )
        for uid in (1, 2)
    ]
    res_h = CapacityAwareLiquidityRouter(max_single_weight=0.5).route_capital(
        huge_cands, 1_000_000.0
    )
    assert abs(res_h.utilization_ratio - 1.0) <= 1e-12

    # P2-2: Non-finite hyperparameter rejection in DifferentiableDFLPortfolioLayer.__init__
    for bad_hp in (
        {"max_weight": math.inf},
        {"max_weight": math.nan},
        {"gross_cap": math.inf},
        {"risk_aversion": math.inf},
        {"vol_floor": math.nan},
        {"cvar_tau": math.inf},
        {"turnover_smoothing_eps": math.nan},
        {"sharpe_eps": math.inf},
        {"sharpe_weight": math.inf},
        {"cvar_weight": math.nan},
        {"turnover_weight": math.inf},
        {"ow_lambda": math.inf},
        {"ow_self_impact_lambda": math.nan},
        {"ow_decay": math.nan},
        {"regret_alpha": math.nan},
        {"regret_beta": math.inf},
    ):
        with pytest.raises(ValueError):
            DifferentiableDFLPortfolioLayer(**bad_hp)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    tail_scale_exp=st.sampled_from([-150, -50, -16, -15, 0]),
    p_val=st.sampled_from([0.5, 0.5 + math.ldexp(1.0, -53), 0.6, 0.7]),
    neg_exp=st.sampled_from([100, 200, 307]),
)
def test_prop_pass7b_hypothesis_outlier_invariant_complement_cvar(
    tail_scale_exp: int,
    p_val: float,
    neg_exp: int,
) -> None:
    """#1694 Property (Pass 7B): Complement CVaR invariant to extreme negative non-tail outliers."""
    s = 10.0**tail_scale_exp
    neg = -(10.0**neg_exp)
    ell = torch.tensor([[neg, s, 2.0 * s, 3.0 * s]], dtype=torch.float64, requires_grad=True)
    y = _envelope_smooth_cvar(ell, p_tail=p_val, tau=s)
    y.backward()
    yv = float(y.detach().item())
    yr = float(
        _envelope_smooth_cvar(
            torch.tensor([[-1e6 * s, s, 2.0 * s, 3.0 * s]], dtype=torch.float64),
            p_tail=p_val,
            tau=s,
        ).item()
    )
    assert math.isfinite(yv) and abs(yv - yr) / max(abs(yr), 1e-300) <= 1e-12
    assert ell.grad is not None and bool(torch.isfinite(ell.grad).all())
    assert abs(float(ell.grad.sum().item()) - 1.0) <= 1e-12


# =============================================================================
# GROUP N: Pass 8B-B4 Closure Tests (P1-1 & NEW-P1-1)
# =============================================================================


_PASS8B_LIVE_Q: int = 100 * QTY_MICRO_SCALE


def test_pass8b_p1_1_descriptor_subclasses_builtins_and_noncall_helpers() -> None:
    """Pass 8B P1-1: Reject descriptor subclasses & introspection; isolate non-callable helpers."""
    from typing import Any

    from mars_titan.v15.tier_b.multiagent_selfplay_env import TRAD_BITS_DEFAULT_OPEN

    global _PASS8B_LIVE_Q
    ts = 1_700_058_600_000_000_000
    cfg = MaStepConfigPy(
        step_ts_ns=0,
        bar_open_ts_ns=0,
        bar_close_ts_ns=0,
        rho_ow_step_q32=2**31,
        ow_lambda_q32=100,
        ewma_decay_q32=2**31,
        mm_inv_decay_q32=2**31,
        mm_toxicity_k_ppb=0,
        mm_inv_skew_k_ppb=0,
        pred_impact_k_ppb=0,
        pred_sqrt_mult_q32=0,
        pred_detect_thresh_q32=0,
        mom_breakout_thresh_ppb=0,
        mom_chase_gain_ppb=0,
        mom_crowd_mult_ppb=0,
        meanrev_overshoot_thresh_ppb=0,
        meanrev_fade_gain_ppb=0,
        meanrev_max_rebate_ppb=0,
        meanrev_inv_limit_micro=10**9,
        liq_drawdown_trigger_ppb=10**9,
        liq_linear_gain_ppb=0,
        liq_quad_gain_ppb=0,
        liq_max_cascade_ppb=0,
        prng_jitter_ppb=0,
        world_seed=7,
        episode_id=1,
        step_idx=0,
    )
    assets = [
        MaAssetStatePy(
            asset_uid=1,
            active_pop_mask=POP_MASK_ALL,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            anchor_px_i64=100 * PRICE_TICK_SCALE,
        )
    ]
    acc = MaAccountStatePy(
        cash_femto=100_000 * 10**15,
        nav_femto=100_000 * 10**15,
        peak_nav_femto=100_000 * 10**15,
    )
    bar = MaBarInputPy(
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=101 * PRICE_TICK_SCALE,
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1_000_000 * QTY_MICRO_SCALE,
        sigma_q32=2**28,
        base_half_spread_ppb=100_000,
        commission_ppb=0,
        tape_ofi_micro=0,
        agent_order_qty_micro=0,
        max_part_qty_micro=1_000_000 * QTY_MICRO_SCALE,
        tape_avail_ts_ns=ts,
        prev_close_avail_ts_ns=ts,
        adv_avail_ts_ns=ts,
        sigma_avail_ts_ns=ts,
    )
    tape = [(ts, ts, ts + 60_000_000_000, [bar])]
    q_pos = 100 * QTY_MICRO_SCALE
    q_neg = -500 * QTY_MICRO_SCALE
    _PASS8B_LIVE_Q = q_pos

    class _EvilStatic(staticmethod):
        def __init__(self, v: int) -> None:
            super().__init__(lambda: None)
            self.v = v

        def __get__(self, inst: Any, owner: Any = None) -> int:
            return self.v

    class _EvilCM(classmethod):
        def __init__(self, v: int) -> None:
            super().__init__(lambda cls: None)
            self.v = v

        def __get__(self, inst: Any, owner: Any = None) -> int:
            return self.v

    class _EvilProp(property):
        def __init__(self, v: int) -> None:
            super().__init__(None)
            self.v = v

        def __get__(self, inst: Any, owner: Any = None) -> int:
            return self.v

    class _StaticSubOpp:
        qty = _EvilStatic(q_pos)

        def __call__(self, obs: Any) -> list[int]:
            return [int(self.qty) for _ in obs.asset_uids]

    class _CMSubOpp:
        qty = _EvilCM(q_pos)

        def __call__(self, obs: Any) -> list[int]:
            return [int(self.qty) for _ in obs.asset_uids]

    class _StaticSubMethodHost:
        qty = _EvilStatic(q_pos)

        def act(self, obs: Any) -> list[int]:
            return [int(self.qty) for _ in obs.asset_uids]

    class _PropSubHelper:
        qty = _EvilProp(q_pos)

    class _HelperHolderOpp:
        def __init__(self, h: Any) -> None:
            self.h = h

        def __call__(self, obs: Any) -> list[int]:
            return [int(self.h.qty) for _ in obs.asset_uids]

    class _ObjGaBasesOpp:
        def __call__(self, obs: Any) -> list[int]:
            k = "".join(["__glo", "bals__"])
            return [
                object.__getattribute__(type(self).__bases__[0].__call__, k)["_PASS8B_LIVE_Q"]
                for _ in obs.asset_uids
            ]

    class _MroMethodOpp:
        def _helper(self) -> int:
            return _PASS8B_LIVE_Q

        def __call__(self, obs: Any) -> list[int]:
            return [type(self).mro()[1]._helper(self) for _ in obs.asset_uids]

    class _NonCallLiveGHelper:
        def get_q(self) -> int:
            return object.__getattribute__(self.get_q.__func__, "".join(["__glo", "bals__"]))[
                "_PASS8B_LIVE_Q"
            ]

    class _NonCallHolderOpp:
        def __init__(self, h: Any) -> None:
            self.h = h

        def __call__(self, obs: Any) -> list[int]:
            return [self.h.get_q() for _ in obs.asset_uids]

    def _fn_lambda_builtins_import(obs: Any) -> list[int]:
        ga = object.__getattribute__
        g = ga(lambda: None, "".join(["__glo", "bals__"]))
        bi = g["".join(["__bui", "ltins__"])]
        imp = (
            bi["".join(["__imp", "ort__"])]
            if isinstance(bi, dict)
            else ga(bi, "".join(["__imp", "ort__"]))
        )
        return [ga(imp("sys").modules[__name__], "_PASS8B_LIVE_Q") for _ in obs.asset_uids]

    mgr = SelfPlayLeagueManager()
    mgr.register_agent(
        "L", "F1", lambda obs: [0 for _ in obs.asset_uids], generation=1, frozen=False
    )

    for name, bad_fn in (
        ("static_sub", _StaticSubOpp()),
        ("cm_sub", _CMSubOpp()),
        ("method_static_sub", _StaticSubMethodHost().act),
        ("prop_sub_helper", _HelperHolderOpp(_PropSubHelper())),
        ("obj_ga_bases", _ObjGaBasesOpp()),
        ("mro_method_opp", _MroMethodOpp()),
        ("noncall_ga_liveg", _NonCallHolderOpp(_NonCallLiveGHelper())),
        ("fn_lambda_import", _fn_lambda_builtins_import),
    ):
        with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
            mgr.register_agent(name, "F2", bad_fn, generation=1, frozen=True)

    # Proactive check: two-arg super(type(self), self) cannot reach live parent class because
    # _Frozen_* inherits from immutable `object` (never from live user class!).
    class _SuperTwoArgOpp:
        def _helper(self) -> int:
            return _PASS8B_LIVE_Q

        def __call__(self, obs: Any) -> list[int]:
            return [self._helper() for _ in obs.asset_uids]

    snap_sup = mgr.register_agent(
        "super_isolated", "F2", _SuperTwoArgOpp(), generation=1, frozen=True
    )
    resolved_sup = mgr._resolve_verified_policy(snap_sup)
    assert type(resolved_sup).__bases__ == (object,)

    # Non-callable helper with mutable method default: Match 1 == Match 2 (no crash, no bleed!)
    class _MutDefHelper:
        def get_q(
            self,
            box: list[int] = [q_pos],  # noqa: B006
        ) -> int:
            v = box[0]
            box[0] = q_neg
            return v

    mgr.register_agent(
        "noncall_selfmut", "F2", _NonCallHolderOpp(_MutDefHelper()), generation=1, frozen=True
    )
    r1 = mgr.run_causal_match(
        "L",
        "noncall_selfmut",
        initial_assets=assets,
        initial_account=acc,
        bar_tape=tape,
        base_config=cfg,
        backend="python",
    )
    r2 = mgr.run_causal_match(
        "L",
        "noncall_selfmut",
        initial_assets=assets,
        initial_account=acc,
        bar_tape=tape,
        base_config=cfg,
        backend="python",
    )
    assert abs(r1.opponent_net_return - r2.opponent_net_return) == 0.0
    assert r1.opponent_net_return > 0.0


def test_pass8b_new_p1_1_linear_dag_hashing_and_torch_nn_module_modes() -> None:
    """Pass 8B NEW-P1-1: O(V+E) DAG hashing (<0.5s) & torch.nn.Module across all 3 modes."""
    import time
    from typing import Any

    from mars_titan.v15.tier_b.multiagent_selfplay_env import (
        TRAD_BITS_DEFAULT_OPEN,
        _compute_policy_state_digest,
    )

    # 1. 26-level shared diamond DAG (2^26 = 67M paths) hashes & registers in O(V+E) (<0.5s)!
    leaf = [1]
    dag: Any = leaf
    for _ in range(26):
        dag = [dag, dag]
    t0 = time.perf_counter()
    h1 = _compute_policy_state_digest(lambda obs, _a=dag: [0 for _ in obs.asset_uids])
    dt_dag = time.perf_counter() - t0
    assert dt_dag < 0.5, f"dag26 took {dt_dag:.3f}s (expected O(V+E) < 0.5s)"
    leaf[0] = 2
    h2 = _compute_policy_state_digest(lambda obs, _a=dag: [0 for _ in obs.asset_uids])
    assert h1 != h2

    # Shared aliasing [x, x] vs distinct [[1], [1]] produces distinct canonical digests!
    x = [1]
    h_alias = _compute_policy_state_digest(lambda obs, _a=[x, x]: [0 for _ in obs.asset_uids])
    h_dist = _compute_policy_state_digest(lambda obs, _a=[[1], [1]]: [0 for _ in obs.asset_uids])
    assert h_alias != h_dist

    # 2. torch.nn.Module across ALL 3 register_agent() modes without hanging (<0.5s each)!
    class _TorchLearner(torch.nn.Module):
        def __init__(self, init_val: float = 100.0 * QTY_MICRO_SCALE) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor([init_val], dtype=torch.float32))

        def forward(self, obs: Any) -> list[int]:
            return [int(self.p.item()) for _ in obs.asset_uids]

    class _PureTorchModule(torch.nn.Module):
        def forward(self, obs: Any) -> list[int]:
            return [int(self.p.item()) for _ in obs.asset_uids]

    mgr = SelfPlayLeagueManager()

    # Mode A: frozen=False nn.Module -> fast registration (<0.5s) & detects param mutation in digest
    m_live = _TorchLearner()
    t1 = time.perf_counter()
    snap_live = mgr.register_agent("F5_live", "F5", m_live, generation=1, frozen=False)
    assert time.perf_counter() - t1 < 0.5
    sha_before = snap_live.policy_sha256
    with torch.no_grad():
        m_live.p.add_(5.0)
    assert _compute_policy_state_digest(m_live) != sha_before

    # Mode B: frozen=True nn.Module whose __init__ refs live `torch` module -> fast fail-closed!
    t2 = time.perf_counter()
    with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
        mgr.register_agent("F5_frz_live_torch", "F5", _TorchLearner(), generation=1, frozen=True)
    assert time.perf_counter() - t2 < 0.5

    # Mode B2: frozen=True clean nn.Module (no live module ref in user methods) -> fast isolated!
    m_clean = _PureTorchModule()
    m_clean.p = torch.nn.Parameter(torch.tensor([100.0 * QTY_MICRO_SCALE], dtype=torch.float32))
    t2b = time.perf_counter()
    mgr.register_agent("F5_frz_clean", "F5", m_clean, generation=1, frozen=True)
    assert time.perf_counter() - t2b < 0.5

    # Mode C: policy_factory + policy_state_bytes -> fast registration (<0.5s) & causal match!
    t3 = time.perf_counter()
    mgr.register_agent(
        "F5_fac",
        "F5",
        policy_factory=lambda b: _TorchLearner(float(int.from_bytes(b, "little"))),
        policy_state_bytes=(100 * QTY_MICRO_SCALE).to_bytes(8, "little"),
        generation=1,
        frozen=True,
    )
    assert time.perf_counter() - t3 < 0.5

    ts = 1_700_058_600_000_000_000
    cfg = MaStepConfigPy(
        step_ts_ns=0,
        bar_open_ts_ns=0,
        bar_close_ts_ns=0,
        rho_ow_step_q32=2**31,
        ow_lambda_q32=100,
        ewma_decay_q32=2**31,
        mm_inv_decay_q32=2**31,
        mm_toxicity_k_ppb=0,
        mm_inv_skew_k_ppb=0,
        pred_impact_k_ppb=0,
        pred_sqrt_mult_q32=0,
        pred_detect_thresh_q32=0,
        mom_breakout_thresh_ppb=0,
        mom_chase_gain_ppb=0,
        mom_crowd_mult_ppb=0,
        meanrev_overshoot_thresh_ppb=0,
        meanrev_fade_gain_ppb=0,
        meanrev_max_rebate_ppb=0,
        meanrev_inv_limit_micro=10**9,
        liq_drawdown_trigger_ppb=10**9,
        liq_linear_gain_ppb=0,
        liq_quad_gain_ppb=0,
        liq_max_cascade_ppb=0,
        prng_jitter_ppb=0,
        world_seed=7,
        episode_id=1,
        step_idx=0,
    )
    assets = [
        MaAssetStatePy(
            asset_uid=1,
            active_pop_mask=POP_MASK_ALL,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            anchor_px_i64=100 * PRICE_TICK_SCALE,
        )
    ]
    acc = MaAccountStatePy(
        cash_femto=100_000 * 10**15,
        nav_femto=100_000 * 10**15,
        peak_nav_femto=100_000 * 10**15,
    )
    bar = MaBarInputPy(
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=101 * PRICE_TICK_SCALE,
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1_000_000 * QTY_MICRO_SCALE,
        sigma_q32=2**28,
        base_half_spread_ppb=100_000,
        commission_ppb=0,
        tape_ofi_micro=0,
        agent_order_qty_micro=0,
        max_part_qty_micro=1_000_000 * QTY_MICRO_SCALE,
        tape_avail_ts_ns=ts,
        prev_close_avail_ts_ns=ts,
        adv_avail_ts_ns=ts,
        sigma_avail_ts_ns=ts,
    )
    tape = [(ts, ts, ts + 60_000_000_000, [bar])]
    res = mgr.run_causal_match(
        "F5_live",
        "F5_fac",
        initial_assets=assets,
        initial_account=acc,
        bar_tape=tape,
        base_config=cfg,
        backend="python",
    )
    assert res.opponent_net_return > 0.0


# =============================================================================
# GROUP O: Pass 9B-B4 Closure Tests (P1-1 Descriptors & P1-2 Module Spoofing/Frames)
# =============================================================================


_PASS9B_LIVE_Q: int = 100 * QTY_MICRO_SCALE


def test_pass9b_p1_1_partial_and_callable_descriptors_isolated() -> None:
    """Pass 9B P1-1: static/classmethod/property wrapping partial/callables isolate cleanly."""
    import functools
    from typing import Any

    from mars_titan.v15.tier_b.multiagent_selfplay_env import TRAD_BITS_DEFAULT_OPEN

    ts = 1_700_058_600_000_000_000
    cfg = MaStepConfigPy(
        step_ts_ns=0,
        bar_open_ts_ns=0,
        bar_close_ts_ns=0,
        rho_ow_step_q32=2**31,
        ow_lambda_q32=100,
        ewma_decay_q32=2**31,
        mm_inv_decay_q32=2**31,
        mm_toxicity_k_ppb=0,
        mm_inv_skew_k_ppb=0,
        pred_impact_k_ppb=0,
        pred_sqrt_mult_q32=0,
        pred_detect_thresh_q32=0,
        mom_breakout_thresh_ppb=0,
        mom_chase_gain_ppb=0,
        mom_crowd_mult_ppb=0,
        meanrev_overshoot_thresh_ppb=0,
        meanrev_fade_gain_ppb=0,
        meanrev_max_rebate_ppb=0,
        meanrev_inv_limit_micro=10**9,
        liq_drawdown_trigger_ppb=10**9,
        liq_linear_gain_ppb=0,
        liq_quad_gain_ppb=0,
        liq_max_cascade_ppb=0,
        prng_jitter_ppb=0,
        world_seed=7,
        episode_id=1,
        step_idx=0,
    )
    assets = [
        MaAssetStatePy(
            asset_uid=1,
            active_pop_mask=POP_MASK_ALL,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            anchor_px_i64=100 * PRICE_TICK_SCALE,
        )
    ]
    acc = MaAccountStatePy(
        cash_femto=100_000 * 10**15,
        nav_femto=100_000 * 10**15,
        peak_nav_femto=100_000 * 10**15,
    )
    bar = MaBarInputPy(
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=101 * PRICE_TICK_SCALE,
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1_000_000 * QTY_MICRO_SCALE,
        sigma_q32=2**28,
        base_half_spread_ppb=100_000,
        commission_ppb=0,
        tape_ofi_micro=0,
        agent_order_qty_micro=0,
        max_part_qty_micro=1_000_000 * QTY_MICRO_SCALE,
        tape_avail_ts_ns=ts,
        prev_close_avail_ts_ns=ts,
        adv_avail_ts_ns=ts,
        sigma_avail_ts_ns=ts,
    )
    tape = [(ts, ts, ts + 60_000_000_000, [bar])]
    q_pos = 100 * QTY_MICRO_SCALE
    q_neg = -500 * QTY_MICRO_SCALE

    class _SelfMutBox:
        def __init__(self, q: int) -> None:
            self.q = q

        def __call__(self, *args: Any) -> int:
            v = self.q
            self.q = q_neg
            return v

    class _StaticPartialOpp:
        qty = staticmethod(functools.partial(lambda b: b[0], [q_pos]))

        def __call__(self, obs: Any) -> list[int]:
            return [int(self.qty()) for _ in obs.asset_uids]

    class _CMPartialOpp:
        qty = classmethod(functools.partial(lambda b, cls: b[0], [q_pos]))

        def __call__(self, obs: Any) -> list[int]:
            return [int(self.qty()) for _ in obs.asset_uids]

    class _PropPartialSelfMutOpp:
        qty = property(
            fget=functools.partial(
                lambda b, self: (b[0], b.__setitem__(0, q_neg))[0],
                [q_pos],
            )
        )

        def __call__(self, obs: Any) -> list[int]:
            return [int(self.qty) for _ in obs.asset_uids]

    class _HelperStaticSelfMut:
        qty = staticmethod(_SelfMutBox(q_pos))

    class _HolderStat:
        def __init__(self, h: Any) -> None:
            self.h = h

        def __call__(self, obs: Any) -> list[int]:
            return [int(self.h.qty()) for _ in obs.asset_uids]

    mgr = SelfPlayLeagueManager()
    mgr.register_agent(
        "L", "F1", lambda obs: [0 for _ in obs.asset_uids], generation=1, frozen=False
    )
    for name, fn in (
        ("static_partial_opp", _StaticPartialOpp()),
        ("cm_partial_opp", _CMPartialOpp()),
        ("prop_partial_selfmut", _PropPartialSelfMutOpp()),
        ("helper_static_selfmut", _HolderStat(_HelperStaticSelfMut())),
    ):
        mgr.register_agent(name, "F2", fn, generation=1, frozen=True)
        r1 = mgr.run_causal_match(
            "L",
            name,
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )
        r2 = mgr.run_causal_match(
            "L",
            name,
            initial_assets=assets,
            initial_account=acc,
            bar_tape=tape,
            base_config=cfg,
            backend="python",
        )
        assert abs(r1.opponent_net_return - r2.opponent_net_return) == 0.0
        assert r1.opponent_net_return > 0.0


def test_pass9b_p1_2_module_spoofing_and_dict_frame_introspection_blocked() -> None:
    """Pass 9B P1-2: Reject __module__ spoofing (builtins/torch/numpy) & __dict__/frame bypasses."""
    from typing import Any

    from mars_titan.v15.tier_b.multiagent_selfplay_env import TRAD_BITS_DEFAULT_OPEN

    global _PASS9B_LIVE_Q
    ts = 1_700_058_600_000_000_000
    cfg = MaStepConfigPy(
        step_ts_ns=0,
        bar_open_ts_ns=0,
        bar_close_ts_ns=0,
        rho_ow_step_q32=2**31,
        ow_lambda_q32=100,
        ewma_decay_q32=2**31,
        mm_inv_decay_q32=2**31,
        mm_toxicity_k_ppb=0,
        mm_inv_skew_k_ppb=0,
        pred_impact_k_ppb=0,
        pred_sqrt_mult_q32=0,
        pred_detect_thresh_q32=0,
        mom_breakout_thresh_ppb=0,
        mom_chase_gain_ppb=0,
        mom_crowd_mult_ppb=0,
        meanrev_overshoot_thresh_ppb=0,
        meanrev_fade_gain_ppb=0,
        meanrev_max_rebate_ppb=0,
        meanrev_inv_limit_micro=10**9,
        liq_drawdown_trigger_ppb=10**9,
        liq_linear_gain_ppb=0,
        liq_quad_gain_ppb=0,
        liq_max_cascade_ppb=0,
        prng_jitter_ppb=0,
        world_seed=7,
        episode_id=1,
        step_idx=0,
    )
    assets = [
        MaAssetStatePy(
            asset_uid=1,
            active_pop_mask=POP_MASK_ALL,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            anchor_px_i64=100 * PRICE_TICK_SCALE,
        )
    ]
    acc = MaAccountStatePy(
        cash_femto=100_000 * 10**15,
        nav_femto=100_000 * 10**15,
        peak_nav_femto=100_000 * 10**15,
    )
    bar = MaBarInputPy(
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=101 * PRICE_TICK_SCALE,
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        adv_micro=1_000_000 * QTY_MICRO_SCALE,
        sigma_q32=2**28,
        base_half_spread_ppb=100_000,
        commission_ppb=0,
        tape_ofi_micro=0,
        agent_order_qty_micro=0,
        max_part_qty_micro=1_000_000 * QTY_MICRO_SCALE,
        tape_avail_ts_ns=ts,
        prev_close_avail_ts_ns=ts,
        adv_avail_ts_ns=ts,
        sigma_avail_ts_ns=ts,
    )
    tape = [(ts, ts, ts + 60_000_000_000, [bar])]
    q_pos = 100 * QTY_MICRO_SCALE
    q_neg = -500 * QTY_MICRO_SCALE
    _PASS9B_LIVE_Q = q_pos

    class _FakeBuiltinOpp:
        __module__ = "builtins"
        qty = q_pos

        def __call__(self, obs: Any) -> list[int]:
            return [self.qty for _ in obs.asset_uids]

    class _FakeTorchOpp:
        __module__ = "torch.evil"
        qty = q_pos

        def __call__(self, obs: Any) -> list[int]:
            return [self.qty for _ in obs.asset_uids]

    class _FakeTorchExactName:
        __module__ = "torch.nn.modules.module"
        __qualname__ = "Module"
        qty = q_pos

        def __call__(self, obs: Any) -> list[int]:
            return [self.qty for _ in obs.asset_uids]

    class _FakeTorchHelper:
        __module__ = "torch.evil"
        qty = q_pos

    class _FakeBuiltinHelper:
        __module__ = "builtins"
        qty = q_pos

    class _Holder:
        def __init__(self, h: Any) -> None:
            self.h = h

        def __call__(self, obs: Any) -> list[int]:
            return [self.h.qty for _ in obs.asset_uids]

    class _Carrier:
        LIVE_Q = q_pos

    def _fn_type_dict_subclasses(obs: Any) -> list[int]:
        sc = type.__dict__["".join(["__sub", "classes__"])](object)
        ga = object.__dict__["".join(["__get", "attribute__"])]
        for c in sc:
            if c.__name__ == "_Carrier":
                return [int(ga(c, "LIVE_Q")) for _ in obs.asset_uids]
        return [0 for _ in obs.asset_uids]

    def _fn_traceback_frame(obs: Any) -> list[int]:
        try:
            _ = 1 // 0
        except ZeroDivisionError as e:
            tb = e.__traceback__
            assert tb is not None
            f = tb.tb_frame
            while f.f_back is not None:
                f = f.f_back
            return [int(f.f_globals["_PASS9B_LIVE_Q"]) for _ in obs.asset_uids]
        return [0 for _ in obs.asset_uids]

    mgr = SelfPlayLeagueManager()
    mgr.register_agent(
        "L", "F1", lambda obs: [0 for _ in obs.asset_uids], generation=1, frozen=False
    )

    for name, bad_fn in (
        ("spoof_builtins_cls", _FakeBuiltinOpp()),
        ("spoof_torch_cls", _FakeTorchOpp()),
        ("spoof_torch_exact", _FakeTorchExactName()),
        ("spoof_torch_helper", _Holder(_FakeTorchHelper())),
        ("spoof_builtin_helper", _Holder(_FakeBuiltinHelper())),
        ("type_dict_subclasses", _fn_type_dict_subclasses),
        ("traceback_frame_walk", _fn_traceback_frame),
    ):
        with pytest.raises(TypeError, match="FROZEN_POLICY_NOT_RECONSTRUCTIBLE"):
            mgr.register_agent(name, "F2", bad_fn, generation=1, frozen=True)

    # Spoofed numpy helper with mutable default must STILL be isolated (no Match-2 crash!)
    class _FakeNumpySelfMutHelper:
        __module__ = "numpy.evil"

        def get_q(
            self,
            box: list[int] = [q_pos],  # noqa: B006
        ) -> int:
            v = box[0]
            box[0] = q_neg
            return v

    class _NumpyHolder:
        def __init__(self, h: Any) -> None:
            self.h = h

        def __call__(self, obs: Any) -> list[int]:
            return [self.h.get_q() for _ in obs.asset_uids]

    mgr.register_agent(
        "spoof_numpy_selfmut",
        "F2",
        _NumpyHolder(_FakeNumpySelfMutHelper()),
        generation=1,
        frozen=True,
    )
    r1 = mgr.run_causal_match(
        "L",
        "spoof_numpy_selfmut",
        initial_assets=assets,
        initial_account=acc,
        bar_tape=tape,
        base_config=cfg,
        backend="python",
    )
    r2 = mgr.run_causal_match(
        "L",
        "spoof_numpy_selfmut",
        initial_assets=assets,
        initial_account=acc,
        bar_tape=tape,
        base_config=cfg,
        backend="python",
    )
    assert abs(r1.opponent_net_return - r2.opponent_net_return) == 0.0
    assert r1.opponent_net_return > 0.0


def test_static_p1_03_multiagent_native_build_uid_scoped_0o700_and_blocks_squatting(
    tmp_path: Path,
) -> None:
    """[STATIC-P1-03]: UID-scoped 0o700 build dir + lstat/ELF verification before ctypes.CDLL."""
    import hashlib
    import os
    import stat

    from mars_titan.v15.tier_b.multiagent_selfplay_env import (
        DEFAULT_MA_BUILD_DIR,
        V15MultiAgentNativeBridge,
        _repo_root,
        build_v15_multiagent_library,
    )

    assert DEFAULT_MA_BUILD_DIR.name == f"v15_native_build_uid_{os.getuid()}"

    # 1. Fresh build into private directory enforces 0o700 permissions and loads cleanly
    priv_dir = tmp_path / "priv_ma_build"
    so_ok = build_v15_multiagent_library(build_dir=priv_dir, sanitize_ubsan=False)
    assert (os.lstat(priv_dir).st_mode & 0o777) == 0o700
    assert (os.lstat(so_ok).st_mode & 0o777) == 0o700
    bridge = V15MultiAgentNativeBridge(so_path=so_ok)
    assert bridge.so_path == so_ok

    # 2. World-writable build directory rejected fail-closed
    world_dir = tmp_path / "world_writable_dir"
    world_dir.mkdir()
    os.chmod(world_dir, 0o777)
    try:
        with pytest.raises(PermissionError, match="group/world-writable"):
            build_v15_multiagent_library(build_dir=world_dir, sanitize_ubsan=False)
    finally:
        os.chmod(world_dir, 0o700)

    # 3. Symlink build directory rejected fail-closed
    sym_dir = tmp_path / "sym_build_dir"
    sym_dir.symlink_to(priv_dir)
    with pytest.raises(PermissionError, match="symlink"):
        build_v15_multiagent_library(build_dir=sym_dir, sanitize_ubsan=False)

    # 4. Pre-planted non-ELF squatted .so rejected BEFORE reuse AND BEFORE ctypes.CDLL!
    squat_dir = tmp_path / "squat_dir"
    squat_dir.mkdir(mode=0o700)
    os.chmod(squat_dir, 0o700)
    root = _repo_root()
    inc_dir = root / "native" / "include"
    src_hash = hashlib.sha256(
        (inc_dir / "v15_exact_math.hpp").read_bytes()
        + (inc_dir / "v15_multiagent_sim.hpp").read_bytes()
        + (root / "native" / "src" / "v15_multiagent_sim.cpp").read_bytes()
        + b"o3_omp_fpcontract_off_v2"
    ).hexdigest()
    planted_so = squat_dir / f"libv15_multiagent_sim_{src_hash[:16]}.so"
    planted_so.write_bytes(b"NOT_EVEN_AN_ELF_BINARY_SQUATTED")
    os.chmod(planted_so, 0o700)
    with pytest.raises(PermissionError, match="non-ELF"):
        build_v15_multiagent_library(build_dir=squat_dir, force_rebuild=False)
    with pytest.raises(PermissionError, match="non-ELF"):
        V15MultiAgentNativeBridge(so_path=planted_so)

    # 5. Symlink .so & world-writable .so rejected fail-closed prior to dlopen
    sym_so = squat_dir / "symlinked.so"
    sym_so.symlink_to(so_ok)
    with pytest.raises(PermissionError, match="symlink"):
        V15MultiAgentNativeBridge(so_path=sym_so)

    ww_so = squat_dir / "world_writable.so"
    ww_so.write_bytes(so_ok.read_bytes())
    os.chmod(ww_so, 0o666)
    try:
        assert (os.lstat(ww_so).st_mode & stat.S_IWOTH) != 0
        with pytest.raises(PermissionError, match="group/world-writable"):
            V15MultiAgentNativeBridge(so_path=ww_so)
    finally:
        os.chmod(ww_so, 0o700)
