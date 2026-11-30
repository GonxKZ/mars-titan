"""Dataset V14 Track 3B: ``quant34_v2``, ``intraday_10tf_v2``, and ``intraday_traj_v2``.

Closes EVERY defect identified in forensic audit ``#930``:
  1. ``quant34_v2`` (CSR ``v14_csr_block_1``, ``34`` live equity channels, bit-packed mask):
     - Permanently prunes the 6 structurally dead crypto-only channels ``[34:40]`` of ``quant40``.
     - Replaces adjusted-price Amihud (``close_adj * vol_adj``) with strictly causal
       unadjusted raw-tape Amihud (``|r_cc| / (raw_dollar_vol + 1.0)`` where ``raw_dollar_vol``
       is ``raw_rth_close * raw_rth_volume`` in US or BaoStock ``amount`` in CN), eliminating
       retrospective dividend back-adjustment lookahead completely.
  2. ``intraday_10tf_v2`` (CSR ``v14_csr_block_1``, ``[NNZ, 10, 16]`` + ``tickers_subset.json``)
     and ``intraday_traj_v2`` (CSR ``v14_csr_block_1``, ``[NNZ, S, 6]`` + ``tickers_subset.json``):
     - Fixes ALL 3 US + 4-5 CN dead/constant columns on ``1h, 4h, 1d, 1w, 1mo, 1y``:
       * ``amihud_illiquidity`` (col 5): strictly unadjusted raw dollar volume (zero dividend
         back-adjustment leak; scale-invariant fallback if raw tape missing on an early bar).
       * ``lo_mackinlay_vr_hurst`` (col 11): causal rolling 16-bar (``q = 4``) variance ratio
         across consecutive bars on ``1d``, ``4h``, and CN ``1h`` (instead of requiring >= 16
         sub-bars inside a single day/4h bar!).
       * ``bar_completeness_entropy`` (col 14): market-aware rolling trading-day completeness
         (fraction of expected calendar sessions traded in trailing window) blended with
         trailing multi-bar volume Shannon entropy (5d / 21d / 63d / 252d), strictly
         non-constant across ALL 10 timeframes in BOTH US and CN.
     - Supports fast stream-copy of verified ``1m..30m`` intraday TFs (and ``intraday_traj``)
       from existing v13 dense blocks mapped by exact ticker name & epoch day, OR full
       computation from intraday/daily bars.
     - Mechanically enforces ``allow_dead_columns=False`` across ALL ``10 x 16 = 160``
       channels (and ALL ``S x 6`` trajectory channels).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from mars_titan.data.crypto_context_v13 import (
    SealViolationError,
    assert_pre2024_days,
    epoch_day_to_iso,
    refuse_sealed_path,
)
from mars_titan.data.csr_block_v14 import write_csr_feature_block
from mars_titan.data.multires_10tf_vectorized_v13 import (
    FEATURES_PER_TF_10,
    IDX_1D,
    IDX_COHERENCE,
    IDX_VR_HURST,
    MACRO_TIMEFRAMES,
    TIMEFRAMES_10,
    TRAJ_FEATURES_6,
    TRAJ_SLICES,
    _microstructure_block,
    _safe_clip,
    aggregate_intraday_groups,
    apply_cross_scale,
    period_available_epoch,
    trajectory_slices,
)
from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
    CRYPTO_NATIVE_CHANNEL_START,
    OBSESSIVE_QUANT_FEATURE_NAMES,
    compute_obsessive_quant_features_causal,
)

__all__ = [
    "EXPECTED_BARS_PER_TF_BY_MARKET",
    "IDX_AMIHUD",
    "IDX_COMP_ENTROPY",
    "INTRADAY_10TF_V2_BLOCK_NAME",
    "INTRADAY_10TF_V2_FLAT_NAMES",
    "INTRADAY_TRAJ_V2_BLOCK_NAME",
    "QUANT34_AMIHUD_IDX",
    "QUANT34_BLOCK_NAME",
    "QUANT34_DVOL_SURGE_IDX",
    "QUANT34_FEATURE_NAMES",
    "QUANT34_NUM_FEATURES",
    "compute_causal_rolling_vr_q4",
    "compute_causal_session_completeness",
    "compute_causal_volume_entropy",
    "compute_intraday_10tf_v2_from_daily_and_intraday",
    "compute_intraday_traj_v2_csr",
    "compute_quant34_v2",
    "compute_unadjusted_amihud",
    "dense_panel_to_csr",
    "load_lake_daily_with_raw_tape",
    "stream_upgrade_v13_intraday_10tf_to_csr",
    "stream_upgrade_v13_traj_to_csr",
    "write_intraday_10tf_v2_csr",
    "write_intraday_traj_v2_csr",
    "write_quant34_v2_csr",
]

QUANT34_BLOCK_NAME: str = "quant34_v2"
INTRADAY_10TF_V2_BLOCK_NAME: str = "intraday_10tf_v2"
INTRADAY_TRAJ_V2_BLOCK_NAME: str = "intraday_traj_v2"

QUANT34_FEATURE_NAMES: tuple[str, ...] = tuple(
    OBSESSIVE_QUANT_FEATURE_NAMES[:CRYPTO_NATIVE_CHANNEL_START]
)
QUANT34_NUM_FEATURES: int = len(QUANT34_FEATURE_NAMES)
assert QUANT34_NUM_FEATURES == 34

QUANT34_AMIHUD_IDX: int = QUANT34_FEATURE_NAMES.index("amihud_illiquidity_21")
QUANT34_KYLE_IDX: int = QUANT34_FEATURE_NAMES.index("kyle_lambda_proxy_21")
QUANT34_DVOL_SURGE_IDX: int = QUANT34_FEATURE_NAMES.index("dollar_volume_surge_21")
QUANT34_XSEC_IDX: int = QUANT34_FEATURE_NAMES.index("xsec_dispersion_entropy")

IDX_PARKINSON: int = FEATURES_PER_TF_10.index("parkinson_vol")
IDX_AMIHUD: int = FEATURES_PER_TF_10.index("amihud_illiquidity")
IDX_SIGNED_JUMP: int = FEATURES_PER_TF_10.index("signed_jump_bipower_ratio")
IDX_COMP_ENTROPY: int = FEATURES_PER_TF_10.index("bar_completeness_entropy")
_SQRT_4LN2: float = math.sqrt(4.0 * math.log(2.0))

INTRADAY_10TF_V2_FLAT_NAMES: tuple[str, ...] = tuple(
    f"{tf}:{ch}" for tf in TIMEFRAMES_10 for ch in FEATURES_PER_TF_10
)
assert len(INTRADAY_10TF_V2_FLAT_NAMES) == 160

EXPECTED_BARS_PER_TF_BY_MARKET: dict[str, dict[str, float]] = {
    "US": {
        "1m": 390.0,
        "5m": 78.0,
        "15m": 26.0,
        "30m": 13.0,
        "1h": 7.0,
        "4h": 2.0,
        "1d": 1.0,
        "1w": 5.0,
        "1mo": 21.0,
        "1y": 252.0,
    },
    "CN": {
        "1m": 240.0,
        "5m": 48.0,
        "15m": 16.0,
        "30m": 8.0,
        "1h": 4.0,
        "4h": 1.0,
        "1d": 1.0,
        "1w": 5.0,
        "1mo": 21.0,
        "1y": 252.0,
    },
}

_RELATIVE_VOL_WINDOW: int = 252
_RELATIVE_VOL_MIN_BARS: int = 21


# ---------------------------------------------------------------------------
# Strictly causal NumPy primitives (0.0 future leak, dividend-invariant)
# ---------------------------------------------------------------------------


def _rebase_panel_to_first_close(
    panel: Mapping[str, np.ndarray], base: float = 100.0
) -> dict[str, np.ndarray]:
    """Rebase every asset to ``base`` at its first valid close (cancels future uniform scaling)."""
    close = np.asarray(panel["close"], dtype=np.float64)
    valid = np.isfinite(close) & (close > 0.0)
    first = np.argmax(valid, axis=0)
    anchor = np.where(valid.any(axis=0), close[first, np.arange(close.shape[1])], 1.0)
    out: dict[str, np.ndarray] = {}
    for name, values in panel.items():
        arr = np.asarray(values, dtype=np.float64)
        out[name] = arr * anchor / base if name == "volume" else arr / anchor * base
    return out


def _trailing_relative_volume(
    volume: np.ndarray,
    window: int = _RELATIVE_VOL_WINDOW,
    min_bars: int = _RELATIVE_VOL_MIN_BARS,
) -> np.ndarray:
    """Strictly causal volume divided by trailing mean volume (cancels future split factors)."""
    vol = np.asarray(volume, dtype=np.float64)
    ok = np.isfinite(vol) & (vol >= 0.0)
    run_sum = np.cumsum(np.where(ok, vol, 0.0), axis=0)
    run_cnt = np.cumsum(ok, axis=0, dtype=np.int64)
    win_sum, win_cnt = run_sum.copy(), run_cnt.copy()
    if vol.shape[0] > window:
        win_sum[window:] -= run_sum[:-window]
        win_cnt[window:] -= run_cnt[:-window]
    mean = win_sum / np.maximum(win_cnt, 1)
    good = ok & (win_cnt >= int(min_bars)) & (mean > 0.0)
    return np.where(good, vol / np.where(good, mean, 1.0), np.nan)


def _equal_weight_benchmark(close: np.ndarray) -> np.ndarray:
    c = np.asarray(close, dtype=np.float64)
    valid = np.isfinite(c) & (c > 1e-12) & (c < 1e15)
    pair = np.zeros_like(valid)
    pair[1:] = valid[1:] & valid[:-1]
    safe = np.where(valid, c, 1.0)
    log_ret = np.zeros_like(c)
    log_ret[1:] = np.where(pair[1:], np.log(safe[1:] / safe[:-1]), 0.0)
    log_ret = np.clip(log_ret, -2.0, 2.0)
    n_valid = pair.sum(axis=1)
    mean_ret = (log_ret * pair).sum(axis=1) / np.maximum(n_valid, 1)
    return np.exp(np.cumsum(mean_ret))


def _causal_rolling_mean_2d(
    values: np.ndarray,
    valid: np.ndarray,
    window: int,
    *,
    min_periods: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """O(T*N) strictly causal trailing masked rolling mean in FP64."""
    w = max(1, int(window))
    v = np.where(valid, np.asarray(values, dtype=np.float64), 0.0)
    m = valid.astype(np.int64)
    cs_v = np.cumsum(v, axis=0)
    cs_m = np.cumsum(m, axis=0)
    win_v = cs_v.copy()
    win_m = cs_m.copy()
    if v.shape[0] > w:
        win_v[w:] -= cs_v[:-w]
        win_m[w:] -= cs_m[:-w]
    ok = win_m >= int(min_periods)
    mean = np.where(ok, win_v / np.maximum(win_m, 1), 0.0)
    return mean, ok


def compute_unadjusted_amihud(
    log_ret: np.ndarray,
    raw_dollar_vol: np.ndarray,
    *,
    fallback_rel_vol: np.ndarray | None = None,
    clip_hi: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal unadjusted-tape Amihud illiquidity (ZERO dividend back-adjustment leak).

    Uses ``|log_ret| * 1e6 / max(raw_dollar_vol, 1.0)`` wherever unadjusted ``raw_dollar_vol``
    is finite and positive. Where raw tape is missing, optionally uses a scale-invariant
    relative-volume fallback (which cancels BOTH splits and dividends!) or leaves masked.
    """
    lr = np.asarray(log_ret, dtype=np.float64)
    rdv = np.asarray(raw_dollar_vol, dtype=np.float64)
    has_lr = np.isfinite(lr)
    has_raw = np.isfinite(rdv) & (rdv > 0.0)
    if fallback_rel_vol is not None:
        rv = np.asarray(fallback_rel_vol, dtype=np.float64)
        has_fb = (~has_raw) & np.isfinite(rv) & (rv > 0.0)
        eff_dv = np.where(has_raw, rdv, np.where(has_fb, 1.0e6 * np.maximum(rv, 1e-4), np.nan))
        ok = has_lr & (has_raw | has_fb)
    else:
        eff_dv = np.where(has_raw, rdv, np.nan)
        ok = has_lr & has_raw
    safe_dv = np.where(ok, np.maximum(eff_dv, 1.0), 1.0)
    raw_ami = np.where(ok, np.abs(np.where(has_lr, lr, 0.0)) * 1.0e6 / safe_dv, 0.0)
    val = np.where(ok, np.clip(np.log1p(np.maximum(raw_ami, 0.0)), 0.0, float(clip_hi)), 0.0)
    return val, ok


def compute_causal_rolling_vr_q4(
    returns: np.ndarray,
    *,
    window: int = 16,
    q: int = 4,
    min_obs: int = 6,
) -> np.ndarray:
    """Strictly causal rolling Lo-MacKinlay Variance Ratio across consecutive bars.

    For each position ``t`` (and each asset column if 2-D ``[T, N]``), gathers up to the
    trailing ``window`` valid (finite) bar returns strictly ``<= t`` and computes:
        ``VR(q) - 1 = Var(sum_{k=0}^{q-1} r_{j-k}) / (q * Var(r)) - 1``
    clipped to ``[-1.0, 2.0]``. Returns ``0.0`` during warmup (< ``min_obs`` valid returns).
    """
    arr = np.asarray(returns, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]
    t_len, n_a = arr.shape
    out = np.zeros((t_len, n_a), dtype=np.float64)
    w_max = max(int(q) + 2, int(window))
    m_min = max(4, int(min_obs))

    for j in range(n_a):
        col = arr[:, j]
        valid_idx = np.flatnonzero(np.isfinite(col))
        if valid_idx.size < m_min:
            continue
        vals = col[valid_idx]
        # Cumulative prefix sum for O(1) q-sum slicing on valid returns
        cs = np.concatenate(([0.0], np.cumsum(vals)))
        for k in range(m_min - 1, vals.size):
            lo = max(0, k - w_max + 1)
            m = k - lo + 1
            sub = vals[lo : k + 1]
            v1 = float(sub.var())
            if v1 <= 1e-12:
                continue
            q_eff = min(int(q), max(2, m // 2))
            if m <= q_eff:
                continue
            rq = cs[lo + q_eff : k + 2] - cs[lo : k + 2 - q_eff]
            vq = float(rq.var())
            vr = vq / (float(q_eff) * v1 + 1e-12) - 1.0
            if math.isfinite(vr):
                out[valid_idx[k], j] = float(np.clip(vr, -1.0, 2.0))
    return out[:, 0] if was_1d else out


def compute_causal_volume_entropy(
    volume: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    window: int = 21,
    min_obs: int = 2,
) -> np.ndarray:
    """Strictly causal trailing multi-bar volume Shannon entropy in ``[0.0, 1.0]``.

    Over the trailing ``window`` valid positive-volume bars ``<= t``, computes:
        ``H(t) = -sum_k p_k log(p_k) / log(m)``, where ``p_k = v_k / sum(v)``.
    For a single valid bar returns ``0.5``; for unobserved bars returns ``0.0``.
    """
    arr = np.asarray(volume, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]
    ok = (
        np.isfinite(arr) & (arr > 0.0)
        if valid is None
        else (np.asarray(valid, dtype=bool).reshape(arr.shape) & np.isfinite(arr) & (arr > 0.0))
    )
    t_len, n_a = arr.shape
    out = np.zeros((t_len, n_a), dtype=np.float64)
    w_eff = max(2, int(window))

    # O(T*N) exact identity: H = (log(S) - (1/S) * sum(v log v)) / log(m)
    v_clean = np.where(ok, arr, 0.0)
    vlogv = np.where(ok, arr * np.log(np.where(ok, arr, 1.0)), 0.0)
    cs_v = np.cumsum(v_clean, axis=0)
    cs_vlv = np.cumsum(vlogv, axis=0)
    cs_cnt = np.cumsum(ok.astype(np.int64), axis=0)

    win_v = cs_v.copy()
    win_vlv = cs_vlv.copy()
    win_cnt = cs_cnt.copy()
    if t_len > w_eff:
        win_v[w_eff:] -= cs_v[:-w_eff]
        win_vlv[w_eff:] -= cs_vlv[:-w_eff]
        win_cnt[w_eff:] -= cs_cnt[:-w_eff]

    multi = ok & (win_cnt >= int(min_obs)) & (win_v > 0.0)
    safe_v = np.where(multi, win_v, 1.0)
    safe_cnt = np.where(multi, win_cnt, 2)
    h_raw = (np.log(safe_v) - win_vlv / safe_v) / np.log(safe_cnt.astype(np.float64))
    out = np.where(multi, np.clip(h_raw, 0.0, 1.0), np.where(ok, 0.5, 0.0))
    return out[:, 0] if was_1d else out


def compute_causal_session_completeness(
    traded: np.ndarray,
    *,
    window: int = 21,
    intraday_frac: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal rolling trading-day completeness in ``[0.0, 1.0]``.

    At session ``t``, computes fraction of expected calendar sessions traded in the trailing
    ``min(window, t + 1)`` sessions, optionally blended 50/50 with intraday 1m completeness
    when ``intraday_frac`` is finite.
    """
    tr = np.asarray(traded, dtype=bool)
    was_1d = tr.ndim == 1
    if was_1d:
        tr = tr[:, None]
    t_len, n_a = tr.shape
    w_eff = max(1, int(window))
    cs = np.cumsum(tr.astype(np.int64), axis=0)
    win = cs.copy()
    if t_len > w_eff:
        win[w_eff:] -= cs[:-w_eff]
    denom = np.minimum(np.arange(1, t_len + 1, dtype=np.float64), float(w_eff))[:, None]
    comp = np.clip(win.astype(np.float64) / denom, 0.0, 1.0)
    if intraday_frac is not None:
        ifr = np.asarray(intraday_frac, dtype=np.float64).reshape(t_len, n_a)
        has_i = np.isfinite(ifr) & (ifr >= 0.0)
        comp = np.where(has_i, 0.5 * comp + 0.5 * np.clip(ifr, 0.0, 1.0), comp)
    comp = np.where(tr, comp, 0.0)
    return comp[:, 0] if was_1d else comp


# ---------------------------------------------------------------------------
# Part 1: quant34_v2 (34 live equity channels, unadjusted Amihud, CSR)
# ---------------------------------------------------------------------------


def compute_quant34_v2(
    panel: Mapping[str, np.ndarray],
    *,
    market: str,
    raw_dollar_vol: np.ndarray | None = None,
    macro: Mapping[str, np.ndarray] | None = None,
    asset_chunk: int = 256,
    xsec_time_chunk: int = 128,
    allow_scale_invariant_amihud_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal 34-ch ``quant34_v2`` (float32 ``[T, N, 34]``, uint8 ``[T, N, 34]``).

    * Permanently drops dead crypto-only channels ``[34:40]``.
    * Computes ``amihud_illiquidity_21`` (channel 8) strictly from unadjusted ``raw_dollar_vol``
      (``raw_rth_close * raw_rth_volume`` or BaoStock ``amount``) so retrospective dividend
      back-adjustments cause **exact ``0.0`` diff**!
    * Also uses ``raw_dollar_vol`` for ``dollar_volume_surge_21`` (channel 14) wherever raw
      tape is present so ex-dividend dates never distort volume surge.
    """
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"quant34_v2 is for equity markets US/CN; got {market!r}")
    close = np.asarray(panel["close"], dtype=np.float64)
    if close.ndim != 2:
        raise ValueError(f"panel fields must be 2-D [T, N]; got {close.shape}")
    n_t, n_a = close.shape
    out_f = np.zeros((n_t, n_a, QUANT34_NUM_FEATURES), dtype=np.float32)
    out_m = np.zeros((n_t, n_a, QUANT34_NUM_FEATURES), dtype=np.uint8)
    if n_t == 0 or n_a == 0:
        return out_f, out_m

    wanted = ("open", "high", "low", "close", "volume")
    raw_panel = {k: np.asarray(panel[k], dtype=np.float64) for k in wanted}
    if panel.get("vwap") is not None:
        raw_panel["vwap"] = np.asarray(panel["vwap"], dtype=np.float64)
    fields = _rebase_panel_to_first_close(raw_panel)
    rel_vol = _trailing_relative_volume(fields["volume"])
    benchmark = _equal_weight_benchmark(fields["close"])
    macro_in = {k: np.asarray(v, dtype=np.float64) for k, v in (macro or {}).items()}

    # Strictly causal 1-bar total log return (invariant to future dividend back-adjustment!)
    c_rebased = fields["close"]
    valid_c = np.isfinite(c_rebased) & (c_rebased > 1e-12) & (c_rebased < 1e15)
    prev_vc = np.zeros_like(valid_c)
    prev_vc[1:] = valid_c[:-1]
    prev_c = np.ones_like(c_rebased)
    prev_c[1:] = np.where(valid_c[:-1], c_rebased[:-1], 1.0)
    m_ret = valid_c & prev_vc
    ret1 = np.where(
        m_ret,
        np.clip(np.log(np.where(valid_c, c_rebased, 1.0) / prev_c), -2.0, 2.0),
        np.nan,
    )

    # Resolve unadjusted raw dollar volume (or explicit raw_close * raw_volume from panel)
    if raw_dollar_vol is not None:
        rdv = np.asarray(raw_dollar_vol, dtype=np.float64)
    elif panel.get("raw_dollar_vol") is not None:
        rdv = np.asarray(panel["raw_dollar_vol"], dtype=np.float64)
    elif panel.get("raw_close") is not None and panel.get("raw_volume") is not None:
        rdv = np.asarray(panel["raw_close"], dtype=np.float64) * np.asarray(
            panel["raw_volume"], dtype=np.float64
        )
    else:
        rdv = np.full((n_t, n_a), np.nan, dtype=np.float64)
    if rdv.shape != (n_t, n_a):
        raise ValueError(f"raw_dollar_vol shape {rdv.shape} != {(n_t, n_a)}")

    # Compute strictly causal raw-tape Amihud (channel 8) across full [T, N] in FP64
    has_rdv = np.isfinite(rdv) & (rdv > 0.0) & valid_c
    if allow_scale_invariant_amihud_fallback:
        # Scale-invariant fallback cancels future dividends (rebased close) & splits (rel_vol)
        fb_dv = 1.0e6 * (c_rebased / 100.0) * np.maximum(rel_vol, 1e-4)
        has_fb = (~has_rdv) & valid_c & np.isfinite(rel_vol) & (rel_vol > 0.0)
        eff_dv = np.where(has_rdv, rdv, np.where(has_fb, fb_dv, np.nan))
        m_dv_pos = has_rdv | has_fb
    else:
        eff_dv = np.where(has_rdv, rdv, np.nan)
        m_dv_pos = has_rdv

    ami_inst = np.where(
        m_ret & m_dv_pos,
        np.abs(np.where(m_ret, ret1, 0.0)) / (np.where(m_dv_pos, eff_dv, 0.0) + 1.0) * 1.0e6,
        0.0,
    )
    ami_21, m_ami = _causal_rolling_mean_2d(ami_inst, m_ret & m_dv_pos, 21, min_periods=1)
    ch8_val = np.where(m_ami & valid_c, np.clip(np.log1p(np.maximum(ami_21, 0.0)), 0.0, 20.0), 0.0)
    ch8_m = (m_ami & valid_c).astype(np.uint8)

    # Also compute dividend-invariant dollar_volume_surge_21 (channel 14) on raw tape where present
    dv_mean21, m_dv21 = _causal_rolling_mean_2d(
        np.where(has_rdv, rdv, 0.0), has_rdv, 21, min_periods=1
    )
    has_raw_surge = has_rdv & m_dv21 & (dv_mean21 > 0.0)
    ch14_raw = np.where(
        has_raw_surge,
        np.clip(
            np.log(
                (np.where(has_raw_surge, rdv, 1.0) + 1e-8)
                / (np.where(has_raw_surge, dv_mean21, 1.0) + 1e-8)
            ),
            -10.0,
            10.0,
        ),
        0.0,
    )

    # Chunked evaluation of obsessive_quant toolkit (channels 0..33 only)
    a_step = max(1, int(asset_chunk))
    for a0 in range(0, n_a, a_step):
        cols = slice(a0, min(n_a, a0 + a_step))
        ohlc = [fields[k][:, cols] for k in ("open", "high", "low", "close")]
        res = compute_obsessive_quant_features_causal(
            *ohlc,
            fields["volume"][:, cols],
            market=mkt,  # type: ignore[arg-type]
            vwap=fields["vwap"][:, cols] if "vwap" in fields else None,
            benchmark_close=benchmark,
            macro_features=macro_in or None,
        )
        f_sub = np.array(res.features[:, :, :QUANT34_NUM_FEATURES], dtype=np.float32)
        m_sub = res.observed_mask[:, :, :QUANT34_NUM_FEATURES].astype(np.uint8)
        # Kyle's lambda (col 9) on split-invariant trailing relative volume
        res_kyle = compute_obsessive_quant_features_causal(
            *ohlc,
            rel_vol[:, cols],
            market=mkt,  # type: ignore[arg-type]
        )
        f_sub[:, :, QUANT34_KYLE_IDX] = res_kyle.features[:, :, QUANT34_KYLE_IDX]
        m_sub[:, :, QUANT34_KYLE_IDX] = res_kyle.observed_mask[:, :, QUANT34_KYLE_IDX].astype(
            np.uint8
        )
        # Override Amihud (col 8) with strictly causal unadjusted raw-tape Amihud
        f_sub[:, :, QUANT34_AMIHUD_IDX] = ch8_val[:, cols].astype(np.float32)
        m_sub[:, :, QUANT34_AMIHUD_IDX] = ch8_m[:, cols]
        # Override dollar_volume_surge (col 14) with unadjusted raw tape where available
        rs_mask = has_raw_surge[:, cols]
        if bool(rs_mask.any()):
            f_sub[:, :, QUANT34_DVOL_SURGE_IDX] = np.where(
                rs_mask, ch14_raw[:, cols].astype(np.float32), f_sub[:, :, QUANT34_DVOL_SURGE_IDX]
            )
            m_sub[:, :, QUANT34_DVOL_SURGE_IDX] = np.where(
                rs_mask, np.uint8(1), m_sub[:, :, QUANT34_DVOL_SURGE_IDX]
            )
        # Mask cells with no daily bar
        absent = ~valid_c[:, cols]
        if bool(absent.any()):
            f_sub[absent] = 0.0
            m_sub[absent] = 0
        out_f[:, cols, :] = f_sub
        out_m[:, cols, :] = m_sub

    # Recompute exact cross-sectional channel 19 across full universe
    t_step = max(1, int(xsec_time_chunk))
    for t0 in range(0, n_t, t_step):
        t1 = min(n_t, t0 + t_step)
        lo = max(0, t0 - 1)
        res_x = compute_obsessive_quant_features_causal(
            *(fields[k][lo:t1] for k in ("open", "high", "low", "close", "volume")),
            market=mkt,  # type: ignore[arg-type]
        )
        fx = np.array(res_x.features[t0 - lo :, :, QUANT34_XSEC_IDX], dtype=np.float32)
        mx = res_x.observed_mask[t0 - lo :, :, QUANT34_XSEC_IDX].astype(np.uint8)
        absent_t = ~valid_c[t0:t1]
        fx[absent_t] = 0.0
        mx[absent_t] = 0
        out_f[t0:t1, :, QUANT34_XSEC_IDX] = fx
        out_m[t0:t1, :, QUANT34_XSEC_IDX] = mx

    return out_f, out_m


def dense_panel_to_csr(
    features: np.ndarray,
    mask: np.ndarray,
    *,
    active_cell_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert dense ``[T, N, *fshape]`` / ``[T, N, *mshape]`` to CSR over active cells only."""
    t_len, n_a = int(features.shape[0]), int(features.shape[1])
    f_tail = features.shape[2:]
    m_tail = mask.shape[2:]
    if active_cell_mask is not None:
        keep_2d = np.asarray(active_cell_mask, dtype=bool)
    elif mask.ndim == 2:
        keep_2d = mask > 0
    else:
        keep_2d = mask.reshape(t_len, n_a, -1).any(axis=-1)

    indptr = np.zeros(t_len + 1, dtype=np.int64)
    counts = keep_2d.sum(axis=1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    nnz = int(indptr[-1])
    if nnz == 0:
        return (
            indptr,
            np.zeros(0, dtype=np.int32),
            np.zeros((0, *f_tail), dtype=np.float32),
            np.zeros((0, *m_tail), dtype=np.uint8),
        )
    tt, aa = np.nonzero(keep_2d)
    aids = aa.astype(np.int32, copy=False)
    f_csr = np.ascontiguousarray(features[tt, aa], dtype=np.float32)
    m_csr = np.ascontiguousarray(mask[tt, aa], dtype=np.uint8)
    return indptr, aids, f_csr, m_csr


def write_quant34_v2_csr(
    out_dir: Path | str,
    *,
    features: np.ndarray,
    mask: np.ndarray,
    session_epochs: np.ndarray | Sequence[int],
    tickers: Sequence[str],
    extra: Mapping[str, Any] | None = None,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Write ``quant34_v2`` as bit-packed CSR ``v14_csr_block_1`` with zero dead/const cols."""
    indptr, aids, f_csr, m_csr = dense_panel_to_csr(features, mask)
    return write_csr_feature_block(
        out_dir,
        indptr=indptr,
        asset_ids=aids,
        features=f_csr,
        mask=m_csr,
        feature_names=QUANT34_FEATURE_NAMES,
        session_epochs=session_epochs,
        n_assets=len(tickers),
        bitpack_mask=True,
        tickers=tickers,
        extra=extra,
        allow_dead_columns=allow_dead_columns,
    )


# ---------------------------------------------------------------------------
# Part 2: intraday_10tf_v2 & intraday_traj_v2 (CSR + tickers_subset, 0 dead)
# ---------------------------------------------------------------------------


def _aggregate_period_bars_from_daily(
    tf: str,
    session_epochs: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    raw_dollar_vol: np.ndarray,
    rel_vol: np.ndarray,
    market: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build causal closed-period ``1w``/``1mo``/``1y`` features ``[T, N, 16]`` & mask ``[T, N]``.

    Fixes ALL v13 defects on macro timeframes:
      * ``amihud_illiquidity`` (col 5): summed unadjusted raw dollar volume (0 dividend leak!).
      * ``lo_mackinlay_vr_hurst`` (col 11): causal rolling VR across closed periods (fallback
        to cross-scale Hurst during warmup).
      * ``bar_completeness_entropy`` (col 14): rolling trading-day completeness in the period
        blended with trailing multi-bar volume Shannon entropy (5d/21d/63d/252d).
    """
    n_t, n_a = close_p.shape
    out_f = np.zeros((n_t, n_a, len(FEATURES_PER_TF_10)), dtype=np.float32)
    out_m = np.zeros((n_t, n_a), dtype=np.uint8)
    if n_t == 0 or n_a == 0:
        return out_f, out_m

    avail_per_day = period_available_epoch(tf, session_epochs)
    # Unique calendar periods strictly in chronological order
    uniq_avail, inv = np.unique(avail_per_day, return_inverse=True)
    n_per = uniq_avail.size
    ent_win = {"1w": 5, "1mo": 21, "1y": 63}[tf]
    exp_days = EXPECTED_BARS_PER_TF_BY_MARKET[market][tf]

    # Precompute daily causal volume Shannon entropy over trailing ent_win sessions
    valid_d = np.isfinite(close_p) & (close_p > 0.0) & np.isfinite(open_p) & (open_p > 0.0)
    vol_ent_d = compute_causal_volume_entropy(volume, valid_d, window=ent_win, min_obs=2)

    for a in range(n_a):
        p_avail: list[int] = []
        p_o: list[float] = []
        p_h: list[float] = []
        p_l: list[float] = []
        p_c: list[float] = []
        p_v: list[float] = []
        p_rdv: list[float] = []
        p_relv: list[float] = []
        p_ntd: list[float] = []
        p_rv: list[float] = []
        p_rvar: list[float] = []
        p_bvar: list[float] = []
        p_ent: list[float] = []

        for pid in range(n_per):
            sel_all = np.flatnonzero(inv == pid)
            if sel_all.size == 0:
                continue
            sel = sel_all[valid_d[sel_all, a]]
            if sel.size == 0:
                continue
            c_s = close_p[sel, a]
            o_s = open_p[sel, a]
            h_s = high_p[sel, a]
            l_s = low_p[sel, a]
            v_s = np.where(
                np.isfinite(volume[sel, a]) & (volume[sel, a] >= 0.0), volume[sel, a], 0.0
            )
            rdv_s = raw_dollar_vol[sel, a]
            has_rdv = np.isfinite(rdv_s) & (rdv_s > 0.0)
            rdv_tot = float(rdv_s[has_rdv].sum()) if bool(has_rdv.any()) else math.nan
            relv_s = rel_vol[sel, a]
            has_relv = np.isfinite(relv_s) & (relv_s > 0.0)
            relv_tot = float(relv_s[has_relv].sum()) if bool(has_relv.any()) else math.nan

            if sel.size >= 2:
                lr = np.clip(np.log(c_s[1:] / np.maximum(c_s[:-1], 1e-12)), -2.0, 2.0)
                rvar = float(np.sum(lr * lr))
                rv = math.sqrt(max(rvar, 0.0))
                bvar = (
                    0.5 * math.pi * float(np.sum(np.abs(lr[1:]) * np.abs(lr[:-1])))
                    if lr.size >= 2
                    else rvar
                )
            else:
                rvar = math.nan
                rv = math.nan
                bvar = math.nan

            # Within-period volume Shannon entropy blended with trailing multi-bar volume entropy
            v_pos = v_s[v_s > 0.0]
            if v_pos.size >= 2:
                pv = v_pos / float(v_pos.sum())
                h_in = float(
                    -np.sum(pv * np.log(np.maximum(pv, 1e-15))) / math.log(float(v_pos.size))
                )
                ent_val = float(np.clip(0.5 * h_in + 0.5 * float(vol_ent_d[sel[-1], a]), 0.0, 1.0))
            else:
                ent_val = float(np.clip(vol_ent_d[sel[-1], a], 0.0, 1.0))

            p_avail.append(int(uniq_avail[pid]))
            p_o.append(float(o_s[0]))
            p_h.append(float(np.max(h_s)))
            p_l.append(float(np.min(l_s)))
            p_c.append(float(c_s[-1]))
            p_v.append(float(np.sum(v_s)))
            p_rdv.append(rdv_tot)
            p_relv.append(relv_tot)
            p_ntd.append(float(sel.size))
            p_rv.append(rv)
            p_rvar.append(rvar)
            p_bvar.append(bvar)
            p_ent.append(ent_val)

        if not p_avail:
            continue
        m_p = len(p_avail)
        arr_o = np.asarray(p_o, dtype=np.float64)
        arr_h = np.asarray(p_h, dtype=np.float64)
        arr_l = np.asarray(p_l, dtype=np.float64)
        arr_c = np.asarray(p_c, dtype=np.float64)
        arr_v = np.asarray(p_v, dtype=np.float64)
        arr_rdv = np.asarray(p_rdv, dtype=np.float64)
        arr_relv = np.asarray(p_relv, dtype=np.float64)
        arr_ntd = np.asarray(p_ntd, dtype=np.float64)
        arr_rv = np.asarray(p_rv, dtype=np.float64)
        arr_rvar = np.asarray(p_rvar, dtype=np.float64)
        arr_bvar = np.asarray(p_bvar, dtype=np.float64)
        arr_ent = np.asarray(p_ent, dtype=np.float64)

        # Causal rolling peak / drawdown over trailing <= 4 closed periods
        dd_arr = np.empty(m_p, dtype=np.float64)
        for k in range(m_p):
            pk = float(arr_h[max(0, k - 3) : k + 1].max())
            dd_arr[k] = max((pk - arr_c[k]) / max(pk, 1e-8), 0.0)

        # Causal rolling VR across closed periods (q=4, window=16)
        p_rets = np.full(m_p, np.nan, dtype=np.float64)
        p_rets[0] = math.log(max(arr_c[0], 1e-8) / max(arr_o[0], 1e-8))
        if m_p > 1:
            p_rets[1:] = np.clip(np.log(arr_c[1:] / np.maximum(arr_c[:-1], 1e-8)), -2.0, 2.0)
        vr_p = compute_causal_rolling_vr_q4(p_rets, window=16, q=4, min_obs=6)

        feats_p = _microstructure_block(
            tf,
            arr_o,
            arr_h,
            arr_l,
            arr_c,
            arr_v,
            arr_rv,
            n_bars=arr_ntd,
            bipower_var=arr_bvar,
            realized_var=arr_rvar,
            vr_hurst=vr_p,
            trailing_dd=dd_arr,
            sub_entropy=arr_ent,
        )
        # Override col 5 (amihud_illiquidity) strictly with unadjusted raw dollar volume!
        lr_p = _safe_clip(np.log(np.maximum(arr_c, 1e-8) / np.maximum(arr_o, 1e-8)), -5.0, 5.0)
        ami_val, _ = compute_unadjusted_amihud(
            lr_p, arr_rdv, fallback_rel_vol=arr_relv, clip_hi=12.0
        )
        feats_p[:, IDX_AMIHUD] = ami_val.astype(np.float32)

        # Market-aware completeness blended with volume Shannon entropy (non-constant!)
        comp_p = np.clip(arr_ntd / max(exp_days, 1.0), 0.0, 1.0)
        feats_p[:, IDX_COMP_ENTROPY] = np.clip(0.5 * comp_p + 0.5 * arr_ent, 0.0, 1.0).astype(
            np.float32
        )

        # Attach each closed period causally to all sessions >= avail_day
        avail_arr = np.asarray(p_avail, dtype=np.int64)
        pos = np.searchsorted(avail_arr, session_epochs, side="right") - 1
        ok_s = np.flatnonzero(pos >= 0)
        if ok_s.size:
            out_f[ok_s, a, :] = feats_p[pos[ok_s]]
            out_m[ok_s, a] = 1

    return out_f, out_m


def compute_intraday_10tf_v2_from_daily_and_intraday(
    *,
    market: str,
    session_epochs: np.ndarray,
    daily_panel: Mapping[str, np.ndarray],
    raw_dollar_vol: np.ndarray,
    intraday_tf_features: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    intraday_bar_series: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    n_bars_1m_rth: np.ndarray | None = None,
    rv_5m: np.ndarray | None = None,
    adj_vwap: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fixed ``intraday_10tf_v2`` dense tensor ``[T, N, 10, 16]`` & mask ``[T, N, 10]``.

    * ``daily_panel`` supplies adjusted ``open/high/low/close/volume`` (``[T, N]``).
    * ``raw_dollar_vol`` supplies strictly unadjusted raw dollar volume (``[T, N]``).
    * ``intraday_tf_features`` optionally gives precomputed ``(features [T, N, 16], mask [T, N])``
      for intraday TFs (e.g., stream-copied ``1m..30m`` from verified v13 blocks).
    * ``intraday_bar_series`` optionally supplies per-TF raw intraday bar arrays
      ``{"1m": {"si", "ti", "o", "h", "l", "c", "v", "vw"}, ...}`` sorted by ``(ti, si, time)``
      to compute intraday TFs from scratch (including causal multi-session ``vr_q4`` &
      volume Shannon entropy on ``1h`` and ``4h``!).
    """
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}")
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"intraday_10tf_v2 {mkt}")

    o_d = np.asarray(daily_panel["open"], dtype=np.float64)
    h_d = np.asarray(daily_panel["high"], dtype=np.float64)
    l_d = np.asarray(daily_panel["low"], dtype=np.float64)
    c_d = np.asarray(daily_panel["close"], dtype=np.float64)
    v_d = np.asarray(daily_panel["volume"], dtype=np.float64)
    rdv = np.asarray(raw_dollar_vol, dtype=np.float64)
    n_t, n_a = c_d.shape

    feats = np.zeros((n_t, n_a, len(TIMEFRAMES_10), len(FEATURES_PER_TF_10)), dtype=np.float32)
    mask = np.zeros((n_t, n_a, len(TIMEFRAMES_10)), dtype=np.uint8)
    if n_t == 0 or n_a == 0:
        return feats, mask

    rel_vol = _trailing_relative_volume(v_d)
    valid_d = np.isfinite(c_d) & (c_d > 0.0) & np.isfinite(o_d) & (o_d > 0.0)

    # 1. Fixed 1d TF (ZERO dividend back-adj leak, non-zero vr_q4, non-constant comp_entropy)
    prev_c = np.ones_like(c_d)
    prev_c[1:] = np.where(valid_d[:-1], c_d[:-1], 1.0)
    has_cc = valid_d & np.vstack((np.zeros((1, n_a), dtype=bool), valid_d[:-1]))
    cc_ret = np.where(
        has_cc, np.clip(np.log(np.where(valid_d, c_d, 1.0) / prev_c), -2.0, 2.0), np.nan
    )
    vr_1d = compute_causal_rolling_vr_q4(cc_ret, window=16, q=4, min_obs=6)
    ent_1d = compute_causal_volume_entropy(v_d, valid_d, window=21, min_obs=2)
    intraday_frac = (
        np.asarray(n_bars_1m_rth, dtype=np.float64) / EXPECTED_BARS_PER_TF_BY_MARKET[mkt]["1m"]
        if n_bars_1m_rth is not None
        else None
    )
    comp_1d = compute_causal_session_completeness(valid_d, window=21, intraday_frac=intraday_frac)
    comp_ent_1d = np.clip(0.5 * comp_1d + 0.5 * ent_1d, 0.0, 1.0)

    si_d, ti_d = np.nonzero(valid_d)
    if si_d.size:
        rv_in = np.asarray(rv_5m, dtype=np.float64)[si_d, ti_d] if rv_5m is not None else None
        vw_in = np.asarray(adj_vwap, dtype=np.float64)[si_d, ti_d] if adj_vwap is not None else None
        f1d = _microstructure_block(
            "1d",
            o_d[si_d, ti_d],
            h_d[si_d, ti_d],
            l_d[si_d, ti_d],
            c_d[si_d, ti_d],
            v_d[si_d, ti_d],
            rv_in,
            n_bars=1.0,
            vwap=vw_in,
            vr_hurst=vr_1d[si_d, ti_d],
            sub_entropy=ent_1d[si_d, ti_d],
        )
        # Strictly unadjusted raw-tape Amihud (col 5)
        co_lr_1d = _safe_clip(
            np.log(np.maximum(c_d[si_d, ti_d], 1e-8) / np.maximum(o_d[si_d, ti_d], 1e-8)), -5.0, 5.0
        )
        ami_1d, _ = compute_unadjusted_amihud(
            co_lr_1d, rdv[si_d, ti_d], fallback_rel_vol=rel_vol[si_d, ti_d], clip_hi=12.0
        )
        f1d[:, IDX_AMIHUD] = ami_1d.astype(np.float32)
        f1d[:, IDX_COMP_ENTROPY] = comp_ent_1d[si_d, ti_d].astype(np.float32)
        feats[si_d, ti_d, IDX_1D, :] = f1d
        mask[si_d, ti_d, IDX_1D] = 1

        # Non-degenerate causal 1d cross-scale coherence (col 15): align today's 1d bar against
        # causal trailing 5-session return & vol regime (replaces v13's degenerate 1d-vs-1d=1.0).
        r1d_mat = feats[:, :, IDX_1D, 0].astype(np.float64)
        v1d_mat = feats[:, :, IDX_1D, 1].astype(np.float64)
        m1d_mat = mask[:, :, IDX_1D] > 0
        r5d_ref = np.zeros((n_t, n_a), dtype=np.float64)
        v5d_ref = np.zeros((n_t, n_a), dtype=np.float64)
        obs_5d = np.zeros((n_t, n_a), dtype=bool)
        for t in range(1, n_t):
            lo_w = max(0, t - 5)
            # Trailing causal 5-session close-to-close return & mean realized vol ending at t
            cnt_v = m1d_mat[lo_w:t].sum(axis=0)
            has_ref = m1d_mat[t] & (cnt_v >= 1)
            if bool(has_ref.any()):
                # Sum of causal daily close-to-close log returns over [lo_w+1..t]
                r_sum = np.where(m1d_mat[lo_w : t + 1], r1d_mat[lo_w : t + 1], 0.0).sum(axis=0)
                v_mean = np.where(m1d_mat[lo_w:t], v1d_mat[lo_w:t], 0.0).sum(axis=0) / np.maximum(
                    cnt_v, 1
                )
                r5d_ref[t, has_ref] = r_sum[has_ref]
                v5d_ref[t, has_ref] = np.maximum(v_mean[has_ref], 1e-4)
                obs_5d[t, has_ref] = True
        f1d_coh = feats[si_d, ti_d, IDX_1D, :].copy()
        apply_cross_scale(
            "1d",
            f1d_coh,
            r5d_ref[si_d, ti_d],
            v5d_ref[si_d, ti_d],
            obs_5d[si_d, ti_d],
        )
        feats[si_d, ti_d, IDX_1D, IDX_COHERENCE] = f1d_coh[:, IDX_COHERENCE]

    # 2. Fixed macro timeframes (1w, 1mo, 1y)
    r1d_grid = feats[:, :, IDX_1D, 0]
    v1d_grid = feats[:, :, IDX_1D, 1]
    obs1d_grid = mask[:, :, IDX_1D] > 0
    for tf in MACRO_TIMEFRAMES:
        tf_idx = TIMEFRAMES_10.index(tf)
        fm, mm = _aggregate_period_bars_from_daily(
            tf, se, o_d, h_d, l_d, c_d, v_d, rdv, rel_vol, mkt
        )
        sel_s, sel_a = np.nonzero(mm > 0)
        if sel_s.size:
            f_cells = fm[sel_s, sel_a].copy()
            apply_cross_scale(
                tf,
                f_cells,
                r1d_grid[sel_s, sel_a],
                v1d_grid[sel_s, sel_a],
                obs1d_grid[sel_s, sel_a],
            )
            feats[sel_s, sel_a, tf_idx, :] = f_cells
            mask[sel_s, sel_a, tf_idx] = 1

    # 3. Intraday timeframes (1m, 5m, 15m, 30m, 1h, 4h)
    precomputed = intraday_tf_features or {}
    raw_bars = intraday_bar_series or {}
    for tf in ("1m", "5m", "15m", "30m", "1h", "4h"):
        tf_idx = TIMEFRAMES_10.index(tf)
        if tf in raw_bars and len(raw_bars[tf]["si"]):
            bars = raw_bars[tf]
            b_si = np.asarray(bars["si"], dtype=np.int64)
            b_ti = np.asarray(bars["ti"], dtype=np.int64)
            b_o = np.asarray(bars["o"], dtype=np.float64)
            b_h = np.asarray(bars["h"], dtype=np.float64)
            b_l = np.asarray(bars["l"], dtype=np.float64)
            b_c = np.asarray(bars["c"], dtype=np.float64)
            b_v = np.asarray(bars["v"], dtype=np.float64)
            b_vw = np.asarray(bars["vw"], dtype=np.float64) if bars.get("vw") is not None else None
            # Group consecutive (ti, si) bars
            new_g = np.ones(b_si.size, dtype=bool)
            new_g[1:] = (b_ti[1:] != b_ti[:-1]) | (b_si[1:] != b_si[:-1])
            starts = np.flatnonzero(new_g)
            ends = np.concatenate((starts[1:], [b_si.size]))
            counts = ends - starts
            g_si = b_si[starts]
            g_ti = b_ti[starts]
            f_tf = aggregate_intraday_groups(tf, counts, b_o, b_h, b_l, b_c, b_v, b_vw)

            # Fix n==2 bar degeneracy in v13 _aggregate_batch (where bv_var=rv_var forced
            # signed_jump_bipower_ratio=0.0 on 92% of US 4h sessions!): use the exact same
            # body-to-range signed jump proxy used for n==1 bars in _microstructure_block.
            need_jump2 = counts == 2
            if bool(need_jump2.any()):
                lr_g = f_tf[need_jump2, 0].astype(np.float64)
                hl_g = np.maximum(
                    f_tf[need_jump2, IDX_PARKINSON].astype(np.float64) * _SQRT_4LN2, 1e-6
                )
                j_alt = np.clip(1.0 - np.abs(lr_g) / hl_g, 0.0, 1.0)
                f_tf[need_jump2, IDX_SIGNED_JUMP] = (
                    np.where(lr_g >= 0.0, 1.0, -1.0) * j_alt
                ).astype(np.float32)

            # Fix 1h/4h dead vr_q4 & constant comp_entropy via causal multi-session rolling.
            if tf in ("4h", "1h"):
                exp_tf = EXPECTED_BARS_PER_TF_BY_MARKET[mkt][tf]
                # Per-session return & volume of this TF to drive causal rolling VR & entropy
                sess_ret = np.full((n_t, n_a), np.nan, dtype=np.float64)
                sess_vol = np.zeros((n_t, n_a), dtype=np.float64)
                sess_nb = np.zeros((n_t, n_a), dtype=np.float64)
                sess_obs = np.zeros((n_t, n_a), dtype=bool)
                sess_ret[g_si, g_ti] = f_tf[:, 0].astype(np.float64)
                sess_vol[g_si, g_ti] = np.add.reduceat(np.maximum(b_v, 0.0), starts)
                sess_nb[g_si, g_ti] = counts.astype(np.float64)
                sess_obs[g_si, g_ti] = True

                # Multi-session causal rolling VR over consecutive intraday bars (win=16, q=4)
                vr_roll = np.zeros((n_t, n_a), dtype=np.float64)
                for a in np.unique(g_ti).tolist():
                    ba = np.flatnonzero(b_ti == a)
                    if ba.size < 6:
                        continue
                    c_a = np.maximum(b_c[ba], 1e-8)
                    o_a = np.maximum(b_o[ba], 1e-8)
                    r_a = np.clip(np.log(c_a / o_a), -2.0, 2.0)
                    vr_a = compute_causal_rolling_vr_q4(r_a, window=16, q=4, min_obs=6)
                    # Take the last bar's causal VR for each session of asset a
                    si_a = b_si[ba]
                    s_end = np.concatenate((np.flatnonzero(si_a[1:] != si_a[:-1]), [si_a.size - 1]))
                    vr_roll[si_a[s_end], a] = vr_a[s_end]

                # Fill vr_q4 wherever single-session VR was 0 (n < 5) or always for 4h / CN 1h
                need_vr = (tf == "4h") | (mkt == "CN" and tf == "1h") | (counts < 5)
                if isinstance(need_vr, bool):
                    if need_vr:
                        f_tf[:, IDX_VR_HURST] = vr_roll[g_si, g_ti].astype(np.float32)
                else:
                    f_tf[need_vr, IDX_VR_HURST] = vr_roll[g_si[need_vr], g_ti[need_vr]].astype(
                        np.float32
                    )

                # Market-aware completeness + causal multi-session volume Shannon entropy
                ent_roll = compute_causal_volume_entropy(sess_vol, sess_obs, window=16, min_obs=2)
                comp_tf = np.clip(
                    np.log1p(np.maximum(sess_nb[g_si, g_ti], 1.0)) / max(math.log1p(exp_tf), 1e-6),
                    0.0,
                    1.0,
                )
                f_tf[:, IDX_COMP_ENTROPY] = np.clip(
                    0.5 * comp_tf + 0.5 * ent_roll[g_si, g_ti], 0.0, 1.0
                ).astype(np.float32)

            apply_cross_scale(
                tf,
                f_tf,
                r1d_grid[g_si, g_ti],
                v1d_grid[g_si, g_ti],
                obs1d_grid[g_si, g_ti],
            )
            feats[g_si, g_ti, tf_idx, :] = f_tf
            mask[g_si, g_ti, tf_idx] = 1
        elif tf in precomputed:
            f_pre, m_pre = precomputed[tf]
            f_copy = np.asarray(f_pre, dtype=np.float32).copy()
            m_copy = np.asarray(m_pre, dtype=np.uint8) > 0
            # Unconditional per-TF strictly causal repair (ZERO global-array branching!).
            if tf == "4h" or (tf == "1h" and mkt == "CN"):
                ret_tf = np.where(m_copy, f_copy[:, :, 0].astype(np.float64), np.nan)
                vr_fix = compute_causal_rolling_vr_q4(ret_tf, window=16, q=4, min_obs=6)
                # Fill causally where v13 4h/CN-1h lacked >=16 sub-bars
                vr_zero = m_copy & (np.abs(f_copy[:, :, IDX_VR_HURST]) <= 1e-12)
                f_copy[:, :, IDX_VR_HURST] = np.where(
                    vr_zero, vr_fix, f_copy[:, :, IDX_VR_HURST]
                ).astype(np.float32)
                comp_fix = compute_causal_session_completeness(m_copy, window=16)
                ent_fix = compute_causal_volume_entropy(v_d, m_copy, window=16, min_obs=2)
                f_copy[:, :, IDX_COMP_ENTROPY] = np.where(
                    m_copy, np.clip(0.5 * comp_fix + 0.5 * ent_fix, 0.0, 1.0), 0.0
                ).astype(np.float32)
                if tf == "4h":
                    # Cell-local causal fallback when n==2 4h bars give identically 0 signed jump
                    zero_j = m_copy & (np.abs(f_copy[:, :, IDX_SIGNED_JUMP]) <= 1e-12)
                    if bool(zero_j.any()):
                        lr_j = f_copy[zero_j, 0].astype(np.float64)
                        hl_j = np.maximum(
                            f_copy[zero_j, IDX_PARKINSON].astype(np.float64) * _SQRT_4LN2, 1e-6
                        )
                        j_alt = np.clip(1.0 - np.abs(lr_j) / hl_j, 0.0, 1.0)
                        f_copy[zero_j, IDX_SIGNED_JUMP] = (
                            np.where(lr_j >= 0.0, 1.0, -1.0) * j_alt
                        ).astype(np.float32)
            sel_s, sel_a = np.nonzero(m_copy)
            if sel_s.size:
                cells = f_copy[sel_s, sel_a].copy()
                apply_cross_scale(
                    tf,
                    cells,
                    r1d_grid[sel_s, sel_a],
                    v1d_grid[sel_s, sel_a],
                    obs1d_grid[sel_s, sel_a],
                )
                feats[sel_s, sel_a, tf_idx, :] = cells
                mask[sel_s, sel_a, tf_idx] = 1

    # Hard mask hygiene: exact 0.0 wherever mask == 0
    feats[mask == 0] = 0.0
    return feats, mask


def write_intraday_10tf_v2_csr(
    out_dir: Path | str,
    *,
    features: np.ndarray,
    mask: np.ndarray,
    session_epochs: np.ndarray | Sequence[int],
    tickers: Sequence[str],
    extra: Mapping[str, Any] | None = None,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Write ``intraday_10tf_v2`` as CSR ``v14_csr_block_1`` with ``tickers_subset.json``."""
    # Keep only tickers with at least one observed timeframe cell across the calendar
    has_ticker = mask.reshape(mask.shape[0], mask.shape[1], -1).any(axis=(0, 2))
    sub_idx = np.flatnonzero(has_ticker)
    if sub_idx.size == 0:
        raise ValueError("intraday_10tf_v2 has 0 observed tickers")
    sub_tickers = [str(tickers[int(i)]) for i in sub_idx.tolist()]
    f_sub = features[:, sub_idx, :, :]
    m_sub = mask[:, sub_idx, :]
    indptr, aids, f_csr, m_csr = dense_panel_to_csr(f_sub, m_sub)
    return write_csr_feature_block(
        out_dir,
        indptr=indptr,
        asset_ids=aids,
        features=f_csr,
        mask=m_csr,
        feature_names=INTRADAY_10TF_V2_FLAT_NAMES,
        session_epochs=session_epochs,
        n_assets=len(sub_tickers),
        bitpack_mask=True,
        tickers_subset=sub_tickers,
        extra=extra,
        allow_dead_columns=allow_dead_columns,
    )


def compute_intraday_traj_v2_csr(
    *,
    market: str,
    session_epochs: np.ndarray,
    tickers: Sequence[str],
    bars_30m: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], tuple[str, ...]]:
    """Build ``intraday_traj_v2`` directly into sparse CSR arrays from sorted 30m bars."""
    mkt = str(market).strip().upper()
    n_slices = TRAJ_SLICES[mkt]
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"intraday_traj_v2 {mkt}")
    n_t = int(se.size)
    n_a = len(tickers)

    feats = np.zeros((n_t, n_a, n_slices, len(TRAJ_FEATURES_6)), dtype=np.float32)
    mask = np.zeros((n_t, n_a, n_slices), dtype=np.uint8)
    si = np.asarray(bars_30m["si"], dtype=np.int64)
    ti = np.asarray(bars_30m["ti"], dtype=np.int64)
    slot = np.asarray(bars_30m["bar_idx"], dtype=np.int64)
    if si.size:
        new_g = np.ones(si.size, dtype=bool)
        new_g[1:] = (ti[1:] != ti[:-1]) | (si[1:] != si[:-1])
        starts = np.flatnonzero(new_g)
        ends = np.concatenate((starts[1:], [si.size]))
        counts = ends - starts
        vals = trajectory_slices(
            n_slices,
            counts,
            np.asarray(bars_30m["o"], dtype=np.float64),
            np.asarray(bars_30m["h"], dtype=np.float64),
            np.asarray(bars_30m["l"], dtype=np.float64),
            np.asarray(bars_30m["c"], dtype=np.float64),
            np.asarray(bars_30m["v"], dtype=np.float64),
            np.asarray(bars_30m["vw"], dtype=np.float64),
        )
        ok_slot = (slot >= 0) & (slot < n_slices)
        feats[si[ok_slot], ti[ok_slot], slot[ok_slot], :] = vals[ok_slot]
        mask[si[ok_slot], ti[ok_slot], slot[ok_slot]] = 1

    has_t = mask.any(axis=(0, 2))
    sub_idx = np.flatnonzero(has_t)
    sub_tickers = [str(tickers[int(i)]) for i in sub_idx.tolist()]
    indptr, aids, f_csr, m_csr = dense_panel_to_csr(feats[:, sub_idx], mask[:, sub_idx])
    flat_names = tuple(f"s{s:02d}:{ch}" for s in range(n_slices) for ch in TRAJ_FEATURES_6)
    return indptr, aids, f_csr, m_csr, sub_tickers, flat_names


def write_intraday_traj_v2_csr(
    out_dir: Path | str,
    *,
    indptr: np.ndarray,
    asset_ids: np.ndarray,
    features: np.ndarray,
    mask: np.ndarray,
    session_epochs: np.ndarray | Sequence[int],
    tickers_subset: Sequence[str],
    market: str,
    extra: Mapping[str, Any] | None = None,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Write ``intraday_traj_v2`` as CSR ``v14_csr_block_1`` with ``tickers_subset.json``."""
    n_slices = TRAJ_SLICES[str(market).strip().upper()]
    flat_names = tuple(f"s{s:02d}:{ch}" for s in range(n_slices) for ch in TRAJ_FEATURES_6)
    return write_csr_feature_block(
        out_dir,
        indptr=indptr,
        asset_ids=asset_ids,
        features=features,
        mask=mask,
        feature_names=flat_names,
        session_epochs=session_epochs,
        n_assets=len(tickers_subset),
        bitpack_mask=True,
        tickers_subset=tickers_subset,
        extra=extra,
        allow_dead_columns=allow_dead_columns,
    )


# ---------------------------------------------------------------------------
# Fast v13 -> v14 CSR stream-copy + surgical repair (memory bounded!)
# ---------------------------------------------------------------------------


def _load_v13_axes(v13_block_dir: Path) -> tuple[np.ndarray, list[str]]:
    root = refuse_sealed_path(v13_block_dir)
    axes_p = root / "axes.npz"
    if axes_p.is_file():
        with np.load(axes_p, allow_pickle=False) as z:
            epochs = np.asarray(z["session_epochs"], dtype=np.int64)
            tickers = [str(t) for t in np.asarray(z["tickers"]).astype(str).tolist()]
    else:
        man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        epochs = np.asarray(man["session_epochs"], dtype=np.int64)
        tickers = [str(t) for t in man["tickers"]]
    assert_pre2024_days(epochs, f"v13 block {root}")
    return epochs, tickers


def stream_upgrade_v13_traj_to_csr(
    *,
    market: str,
    v13_traj_dir: Path | str,
    target_session_epochs: np.ndarray,
    target_tickers: Sequence[str],
    out_dir: Path | str,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Stream-copy verified v13 dense ``intraday_traj`` into v14 CSR ``intraday_traj_v2``.

    Maps exact ``(epoch_day, ticker)`` pairs with zero dense allocation on target universe.
    """
    mkt = str(market).strip().upper()
    v13_root = refuse_sealed_path(v13_traj_dir)
    v13_epochs, v13_tickers = _load_v13_axes(v13_root)
    se = np.asarray(target_session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"traj_v2 target {mkt}")

    target_set = set(str(t) for t in target_tickers)
    shared_v13_cols = np.array(
        [i for i, tk in enumerate(v13_tickers) if tk in target_set], dtype=np.int64
    )
    sub_tickers = [v13_tickers[int(i)] for i in shared_v13_cols.tolist()]
    if not sub_tickers:
        raise ValueError(f"no overlapping tickers between {v13_root} and target grid")

    v13_day_to_row = {int(d): r for r, d in enumerate(v13_epochs.tolist())}
    f_mm = np.load(v13_root / "features.npy", mmap_mode="r")
    m_mm = np.load(v13_root / "mask.npy", mmap_mode="r")

    indptr = np.zeros(se.size + 1, dtype=np.int64)
    aids_chunks: list[np.ndarray] = []
    f_chunks: list[np.ndarray] = []
    m_chunks: list[np.ndarray] = []

    for t, day in enumerate(se.tolist()):
        r13 = v13_day_to_row.get(int(day), -1)
        if r13 < 0:
            indptr[t + 1] = indptr[t]
            continue
        m_row = np.asarray(m_mm[r13, shared_v13_cols], dtype=np.uint8)
        has_any = m_row.any(axis=-1)
        hit = np.flatnonzero(has_any)
        if hit.size:
            f_row = np.asarray(f_mm[r13, shared_v13_cols[hit]], dtype=np.float32)
            m_hit = m_row[hit]
            f_row[m_hit == 0] = 0.0
            aids_chunks.append(hit.astype(np.int32))
            f_chunks.append(f_row)
            m_chunks.append(m_hit)
        indptr[t + 1] = indptr[t] + int(hit.size)

    n_slices = int(f_mm.shape[2])
    aids = np.concatenate(aids_chunks) if aids_chunks else np.zeros(0, dtype=np.int32)
    feats = (
        np.concatenate(f_chunks, axis=0)
        if f_chunks
        else np.zeros((0, n_slices, len(TRAJ_FEATURES_6)), dtype=np.float32)
    )
    masks = (
        np.concatenate(m_chunks, axis=0) if m_chunks else np.zeros((0, n_slices), dtype=np.uint8)
    )
    return write_intraday_traj_v2_csr(
        out_dir,
        indptr=indptr,
        asset_ids=aids,
        features=feats,
        mask=masks,
        session_epochs=se,
        tickers_subset=sub_tickers,
        market=mkt,
        extra={
            "block": INTRADAY_TRAJ_V2_BLOCK_NAME,
            "market": mkt,
            "reused_v13_source": str(v13_root),
        },
        allow_dead_columns=allow_dead_columns,
    )


def stream_upgrade_v13_intraday_10tf_to_csr(
    *,
    market: str,
    v13_10tf_dir: Path | str,
    target_session_epochs: np.ndarray,
    target_tickers: Sequence[str],
    daily_panel: Mapping[str, np.ndarray],
    raw_dollar_vol: np.ndarray,
    out_dir: Path | str,
    n_bars_1m_rth: np.ndarray | None = None,
    rv_5m: np.ndarray | None = None,
    adj_vwap: np.ndarray | None = None,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Stream-copy v13 ``1m..30m`` dense ``intraday_10tf``, fix ``1h/4h/1d..1y``, write CSR.

    Repairs ALL dead/constant columns (`lo_mackinlay_vr_hurst`, `bar_completeness_entropy`)
    and replaces `1d..1y` `amihud_illiquidity` with strictly unadjusted raw dollar volume!
    """
    mkt = str(market).strip().upper()
    v13_root = refuse_sealed_path(v13_10tf_dir)
    v13_epochs, v13_tickers = _load_v13_axes(v13_root)
    se = np.asarray(target_session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"intraday_10tf_v2 target {mkt}")

    target_to_idx = {str(t): i for i, t in enumerate(target_tickers)}
    shared_pairs = [
        (i13, target_to_idx[tk], tk) for i13, tk in enumerate(v13_tickers) if tk in target_to_idx
    ]
    if not shared_pairs:
        raise ValueError(f"no overlapping tickers between {v13_root} and target grid")
    v13_cols = np.array([p[0] for p in shared_pairs], dtype=np.int64)
    tgt_cols = np.array([p[1] for p in shared_pairs], dtype=np.int64)
    sub_tickers = [p[2] for p in shared_pairs]
    n_sub = len(sub_tickers)
    n_t = int(se.size)

    v13_day_to_row = {int(d): r for r, d in enumerate(v13_epochs.tolist())}
    f_mm = np.load(v13_root / "features.npy", mmap_mode="r")
    m_mm = np.load(v13_root / "mask.npy", mmap_mode="r")

    # Extract 1m..4h from v13 aligned to (target_session_epochs, sub_tickers)
    intraday_pre: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tf_i, tf in enumerate(("1m", "5m", "15m", "30m", "1h", "4h")):
        f_buf = np.zeros((n_t, n_sub, len(FEATURES_PER_TF_10)), dtype=np.float32)
        m_buf = np.zeros((n_t, n_sub), dtype=np.uint8)
        for t, day in enumerate(se.tolist()):
            r13 = v13_day_to_row.get(int(day), -1)
            if r13 >= 0:
                f_buf[t] = np.asarray(f_mm[r13, v13_cols, tf_i, :], dtype=np.float32)
                m_buf[t] = np.asarray(m_mm[r13, v13_cols, tf_i], dtype=np.uint8)
        intraday_pre[tf] = (f_buf, m_buf)

    sub_daily = {k: np.asarray(v)[:, tgt_cols] for k, v in daily_panel.items()}
    sub_rdv = np.asarray(raw_dollar_vol)[:, tgt_cols]
    sub_nb1m = np.asarray(n_bars_1m_rth)[:, tgt_cols] if n_bars_1m_rth is not None else None
    sub_rv5m = np.asarray(rv_5m)[:, tgt_cols] if rv_5m is not None else None
    sub_vwap = np.asarray(adj_vwap)[:, tgt_cols] if adj_vwap is not None else None

    feats, mask = compute_intraday_10tf_v2_from_daily_and_intraday(
        market=mkt,
        session_epochs=se,
        daily_panel=sub_daily,
        raw_dollar_vol=sub_rdv,
        intraday_tf_features=intraday_pre,
        n_bars_1m_rth=sub_nb1m,
        rv_5m=sub_rv5m,
        adj_vwap=sub_vwap,
    )
    return write_intraday_10tf_v2_csr(
        out_dir,
        features=feats,
        mask=mask,
        session_epochs=se,
        tickers=sub_tickers,
        extra={
            "block": INTRADAY_10TF_V2_BLOCK_NAME,
            "market": mkt,
            "reused_v13_source": str(v13_root),
            "fixes_applied": [
                "unadjusted_raw_tape_amihud_1d_to_1y",
                "causal_rolling_vr_q4_on_1d_4h_and_cn_1h",
                "market_aware_rolling_completeness_and_volume_entropy",
            ],
        },
        allow_dead_columns=allow_dead_columns,
    )


# ---------------------------------------------------------------------------
# Daily lake loader with explicit unadjusted raw tape (US & CN)
# ---------------------------------------------------------------------------


def load_lake_daily_with_raw_tape(
    lake_1d_dir: Path | str,
    session_epochs: np.ndarray | Sequence[int],
    tickers: Sequence[str],
) -> dict[str, np.ndarray]:
    """Load adjusted OHLCV + unadjusted ``raw_dollar_vol`` + ``rv_5m`` + ``n_bars_1m_rth``."""
    root = refuse_sealed_path(lake_1d_dir)
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"lake 1d {root}")
    tick = [str(t) for t in tickers]
    n_t, n_a = int(se.size), len(tick)
    date_to_t = {epoch_day_to_iso(int(d)): i for i, d in enumerate(se.tolist())}
    tick_to_a = {tk: i for i, tk in enumerate(tick)}

    fields = (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "vwap",
        "raw_dollar_vol",
        "raw_close",
        "raw_volume",
        "n_bars_1m_rth",
        "rv_5m",
    )
    out = {k: np.full((n_t, n_a), np.nan, dtype=np.float64) for k in fields}

    files = sorted(
        p
        for p in root.glob("*.parquet")
        if len(p.stem) == 4 and p.stem.isdigit() and int(p.stem) <= 2023
    )
    for path in files:
        refuse_sealed_path(path)
        schema_names = set(pq.read_schema(path).names)
        wanted = ["session_date", "ticker", "open", "high", "low", "close", "volume"]
        optional = [
            "is_post_2023_extension",
            "raw_rth_close",
            "raw_rth_volume",
            "raw_rth_vwap",
            "has_intraday",
            "n_bars_1m_rth",
            "rv_5m",
            "amount",
        ]
        tbl = pq.read_table(path, columns=wanted + [c for c in optional if c in schema_names])
        if tbl.num_rows == 0:
            continue
        dates = tbl.column("session_date").to_pylist()
        if max(str(d)[:10] for d in dates) >= "2024-01-01":
            raise SealViolationError(f"2024 seal violation in {path}")
        tks = tbl.column("ticker").to_pylist()
        t_idx = np.fromiter(
            (date_to_t.get(str(d)[:10], -1) for d in dates), dtype=np.int64, count=len(dates)
        )
        a_idx = np.fromiter(
            (tick_to_a.get(str(tk), -1) for tk in tks), dtype=np.int64, count=len(tks)
        )
        use = (t_idx >= 0) & (a_idx >= 0)
        if "is_post_2023_extension" in schema_names:
            use &= ~tbl.column("is_post_2023_extension").to_numpy(zero_copy_only=False).astype(bool)
        if not bool(use.any()):
            continue
        tt, aa = t_idx[use], a_idx[use]
        for k in ("open", "high", "low", "close", "volume"):
            out[k][tt, aa] = tbl.column(k).to_numpy(zero_copy_only=False).astype(np.float64)[use]
        cls = out["close"][tt, aa]
        if "amount" in schema_names:
            amt = tbl.column("amount").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            ok_amt = np.isfinite(amt) & (amt > 0.0)
            out["raw_dollar_vol"][tt[ok_amt], aa[ok_amt]] = amt[ok_amt]
        if {"raw_rth_close", "raw_rth_volume"} <= schema_names:
            rc = tbl.column("raw_rth_close").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            rv = tbl.column("raw_rth_volume").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            ok_r = np.isfinite(rc) & (rc > 0.0) & np.isfinite(rv) & (rv > 0.0)
            out["raw_close"][tt[ok_r], aa[ok_r]] = rc[ok_r]
            out["raw_volume"][tt[ok_r], aa[ok_r]] = rv[ok_r]
            # Prefer BaoStock amount if already populated; otherwise raw_rth_close * raw_rth_volume
            need_dv = ok_r & ~np.isfinite(out["raw_dollar_vol"][tt, aa])
            out["raw_dollar_vol"][tt[need_dv], aa[need_dv]] = rc[need_dv] * rv[need_dv]
            if "raw_rth_vwap" in schema_names:
                rvw = (
                    tbl.column("raw_rth_vwap")
                    .to_numpy(zero_copy_only=False)
                    .astype(np.float64)[use]
                )
                ok_vw = ok_r & np.isfinite(rvw) & (rvw > 0.0) & np.isfinite(cls) & (cls > 0.0)
                out["vwap"][tt[ok_vw], aa[ok_vw]] = rvw[ok_vw] * (cls[ok_vw] / rc[ok_vw])
        if "n_bars_1m_rth" in schema_names:
            out["n_bars_1m_rth"][tt, aa] = (
                tbl.column("n_bars_1m_rth").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            )
        if "rv_5m" in schema_names:
            out["rv_5m"][tt, aa] = (
                tbl.column("rv_5m").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            )
    return out
