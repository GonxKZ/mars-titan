"""Strictly causal prefix intraday trajectory builder (``intraday_traj_causal_v15``) & Gate A.

Fixes the 100% afternoon-volume leak documented in Codex Astra Pass #3 (``#1540`` G5),
§12.5 of ``memoria_investigacion_2_v15_beyond_sota.md``, and
``src/mars_titan/data/multires_10tf_vectorized_v13.py:2603``, where legacy channels 3 & 4
divided every morning bar's volume by the full-session volume (``sum_{j=0}^{S-1} V_j``),
leaking afternoon volume shocks (``0.671956496`` shift on bar 0 on a 13-slice unit fixture).

Implements the sealed §12.5 **8-channel** causal block ``intraday_traj_causal_v15``
(``TRAJ_CAUSAL_FEATURES_8``) in native IEEE FP64 (cast to FP32 on output):
1. ``slice_log_ret``: ``ln(C / O)``
2. ``slice_hl_range``: ``ln(H / L)``
3. ``slice_vwap_spread``: ``(C - causal_cum_vwap(0..k)) / span`` (closed bars ``0..k`` only!)
4. ``slice_log_cum_vol_share`` (Denominator A): ``log1p((V_k / sum_{j<=k} V_j) * (k + 1))``,
   with explicit ``0.0`` guard when ``sum_{j<=k} V_j == 0``.
5. ``slice_log_tod_vol_ratio`` (Denominator B): ``log1p(V_k / V_TOD_median[t, k])`` where
   ``V_TOD_median`` is the strictly lagged trailing **median** over ``[t - W, t - 1]``
   (fallback ``adv_shares_{t-1} * u_curve_train_only[slot]``; else ``0.0`` with canonical
   ``presence_i8 = 0`` & ``absent_reason_u8 = DATA_MISSING (8)`` or
   ``ZERO_SCALE_DEGENERATE (9)``, reserving ``ERA_ABSENT (-1)`` solely for structural era!).
6. ``slice_vpin_imbalance_causal``: ``CLV * share_cum`` (strictly prefix volume only!).
7. ``slice_jump_ratio``: ``1 - |slice_log_ret| / max(slice_hl_range, 1e-6)``.
8. ``slice_cofi_05``: causal ``sign * sqrt(|OFI|) / scale_ofi`` normalized by strictly lagged
   ``< t`` rolling MAD/IQR scale (with explicit ``DATA_MISSING`` / ``ZERO_SCALE_DEGENERATE``).

Also preserves ``build_causal_intraday_traj_v3`` (6-channel helper) and
``build_legacy_eod_trajectory_slices`` (EOD positive control) plus
``run_gate_a_positive_control_detector`` working for arbitrary ``n_slices >= 2`` (incl. 14!).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from mars_titan.v15.contracts.types import EraTag, LabelAbsentReason

TRAJ_V3_FEATURE_NAMES: tuple[str, ...] = (
    "slice_log_ret",
    "slice_log_hl",
    "slice_close_vwap_rel",
    "slice_causal_vol_intensity",
    "slice_causal_clv_vol_flow",
    "slice_wick_inefficiency",
)

# Sealed §12.5 canonical 8-channel causal trajectory feature schema
TRAJ_CAUSAL_FEATURES_8: tuple[str, ...] = (
    "slice_log_ret",
    "slice_hl_range",
    "slice_vwap_spread",
    "slice_log_cum_vol_share",
    "slice_log_tod_vol_ratio",
    "slice_vpin_imbalance_causal",
    "slice_jump_ratio",
    "slice_cofi_05",
)

TRAJ_V15_BLOCK_NAME: str = "intraday_traj_causal_v15"
TRAJ_V15_SCHEMA_VERSION: str = "intraday_traj_causal_v15"
TRAJ_LEGACY_CAUSALITY_TAG: str = "EOD_ONLY_LEGACY"


def _safe_clip_fp64(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(np.where(np.isfinite(x), x, 0.0), lo, hi)


def build_trailing_tod_volume_profile(
    session_slot_volumes: np.ndarray,
    *,
    window: int = 20,
    min_obs: int = 3,
    eps: float = 1e-8,
    agg: str = "median",
) -> np.ndarray:
    """Compute strictly lagged trailing time-of-day (TOD) **median** volume ``V_TOD[t, s]``.

    Parameters
    ----------
    session_slot_volumes:
        Array of shape ``[T, S]`` or ``[T, N, S]`` containing non-negative bar volumes.
    window:
        Trailing session lookback window ``[t - window, t - 1]`` (strictly excluding ``t``!).
    min_obs:
        Minimum finite non-negative observed historical sessions (``>= 0.0``, explicitly
        including observed zero-volume sessions per §12.5 L604) required at slot ``s`` to
        emit a TOD scale; earlier sessions emit ``np.nan``. When the trailing median is
        ``0.0``, emits ``0.0`` so callers route to ``ZERO_SCALE_DEGENERATE``.
    agg:
        ``"median"`` (default per §12.5 #3, outlier-robust) or ``"mean"``.

    Returns
    -------
    np.ndarray (float64)
        Same shape as ``session_slot_volumes``, where index ``t`` depends ONLY on ``< t``.
    """
    arr = np.asarray(session_slot_volumes, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"session_slot_volumes must be 2D [T, S] or 3D [T, N, S], got {arr.shape}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if agg not in ("median", "mean"):
        raise ValueError(f"agg must be 'median' or 'mean', got {agg!r}")

    t_len = arr.shape[0]
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    # 4A-P1-3 (spec §12.5 L604): preserve observed zero volumes (>= 0.0) in the trailing
    # median/mean! When the trailing median is 0.0, emit 0.0 (not NaN) so callers route to
    # ZERO_SCALE_DEGENERATE rather than silently dropping zeroes and inflating the median!
    valid = np.isfinite(arr) & (arr >= 0.0)
    obs_only = np.where(valid, arr, np.nan)

    # Strict shift: at session t, only sessions [max(0, t - window), t - 1] enter!
    for t in range(1, t_len):
        lo_t = max(0, t - window)
        seg = obs_only[lo_t:t]
        cnt = valid[lo_t:t].sum(axis=0)
        ok = cnt >= min_obs
        if not np.any(ok):
            continue
        with np.errstate(all="ignore"):
            if agg == "median":
                est = np.nanmedian(seg, axis=0)
            else:
                est = np.nanmean(seg, axis=0)
        out[t] = np.where(ok & np.isfinite(est) & (est >= 0.0), est, np.nan)
    return out


def build_legacy_eod_trajectory_slices(
    n_slices: int,
    counts: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    vwap: np.ndarray,
) -> np.ndarray:
    """Reference legacy EOD-only trajectory formula (contains afternoon-volume leak).

    Exposed strictly for Gate A positive-control verification and backwards compatibility
    testing; MUST NOT be used for intraday causal decisions.
    """
    counts_i = np.asarray(counts, dtype=np.int64)
    total_bars = int(counts_i.sum())
    out = np.zeros((total_bars, len(TRAJ_V3_FEATURE_NAMES)), dtype=np.float32)
    if counts_i.shape[0] == 0:
        return out
    if np.any(counts_i < 1) or np.any(counts_i > n_slices):
        raise ValueError("every session needs between 1 and n_slices bars")

    o_in = np.asarray(open_p, dtype=np.float64)
    c_in = np.asarray(close_p, dtype=np.float64)
    if total_bars != c_in.shape[0]:
        raise ValueError("counts do not add up to the number of bars")

    starts = np.concatenate(([0], np.cumsum(counts_i)[:-1]))
    gid = np.repeat(np.arange(counts_i.shape[0]), counts_i)
    vol = np.maximum(np.asarray(volume, dtype=np.float64), 0.0)
    tot = np.zeros(counts_i.shape[0], dtype=np.float64)
    for j in range(int(counts_i.max())):
        has = counts_i > j
        tot[has] = tot[has] + vol[starts[has] + j]
    tot_vol = np.maximum(tot, 1e-8)[gid]

    with np.errstate(all="ignore"):
        o = np.maximum(o_in, 1e-8)
        c = np.maximum(c_in, 1e-8)
        h = np.maximum(np.maximum(np.asarray(high_p, dtype=np.float64), o), c)
        lo = np.maximum(np.minimum(np.minimum(np.asarray(low_p, dtype=np.float64), o), c), 1e-8)
        span = np.maximum(h - lo, 1e-8 * c)
        vw = np.asarray(vwap, dtype=np.float64)
        px = np.where(np.isfinite(vw) & (vw > 0.0), vw, c_in)
        # 6A-P1-4: Single-slice VWAP avoids (px * vol) / vol overflow at extreme volume=1e308!
        s_vwap = np.where(np.isfinite(px) & (px > 0.0), px, c)
        sl_ret = _safe_clip_fp64(np.log(c / o), -3.0, 3.0)
        sl_hl = _safe_clip_fp64(np.log(h / lo), 0.0, 3.0)
        share = vol / tot_vol
        out[:, 0] = sl_ret.astype(np.float32)
        out[:, 1] = sl_hl.astype(np.float32)
        out[:, 2] = _safe_clip_fp64((c - s_vwap) / span, -2.0, 2.0).astype(np.float32)
        out[:, 3] = _safe_clip_fp64(np.log1p(share * float(n_slices)), 0.0, 4.0).astype(np.float32)
        out[:, 4] = _safe_clip_fp64((((c - lo) - (h - c)) / span) * share, -1.0, 1.0).astype(
            np.float32
        )
        out[:, 5] = _safe_clip_fp64(
            1.0 - np.abs(sl_ret) / np.maximum(sl_hl, 1e-6), 0.0, 1.0
        ).astype(np.float32)
    return out


@dataclass(frozen=True)
class CausalTrajV15Result:
    """Output of sealed §12.5 8-channel causal trajectory builder with canonical missingness."""

    features: np.ndarray  # [B, 8] float32 or float64
    presence_i8: np.ndarray  # [B, 8] int8 (EraTag: +1=FRESH, 0=STALE_PIT, -1=ERA_ABSENT)
    # [B, 8] uint8 (LabelAbsentReason: 0=OK, 6=ERA_ABSENT, 8=DATA_MISSING, 9=ZERO_SCALE_DEGENERATE)
    absent_reason_u8: np.ndarray
    feature_names: tuple[str, ...] = TRAJ_CAUSAL_FEATURES_8


def build_causal_intraday_traj_v15_8ch(
    n_slices: int,
    counts: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    vwap: np.ndarray,
    *,
    slots: np.ndarray | None = None,
    tod_vol_median_ref: np.ndarray | None = None,
    adv_u_curve_fallback_ref: np.ndarray | None = None,
    ofi_raw: np.ndarray | None = None,
    ofi_scale_lagged: np.ndarray | None = None,
    era_lacks_ofi: bool = False,
    return_fp64: bool = False,
) -> CausalTrajV15Result:
    """Build sealed §12.5 8-channel ``intraday_traj_causal_v15`` with ZERO afternoon leak.

    Separates Denominator A (``slice_log_cum_vol_share`` using physical ``slot + 1`` per
    §12.5 L603 when ``slots`` is supplied!) and Denominator B (``slice_log_tod_vol_ratio``
    using strictly lagged trailing MEDIAN TOD volume + optional ``adv_shares_{t-1} *
    u_curve_train_only`` fallback), and emits explicit canonical
    ``(presence_i8, absent_reason_u8)`` per bar & channel!
    """
    counts_i = np.asarray(counts, dtype=np.int64)
    total_bars = int(counts_i.sum())
    out_dtype = np.float64 if return_fp64 else np.float32
    feats = np.zeros((total_bars, len(TRAJ_CAUSAL_FEATURES_8)), dtype=out_dtype)
    pres = np.full((total_bars, len(TRAJ_CAUSAL_FEATURES_8)), int(EraTag.FRESH), dtype=np.int8)
    reason = np.full(
        (total_bars, len(TRAJ_CAUSAL_FEATURES_8)), int(LabelAbsentReason.OK), dtype=np.uint8
    )
    if counts_i.shape[0] == 0:
        return CausalTrajV15Result(features=feats, presence_i8=pres, absent_reason_u8=reason)
    if np.any(counts_i < 1) or np.any(counts_i > n_slices):
        raise ValueError("every session needs between 1 and n_slices bars")

    o_in = np.asarray(open_p, dtype=np.float64)
    c_in = np.asarray(close_p, dtype=np.float64)
    if total_bars != c_in.shape[0]:
        raise ValueError("counts do not add up to the number of bars")

    vol = np.maximum(np.where(np.isfinite(volume), np.asarray(volume, dtype=np.float64), 0.0), 0.0)
    vw_in = np.asarray(vwap, dtype=np.float64)
    px_bar = np.where(np.isfinite(vw_in) & (vw_in > 0.0), vw_in, np.maximum(c_in, 1e-8))
    starts = np.concatenate(([0], np.cumsum(counts_i)[:-1]))

    # 3A-P1-3 (spec §12.5 L603): strictly integer & strictly increasing slots BEFORE prefix sums!
    sl_arr: np.ndarray | None = None
    if slots is not None:
        sl_raw = np.asarray(slots)
        if sl_raw.dtype.kind not in ("i", "u") or np.issubdtype(sl_raw.dtype, np.bool_):
            raise ValueError(
                f"slots must have integer dtype (float/bool slots forbidden; got {sl_raw.dtype})"
            )
        if sl_raw.dtype.kind == "u" and np.any(sl_raw > np.iinfo(np.int64).max):
            raise ValueError("unsigned slot value exceeds INT64_MAX")
        sl_arr = sl_raw.astype(np.int64)
        if sl_arr.shape != (total_bars,):
            raise ValueError(f"slots must have shape ({total_bars},), got {sl_arr.shape}")
        if np.any(sl_arr < 0) or np.any(sl_arr >= int(n_slices)):
            raise ValueError(f"slots must lie in [0, {n_slices - 1}]")
        ends = starts + counts_i
        for s0, s1 in zip(starts.tolist(), ends.tolist(), strict=True):
            if s1 - s0 > 1 and np.any(sl_arr[s0 + 1 : s1] <= sl_arr[s0 : s1 - 1]):
                raise ValueError(
                    "slots must be strictly increasing within every session "
                    "(unordered or duplicate slots violate prefix causality)"
                )

    # Overflow-free strictly causal closed-bar prefix sums using running per-session max scale
    # (3A-P1-3: prevents [1e308, 1e308] cumsum overflow while preserving 1e-13 positive volume!).
    cum_vol_scaled = np.zeros(total_bars, dtype=np.float64)
    cum_pv_scaled = np.zeros(total_bars, dtype=np.float64)
    vol_at_scale = np.zeros(total_bars, dtype=np.float64)
    prefix_pos = np.zeros(total_bars, dtype=np.float64)
    run_vmax = np.zeros(counts_i.shape[0], dtype=np.float64)
    run_v_sc = np.zeros(counts_i.shape[0], dtype=np.float64)
    run_pv_sc = np.zeros(counts_i.shape[0], dtype=np.float64)
    for j in range(int(counts_i.max())):
        has = counts_i > j
        idx = starts[has] + j
        v_j = vol[idx]
        old_max = run_vmax[has]
        new_max = np.maximum(old_max, v_j)
        grew = (new_max > old_max) & (new_max > 0.0)
        if np.any(grew):
            shrink = np.where(grew, old_max / np.where(grew, new_max, 1.0), 1.0)
            run_v_sc[has] = run_v_sc[has] * shrink
            run_pv_sc[has] = run_pv_sc[has] * shrink
            run_vmax[has] = new_max
        pos_m = new_max > 0.0
        v_sc_j = np.where(pos_m, v_j / np.where(pos_m, new_max, 1.0), 0.0)
        run_v_sc[has] += v_sc_j
        run_pv_sc[has] += px_bar[idx] * v_sc_j
        cum_vol_scaled[idx] = run_v_sc[has]
        cum_pv_scaled[idx] = run_pv_sc[has]
        vol_at_scale[idx] = v_sc_j
        prefix_pos[idx] = float(j + 1)

    if sl_arr is not None:
        prefix_pos = sl_arr.astype(np.float64) + 1.0

    with np.errstate(all="ignore"):
        o = np.maximum(o_in, 1e-8)
        c = np.maximum(c_in, 1e-8)
        h = np.maximum(np.maximum(np.asarray(high_p, dtype=np.float64), o), c)
        lo = np.maximum(np.minimum(np.minimum(np.asarray(low_p, dtype=np.float64), o), c), 1e-8)
        span = np.maximum(h - lo, 1e-8 * c)

        # Ch 0 & 1: log return and high-low range
        sl_ret = _safe_clip_fp64(np.log(c / o), -3.0, 3.0)
        sl_hl = _safe_clip_fp64(np.log(h / lo), 0.0, 3.0)

        # Ch 2: causal cumulative VWAP over CLOSED bars 0..k (overflow-free scaled cumsum!)
        zero_cum = (~np.isfinite(cum_vol_scaled)) | (cum_vol_scaled <= 0.0)
        safe_cum = np.where(zero_cum, 1.0, cum_vol_scaled)
        causal_vwap = np.where(zero_cum, px_bar, cum_pv_scaled / safe_cum)
        vwap_spread = _safe_clip_fp64((c - causal_vwap) / span, -2.0, 2.0)

        # Ch 3 (Denominator A): slice_log_cum_vol_share (exact overflow-free share_cum!)
        share_cum = np.where(zero_cum, 0.0, vol_at_scale / safe_cum)
        ch3_cum_vol = _safe_clip_fp64(
            np.where(zero_cum, 0.0, np.log1p(share_cum * prefix_pos)), 0.0, 4.0
        )
        pres[zero_cum, 3] = int(EraTag.STALE_PIT)
        reason[zero_cum, 3] = int(LabelAbsentReason.ZERO_SCALE_DEGENERATE)

        # Ch 4 (Denom B): slice_log_tod_vol_ratio (trailing MEDIAN TOD -> ADV*u_curve -> absent)
        tod_scale = np.full(total_bars, np.nan, dtype=np.float64)
        tod_zero_scale = np.zeros(total_bars, dtype=bool)
        if tod_vol_median_ref is not None:
            t_in = np.asarray(tod_vol_median_ref, dtype=np.float64)
            if t_in.shape != (total_bars,):
                raise ValueError(
                    f"tod_vol_median_ref must have shape ({total_bars},), got {t_in.shape}"
                )
            ok_t = np.isfinite(t_in) & (t_in > 0.0)
            tod_zero_scale |= np.isfinite(t_in) & (t_in <= 0.0)
            tod_scale = np.where(ok_t, t_in, tod_scale)

        if adv_u_curve_fallback_ref is not None:
            fb_in = np.asarray(adv_u_curve_fallback_ref, dtype=np.float64)
            if fb_in.shape != (total_bars,):
                raise ValueError(
                    f"adv_u_curve_fallback_ref must have shape ({total_bars},), got {fb_in.shape}"
                )
            need_fb = ~np.isfinite(tod_scale)
            ok_fb = need_fb & np.isfinite(fb_in) & (fb_in > 0.0)
            tod_zero_scale |= need_fb & np.isfinite(fb_in) & (fb_in <= 0.0)
            tod_scale = np.where(ok_fb, fb_in, tod_scale)

        has_tod_scale = np.isfinite(tod_scale) & (tod_scale > 0.0)
        safe_tod = np.where(has_tod_scale, tod_scale, 1.0)
        ch4_tod = _safe_clip_fp64(
            np.where(has_tod_scale, np.log1p(vol / safe_tod), 0.0),
            0.0,
            4.0,
        )
        miss_tod = ~has_tod_scale
        pres[miss_tod, 4] = int(EraTag.STALE_PIT)
        reason[miss_tod & tod_zero_scale, 4] = int(LabelAbsentReason.ZERO_SCALE_DEGENERATE)
        reason[miss_tod & (~tod_zero_scale), 4] = int(LabelAbsentReason.DATA_MISSING)

        # Ch 5: slice_vpin_imbalance_causal (strictly share_cum!)
        clv = ((c - lo) - (h - c)) / span
        ch5_vpin = _safe_clip_fp64(clv * share_cum, -1.0, 1.0)

        # Ch 6: slice_jump_ratio
        ch6_jump = _safe_clip_fp64(1.0 - np.abs(sl_ret) / np.maximum(sl_hl, 1e-6), 0.0, 1.0)

        # Ch 7: slice_cofi_05 (causal signed sqrt(|OFI|) / lagged scale)
        ch7_cofi = np.zeros(total_bars, dtype=np.float64)
        if era_lacks_ofi:
            pres[:, 7] = int(EraTag.ERA_ABSENT)
            reason[:, 7] = int(LabelAbsentReason.ERA_ABSENT)
        elif ofi_raw is not None:
            ofi_arr = np.asarray(ofi_raw, dtype=np.float64)
            if ofi_arr.shape != (total_bars,):
                raise ValueError(f"ofi_raw must have shape ({total_bars},), got {ofi_arr.shape}")
            ofi_fin = np.isfinite(ofi_arr)
            signed_rt = np.where(ofi_fin, np.sign(ofi_arr) * np.sqrt(np.abs(ofi_arr)), 0.0)
            no_prior_scale = np.zeros(total_bars, dtype=bool)
            if ofi_scale_lagged is None:
                # 4A-P1-4 & 5A-P1-2 (spec §12.5 L605): strictly lagged prior-only dispersion
                # (MAD / IQR of unsigned magnitude roots sqrt(|OFI|) strictly over prior bars < j)!
                # Constant magnitude history (e.g. [-4,+4,-4,+4] -> roots all 2.0) yields
                # MAD = IQR = 0.0 -> ZERO_SCALE_DEGENERATE!
                abs_rt = np.abs(signed_rt)
                pref_scale = np.full(total_bars, np.nan, dtype=np.float64)
                ends_s = starts + counts_i
                for s0, s1 in zip(starts.tolist(), ends_s.tolist(), strict=True):
                    prior_vals: list[float] = []
                    for pos in range(s0, s1):
                        if len(prior_vals) < 2:
                            no_prior_scale[pos] = True
                        else:
                            p_arr = np.asarray(prior_vals, dtype=np.float64)
                            med_p = float(np.median(p_arr))
                            mad_p = 1.482602218505602 * float(np.median(np.abs(p_arr - med_p)))
                            if mad_p > 0.0:
                                pref_scale[pos] = mad_p
                            else:
                                q25_p, q75_p = np.quantile(p_arr, [0.25, 0.75])
                                iqr_p = float(q75_p - q25_p) / 1.3489795003921634
                                pref_scale[pos] = iqr_p if iqr_p > 0.0 else 0.0
                        if ofi_fin[pos]:
                            prior_vals.append(float(abs_rt[pos]))
                sc_arr = pref_scale
            else:
                sc_arr = np.asarray(ofi_scale_lagged, dtype=np.float64)
                if sc_arr.shape != (total_bars,):
                    raise ValueError(
                        f"ofi_scale_lagged must have shape ({total_bars},), got {sc_arr.shape}"
                    )
                no_prior_scale = ~np.isfinite(sc_arr)
            sc_ok = ofi_fin & np.isfinite(sc_arr) & (sc_arr > 0.0)
            safe_sc = np.where(sc_ok, sc_arr, 1.0)
            ch7_cofi = _safe_clip_fp64(np.where(sc_ok, signed_rt / safe_sc, 0.0), -4.0, 4.0)
            miss_ofi = (~ofi_fin) | no_prior_scale
            zero_sc = ofi_fin & (~no_prior_scale) & (~sc_ok)
            pres[miss_ofi, 7] = int(EraTag.STALE_PIT)
            reason[miss_ofi, 7] = int(LabelAbsentReason.DATA_MISSING)
            pres[zero_sc, 7] = int(EraTag.STALE_PIT)
            reason[zero_sc, 7] = int(LabelAbsentReason.ZERO_SCALE_DEGENERATE)
        else:
            # Bar-only OHLCV proxy when explicit L1 OFI is absent: mark DATA_MISSING cleanly!
            pres[:, 7] = int(EraTag.STALE_PIT)
            reason[:, 7] = int(LabelAbsentReason.DATA_MISSING)

        feats[:, 0] = sl_ret.astype(out_dtype)
        feats[:, 1] = sl_hl.astype(out_dtype)
        feats[:, 2] = vwap_spread.astype(out_dtype)
        feats[:, 3] = ch3_cum_vol.astype(out_dtype)
        feats[:, 4] = ch4_tod.astype(out_dtype)
        feats[:, 5] = ch5_vpin.astype(out_dtype)
        feats[:, 6] = ch6_jump.astype(out_dtype)
        feats[:, 7] = ch7_cofi.astype(out_dtype)

    return CausalTrajV15Result(features=feats, presence_i8=pres, absent_reason_u8=reason)


def build_causal_intraday_traj_v15_8ch_array(
    n_slices: int,
    counts: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    vwap: np.ndarray,
    *,
    slots: np.ndarray | None = None,
    tod_vol_median_ref: np.ndarray | None = None,
    adv_u_curve_fallback_ref: np.ndarray | None = None,
    ofi_raw: np.ndarray | None = None,
    ofi_scale_lagged: np.ndarray | None = None,
    era_lacks_ofi: bool = False,
    return_fp64: bool = False,
) -> np.ndarray:
    """Convenience wrapper returning strictly ``[B, 8]`` features array."""
    return build_causal_intraday_traj_v15_8ch(
        n_slices,
        counts,
        open_p,
        high_p,
        low_p,
        close_p,
        volume,
        vwap,
        slots=slots,
        tod_vol_median_ref=tod_vol_median_ref,
        adv_u_curve_fallback_ref=adv_u_curve_fallback_ref,
        ofi_raw=ofi_raw,
        ofi_scale_lagged=ofi_scale_lagged,
        era_lacks_ofi=era_lacks_ofi,
        return_fp64=return_fp64,
    ).features


def build_causal_intraday_traj_v3(
    n_slices: int,
    counts: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    vwap: np.ndarray,
    *,
    slots: np.ndarray | None = None,
    tod_vol_ref: np.ndarray | None = None,
    return_fp64: bool = False,
) -> np.ndarray:
    """Build 6-channel strictly causal ``intraday_traj_v3`` features ``[B, 6]`` (compat helper).

    Prefer ``build_causal_intraday_traj_v15_8ch`` (sealed §12.5 8-channel block) for all
    new V15 materializations.
    """
    counts_i = np.asarray(counts, dtype=np.int64)
    total_bars = int(counts_i.sum())
    out_dtype = np.float64 if return_fp64 else np.float32
    out = np.zeros((total_bars, len(TRAJ_V3_FEATURE_NAMES)), dtype=out_dtype)
    if counts_i.shape[0] == 0:
        return out
    if np.any(counts_i < 1) or np.any(counts_i > n_slices):
        raise ValueError("every session needs between 1 and n_slices bars")

    o_in = np.asarray(open_p, dtype=np.float64)
    c_in = np.asarray(close_p, dtype=np.float64)
    if total_bars != c_in.shape[0]:
        raise ValueError("counts do not add up to the number of bars")

    vol = np.maximum(np.where(np.isfinite(volume), np.asarray(volume, dtype=np.float64), 0.0), 0.0)
    starts = np.concatenate(([0], np.cumsum(counts_i)[:-1]))

    sl_arr: np.ndarray | None = None
    if slots is not None:
        sl_raw = np.asarray(slots)
        if sl_raw.dtype.kind not in ("i", "u") or np.issubdtype(sl_raw.dtype, np.bool_):
            raise ValueError(
                f"slots must have integer dtype (float/bool slots forbidden; got {sl_raw.dtype})"
            )
        if sl_raw.dtype.kind == "u" and np.any(sl_raw > np.iinfo(np.int64).max):
            raise ValueError("unsigned slot value exceeds INT64_MAX")
        sl_arr = sl_raw.astype(np.int64)
        if sl_arr.shape != (total_bars,):
            raise ValueError(f"slots must have shape ({total_bars},), got {sl_arr.shape}")
        if np.any(sl_arr < 0) or np.any(sl_arr >= int(n_slices)):
            raise ValueError(f"slots must lie in [0, {n_slices - 1}]")
        ends = starts + counts_i
        for s0, s1 in zip(starts.tolist(), ends.tolist(), strict=True):
            if s1 - s0 > 1 and np.any(sl_arr[s0 + 1 : s1] <= sl_arr[s0 : s1 - 1]):
                raise ValueError(
                    "slots must be strictly increasing within every session "
                    "(unordered or duplicate slots violate prefix causality)"
                )

    cum_vol_sc = np.zeros(total_bars, dtype=np.float64)
    vol_sc = np.zeros(total_bars, dtype=np.float64)
    prefix_pos = np.zeros(total_bars, dtype=np.float64)
    run_vmax = np.zeros(counts_i.shape[0], dtype=np.float64)
    run_v_sc = np.zeros(counts_i.shape[0], dtype=np.float64)
    for j in range(int(counts_i.max())):
        has = counts_i > j
        idx = starts[has] + j
        v_j = vol[idx]
        old_max = run_vmax[has]
        new_max = np.maximum(old_max, v_j)
        grew = (new_max > old_max) & (new_max > 0.0)
        if np.any(grew):
            scale_ratio = np.where(grew, old_max / np.where(grew, new_max, 1.0), 1.0)
            run_v_sc[has] = run_v_sc[has] * scale_ratio
            run_vmax[has] = new_max
        pos_m = new_max > 0.0
        v_sc_j = np.where(pos_m, v_j / np.where(pos_m, new_max, 1.0), 0.0)
        run_v_sc[has] += v_sc_j
        cum_vol_sc[idx] = run_v_sc[has]
        vol_sc[idx] = v_sc_j
        prefix_pos[idx] = float(j + 1)

    if sl_arr is not None:
        prefix_pos = sl_arr.astype(np.float64) + 1.0

    has_tod = np.zeros(total_bars, dtype=bool)
    tod_arr = np.ones(total_bars, dtype=np.float64)
    if tod_vol_ref is not None:
        tod_in = np.asarray(tod_vol_ref, dtype=np.float64)
        if tod_in.shape != (total_bars,):
            raise ValueError(f"tod_vol_ref must have shape ({total_bars},), got {tod_in.shape}")
        has_tod = np.isfinite(tod_in) & (tod_in > 0.0)
        tod_arr = np.where(has_tod, tod_in, 1.0)

    with np.errstate(all="ignore"):
        o = np.maximum(o_in, 1e-8)
        c = np.maximum(c_in, 1e-8)
        h = np.maximum(np.maximum(np.asarray(high_p, dtype=np.float64), o), c)
        lo = np.maximum(np.minimum(np.minimum(np.asarray(low_p, dtype=np.float64), o), c), 1e-8)
        span = np.maximum(h - lo, 1e-8 * c)
        vw = np.asarray(vwap, dtype=np.float64)
        px = np.where(np.isfinite(vw) & (vw > 0.0), vw, c_in)
        # 6A-P1-4: Single-slice VWAP avoids (px * vol) / vol overflow at extreme volume=1e308!
        s_vwap = np.where(np.isfinite(px) & (px > 0.0), px, c)

        sl_ret = _safe_clip_fp64(np.log(c / o), -3.0, 3.0)
        sl_hl = _safe_clip_fp64(np.log(h / lo), 0.0, 3.0)
        clv = ((c - lo) - (h - c)) / span

        pos_cum = np.isfinite(cum_vol_sc) & (cum_vol_sc > 0.0)
        prefix_share = np.where(pos_cum, vol_sc / np.where(pos_cum, cum_vol_sc, 1.0), 0.0)
        prefix_intensity = prefix_share * prefix_pos
        tod_intensity = vol / tod_arr
        vol_intensity = np.where(has_tod, tod_intensity, prefix_intensity)
        flow_weight = np.where(
            has_tod,
            np.clip(tod_intensity, 0.0, 4.0) / 4.0,
            prefix_share,
        )

        out[:, 0] = sl_ret.astype(out_dtype)
        out[:, 1] = sl_hl.astype(out_dtype)
        out[:, 2] = _safe_clip_fp64((c - s_vwap) / span, -2.0, 2.0).astype(out_dtype)
        out[:, 3] = _safe_clip_fp64(np.log1p(np.maximum(vol_intensity, 0.0)), 0.0, 4.0).astype(
            out_dtype
        )
        out[:, 4] = _safe_clip_fp64(clv * flow_weight, -1.0, 1.0).astype(out_dtype)
        out[:, 5] = _safe_clip_fp64(
            1.0 - np.abs(sl_ret) / np.maximum(sl_hl, 1e-6), 0.0, 1.0
        ).astype(out_dtype)

    return out


@dataclass(frozen=True)
class GateALeakReport:
    """Result of Gate A positive-control afternoon-leak detector."""

    passed: bool
    morning_cutoff_slice: int
    n_slices: int
    max_morning_abs_diff: float
    per_channel_max_diff: dict[str, float]
    legacy_positive_control_max_diff: float
    legacy_positive_control_bar0_ch3_diff: float
    positive_control_detected_leak: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "morning_cutoff_slice": self.morning_cutoff_slice,
            "n_slices": self.n_slices,
            "max_morning_abs_diff": self.max_morning_abs_diff,
            "per_channel_max_diff": dict(self.per_channel_max_diff),
            "legacy_positive_control_max_diff": self.legacy_positive_control_max_diff,
            "legacy_positive_control_bar0_ch3_diff": self.legacy_positive_control_bar0_ch3_diff,
            "positive_control_detected_leak": self.positive_control_detected_leak,
        }


def run_gate_a_positive_control_detector(
    candidate_builder: Callable[..., Any] = build_causal_intraday_traj_v15_8ch_array,
    *,
    n_slices: int = 13,
    morning_cutoff_slice: int = 6,
    afternoon_vol_multiplier: float = 100.0,
    afternoon_price_multiplier: float = 1.5,
    legacy_leak_threshold: float = 0.1,
) -> GateALeakReport:
    """Execute Gate A positive-control test for intraday afternoon-to-morning leakage.

    Supports arbitrary ``n_slices >= 2`` (including ``n_slices=13`` US RTH and ``n_slices=14``!)
    and both 8-channel ``intraday_traj_causal_v15`` and 6-channel ``intraday_traj_v3``.
    """
    if n_slices < 2:
        raise ValueError(f"n_slices must be >= 2, got {n_slices}")
    if not (0 <= morning_cutoff_slice < n_slices - 1):
        raise ValueError(
            f"morning_cutoff_slice must be in [0, {n_slices - 2}], got {morning_cutoff_slice}"
        )

    counts = np.array([n_slices], dtype=np.int64)
    base_o = np.linspace(100.0, 100.0 + 0.1 * (n_slices - 1), n_slices, dtype=np.float64)
    canonical_13 = [
        0.15,
        -0.10,
        0.25,
        -0.05,
        0.30,
        0.10,
        -0.20,
        0.05,
        -0.15,
        0.20,
        -0.10,
        0.15,
        0.10,
    ]
    if n_slices <= len(canonical_13):
        offsets = np.array(canonical_13[:n_slices], dtype=np.float64)
    else:
        rng = np.random.default_rng(7)
        extra = rng.normal(0.0, 0.15, size=n_slices - len(canonical_13))
        offsets = np.concatenate([np.array(canonical_13, dtype=np.float64), extra])
    base_c = base_o + offsets
    base_h = np.maximum(base_o, base_c) + 0.25
    base_l = np.minimum(base_o, base_c) - 0.25
    base_v = np.ones(n_slices, dtype=np.float64)
    base_vw = 0.5 * (base_o + base_c)

    mut_o = base_o.copy()
    mut_h = base_h.copy()
    mut_l = base_l.copy()
    mut_c = base_c.copy()
    mut_v = base_v.copy()
    mut_vw = base_vw.copy()

    aft = slice(morning_cutoff_slice + 1, n_slices)
    mut_o[aft] *= afternoon_price_multiplier
    mut_h[aft] *= afternoon_price_multiplier
    mut_l[aft] *= afternoon_price_multiplier
    mut_c[aft] *= afternoon_price_multiplier
    mut_v[aft] *= afternoon_vol_multiplier
    mut_vw[aft] *= afternoon_price_multiplier

    raw_base = candidate_builder(n_slices, counts, base_o, base_h, base_l, base_c, base_v, base_vw)
    raw_mut = candidate_builder(n_slices, counts, mut_o, mut_h, mut_l, mut_c, mut_v, mut_vw)
    cand_base = np.asarray(
        raw_base.features if isinstance(raw_base, CausalTrajV15Result) else raw_base,
        dtype=np.float64,
    )
    cand_mut = np.asarray(
        raw_mut.features if isinstance(raw_mut, CausalTrajV15Result) else raw_mut,
        dtype=np.float64,
    )
    n_ch = int(cand_base.shape[1])
    if n_ch == len(TRAJ_CAUSAL_FEATURES_8):
        ch_names = TRAJ_CAUSAL_FEATURES_8
    elif n_ch == len(TRAJ_V3_FEATURE_NAMES):
        ch_names = TRAJ_V3_FEATURE_NAMES
    else:
        ch_names = tuple(f"ch_{i}" for i in range(n_ch))

    morn = slice(0, morning_cutoff_slice + 1)
    diff_morn = np.abs(cand_base[morn] - cand_mut[morn])
    per_ch = {name: float(diff_morn[:, idx].max()) for idx, name in enumerate(ch_names)}
    max_diff = float(diff_morn.max())

    # Positive control on legacy formula (exact 6 last slices * 100x on 13-slice fixture)
    leg_base = build_legacy_eod_trajectory_slices(
        n_slices, counts, base_o, base_h, base_l, base_c, base_v, base_vw
    ).astype(np.float64)
    leg_mut = build_legacy_eod_trajectory_slices(
        n_slices, counts, mut_o, mut_h, mut_l, mut_c, mut_v, mut_vw
    ).astype(np.float64)
    leg_diff_morn = np.abs(leg_base[morn] - leg_mut[morn])
    leg_max = float(leg_diff_morn.max())
    leg_bar0_ch3 = float(abs(leg_base[0, 3] - leg_mut[0, 3]))
    pos_ctrl_ok = leg_max > legacy_leak_threshold

    return GateALeakReport(
        passed=(max_diff == 0.0 and pos_ctrl_ok),
        morning_cutoff_slice=morning_cutoff_slice,
        n_slices=n_slices,
        max_morning_abs_diff=max_diff,
        per_channel_max_diff=per_ch,
        legacy_positive_control_max_diff=leg_max,
        legacy_positive_control_bar0_ch3_diff=leg_bar0_ch3,
        positive_control_detected_leak=pos_ctrl_ok,
    )


__all__ = [
    "CausalTrajV15Result",
    "GateALeakReport",
    "TRAJ_CAUSAL_FEATURES_8",
    "TRAJ_LEGACY_CAUSALITY_TAG",
    "TRAJ_V15_BLOCK_NAME",
    "TRAJ_V15_SCHEMA_VERSION",
    "TRAJ_V3_FEATURE_NAMES",
    "build_causal_intraday_traj_v15_8ch",
    "build_causal_intraday_traj_v15_8ch_array",
    "build_causal_intraday_traj_v3",
    "build_legacy_eod_trajectory_slices",
    "build_trailing_tod_volume_profile",
    "run_gate_a_positive_control_detector",
]
