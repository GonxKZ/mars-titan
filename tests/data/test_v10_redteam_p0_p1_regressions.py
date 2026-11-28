"""Regression tests locking down every Wave-10 Red-Team P0 & P1 causal/hygiene invariant."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from mars_titan.data.dual_complete_datasets_v10 import (
    _link_dir_pre2024,
    _seal_parquet_pre2024,
    prepend_continuous_century_to_splits,
)
from mars_titan.data.financial_news_lake_v10 import (
    assign_causal_effective_session,
    parse_news_timestamps_utc,
)
from mars_titan.data.master_multimodal_fusion_v10_sota import (
    V10_REGIME_NAMES,
    _load_v10_regime_features,
    build_century_pre2000_panel_v10,
)


def test_p0_1_cn_us_gpr_kf49_strict_plus_1d_timezone_lag(tmp_path: Path) -> None:
    """CN (07:00 UTC close) MUST NOT see same-day US KF-49 or US/UK GPR (20:00 UTC close)."""
    pol = tmp_path / "hierarchical_news_sector" / "government_policy_emv"
    cent = tmp_path / "century_pre2000" / "US"
    (cent / "century_news_1900").mkdir(parents=True)
    (cent / "crsp_portfolios_1926").mkdir(parents=True)
    pol.mkdir(parents=True)

    dates = pd.bdate_range("2020-01-02", periods=60).strftime("%Y-%m-%d").tolist()
    gpr_vals = np.linspace(100.0, 120.0, len(dates))
    gpr_vals[40] = 900.0  # Huge geopolitical shock on day 40 (US/UK close)
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"date": dates, "GPRD": gpr_vals})),
        cent / "century_news_1900" / "gpr_daily_1985.parquet",
    )
    kf_a = np.zeros(len(dates))
    kf_b = np.ones(len(dates)) * 0.01
    kf_b[40] = 0.50  # Huge US dispersion shock on day 40 (20:00 UTC)
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"date": dates, "Ind1": kf_a, "Ind2": kf_b})),
        cent / "crsp_portfolios_1926" / "ind49_daily_1926.parquet",
    )

    us_reg, _ = _load_v10_regime_features(dates, tmp_path, "US")
    cn_reg, _ = _load_v10_regime_features(dates, tmp_path, "CN")

    # On US, shock appears on day 40 (z>4); on CN, day 40 MUST NOT see shock (ramp z<2, day 41 >4!)
    assert us_reg[40, 4] > 4.0  # v10_pol_geopolitics_gpr_z
    assert us_reg[40, 8] > 4.0  # v10_kf_ind49_dispersion_z
    assert cn_reg[40, 4] < 2.0 and cn_reg[41, 4] > 4.0
    assert cn_reg[40, 8] < 2.0 and cn_reg[41, 8] > 4.0


def test_p0_2_century_regime_exact_name_alignment_no_slot_shift(tmp_path: Path) -> None:
    """When v10_kf_ind49_spread_z is deduped (9 cols kept), century MUST NOT shift slots."""
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as s6

    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=20, seed=11
    )
    sp["tickers"] = [f"T{j:03d}" for j in range(20)]
    # Simulate 2 v9 regime cols + 9 kept v10 cols (v10_kf_ind49_spread_z dropped) = 11 reg cols
    kept_v10 = [nm for nm in V10_REGIME_NAMES if nm != "v10_kf_ind49_spread_z"]
    mod_reg_names = ["v9_prev_a", "v9_last_col", *kept_v10]
    r9_dim = len(mod_reg_names)
    a9_dim = 4
    phys_dim = int(sp["dims"]["physics_dim"])
    assert phys_dim >= r9_dim + a9_dim
    sp["daily_v9_dims"] = (r9_dim, a9_dim)
    sp["daily_v9_regime_names"] = mod_reg_names

    # Build century session with distinct sentinel values 1.0..10.0 for the 10 V10_REGIME_NAMES
    x_cent = torch.zeros(20, 19, dtype=torch.float32)
    for idx_r in range(10):
        x_cent[:, 9 + idx_r] = float(idx_r + 1) * 0.5
    pt_p = tmp_path / "cent.pt"
    torch.save(
        {
            "market": "US",
            "cut_date": "2000-01-01",
            "regime_feature_names": list(V10_REGIME_NAMES),
            "sessions": [
                {
                    "date": "1999-12-30",
                    "day_int": 10955,
                    "assets": sp["tickers"],
                    "x": x_cent,
                    "y": torch.randn(20) * 0.01,
                }
            ],
        },
        pt_p,
    )
    out = prepend_continuous_century_to_splits(sp, pt_p, market="US")
    phys0 = out["train"][0]["physics_v4"]
    v10_reg_start = phys_dim - a9_dim - r9_dim
    # Last v9 slot (`v9_last_col`) MUST stay 0.0 (NEVER overwritten by v10_pol_monetary_z!)
    assert torch.allclose(phys0[:, v10_reg_start + 1], torch.zeros(20))
    # First kept v10 slot (`v10_pol_monetary_z`) MUST equal sentinel 0.5 (not shifted!)
    assert torch.allclose(phys0[:, v10_reg_start + 2], torch.full((20,), 0.5))
    # 9th kept v10 slot (`v10_kf_ind49_dispersion_z`, idx 8 -> sentinel 4.5) MUST be at index +10
    assert torch.allclose(phys0[:, v10_reg_start + 10], torch.full((20,), 4.5))


def test_p0_3_seal_parquet_pre2024_strips_post2023_rows_and_excludes_2024_files(
    tmp_path: Path,
) -> None:
    """Packaged modality folders MUST have ZERO >= 2024 rows in any parquet file."""
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()

    # 1. Pure 2024-only file -> MUST be excluded completely
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"date": ["2024-02-01", "2025-01-03"], "v": [1.0, 2.0]})),
        src_dir / "jevm_2025_only.parquet",
    )
    # 2. Mixed 2023 + 2024 file -> MUST keep ONLY < 2024 rows
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                {
                    "effective_session_date": ["2023-12-29", "2024-01-02"],
                    "v": [1.0, 2.0],
                }
            )
        ),
        src_dir / "mixed_news.parquet",
    )
    # 3. Pre-existing stale 2024 file in dst -> MUST be purged
    dst_dir.mkdir()
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"date": ["2024-05-01"], "v": [9.0]})),
        dst_dir / "financial_news_2024.parquet",
    )

    kept = _link_dir_pre2024(src_dir, dst_dir)
    assert kept == 1
    assert not (dst_dir / "jevm_2025_only.parquet").exists()
    assert not (dst_dir / "financial_news_2024.parquet").exists()
    df_m = pq.read_table(dst_dir / "mixed_news.parquet").to_pandas()
    assert list(df_m["effective_session_date"]) == ["2023-12-29"]
    # Explicit _seal_parquet_pre2024 check on _2024 suffix, capitalized Year, year_month & 2023 news
    p24 = src_dir / "financial_news_2024.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"date": ["2023-01-01"]})), p24)
    assert _seal_parquet_pre2024(p24, dst_dir / p24.name) is False

    p_epu = src_dir / "epu_monthly_1985.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"Year": [2023, 2024], "v": [1.0, 2.0]})), p_epu
    )
    assert _seal_parquet_pre2024(p_epu, dst_dir / p_epu.name) is True
    assert list(pq.read_table(dst_dir / p_epu.name).to_pandas()["Year"]) == [2023]

    p_mo = src_dir / "all_months.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                {"year_month": ["2023-12", "2024-01"], "last_date": ["2023-12-29", "2024-01-31"]}
            )
        ),
        p_mo,
    )
    assert _seal_parquet_pre2024(p_mo, dst_dir / p_mo.name) is True
    assert list(pq.read_table(dst_dir / p_mo.name).to_pandas()["year_month"]) == ["2023-12"]

    p_n23 = src_dir / "2023.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({"effective_session_date": ["2023-12-29", "2024-01-01"]})
        ),
        p_n23,
    )
    assert _seal_parquet_pre2024(p_n23, dst_dir / p_n23.name) is True
    assert list(pq.read_table(dst_dir / p_n23.name).to_pandas()["effective_session_date"]) == [
        "2023-12-29"
    ]

    # Verify purge_stale=False preserves earlier files when merging two dirs (1992..1999+2000..2023)
    src_b = tmp_path / "src_b"
    src_b.mkdir()
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"session_date": ["1999-12-30"]})),
        src_b / "1999.parquet",
    )
    _link_dir_pre2024(src_b, dst_dir, purge_stale=False)
    assert (dst_dir / "1999.parquet").exists() and (dst_dir / "mixed_news.parquet").exists()


def test_p0_4_and_p1_3_date_only_midnight_shift_reuters_est_and_fred_lag(tmp_path: Path) -> None:
    """Date-only midnight news shifts +1 weekday; Reuters EST parses; FRED AAA/BAA lags +1m."""
    # 1. US FNSPID UTC midnight -> next weekday AFTER UTC calendar date
    eff_u, bkt_u = assign_causal_effective_session(
        pd.Series(["2023-01-03T00:00:00Z", "2023-01-06T00:00:00Z"]),
        "US",
        shift_midnight_date_only=True,
    )
    assert list(eff_u) == ["2023-01-04", "2023-01-09"]  # Tue->Wed, Fri->Mon!
    assert list(bkt_u) == ["date_only_next_day", "date_only_next_day"]

    # 2. CN Eastmoney CST midnight (16:00Z prev day = 00:00 CST) -> next weekday AFTER CST date
    eff_c, bkt_c = assign_causal_effective_session(
        pd.Series(["2023-11-22T16:00:00Z"]),  # 2023-11-23 00:00:00 CST (Thu)
        "CN",
        shift_midnight_date_only=True,
    )
    assert list(eff_c) == ["2023-11-24"]  # Thu -> Fri (NEVER same day!)
    assert list(bkt_c) == ["date_only_next_day"]

    # 3. Reuters EST/EDT string parsing
    ts_r = parse_news_timestamps_utc(
        pd.Series(["Mon Nov 13, 2006 3:16am EST", "Fri Jul 13, 2007 5:30pm EDT"])
    )
    assert ts_r.notna().all()
    eff_r, bkt_r = assign_causal_effective_session(ts_r, "US")
    assert list(eff_r) == ["2006-11-13", "2007-07-16"]  # 3:16am EST pre; Fri 5:30pm EDT -> Mon!
    assert list(bkt_r) == ["pre", "post"]

    # 4. Century FRED AAA/BAA strict +1 month lag & multi-day gap (>5d) target exclusion
    cent_us = tmp_path / "century_pre2000" / "US"
    (cent_us / "century_macro_1871").mkdir(parents=True)
    (cent_us / "century_daily_1962_1999").mkdir(parents=True)
    (tmp_path / "hierarchical_news_sector" / "government_policy_emv").mkdir(parents=True)

    # Monthly FRED AAA/BAA with huge jump in Feb 1999 -> MUST NOT appear on 1999-02-01 (Mar 1!)
    m_dates = pd.date_range("1996-01-01", "1999-12-01", freq="MS").strftime("%Y-%m-%d").tolist()
    aaa = [6.0] * len(m_dates)
    baa = [7.0] * len(m_dates)
    feb99_i = m_dates.index("1999-02-01")
    baa[feb99_i:] = [14.0] * (len(m_dates) - feb99_i)
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"date": m_dates, "value": aaa})),
        cent_us / "century_macro_1871" / "fred_AAA.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"date": m_dates, "value": baa})),
        cent_us / "century_macro_1871" / "fred_BAA.parquet",
    )

    # Daily prices with a 30-day trading halt between 1999-01-15 and 1999-02-15
    d_list = (
        pd.bdate_range("1998-06-01", "1999-01-15").strftime("%Y-%m-%d").tolist()
        + pd.bdate_range("1999-02-01", "1999-03-15").strftime("%Y-%m-%d").tolist()
    )
    rows = []
    for tk_i in range(16):
        px = 10.0 * np.cumprod(1.0 + np.linspace(-0.002, 0.003, len(d_list)))
        for d_s, p_v in zip(d_list, px, strict=False):
            rows.append({"ticker": f"A{tk_i:02d}", "session_date": d_s, "adj_close": float(p_v)})
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(rows)),
        cent_us / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet",
    )
    out_c = tmp_path / "out_cent"
    build_century_pre2000_panel_v10(tmp_path, out_c, "US")
    pt = torch.load(
        out_c / "century_pre2000_sessions_US.pt", map_location="cpu", weights_only=False
    )
    by_d = {s["date"]: s for s in pt["sessions"]}
    # Gap-day 1999-01-15 (next row is 17 calendar days later -> > 5d!) MUST be excluded!
    assert "1999-01-15" not in by_d
    # FRED Feb 1999 spike MUST NOT appear on 1999-02-01 (only on/after 1999-03-01!)
    assert float(by_d["1999-02-01"]["x"][0, 8].item()) < 0.5
    assert float(by_d["1999-03-01"]["x"][0, 8].item()) > 2.0
    assert json.loads((out_c / "century_panel_manifest_US.json").read_text())["sessions"] > 0
