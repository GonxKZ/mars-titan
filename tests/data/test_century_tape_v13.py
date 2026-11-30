"""Historical tape v13: reference parity, the five corrections, causality, determinism, seal."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import torch

from mars_titan.data.century_tape_v13 import (
    ABSENT_OVER_LIMIT,
    ABSENT_SPLIT,
    CUT_DATES,
    SEAL_EPOCH_DAY,
    TARGET_SKIPPED_SESSION,
    TIER_TAPE,
    BridgeInputs,
    CenturyTapeConfig,
    SplitRule,
    assert_sealed,
    build_century_tape_v13,
    detect_split_like_shifts,
    load_bridge_inputs,
    market_calendar,
    sha256_file,
)
from mars_titan.data.master_multimodal_fusion_v10_sota import build_century_pre2000_panel_v10

REAL_LAKE = Path("/home/gpic/.local/state/mars-titan/multiframe_market_lake_v10")
REAL_DATA = os.environ.get("MARS_TITAN_CENTURY_REAL_DATA", "") == "1" and REAL_LAKE.is_dir()
real_data = pytest.mark.skipif(not REAL_DATA, reason="set MARS_TITAN_CENTURY_REAL_DATA=1")

US_DATES = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1998-06-01", "1999-12-31")]
CN_DATES = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1998-09-01", "1999-12-30")]
SPLIT_DAY = US_DATES[200]
CRASH_DAY = US_DATES[210]
GAP_DAY = US_DATES[150]
JUMP_DAY = US_DATES[120]
PENNY_DAY = US_DATES[180]


def _grid(x: np.ndarray, step: float = 1.0 / 16.0) -> np.ndarray:
    return np.maximum(np.round(np.asarray(x, dtype=np.float64) / step), 1.0) * step


def _walk(rng: np.random.Generator, n: int, start: float, vol: float = 0.02) -> np.ndarray:
    return start * np.exp(np.cumsum(rng.normal(0.0, vol, size=n)))


def _tape_ticker(
    rng: np.random.Generator, name: str, dates: list[str], start: float
) -> pd.DataFrame:
    n = len(dates)
    close = _grid(_walk(rng, n, start))
    prev = np.concatenate([[close[0]], close[:-1]])
    opn = _grid(prev * (1.0 + rng.normal(0.0, 0.004, size=n)))
    high = np.maximum(opn, close) * (1.0 + np.abs(rng.normal(0.0, 0.003, size=n)))
    low = np.minimum(opn, close) * (1.0 - np.abs(rng.normal(0.0, 0.003, size=n)))
    vol = np.round(np.exp(rng.normal(11.0, 0.3, size=n)))
    return pd.DataFrame(
        {
            "ticker": name,
            "session_date": dates,
            "raw_rth_open": opn,
            "raw_rth_high": high,
            "raw_rth_low": low,
            "raw_rth_close": close,
            "raw_rth_volume": vol,
            "raw_rth_vwap": (opn + close) / 2.0,
            "n_bars_1m_rth": np.full(n, 120, dtype=np.int32),
        }
    )


def _scale_from(df: pd.DataFrame, i: int, factor: float, volume_factor: float) -> None:
    """Shift the price level of a tape ticker from row i on (a split: price x factor)."""
    for col in ("raw_rth_open", "raw_rth_high", "raw_rth_low", "raw_rth_close", "raw_rth_vwap"):
        vals = df[col].to_numpy(dtype=np.float64).copy()
        vals[i:] = vals[i:] * factor
        df[col] = vals
    v = df["raw_rth_volume"].to_numpy(dtype=np.float64).copy()
    v[i:] = v[i:] * volume_factor
    df["raw_rth_volume"] = v


def make_us_tables(seed: int = 7) -> dict[str, pd.DataFrame]:
    """A small US lake: 17 portfolios, 6 adjusted equities, 21 raw tape tickers, regime sources."""
    rng = np.random.default_rng(seed)
    n = len(US_DATES)
    ind = pd.DataFrame({"date": US_DATES})
    for k in range(14):
        ind[f"Ind{k:02d}"] = rng.normal(0.0004, 0.01, size=n)
    ind.loc[:59, "Ind13"] = np.nan  # a portfolio that does not exist at the start
    ind["era"] = "century_pre2000"
    port = pd.DataFrame({"date": US_DATES})
    for k in range(3):
        port[f"ME{k} BM{k}"] = rng.normal(0.0004, 0.01, size=n)
    port["era"] = "century_pre2000"

    us62 = []
    for name in ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF"):
        adj = _walk(rng, n, 30.0)
        us62.append(pd.DataFrame({"ticker": name, "session_date": US_DATES, "adj_close": adj}))
    us62_df = pd.concat(us62, ignore_index=True)
    # A data glitch in the adjusted file (+250 %): the tape row of that day stays usable.
    hit = (us62_df["ticker"] == "AAA") & (us62_df["session_date"] == US_DATES[90])
    us62_df.loc[hit, "adj_close"] = us62_df.loc[hit, "adj_close"] * 3.5

    tape = [_tape_ticker(rng, f"T{k:02d}", US_DATES, 20.0 + 4.0 * k) for k in range(15)]
    tape.append(_tape_ticker(rng, "AAA", US_DATES, 60.0))  # same symbol as an adjusted equity
    split = _tape_ticker(rng, "SPLT", US_DATES, 60.0)
    _scale_from(split, 200, 2.0 / 3.0, 1.5)  # 3:2 split: same dollar volume
    tape.append(split)
    crash = _tape_ticker(rng, "CRSH", US_DATES, 60.0)
    _scale_from(crash, 210, 0.68, 1.0)  # real collapse to 68 % ...
    vol = crash["raw_rth_volume"].to_numpy(dtype=np.float64).copy()
    vol[210] *= 12.0  # ... on twelve times the usual volume
    crash["raw_rth_volume"] = vol
    tape.append(crash)
    gap = _tape_ticker(rng, "GAPY", US_DATES, 40.0)
    tape.append(gap.drop(index=150).reset_index(drop=True))  # does not trade one session
    jump = _tape_ticker(rng, "BIGR", US_DATES, 40.0)
    _scale_from(jump, 120, 1.5, 1.0)  # +50 % with ordinary volume: over the 35 % limit
    tape.append(jump)
    penny = _tape_ticker(rng, "PENY", US_DATES, 0.5)
    for col in ("raw_rth_open", "raw_rth_high", "raw_rth_low", "raw_rth_close", "raw_rth_vwap"):
        vals = np.full(n, 0.375)
        vals[180:] = 0.25  # one tick down: exactly 2/3 of the previous close, on the quote grid
        penny[col] = vals
    penny["n_bars_1m_rth"] = np.int32(3)
    tape.append(penny)
    tape_df = pd.concat(tape, ignore_index=True)

    months = pd.date_range("1997-01-01", "2025-06-01", freq="MS")
    avail = [m.strftime("%Y-%m-%d") for m in months]
    cat = pd.DataFrame(
        {
            "year": months.year,
            "month": months.month,
            "2_monetary_policy": rng.normal(100, 20, len(months)),
            "fiscal_policy_taxes_or_spending": rng.normal(100, 20, len(months)),
            "8_trade_policy": rng.normal(100, 20, len(months)),
            "6_regulation": rng.normal(100, 20, len(months)),
            "available_from_date": avail,
        }
    )
    emv = pd.DataFrame(
        {
            "year": months.year,
            "month": months.month,
            "inflation_emv_tracker": rng.normal(2, 0.5, len(months)),
            "interest_rates_emv_tracker": rng.normal(2, 0.5, len(months)),
            "policy_related_emv_tracker": rng.normal(2, 0.5, len(months)),
            "available_from_date": avail,
        }
    )
    gl = pd.DataFrame(
        {
            "year": months.year,
            "month": months.month,
            "gepu_current": rng.normal(120, 30, len(months)),
            "available_from_date": avail,
        }
    )
    cn = pd.DataFrame(
        {
            "year": months.year,
            "month": months.month,
            "cn_mainland_epu": rng.normal(120, 30, len(months)),
            "cn_trade_policy_unc": rng.normal(120, 30, len(months)),
            "available_from_date": avail,
        }
    )
    days = pd.date_range("1997-01-01", "2025-06-30", freq="D")
    gpr = pd.DataFrame(
        {
            "DAY": days.strftime("%Y%m%d").astype(np.int64),
            "GPRD": rng.normal(100, 25, len(days)),
            "date": days,
        }
    )
    shiller = pd.DataFrame(
        {"date": [m.strftime("%Y-%m") for m in months], "cape": rng.normal(25, 4, len(months))}
    )
    aaa = pd.DataFrame({"date": avail, "value": rng.normal(6, 0.4, len(months)), "era": "x"})
    baa = pd.DataFrame({"date": avail, "value": rng.normal(7, 0.4, len(months)), "era": "x"})
    return {
        "ind49": ind,
        "port25": port,
        "us62": us62_df,
        "tape": tape_df,
        "cat_epu": cat,
        "emv": emv,
        "gl_epu": gl,
        "cn_epu": cn,
        "gpr": gpr,
        "shiller": shiller,
        "aaa": aaa,
        "baa": baa,
    }


def make_cn_tables(seed: int = 11) -> dict[str, pd.DataFrame]:
    """A small CN lake: 20 adjusted equities with a suspension, a jump and a stray date."""
    rng = np.random.default_rng(seed)
    base = make_us_tables(seed)
    rows = []
    for k in range(20):
        name = f"{600000 + k}.SS" if k % 2 else f"{k:06d}.SZ"
        adj = _walk(rng, len(CN_DATES), 3.0 + k)
        rows.append(pd.DataFrame({"ticker": name, "session_date": CN_DATES, "adj_close": adj}))
    cn = pd.concat(rows, ignore_index=True)
    susp = (cn["ticker"] == "000002.SZ") & cn["session_date"].isin(CN_DATES[100:110])
    cn = cn.loc[~susp].reset_index(drop=True)  # suspended for ten sessions
    hit = (cn["ticker"] == "000004.SZ") & (cn["session_date"] >= CN_DATES[140])
    cn.loc[hit, "adj_close"] = cn.loc[hit, "adj_close"] * 1.7  # +70 %: over the 50 % limit
    stray = pd.DataFrame(
        {"ticker": ["000006.SZ"], "session_date": ["1999-06-19"], "adj_close": [9.0]}
    )  # a Saturday with a single row: not a market session
    cn = pd.concat([cn, stray], ignore_index=True)
    out = {k: v for k, v in base.items() if k not in ("us62", "tape", "port25")}
    out["cn"] = cn
    return out


def write_lake(root: Path, tables: dict[str, pd.DataFrame]) -> Path:
    cent = root / "century_pre2000"
    pol = root / "hierarchical_news_sector" / "government_policy_emv"
    targets = {
        "ind49": cent / "US" / "crsp_portfolios_1926" / "ind49_daily_1926.parquet",
        "port25": cent / "US" / "crsp_portfolios_1926" / "port25_5x5_daily_1926.parquet",
        "us62": cent / "US" / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet",
        "cn": cent / "CN" / "century_daily_1990_2005" / "all_cn_pre2006_daily.parquet",
        "cat_epu": pol / "us_categorical_epu_1985.parquet",
        "emv": pol / "us_emv_45cat_1985.parquet",
        "gl_epu": pol / "global_epu_1997.parquet",
        "cn_epu": pol / "cn_mainland_epu_1949.parquet",
        "gpr": cent / "US" / "century_news_1900" / "gpr_daily_1985.parquet",
        "shiller": cent / "US" / "century_macro_1871" / "shiller_ie_data_1871.parquet",
        "aaa": cent / "US" / "century_macro_1871" / "fred_AAA.parquet",
        "baa": cent / "US" / "century_macro_1871" / "fred_BAA.parquet",
    }
    for key, df in tables.items():
        if key == "tape":
            m92 = cent / "US" / "intraday_1992_1999" / "1d_micro"
            m92.mkdir(parents=True, exist_ok=True)
            for year, part in df.groupby(df["session_date"].str.slice(0, 4), sort=True):
                pq.write_table(
                    pa.Table.from_pandas(part.reset_index(drop=True), preserve_index=False),
                    m92 / f"{year}.parquet",
                )
            continue
        dst = targets[key]
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dst)
    return root


def make_modern(
    root: Path,
    market: str,
    tables: dict[str, pd.DataFrame],
    *,
    n_sessions: int = 45,
    first_valid: int = 25,
    seed: int = 3,
    after_valid_scale: float = 1.0,
) -> BridgeInputs:
    """Modern panel grid + prepared prices; the first valid modern session is first_valid."""
    rng = np.random.default_rng(seed)
    cut = CUT_DATES[market]
    sessions = [
        d.strftime("%Y-%m-%d")
        for d in pd.bdate_range(pd.Timestamp(cut) + pd.Timedelta(days=2), periods=n_sessions)
    ]
    if market == "US":
        last_adj = tables["us62"].groupby("ticker")["adj_close"].last()
        last_raw = tables["tape"].groupby("ticker")["raw_rth_close"].last()
        plan = {
            name: ("adj", float(last_adj[name])) for name in ("AAA", "BBB", "CCC", "DDD", "EEE")
        }
        plan["FFF"] = ("mismatch", float(last_adj["FFF"]))  # modern series on another scale
        for name in ("T00", "T02", "T03", "T04"):  # unadjusted modern prices: same scale
            plan[name] = ("raw", float(last_raw[name]))
        plan["T01"] = ("adjusted_raw", float(last_raw["T01"]))  # raw tape vs adjusted modern
        plan["T05"] = ("late_raw", float(last_raw["T05"]))  # reappears weeks after the cut
    else:
        last_adj = tables["cn"].groupby("ticker")["adj_close"].last()
        names = sorted(last_adj.index)[:10]
        plan = {name: ("adj", float(last_adj[name])) for name in names[:9]}
        plan[names[9]] = ("mismatch", float(last_adj[names[9]]))
    for k in range(12):
        plan[f"NEW{k:02d}"] = ("new", 25.0 + k)
    tickers = sorted(plan)
    prep = root / "prepared"
    for name in tickers:
        kind, anchor = plan[name]
        start = {"mismatch": anchor * 0.3, "adjusted_raw": anchor * 0.731}.get(kind, anchor)
        close = start * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n_sessions)))
        if kind in ("raw", "late_raw"):
            close = _grid(close)
        close[first_valid + 1 :] = close[first_valid + 1 :] * after_valid_scale
        opn = close if kind in ("raw", "late_raw") else close * 1.001
        df = pd.DataFrame(
            {
                "open": opn,
                "high": np.maximum(opn, close),
                "low": np.minimum(opn, close),
                "close": close,
                "volume": 1.0e6,
                "session": pd.Categorical(sessions),
            }
        )
        if kind == "late_raw":
            df = df.iloc[12:].reset_index(drop=True)
        dst = prep / market / name / "prices.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dst)
    panel = root / "panel" / market
    panel.mkdir(parents=True, exist_ok=True)
    epochs = np.array(
        [(pd.Timestamp(s) - pd.Timestamp("1970-01-01")).days for s in sessions], dtype=np.int32
    )
    active = np.zeros((n_sessions, len(tickers)), dtype=bool)
    active[first_valid:, :] = True
    target = np.full((n_sessions, len(tickers)), np.nan, dtype=np.float32)
    target[first_valid:, :] = 0.01
    np.save(panel / "session_epochs.npy", epochs)
    np.save(panel / "active_mask.npy", active)
    np.save(panel / "target_y.npy", target)
    (panel / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")
    return load_bridge_inputs(panel, prep, market)


def _load(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _by_date(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["date"]: s for s in payload["sessions"]}


NO_BRIDGE = CenturyTapeConfig(bridge=False)


@pytest.fixture(scope="module")
def us_lake(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, pd.DataFrame]]:
    tables = make_us_tables()
    return write_lake(tmp_path_factory.mktemp("us_lake"), tables), tables


@pytest.fixture(scope="module")
def cn_lake(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, pd.DataFrame]]:
    tables = make_cn_tables()
    return write_lake(tmp_path_factory.mktemp("cn_lake"), tables), tables


@pytest.fixture(scope="module")
def us_v13(
    us_lake: tuple[Path, dict[str, pd.DataFrame]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    out = tmp_path_factory.mktemp("us_v13")
    man = build_century_tape_v13(us_lake[0], out, "US", NO_BRIDGE)
    return man, _load(Path(man["pt_path"])), pd.read_parquet(man["parquet_path"])


# --------------------------------------------------------------------------------------------
# Parity with the reference builder when every correction is off
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
def test_all_switches_off_is_bit_identical_to_reference(
    market: str,
    us_lake: tuple[Path, dict[str, pd.DataFrame]],
    cn_lake: tuple[Path, dict[str, pd.DataFrame]],
    tmp_path: Path,
) -> None:
    lake = us_lake[0] if market == "US" else cn_lake[0]
    ref = build_century_pre2000_panel_v10(lake, tmp_path / "ref", market)
    ref_cfg = CenturyTapeConfig.reference(cut_date="2006-01-01" if market == "CN" else None)
    new = build_century_tape_v13(lake, tmp_path / "new", market, ref_cfg)
    assert ref["sessions"] > 300
    assert sha256_file(Path(new["pt_path"])) == sha256_file(Path(ref["pt_path"]))
    assert sha256_file(Path(new["parquet_path"])) == sha256_file(Path(ref["parquet_path"]))
    keys = ("rows", "sessions", "unique_assets", "tiers", "min_date", "max_date")
    assert {k: new[k] for k in keys} == {k: ref[k] for k in keys}


def test_output_format_matches_reference(
    us_v13: tuple[dict[str, Any], dict[str, Any], Any],
) -> None:
    _, payload, _ = us_v13
    assert sorted(payload) == sorted(
        ["market", "cut_date", "feature_names", "regime_feature_names", "n_sessions", "sessions"]
    )
    assert payload["market"] == "US" and payload["cut_date"] == "2000-01-01"
    assert len(payload["feature_names"]) == 19 and len(payload["regime_feature_names"]) == 10
    assert payload["n_sessions"] == len(payload["sessions"])
    for s in payload["sessions"][::37]:
        n = len(s["assets"])
        assert sorted(s) == ["assets", "date", "day_int", "x", "y", "y_valid"]
        assert s["x"].shape == (n, 19) and s["x"].dtype == torch.float32
        assert s["y"].shape == (n,) and s["y"].dtype == torch.float32
        assert s["y_valid"].dtype == torch.bool
        assert torch.equal(s["y_valid"], torch.isfinite(s["y"]))
        assert bool(torch.isfinite(s["x"]).all()) and float(s["x"].abs().max()) <= 8.0
        assert s["day_int"] == (pd.Timestamp(s["date"]) - pd.Timestamp("1970-01-01")).days


# --------------------------------------------------------------------------------------------
# Correction 1: invalid returns become absent; the target never skips a session
# --------------------------------------------------------------------------------------------


def test_invalid_return_is_kept_as_absent_row(
    us_lake: tuple[Path, dict[str, pd.DataFrame]],
    us_v13: tuple[dict[str, Any], dict[str, Any], pd.DataFrame],
    tmp_path: Path,
) -> None:
    man, _, panel = us_v13
    ref = build_century_pre2000_panel_v10(us_lake[0], tmp_path / "ref", "US")
    ref_panel = pd.read_parquet(ref["parquet_path"])
    big = panel.loc[(panel["asset"] == "BIGR") & (panel["date"] == JUMP_DAY)]
    assert len(big) == 1 and np.isnan(big["ret_1d"].iloc[0])
    assert int(big["ret_absent_reason"].iloc[0]) & ABSENT_OVER_LIMIT
    assert ref_panel.loc[(ref_panel["asset"] == "BIGR") & (ref_panel["date"] == JUMP_DAY)].empty
    # The day before has no target instead of the return of a later session.
    prev_day = US_DATES[US_DATES.index(JUMP_DAY) - 1]
    before = panel.loc[(panel["asset"] == "BIGR") & (panel["date"] == prev_day)]
    assert np.isnan(before["target_next_ret_1d"].iloc[0])
    ref_before = ref_panel.loc[(ref_panel["asset"] == "BIGR") & (ref_panel["date"] == prev_day)]
    assert np.isfinite(ref_before["target_next_ret_1d"].iloc[0])  # the reference skipped a day
    # Every reference row is still there, plus the rows whose return is absent.
    keys = set(zip(panel["date"], panel["asset"], strict=True))
    assert set(zip(ref_panel["date"], ref_panel["asset"], strict=True)) <= keys
    assert man["stats"]["rows"]["return_absent"] == int(panel["ret_1d"].isna().sum())
    rows = man["stats"]["rows"]  # a flagged split is a reference row whose return is now absent
    assert len(panel) == len(ref_panel) + rows["return_absent"] - rows["return_absent_split_only"]


def test_usable_return_of_second_source_is_not_hidden_by_absent_row(
    us_v13: tuple[dict[str, Any], dict[str, Any], pd.DataFrame],
) -> None:
    _, _, panel = us_v13
    row = panel.loc[(panel["asset"] == "AAA") & (panel["date"] == US_DATES[90])]
    assert len(row) == 1 and row["asset_tier"].iloc[0] == TIER_TAPE
    assert np.isfinite(row["ret_1d"].iloc[0])


def _expected_targets(
    tables: dict[str, pd.DataFrame], calendar: list[str]
) -> dict[tuple[str, str], float]:
    """Next-session close-to-close return of every tape-only ticker, straight from the prices."""
    nxt = {d: calendar[i + 1] for i, d in enumerate(calendar[:-1])}
    out: dict[tuple[str, str], float] = {}
    tape = tables["tape"]
    for name, grp in tape.groupby("ticker"):
        if name == "AAA":
            continue
        close = dict(zip(grp["session_date"], grp["raw_rth_close"], strict=True))
        for d, c in close.items():
            if d in nxt and nxt[d] in close:
                out[(d, str(name))] = close[nxt[d]] / c - 1.0
    return out


def test_target_is_the_next_market_session_or_absent(
    us_lake: tuple[Path, dict[str, pd.DataFrame]],
    us_v13: tuple[dict[str, Any], dict[str, Any], pd.DataFrame],
) -> None:
    _, payload, panel = us_v13
    expected = _expected_targets(us_lake[1], US_DATES)
    checked = 0
    for s in payload["sessions"]:
        y = s["y"].numpy()
        for i, asset in enumerate(s["assets"]):
            if asset.startswith("CRSP_") or asset in ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF"):
                continue
            if np.isfinite(y[i]):
                want = expected[(s["date"], asset)]  # KeyError = a target that skipped a session
                assert y[i] == pytest.approx(want, rel=1e-5, abs=1e-6)
                checked += 1
    assert checked > 5000
    # The ticker that misses one session has no target on the eve (the reference used t+2).
    eve = US_DATES[US_DATES.index(GAP_DAY) - 1]
    row = panel.loc[(panel["asset"] == "GAPY") & (panel["date"] == eve)]
    assert np.isnan(row["target_next_ret_1d"].iloc[0])
    assert int(row["target_absent_reason"].iloc[0]) == TARGET_SKIPPED_SESSION
    assert panel.loc[(panel["asset"] == "GAPY") & (panel["date"] == GAP_DAY)].empty


def test_reference_target_skips_sessions_on_the_same_data(
    us_lake: tuple[Path, dict[str, pd.DataFrame]], tmp_path: Path
) -> None:
    """Documents the defect: on the eve of a missing session the reference uses a later return."""
    ref = build_century_pre2000_panel_v10(us_lake[0], tmp_path / "ref", "US")
    panel = pd.read_parquet(ref["parquet_path"])
    eve = US_DATES[US_DATES.index(GAP_DAY) - 1]
    after = US_DATES[US_DATES.index(GAP_DAY) + 1]
    tape = us_lake[1]["tape"]
    close = tape.loc[tape["ticker"] == "GAPY"].set_index("session_date")["raw_rth_close"]
    got = panel.loc[(panel["asset"] == "GAPY") & (panel["date"] == eve), "target_next_ret_1d"]
    assert got.iloc[0] == pytest.approx(close[after] / close[eve] - 1.0, rel=1e-9)


def test_cn_calendar_ignores_stray_date_and_long_holidays_keep_target(
    cn_lake: tuple[Path, dict[str, pd.DataFrame]], tmp_path: Path
) -> None:
    man = build_century_tape_v13(cn_lake[0], tmp_path / "cn", "CN", NO_BRIDGE)
    panel = pd.read_parquet(man["parquet_path"])
    assert "1999-06-19" in man["stats"]["calendar"]["thin_dates_sample"]
    friday = panel.loc[panel["date"] == "1999-06-18"]
    others = friday.loc[friday["asset"] != "000006.SZ"]
    assert len(others) == 19 and bool(np.isfinite(others["target_next_ret_1d"]).all())
    assert np.isnan(friday.loc[friday["asset"] == "000006.SZ", "target_next_ret_1d"].iloc[0])
    # A suspended stock has no target on the eve of the suspension and none while suspended.
    eve = CN_DATES[99]
    row = panel.loc[(panel["asset"] == "000002.SZ") & (panel["date"] == eve)]
    assert int(row["target_absent_reason"].iloc[0]) == TARGET_SKIPPED_SESSION
    cn = cn_lake[1]["cn"]
    close = cn.loc[cn["ticker"] == "000008.SZ"].set_index("session_date")["adj_close"]
    got = panel.loc[panel["asset"] == "000008.SZ"].set_index("date")["target_next_ret_1d"]
    for i in range(20, 120, 9):
        d, nxt = CN_DATES[i], CN_DATES[i + 1]
        assert got[d] == pytest.approx(close[nxt] / close[d] - 1.0, rel=1e-9)


def test_market_calendar_uses_only_earlier_dates() -> None:
    dates = pd.Series(
        [d for d in CN_DATES[:60] for _ in range(20)] + ["2099-01-01"], dtype="object"
    )
    cal, thin = market_calendar(dates, thin_fraction=0.5, window=21, min_obs=5)
    assert thin == ["2099-01-01"] and cal == CN_DATES[:60]
    more = pd.concat([dates, pd.Series(["2099-01-02"] * 500, dtype="object")], ignore_index=True)
    cal2, _ = market_calendar(more, thin_fraction=0.5, window=21, min_obs=5)
    assert cal2[:60] == cal


# --------------------------------------------------------------------------------------------
# Correction 2: split-like level shifts on the raw tape
# --------------------------------------------------------------------------------------------


def test_synthetic_three_for_two_split_is_marked_and_crash_is_not(
    us_lake: tuple[Path, dict[str, pd.DataFrame]],
    us_v13: tuple[dict[str, Any], dict[str, Any], pd.DataFrame],
) -> None:
    man, _, panel = us_v13
    tape = us_lake[1]["tape"]
    split = panel.loc[(panel["asset"] == "SPLT") & (panel["date"] == SPLIT_DAY)].iloc[0]
    assert split["split_ratio"] == "3:2" and np.isnan(split["ret_1d"])
    assert int(split["ret_absent_reason"]) & ABSENT_SPLIT
    eve = US_DATES[US_DATES.index(SPLIT_DAY) - 1]
    assert np.isnan(
        panel.loc[(panel["asset"] == "SPLT") & (panel["date"] == eve), "target_next_ret_1d"].iloc[0]
    )
    after = panel.loc[(panel["asset"] == "SPLT") & (panel["date"] == US_DATES[201])].iloc[0]
    assert np.isfinite(after["ret_1d"]) and abs(after["ret_1d"]) < 0.1  # nothing invented
    # A real collapse of the same size on twelve times the usual volume is left alone.
    c = tape.loc[tape["ticker"] == "CRSH"].set_index("session_date")["raw_rth_close"]
    real = c[CRASH_DAY] / c[US_DATES[209]] - 1.0
    assert -0.35 < real < -0.28
    crash = panel.loc[(panel["asset"] == "CRSH") & (panel["date"] == CRASH_DAY)].iloc[0]
    assert crash["split_ratio"] == "" and crash["ret_1d"] == pytest.approx(real, rel=1e-9)
    eve_c = panel.loc[(panel["asset"] == "CRSH") & (panel["date"] == US_DATES[209])].iloc[0]
    assert eve_c["target_next_ret_1d"] == pytest.approx(real, rel=1e-9)
    # A one-tick move of a penny stock that happens to equal 2/3 is not a split.
    penny = panel.loc[(panel["asset"] == "PENY") & (panel["date"] == PENNY_DAY)].iloc[0]
    assert penny["split_ratio"] == "" and penny["ret_1d"] == pytest.approx(0.25 / 0.375 - 1.0)
    src = man["stats"]["sources"][TIER_TAPE]
    assert src["split_events_by_ratio"].get("3:2") == 1
    assert src["split_events_flagged"] == sum(src["split_events_by_ratio"].values())
    assert SPLIT_DAY[:4] in src["split_events_by_year_ratio"]


def test_split_detection_off_keeps_the_false_return(
    us_lake: tuple[Path, dict[str, pd.DataFrame]], tmp_path: Path
) -> None:
    cfg = CenturyTapeConfig(detect_splits=False, bridge=False)
    man = build_century_tape_v13(us_lake[0], tmp_path / "o", "US", cfg)
    panel = pd.read_parquet(man["parquet_path"])
    assert "split_ratio" not in panel.columns
    row = panel.loc[(panel["asset"] == "SPLT") & (panel["date"] == SPLIT_DAY)].iloc[0]
    tape = us_lake[1]["tape"]
    c = tape.loc[tape["ticker"] == "SPLT"].set_index("session_date")["raw_rth_close"]
    raw = c[SPLIT_DAY] / c[US_DATES[199]] - 1.0
    assert (np.isnan(row["ret_1d"]) and abs(raw) >= 0.35) or row["ret_1d"] == pytest.approx(raw)


def test_split_rule_is_causal_and_needs_every_condition() -> None:
    rng = np.random.default_rng(5)
    dates = US_DATES[:120]
    base = _tape_ticker(rng, "X", dates, 60.0)
    _scale_from(base, 80, 2.0 / 3.0, 1.5)
    rule = SplitRule()
    flag, label, diag = detect_split_like_shifts(base, rule)
    assert flag.sum() == 1 and label[80] == "3:2" and diag["dv_multiple"][80] < 3.0
    # Changing anything after day 80 cannot change the verdict on day 80 or before.
    later = base.copy()
    for col in ("raw_rth_open", "raw_rth_high", "raw_rth_low", "raw_rth_close", "raw_rth_volume"):
        v = later[col].to_numpy(dtype=np.float64).copy()
        v[81:] = v[81:] * rng.uniform(0.2, 5.0, size=len(v) - 81)
        later[col] = v
    flag2, label2, _ = detect_split_like_shifts(later, rule)
    assert np.array_equal(flag[:81], flag2[:81]) and list(label[:81]) == list(label2[:81])
    # Each condition is necessary.
    loud = base.copy()
    v = loud["raw_rth_volume"].to_numpy(dtype=np.float64).copy()
    v[80] *= 10.0
    loud["raw_rth_volume"] = v
    assert not detect_split_like_shifts(loud, rule)[0][80]
    wild = base.copy()
    c = wild["raw_rth_close"].to_numpy(dtype=np.float64).copy()
    c[80] *= 0.85
    wild["raw_rth_close"] = c
    assert not detect_split_like_shifts(wild, rule)[0][80]
    thin = base.copy()
    thin["n_bars_1m_rth"] = np.int32(2)
    assert not detect_split_like_shifts(thin, rule)[0].any()
    cheap = base.copy()
    for col in ("raw_rth_open", "raw_rth_high", "raw_rth_low", "raw_rth_close"):
        cheap[col] = cheap[col] / 20.0
    assert not detect_split_like_shifts(cheap, rule)[0].any()
    off_ratio = base.copy()
    c = off_ratio["raw_rth_close"].to_numpy(dtype=np.float64).copy()
    c[79] *= 0.92  # the open of day 80 is now 8.7 % above 2/3 of the previous close
    off_ratio["raw_rth_close"] = c
    assert not detect_split_like_shifts(off_ratio, rule)[0][80]
    young = base.iloc[77:].reset_index(drop=True)  # fewer than 5 earlier rows: cannot be judged
    assert not detect_split_like_shifts(young, rule)[0].any()


# --------------------------------------------------------------------------------------------
# Corrections 3 and 4: flags exclude nothing; no cap on assets
# --------------------------------------------------------------------------------------------


def test_quality_flags_are_written_and_exclude_nothing(
    us_lake: tuple[Path, dict[str, pd.DataFrame]],
    us_v13: tuple[dict[str, Any], dict[str, Any], pd.DataFrame],
    tmp_path: Path,
) -> None:
    man, payload, panel = us_v13
    for col in ("q_raw_price_known", "q_prev_close_lt_1", "q_prev_close_lt_5", "q_n_bars_1m"):
        assert col in panel.columns
    penny = panel.loc[(panel["asset"] == "PENY") & (panel["date"] == PENNY_DAY)].iloc[0]
    assert bool(penny["q_prev_close_lt_1"]) and bool(penny["q_prev_close_lt_5"])
    assert int(penny["q_n_bars_1m"]) == 3
    crsp = panel.loc[panel["asset"].str.startswith("CRSP_")]
    assert not crsp["q_raw_price_known"].any() and (crsp["q_n_bars_1m"] == -1).all()
    assert man["stats"]["quality_flags"]["rows_excluded_by_flags"] == 0
    off = build_century_tape_v13(
        us_lake[0], tmp_path / "noflags", "US", CenturyTapeConfig(quality_flags=False, bridge=False)
    )
    assert sha256_file(Path(off["pt_path"])) == sha256_file(Path(man["pt_path"]))
    assert off["rows"] == man["rows"] and len(payload["sessions"]) == off["sessions"]


def test_no_cap_by_default_and_optional_cap_is_deterministic(
    us_lake: tuple[Path, dict[str, pd.DataFrame]],
    us_v13: tuple[dict[str, Any], dict[str, Any], pd.DataFrame],
    tmp_path: Path,
) -> None:
    man, payload, panel = us_v13
    per_date = panel.groupby("date").size()
    for s in payload["sessions"]:
        assert len(s["assets"]) == int(per_date[s["date"]])
    assert man["stats"]["sessions"]["rows_cut_by_cap"] == 0
    capped = build_century_tape_v13(
        us_lake[0],
        tmp_path / "cap",
        "US",
        CenturyTapeConfig(max_assets_per_session=20, bridge=False),
    )
    full = _by_date(payload)
    for s in _load(Path(capped["pt_path"]))["sessions"]:
        assert len(s["assets"]) <= 20
        ref = full[s["date"]]
        assert s["assets"] == ref["assets"][: len(s["assets"])]
        assert torch.equal(s["x"], ref["x"][: len(s["assets"])])
    assert capped["stats"]["sessions"]["rows_cut_by_cap"] > 0


# --------------------------------------------------------------------------------------------
# Causality and determinism
# --------------------------------------------------------------------------------------------


def _perturb_after(tables: dict[str, pd.DataFrame], t0: str, seed: int) -> dict[str, pd.DataFrame]:
    """Change every value dated after t0 (prices, volumes, returns, regime inputs) and drop rows."""
    rng = np.random.default_rng(seed)
    out: dict[str, pd.DataFrame] = {}
    for key, df in tables.items():
        df = df.copy()
        if key in ("ind49", "port25"):
            later = (df["date"] > t0).to_numpy()
            for col in [c for c in df.columns if c not in ("date", "era")]:
                v = df[col].to_numpy(dtype=np.float64).copy()
                v[later] = rng.normal(0.0, 0.03, size=int(later.sum()))
                df[col] = v
        elif key in ("us62", "cn", "tape"):
            later = (df["session_date"] > t0).to_numpy()
            num = [c for c in df.columns if c not in ("ticker", "session_date", "n_bars_1m_rth")]
            for col in num:
                v = df[col].to_numpy(dtype=np.float64).copy()
                v[later] = v[later] * rng.uniform(0.75, 1.3, size=int(later.sum()))
                df[col] = v
            drop = later & (rng.uniform(size=len(df)) < 0.05)
            df = df.loc[~drop].reset_index(drop=True)
        elif key == "gpr":
            later = (df["date"] > pd.Timestamp(t0)).to_numpy()
            v = df["GPRD"].to_numpy(dtype=np.float64).copy()
            v[later] = rng.normal(300, 50, size=int(later.sum()))
            df["GPRD"] = v
        elif key in ("shiller", "aaa", "baa"):
            # Monthly values are published the month after: month M is unknown before M+1.
            later = (df["date"].str.slice(0, 7) >= t0[:7]).to_numpy()
            col = "cape" if key == "shiller" else "value"
            v = df[col].to_numpy(dtype=np.float64).copy()
            v[later] = rng.normal(50, 5, size=int(later.sum()))
            df[col] = v
        else:
            later = (df["available_from_date"] > t0).to_numpy()
            for col in [c for c in df.columns if c not in ("year", "month", "available_from_date")]:
                v = df[col].to_numpy(dtype=np.float64).copy()
                v[later] = rng.normal(500, 50, size=int(later.sum()))
                df[col] = v
        out[key] = df
    return out


def _assert_same_up_to(a: dict[str, Any], b: dict[str, Any], t0: str) -> int:
    sa, sb = _by_date(a), _by_date(b)
    before = sorted(d for d in sa if d < t0)
    assert before == sorted(d for d in sb if d < t0) and len(before) > 50
    for d in before:
        assert sa[d]["assets"] == sb[d]["assets"]
        assert torch.equal(sa[d]["x"], sb[d]["x"])
        assert torch.equal(
            torch.nan_to_num(sa[d]["y"], nan=7.0), torch.nan_to_num(sb[d]["y"], nan=7.0)
        )
    if t0 in sa and t0 in sb:  # features of day t0 itself: its target is allowed to differ
        assert sa[t0]["assets"] == sb[t0]["assets"]
        assert torch.equal(sa[t0]["x"], sb[t0]["x"])
    return len(before)


@pytest.mark.parametrize("market", ["US", "CN"])
def test_no_feature_uses_data_after_the_close_of_its_day(market: str, tmp_path: Path) -> None:
    tables = make_us_tables() if market == "US" else make_cn_tables()
    dates = US_DATES if market == "US" else CN_DATES
    t0 = dates[len(dates) - 90]
    lake_a = write_lake(tmp_path / "a", tables)
    lake_b = write_lake(tmp_path / "b", _perturb_after(tables, t0, seed=99))
    bridge_a = make_modern(tmp_path / "ma", market, tables)
    bridge_b = make_modern(tmp_path / "mb", market, tables, seed=1234)  # every modern price differs
    cfg = CenturyTapeConfig()
    man_a = build_century_tape_v13(lake_a, tmp_path / "oa", market, cfg, bridge_inputs=bridge_a)
    man_b = build_century_tape_v13(lake_b, tmp_path / "ob", market, cfg, bridge_inputs=bridge_b)
    pa_, pb_ = _load(Path(man_a["pt_path"])), _load(Path(man_b["pt_path"]))
    assert _assert_same_up_to(pa_, pb_, t0) > 150
    assert sha256_file(Path(man_a["pt_path"])) != sha256_file(Path(man_b["pt_path"]))


def test_bridge_features_do_not_use_later_modern_prices(tmp_path: Path) -> None:
    tables = make_us_tables()
    lake = write_lake(tmp_path / "lake", tables)
    b1 = make_modern(tmp_path / "m1", "US", tables)
    t0 = b1.sessions[12]
    for name in b1.tickers:  # second universe: same prices up to t0, different afterwards
        src = b1.prepared_market_dir / name / "prices.parquet"
        df = pq.read_table(src).to_pandas()
        later = (df["session"].astype(str) > t0).to_numpy()
        for col in ("open", "high", "low", "close"):
            v = df[col].to_numpy(dtype=np.float64).copy()
            v[later] = v[later] * 1.37
            df[col] = v
        dst = tmp_path / "m2" / "prepared" / "US" / name / "prices.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dst)
    b2 = BridgeInputs(
        b1.tickers, b1.sessions, b1.first_modern_valid_date, tmp_path / "m2" / "prepared" / "US"
    )
    cfg = CenturyTapeConfig()
    p1 = _load(
        Path(build_century_tape_v13(lake, tmp_path / "o1", "US", cfg, bridge_inputs=b1)["pt_path"])
    )
    p2 = _load(
        Path(build_century_tape_v13(lake, tmp_path / "o2", "US", cfg, bridge_inputs=b2)["pt_path"])
    )
    _assert_same_up_to(p1, p2, t0)
    assert not torch.equal(_by_date(p1)[b1.sessions[13]]["x"], _by_date(p2)[b1.sessions[13]]["x"])


@pytest.mark.parametrize("market", ["US", "CN"])
def test_build_is_deterministic(market: str, tmp_path: Path) -> None:
    tables = make_us_tables() if market == "US" else make_cn_tables()
    lake = write_lake(tmp_path / "lake", tables)
    bridge = make_modern(tmp_path / "modern", market, tables)
    cfg = CenturyTapeConfig()
    one = build_century_tape_v13(lake, tmp_path / "one", market, cfg, bridge_inputs=bridge)
    two = build_century_tape_v13(lake, tmp_path / "two", market, cfg, bridge_inputs=bridge)
    for key in ("pt_path", "bridge_pt_path", "parquet_path"):
        assert sha256_file(Path(one[key])) == sha256_file(Path(two[key]))
    assert one["stats"] == two["stats"]


# --------------------------------------------------------------------------------------------
# Correction 5: bridge to the eve of the first valid modern session
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def us_bridge(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[
    dict[str, Any], dict[str, Any], pd.DataFrame, BridgeInputs, dict[str, pd.DataFrame], Path
]:
    root = tmp_path_factory.mktemp("us_bridge")
    tables = make_us_tables()
    lake = write_lake(root / "lake", tables)
    bridge = make_modern(root / "modern", "US", tables)
    man = build_century_tape_v13(
        lake, root / "out", "US", CenturyTapeConfig(), bridge_inputs=bridge
    )
    return (
        man,
        _load(Path(man["pt_path"])),
        pd.read_parquet(man["parquet_path"]),
        bridge,
        tables,
        root,
    )


def test_first_valid_modern_session_rule(us_bridge: tuple[Any, ...]) -> None:
    bridge = us_bridge[3]
    assert len(bridge.sessions) == 25 and bridge.sessions[0] == "2000-01-03"
    assert bridge.first_modern_valid_date > bridge.sessions[-1]
    assert bridge.tickers == tuple(sorted(bridge.tickers)) and "AAA" in bridge.tickers


def test_bridge_prolongs_the_tape_without_a_gap(us_bridge: tuple[Any, ...]) -> None:
    man, payload, panel, bridge, _, _ = us_bridge
    dates = [s["date"] for s in payload["sessions"]]
    assert dates == sorted(dates)
    assert payload["tape_end_exclusive"] == bridge.first_modern_valid_date
    assert payload["cut_date"] == "2000-01-01"
    assert [d for d in dates if d >= "2000-01-01"] == list(bridge.sessions)
    assert payload["n_bridge_sessions"] == 25 == man["stats"]["bridge"]["sessions_emitted"]
    assert payload["bridge_first_date"] == bridge.sessions[0]
    assert payload["bridge_last_date"] == bridge.sessions[-1]
    assert max(dates) < bridge.first_modern_valid_date < "2024-01-01"
    assert str(panel["date"].max()) == bridge.sessions[-1]
    assert US_DATES[-1] in dates  # the last tape session now has targets
    for s in payload["sessions"]:
        assert s["day_int"] < SEAL_EPOCH_DAY
        if s["date"] >= "2000-01-01":
            assert set(s["assets"]) <= set(bridge.tickers)  # modern names, unchanged
    only = _load(Path(man["bridge_pt_path"]))
    assert [s["date"] for s in only["sessions"]] == list(bridge.sessions)
    full = _by_date(payload)
    for s in only["sessions"]:
        assert s["assets"] == full[s["date"]]["assets"] and torch.equal(
            s["x"], full[s["date"]]["x"]
        )


def _modern_close(bridge: BridgeInputs, name: str) -> pd.Series:
    df = pq.read_table(bridge.prepared_market_dir / name / "prices.parquet").to_pandas()
    return pd.Series(df["close"].to_numpy(dtype=np.float64), index=df["session"].astype(str))


def test_last_bridge_target_is_the_first_valid_modern_session(us_bridge: tuple[Any, ...]) -> None:
    _, payload, _, bridge, _, _ = us_bridge
    last = _by_date(payload)[bridge.sessions[-1]]
    assert bool(last["y_valid"].all()) and len(last["assets"]) == len(bridge.tickers)
    for i, name in enumerate(last["assets"]):
        c = _modern_close(bridge, name)
        want = c[bridge.first_modern_valid_date] / c[bridge.sessions[-1]] - 1.0
        assert float(last["y"][i]) == pytest.approx(want, rel=1e-5, abs=1e-7)


def test_nothing_after_the_first_valid_modern_session_is_used(
    us_bridge: tuple[Any, ...], tmp_path: Path
) -> None:
    man, _, _, _, tables, root = us_bridge
    other = make_modern(tmp_path / "modern", "US", tables, after_valid_scale=9.0)
    again = build_century_tape_v13(
        root / "lake", tmp_path / "out", "US", CenturyTapeConfig(), bridge_inputs=other
    )
    assert sha256_file(Path(again["pt_path"])) == sha256_file(Path(man["pt_path"]))
    assert sha256_file(Path(again["parquet_path"])) == sha256_file(Path(man["parquet_path"]))


def test_splice_continues_windows_only_when_scales_match(us_bridge: tuple[Any, ...]) -> None:
    man, payload, panel, bridge, tables, _ = us_bridge
    first = bridge.sessions[0]
    status = panel.loc[panel["date"] == first].set_index("asset")["bridge_splice"].to_dict()
    assert status["AAA"] == "spliced" and status["T00"] == "spliced_raw_scale_verified"
    assert status["FFF"] == "not_spliced_implausible_return"
    assert status["T01"] == "not_spliced_raw_tape_vs_adjusted_scale"
    assert status["NEW00"] == "new_in_bridge"
    assert man["stats"]["bridge"]["splice_status"] == {
        "new_in_bridge": 12,
        "spliced": 5,
        "spliced_raw_scale_verified": 4,
        "not_spliced_implausible_return": 1,
        "not_spliced_raw_tape_vs_adjusted_scale": 1,
        "not_spliced_stale_raw_anchor": 1,
    }
    not_spliced = man["stats"]["bridge"]["not_spliced_tickers"]
    assert set(not_spliced) == {"FFF", "T01", "T05"}
    assert not_spliced["T05"] == "not_spliced_stale_raw_anchor"
    # Spliced: the first bridge return uses the last tape close and the 5-day window carries on.
    aaa = panel.loc[panel["asset"] == "AAA"].set_index("date")
    last_adj = float(tables["us62"].loc[tables["us62"]["ticker"] == "AAA", "adj_close"].iloc[-1])
    want = _modern_close(bridge, "AAA")[first] / last_adj - 1.0
    assert aaa.at[first, "ret_1d"] == pytest.approx(want, rel=1e-9)
    tail = aaa.loc[US_DATES[-4] : first, "ret_1d"]
    assert len(tail) == 5 and aaa.at[first, "mom_5d"] == pytest.approx(float(tail.sum()), rel=1e-9)
    assert np.isfinite(aaa.at[first, "mom_252d"])
    assert aaa.at[US_DATES[-1], "target_next_ret_1d"] == pytest.approx(want, rel=1e-9)
    raw = panel.loc[panel["asset"] == "T00"].set_index("date")
    assert np.isfinite(raw.at[first, "ret_1d"]) and np.isfinite(raw.at[first, "mom_252d"])
    # Not spliced: fresh series (no return on the first day, windows restart, no target before).
    for name in ("FFF", "T01"):
        row = panel.loc[panel["asset"] == name].set_index("date")
        assert np.isnan(row.at[first, "ret_1d"]) and np.isnan(row.at[first, "mom_5d"])
        assert np.isnan(row.at[bridge.sessions[3], "mom_252d"])
        assert np.isnan(row.at[US_DATES[-1], "target_next_ret_1d"])
        assert np.isfinite(row.at[bridge.sessions[1], "ret_1d"])
    assert not panel["asset"].str.contains("bridge").any()  # names are the modern tickers


def test_bridge_switch_off_leaves_the_tape_unchanged(
    us_bridge: tuple[Any, ...], tmp_path: Path
) -> None:
    man, payload, _, bridge, _, root = us_bridge
    off_cfg = CenturyTapeConfig(bridge=False)
    off = build_century_tape_v13(root / "lake", tmp_path / "off", "US", off_cfg)
    ignored = build_century_tape_v13(
        root / "lake", tmp_path / "ignored", "US", off_cfg, bridge_inputs=bridge
    )
    assert sha256_file(Path(off["pt_path"])) == sha256_file(Path(ignored["pt_path"]))
    assert sha256_file(Path(off["parquet_path"])) == sha256_file(Path(ignored["parquet_path"]))
    p_off = _load(Path(off["pt_path"]))
    assert "tape_end_exclusive" not in p_off and "bridge_pt_path" not in off
    assert max(s["date"] for s in p_off["sessions"]) < "2000-01-01"
    on, offs = _by_date(payload), _by_date(p_off)
    # Before the cut the bridge changes one thing only: the target of the last tape session.
    assert sorted(offs) == sorted(d for d in on if d < US_DATES[-1])
    for d, s in offs.items():
        assert s["assets"] == on[d]["assets"] and torch.equal(s["x"], on[d]["x"])
        assert torch.equal(torch.nan_to_num(s["y"], nan=7.0), torch.nan_to_num(on[d]["y"], nan=7.0))
    with pytest.raises(ValueError, match="bridge_inputs"):
        build_century_tape_v13(root / "lake", tmp_path / "err", "US", CenturyTapeConfig())


def test_bridge_cn(tmp_path: Path) -> None:
    tables = make_cn_tables()
    lake = write_lake(tmp_path / "lake", tables)
    bridge = make_modern(tmp_path / "modern", "CN", tables)
    man = build_century_tape_v13(
        lake, tmp_path / "out", "CN", CenturyTapeConfig(), bridge_inputs=bridge
    )
    payload = _load(Path(man["pt_path"]))
    assert payload["cut_date"] == "2000-01-01"
    assert payload["tape_end_exclusive"] == bridge.first_modern_valid_date
    assert payload["n_bridge_sessions"] == len(bridge.sessions) == 25
    st = man["stats"]["bridge"]["splice_status"]
    assert st == {"new_in_bridge": 12, "spliced": 9, "not_spliced_implausible_return": 1}
    cols = pd.read_parquet(man["parquet_path"]).columns
    assert "split_ratio" not in cols and "q_prev_close_lt_5" not in cols  # adjusted prices only
    assert "bridge_splice" in cols and "target_absent_reason" in cols


# --------------------------------------------------------------------------------------------
# Seal: nothing dated 2024 or later, nothing at or after the cut from the historical sources
# --------------------------------------------------------------------------------------------


def test_assert_sealed_fails_closed() -> None:
    assert_sealed(["1999-12-31"], "2000-01-01", "ok")
    assert_sealed(["2000-01-01"], "2000-01-01", "ok", inclusive=True)
    with pytest.raises(RuntimeError, match="seal violation"):
        assert_sealed(["2000-01-01"], "2000-01-01", "cut")
    with pytest.raises(RuntimeError, match="seal violation"):
        assert_sealed(["2024-01-01"], "2030-01-01", "seal")
    with pytest.raises(RuntimeError, match="seal violation"):
        assert_sealed(pd.Series(["2023-12-29", "2024-01"]), "2099-01-01", "seal", inclusive=True)


def test_rows_after_the_cut_or_the_seal_never_enter(tmp_path: Path) -> None:
    tables = make_us_tables()
    clean = build_century_tape_v13(
        write_lake(tmp_path / "clean", tables), tmp_path / "o1", "US", NO_BRIDGE
    )
    dirty = {k: v.copy() for k, v in tables.items()}
    late = ["2000-01-03", "2024-01-02", "2026-03-04"]
    tape_late = pd.concat(
        [tables["tape"].loc[tables["tape"]["ticker"] == "T03"].tail(3).assign(session_date=late)]
    )
    tape_late["raw_rth_close"] = [1.0e6, 2.0e6, 3.0e6]
    dirty["tape"] = pd.concat([tables["tape"], tape_late], ignore_index=True)
    us_late = pd.DataFrame(
        {"ticker": "BBB", "session_date": late, "adj_close": [9.0e5, 9.0e6, 9.0e7]}
    )
    dirty["us62"] = pd.concat([tables["us62"], us_late], ignore_index=True)
    ind_late = tables["ind49"].tail(3).assign(date=late)
    ind_late[[c for c in ind_late.columns if c.startswith("Ind")]] = 0.5
    dirty["ind49"] = pd.concat([tables["ind49"], ind_late], ignore_index=True)
    sealed = build_century_tape_v13(
        write_lake(tmp_path / "dirty", dirty), tmp_path / "o2", "US", NO_BRIDGE
    )
    assert sha256_file(Path(sealed["pt_path"])) == sha256_file(Path(clean["pt_path"]))
    assert sealed["max_date"] == US_DATES[-1]
    for counts in sealed["stats"]["sealed_regime_sources"].values():
        assert 0 < counts["rows_kept"] < counts["rows"]  # the sources do hold later rows
    assert not list((tmp_path / "o2").glob("_sealed_regime_*"))  # staging copies are removed


def test_bridge_inputs_fail_closed_on_2024(tmp_path: Path) -> None:
    tables = make_us_tables()
    bridge = make_modern(tmp_path / "modern", "US", tables)
    panel = tmp_path / "modern" / "panel" / "US"
    epochs = np.load(panel / "session_epochs.npy")
    epochs[-1] = SEAL_EPOCH_DAY
    np.save(panel / "session_epochs.npy", epochs)
    with pytest.raises(RuntimeError, match="seal"):
        load_bridge_inputs(panel, tmp_path / "modern" / "prepared", "US")
    bad = BridgeInputs(bridge.tickers, bridge.sessions, "2024-01-02", bridge.prepared_market_dir)
    with pytest.raises(RuntimeError):
        build_century_tape_v13(
            write_lake(tmp_path / "lake", tables),
            tmp_path / "o",
            "US",
            CenturyTapeConfig(),
            bridge_inputs=bad,
        )


# --------------------------------------------------------------------------------------------
# Real data (opt-in: MARS_TITAN_CENTURY_REAL_DATA=1); read-only on the lake
# --------------------------------------------------------------------------------------------

KNOWN_SPLITS: tuple[tuple[str, str, str], ...] = (
    ("MSFT", "1992-06-15", "3:2"),
    ("MSFT", "1994-05-23", "2:1"),
    ("CSCO", "1997-12-17", "3:2"),
    ("CSCO", "1998-09-16", "3:2"),
    ("CSCO", "1996-02-20", "2:1"),
    ("AIG", "1993-07-30", "3:2"),
    ("AIG", "1995-07-31", "3:2"),
    ("AIG", "1997-07-28", "3:2"),
    ("AIG", "1998-08-03", "3:2"),
    ("HD", "1992-07-02", "3:2"),
    ("HD", "1997-07-07", "3:2"),
    ("ORCL", "1996-04-17", "3:2"),
    ("ORCL", "1997-08-18", "3:2"),
    ("ORCL", "1999-03-01", "3:2"),
    ("PAYX", "1993-08-27", "3:2"),
    ("PAYX", "1995-05-26", "3:2"),
    ("PAYX", "1996-05-24", "3:2"),
    ("PAYX", "1997-05-30", "3:2"),
    ("YHOO", "1997-09-02", "3:2"),
    ("DELL", "1992-04-10", "3:2"),
    ("DELL", "1995-10-30", "2:1"),
    ("ORCL", "1993-11-09", "2:1"),
)
# Real splits the default rule leaves unflagged: mild ratios (4:3, 5:4) are off by design and a
# wrong high/low print on the split day breaks the "ordinary day" condition.
KNOWN_UNFLAGGED_SPLITS: tuple[tuple[str, str, str], ...] = (
    ("HD", "1993-04-14", "4:3"),
    ("AIG", "1999-08-02", "5:4"),
    ("HD", "1999-12-31", "3:2"),
    ("ORCL", "1995-02-23", "3:2"),
)
# Collapses on news (dates checked against public sources); the first two open exactly in the
# 3:2 band and are told apart by their volume.
KNOWN_CRASHES: tuple[tuple[str, str], ...] = (
    ("RAD", "1999-03-12"),
    ("SYBS", "1995-04-04"),
    ("ORCL", "1997-12-09"),
    ("MO", "1993-04-02"),
    ("OXHP", "1997-10-27"),
    ("MCK", "1999-04-28"),
    ("AAPL", "1993-07-16"),
    ("CD", "1998-04-16"),
    ("IFMX", "1997-04-01"),
    ("XRX", "1999-10-08"),
    ("CPQ", "1999-04-12"),
    ("IBM", "1999-10-21"),
    ("WMI", "1999-07-07"),
    ("MAT", "1999-10-04"),
)


def _real_tape(tickers: list[str]) -> pd.DataFrame:
    m92 = REAL_LAKE / "century_pre2000" / "US" / "intraday_1992_1999" / "1d_micro"
    cols = ["ticker", "session_date", "raw_rth_open", "raw_rth_high", "raw_rth_low"]
    cols += ["raw_rth_close", "raw_rth_volume", "n_bars_1m_rth"]
    parts = [
        pq.read_table(
            pf,
            columns=cols,
            filters=[("ticker", "in", tickers), ("session_date", "<", "2000-01-01")],
        ).to_pandas()
        for pf in sorted(m92.glob("*.parquet"))
    ]
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "session_date"])


@real_data
def test_real_known_splits_are_flagged_and_known_crashes_are_not() -> None:
    names = sorted({t for t, _, _ in KNOWN_SPLITS} | {t for t, _ in KNOWN_CRASHES})
    tape = _real_tape(names)  # every ticker of KNOWN_UNFLAGGED_SPLITS is among them
    flag, label, diag = detect_split_like_shifts(tape, SplitRule())
    got = {
        (t, d): (bool(f), str(lab), float(m))
        for t, d, f, lab, m in zip(
            tape["ticker"], tape["session_date"], flag, label, diag["dv_multiple"], strict=True
        )
    }
    for ticker, day, ratio in KNOWN_SPLITS:
        assert got[(ticker, day)][:2] == (True, ratio), (ticker, day, got[(ticker, day)])
    for ticker, day in KNOWN_CRASHES:
        is_flag, _, multiple = got[(ticker, day)]
        assert not is_flag and multiple > 3.0, (ticker, day, got[(ticker, day)])
    for ticker, day, _ in KNOWN_UNFLAGGED_SPLITS:  # documented limits of the rule
        assert not got[(ticker, day)][0], (ticker, day, got[(ticker, day)])


@real_data
def test_real_cn_whole_tape_all_off_is_bit_identical(tmp_path: Path) -> None:
    ref = build_century_pre2000_panel_v10(REAL_LAKE, tmp_path / "ref", "CN")
    new = build_century_tape_v13(REAL_LAKE, tmp_path / "new", "CN", CenturyTapeConfig.reference())
    assert ref["sessions"] == 3207 and ref["rows"] == 779002
    assert sha256_file(Path(new["pt_path"])) == sha256_file(Path(ref["pt_path"]))
    assert sha256_file(Path(new["parquet_path"])) == sha256_file(Path(ref["parquet_path"]))


def _real_us_sample_lake(dst: Path) -> Path:
    """Sample of the real US lake: all portfolios, ~150 adjusted equities, ~700 tape symbols."""
    cent = REAL_LAKE / "century_pre2000"
    links = [
        "century_pre2000/US/crsp_portfolios_1926/ind49_daily_1926.parquet",
        "century_pre2000/US/crsp_portfolios_1926/port25_5x5_daily_1926.parquet",
        "century_pre2000/US/century_macro_1871/shiller_ie_data_1871.parquet",
        "century_pre2000/US/century_macro_1871/fred_AAA.parquet",
        "century_pre2000/US/century_macro_1871/fred_BAA.parquet",
        "century_pre2000/US/century_news_1900/gpr_daily_1985.parquet",
        "hierarchical_news_sector/government_policy_emv/us_categorical_epu_1985.parquet",
        "hierarchical_news_sector/government_policy_emv/us_emv_45cat_1985.parquet",
        "hierarchical_news_sector/government_policy_emv/cn_mainland_epu_1949.parquet",
        "hierarchical_news_sector/government_policy_emv/global_epu_1997.parquet",
    ]
    for rel in links:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(REAL_LAKE / rel, dst / rel)
    p62 = cent / "US" / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet"
    t62 = pq.read_table(p62, filters=[("session_date", "<", "2000-01-01")])
    names62 = sorted(set(t62["ticker"].to_pylist()))
    keep62 = set(names62[::8]) | {"MSFT", "IBM", "KO", "AAPL"}
    out62 = (
        dst / "century_pre2000" / "US" / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet"
    )
    out62.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t62.filter(pc.is_in(t62["ticker"], pa.array(sorted(keep62)))), out62)
    m92 = cent / "US" / "intraday_1992_1999" / "1d_micro"
    out92 = dst / "century_pre2000" / "US" / "intraday_1992_1999" / "1d_micro"
    out92.mkdir(parents=True, exist_ok=True)
    known = {t for t, _, _ in KNOWN_SPLITS} | {t for t, _ in KNOWN_CRASHES}
    for pf in sorted(m92.glob("*.parquet")):
        tb = pq.read_table(pf, filters=[("session_date", "<", "2000-01-01")])
        names = sorted(set(tb["ticker"].to_pylist()))
        keep = set(names[::40]) | known | keep62
        pq.write_table(tb.filter(pc.is_in(tb["ticker"], pa.array(sorted(keep)))), out92 / pf.name)
    return dst


@real_data
def test_real_us_sample_all_off_is_bit_identical_and_v13_runs(tmp_path: Path) -> None:
    lake = _real_us_sample_lake(tmp_path / "lake")
    ref = build_century_pre2000_panel_v10(lake, tmp_path / "ref", "US")
    new = build_century_tape_v13(lake, tmp_path / "new", "US", CenturyTapeConfig.reference())
    assert ref["sessions"] > 19000 and ref["tiers"][TIER_TAPE] > 200000
    assert sha256_file(Path(new["pt_path"])) == sha256_file(Path(ref["pt_path"]))
    assert sha256_file(Path(new["parquet_path"])) == sha256_file(Path(ref["parquet_path"]))
    v13 = build_century_tape_v13(lake, tmp_path / "v13", "US", NO_BRIDGE)
    panel = pd.read_parquet(v13["parquet_path"], columns=["date", "asset", "ret_1d", "split_ratio"])
    hit = panel.loc[(panel["asset"] == "CSCO") & (panel["date"] == "1998-09-16")].iloc[0]
    assert hit["split_ratio"] == "3:2" and np.isnan(hit["ret_1d"])
    crash = panel.loc[(panel["asset"] == "RAD") & (panel["date"] == "1999-03-12")].iloc[0]
    assert crash["split_ratio"] == ""
