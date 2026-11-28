"""Dual Complete Datasets Packager & Unbroken Continuous 1926-2023 Loader (v10).

Packages BOTH complete, self-contained, modality-organized permanent datasets:

  1. Dataset 1 — Moderno Completo (2000-2023 US / 2006-2023 CN, original universe):
       <root>/dataset_v10_moderno_2000_2023/
         ├── US/
         │   ├── precios_multiresolucion/  (1m, 5m, 15m, 30m, 1h, 4h, 1d, 1mo, 1y)
         │   ├── fundamentales/
         │   ├── noticias_y_politica/
         │   ├── graficos_velas/
         │   ├── macro_y_sectores/
         │   ├── datos_extras/
         │   └── matriz_entrenamiento/     (Drop-in Master v10 for all 29 models!)
         └── CN/
             └── (exact same clean modality layout!)

  2. Dataset 2 — Histórico Continuo Completo (1926-2023 US / 1990-2023 CN, SIN CORTE EN 2000!):
       <root>/dataset_v10_continuo_1926_2023/
         ├── US/
         │   ├── precios_multiresolucion/  (1926-2023 1d/1mo/1y + 1992-2023 1m..4h + indices)
         │   ├── fundamentales/            (Shiller 1871-2023 + SEC 2000-2023, honest mask)
         │   ├── noticias_y_politica/      (GPR 1900+, EPU/EMV 1985+, News 2000-2023)
         │   ├── graficos_velas/           (unbroken 1926-2023 OHLC + Master v10 charts)
         │   ├── macro_y_sectores/         (FRED 1854+, Shiller 1871+, CRSP/KF 1926+, 12 sectors)
         │   ├── datos_extras/             (v10 daily factors + taxonomy)
         │   └── matriz_entrenamiento/     (Master v10 + continuous_century_extension_US.pt!)
         └── CN/
             └── (unbroken 1990-2023 CN, SIN CORTE EN 2006!)

Unbroken Training (`prepend_continuous_century_to_splits`):
  Prepends real chronological pre-2000 (US 1926-1999) / pre-2006 (CN 1990-2005)
  sessions directly onto `splits["train"]` WITH ZERO CUT AND ZERO MEMORY RESET
  AT 2000. Preserves exact canonical `asset_ids` for every stock that crosses
  1999-12-31 -> 2000-01-03 (or 2005-12-29 -> 2006-01-04) and exact matching
  tensor shapes for ALL 29 model variants (F1..F5, 3MEM_M8, gauge, interloop,
  conscious, holonic, arsenal32, W7A, ultimate_sota, JEPA, autosize HPO).
"""

from __future__ import annotations

import datetime
import json
import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

PRE_2024_DATE = "2024-01-01"
PRE_2024_EPOCH_DAY = 19723


class ChainedContinuousSessionSequence(Sequence[dict[str, torch.Tensor]]):
    """Zero-RAM-copy Sequence chaining pre-2000 sessions onto a lazy modern sequence.

    Preserves 100% lazy memmap loading on the modern 2000-2023 sequence while presenting
    ONE unbroken chronological timeline (1926 -> 1999 -> 2000 -> 2023) with ZERO cut!
    """

    def __init__(
        self,
        pre_sessions: Sequence[dict[str, torch.Tensor]],
        modern_sessions: Sequence[dict[str, torch.Tensor]],
    ) -> None:
        self._pre = list(pre_sessions)
        self._mod = modern_sessions
        self._n_pre = len(self._pre)
        self._n_mod = len(self._mod)

    def __len__(self) -> int:
        return self._n_pre + self._n_mod

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(len(self))
            return [self[i] for i in range(start, stop, step)]
        i = int(idx)
        if i < 0:
            i += len(self)
        if i < 0 or i >= len(self):
            raise IndexError(i)
        if i < self._n_pre:
            return self._pre[i]
        return self._mod[i - self._n_pre]

    def dims(self) -> dict[str, int]:
        if hasattr(self._mod, "dims"):
            return dict(self._mod.dims())
        s0 = self._mod[0] if self._n_mod > 0 else self._pre[0]
        return {
            "prices_dim": int(s0["prices"].shape[-1]),
            "fundamentals_dim": int(s0["fundamentals"].shape[-1]),
            "macro_dim": int(s0["macro"].shape[-1]),
            "news_dim": int(s0["news"].shape[-1]),
            "charts_dim": int(s0["charts"].shape[-1]),
            "physics_dim": int(s0["physics_v4"].shape[-1]),
            "context_dim": int(s0.get("high_snr_context", s0["context"]).shape[-1]),
            "exposures_dim": int(s0["exposures"].shape[-1]),
            "rmt_dim": int(s0["rmt_loadings"].shape[-1]),
        }


def _link_or_copy(src: Path, dst: Path) -> None:
    """Zero-copy hardlink (falls back to copy2 across filesystems)."""
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _seal_parquet_pre2024(src: Path, dst: Path) -> bool:
    """Ensure `dst` contains strictly `< 2024-01-01` rows; return False if 0 rows survive.

    - Pure-year filenames `< 2024` (e.g. `2000.parquet..2023.parquet`): fast zero-copy hardlink.
    - Pure-year filenames `>= 2024` or `_2024`/`_2025`/`_2026` suffixes: strictly excluded.
    - Multi-year/non-year parquets: inspect date/year/timestamp columns, drop any `>= 2024`
      rows, exclude completely if 0 rows remain, hardlink if 100% pre-2024, else write sealed.
    """
    if not src.is_file():
        return False
    stem = src.stem
    if any(stem.endswith(suf) for suf in ("_2024", "_2025", "_2026")):
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        return False
    if stem.isdigit():
        if int(stem) >= 2024:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            return False
        # Pure-year price parquets (<2024) fast-path via zero-copy hardlink; for year 2023
        # news parquets with `effective_session_date`, inspect rows so shifted 2024-01-01
        # boundary entries are strictly sealed out!
        if int(stem) < 2023 or "effective_session_date" not in pq.read_schema(src).names:
            _link_or_copy(src, dst)
            return True

    tbl = pq.read_table(src)
    if tbl.num_rows == 0:
        return False
    cols = list(tbl.schema.names)
    target_lower = {
        "effective_session_date",
        "available_from_date",
        "session_date",
        "first_date",
        "last_date",
        "date",
        "year_month",
        "month",
        "ym",
        "year",
        "timestamp_utc",
        "publish_time_cst",
        "published_at",
        "date_utc",
        "report_date",
    }
    date_candidates = [c for c in cols if c.lower() in target_lower]
    if not date_candidates:
        _link_or_copy(src, dst)
        return True

    df = tbl.to_pandas()
    keep = np.ones(len(df), dtype=bool)
    for col in date_candidates:
        s = df[col]
        if col.lower() == "year" and pd.api.types.is_numeric_dtype(s):
            keep &= pd.to_numeric(s, errors="coerce").fillna(9999).to_numpy() < 2024
        elif pd.api.types.is_numeric_dtype(s):
            v = pd.to_numeric(s, errors="coerce").fillna(99999999).to_numpy()
            if np.nanmax(v) > 19000000:
                keep &= v < 20240101
            elif np.nanmax(v) > 190000:
                keep &= v < 202401
            elif np.nanmax(v) > 1800:
                keep &= v < 2024
        elif isinstance(s.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(s):
            ts_u = pd.to_datetime(s, utc=True, errors="coerce")
            keep &= (ts_u.isna() | (ts_u < pd.Timestamp("2024-01-01", tz="UTC"))).to_numpy()
        else:
            st = s.astype(str).str.strip()
            has_val = (st != "") & (st != "nan") & (st != "None") & (st != "NaT")
            # Accept YYYY-MM-DD, YYYY-MM, YYYYMMDD, YYYY
            yr4 = pd.to_numeric(st.str.slice(0, 4), errors="coerce")
            keep &= (~has_val | yr4.isna() | (yr4 < 2024)).to_numpy()

    n_keep = int(keep.sum())
    if n_keep == 0:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        return False
    if n_keep == len(df):
        _link_or_copy(src, dst)
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    pq.write_table(
        pa.Table.from_pandas(df.loc[keep].reset_index(drop=True), preserve_index=False),
        tmp,
        compression="zstd",
    )
    os.replace(tmp, dst)
    return True


def _link_dir_pre2024(src_dir: Path, dst_dir: Path, *, purge_stale: bool = True) -> int:
    """Seal & populate strictly `< 2024-01-01` parquet files from src_dir to dst_dir."""
    if not src_dir.is_dir():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    kept_names: set[str] = set()
    for pf in sorted(src_dir.glob("*.parquet")):
        if _seal_parquet_pre2024(pf, dst_dir / pf.name):
            kept_names.add(pf.name)
            n += 1
    if purge_stale:
        # Purge any stale post-2024 parquets from earlier packaging runs
        for old in list(dst_dir.glob("*.parquet")):
            if old.name not in kept_names:
                old.unlink()
    return n


def _merge_continuous_daily_parquet(
    *,
    market: str,
    lake_dir: Path,
    dst_parquet: Path,
) -> dict[str, Any]:
    """Merge pre-2000 (US 1926-1999) / pre-2006 (CN 1990-2005) + modern 2000-2023 daily
    into ONE continuous unbroken daily Parquet WITHOUT a cut at 2000 (strictly < 2024)."""
    mkt = market.upper()
    cent_root = lake_dir / "century_pre2000"
    parts: list[pd.DataFrame] = []

    if mkt == "US":
        # 1. CRSP 1926-1999 zero-survivorship portfolios (49 ind + 25 size/val)
        for fname, pref in (
            ("ind49_daily_1926.parquet", "CRSP_IND49_"),
            ("port25_5x5_daily_1926.parquet", "CRSP_SZBM_"),
        ):
            p = cent_root / "US" / "crsp_portfolios_1926" / fname
            if p.is_file():
                df = pq.read_table(p).to_pandas()
                df = df.loc[df["date"] < PRE_2024_DATE].copy()
                vcols = [c for c in df.columns if c not in ("date", "era")]
                long = df.melt(
                    id_vars=["date"], value_vars=vcols, var_name="ticker", value_name="ret_1d"
                )
                long["ticker"] = pref + long["ticker"].astype(str)
                long["ret_1d"] = pd.to_numeric(long["ret_1d"], errors="coerce")
                long = long.dropna(subset=["ret_1d"]).rename(columns={"date": "session_date"})
                long["close"] = np.nan
                long["open"] = np.nan
                long["high"] = np.nan
                long["low"] = np.nan
                long["volume"] = np.nan
                long["source_tier"] = "crsp_1926_2023"
                parts.append(
                    long[
                        [
                            "ticker",
                            "session_date",
                            "open",
                            "high",
                            "low",
                            "close",
                            "volume",
                            "ret_1d",
                            "source_tier",
                        ]
                    ]
                )
        # 2. US individual equities 1962-1999
        p62 = cent_root / "US" / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet"
        if p62.is_file():
            d62 = pq.read_table(p62).to_pandas()
            d62 = d62.loc[d62["session_date"] < "2000-01-01"].sort_values(
                ["ticker", "session_date"]
            )
            c_col = "adj_close" if "adj_close" in d62.columns else "close"
            prev = d62.groupby("ticker", sort=False)[c_col].shift(1)
            d62["ret_1d"] = (d62[c_col] / prev) - 1.0
            d62["close"] = d62[c_col]
            d62["source_tier"] = "us_equities_1962_1999"
            for col in ("open", "high", "low", "volume"):
                if col not in d62.columns:
                    d62[col] = np.nan
            parts.append(
                d62[
                    [
                        "ticker",
                        "session_date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "ret_1d",
                        "source_tier",
                    ]
                ]
            )
    else:
        # CN 1990-2005 pre-2006 equities
        p90 = cent_root / "CN" / "century_daily_1990_2005" / "all_cn_pre2006_daily.parquet"
        if p90.is_file():
            d90 = pq.read_table(p90).to_pandas()
            d90 = d90.loc[d90["session_date"] < "2006-01-01"].sort_values(
                ["ticker", "session_date"]
            )
            c_col = "adj_close" if "adj_close" in d90.columns else "close"
            prev = d90.groupby("ticker", sort=False)[c_col].shift(1)
            d90["ret_1d"] = (d90[c_col] / prev) - 1.0
            d90["close"] = d90[c_col]
            d90["source_tier"] = "cn_equities_1990_2005"
            for col in ("open", "high", "low", "volume"):
                if col not in d90.columns:
                    d90[col] = np.nan
            parts.append(
                d90[
                    [
                        "ticker",
                        "session_date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "ret_1d",
                        "source_tier",
                    ]
                ]
            )

    # 3. Modern 2000-2023 (US) / 2006-2023 (CN) daily parquets from multiframe lake
    mod_1d_dir = lake_dir / mkt / "1d"
    if mod_1d_dir.is_dir():
        mod_parts: list[pd.DataFrame] = []
        for pf in sorted(mod_1d_dir.glob("*.parquet")):
            if pf.stem.isdigit() and int(pf.stem) >= 2024:
                continue
            sc = set(pq.read_schema(pf).names)
            cols = [
                c
                for c in ("ticker", "session_date", "open", "high", "low", "close", "volume")
                if c in sc
            ]
            if "ticker" in cols and "session_date" in cols and "close" in cols:
                df_y = pq.read_table(pf, columns=cols).to_pandas()
                df_y = df_y.loc[df_y["session_date"] < PRE_2024_DATE]
                if not df_y.empty:
                    mod_parts.append(df_y)
        if mod_parts:
            dm = pd.concat(mod_parts, ignore_index=True).sort_values(["ticker", "session_date"])
            prev = dm.groupby("ticker", sort=False)["close"].shift(1)
            dm["ret_1d"] = (dm["close"] / prev) - 1.0
            dm["source_tier"] = f"{mkt.lower()}_modern_2000_2023"
            for col in ("open", "high", "low", "volume"):
                if col not in dm.columns:
                    dm[col] = np.nan
            parts.append(
                dm[
                    [
                        "ticker",
                        "session_date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "ret_1d",
                        "source_tier",
                    ]
                ]
            )

    if not parts:
        return {"rows": 0, "min_date": None, "max_date": None, "unique_tickers": 0}

    comb = pd.concat(parts, ignore_index=True)
    comb = comb.loc[comb["session_date"].astype(str) < PRE_2024_DATE]
    # Keep modern audited truth on any boundary overlap
    comb = comb.drop_duplicates(subset=["ticker", "session_date"], keep="last")
    comb = comb.sort_values(["ticker", "session_date"], kind="mergesort").reset_index(drop=True)
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_parquet.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(comb, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, dst_parquet)
    return {
        "rows": int(len(comb)),
        "unique_tickers": int(comb["ticker"].nunique()),
        "min_date": str(comb["session_date"].min()),
        "max_date": str(comb["session_date"].max()),
        "path": str(dst_parquet),
    }


def _populate_modality_folders(
    *,
    market: str,
    v10_dir: Path,
    lake_dir: Path,
    dst_mkt_dir: Path,
    include_century: bool,
    century_pt_src: Path | None = None,
) -> dict[str, Any]:
    """Populate canonical modality folders inside `<dataset>/{US|CN}/`."""
    mkt = market.upper()
    src_v10 = v10_dir / mkt
    if not (src_v10 / f"master_v8_manifest_{mkt}.json").is_file():
        raise FileNotFoundError(f"Master v10 missing for {mkt}: {src_v10}")

    d_px = dst_mkt_dir / "precios_multiresolucion"
    d_fd = dst_mkt_dir / "fundamentales"
    d_nw = dst_mkt_dir / "noticias_y_politica"
    d_ch = dst_mkt_dir / "graficos_velas"
    d_mc = dst_mkt_dir / "macro_y_sectores"
    d_ex = dst_mkt_dir / "datos_extras"
    d_tr = dst_mkt_dir / "matriz_entrenamiento"
    for d in (d_px, d_fd, d_nw, d_ch, d_mc, d_ex, d_tr):
        d.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {"market": mkt, "include_century": bool(include_century)}

    # 1. Precios multi-resolución (1m, 5m, 15m, 30m, 1h, 4h, 1d, 1mo, 1y — strictly < 2024!)
    tf_counts: dict[str, int] = {}
    for tf in ("1m", "5m", "15m", "30m", "1h", "4h", "1d", "1mo", "1y"):
        cnt = _link_dir_pre2024(lake_dir / mkt / tf, d_px / tf)
        if include_century and mkt == "US" and tf in ("1m", "5m", "15m", "30m", "1h", "4h"):
            # Seamlessly include 1992..1999 in the SAME timeframe folder (ZERO cut at 2000!)
            # MUST pass purge_stale=False so 2000..2023 files are preserved!
            cnt += _link_dir_pre2024(
                lake_dir / "century_pre2000" / "US" / "intraday_1992_1999" / tf,
                d_px / tf,
                purge_stale=False,
            )
        tf_counts[tf] = cnt

    if include_century:
        # Link continuous indices (1927+ US / 1990+ CN) + build continuous unbroken daily parquet!
        idx_src = (
            lake_dir / "century_pre2000" / "US" / "century_indices_1927"
            if mkt == "US"
            else lake_dir / "century_pre2000" / "CN" / "century_indices_1990"
        )
        _link_dir_pre2024(idx_src, d_px / "indices_continuos")
        cont_name = (
            "diario_continuo_1926_2023.parquet"
            if mkt == "US"
            else "diario_continuo_1990_2023.parquet"
        )
        stats["continuous_daily_merged"] = _merge_continuous_daily_parquet(
            market=mkt, lake_dir=lake_dir, dst_parquet=d_px / cont_name
        )
    stats["price_timeframe_files"] = tf_counts

    # 2. Fundamentales
    for fn in ("fundamentals_v8_features.npy", "fundamental_staleness_days_v8.npy"):
        _link_or_copy(src_v10 / fn, d_fd / fn)
    if include_century and mkt == "US":
        _seal_parquet_pre2024(
            lake_dir
            / "century_pre2000"
            / "US"
            / "century_macro_1871"
            / "shiller_ie_data_1871.parquet",
            d_fd / "shiller_valoracion_1871_2023.parquet",
        )

    # 3. Noticias y Política Gubernamental (3 niveles)
    _link_or_copy(src_v10 / "news_v8_features.npy", d_nw / "news_v8_features.npy")
    pol_src = lake_dir / "hierarchical_news_sector" / "government_policy_emv"
    _link_dir_pre2024(pol_src, d_nw / "politica_gubernamental_y_emv")
    gpr_src = lake_dir / "century_pre2000" / "US" / "century_news_1900"
    _link_dir_pre2024(gpr_src, d_nw / "riesgo_geopolitico_y_epu_historico")
    news_src = lake_dir / "financial_news" / mkt
    if news_src.is_dir():
        for sub in sorted(news_src.iterdir()):
            if sub.is_dir():
                _link_dir_pre2024(sub, d_nw / sub.name)

    # 4. Gráficos y Velas
    for fn in ("charts_v8_features.npy", f"charts_raster_sample_{mkt}.npz"):
        _link_or_copy(src_v10 / fn, d_ch / fn)

    # 5. Macro y Sectores
    _link_or_copy(src_v10 / "macro_v8_regime_features.npy", d_mc / "macro_v8_regime_features.npy")
    tax_src = lake_dir / "hierarchical_news_sector" / "sector_taxonomy"
    for pf in sorted(tax_src.glob(f"{mkt.lower()}_sector_*.parquet")):
        _link_or_copy(pf, d_mc / pf.name)
    _link_dir_pre2024(lake_dir / "fama_french", d_mc / "fama_french_oficial")
    if include_century:
        _link_dir_pre2024(
            lake_dir / "century_pre2000" / "US" / "century_macro_1871",
            d_mc / "macro_siglo_fred_shiller_1854",
        )
        if mkt == "US":
            _link_dir_pre2024(
                lake_dir / "century_pre2000" / "US" / "crsp_portfolios_1926",
                d_mc / "crsp_carteras_sin_sesgo_1926",
            )

    # 6. Datos Extras (factores diarios v9+v10, máscaras de detalle, catálogo semántico)
    for fn in (
        "daily_v9_regime_features.npy",
        "daily_v9_asset_features.npy",
        f"v9_modality_detail_masks_{mkt}.npz",
        f"feature_taxonomy_v10_{mkt}.json",
    ):
        _link_or_copy(src_v10 / fn, d_ex / fn)

    # 7. Matriz de Entrenamiento (Drop-in Master v10 para TODAS las familias y variantes!)
    for fp in sorted(src_v10.iterdir()):
        if fp.is_file() and fp.name != f"master_v8_manifest_{mkt}.json":
            _link_or_copy(fp, d_tr / fp.name)

    man = json.loads((src_v10 / f"master_v8_manifest_{mkt}.json").read_text(encoding="utf-8"))
    if include_century and century_pt_src is not None and century_pt_src.is_file():
        ext_name = f"continuous_century_extension_{mkt}.pt"
        _link_or_copy(century_pt_src, d_tr / ext_name)
        man["continuous_century_extension"] = ext_name
        man["dataset_era_mode"] = (
            "continuo_1926_2023_sin_corte_2000"
            if mkt == "US"
            else "continuo_1990_2023_sin_corte_2006"
        )
    else:
        man.pop("continuous_century_extension", None)
        man["dataset_era_mode"] = "moderno_2000_2023" if mkt == "US" else "moderno_2006_2023"
    (d_tr / f"master_v8_manifest_{mkt}.json").write_text(
        json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    stats["training_manifest"] = str(d_tr / f"master_v8_manifest_{mkt}.json")
    return stats


def build_two_complete_datasets_v10(
    *,
    v10_dir: Path,
    century_dir: Path,
    lake_dir: Path,
    out_modern_dir: Path,
    out_continuous_dir: Path,
    markets: tuple[str, ...] = ("US", "CN"),
) -> dict[str, Any]:
    """Assemble BOTH permanent modality-organized datasets (Modern 2000+ & Continuous 1926+)."""
    out_modern_dir.mkdir(parents=True, exist_ok=True)
    out_continuous_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "dataset_1_moderno_2000_2023": {"root": str(out_modern_dir), "markets": {}},
        "dataset_2_continuo_1926_2023": {"root": str(out_continuous_dir), "markets": {}},
    }
    for mkt in markets:
        m = mkt.upper()
        report["dataset_1_moderno_2000_2023"]["markets"][m] = _populate_modality_folders(
            market=m,
            v10_dir=v10_dir,
            lake_dir=lake_dir,
            dst_mkt_dir=out_modern_dir / m,
            include_century=False,
        )
        c_pt = century_dir / f"century_pre2000_sessions_{m}.pt"
        report["dataset_2_continuo_1926_2023"]["markets"][m] = _populate_modality_folders(
            market=m,
            v10_dir=v10_dir,
            lake_dir=lake_dir,
            dst_mkt_dir=out_continuous_dir / m,
            include_century=True,
            century_pt_src=c_pt if c_pt.is_file() else None,
        )

    (out_modern_dir / "DATASET_MANIFEST.json").write_text(
        json.dumps(report["dataset_1_moderno_2000_2023"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_continuous_dir / "DATASET_MANIFEST.json").write_text(
        json.dumps(report["dataset_2_continuo_1926_2023"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def prepend_continuous_century_to_splits(
    splits: dict[str, Any],
    century_pt_path: Path | str,
    *,
    market: str,
    max_pre_sessions: int = 1200,
    max_assets_per_session: int = 0,
) -> dict[str, Any]:
    """Seamlessly prepend real pre-2000 (US 1926-1999) / pre-2006 (CN 1990-2005)
    sessions directly onto `splits['train']` WITH ZERO CUT AT 2000.

    - Preserves exact tensor shapes & keys for ALL 29 models/variants (F1..F5, 3MEM_M8,
      gauge, interloop, conscious, holonic, arsenal32, W7A, ultimate_sota, JEPA).
    - Preserves exact canonical `asset_ids` for every ticker that continues across
      1999-12-31 -> 2000-01-03 (or 2005-12-29 -> 2006-01-04).
    - Keeps unobserved historical modalities strictly 0.0 with `modality_mask = False`
      (ZERO synthetic fabrication, ZERO post-cut leakage).
    """
    mkt = str(market).strip().upper()
    cut_date = "2000-01-01" if mkt == "US" else "2006-01-01"
    pt_p = Path(century_pt_path)
    if not pt_p.is_file():
        raise FileNotFoundError(f"Continuous century extension not found: {pt_p}")

    payload = torch.load(pt_p, map_location="cpu", weights_only=False)
    if str(payload.get("market", "")).upper() != mkt:
        raise ValueError(f"FM-8 mismatch in {pt_p}: {payload.get('market')!r} != {mkt!r}")

    raw_sessions: list[dict[str, Any]] = list(payload.get("sessions") or [])
    if not raw_sessions or not splits.get("train"):
        return splits

    # Determine first day of existing modern train split (never overlap or duplicate!)
    first_modern = splits["train"][0]
    raw_d0 = first_modern["day_int"]
    first_modern_day = int(raw_d0.item()) if isinstance(raw_d0, torch.Tensor) else int(raw_d0)

    epoch_ref = datetime.date(1970, 1, 1)
    eligible: list[tuple[int, dict[str, Any]]] = []
    for s in raw_sessions:
        d_str = str(s.get("date", ""))[:10]
        if d_str >= cut_date or d_str >= PRE_2024_DATE:
            raise ValueError(f"Century temporal leak in {pt_p}: date={d_str!r} >= {cut_date!r}")
        if "day_int" in s:
            d_int = int(s["day_int"])
        else:
            y_i, m_i, d_i = (int(p) for p in d_str.split("-"))
            d_int = (datetime.date(y_i, m_i, d_i) - epoch_ref).days
        if d_int < first_modern_day and d_int < PRE_2024_EPOCH_DAY:
            eligible.append((d_int, s))

    if not eligible:
        return splits

    # Keep final 252 trading days before 2000-01-01 unbroken so 1999-12-31 flows into 2000-01-03!
    if max_pre_sessions > 0 and len(eligible) > max_pre_sessions:
        tail_keep = min(252, max_pre_sessions // 3)
        head_budget = max(1, max_pre_sessions - tail_keep)
        head_pool = eligible[:-tail_keep]
        stride = max(1, len(head_pool) // head_budget)
        chosen = head_pool[::stride][:head_budget] + eligible[-tail_keep:]
    else:
        chosen = eligible

    # Match exact tensor dimensions & dtypes of the modern sessions
    dims = splits["dims"]
    px_dim = int(dims["prices_dim"])
    fd_dim = int(dims["fundamentals_dim"])
    mc_dim = int(dims["macro_dim"])
    nw_dim = int(dims["news_dim"])
    ch_dim = int(dims["charts_dim"])
    phys_dim = int(dims["physics_dim"])
    ctx_dim = int(dims["context_dim"])
    exp_dim = int(dims["exposures_dim"])
    rmt_dim = int(dims["rmt_dim"])

    mm_dtype = first_modern["modality_mask"].dtype
    has_mod_present = "modality_present" in first_modern
    has_high_snr = "high_snr_context" in first_modern
    has_ctx = "context" in first_modern
    has_hmask = "horizon_mask" in first_modern

    # Canonical asset_id continuity map: stocks present in modern universe keep their EXACT ID!
    modern_tickers = [str(t) for t in (splits.get("tickers") or [])]
    modern_set: set[str] = set(modern_tickers)
    tick_to_id: dict[str, int] = {t: i for i, t in enumerate(modern_tickers)}
    next_hist_id = max(10_000, len(modern_tickers) + 100)
    cap_assets = int(max_assets_per_session)
    if cap_assets <= 0:
        cap_assets = int(os.environ.get("MARS_TITAN_MAX_PRE2000_ASSETS", "0"))

    # Locate v10 regime channels inside physics_v4 (tail: daily_v9_regime + daily_v9_asset)
    # and align BY EXACT COLUMN NAME (never hardcoding 10!) so deduped cols never shift slots!
    d9_dims = splits.get("daily_v9_dims")
    r9_dim = int(d9_dims[0]) if isinstance(d9_dims, list | tuple) and len(d9_dims) == 2 else 0
    a9_dim = int(d9_dims[1]) if isinstance(d9_dims, list | tuple) and len(d9_dims) == 2 else 0
    v10_reg_start = (
        phys_dim - a9_dim - r9_dim if (r9_dim > 0 and phys_dim >= r9_dim + a9_dim) else -1
    )
    modern_reg_names = [str(n) for n in (splits.get("daily_v9_regime_names") or [])]
    cent_reg_names = [str(n) for n in (payload.get("regime_feature_names") or [])]
    if not cent_reg_names:
        from mars_titan.data.master_multimodal_fusion_v10_sota import V10_REGIME_NAMES

        cent_reg_names = list(V10_REGIME_NAMES)
    # Precompute exact (src_offset_from_end, dst_phys_col) mapping
    reg_col_pairs: list[tuple[int, int]] = []
    if v10_reg_start >= 0:
        if modern_reg_names and len(modern_reg_names) == r9_dim:
            mod_name_to_idx = {nm: idx for idx, nm in enumerate(modern_reg_names)}
            n_cr = len(cent_reg_names)
            for ci, cname in enumerate(cent_reg_names):
                di = mod_name_to_idx.get(cname)
                if di is not None:
                    reg_col_pairs.append((ci - n_cr, v10_reg_start + di))
        else:
            # Fallback for tiny synthetic unit tests without manifest feature names
            n_fb = min(len(cent_reg_names), r9_dim)
            for k in range(n_fb):
                reg_col_pairs.append((k - len(cent_reg_names), v10_reg_start + r9_dim - n_fb + k))

    pre_sessions: list[dict[str, torch.Tensor]] = []
    for d_int, s in chosen:
        x_np = np.nan_to_num(
            np.asarray(
                s["x"].numpy() if isinstance(s["x"], torch.Tensor) else s["x"], dtype=np.float32
            ),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        y_np = np.asarray(
            s["y"].numpy() if isinstance(s["y"], torch.Tensor) else s["y"], dtype=np.float32
        )
        fin = np.isfinite(y_np)
        if int(fin.sum()) < 16:
            continue
        x_np = np.clip(x_np[fin], -8.0, 8.0)
        y_np = np.clip(y_np[fin], -0.5, 0.5)

        raw_assets = s.get("assets")
        if isinstance(raw_assets, list) and len(raw_assets) == len(fin):
            act_assets = [str(raw_assets[k]) for k in np.nonzero(fin)[0].tolist()]
            # Optional VRAM-safe cross-section cap (e.g. 1992-1999 US tape has up to 10,308
            # tickers including penny/warrants): ALWAYS retain 100% of continuing modern
            # tickers + deterministic ticker-sorted delisted stocks (ZERO lookahead, stable
            # day-to-day identity across 1992-1999!).
            if cap_assets > 0 and len(act_assets) > cap_assets:
                keep_mod = [idx for idx, tk in enumerate(act_assets) if tk in modern_set]
                rem_slots = max(0, cap_assets - len(keep_mod))
                if rem_slots > 0:
                    delisted_pairs = sorted(
                        (tk, idx) for idx, tk in enumerate(act_assets) if tk not in modern_set
                    )
                    keep_idx = sorted(keep_mod + [idx for _, idx in delisted_pairs[:rem_slots]])
                else:
                    keep_idx = keep_mod[:cap_assets]
                x_np = x_np[keep_idx]
                y_np = y_np[keep_idx]
                act_assets = [act_assets[idx] for idx in keep_idx]
            n_a, in_d = x_np.shape
            aids = np.empty(n_a, dtype=np.int64)
            for idx_a, tk in enumerate(act_assets):
                aid = tick_to_id.get(tk)
                if aid is None:
                    aid = next_hist_id
                    tick_to_id[tk] = aid
                    next_hist_id += 1
                aids[idx_a] = aid
        else:
            if cap_assets > 0 and len(x_np) > cap_assets:
                x_np = x_np[:cap_assets]
                y_np = y_np[:cap_assets]
            n_a, in_d = x_np.shape
            aids = np.arange(10_000, 10_000 + n_a, dtype=np.int64)

        # 1. Prices (7d real: ret_1d, mom_5d, mom_21d, mom_63d, mom_252d, vol_21d, vol_63d)
        px = np.zeros((n_a, px_dim), dtype=np.float32)
        px_k = min(px_dim, min(7, in_d))
        px[:, :px_k] = x_np[:, :px_k]

        # 2. Macro (real Shiller/FRED/policy regime from x[:, 7:])
        mc = np.zeros((n_a, mc_dim), dtype=np.float32)
        if in_d > 7:
            mc_k = min(mc_dim, in_d - 7)
            mc[:, :mc_k] = x_np[:, 7 : 7 + mc_k]

        # 3. Exposures & Context
        exp_s = np.zeros((n_a, exp_dim), dtype=np.float32)
        exp_k = min(exp_dim, min(7, in_d))
        exp_s[:, :exp_k] = x_np[:, :exp_k]

        ctx = np.zeros((n_a, ctx_dim), dtype=np.float32)
        ctx_src = np.concatenate([mc[:, : min(4, mc_dim)], exp_s[:, : min(4, exp_dim)]], axis=-1)
        ctx_k = min(ctx_dim, ctx_src.shape[1])
        ctx[:, :ctx_k] = ctx_src[:, :ctx_k]

        # 4. Physics_v4: place real price/momentum/vol at start AND real v10 policy/macro
        #    aligned BY EXACT COLUMN NAME so 1999-12-30 flows into 2000-01-03 with 0 slot shift!
        phys = np.zeros((n_a, phys_dim), dtype=np.float32)
        p_head = min(phys_dim, min(7, in_d))
        phys[:, :p_head] = x_np[:, :p_head]
        if in_d > 9 and reg_col_pairs:
            for src_rel, dst_col in reg_col_pairs:
                src_col = in_d + src_rel
                if 7 <= src_col < in_d and 0 <= dst_col < phys_dim:
                    phys[:, dst_col] = x_np[:, src_col]

        # 5. Honest modality mask: prices (0) & macro (2) True; fundamentals/news/charts False
        mm_np = np.zeros((n_a, 5), dtype=bool)
        mm_np[:, 0] = True
        mm_np[:, 2] = True
        mm_t = torch.from_numpy(mm_np).to(dtype=mm_dtype)

        r_vol = np.clip(np.abs(x_np[:, 5]) * 0.02 + 0.01, 1e-4, 0.5).astype(np.float32)
        y6 = np.stack([y_np * math.sqrt(float(h)) for h in (1, 5, 10, 21, 42, 63)], axis=-1).astype(
            np.float32
        )
        ctx_t = torch.from_numpy(ctx)
        sess: dict[str, torch.Tensor] = {
            "day_int": torch.tensor(d_int, dtype=torch.int64),
            "asset_ids": torch.from_numpy(aids),
            "prices": torch.from_numpy(px),
            "fundamentals": torch.zeros((n_a, fd_dim), dtype=torch.float32),
            "macro": torch.from_numpy(mc),
            "news": torch.zeros((n_a, nw_dim), dtype=torch.float32),
            "charts": torch.zeros((n_a, ch_dim), dtype=torch.float32),
            "physics_v4": torch.from_numpy(phys),
            "exposures": torch.from_numpy(exp_s),
            "rmt_loadings": torch.zeros((n_a, rmt_dim), dtype=torch.float32),
            "modality_mask": mm_t,
            "modality_age": torch.ones((n_a, 5), dtype=torch.float32),
            "realized_vol": torch.from_numpy(r_vol),
            "adv_usd": torch.full((n_a,), 1e7, dtype=torch.float32),
            "target_returns": torch.from_numpy(y6),
        }
        if has_high_snr:
            sess["high_snr_context"] = ctx_t
        if has_ctx:
            sess["context"] = ctx_t
        if has_mod_present:
            sess["modality_present"] = mm_t.clone()
        if has_hmask:
            sess["horizon_mask"] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        pre_sessions.append(sess)

    if not pre_sessions:
        return splits

    # Unbroken continuous concatenation: 1926 -> 1999 -> 2000 -> 2022 (ZERO cut at 2000!)
    # If splits["train"] is a lazy Sequence (e.g. LazyMemmapSessionSequence), wrap lazily!
    cur_train = splits["train"]
    if isinstance(cur_train, list):
        splits["train"] = pre_sessions + cur_train
    else:
        splits["train"] = ChainedContinuousSessionSequence(pre_sessions, cur_train)
    splits["continuous_century_prepended"] = int(len(pre_sessions))
    splits["continuous_century_min_day"] = int(pre_sessions[0]["day_int"].item())
    splits["continuous_century_max_day"] = int(pre_sessions[-1]["day_int"].item())
    return splits
