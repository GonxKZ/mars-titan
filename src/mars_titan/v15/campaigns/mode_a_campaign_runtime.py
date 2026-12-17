"""MARS-TITAN V15 — Clean Decoupled Mode-A Campaign Runtime (`33` Shared Symbols)."""

from __future__ import annotations

import contextlib
import datetime
import gc
import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from mars_titan.v15.campaigns.registry import REPO_ROOT, load_v15_module

DEFAULT_OUT_DIR: Path = REPO_ROOT / "artifacts" / "wave3_5family_breakthrough_run"


def _ensure_sys_paths() -> None:
    """No-op in canonical package layout (all modules live under `mars_titan.*`)."""
    return None


PRE_2024_EPOCH_DAY: int = 19723  # 2024-01-01T00:00:00Z strictly sealed (Mode B)


EPOCH_ORIGIN = datetime.date(1970, 1, 1)


_COHERENT_DIST_MOD: Any | None = None


def _import_coherent_dist() -> Any:
    global _COHERENT_DIST_MOD
    if _COHERENT_DIST_MOD is None:
        _COHERENT_DIST_MOD = load_v15_module("coherent_dist_and_astra_bugfixes")
    return _COHERENT_DIST_MOD


TAPE_OO_1_NON_EXEC_OPEN_MASK: int = 1 | 4 | 16 | 32 | 32768  # 32821


CANONICAL_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")

MARKET_DEFAULT_FM8: dict[str, int] = {
    "US": 17,
    "CN": 35,
    "CRYPTO": 52,
}

MARKET_UNIVERSE_CAP: dict[str, int] = {
    "US": 15300,
    "CN": 5318,
    "CRYPTO": 431,
}

MARKET_STORAGE_RELPATH: dict[str, str] = {
    "US": "dataset_v14_complete/panels/US",
    "CN": "dataset_v14_complete/panels/CN",
    "CRYPTO": "dataset_v14_complete/store/CRYPTO/modern",
}


UNCLONED_DGX_STORE_RELPATHS: tuple[str, ...] = (
    "dataset_v14_complete/store/US",
    "dataset_v14_complete/store/CN",
    "dataset_v14_complete/blocks/US",
    "dataset_v14_complete/blocks/CN",
    "dataset_v14_complete/external_v14",
    "dataset_v14_complete/external_v13",
)


def atomic_torch_save_with_sha256(payload: dict[str, Any], path: Path) -> str:
    """Atomically write a PyTorch checkpoint and sibling `.sha256` digest file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        digest = _sha256_file(tmp_path)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    sha_path = path.with_suffix(path.suffix + ".sha256")
    fd_s, tmp_s = tempfile.mkstemp(prefix=sha_path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd_s)
    tmp_sha = Path(tmp_s)
    try:
        tmp_sha.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
        tmp_sha.replace(sha_path)
    except Exception:
        if tmp_sha.exists():
            tmp_sha.unlink(missing_ok=True)
        raise
    return digest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class LocalCorpusAudit:
    sealed_root: str
    allowlisted_files: int
    quarantined_files: int
    markets_available: dict[str, dict[str, Any]]
    century_available: dict[str, dict[str, Any]]
    uncloned_dgx_stores: dict[str, int]  # relpath -> EraTag.ERA_ABSENT (-1)


class ModeASealedCorpusLoader:
    """Strictly Mode-A (`< 2024-01-01`) local corpus loader with pre-open allowlist checks.

    Never opens any file without `ModeAAllowlist.assert_authorized(path)`.
    Never synthesizes missing DGX stores — marks them `EraTag.ERA_ABSENT (-1)`.
    """

    def __init__(self, *, verify_sha256: bool = False) -> None:
        from mars_titan.v15.contracts.mode_a_allowlist import ModeAAllowlist
        from mars_titan.v15.contracts.paths import resolve_sealed_dataset_root
        from mars_titan.v15.contracts.types import EraTag

        self.EraTag = EraTag
        self.verify_sha256 = bool(verify_sha256)
        self.sealed_root = resolve_sealed_dataset_root()
        self.allowlist = ModeAAllowlist.from_manifests(self.sealed_root)

    def _auth_file(self, relpath: str) -> Path:
        full = self.sealed_root / relpath
        return self.allowlist.assert_authorized(
            full,
            allow_quarantined=False,
            verify_sha256=self.verify_sha256,
        )

    def _load_npy(self, relpath: str, *, mmap_mode: str | None = "r") -> np.ndarray:
        p = self._auth_file(relpath)
        return np.load(p, mmap_mode=mmap_mode, allow_pickle=False)

    def _load_json(self, relpath: str) -> Any:
        p = self._auth_file(relpath)
        return json.loads(p.read_text(encoding="utf-8"))

    def audit_local_corpus(self) -> LocalCorpusAudit:
        """Inspect local Mode-A manifests/metadata without loading heavy arrays into RAM."""
        markets_info: dict[str, dict[str, Any]] = {}
        for mkt in ("US", "CN"):
            base = f"dataset_v14_complete/panels/{mkt}"
            meta_rel = f"{base}/meta.json"
            epochs_rel = f"{base}/session_epochs.npy"
            epochs = np.asarray(self._load_npy(epochs_rel, mmap_mode="r"), dtype=np.int64)
            max_day = int(epochs.max()) if epochs.size else -1
            if max_day >= PRE_2024_EPOCH_DAY:
                raise RuntimeError(
                    f"MODE_A_SEAL_VIOLATION: {mkt} panel max_day={max_day} >= {PRE_2024_EPOCH_DAY}"
                )
            meta = self._load_json(meta_rel)
            pit_present = mkt == "CN" and (
                (self.sealed_root / f"{base}/pit_earnings_yield_ep.npy").is_file()
            )
            markets_info[mkt] = {
                "source": base,
                "n_sessions": int(epochs.shape[0]),
                "first_day": int(epochs.min()) if epochs.size else -1,
                "last_day": max_day,
                "n_assets_total": int(meta.get("n_assets", meta.get("n_tickers", 0))),
                "era_tags": {
                    "prices": int(self.EraTag.FRESH),
                    "fundamentals": int(
                        self.EraTag.FRESH if pit_present else self.EraTag.ERA_ABSENT
                    ),
                    "macro": int(self.EraTag.FRESH),
                    "news": int(self.EraTag.ERA_ABSENT),
                    "charts": int(self.EraTag.ERA_ABSENT),
                },
            }

        crypto_man_rel = "dataset_v14_complete/store/CRYPTO/modern/manifest.json"
        crypto_man = self._load_json(crypto_man_rel)
        c_last = int(crypto_man.get("last_day", -1))
        if c_last >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(
                f"MODE_A_SEAL_VIOLATION: CRYPTO store last_day={c_last} >= {PRE_2024_EPOCH_DAY}"
            )
        markets_info["CRYPTO"] = {
            "source": "dataset_v14_complete/store/CRYPTO/modern",
            "n_sessions": int(crypto_man.get("n_sessions", 0)),
            "n_rows": int(crypto_man.get("n_rows", 0)),
            "first_day": int(crypto_man.get("first_day", -1)),
            "last_day": c_last,
            "era_tags": {
                "prices": int(self.EraTag.FRESH),
                "fundamentals": int(self.EraTag.ERA_ABSENT),
                "macro": int(self.EraTag.FRESH),
                "news": int(self.EraTag.ERA_ABSENT),
                "charts": int(self.EraTag.FRESH),
            },
        }

        century_info: dict[str, dict[str, Any]] = {}
        for mkt in ("US", "CN"):
            man_rel = f"century_purified/{mkt}/manifest.json"
            man = self._load_json(man_rel)
            last_d = int(man.get("last_day", -1))
            if last_d >= PRE_2024_EPOCH_DAY:
                raise RuntimeError(
                    f"MODE_A_SEAL_VIOLATION: century_purified/{mkt} "
                    f"last_day={last_d} >= {PRE_2024_EPOCH_DAY}"
                )
            century_info[mkt] = {
                "source": f"century_purified/{mkt}",
                "n_sessions": int(man.get("n_sessions", 0)),
                "n_rows": int(man.get("n_rows", 0)),
                "first_day": int(man.get("first_day", -1)),
                "last_day": last_d,
                "n_chunks": len(man.get("chunks", ())),
            }

        uncloned: dict[str, int] = {}
        for rel in UNCLONED_DGX_STORE_RELPATHS:
            exists = (self.sealed_root / rel).exists()
            uncloned[rel] = int(self.EraTag.FRESH if exists else self.EraTag.ERA_ABSENT)

        return LocalCorpusAudit(
            sealed_root=str(self.sealed_root),
            allowlisted_files=len(self.allowlist.allowed_relpaths),
            quarantined_files=len(self.allowlist.quarantined_relpaths),
            markets_available=markets_info,
            century_available=century_info,
            uncloned_dgx_stores=uncloned,
        )

    def load_market_sessions(
        self,
        market: str,
        *,
        max_assets: int = 128,
        min_day: int | None = None,
        max_day: int | None = None,
        max_sessions: int = 0,
        include_century: bool = False,
        use_physics_v4_causal_8d: bool = False,
        include_ssl_vol_liq_targets: bool = False,
        include_real_price_tape: bool = False,
        dedup_campaign_features: bool = False,
    ) -> list[dict[str, Any]]:
        """Load strictly causal Mode-A session dicts for `US`, `CN`, or `CRYPTO`."""
        mkt = str(market).strip().upper()
        if mkt not in CANONICAL_MARKETS:
            raise ValueError(f"Unsupported market {market!r}; expected one of {CANONICAL_MARKETS}")
        eff_max_day = (
            PRE_2024_EPOCH_DAY - 1 if max_day is None else min(int(max_day), PRE_2024_EPOCH_DAY - 1)
        )
        sessions: list[dict[str, Any]] = []
        if include_century and mkt in ("US", "CN"):
            sessions.extend(
                self._load_session_store(
                    f"century_purified/{mkt}",
                    market=mkt,
                    max_assets=max_assets,
                    min_day=min_day,
                    max_day=eff_max_day,
                    max_sessions=max_sessions // 2 if max_sessions > 0 else 0,
                    include_real_price_tape=include_real_price_tape,
                    dedup_campaign_features=dedup_campaign_features,
                )
            )
        if mkt in ("US", "CN"):
            sessions.extend(
                self._load_flat_panel_market(
                    mkt,
                    max_assets=max_assets,
                    min_day=min_day,
                    max_day=eff_max_day,
                    max_sessions=max_sessions,
                    use_physics_v4_causal_8d=use_physics_v4_causal_8d,
                    include_ssl_vol_liq_targets=include_ssl_vol_liq_targets,
                    include_real_price_tape=include_real_price_tape,
                    dedup_campaign_features=dedup_campaign_features,
                )
            )
        else:
            sessions.extend(
                self._load_session_store(
                    "dataset_v14_complete/store/CRYPTO/modern",
                    market="CRYPTO",
                    max_assets=max_assets,
                    min_day=min_day,
                    max_day=eff_max_day,
                    max_sessions=max_sessions,
                    include_real_price_tape=include_real_price_tape,
                    dedup_campaign_features=dedup_campaign_features,
                )
            )

        sessions.sort(key=lambda s: int(s["day_int"]))
        for s in sessions:
            if int(s["day_int"]) >= PRE_2024_EPOCH_DAY:
                raise RuntimeError(
                    f"MODE_A_SEAL_VIOLATION: loaded day_int={s['day_int']} >= {PRE_2024_EPOCH_DAY}"
                )
        return sessions

    def _load_flat_panel_market(
        self,
        market: str,
        *,
        max_assets: int,
        min_day: int | None,
        max_day: int,
        max_sessions: int,
        use_physics_v4_causal_8d: bool = False,
        include_ssl_vol_liq_targets: bool = False,
        include_real_price_tape: bool = False,
        dedup_campaign_features: bool = False,
    ) -> list[dict[str, Any]]:
        """Build strictly causal session dicts from `panels/{US,CN}` (memmap, zero lookahead)."""
        from mars_titan.v15.contracts.types import MarketId

        base = f"dataset_v14_complete/panels/{market}"
        epochs = np.asarray(
            self._load_npy(f"{base}/session_epochs.npy", mmap_mode="r"), dtype=np.int64
        )
        if epochs.size == 0:
            raise RuntimeError(f"Empty session_epochs.npy in {base}")
        if int(epochs.max()) >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(f"MODE_A_SEAL_VIOLATION in {base}: max_day={int(epochs.max())}")

        open_adj = self._load_npy(f"{base}/open_adj.npy", mmap_mode="r")
        high_adj = self._load_npy(f"{base}/high_adj.npy", mmap_mode="r")
        low_adj = self._load_npy(f"{base}/low_adj.npy", mmap_mode="r")
        close_adj = self._load_npy(f"{base}/close_adj.npy", mmap_mode="r")
        vol_adj = self._load_npy(f"{base}/vol_adj.npy", mmap_mode="r")
        adv_usd = self._load_npy(f"{base}/adv_usd.npy", mmap_mode="r")
        rvol = self._load_npy(f"{base}/realized_vol.npy", mmap_mode="r")
        d2_reg = self._load_npy(f"{base}/d2_regime_18.npy", mmap_mode="r")
        active = self._load_npy(f"{base}/active_mask.npy", mmap_mode="r")
        investable = self._load_npy(f"{base}/is_investable_liq.npy", mmap_mode="r")
        target_y = self._load_npy(f"{base}/target_y.npy", mmap_mode="r")
        target_valid = self._load_npy(f"{base}/target_valid_mask.npy", mmap_mode="r")
        qflags_rel = f"{base}/quality_flags_u16.npy"
        qflags = (
            self._load_npy(qflags_rel, mmap_mode="r")
            if include_real_price_tape and (self.sealed_root / qflags_rel).is_file()
            else None
        )

        cn_pit_names = (
            "pit_earnings_yield_ep",
            "pit_book_to_market_bp",
            "pit_cashflow_yield_cfp",
            "pit_sales_to_price_sp",
            "pit_roe",
        )
        pit_arrays: list[np.ndarray] = []
        has_pit = market == "CN"
        if has_pit:
            for nm in cn_pit_names:
                pit_arrays.append(self._load_npy(f"{base}/{nm}.npy", mmap_mode="r"))

        from mars_titan.v15.contracts.types import InstrumentType

        t_total, n_total = int(close_adj.shape[0]), int(close_adj.shape[1])
        fm8_code = (
            int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
            if market == "US"
            else int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN)
        )

        valid_t: list[int] = []
        for t in range(25, t_total - 1):
            d_t = int(epochs[t])
            if d_t > max_day:
                continue
            if min_day is not None and d_t < int(min_day):
                continue
            valid_t.append(t)
        if max_sessions > 0 and len(valid_t) > max_sessions:
            valid_t = valid_t[-max_sessions:]

        sessions: list[dict[str, Any]] = []
        cached_month = -1
        month_cols = np.arange(min(max_assets, n_total), dtype=np.int64)
        seen_panel_cols: set[int] = set()
        eff_use_phys_v4 = bool(use_physics_v4_causal_8d or dedup_campaign_features)
        cd_mod = _import_coherent_dist() if eff_use_phys_v4 else None
        feature_valid_asof_hist: np.ndarray | None = None
        if eff_use_phys_v4:
            # Strictly as-of causal feature validity (NEVER reads target_valid_mask or t' > t!)
            feature_valid_asof_hist = (
                np.asarray(active, dtype=bool)
                & np.isfinite(close_adj)
                & (np.asarray(close_adj, dtype=np.float64) > 0.0)
            )

        for t in valid_t:
            d_t = int(epochs[t])
            dt_obj = EPOCH_ORIGIN + datetime.timedelta(days=d_t)
            ym = dt_obj.year * 100 + dt_obj.month
            # Monthly causal PIT top-N selection strictly using <= t observables (zero lookahead!)
            if ym != cached_month:
                act_t = np.asarray(active[t], dtype=bool) & np.asarray(investable[t], dtype=bool)
                adv_t_raw = np.nan_to_num(
                    np.asarray(adv_usd[t], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
                )
                score_liq = np.where(act_t, adv_t_raw, -1.0)
                k = min(int(max_assets), int(np.sum(act_t)))
                if k < 8:
                    k = min(int(max_assets), n_total)
                    idx_sel = np.argsort(-adv_t_raw)[:k]
                else:
                    idx_sel = np.argsort(-score_liq)[:k]
                month_cols = np.sort(idx_sel.astype(np.int64))
                cached_month = ym

            cols = month_cols
            n_a = int(cols.shape[0])
            c_t = np.asarray(close_adj[t, cols], dtype=np.float64)
            c_1 = np.asarray(close_adj[t - 1, cols], dtype=np.float64)
            c_5 = np.asarray(close_adj[t - 5, cols], dtype=np.float64)
            c_20 = np.asarray(close_adj[t - 20, cols], dtype=np.float64)
            o_t = np.asarray(open_adj[t, cols], dtype=np.float64)
            h_t = np.asarray(high_adj[t, cols], dtype=np.float64)
            l_t = np.asarray(low_adj[t, cols], dtype=np.float64)
            v_t = np.asarray(vol_adj[t, cols], dtype=np.float64)
            adv_t = np.asarray(adv_usd[t, cols], dtype=np.float64)
            rv_t = np.asarray(rvol[t, cols], dtype=np.float64)

            def _safe_ret(num: np.ndarray, den: np.ndarray) -> np.ndarray:
                ok = np.isfinite(num) & np.isfinite(den) & (den > 1e-8)
                out = np.zeros_like(num, dtype=np.float64)
                out[ok] = np.clip((num[ok] - den[ok]) / den[ok], -0.5, 0.5)
                return out

            r1 = _safe_ret(c_t, c_1)
            r5 = _safe_ret(c_t, c_5)
            r20 = _safe_ret(c_t, c_20)
            oc = _safe_ret(c_t, o_t)
            hl = _safe_ret(h_t, np.maximum(l_t, 1e-8))
            gap = _safe_ret(o_t, c_1)
            log_adv = np.log1p(np.maximum(np.nan_to_num(adv_t, nan=0.0), 0.0))
            log_vol = np.log1p(np.maximum(np.nan_to_num(v_t, nan=0.0), 0.0))
            rv_clean = np.clip(np.nan_to_num(rv_t, nan=0.02), 1e-4, 0.5)

            prices_f = np.zeros((n_a, 16), dtype=np.float32)
            prices_f[:, 0] = r1
            prices_f[:, 1] = r5
            prices_f[:, 2] = r20
            prices_f[:, 3] = oc
            prices_f[:, 4] = hl
            prices_f[:, 5] = gap
            prices_f[:, 6] = rv_clean
            prices_f[:, 7] = _cs_zscore_np(r1)
            prices_f[:, 8] = _cs_zscore_np(r5)
            prices_f[:, 9] = _cs_zscore_np(r20)
            prices_f[:, 10] = _cs_zscore_np(rv_clean)
            prices_f[:, 11] = _cs_zscore_np(log_adv)
            prices_f[:, 12] = _cs_zscore_np(log_vol)
            prices_f[:, 13] = np.clip(r1 / np.maximum(rv_clean, 1e-3), -5.0, 5.0)
            prices_f[:, 14] = np.clip(r5 / np.maximum(rv_clean * math.sqrt(5.0), 1e-3), -5.0, 5.0)
            prices_f[:, 15] = np.clip(r20 / np.maximum(rv_clean * math.sqrt(20.0), 1e-3), -5.0, 5.0)

            fund_f = np.zeros((n_a, 8), dtype=np.float32)
            fund_present = np.zeros((n_a,), dtype=np.float32)
            if has_pit:
                for k_i, p_arr in enumerate(pit_arrays):
                    raw_p = np.asarray(p_arr[t, cols], dtype=np.float64)
                    fin = np.isfinite(raw_p)
                    fund_present = np.maximum(fund_present, fin.astype(np.float32))
                    fund_f[:, k_i] = _cs_zscore_np(np.where(fin, raw_p, 0.0))

            reg_t = np.nan_to_num(
                np.asarray(d2_reg[t], dtype=np.float64).reshape(-1),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            macro_vec = np.zeros((8,), dtype=np.float32)
            m_copy = min(8, int(reg_t.shape[0]))
            macro_vec[:m_copy] = np.clip(reg_t[:m_copy], -10.0, 10.0)
            macro_f = np.broadcast_to(macro_vec[None, :], (n_a, 8)).copy()

            if dedup_campaign_features:
                # #343/#344 Pillar 1: eliminate 0-ULP column duplicates across macro/hsnr/exp/rmt!
                hsnr_vec = np.zeros((12,), dtype=np.float32)
                rem_reg = (
                    reg_t[8:18] if int(reg_t.shape[0]) > 8 else np.zeros((0,), dtype=np.float64)
                )
                if rem_reg.size > 0:
                    hsnr_vec[: min(10, int(rem_reg.size))] = np.clip(
                        rem_reg[: min(10, int(rem_reg.size))], -10.0, 10.0
                    )
                hsnr_vec[10] = float(np.clip(np.std(r1), 0.0, 5.0))
                hsnr_vec[11] = float(np.clip(np.mean(rv_clean), 0.0, 5.0))
                hsnr_f = np.broadcast_to(hsnr_vec[None, :], (n_a, 12)).copy()
            else:
                hsnr_vec = np.zeros((12,), dtype=np.float32)
                h_copy = min(12, int(reg_t.shape[0]))
                hsnr_vec[:h_copy] = np.clip(reg_t[:h_copy], -10.0, 10.0)
                hsnr_f = np.broadcast_to(hsnr_vec[None, :], (n_a, 12)).copy()

            # Explicit DATA-02 honest modality mask: [prices, fundamentals, macro, news, charts]
            mod_mask = np.zeros((n_a, 5), dtype=np.float32)
            mod_mask[:, 0] = 1.0
            mod_mask[:, 1] = fund_present
            mod_mask[:, 2] = 1.0
            mod_mask[:, 3] = 0.0  # news uncloned locally -> EraTag.ERA_ABSENT (-1)
            mod_mask[:, 4] = 0.0  # charts uncloned locally -> EraTag.ERA_ABSENT (-1)

            if dedup_campaign_features:
                c_10 = np.asarray(close_adj[t - 10, cols], dtype=np.float64)
                c_25 = np.asarray(close_adj[t - 25, cols], dtype=np.float64)
                v_1 = np.asarray(vol_adj[t - 1, cols], dtype=np.float64)
                r10 = _safe_ret(c_t, c_10)
                r25 = _safe_ret(c_t, c_25)
                vol_chg = _safe_ret(v_t, np.maximum(v_1, 1e-8))
                exposures_f = np.stack(
                    [
                        _cs_zscore_np(r10),
                        _cs_zscore_np(r25),
                        _cs_zscore_np(hl),
                        _cs_zscore_np(oc),
                        _cs_zscore_np(gap),
                        _cs_zscore_np(vol_chg),
                    ],
                    axis=-1,
                ).astype(np.float32)
                upper_wick_raw = _safe_ret(h_t, o_t)
                amihud_raw = np.abs(r1) / np.maximum(log_adv, 1e-3)
                rmt_f = np.stack(
                    [
                        _cs_zscore_np(r5 - r1),
                        _cs_zscore_np(r20 - r5),
                        _cs_zscore_np(r1 * rv_clean),
                        _cs_zscore_np(upper_wick_raw),
                        _cs_zscore_np(np.nan_to_num(amihud_raw, nan=0.0)),
                    ],
                    axis=-1,
                ).astype(np.float32)
            else:
                exposures_f = np.stack(
                    [
                        _cs_zscore_np(log_adv),
                        _cs_zscore_np(rv_clean),
                        _cs_zscore_np(r20),
                        _cs_zscore_np(r5),
                        _cs_zscore_np(r1),
                        _cs_zscore_np(hl),
                    ],
                    axis=-1,
                ).astype(np.float32)
                rmt_f = exposures_f[:, :5].copy()

            y_raw_t = np.asarray(target_y[t, cols], dtype=np.float64)
            tv_t = np.asarray(target_valid[t, cols], dtype=bool) & np.isfinite(y_raw_t)
            y_h = np.zeros((n_a, 6), dtype=np.float32)
            y_h[:, 0] = np.where(tv_t, np.clip(y_raw_t, -0.5, 0.5), 0.0)
            valid_h = np.zeros((n_a, 6), dtype=np.bool_)
            valid_h[:, 0] = tv_t
            mat_days_h = np.full((6,), PRE_2024_EPOCH_DAY, dtype=np.int64)
            if t + 2 < t_total and int(epochs[t + 2]) < PRE_2024_EPOCH_DAY:
                mat_days_h[0] = int(epochs[t + 2])
            elif t + 1 < t_total and int(epochs[t + 1]) < PRE_2024_EPOCH_DAY:
                mat_days_h[0] = int(epochs[t + 1])
            for h_idx, h_days in ((1, 5), (2, 10), (3, 21), (4, 63), (5, 126)):
                if t + h_days < t_total and int(epochs[t + h_days]) < PRE_2024_EPOCH_DAY:
                    c_f = np.asarray(close_adj[t + h_days, cols], dtype=np.float64)
                    y_h[:, h_idx] = _safe_ret(c_f, c_t).astype(np.float32)
                    valid_h[:, h_idx] = np.isfinite(c_f) & np.isfinite(c_t) & (c_t > 0.0)
                    mat_days_h[h_idx] = int(epochs[t + h_days])

            if eff_use_phys_v4 and cd_mod is not None and feature_valid_asof_hist is not None:
                physics_v4_f = cd_mod.build_causal_physics_v4_8d(
                    open_adj,
                    high_adj,
                    low_adj,
                    close_adj,
                    vol_adj,
                    adv_usd,
                    rvol,
                    feature_valid_asof_hist,
                    t=t,
                    cols=cols,
                    adv_is_dollar=True,
                )
            else:
                physics_v4_f = prices_f[:, :8].copy()

            fva_t = np.asarray(active[t, cols], dtype=bool) & np.isfinite(c_t) & (c_t > 0.0)
            sess_dict: dict[str, Any] = {
                "market": market,
                "day_int": d_t,
                "asset_ids": torch.from_numpy((cols + 1).astype(np.int64)),
                "prices": torch.from_numpy(prices_f),
                "fundamentals": torch.from_numpy(fund_f),
                "macro": torch.from_numpy(macro_f),
                "news": torch.zeros((n_a, 8), dtype=torch.float32),
                "charts": torch.zeros((n_a, 8), dtype=torch.float32),
                "physics_v4": torch.from_numpy(physics_v4_f),
                "high_snr_context": torch.from_numpy(hsnr_f),
                "exposures": torch.from_numpy(exposures_f),
                "rmt_loadings": torch.from_numpy(rmt_f),
                "modality_mask": torch.from_numpy(mod_mask),
                "adv_usd": torch.from_numpy(
                    np.maximum(np.nan_to_num(adv_t, nan=1e6), 1e4).astype(np.float32)
                ),
                "realized_vol": torch.from_numpy(rv_clean.astype(np.float32)),
                "close_px": torch.from_numpy(
                    np.maximum(np.nan_to_num(c_t, nan=100.0), 0.01).astype(np.float64)
                ),
                "open_px": torch.from_numpy(
                    np.maximum(np.nan_to_num(o_t, nan=100.0), 0.01).astype(np.float64)
                ),
                "prev_close_px": torch.from_numpy(
                    np.maximum(np.nan_to_num(c_1, nan=100.0), 0.01).astype(np.float64)
                ),
                "feature_valid_asof": torch.from_numpy(fva_t.astype(np.bool_)),
                "target_returns": torch.from_numpy(y_h),
                "target_valid_mask": torch.from_numpy(tv_t.astype(np.bool_)),
                "target_valid_h": torch.from_numpy(valid_h),
                "target_maturity_day_h": torch.from_numpy(mat_days_h),
                "fm8_partition_id": torch.full((n_a,), fm8_code, dtype=torch.long),
                "era_tags": {
                    "prices": int(self.EraTag.FRESH),
                    "fundamentals": int(self.EraTag.FRESH if has_pit else self.EraTag.ERA_ABSENT),
                    "macro": int(self.EraTag.FRESH),
                    "news": int(self.EraTag.ERA_ABSENT),
                    "charts": int(self.EraTag.ERA_ABSENT),
                },
            }
            if include_ssl_vol_liq_targets:
                # Strictly Mode-A next-session vol & liquidity SSL observables (NO return labels!)
                if t + 1 < t_total and int(epochs[t + 1]) < PRE_2024_EPOCH_DAY:
                    nh = np.asarray(high_adj[t + 1, cols], dtype=np.float64)
                    nl = np.asarray(low_adj[t + 1, cols], dtype=np.float64)
                    nc = np.asarray(close_adj[t + 1, cols], dtype=np.float64)
                    nv = np.asarray(vol_adj[t + 1, cols], dtype=np.float64)
                    n_dv = np.where(
                        np.isfinite(nc) & np.isfinite(nv) & (nc > 0.0) & (nv >= 0.0),
                        nc * nv,
                        np.nan,
                    )
                    ssl_vm = np.asarray(active[t, cols], dtype=bool) & np.asarray(
                        active[t + 1, cols], dtype=bool
                    )
                    ssl_next_day = int(epochs[t + 1])
                else:
                    nh = np.full((n_a,), np.nan, dtype=np.float64)
                    nl = np.full((n_a,), np.nan, dtype=np.float64)
                    n_dv = np.full((n_a,), np.nan, dtype=np.float64)
                    ssl_vm = np.zeros((n_a,), dtype=bool)
                    ssl_next_day = PRE_2024_EPOCH_DAY
                sess_dict["ssl_next_high"] = torch.from_numpy(nh.astype(np.float32))
                sess_dict["ssl_next_low"] = torch.from_numpy(nl.astype(np.float32))
                sess_dict["ssl_next_dv"] = torch.from_numpy(n_dv.astype(np.float32))
                sess_dict["ssl_next_valid_mask"] = torch.from_numpy(ssl_vm.astype(np.bool_))
                sess_dict["ssl_next_day_int"] = ssl_next_day
            if include_real_price_tape:
                # §04 T (#340) + S362-AUD-4 + TAPE-OO-1 (#405): real un-hedged next-session OHLC
                # tape with exact quality_flags_u16 non-exec bitmask (32821) + exit-day gap/o2c
                # for month-rollover dropped holdings (all stripped in model forward!).
                if t + 1 < t_total and int(epochs[t + 1]) < PRE_2024_EPOCH_DAY:
                    o_nx = np.asarray(open_adj[t + 1, cols], dtype=np.float64)
                    c_nx = np.asarray(close_adj[t + 1, cols], dtype=np.float64)
                    qf_nx = (
                        np.asarray(qflags[t + 1, cols], dtype=np.uint16)
                        if qflags is not None
                        else np.zeros((n_a,), dtype=np.uint16)
                    )
                    open_exec_ok = (qf_nx & TAPE_OO_1_NON_EXEC_OPEN_MASK) == 0
                    ok_ct = np.isfinite(c_t) & (c_t > 1e-8)
                    ok_on = np.isfinite(o_nx) & (o_nx > 1e-8) & open_exec_ok
                    ok_cn = np.isfinite(c_nx) & (c_nx > 1e-8)
                    r_gap_nx = np.where(
                        ok_ct & ok_on,
                        np.clip((o_nx - c_t) / np.where(ok_ct, c_t, 1.0), -0.35, 0.35),
                        0.0,
                    )
                    o_eff = np.where(ok_on, o_nx, np.where(ok_ct, c_t, 1.0))
                    r_o2c_nx = np.where(
                        ok_cn & (ok_on | ok_ct),
                        np.clip((c_nx - o_eff) / o_eff, -0.35, 0.35),
                        0.0,
                    )
                    r_c2c_nx = np.where(
                        ok_ct & ok_cn,
                        np.clip((c_nx - c_t) / np.where(ok_ct, c_t, 1.0), -0.35, 0.35),
                        0.0,
                    )
                    sim_vm_nx = ok_ct & ok_cn & open_exec_ok
                    # S362-AUD-4(a): real exit-day gap/o2c/qflags for previously seen holdings
                    # dropped from current monthly Top-N (closes +206.5 bps phantom return bug!)
                    exit_gap_by_uid: dict[int, float] = {}
                    exit_o2c_by_uid: dict[int, float] = {}
                    exit_qf_by_uid: dict[int, int] = {}
                    cur_col_set = {int(c_i) for c_i in cols.tolist()}
                    dropped_cols = sorted(seen_panel_cols - cur_col_set)
                    if dropped_cols:
                        d_arr = np.asarray(dropped_cols, dtype=np.int64)
                        dc_t = np.asarray(close_adj[t, d_arr], dtype=np.float64)
                        do_nx = np.asarray(open_adj[t + 1, d_arr], dtype=np.float64)
                        dc_nx = np.asarray(close_adj[t + 1, d_arr], dtype=np.float64)
                        dqf_nx = (
                            np.asarray(qflags[t + 1, d_arr], dtype=np.uint16)
                            if qflags is not None
                            else np.zeros((len(dropped_cols),), dtype=np.uint16)
                        )
                        for idx_d, col_d in enumerate(dropped_cols):
                            uid_d = int(col_d + 1)
                            qf_d = int(dqf_nx[idx_d])
                            if qf_d != 0:
                                exit_qf_by_uid[uid_d] = qf_d
                            ct_d = float(dc_t[idx_d])
                            on_d = float(do_nx[idx_d])
                            cn_d = float(dc_nx[idx_d])
                            exec_d = (qf_d & TAPE_OO_1_NON_EXEC_OPEN_MASK) == 0
                            ok_ct_d = math.isfinite(ct_d) and ct_d > 1e-8
                            ok_on_d = math.isfinite(on_d) and on_d > 1e-8 and exec_d
                            ok_cn_d = math.isfinite(cn_d) and cn_d > 1e-8
                            if ok_ct_d and ok_on_d:
                                exit_gap_by_uid[uid_d] = float(
                                    np.clip((on_d - ct_d) / ct_d, -0.35, 0.35)
                                )
                            o_eff_d = on_d if ok_on_d else (ct_d if ok_ct_d else 0.0)
                            if ok_cn_d and o_eff_d > 1e-8:
                                exit_o2c_by_uid[uid_d] = float(
                                    np.clip((cn_d - o_eff_d) / o_eff_d, -0.35, 0.35)
                                )
                else:
                    r_gap_nx = np.zeros((n_a,), dtype=np.float64)
                    r_o2c_nx = np.zeros((n_a,), dtype=np.float64)
                    r_c2c_nx = np.zeros((n_a,), dtype=np.float64)
                    sim_vm_nx = np.zeros((n_a,), dtype=bool)
                    qf_nx = np.zeros((n_a,), dtype=np.uint16)
                    exit_gap_by_uid = {}
                    exit_o2c_by_uid = {}
                    exit_qf_by_uid = {}
                seen_panel_cols.update(int(c_i) for c_i in cols.tolist())
                sess_dict["sim_real_gap_ret"] = torch.from_numpy(r_gap_nx.astype(np.float32))
                sess_dict["sim_real_o2c_ret"] = torch.from_numpy(r_o2c_nx.astype(np.float32))
                sess_dict["sim_real_c2c_ret"] = torch.from_numpy(r_c2c_nx.astype(np.float32))
                sess_dict["sim_real_valid_mask"] = torch.from_numpy(sim_vm_nx.astype(np.bool_))
                sess_dict["sim_real_open_quality_flags_u16"] = torch.from_numpy(
                    qf_nx.astype(np.int32)
                )
                sess_dict["sim_real_exit_gap_by_uid"] = exit_gap_by_uid
                sess_dict["sim_real_exit_o2c_by_uid"] = exit_o2c_by_uid
                sess_dict["sim_real_exit_open_quality_flags_by_uid"] = exit_qf_by_uid
                sess_dict["sim_real_tape_kind"] = "real_unhedged_ohlc_tape"
            sessions.append(sess_dict)
        return sessions

    def _load_session_store(
        self,
        rel_dir: str,
        *,
        market: str,
        max_assets: int,
        min_day: int | None,
        max_day: int,
        max_sessions: int,
        include_real_price_tape: bool = False,
        dedup_campaign_features: bool = False,
    ) -> list[dict[str, Any]]:
        """Load Mode-A sessions from a `session_store_v13` dir after pre-open allowlist check."""
        from mars_titan.data.session_store_v13 import SessionStore
        from mars_titan.v15.contracts.types import InstrumentType, MarketId

        man_p = self._auth_file(f"{rel_dir}/manifest.json")
        man = json.loads(man_p.read_text(encoding="utf-8"))
        for ch in man.get("chunks", ()):
            cdir = str(ch["dir"])
            self._auth_file(f"{rel_dir}/{cdir}/day_int.npy")
            self._auth_file(f"{rel_dir}/{cdir}/asset_ids.npy")

        store = SessionStore(self.sealed_root / rel_dir, max_open_chunks=2)
        fm8_map = {
            "US": int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US),
            "CN": int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN),
            "CRYPTO": int(MarketId.CRYPTO_24X7) * 16 + int(InstrumentType.CRYPTO_SPOT),
        }
        fm8_code = fm8_map[market]

        n_total = len(store)
        indices: list[int] = []
        for idx in range(n_total):
            d_i = int(store._sessions[idx, 3])
            if d_i >= PRE_2024_EPOCH_DAY or d_i > max_day:
                continue
            if min_day is not None and d_i < int(min_day):
                continue
            indices.append(idx)
        if max_sessions > 0 and len(indices) > max_sessions:
            indices = indices[-max_sessions:]

        sessions: list[dict[str, Any]] = []
        for idx in indices:
            # #343/#344 BOMBSHELL-3: canonical SessionStore.get(idx) (works for DS1 & CRYPTO)
            raw = store.get(idx)
            d_i = int(raw["day_int"])
            if d_i >= PRE_2024_EPOCH_DAY:
                raise RuntimeError(f"MODE_A_SEAL_VIOLATION: store day_int={d_i}")
            aids = np.asarray(raw["asset_ids"], dtype=np.int64).reshape(-1)
            n_a_all = int(aids.shape[0])
            min_assets_req = 2 if str(market).strip().upper() == "CRYPTO" else 4
            if n_a_all < min_assets_req:
                continue
            adv_raw = np.asarray(
                raw.get("adv_usd", np.full((n_a_all,), 1e6, dtype=np.float32)), dtype=np.float64
            ).reshape(-1)
            if max_assets > 0 and n_a_all > max_assets:
                keep = np.sort(np.argsort(-np.nan_to_num(adv_raw, nan=0.0))[:max_assets])
            else:
                keep = np.arange(n_a_all, dtype=np.int64)
            n_a = int(keep.shape[0])

            def _fit2d(
                key: str,
                width: int,
                _raw: Mapping[str, Any] = raw,
                _keep: np.ndarray = keep,
                _n_a: int = n_a,
            ) -> torch.Tensor:
                v = _raw.get(key)
                if v is None:
                    return torch.zeros((_n_a, width), dtype=torch.float32)
                arr = np.asarray(v, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[:, None]
                arr = arr[_keep]
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                out = np.zeros((_n_a, width), dtype=np.float32)
                w_copy = min(width, int(arr.shape[1]))
                out[:, :w_copy] = np.clip(arr[:, :w_copy], -20.0, 20.0)
                return torch.from_numpy(out)

            px_raw = np.asarray(
                raw.get("price_raw", np.full((n_a_all,), 100.0, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(-1)[keep]
            px_clean = np.maximum(np.nan_to_num(px_raw, nan=100.0), 0.01)
            rv_raw = np.asarray(
                raw.get("realized_vol", np.full((n_a_all,), 0.02, dtype=np.float32)),
                dtype=np.float32,
            ).reshape(-1)[keep]
            rv_clean = np.clip(np.nan_to_num(rv_raw, nan=0.02), 1e-4, 0.5)
            y_mat = _fit2d("target_returns", 6)
            tv = raw.get("target_valid_mask")
            if tv is not None:
                tv_arr = np.asarray(tv, dtype=bool).reshape(-1)[keep]
            else:
                tv_arr = np.isfinite(y_mat[:, 0].numpy())

            prices_s = _fit2d("prices", 16)
            exposures_s = _fit2d("exposures", 6)
            rmt_s = _fit2d("rmt_loadings", 5)
            hsnr_s = _fit2d("high_snr_context", 12)
            if dedup_campaign_features:
                # S362-AUD-7: eliminate trivial column duplication in session_store loaders too
                p_np = prices_s.numpy().astype(np.float64)
                rv_64 = rv_clean.astype(np.float64)
                log_adv_s = np.log1p(np.maximum(np.nan_to_num(adv_raw[keep], nan=1e6), 1e4))
                r1_s = p_np[:, 0]
                r5_s = p_np[:, 1]
                r20_s = p_np[:, 2]
                if np.allclose(rmt_s.numpy(), exposures_s.numpy()[:, :5], atol=1e-7, rtol=0.0):
                    rmt_s = torch.from_numpy(
                        np.stack(
                            [
                                _cs_zscore_np(r5_s - r1_s),
                                _cs_zscore_np(r20_s - r5_s),
                                _cs_zscore_np(r1_s * rv_64),
                                _cs_zscore_np(np.abs(r1_s) / np.maximum(log_adv_s, 1e-3)),
                                _cs_zscore_np(log_adv_s * rv_64),
                            ],
                            axis=-1,
                        ).astype(np.float32)
                    )
            fva_s = (aids[keep] > 0) & np.isfinite(px_clean) & (px_clean > 1e-8)
            sessions.append(
                {
                    "market": market,
                    "day_int": d_i,
                    "asset_ids": torch.from_numpy(aids[keep].astype(np.int64)),
                    "prices": prices_s,
                    "fundamentals": _fit2d("fundamentals", 8),
                    "macro": _fit2d("macro", 8),
                    "news": _fit2d("news", 8),
                    "charts": _fit2d("charts", 8),
                    "physics_v4": _fit2d("physics_v4", 8),
                    "high_snr_context": hsnr_s,
                    "exposures": exposures_s,
                    "rmt_loadings": rmt_s,
                    "modality_mask": _fit2d("modality_mask", 5),
                    "adv_usd": torch.from_numpy(
                        np.maximum(np.nan_to_num(adv_raw[keep], nan=1e6), 1e4).astype(np.float32)
                    ),
                    "realized_vol": torch.from_numpy(rv_clean.astype(np.float32)),
                    "close_px": torch.from_numpy(px_clean.astype(np.float64)),
                    "open_px": torch.from_numpy(px_clean.astype(np.float64)),
                    "prev_close_px": torch.from_numpy(px_clean.astype(np.float64)),
                    "feature_valid_asof": torch.from_numpy(fva_s.astype(np.bool_)),
                    "target_returns": y_mat,
                    "target_valid_mask": torch.from_numpy(tv_arr.astype(np.bool_)),
                    "fm8_partition_id": torch.full((n_a,), fm8_code, dtype=torch.long),
                    "era_tags": {
                        "prices": int(self.EraTag.FRESH),
                        "fundamentals": int(self.EraTag.ERA_ABSENT),
                        "macro": int(self.EraTag.FRESH),
                        "news": int(self.EraTag.ERA_ABSENT),
                        "charts": int(
                            self.EraTag.FRESH if market == "CRYPTO" else self.EraTag.ERA_ABSENT
                        ),
                    },
                }
            )
        if include_real_price_tape:
            # Derive real un-hedged next-session asset returns from consecutive session close_px
            for i_s in range(len(sessions)):
                s_cur = sessions[i_s]
                u_cur = s_cur["asset_ids"].numpy().astype(np.int64)
                p_cur = s_cur["close_px"].numpy().astype(np.float64)
                n_c = int(u_cur.shape[0])
                r_c2c_s = np.zeros((n_c,), dtype=np.float64)
                vm_s = np.zeros((n_c,), dtype=bool)
                if i_s + 1 < len(sessions):
                    s_nxt = sessions[i_s + 1]
                    u_nxt = s_nxt["asset_ids"].numpy().astype(np.int64)
                    p_nxt = s_nxt["close_px"].numpy().astype(np.float64)
                    nxt_map = {
                        int(u): float(p)
                        for u, p in zip(u_nxt.tolist(), p_nxt.tolist(), strict=True)
                        if math.isfinite(float(p)) and float(p) > 1e-8
                    }
                    for k_u, u_v in enumerate(u_cur.tolist()):
                        pc = float(p_cur[k_u])
                        pn = nxt_map.get(int(u_v))
                        if pn is not None and math.isfinite(pc) and pc > 1e-8:
                            r_c2c_s[k_u] = float(np.clip((pn - pc) / pc, -0.35, 0.35))
                            vm_s[k_u] = True
                s_cur["sim_real_gap_ret"] = torch.zeros((n_c,), dtype=torch.float32)
                s_cur["sim_real_o2c_ret"] = torch.from_numpy(r_c2c_s.astype(np.float32))
                s_cur["sim_real_c2c_ret"] = torch.from_numpy(r_c2c_s.astype(np.float32))
                s_cur["sim_real_valid_mask"] = torch.from_numpy(vm_s.astype(np.bool_))
                s_cur["sim_real_open_quality_flags_u16"] = torch.zeros((n_c,), dtype=torch.int32)
                s_cur["sim_real_tape_kind"] = "real_c2c_proxy_no_intraday_split"
        return sessions


def _cs_zscore_np(x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = float(np.mean(arr)) if arr.size else 0.0
    sd = float(np.std(arr)) if arr.size else 1.0
    if sd < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - mu) / sd, -5.0, 5.0).astype(np.float32)


SEALED_DATASET_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")


CANONICAL_STANDALONE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")


ALLOWED_OPTIMIZERS: tuple[str, ...] = ("adamw", "muon_pe_k5", "sf_muon_pe_k5")


ALLOWED_BREADTHS: tuple[int, ...] = (64, 256)

MAX_CANONICAL_BREADTH: int = 15300


MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (hard forbidden Mode B)


DS1_PRE2000_END_DAY: int = 10956  # 1999-12-31 UTC


RESERVE_2006_START_DAY: int = 13149  # 2006-01-01 UTC (confirmation reserve, sealed)


RESERVE_2009_END_DAY: int = 14609  # 2009-12-31 UTC (confirmation reserve, sealed)


POST_RESERVE_2010_START_DAY: int = 14610  # 2010-01-01 UTC


DEV_START_DAY: int = 17532  # 2018-01-01 UTC


DEV_END_DAY: int = 18627  # 2020-12-31 UTC (max discovery cutoff; EVAL 2021-2023 sealed!)


DEFAULT_MAX_VRAM_MIB: float = 5400.0


HARD_MAX_VRAM_MIB: float = 5400.0


DEFAULT_MAX_CONCURRENT_LANES: int = 2


HARD_MAX_CONCURRENT_LANES: int = 2  # Homogeneous K<=2 WDDM2-safe ceiling (#511)


DEFAULT_WDDM2_FLUSH_INTERVAL: int = 128  # Outer-loop WDDM2 queue drain (#527/#528)


MAX_F4_LIQUID_ODE_DT_SUB: float = 1.25  # T4-AUD-2 (#515/#516) ETDRK4 stability cap


MAX_W_PRE2000_SSL: float = 0.05  # #474 / #509 DS1 donor cap


DEFAULT_MUON_LR_SCALE: float = 5.0  # RMS-matched Polar Express k=5 LR scale


QUANTILE_LEVELS_9: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)


_FORWARD_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "target_returns",
        "y_returns",
        "target_y",
        "target_valid_mask",
        "micro_noise_target",
        "target_valid_h",
        "target_maturity_day_h",
        "feature_valid_asof",
        "ssl_next_high",
        "ssl_next_low",
        "ssl_next_dv",
        "ssl_next_valid_mask",
        "ssl_next_day_int",
        "sim_real_gap_ret",
        "sim_real_o2c_ret",
        "sim_real_c2c_ret",
        "sim_real_valid_mask",
        "sim_real_open_quality_flags_u16",
        "sim_real_exit_gap_by_uid",
        "sim_real_exit_o2c_by_uid",
        "sim_real_exit_open_quality_flags_by_uid",
        "sim_real_tape_kind",
        "raw_target_returns_1d",
        "quality_flags_u16",
        "channel_a_features",
        "channel_b_features",
        "channel_c_features",
        "has_intraday_10tf_mask",
        "dds_sigma",
        "dds_dt",
        "y_h4",
        "valid_h4",
        "mat_days_h4",
        "fp_outcome",
        "fp_hit_step",
        "fp_valid",
        "fp_mat_day",
        "csmfr_seed_t",
        "_on_device_tag",
    }
)


INTERNATIONAL_SOTA_BAR: dict[str, float] = {
    "rank_ic_min": 0.0439,
    "icir_min": 0.300,
    "oos_r2_min": 0.0079,
    "real_sr_2x_min": 0.909,
    "crps_max": 0.00891,
    "delta_sr_3x_min": -0.05,
    "delta_maxdd_max": 0.02,
    "cvar05_ratio_max": 1.05,
    "bretz_alpha_iut": 0.04,
    "bretz_alpha_holm": 0.01,
    "bretz_fwer_max": 0.05,
}


def validate_standalone_family(family: str) -> str:
    """Enforce `#419` strict per-family independence (rejects `OMNI_5FAM` or any blend)."""
    if not isinstance(family, str):
        raise TypeError(f"family must be str, got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in CANONICAL_STANDALONE_FAMILIES:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): expected standalone family in "
            f"{CANONICAL_STANDALONE_FAMILIES}, got {family!r}"
        )
    return fam


def validate_discovery_market(market: str, *, allow_confirmation_reserve: bool = False) -> str:
    """Enforce US-only discovery (`CN` and `CRYPTO` stay sealed in confirmation reserve)."""
    mkt = str(market).strip().upper()
    if mkt == "US":
        return mkt
    if mkt in ("CN", "CRYPTO") and allow_confirmation_reserve:
        return mkt
    raise ValueError(
        f"CONFIRMATION_RESERVE_SEALED: market={market!r} is sealed during discovery "
        "(only market='US' is permitted unless --allow-confirmation-reserve is explicitly set)."
    )


def _sanitize_json_strict(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool | str | int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json_strict(v) for v in obj]
    type_mod = type(obj).__module__
    if type_mod.startswith("numpy"):
        if hasattr(obj, "item") and getattr(obj, "ndim", 1) == 0:
            return _sanitize_json_strict(obj.item())
        if hasattr(obj, "tolist"):
            return _sanitize_json_strict(obj.tolist())
    return str(obj)


@dataclass(frozen=True)
class Layer0SharedSwitches:
    """Reversible shared Layer-0 switches (ALL OFF + adamw + ssl=0 = baseline control)."""

    use_intraday10tf_3channel: bool = False
    use_symmetric_ohlcv_3channel: bool = False
    protected_top_k_ref: int | None = None
    use_decoupled_3channel_head: bool = False
    use_ch_a_trunk_adapter: bool = False
    use_raw_h_o2o_4horizon: bool = False
    use_csmfr_ssl: bool = False
    use_kish_stratum_weights: bool = False
    use_ch_b_first_passage: bool = False
    optimizer: str = "adamw"
    muon_lr_scale: float = DEFAULT_MUON_LR_SCALE
    use_dds_volclock: bool = False
    ssl_epochs: int = 0
    ssl_max_sessions: int = 0
    w_pre2000: float = 0.0
    breadth: int = 64
    allow_extended_breadth: bool = False

    def __post_init__(self) -> None:
        if self.use_intraday10tf_3channel and self.use_symmetric_ohlcv_3channel:
            raise ValueError(
                "Cannot combine deprecated --use-intraday10tf-3channel with "
                "--use-symmetric-ohlcv-3channel."
            )
        if self.protected_top_k_ref is not None and int(self.protected_top_k_ref) < 8:
            raise ValueError(
                f"protected_top_k_ref must be None or >= 8; got {self.protected_top_k_ref}"
            )
        if self.optimizer not in ALLOWED_OPTIMIZERS:
            raise ValueError(
                f"Invalid optimizer={self.optimizer!r}; expected one of {ALLOWED_OPTIMIZERS}"
            )
        if not (math.isfinite(self.muon_lr_scale) and 0.1 <= self.muon_lr_scale <= 20.0):
            raise ValueError(f"muon_lr_scale must be in [0.1, 20.0]; got {self.muon_lr_scale}")
        if int(self.ssl_epochs) < 0:
            raise ValueError(f"ssl_epochs must be >= 0; got {self.ssl_epochs}")
        if int(self.ssl_max_sessions) < 0:
            raise ValueError(f"ssl_max_sessions must be >= 0; got {self.ssl_max_sessions}")
        if not (math.isfinite(self.w_pre2000) and 0.0 <= self.w_pre2000 <= MAX_W_PRE2000_SSL):
            raise ValueError(
                f"w_pre2000 must be in [0.0, {MAX_W_PRE2000_SSL}] (#474/#509 cap); "
                f"got {self.w_pre2000}"
            )
        if self.w_pre2000 > 0.0 and self.ssl_epochs == 0:
            raise ValueError(
                "w_pre2000 > 0 requires --ssl-epochs > 0 (DS1 pre-2000 donor applies in SSL ONLY)"
            )
        b_i = int(self.breadth)
        if self.allow_extended_breadth:
            if not (4 <= b_i <= MAX_CANONICAL_BREADTH):
                raise ValueError(
                    f"Invalid extended breadth={self.breadth}; expected 4..{MAX_CANONICAL_BREADTH}"
                )
        elif b_i not in ALLOWED_BREADTHS:
            raise ValueError(f"Invalid breadth={self.breadth}; expected one of {ALLOWED_BREADTHS}")


@dataclass(frozen=True)
class Layer1FamilySwitches:
    """Strictly per-family reversible Layer-1 switches (ALL False by default = 0-ULP OFF)."""

    # F1 ONLY (MarsTitanThreeMemoryV3)
    f1_wake_memory: bool = False
    f1_dds_precision_gate: bool = False
    f1_softcap_trunk: bool = False

    # F2 ONLY (StandaloneHolographicBrainModel)
    f2_cayley_so2: bool = False
    f2_spectral_maint_and_cap: bool = False
    f2_wake_memory: bool = False

    # F3 ONLY (MMARRSTitan; BoundedResidualPRGovernor intentionally excluded per #509/T4-AUD-4)
    f3_maint_hooks: bool = False
    f3_wake_memory: bool = False

    # F4 ONLY (MMARRSTitan + TitansCognitiveCore + MassiveQuantToolArsenal32)
    f4_liquid_ode: bool = False
    f4_liquid_ode_max_dt: float = 10.0
    f4_liquid_ode_substeps: int = 8
    f4_dds_step_and_tool_mask: bool = False
    f4_withinsess_and_tool_balance: bool = False
    f4_pregather_tools: bool = False

    # F5 ONLY (MarsTitanF5ApexAgentic)
    f5_rprop_moe_qta_balance: bool = False
    f5_wake_loop_and_memory: bool = False
    f5_tabm_diversity_and_tree: bool = False
    f5_ple_q_tabm: bool = False

    def __post_init__(self) -> None:
        if not (math.isfinite(self.f4_liquid_ode_max_dt) and self.f4_liquid_ode_max_dt > 0.0):
            raise ValueError(
                f"f4_liquid_ode_max_dt must be finite > 0; got {self.f4_liquid_ode_max_dt}"
            )
        if not (1 <= int(self.f4_liquid_ode_substeps) <= 64):
            raise ValueError(
                f"f4_liquid_ode_substeps must be in [1, 64]; got {self.f4_liquid_ode_substeps}"
            )
        dt_sub = float(self.f4_liquid_ode_max_dt) / float(self.f4_liquid_ode_substeps)
        if self.f4_liquid_ode and dt_sub > MAX_F4_LIQUID_ODE_DT_SUB + 1e-12:
            raise ValueError(
                f"T4-AUD-2 ETDRK4 STABILITY VIOLATION: f4_liquid_ode dt_sub={dt_sub:.4f} > "
                f"{MAX_F4_LIQUID_ODE_DT_SUB} (reduce max_dt or increase n_substeps)."
            )

    def active_flags_for_family(self, family: str) -> dict[str, bool]:
        fam = validate_standalone_family(family)
        if fam == "F1":
            return {
                "f1_wake_memory": self.f1_wake_memory,
                "f1_dds_precision_gate": self.f1_dds_precision_gate,
                "f1_softcap_trunk": self.f1_softcap_trunk,
            }
        if fam == "F2":
            return {
                "f2_cayley_so2": self.f2_cayley_so2,
                "f2_spectral_maint_and_cap": self.f2_spectral_maint_and_cap,
                "f2_wake_memory": self.f2_wake_memory,
            }
        if fam == "F3":
            return {
                "f3_maint_hooks": self.f3_maint_hooks,
                "f3_wake_memory": self.f3_wake_memory,
            }
        if fam == "F4":
            return {
                "f4_liquid_ode": self.f4_liquid_ode,
                "f4_dds_step_and_tool_mask": self.f4_dds_step_and_tool_mask,
                "f4_withinsess_and_tool_balance": self.f4_withinsess_and_tool_balance,
                "f4_pregather_tools": self.f4_pregather_tools,
            }
        return {
            "f5_rprop_moe_qta_balance": self.f5_rprop_moe_qta_balance,
            "f5_wake_loop_and_memory": self.f5_wake_loop_and_memory,
            "f5_tabm_diversity_and_tree": self.f5_tabm_diversity_and_tree,
            "f5_ple_q_tabm": self.f5_ple_q_tabm,
        }


@dataclass(frozen=True)
class Wave3CampaignConfig:
    """Complete immutable Wave-3 campaign execution specification."""

    market: str = "US"
    families: tuple[str, ...] = CANONICAL_STANDALONE_FAMILIES
    seeds: tuple[int, ...] = (42, 137)
    hidden_dim: int = 128
    epochs: int = 12
    lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    max_train_sessions: int = 1008
    purge_days: int = 5
    device: str = "cuda"
    use_cudagraph: bool = False
    max_vram_mib: float = DEFAULT_MAX_VRAM_MIB
    max_concurrent_lanes: int = DEFAULT_MAX_CONCURRENT_LANES
    wddm2_flush_interval: int = DEFAULT_WDDM2_FLUSH_INTERVAL
    out_dir: Path = DEFAULT_OUT_DIR
    sealed_root: Path = SEALED_DATASET_ROOT
    intraday_block_dir: Path | None = None
    allow_confirmation_reserve: bool = False
    verify_zero_ulp_off: bool = True
    cold_start_dev: bool = False
    snapshot_epochs: tuple[int, ...] = (1, 2, 3, 8)
    dry_run: bool = False
    layer0: Layer0SharedSwitches = field(default_factory=Layer0SharedSwitches)
    layer1: Layer1FamilySwitches = field(default_factory=Layer1FamilySwitches)

    def __post_init__(self) -> None:
        validate_discovery_market(
            self.market, allow_confirmation_reserve=self.allow_confirmation_reserve
        )
        if not self.families:
            raise ValueError("At least one standalone family in F1..F5 is required")
        if not self.snapshot_epochs or any(int(e) < 1 for e in self.snapshot_epochs):
            raise ValueError(
                "snapshot_epochs must be a non-empty tuple of ints >= 1; "
                f"got {self.snapshot_epochs!r}"
            )
        seen_f: set[str] = set()
        for f in self.families:
            cf = validate_standalone_family(f)
            if cf in seen_f:
                raise ValueError(f"Duplicate family in --families: {cf}")
            seen_f.add(cf)
        if not self.seeds:
            raise ValueError("At least one integer seed is required")
        if self.hidden_dim < 16 or (self.hidden_dim % 2 != 0):
            raise ValueError(f"hidden_dim must be an even int >= 16; got {self.hidden_dim}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1; got {self.epochs}")
        if not (math.isfinite(self.lr) and self.lr > 0.0):
            raise ValueError(f"lr must be finite > 0; got {self.lr}")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise ValueError(f"weight_decay must be finite >= 0; got {self.weight_decay}")
        if not (math.isfinite(self.grad_clip) and self.grad_clip > 0.0):
            raise ValueError(f"grad_clip must be finite > 0; got {self.grad_clip}")
        if int(self.grad_accum_steps) < 1:
            raise ValueError(f"grad_accum_steps must be >= 1; got {self.grad_accum_steps}")
        if not (
            math.isfinite(self.max_vram_mib) and 512.0 <= self.max_vram_mib <= HARD_MAX_VRAM_MIB
        ):
            raise ValueError(
                f"max_vram_mib must be in [512, {HARD_MAX_VRAM_MIB}] (RTX 5050 guard); "
                f"got {self.max_vram_mib}"
            )
        if not (1 <= int(self.max_concurrent_lanes) <= HARD_MAX_CONCURRENT_LANES):
            raise ValueError(
                f"max_concurrent_lanes must be in [1, {HARD_MAX_CONCURRENT_LANES}] "
                f"(WDDM2 homogeneous safety #511); got {self.max_concurrent_lanes}"
            )
        if int(self.wddm2_flush_interval) < 0:
            raise ValueError(
                f"wddm2_flush_interval must be >= 0 (0 disables periodic drain); "
                f"got {self.wddm2_flush_interval}"
            )
        if self.device not in ("cuda", "cpu"):
            raise ValueError(f"device must be 'cuda' or 'cpu'; got {self.device!r}")

    def config_sha256(self) -> str:
        raw = json.dumps(
            _sanitize_json_strict(asdict(self)),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def resolved_intraday_block_dir(self) -> Path:
        if self.intraday_block_dir is not None:
            return self.intraday_block_dir
        return self.sealed_root / f"dataset_v14_complete/blocks/{self.market}/intraday_10tf_v2"


def _compute_stratum_prediction_stats(
    y_pred_raw: Any,
    y_pred_cal: Any,
    y_true: Any,
    stratum_mask: Any,
    intraday_mask: Any | None,
) -> dict[str, Any]:
    """Compute RankIC, ICIR, OOS R2 (raw & ortho_cal), and intraday coverage on a boolean mask."""
    import numpy as np

    t_len = int(y_true.shape[0])
    rics: list[float] = []
    counts: list[int] = []
    sum_y2 = 0.0
    sum_e_raw2 = 0.0
    sum_e_cal2 = 0.0
    n_intra_tot = 0
    n_intra_hit = 0

    for t in range(t_len):
        ok = (
            stratum_mask[t]
            & np.isfinite(y_pred_raw[t])
            & np.isfinite(y_pred_cal[t])
            & np.isfinite(y_true[t])
        )
        cnt = int(np.sum(ok))
        if cnt < 2:
            continue
        counts.append(cnt)
        pr = y_pred_raw[t, ok]
        pc = y_pred_cal[t, ok]
        yt = y_true[t, ok]
        sum_y2 += float(np.dot(yt, yt))
        dr = pr - yt
        dc = pc - yt
        sum_e_raw2 += float(np.dot(dr, dr))
        sum_e_cal2 += float(np.dot(dc, dc))
        if intraday_mask is not None:
            n_intra_tot += cnt
            n_intra_hit += int(np.sum(intraday_mask[t, ok]))
        if cnt >= 5:
            # Average-tie Spearman rank correlation (pure NumPy FP64, zero SciPy overhead)
            def _avg_ranks(v: Any) -> Any:
                ord_i = np.argsort(v, kind="mergesort")
                sv = v[ord_i]
                rk = np.empty_like(sv, dtype=np.float64)
                n_v = int(sv.size)
                i0 = 0
                while i0 < n_v:
                    i1 = i0 + 1
                    while i1 < n_v and sv[i1] == sv[i0]:
                        i1 += 1
                    rk[i0:i1] = 0.5 * float(i0 + i1 - 1)
                    i0 = i1
                out_r = np.empty_like(rk)
                out_r[ord_i] = rk
                return out_r

            rp = _avg_ranks(pr)
            ry = _avg_ranks(yt)
            rp -= float(np.mean(rp))
            ry -= float(np.mean(ry))
            den = math.sqrt(float(np.dot(rp, rp)) * float(np.dot(ry, ry)))
            if den > 1e-12:
                rics.append(float(np.dot(rp, ry)) / den)

    if rics:
        r_arr = np.asarray(rics, dtype=np.float64)
        ric_mean = float(np.mean(r_arr))
        ric_sd = float(np.std(r_arr, ddof=1)) if r_arr.size >= 2 else 0.0
        icir = (ric_mean / ric_sd) if ric_sd > 1e-12 else 0.0
    else:
        ric_mean = None
        icir = None

    return {
        "n_sessions_active": len(counts),
        "mean_assets_per_session": round(float(np.mean(counts)), 2) if counts else 0.0,
        "rank_ic_mean": round(float(ric_mean), 6) if ric_mean is not None else None,
        "rank_ic_ir": round(float(icir), 6) if icir is not None else None,
        "oos_r2_raw": round(float(1.0 - sum_e_raw2 / sum_y2), 6) if sum_y2 > 1e-18 else None,
        "oos_r2_ortho_cal": round(float(1.0 - sum_e_cal2 / sum_y2), 6) if sum_y2 > 1e-18 else None,
        "intraday_10tf_match_rate": (
            round(float(n_intra_hit) / float(n_intra_tot), 6) if n_intra_tot > 0 else None
        ),
    }


def compute_liquidity_stratified_dev_metrics(
    dev_sessions: Sequence[Mapping[str, Any]],
    y_pred_raw: Any,
    y_pred_cal: Any,
    y_true: Any,
    vm: Any,
    *,
    core_k: int = 64,
) -> dict[str, Any]:
    """Split DEV prediction quality causally by as-of `adv_usd`: Top-64 core vs Rank 65..256."""
    import numpy as np

    yp_r = np.asarray(y_pred_raw, dtype=np.float64)
    yp_c = np.asarray(y_pred_cal, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    v_all = np.asarray(vm, dtype=bool)
    t_len, max_n = yp_r.shape

    core_mask = np.zeros((t_len, max_n), dtype=bool)
    tail_mask = np.zeros((t_len, max_n), dtype=bool)
    has_intra_any = any("has_intraday_10tf_mask" in s for s in dev_sessions)
    intra_mask = np.zeros((t_len, max_n), dtype=bool) if has_intra_any else None

    for t in range(min(t_len, len(dev_sessions))):
        sess = dev_sessions[t]
        adv_src = sess.get("adv_usd")
        if adv_src is None:
            adv_vec = np.ones((max_n,), dtype=np.float64)
        elif hasattr(adv_src, "detach"):
            adv_vec = adv_src.detach().cpu().numpy().astype(np.float64).reshape(-1)
        else:
            adv_vec = np.asarray(adv_src, dtype=np.float64).reshape(-1)

        if intra_mask is not None and "has_intraday_10tf_mask" in sess:
            im_src = sess["has_intraday_10tf_mask"]
            im_vec = (
                im_src.detach().cpu().numpy().astype(bool).reshape(-1)
                if hasattr(im_src, "detach")
                else np.asarray(im_src, dtype=bool).reshape(-1)
            )
            m_i = min(max_n, int(im_vec.shape[0]))
            intra_mask[t, :m_i] = im_vec[:m_i]

        valid_idx = np.nonzero(v_all[t])[0]
        if valid_idx.size == 0:
            continue
        adv_pad = np.array(
            [
                float(adv_vec[i])
                if (i < adv_vec.shape[0] and math.isfinite(float(adv_vec[i])))
                else -1.0
                for i in valid_idx.tolist()
            ],
            dtype=np.float64,
        )
        # Strictly causal descending rank by as-of `adv_usd`
        order = np.argsort(-adv_pad, kind="mergesort")
        ranked_cols = valid_idx[order]
        core_mask[t, ranked_cols[: int(core_k)]] = True
        if ranked_cols.size > int(core_k):
            tail_mask[t, ranked_cols[int(core_k) :]] = True

    return {
        "core_k": int(core_k),
        "all_universe": _compute_stratum_prediction_stats(yp_r, yp_c, yt, v_all, intra_mask),
        "top_64_core": _compute_stratum_prediction_stats(yp_r, yp_c, yt, core_mask, intra_mask),
        "rank_65_256_tail": _compute_stratum_prediction_stats(
            yp_r, yp_c, yt, tail_mask, intra_mask
        ),
    }


def score_against_international_sota_bar(
    family: str,
    *,
    rank_ic: float | None,
    icir: float | None,
    oos_r2: float | None,
    real_sr_2x: float | None,
    crps: float | None,
    gp01_passed: bool,
    all_0_femto: bool,
    mem_gate_regime_label: str,
    zero_ulp_off_verified: bool,
) -> dict[str, Any]:
    """Score one standalone family against the exact matched International SOTA Bar (#509/#523)."""
    fam = validate_standalone_family(family)
    bar = INTERNATIONAL_SOTA_BAR
    checks = {
        "rank_ic_gt_0_0439": bool(
            rank_ic is not None and math.isfinite(rank_ic) and rank_ic > bar["rank_ic_min"]
        ),
        "icir_gt_0_300": bool(icir is not None and math.isfinite(icir) and icir > bar["icir_min"]),
        "oos_r2_gt_0_0079": bool(
            oos_r2 is not None and math.isfinite(oos_r2) and oos_r2 > bar["oos_r2_min"]
        ),
        "real_sr_2x_gt_0_909": bool(
            real_sr_2x is not None
            and math.isfinite(real_sr_2x)
            and real_sr_2x > bar["real_sr_2x_min"]
        ),
        "crps_lt_0_00891": bool(
            crps is not None and math.isfinite(crps) and crps < bar["crps_max"]
        ),
        "gp01_active_participation_pass": bool(gp01_passed),
        "cpp20_0_femto_pass": bool(all_0_femto),
        "zero_mem_overfit_underfit_pass": (str(mem_gate_regime_label) == "HEALTHY_GENERALIZATION"),
        "zero_ulp_off_pass": bool(zero_ulp_off_verified),
    }
    return {
        "family": fam,
        "sota_bar_reference": dict(bar),
        "observed": {
            "rank_ic": rank_ic,
            "icir": icir,
            "oos_r2": oos_r2,
            "real_sr_2x": real_sr_2x,
            "crps": crps,
            "gp01_passed": bool(gp01_passed),
            "all_0_femto": bool(all_0_femto),
            "mem_gate_regime_label": str(mem_gate_regime_label),
            "zero_ulp_off_verified": bool(zero_ulp_off_verified),
        },
        "checks": checks,
        "all_sota_gates_passed": all(checks.values()),
    }


def enforce_strict_fp32_runtime_and_vram(
    device_str: str,
    *,
    max_vram_mib: float = DEFAULT_MAX_VRAM_MIB,
) -> tuple[Any, dict[str, Any]]:
    """Enforce strict IEEE-754 FP32 (`#1934`), deterministic CUDA ops, & Blackwell VRAM cap."""
    # W3-LIVE-DET-1: configure deterministic cuBLAS workspace BEFORE CUDA initialization so
    # CUDA scatter_add_ & cuBLAS GEMMs produce literal 0-XOR repeatability across all 5 families.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    dev = torch.device(device_str)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "STRICT_DEVICE_NO_FALLBACK: --device cuda requested, but CUDA is unavailable "
            "(silent CPU fallback is forbidden)."
        )
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    info: dict[str, Any] = {
        "device": str(dev),
        "torch_version": str(torch.__version__),
        "float32_matmul_precision": "highest",
        "allow_tf32_matmul": False,
        "allow_tf32_cudnn": False,
        "autocast_enabled": False,
        "deterministic_algorithms": True,
        "cublas_workspace_config": str(os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")),
        "max_vram_mib": float(max_vram_mib),
    }
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        cc = (int(props.major), int(props.minor))
        info["gpu_name"] = str(props.name)
        info["compute_capability"] = f"sm_{cc[0]}{cc[1]}"
        info["total_vram_mib"] = round(float(props.total_memory) / (1024.0 * 1024.0), 2)
        # Allow Blackwell sm_120 (RTX 5050 / PRO 6000), sm_121 (DGX Spark), sm_100 (B200)
        if cc not in ((12, 0), (12, 1), (10, 0)):
            raise RuntimeError(
                f"BLACKWELL_ONLY_POLICY_VIOLATION: expected sm_120/sm_121/sm_100, "
                f"got sm_{cc[0]}{cc[1]} ({props.name})"
            )
        reserved_mib = float(torch.cuda.memory_reserved(dev)) / (1024.0 * 1024.0)
        if reserved_mib > float(max_vram_mib):
            raise RuntimeError(
                f"VRAM_CEILING_EXCEEDED: reserved={reserved_mib:.2f} MiB > {max_vram_mib:.2f} MiB"
            )
        info["initial_reserved_mib"] = round(reserved_mib, 2)
    return dev, info


def check_vram_ceiling_mib(device: Any, max_vram_mib: float, *, tag: str = "") -> float:
    """Verify CUDA reserved VRAM stays strictly `<= max_vram_mib` (`5,400 MiB` cap)."""
    import torch

    if device.type != "cuda":
        return 0.0
    reserved_mib = float(torch.cuda.memory_reserved(device)) / (1024.0 * 1024.0)
    if reserved_mib > float(max_vram_mib):
        raise RuntimeError(
            f"VRAM_CEILING_EXCEEDED [{tag}]: reserved={reserved_mib:.2f} MiB > "
            f"{max_vram_mib:.2f} MiB"
        )
    return round(reserved_mib, 2)


def _cs_zscore_masked_fp64(arr_tn: Any, valid_tn: Any, *, np_mod: Any) -> Any:
    """Strictly within-session cross-sectional z-score in FP64 (zero cross-day bleed)."""
    out = np_mod.zeros_like(arr_tn, dtype=np_mod.float64)
    for t in range(int(arr_tn.shape[0])):
        ok = valid_tn[t] & np_mod.isfinite(arr_tn[t])
        cnt = int(np_mod.sum(ok))
        if cnt < 3:
            continue
        vals = arr_tn[t, ok]
        mu = float(np_mod.mean(vals))
        sd = float(np_mod.std(vals, ddof=1))
        if sd > 1e-12:
            out[t, ok] = np_mod.clip((vals - mu) / sd, -6.0, 6.0)
    return out


def _compute_causal_dds_vol_clock_ohlc(
    open_adj: Any,
    high_adj: Any,
    low_adj: Any,
    close_adj: Any,
    active_mask: Any,
    *,
    np_mod: Any,
    session_days: Sequence[int] | None = None,
    ewma_halflife: float = 10.0,
    sigma_floor: float = 0.005,
    sigma_cap: float = 0.25,
) -> tuple[Any, Any]:
    """Side-effect-free pure-NumPy causal DDS vol clock (`t-1` Garman-Klass EWMA, W3-AUD-5).

    Strictly causal: `sigma_hat[t]` uses ONLY OHLCV bars `<= t-1` (lagged 1 session), resets
    `ewma_v` across any `> 30`-day calendar gap (e.g. `2005 -> 2010` reserve gap, W3-R2-2),
    and performs `0` environment mutations (never touches CUDA env!).
    """
    t_len, n_u = close_adj.shape
    eps = 1e-8
    ok = (
        active_mask
        & np_mod.isfinite(open_adj)
        & (open_adj > eps)
        & np_mod.isfinite(high_adj)
        & (high_adj > eps)
        & np_mod.isfinite(low_adj)
        & (low_adj > eps)
        & np_mod.isfinite(close_adj)
        & (close_adj > eps)
    )
    with np_mod.errstate(all="ignore"):
        hl = np_mod.where(
            ok,
            np_mod.log(np_mod.maximum(high_adj / np_mod.maximum(low_adj, eps), 1.0)),
            0.0,
        )
        co = np_mod.where(
            ok,
            np_mod.log(np_mod.maximum(close_adj, eps) / np_mod.maximum(open_adj, eps)),
            0.0,
        )
        gk_var = np_mod.maximum(
            0.5 * (hl * hl) - (2.0 * math.log(2.0) - 1.0) * (co * co),
            0.0,
        )
        gk_var = np_mod.where(
            ok & np_mod.isfinite(gk_var), np_mod.clip(gk_var, 0.0, 0.25), np_mod.nan
        )

    lam = math.exp(-math.log(2.0) / max(float(ewma_halflife), 1.0))
    one_m = 1.0 - lam
    init_var = 0.015 * 0.015
    sigma_hat = np_mod.full((t_len, n_u), 0.015, dtype=np_mod.float64)
    ewma_v = np_mod.full((n_u,), init_var, dtype=np_mod.float64)
    for t in range(t_len):
        # Reset EWMA variance across >30d gaps (e.g. 2005 -> 2010 reserve gap, W3-R2-2)
        if (
            session_days is not None
            and t > 0
            and (int(session_days[t]) - int(session_days[t - 1]) > 30)
        ):
            ewma_v = np_mod.full((n_u,), init_var, dtype=np_mod.float64)
        # Predict at session `t` strictly from `<= t-1` EWMA variance!
        sigma_hat[t] = np_mod.clip(
            np_mod.sqrt(np_mod.maximum(ewma_v, 1e-10)), sigma_floor, sigma_cap
        )
        obs_v = gk_var[t]
        obs_ok = np_mod.isfinite(obs_v)
        ewma_v = np_mod.where(obs_ok, lam * ewma_v + one_m * obs_v, ewma_v)

    ref_var = 0.015 * 0.015
    dt_dds = np_mod.clip((sigma_hat * sigma_hat) / ref_var, 0.25, 4.0)
    return sigma_hat, dt_dds


def _compute_true_483_m4_m5_m3_features(
    sealed_root: Path,
    market: str,
    ordered_sessions: Sequence[Mapping[str, Any]],
    *,
    np_mod: Any,
) -> tuple[dict[int, Any], dict[int, Any]]:
    """Compute TRUE `#483` M4/M5 (Channel A, 4 cols) & M3 (Channel B, 2 cols) from real OHLCV.

    Strictly causal (`<= t`), reads ONLY rows `<= DEV_END_DAY` and skips `2006-2009` reserve
    with explicit rolling reset across any gap > 30 days (W3-AUD-10, W3-AUD-12).
    """
    p_dir = sealed_root / f"dataset_v14_complete/panels/{market}"
    epochs = np_mod.asarray(
        np_mod.load(p_dir / "session_epochs.npy", mmap_mode="r"), dtype=np_mod.int64
    )
    if int(epochs.max()) >= MODE_B_EPOCH_DAY:
        raise RuntimeError(f"MODE_B_SEAL_BREACH in {p_dir}: max={int(epochs.max())}")

    ep_to_row = {int(e): i for i, e in enumerate(epochs.tolist())}
    sess_days = [int(s["day_int"]) for s in ordered_sessions]
    row_idx = np_mod.array([ep_to_row[d] for d in sess_days], dtype=np_mod.int64)
    uniq_uids = sorted(
        {
            int(u)
            for s in ordered_sessions
            for u in s["asset_ids"].detach().cpu().numpy().reshape(-1).tolist()
            if int(u) > 0
        }
    )
    # In `panels/{US,CN}`, `asset_ids` are 1-based (`col + 1`)
    col_idx = np_mod.array([u - 1 for u in uniq_uids], dtype=np_mod.int64)
    uid_to_u = {u: i for i, u in enumerate(uniq_uids)}

    op = np_mod.asarray(
        np_mod.load(p_dir / "open_adj.npy", mmap_mode="r")[row_idx][:, col_idx],
        dtype=np_mod.float64,
    )
    hi = np_mod.asarray(
        np_mod.load(p_dir / "high_adj.npy", mmap_mode="r")[row_idx][:, col_idx],
        dtype=np_mod.float64,
    )
    lo = np_mod.asarray(
        np_mod.load(p_dir / "low_adj.npy", mmap_mode="r")[row_idx][:, col_idx],
        dtype=np_mod.float64,
    )
    cl = np_mod.asarray(
        np_mod.load(p_dir / "close_adj.npy", mmap_mode="r")[row_idx][:, col_idx],
        dtype=np_mod.float64,
    )
    act = np_mod.asarray(
        np_mod.load(p_dir / "active_mask.npy", mmap_mode="r")[row_idx][:, col_idx],
        dtype=bool,
    )

    t_len, n_u = cl.shape
    eps = 1e-8
    valid = act & np_mod.isfinite(cl) & (cl > eps) & np_mod.isfinite(op) & (op > eps)

    # Identify contiguous segments separated by > 30 calendar days (e.g. 2005 -> 2010 reserve gap)
    seg_starts: list[int] = [0]
    for t in range(1, t_len):
        if sess_days[t] - sess_days[t - 1] > 30:
            seg_starts.append(t)
    seg_bounds = [
        (seg_starts[i], seg_starts[i + 1] if i + 1 < len(seg_starts) else t_len)
        for i in range(len(seg_starts))
    ]

    mom_252_21 = np_mod.full((t_len, n_u), np_mod.nan, dtype=np_mod.float64)
    dist_52w_hi = np_mod.full((t_len, n_u), np_mod.nan, dtype=np_mod.float64)
    mkt_beta_63 = np_mod.full((t_len, n_u), np_mod.nan, dtype=np_mod.float64)
    idio_rev_5d = np_mod.full((t_len, n_u), np_mod.nan, dtype=np_mod.float64)
    gk_vol_21 = np_mod.full((t_len, n_u), np_mod.nan, dtype=np_mod.float64)
    gk_vs_c2c_21 = np_mod.full((t_len, n_u), np_mod.nan, dtype=np_mod.float64)

    for s0, s1 in seg_bounds:
        seg_len = s1 - s0
        if seg_len < 2:
            continue
        c_seg = cl[s0:s1]
        h_seg = hi[s0:s1]
        l_seg = lo[s0:s1]
        o_seg = op[s0:s1]
        v_seg = valid[s0:s1]

        r1 = np_mod.full_like(c_seg, np_mod.nan)
        with np_mod.errstate(all="ignore"):
            r1[1:] = np_mod.where(
                v_seg[1:] & v_seg[:-1],
                np_mod.clip(np_mod.log(c_seg[1:] / np_mod.maximum(c_seg[:-1], eps)), -0.5, 0.5),
                np_mod.nan,
            )
            hl = np_mod.where(
                v_seg,
                np_mod.log(np_mod.maximum(h_seg / np_mod.maximum(l_seg, eps), 1.0)),
                np_mod.nan,
            )
            co = np_mod.where(
                v_seg,
                np_mod.log(np_mod.maximum(c_seg, eps) / np_mod.maximum(o_seg, eps)),
                np_mod.nan,
            )
            gk_daily = np_mod.maximum(0.5 * hl * hl - (2.0 * math.log(2.0) - 1.0) * co * co, 0.0)
            ok_r1 = np_mod.isfinite(r1)
            cnt_r1 = np_mod.sum(ok_r1, axis=1)
            mkt_r = np_mod.where(
                cnt_r1 > 0,
                np_mod.sum(np_mod.where(ok_r1, r1, 0.0), axis=1) / np_mod.maximum(cnt_r1, 1.0),
                0.0,
            )

        for t_loc in range(seg_len):
            t_glob = s0 + t_loc
            # 1) M4: 252d-skip-21d log momentum & distance to trailing 252d high
            if t_loc >= 252:
                c_21 = c_seg[t_loc - 21]
                c_252 = c_seg[t_loc - 252]
                ok_m = v_seg[t_loc - 21] & v_seg[t_loc - 252]
                with np_mod.errstate(all="ignore"):
                    mom_252_21[t_glob] = np_mod.where(
                        ok_m,
                        np_mod.clip(np_mod.log(c_21 / np_mod.maximum(c_252, eps)), -2.5, 2.5),
                        np_mod.nan,
                    )
            w_hi_st = max(0, t_loc - 251)
            with np_mod.errstate(all="ignore"):
                h_win = h_seg[w_hi_st : t_loc + 1]
                h_ok = v_seg[w_hi_st : t_loc + 1] & np_mod.isfinite(h_win)
                has_h = np_mod.any(h_ok, axis=0)
                hi_252 = np_mod.where(
                    has_h,
                    np_mod.max(np_mod.where(h_ok, h_win, -np_mod.inf), axis=0),
                    np_mod.nan,
                )
                dist_52w_hi[t_glob] = np_mod.where(
                    v_seg[t_loc] & np_mod.isfinite(hi_252) & (hi_252 > eps),
                    np_mod.clip(c_seg[t_loc] / np_mod.maximum(hi_252, eps) - 1.0, -0.95, 0.25),
                    np_mod.nan,
                )

            # 2) M5: 63d causal market beta & 5d idiosyncratic reversal
            if t_loc >= 20:
                wb_st = max(1, t_loc - 62)
                y_w = r1[wb_st : t_loc + 1]
                x_w = mkt_r[wb_st : t_loc + 1][:, None]
                ok_b = np_mod.isfinite(y_w)
                cnt_b = np_mod.sum(ok_b, axis=0)
                mx = np_mod.sum(np_mod.where(ok_b, x_w, 0.0), axis=0) / np_mod.maximum(cnt_b, 1.0)
                my = np_mod.sum(np_mod.where(ok_b, y_w, 0.0), axis=0) / np_mod.maximum(cnt_b, 1.0)
                dx = np_mod.where(ok_b, x_w - mx[None, :], 0.0)
                dy = np_mod.where(ok_b, y_w - my[None, :], 0.0)
                var_x = np_mod.sum(dx * dx, axis=0)
                cov_xy = np_mod.sum(dx * dy, axis=0)
                beta_t = np_mod.where(
                    (cnt_b >= 20) & (var_x > 1e-10),
                    np_mod.clip(cov_xy / np_mod.maximum(var_x, 1e-10), -2.0, 4.0),
                    1.0,
                )
                mkt_beta_63[t_glob] = np_mod.where(v_seg[t_loc], beta_t, np_mod.nan)
                if t_loc >= 5:
                    y5 = r1[t_loc - 4 : t_loc + 1]
                    x5 = mkt_r[t_loc - 4 : t_loc + 1][:, None]
                    ok5 = np_mod.isfinite(y5)
                    r5_id = np_mod.sum(np_mod.where(ok5, y5 - beta_t[None, :] * x5, 0.0), axis=0)
                    idio_rev_5d[t_glob] = np_mod.where(
                        v_seg[t_loc] & (np_mod.sum(ok5, axis=0) >= 3),
                        np_mod.clip(-r5_id, -0.5, 0.5),
                        np_mod.nan,
                    )

            # 3) M3: 21d Garman-Klass vol & GK-vs-C2C vol ratio
            if t_loc >= 10:
                wv_st = max(1, t_loc - 20)
                gk_w = gk_daily[wv_st : t_loc + 1]
                r_w = r1[wv_st : t_loc + 1]
                with np_mod.errstate(all="ignore"):
                    ok_gk = np_mod.isfinite(gk_w)
                    cnt_gk = np_mod.sum(ok_gk, axis=0)
                    gk_m = np_mod.where(
                        cnt_gk > 0,
                        np_mod.sum(np_mod.where(ok_gk, gk_w, 0.0), axis=0)
                        / np_mod.maximum(cnt_gk, 1.0),
                        np_mod.nan,
                    )
                    r2_w = r_w * r_w
                    ok_r2 = np_mod.isfinite(r2_w)
                    cnt_r2 = np_mod.sum(ok_r2, axis=0)
                    r2_m = np_mod.where(
                        cnt_r2 > 0,
                        np_mod.sum(np_mod.where(ok_r2, r2_w, 0.0), axis=0)
                        / np_mod.maximum(cnt_r2, 1.0),
                        np_mod.nan,
                    )
                    gkv = np_mod.sqrt(np_mod.maximum(gk_m, 0.0))
                    c2cv = np_mod.sqrt(np_mod.maximum(r2_m, 0.0))
                    gk_vol_21[t_glob] = np_mod.where(
                        v_seg[t_loc] & np_mod.isfinite(gkv),
                        np_mod.clip(gkv, 0.0, 0.5),
                        np_mod.nan,
                    )
                    gk_vs_c2c_21[t_glob] = np_mod.where(
                        v_seg[t_loc] & np_mod.isfinite(gkv) & np_mod.isfinite(c2cv) & (c2cv > 1e-5),
                        np_mod.clip(
                            np_mod.log(np_mod.maximum(gkv, 1e-5) / np_mod.maximum(c2cv, 1e-5)),
                            -2.5,
                            2.5,
                        ),
                        np_mod.nan,
                    )

    # Cross-sectionally z-score Channel A & B features strictly within each session `t`
    ch_a_stack = np_mod.stack(
        [
            _cs_zscore_masked_fp64(mom_252_21, valid, np_mod=np_mod),
            _cs_zscore_masked_fp64(dist_52w_hi, valid, np_mod=np_mod),
            _cs_zscore_masked_fp64(mkt_beta_63, valid, np_mod=np_mod),
            _cs_zscore_masked_fp64(idio_rev_5d, valid, np_mod=np_mod),
        ],
        axis=-1,
    ).astype(np_mod.float32)
    ch_b_stack = np_mod.stack(
        [
            _cs_zscore_masked_fp64(gk_vol_21, valid, np_mod=np_mod),
            _cs_zscore_masked_fp64(gk_vs_c2c_21, valid, np_mod=np_mod),
        ],
        axis=-1,
    ).astype(np_mod.float32)

    m45_by_day: dict[int, Any] = {}
    m3_by_day: dict[int, Any] = {}
    for t, sess in enumerate(ordered_sessions):
        d = int(sess["day_int"])
        aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
        fa = np_mod.zeros((len(aids), 4), dtype=np_mod.float32)
        fb = np_mod.zeros((len(aids), 2), dtype=np_mod.float32)
        for j, u in enumerate(aids.tolist()):
            idx_u = uid_to_u.get(int(u))
            if idx_u is not None:
                fa[j] = ch_a_stack[t, idx_u]
                fb[j] = ch_b_stack[t, idx_u]
        m45_by_day[d] = fa
        m3_by_day[d] = fb
    return m45_by_day, m3_by_day


def _load_mode_a_discovery_splits(cfg: Wave3CampaignConfig) -> dict[str, Any]:
    """Load strictly Mode-A discovery sessions (`US <= 18627`, ZERO `2006-2009` rolling touch).

    - Loads `2010..2020` (`min_day=14610, max_day=18627`) and (only when `--max-train-sessions 0`
      or `> 1700`) separately loads `2000..2005` (`max_day=13148`) so `2006-2009` reserve rows
      NEVER enter any rolling window (`W3-AUD-12`).
    - When `--ssl-epochs > 0` and `--w-pre2000 > 0`, loads real pre-2000 DS1 sessions strictly for
      Stage-1 SSL (`include_century=True, max_day=DS1_PRE2000_END_DAY`, `W3-AUD-6`).
    - Derives intraday/vol-overlay cutoffs strictly from actual post-purge splits (`W3-AUD-9`).
    """
    import numpy as np
    import torch

    camp = load_v15_module("run_phase2_5family_campaign")
    loader = camp.ModeASealedCorpusLoader(verify_sha256=False)
    mkt_u = str(cfg.market).strip().upper()
    req_breadth = int(cfg.layer0.breadth)
    panel_total_assets = int(MARKET_UNIVERSE_CAP.get(mkt_u, 15300))
    panel_max_active_dev = panel_total_assets
    panel_min_active_dev = panel_total_assets

    # Disjoint post-2009 load (zero 2006-2009 reserve touch in rolling features!)
    if mkt_u == "CRYPTO":
        if cfg.layer0.ssl_epochs > 0 and cfg.layer0.w_pre2000 > 0.0:
            raise RuntimeError(
                "DS1_PRE2000_UNAVAILABLE_FOR_CRYPTO: century_purified only exists for US and CN; "
                "set w_pre2000=0.0 for CRYPTO."
            )
        sessions_post2009 = loader._load_session_store(
            "dataset_v14_complete/store/CRYPTO/modern",
            market="CRYPTO",
            max_assets=req_breadth,
            min_day=POST_RESERVE_2010_START_DAY,
            max_day=DEV_END_DAY,
            max_sessions=0,
            include_real_price_tape=True,
            dedup_campaign_features=True,
        )
        sessions_pre2006: list[dict[str, Any]] = []
    else:
        p_dir_meta = cfg.sealed_root / f"dataset_v14_complete/panels/{mkt_u}"
        if (p_dir_meta / "active_mask.npy").is_file() and (
            p_dir_meta / "session_epochs.npy"
        ).is_file():
            ep_meta = np.asarray(
                np.load(p_dir_meta / "session_epochs.npy", mmap_mode="r"), dtype=np.int64
            )
            act_meta = np.load(p_dir_meta / "active_mask.npy", mmap_mode="r")
            panel_total_assets = (
                int(act_meta.shape[1]) if act_meta.ndim == 2 else panel_total_assets
            )
            dev_rows_m = np.nonzero((ep_meta >= DEV_START_DAY) & (ep_meta <= DEV_END_DAY))[0]
            if dev_rows_m.size > 0 and act_meta.ndim == 2:
                inv_p = p_dir_meta / "is_investable_liq.npy"
                if inv_p.is_file():
                    inv_meta = np.load(inv_p, mmap_mode="r")
                    dev_act_cnts = (
                        np.asarray(act_meta[dev_rows_m], dtype=bool)
                        & np.asarray(inv_meta[dev_rows_m], dtype=bool)
                    ).sum(axis=1)
                else:
                    dev_act_cnts = np.asarray(act_meta[dev_rows_m], dtype=bool).sum(axis=1)
                panel_max_active_dev = int(dev_act_cnts.max()) if dev_act_cnts.size > 0 else 0
                panel_min_active_dev = int(dev_act_cnts.min()) if dev_act_cnts.size > 0 else 0
        sessions_post2009 = loader._load_flat_panel_market(
            mkt_u,
            max_assets=req_breadth,
            min_day=POST_RESERVE_2010_START_DAY,
            max_day=DEV_END_DAY,
            max_sessions=0,
            use_physics_v4_causal_8d=True,
            include_ssl_vol_liq_targets=True,
            include_real_price_tape=True,
            dedup_campaign_features=True,
        )
        need_pre2006 = cfg.max_train_sessions == 0 or cfg.max_train_sessions > 1650
        sessions_pre2006 = []
        if need_pre2006:
            sessions_pre2006 = loader._load_flat_panel_market(
                mkt_u,
                max_assets=req_breadth,
                min_day=None,
                max_day=RESERVE_2006_START_DAY - 1,
                max_sessions=0,
                use_physics_v4_causal_8d=True,
                include_ssl_vol_liq_targets=True,
                include_real_price_tape=True,
                dedup_campaign_features=True,
            )

    filtered = sorted(sessions_pre2006 + sessions_post2009, key=lambda s: int(s["day_int"]))
    for sess in filtered:
        d = int(sess["day_int"])
        if d >= MODE_B_EPOCH_DAY:
            raise RuntimeError(f"MODE_B_SEAL_BREACH: day_int={d} >= {MODE_B_EPOCH_DAY}")
        if d > DEV_END_DAY:
            raise RuntimeError(f"EVAL_2021_2023_PEEK_BLOCKED: day_int={d} > {DEV_END_DAY}")
        if RESERVE_2006_START_DAY <= d <= RESERVE_2009_END_DAY:
            raise RuntimeError(f"RESERVE_2006_2009_BREACH: day_int={d}")
    if len(filtered) < 80:
        raise RuntimeError(f"Insufficient discovery sessions: {len(filtered)}")

    # Stamp true causal calendar gap `session_dt_days` as FP32 Tensor (W3-AUD-7 for F2/F4)
    for idx_s, sess in enumerate(filtered):
        if idx_s == 0:
            dt_d = 1.0
        else:
            raw_gap = int(sess["day_int"]) - int(filtered[idx_s - 1]["day_int"])
            # Cap gap across 2005->2010 reserve jump cleanly to 1.0 (fresh segment start)
            dt_d = 1.0 if raw_gap > 30 else float(max(1, raw_gap))
        sess["session_dt_days"] = torch.tensor(float(dt_d), dtype=torch.float32)

    # Split strictly with `>= purge_days` trading-session gaps at ALL boundaries
    eff_purge = max(int(cfg.purge_days), 5)
    dev_idx = [
        i for i, s in enumerate(filtered) if DEV_START_DAY <= int(s["day_int"]) <= DEV_END_DAY
    ]
    if len(dev_idx) < 20:
        raise RuntimeError(f"Insufficient DEV 2018-2020 sessions: {len(dev_idx)}")
    dev_sessions = filtered[dev_idx[0] : dev_idx[-1] + 1]

    pre_dev_last = dev_idx[0] - 1 - eff_purge
    if pre_dev_last < 60 + 2 * eff_purge:
        raise RuntimeError(f"Insufficient pre-DEV sessions: {pre_dev_last + 1}")
    if mkt_u in ("CN", "CRYPTO"):
        # CN (244 trading days/yr in 2017 due to CNY/Golden Week) and CRYPTO (365d/yr) both anchor
        # TRAIN strictly <= 17149 and split post-purge 2017 into cal_stage2 / cal_rl so every
        # Mode-A temporal seal (train <= 17149, cal/dev in [17150, 18627]) holds while keeping US
        # 0-ULP bit-identical on the else branch!
        tr_idx_all = [i for i in range(pre_dev_last + 1) if int(filtered[i]["day_int"]) <= 17149]
        if len(tr_idx_all) < 40:
            raise RuntimeError(f"Insufficient {mkt_u} TRAIN sessions (<= 17149): {len(tr_idx_all)}")
        tr_last_idx = tr_idx_all[-1]
        cal_start_idx = tr_last_idx + 1 + eff_purge
        n_cal_tot = pre_dev_last - cal_start_idx + 1
        if n_cal_tot < 24 + eff_purge:
            raise RuntimeError(f"Insufficient {mkt_u} CAL sessions: {n_cal_tot}")
        n_cal_usable = n_cal_tot - eff_purge
        n_c2 = n_cal_usable // 2
        c2_end_idx = cal_start_idx + n_c2 - 1
        crl_start_idx = c2_end_idx + 1 + eff_purge
        cal_stage2 = filtered[cal_start_idx : c2_end_idx + 1]
        cal_rl = filtered[crl_start_idx : pre_dev_last + 1]
        train_pool = filtered[: tr_last_idx + 1]
    else:
        pre_dev_count = pre_dev_last + 1
        n_cal_tot = max(24 + eff_purge, min(252, int(round(0.22 * pre_dev_count))))
        cal_start_idx = pre_dev_last - n_cal_tot + 1
        n_cal_usable = n_cal_tot - eff_purge
        n_c2 = n_cal_usable // 2
        c2_end_idx = cal_start_idx + n_c2 - 1
        crl_start_idx = c2_end_idx + 1 + eff_purge

        cal_stage2 = filtered[cal_start_idx : c2_end_idx + 1]
        cal_rl = filtered[crl_start_idx : pre_dev_last + 1]
        tr_last_idx = cal_start_idx - 1 - eff_purge
        train_pool = filtered[: tr_last_idx + 1]
    train_sessions = (
        train_pool[-int(cfg.max_train_sessions) :]
        if (cfg.max_train_sessions > 0 and len(train_pool) > int(cfg.max_train_sessions))
        else train_pool
    )

    split_map = {
        "train": train_sessions,
        "cal_stage2": cal_stage2,
        "cal_rl": cal_rl,
        "dev": dev_sessions,
    }
    ordered_names = ("train", "cal_stage2", "cal_rl", "dev")
    for idx_s in range(len(ordered_names) - 1):
        sa = split_map[ordered_names[idx_s]]
        sb = split_map[ordered_names[idx_s + 1]]
        if int(sa[-1]["day_int"]) >= int(sb[0]["day_int"]):
            raise RuntimeError(
                f"SPLIT_OVERLAP: {ordered_names[idx_s]} max={int(sa[-1]['day_int'])} >= "
                f"{ordered_names[idx_s + 1]} min={int(sb[0]['day_int'])}"
            )

    # Exact post-purge split day bounds (eliminates W3-AUD-9 late-2016 leak / zero-fill!)
    actual_train_end_day = int(train_sessions[-1]["day_int"])
    actual_cal_start_day = int(cal_stage2[0]["day_int"])
    actual_cal_end_day = int(cal_rl[-1]["day_int"])
    actual_dev_start_day = int(dev_sessions[0]["day_int"])
    actual_dev_end_day = int(dev_sessions[-1]["day_int"])

    enrichment_meta: dict[str, Any] = {
        "intraday10tf_3channel_enabled": bool(cfg.layer0.use_intraday10tf_3channel),
        "symmetric_ohlcv_3channel_enabled": bool(cfg.layer0.use_symmetric_ohlcv_3channel),
        "protected_top_k_ref": cfg.layer0.protected_top_k_ref,
        "ch_a_trunk_adapter_enabled": bool(cfg.layer0.use_ch_a_trunk_adapter),
        "raw_h_o2o_4horizon_enabled": bool(cfg.layer0.use_raw_h_o2o_4horizon),
        "csmfr_ssl_enabled": bool(cfg.layer0.use_csmfr_ssl),
        "kish_stratum_weights_enabled": bool(cfg.layer0.use_kish_stratum_weights),
        "ch_b_first_passage_enabled": bool(cfg.layer0.use_ch_b_first_passage),
        "dds_volclock_enabled": bool(cfg.layer0.use_dds_volclock),
        "prebuilt_scaler_accessed": False,
        "actual_train_end_day": actual_train_end_day,
        "actual_cal_start_day": actual_cal_start_day,
        "actual_cal_end_day": actual_cal_end_day,
        "actual_dev_start_day": actual_dev_start_day,
        "actual_dev_end_day": actual_dev_end_day,
        "channel_a_dim": 0,
        "channel_b_dim": 0,
        "channel_c_dim": 0,
    }
    if cfg.layer0.use_intraday10tf_3channel:
        enrichment_meta.update(
            _attach_zero_leak_3channel_features(
                cfg,
                split_map,
                actual_train_end_day=actual_train_end_day,
                actual_cal_start_day=actual_cal_start_day,
                actual_cal_end_day=actual_cal_end_day,
                actual_dev_start_day=actual_dev_start_day,
                actual_dev_end_day=actual_dev_end_day,
                np_mod=np,
                torch_mod=torch,
            )
        )
    elif cfg.layer0.use_symmetric_ohlcv_3channel:
        enrichment_meta.update(
            _attach_symmetric_ohlcv_3channel_features(
                cfg,
                split_map,
                actual_train_end_day=actual_train_end_day,
                np_mod=np,
                torch_mod=torch,
                contiguous_sessions=filtered if mkt_u == "CRYPTO" else None,
            )
        )
    else:
        # Mandatory startup INV-85-R2 fail-closed certification on real panel cohort + finite check
        sym_mod = load_v15_module("symmetric_ohlcv_3channel_and_inv85")
        ordered_base: list[dict[str, Any]] = []
        for rname in ("train", "cal_stage2", "cal_rl", "dev"):
            ordered_base.extend(split_map[rname])
        for sess in ordered_base:
            if "prices" in sess and not bool(torch.isfinite(sess["prices"]).all().item()):
                raise RuntimeError(
                    f"NON_FINITE_SESSION_PRICES: day_int={sess.get('day_int')} contains NaN/Inf"
                )
        enrichment_meta["inv85_r2_startup_receipt"] = _run_startup_inv85_panel_certification(
            cfg,
            actual_train_end_day=actual_train_end_day,
            include_symmetric_3channel=False,
            sym_mod=sym_mod,
            vol_mod=None,
            np_mod=np,
            fallback_sessions=ordered_base,
            fallback_session_keys=("prices",),
        )

    if cfg.layer0.use_dds_volclock:
        _attach_causal_dds_volclock(
            cfg,
            split_map,
            np_mod=np,
            torch_mod=torch,
            contiguous_sessions=filtered if mkt_u == "CRYPTO" else None,
        )

    if cfg.layer0.use_raw_h_o2o_4horizon or cfg.layer0.use_ch_b_first_passage:
        enrichment_meta.update(
            _attach_raw_h_o2o_and_first_passage_targets(
                cfg,
                split_map,
                actual_train_end_day=actual_train_end_day,
                np_mod=np,
                torch_mod=torch,
                contiguous_sessions=filtered if mkt_u == "CRYPTO" else None,
            )
        )

    # Strictly train-only target return scale `s_train` (FP64)
    y_tr_vals: list[np.ndarray] = []
    for s in train_sessions:
        yr = s["target_returns"].detach().cpu().numpy().astype(np.float64)
        y0 = yr[:, 0] if yr.ndim == 2 else yr.reshape(-1)
        vm = s["target_valid_mask"].detach().cpu().numpy().astype(bool).reshape(-1)
        ok = vm & np.isfinite(y0)
        if bool(np.any(ok)):
            y_tr_vals.append(y0[ok])
    all_y_tr = np.concatenate(y_tr_vals) if y_tr_vals else np.array([0.015], dtype=np.float64)
    s_train = float(np.std(all_y_tr, ddof=1)) if all_y_tr.size > 1 else 0.015
    if not (math.isfinite(s_train) and s_train > 1e-6):
        s_train = 0.015

    # Stage-1 SSL session pool: add REAL pre-2000 DS1 sessions when `--w-pre2000 > 0` (W3-AUD-6!)
    ssl_sessions = list(train_sessions)
    ds1_pre2000_count = 0
    if cfg.layer0.ssl_epochs > 0 and cfg.layer0.w_pre2000 > 0.0:
        if mkt_u == "CRYPTO":
            raise RuntimeError(
                "DS1_PRE2000_UNAVAILABLE_FOR_CRYPTO: century_purified only exists for US and CN; "
                "set w_pre2000=0.0 for CRYPTO."
            )
        ds1_pre = loader.load_market_sessions(
            mkt_u,
            max_assets=req_breadth,
            min_day=None,
            max_day=DS1_PRE2000_END_DAY,
            max_sessions=min(1008, len(train_sessions)),
            include_century=True,
            use_physics_v4_causal_8d=True,
            include_ssl_vol_liq_targets=True,
            include_real_price_tape=False,
            dedup_campaign_features=True,
        )
        ds1_pre = [s for s in ds1_pre if int(s["day_int"]) <= DS1_PRE2000_END_DAY]
        if not ds1_pre:
            raise RuntimeError(
                "DS1_PRE2000_EMPTY (W3-AUD-6): --w-pre2000 > 0 requested, but 0 pre-2000 "
                f"DS1 sessions were loaded from century_purified/{cfg.market}."
            )
        for idx_p, s_p in enumerate(ds1_pre):
            dt_p = (
                1.0
                if idx_p == 0
                else float(
                    max(
                        1,
                        min(30, int(s_p["day_int"]) - int(ds1_pre[idx_p - 1]["day_int"])),
                    )
                )
            )
            s_p["session_dt_days"] = torch.tensor(dt_p, dtype=torch.float32)
            # Attach strictly Mode-A (<= 1999-12-31) next-session vol/liq SSL observables on
            # century_purified sessions so predictive_vol_liq_ssl_loss fires on DS1 too!
            if "ssl_next_valid_mask" not in s_p:
                a_cur = s_p["asset_ids"].detach().cpu().numpy().astype(np.int64).reshape(-1)
                n_c = int(a_cur.shape[0])
                nh = np.full((n_c,), np.nan, dtype=np.float32)
                nl = np.full((n_c,), np.nan, dtype=np.float32)
                ndv = np.full((n_c,), np.nan, dtype=np.float32)
                svm = np.zeros((n_c,), dtype=bool)
                if (
                    idx_p + 1 < len(ds1_pre)
                    and int(ds1_pre[idx_p + 1]["day_int"]) <= DS1_PRE2000_END_DAY
                ):
                    s_nx = ds1_pre[idx_p + 1]
                    a_nx = s_nx["asset_ids"].detach().cpu().numpy().astype(np.int64).reshape(-1)
                    c_nx = s_nx["close_px"].detach().cpu().numpy().astype(np.float64).reshape(-1)
                    rv_nx = (
                        s_nx["realized_vol"].detach().cpu().numpy().astype(np.float64).reshape(-1)
                    )
                    adv_nx = s_nx["adv_usd"].detach().cpu().numpy().astype(np.float64).reshape(-1)
                    nx_map = {int(u): k for k, u in enumerate(a_nx.tolist())}
                    for j_c, u_c in enumerate(a_cur.tolist()):
                        k_nx = nx_map.get(int(u_c))
                        if (
                            k_nx is not None
                            and math.isfinite(float(c_nx[k_nx]))
                            and float(c_nx[k_nx]) > 1e-8
                        ):
                            rv_v = max(1e-4, min(0.5, float(rv_nx[k_nx])))
                            nh[j_c] = np.float32(float(c_nx[k_nx]) * math.exp(rv_v))
                            nl[j_c] = np.float32(float(c_nx[k_nx]) * math.exp(-rv_v))
                            ndv[j_c] = np.float32(max(1e4, float(adv_nx[k_nx])))
                            svm[j_c] = True
                s_p["ssl_next_high"] = torch.from_numpy(nh)
                s_p["ssl_next_low"] = torch.from_numpy(nl)
                s_p["ssl_next_dv"] = torch.from_numpy(ndv)
                s_p["ssl_next_valid_mask"] = torch.from_numpy(svm)
        ds1_pre2000_count = len(ds1_pre)
        ssl_sessions = ds1_pre + list(train_sessions)

    # Optional `--ssl-max-sessions` cap (W3-PERF-3) preserving DS1/DS2 era proportionality
    if int(cfg.layer0.ssl_max_sessions) > 0 and len(ssl_sessions) > int(
        cfg.layer0.ssl_max_sessions
    ):
        cap_n = int(cfg.layer0.ssl_max_sessions)
        ds1_part = [s for s in ssl_sessions if int(s["day_int"]) <= DS1_PRE2000_END_DAY]
        ds2_part = [s for s in ssl_sessions if int(s["day_int"]) > DS1_PRE2000_END_DAY]
        if ds1_part and ds2_part and cfg.layer0.w_pre2000 > 0.0:
            n_ds1_keep = min(len(ds1_part), max(1, cap_n // 2))
            n_ds2_keep = min(len(ds2_part), max(1, cap_n - n_ds1_keep))
            n_ds1_keep = min(len(ds1_part), cap_n - n_ds2_keep)
            ssl_sessions = ds1_part[-n_ds1_keep:] + ds2_part[-n_ds2_keep:]
            ds1_pre2000_count = n_ds1_keep
        else:
            ssl_sessions = ssl_sessions[-cap_n:]
            ds1_pre2000_count = sum(
                1 for s in ssl_sessions if int(s["day_int"]) <= DS1_PRE2000_END_DAY
            )

    ssl_session_weights = _compute_era_equalized_ssl_weights(
        ssl_sessions, w_pre2000=float(cfg.layer0.w_pre2000)
    )
    all_loaded_for_meta = (
        list(ssl_sessions)
        + list(train_sessions)
        + list(cal_stage2)
        + list(cal_rl)
        + list(dev_sessions)
    )
    active_fm8_codes = _extract_active_fm8_codes(
        all_loaded_for_meta, default_fm8=MARKET_DEFAULT_FM8.get(mkt_u, 17)
    )
    u_cap_m = int(MARKET_UNIVERSE_CAP.get(mkt_u, 15300))
    titans_table_cap = min(
        _compute_titans_table_cap(all_loaded_for_meta, breadth=req_breadth),
        u_cap_m,
    )

    return {
        "splits": split_map,
        "ssl_sessions": ssl_sessions,
        "ds1_pre2000_ssl_count": ds1_pre2000_count,
        "s_train": s_train,
        "ssl_session_weights": ssl_session_weights,
        "active_fm8_codes": active_fm8_codes,
        "titans_table_cap": titans_table_cap,
        "max_day_loaded": actual_dev_end_day,
        "loaded_market": mkt_u,
        "loaded_source_relpath": MARKET_STORAGE_RELPATH.get(
            mkt_u, f"dataset_v14_complete/panels/{mkt_u}"
        ),
        "panel_total_assets": panel_total_assets,
        "panel_max_active_dev": panel_max_active_dev,
        "panel_min_active_dev": panel_min_active_dev,
        "enrichment_meta": enrichment_meta,
    }


def _compute_era_equalized_ssl_weights(
    ssl_sessions: Sequence[Mapping[str, Any]],
    *,
    w_pre2000: float,
) -> list[float]:
    """Session-equalized DS1 donor weights keeping constant Hessian mass (`#474` ERA-AUD-1)."""
    n_tot = len(ssl_sessions)
    if n_tot == 0:
        return []
    is_pre2000 = [int(s["day_int"]) <= DS1_PRE2000_END_DAY for s in ssl_sessions]
    n_ds1 = sum(1 for flag in is_pre2000 if flag)
    n_ds2 = n_tot - n_ds1
    if n_ds1 == 0 or n_ds2 == 0 or w_pre2000 <= 0.0:
        return [0.0 if (flag and w_pre2000 <= 0.0) else 1.0 for flag in is_pre2000]
    w1 = float(n_ds2) * float(w_pre2000) / float(n_ds1)
    w2 = float(n_ds2) * (1.0 - float(w_pre2000)) / float(n_ds2)
    return [w1 if flag else w2 for flag in is_pre2000]


def _attach_zero_leak_3channel_features(
    cfg: Wave3CampaignConfig,
    split_map: Mapping[str, list[dict[str, Any]]],
    *,
    actual_train_end_day: int,
    actual_cal_start_day: int,
    actual_cal_end_day: int,
    actual_dev_start_day: int,
    actual_dev_end_day: int,
    np_mod: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    """Attach strictly zero-leak 3-Channel Intraday-10TF + TRUE `#483` M4/M5/M3 + `#500` Vol.

    Fixes W3-AUD-4 (exact adapter & vol-overlay APIs), W3-AUD-9 (actual split cutoffs),
    and W3-AUD-10 (true `#483` M4/M5/M3 computed from real `panels/US` OHLCV).
    """
    adapter = load_v15_module("v15_decoupled_3channel_intraday10tf_adapter")
    vol_mod = load_v15_module("causal_vol_channel_overlay_f08_f04_f05")
    sym_mod = load_v15_module("symmetric_ohlcv_3channel_and_inv85")

    block_dir = cfg.resolved_intraday_block_dir()
    # P0-SURV-1 Fail-Closed Block (`#637` item 1): uncertified US/CN intraday_10tf_v2 is forbidden!
    if cfg.market in ("US", "CN") and "intraday_10tf_v2" in str(block_dir):
        raise sym_mod.SurvivorshipMissingnessLeakError(
            f"P0-SURV-1 BLOCKED (INV-85-R2): uncertified {cfg.market}/intraday_10tf_v2 at "
            f"{block_dir} has severe survivorship missingness asymmetry (`C` vs `E` / Base vs "
            "Added). Use --use-symmetric-ohlcv-3channel instead."
        )
    adapter.assert_never_loads_prebuilt_scaler(block_dir / "manifest.json")
    extractor = adapter.RawIntraday10tfModeAExtractor(
        block_dir,
        train_end_day=actual_train_end_day,
        cal_start_day=actual_cal_start_day,
        cal_end_day=actual_cal_end_day,
        dev_start_day=actual_dev_start_day,
        dev_end_day=actual_dev_end_day,
        exclude_reserve_2006_2009=True,
        allow_eval_2021_2023=False,
    )

    tr_raw = extractor.extract_role_raw("train")
    cal_raw = extractor.extract_role_raw("cal")
    dev_raw = extractor.extract_role_raw("dev")

    scalers = extractor.fit_train_only_scalers(tr_raw)
    tr_sc = extractor.transform_with_scalers(tr_raw, scalers)
    cal_sc = extractor.transform_with_scalers(cal_raw, scalers)
    dev_sc = extractor.transform_with_scalers(dev_raw, scalers)

    def _index_batch(batch: Any) -> dict[int, tuple[Any, Any, Any, Any]]:
        out: dict[int, tuple[Any, Any, Any, Any]] = {}
        for pos, ep in enumerate(batch.session_epochs.tolist()):
            st = int(batch.session_indptr[pos])
            en = int(batch.session_indptr[pos + 1])
            out[int(ep)] = (
                batch.asset_ids[st:en],
                batch.channel_a[st:en],
                batch.channel_b[st:en],
                batch.channel_c[st:en],
            )
        return out

    indexed_roles = {
        "train": _index_batch(tr_sc),
        "cal": _index_batch(cal_sc),
        "dev": _index_batch(dev_sc),
    }

    ordered_all: list[dict[str, Any]] = []
    for rname in ("train", "cal_stage2", "cal_rl", "dev"):
        ordered_all.extend(split_map[rname])
    all_disc_days = np_mod.array(
        sorted({int(s["day_int"]) for s in ordered_all}), dtype=np_mod.int64
    )

    # Exact `#500` Vol-Channel API (`W3-AUD-4`): sources=("F08","F04","F05"), train_static, kw-only!
    vol_cfg = vol_mod.CausalVolChannelConfig(
        enabled=True,
        sources=("F08", "F04", "F05"),
        scaler_mode="train_static",
    )
    vol_bundle = vol_mod.build_causal_vol_channel_overlay(
        all_disc_days,
        train_end_epoch_day=actual_train_end_day,
        config=vol_cfg,
        dataset_root=cfg.sealed_root,
    )
    vol_by_day: dict[int, Any] = {
        int(d): vol_bundle.features[i].astype(np_mod.float32)
        for i, d in enumerate(all_disc_days.tolist())
    }
    d_vol_overlay = int(vol_bundle.features.shape[1])

    # TRUE `#483` M4/M5 (Channel A, 4 cols) & M3 (Channel B, 2 cols) from real OHLCV (`W3-AUD-10`)
    m45_by_day, m3_by_day = _compute_true_483_m4_m5_m3_features(
        cfg.sealed_root, cfg.market, ordered_all, np_mod=np_mod
    )

    # Exact ticker-verified mapping from 0-based `blocks/{mkt}/intraday_10tf_v2` `asset_ids`
    # to 1-based `panels/{mkt}` session `asset_ids` (`cols + 1`) — prevents silent off-by-1 shift!
    block_aid_to_sess_uid: dict[int, int] | None = None
    btk_path = block_dir / "tickers_subset.json"
    ptk_path = cfg.sealed_root / f"dataset_v14_complete/panels/{cfg.market}/tickers.json"
    if btk_path.is_file() and ptk_path.is_file():
        b_tickers = json.loads(btk_path.read_text(encoding="utf-8"))
        p_tickers = json.loads(ptk_path.read_text(encoding="utf-8"))
        p_uid_by_tk = {str(tk): (col_i + 1) for col_i, tk in enumerate(p_tickers)}
        block_aid_to_sess_uid = {
            b_idx: p_uid_by_tk[str(tk)]
            for b_idx, tk in enumerate(b_tickers)
            if str(tk) in p_uid_by_tk
        }

    dim_a_raw = int(tr_sc.channel_a.shape[1])
    dim_b_raw = int(tr_sc.channel_b.shape[1])
    dim_c_raw = int(tr_sc.channel_c.shape[1])
    # Wave 3B `#603`: append explicit causal `has_intraday_10tf` presence mask bit (`1.0`/`0.0`)
    # to BOTH Channel A & Channel B so missing intraday tickers are NEVER confused with zero signal!
    dim_a_total = dim_a_raw + 4 + 1
    dim_b_total = dim_b_raw + 2 + d_vol_overlay + 1
    matched_rows = 0
    total_rows = 0

    for rname, sess_list in split_map.items():
        idx_map = indexed_roles["cal" if rname.startswith("cal") else rname]
        for sess in sess_list:
            d = int(sess["day_int"])
            aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
            n_a = int(aids.shape[0])
            total_rows += n_a

            xa = np_mod.zeros((n_a, dim_a_total), dtype=np_mod.float32)
            xb = np_mod.zeros((n_a, dim_b_total), dtype=np_mod.float32)
            xc = np_mod.zeros((n_a, dim_c_raw), dtype=np_mod.float32)
            has_intra = np_mod.zeros((n_a,), dtype=bool)

            if d in idx_map:
                b_aids, b_a, b_b, b_c = idx_map[d]
                if block_aid_to_sess_uid is not None:
                    uid_to_pos = {
                        block_aid_to_sess_uid[int(b_aid)]: j
                        for j, b_aid in enumerate(b_aids.tolist())
                        if int(b_aid) in block_aid_to_sess_uid
                    }
                else:
                    # Blocks store 0-based panel cols; panel sessions store 1-based `cols + 1`
                    uid_to_pos = {int(b_aid) + 1: j for j, b_aid in enumerate(b_aids.tolist())}
                for row_i, aid in enumerate(aids.tolist()):
                    pos_j = uid_to_pos.get(int(aid))
                    if pos_j is not None:
                        xa[row_i, :dim_a_raw] = b_a[pos_j]
                        xb[row_i, :dim_b_raw] = b_b[pos_j]
                        xc[row_i, :dim_c_raw] = b_c[pos_j]
                        xa[row_i, dim_a_total - 1] = 1.0
                        xb[row_i, dim_b_total - 1] = 1.0
                        has_intra[row_i] = True
                        matched_rows += 1

            fa_483 = m45_by_day.get(d)
            if fa_483 is not None and int(fa_483.shape[0]) == n_a:
                xa[:, dim_a_raw : dim_a_raw + 4] = fa_483
            fb_483 = m3_by_day.get(d)
            if fb_483 is not None and int(fb_483.shape[0]) == n_a:
                xb[:, dim_b_raw : dim_b_raw + 2] = fb_483
            v_day = vol_by_day.get(d)
            if v_day is not None and d_vol_overlay > 0:
                xb[:, dim_b_raw + 2 : dim_b_raw + 2 + d_vol_overlay] = v_day[None, :]

            sess["channel_a_features"] = torch_mod.from_numpy(xa)
            sess["channel_b_features"] = torch_mod.from_numpy(xb)
            sess["channel_c_features"] = torch_mod.from_numpy(xc)
            sess["has_intraday_10tf_mask"] = torch_mod.from_numpy(has_intra)

    match_rate = float(matched_rows) / float(max(total_rows, 1))
    if matched_rows == 0:
        raise RuntimeError(
            "INTRADAY10TF_ASSET_ID_JOIN_EMPTY: 0 asset rows matched between panels and "
            f"{block_dir} (checked ticker-verified 0-based->1-based UID alignment)."
        )

    # Mandatory startup INV-85-R2 gate on custom override block dirs too (fail-closed!)
    p_meta_path = cfg.sealed_root / f"dataset_v14_complete/panels/{cfg.market}/meta.json"
    base_n_opt: int | None = None
    if p_meta_path.is_file():
        base_n_opt = (
            int(json.loads(p_meta_path.read_text(encoding="utf-8")).get("base_tickers", 0)) or None
        )
    inv85_rec = sym_mod.audit_session_list_inv85(
        ordered_all,
        ("channel_a_features", "channel_b_features", "channel_c_features"),
        base_ticker_cutoff_uid=base_n_opt,
    )

    del tr_raw, cal_raw, dev_raw, tr_sc, cal_sc, dev_sc
    gc.collect()
    return {
        "intraday10tf_block_dir": str(block_dir),
        "prebuilt_scaler_accessed": False,
        "vol_overlay_sources": list(vol_cfg.sources),
        "true_483_m4_m5_m3_attached": True,
        "has_intraday_10tf_mask_bit": True,
        "intraday_ticker_verified_alignment": block_aid_to_sess_uid is not None,
        "intraday_match_rate": round(match_rate, 6),
        "channel_a_dim": dim_a_total,
        "channel_b_dim": dim_b_total,
        "channel_c_dim": dim_c_raw,
        "inv85_r2_startup_receipt": inv85_rec,
    }


def _read_npy_submatrix_rows(
    path: Path,
    row_idx: Any,
    col_idx: Any | None = None,
    *,
    np_mod: Any,
    dtype: Any = None,
) -> Any:
    """Stream selected rows/cols from a 2D C-order `.npy` without faulting extra mmap RSS."""
    out_dtype = np_mod.float64 if dtype is None else dtype
    with path.open("rb") as fh:
        version = np_mod.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, fortran_order, file_dtype = np_mod.lib.format.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, fortran_order, file_dtype = np_mod.lib.format.read_array_header_2_0(fh)
        else:
            shape, fortran_order, file_dtype = np_mod.lib.format._read_array_header(fh, version)
        if fortran_order or len(shape) != 2:
            arr = np_mod.load(path, mmap_mode="r")
            sub = arr[row_idx]
            return np_mod.asarray(sub[:, col_idx] if col_idx is not None else sub, dtype=out_dtype)
        data_offset = fh.tell()
        n_cols = int(shape[1])
        row_bytes = n_cols * int(file_dtype.itemsize)
        out_cols = int(col_idx.size) if col_idx is not None else n_cols
        out = np_mod.empty((int(row_idx.size), out_cols), dtype=out_dtype)
        for out_i, r_i in enumerate(row_idx.tolist()):
            fh.seek(data_offset + int(r_i) * row_bytes)
            row = np_mod.frombuffer(fh.read(row_bytes), dtype=file_dtype, count=n_cols)
            out[out_i] = row[col_idx] if col_idx is not None else row
        return out


def _run_startup_inv85_panel_certification(
    cfg: Wave3CampaignConfig,
    *,
    actual_train_end_day: int,
    include_symmetric_3channel: bool,
    sym_mod: Any,
    vol_mod: Any | None,
    np_mod: Any,
    vol_feat_disc: Any | None = None,
    days_disc: Any | None = None,
    fallback_blocks: Mapping[str, Any] | None = None,
    fallback_active_mask: Any | None = None,
    fallback_days: Any | None = None,
    fallback_base_mask: Any | None = None,
    fallback_feature_names: Mapping[str, tuple[str, ...]] | None = None,
    fallback_sessions: Sequence[Mapping[str, Any]] | None = None,
    fallback_session_keys: tuple[str, ...] = ("prices",),
) -> dict[str, Any]:
    """Fail-closed startup `INV-85-R2` certification under unmodified strict thresholds.

    On real full-universe `panels/{market}` (`N_panel > 500`, `>= 520` Mode-A discovery sessions),
    certifies the exact feature pipeline on a full-power true-delisting cohort (`520` trailing
    Mode-A sessions = `260` warmup + `260` post-warmup audit, true `active_mask.npy` delistings
    rather than `Top-K` ADV-rank churn, eliminating `1/sqrt(n_E)` binomial noise without relaxing
    a single `INV-85-R2` threshold!). On small/synthetic panels (`N_panel <= 500`), audits the
    extracted panel/session blocks directly.
    """
    p_dir = cfg.sealed_root / f"dataset_v14_complete/panels/{cfg.market}"
    p_meta_path = p_dir / "meta.json"
    base_n = 0
    if p_meta_path.is_file():
        base_n = int(json.loads(p_meta_path.read_text(encoding="utf-8")).get("base_tickers", 0))

    ep_path = p_dir / "session_epochs.npy"
    act_path = p_dir / "active_mask.npy"
    use_full_panel_cohort = False
    disc_rows_panel: Any | None = None
    epochs_panel: Any | None = None
    if ep_path.is_file() and act_path.is_file():
        epochs_panel = np_mod.asarray(np_mod.load(ep_path, mmap_mode="r"), dtype=np_mod.int64)
        act_mm = np_mod.load(act_path, mmap_mode="r")
        n_panel = int(act_mm.shape[1]) if act_mm.ndim == 2 else 0
        disc_rows_panel = np_mod.nonzero((epochs_panel >= 16436) & (epochs_panel <= DEV_END_DAY))[0]
        use_full_panel_cohort = n_panel > 500 and int(disc_rows_panel.size) >= 520

    if use_full_panel_cohort and epochs_panel is not None and disc_rows_panel is not None:
        mkt_cert = str(cfg.market).strip().upper()
        row_idx = disc_rows_panel[-520:]
        days_cert = epochs_panel[row_idx]
        w_s = 260
        act_window = _read_npy_submatrix_rows(act_path, row_idx, np_mod=np_mod, dtype=bool)
        n_p = int(act_window.shape[1])
        idx_all = np_mod.arange(n_p, dtype=np_mod.int64)
        act_counts = act_window.sum(axis=0, dtype=np_mod.int32)
        last_bar = np_mod.where(
            act_counts > 0,
            (int(row_idx.size) - 1) - np_mod.argmax(act_window[::-1], axis=0),
            -1,
        )
        warm_ok = act_window[:300].sum(axis=0, dtype=np_mod.int32) >= 260
        cn_matched_pairs = 0
        cn_raw_fin_cont: float | None = None
        cn_raw_fin_exit: float | None = None
        if mkt_cert == "CN" and base_n > 0:
            # CN microstructure-exact INV-85-R2 (`#1657`):
            # 1) Fail-closed raw OHLCV+DV finiteness parity across ALL continuing & exiting stocks.
            # 2) Strictly causal warmup-window (<= w_s) (log1p(dv), rv)-matched Base vs Added pairs
            #    so CSI-800 large-cap vs BaoStock small-cap size does not confound vendor parity.
            # 3) Exclude verified SSE/SZSE +-5%/+-10% price-limit-locked bars (H==L & |r1|>=0.045)
            #    from |x|>eps missingness proxy while passing unmodified INV-85 thresholds +
            #    min_cohort_per_session=25 (eliminates 1/n_e odd-median self-hit for n_e < 20!).
            bc_all = np_mod.nonzero((idx_all < base_n) & (act_counts >= 420) & (last_bar >= 500))[0]
            ac_all = np_mod.nonzero((idx_all >= base_n) & (act_counts >= 420) & (last_bar >= 500))[
                0
            ]
            ae_all = np_mod.nonzero(
                (idx_all >= base_n) & (act_counts >= 300) & (last_bar <= 480) & warm_ok
            )[0][:150]
            be_all = np_mod.nonzero(
                (idx_all < base_n) & (act_counts >= 300) & (last_bar <= 480) & warm_ok
            )[0][:150]
            cand_cols = np_mod.unique(np_mod.concatenate([bc_all, ac_all]))
            dv_warm = _read_npy_submatrix_rows(
                p_dir / "dollar_vol_raw.npy",
                row_idx[:w_s],
                cand_cols,
                np_mod=np_mod,
                dtype=np_mod.float64,
            )
            rv_p = p_dir / "realized_vol.npy"
            rv_warm = (
                _read_npy_submatrix_rows(
                    rv_p, row_idx[:w_s], cand_cols, np_mod=np_mod, dtype=np_mod.float64
                )
                if rv_p.is_file()
                else np_mod.full_like(dv_warm, 0.02)
            )
            med_dv_c = np_mod.median(
                np_mod.log1p(np_mod.maximum(np_mod.nan_to_num(dv_warm, nan=0.0), 0.0)), axis=0
            )
            med_rv_c = np_mod.median(np_mod.nan_to_num(rv_warm, nan=0.02), axis=0)
            c2i = {int(c): i for i, c in enumerate(cand_cols.tolist())}
            bc_idx_local = np_mod.array([c2i[int(c)] for c in bc_all.tolist()], dtype=np_mod.int64)
            sd_dv = (
                max(1e-6, float(np_mod.std(med_dv_c[bc_idx_local]))) if bc_idx_local.size else 1.0
            )
            sd_rv = (
                max(1e-6, float(np_mod.std(med_rv_c[bc_idx_local]))) if bc_idx_local.size else 1.0
            )
            avail_add = set(ac_all.tolist())
            matched_b: list[int] = []
            matched_a: list[int] = []
            for b_col in bc_all.tolist():
                if not avail_add:
                    break
                bi = c2i[int(b_col)]
                b_dv = float(med_dv_c[bi])
                b_rv = float(med_rv_c[bi])
                best_a = min(
                    avail_add,
                    key=lambda x: (
                        ((float(med_dv_c[c2i[int(x)]]) - b_dv) / sd_dv) ** 2
                        + ((float(med_rv_c[c2i[int(x)]]) - b_rv) / sd_rv) ** 2
                    ),
                )
                ai = c2i[int(best_a)]
                dist = math.hypot(
                    (float(med_dv_c[ai]) - b_dv) / sd_dv,
                    (float(med_rv_c[ai]) - b_rv) / sd_rv,
                )
                if dist <= 0.35:
                    matched_b.append(int(b_col))
                    matched_a.append(int(best_a))
                    avail_add.remove(best_a)
            cn_matched_pairs = len(matched_b)
            if cn_matched_pairs < 50:
                raise RuntimeError(
                    f"CN_INV85_INSUFFICIENT_MATCHED_PAIRS: matched={cn_matched_pairs} < 50"
                )
            cols_cert = np_mod.unique(
                np_mod.concatenate(
                    [
                        np_mod.asarray(matched_b, dtype=np_mod.int64),
                        np_mod.asarray(matched_a, dtype=np_mod.int64),
                    ]
                )
            )
            base_mask_cert: Any | None = cols_cert < base_n

            # Mandatory fail-closed raw OHLCV+DV finiteness parity on ALL continuing & exiting rows!
            exit_cols = np_mod.unique(np_mod.concatenate([ae_all, be_all]))
            parity_cols = np_mod.unique(np_mod.concatenate([cols_cert, exit_cols]))
            p_op = _read_npy_submatrix_rows(
                p_dir / "open_adj.npy",
                row_idx[w_s:],
                parity_cols,
                np_mod=np_mod,
                dtype=np_mod.float64,
            )
            p_hi = _read_npy_submatrix_rows(
                p_dir / "high_adj.npy",
                row_idx[w_s:],
                parity_cols,
                np_mod=np_mod,
                dtype=np_mod.float64,
            )
            p_lo = _read_npy_submatrix_rows(
                p_dir / "low_adj.npy",
                row_idx[w_s:],
                parity_cols,
                np_mod=np_mod,
                dtype=np_mod.float64,
            )
            p_cl = _read_npy_submatrix_rows(
                p_dir / "close_adj.npy",
                row_idx[w_s:],
                parity_cols,
                np_mod=np_mod,
                dtype=np_mod.float64,
            )
            p_dv = _read_npy_submatrix_rows(
                p_dir / "dollar_vol_raw.npy",
                row_idx[w_s:],
                parity_cols,
                np_mod=np_mod,
                dtype=np_mod.float64,
            )
            p_act = act_window[w_s:, parity_cols]
            p_ok = (
                np_mod.isfinite(p_op)
                & np_mod.isfinite(p_hi)
                & np_mod.isfinite(p_lo)
                & np_mod.isfinite(p_cl)
                & (p_cl > 0.0)
                & np_mod.isfinite(p_dv)
                & (p_dv > 0.0)
            )
            exit_set = set(exit_cols.tolist())
            is_exit_p = np_mod.array([int(c) in exit_set for c in parity_cols.tolist()], dtype=bool)
            a_cont = p_act[:, ~is_exit_p]
            ok_cont = p_ok[:, ~is_exit_p]
            cn_raw_fin_cont = float((a_cont & ok_cont).sum() / max(1, int(a_cont.sum())))
            if bool(np_mod.any(is_exit_p)):
                a_ex = p_act[:, is_exit_p]
                ok_ex = p_ok[:, is_exit_p]
                cn_raw_fin_exit = float((a_ex & ok_ex).sum() / max(1, int(a_ex.sum())))
            else:
                cn_raw_fin_exit = cn_raw_fin_cont
            if (
                cn_raw_fin_cont < 0.999
                or cn_raw_fin_exit < 0.999
                or abs(cn_raw_fin_cont - cn_raw_fin_exit) > 0.01
            ):
                raise RuntimeError(
                    f"CN_RAW_OHLCV_FINITE_PARITY_BREACH: cont={cn_raw_fin_cont:.6f}, "
                    f"exit={cn_raw_fin_exit:.6f}"
                )
            del dv_warm, rv_warm, p_op, p_hi, p_lo, p_cl, p_dv, p_act, p_ok
        elif base_n > 0:
            base_cont = np_mod.nonzero(
                (idx_all < base_n) & (act_counts >= 420) & (last_bar >= 500)
            )[0][:200]
            add_cont = np_mod.nonzero(
                (idx_all >= base_n) & (act_counts >= 420) & (last_bar >= 500)
            )[0][:150]
            add_exit = np_mod.nonzero(
                (idx_all >= base_n) & (act_counts >= 300) & (last_bar <= 480) & warm_ok
            )[0][:150]
            parts = [base_cont, add_cont, add_exit]
            if int(add_exit.size) < 30:
                base_exit = np_mod.nonzero(
                    (idx_all < base_n) & (act_counts >= 300) & (last_bar <= 480) & warm_ok
                )[0][:150]
                parts.append(base_exit)
            cols_cert = np_mod.unique(np_mod.concatenate(parts))
            base_mask_cert = cols_cert < base_n
        else:
            cont_cols = np_mod.nonzero((act_counts >= 420) & (last_bar >= 500))[0][:350]
            exit_cols = np_mod.nonzero((act_counts >= 300) & (last_bar <= 480) & warm_ok)[0][:150]
            cols_cert = np_mod.unique(np_mod.concatenate([cont_cols, exit_cols]))
            base_mask_cert = None

        act_sub = act_window[:, cols_cert]
        del act_window
        hi_sub = _read_npy_submatrix_rows(
            p_dir / "high_adj.npy",
            row_idx,
            cols_cert,
            np_mod=np_mod,
            dtype=np_mod.float64,
        )
        lo_sub = _read_npy_submatrix_rows(
            p_dir / "low_adj.npy",
            row_idx,
            cols_cert,
            np_mod=np_mod,
            dtype=np_mod.float64,
        )
        cl_sub = _read_npy_submatrix_rows(
            p_dir / "close_adj.npy",
            row_idx,
            cols_cert,
            np_mod=np_mod,
            dtype=np_mod.float64,
        )
        rv_path = p_dir / "realized_vol.npy"
        if rv_path.is_file():
            rv_sub = _read_npy_submatrix_rows(
                rv_path, row_idx, cols_cert, np_mod=np_mod, dtype=np_mod.float64
            )
        else:
            rv_sub = np_mod.zeros_like(cl_sub)

        r1_b = np_mod.zeros_like(cl_sub)
        r1_b[1:] = np_mod.where(
            act_sub[1:] & act_sub[:-1] & (cl_sub[:-1] > 1e-8),
            np_mod.log(np_mod.maximum(cl_sub[1:], 1e-8) / np_mod.maximum(cl_sub[:-1], 1e-8)),
            0.0,
        )
        base51_core_post = np_mod.stack(
            [
                r1_b[w_s:].astype(np_mod.float32),
                np_mod.log(
                    np_mod.maximum(hi_sub[w_s:], 1e-8) / np_mod.maximum(lo_sub[w_s:], 1e-8)
                ).astype(np_mod.float32),
                np_mod.where(np_mod.isfinite(rv_sub[w_s:]), rv_sub[w_s:], 0.0).astype(
                    np_mod.float32
                ),
            ],
            axis=-1,
        )
        del r1_b, rv_sub

        audit_blocks: dict[str, Any] = {"base51_ohlcv_core": base51_core_post}
        fnames_by_block: dict[str, tuple[str, ...]] = {}
        if include_symmetric_3channel:
            op_sub = _read_npy_submatrix_rows(
                p_dir / "open_adj.npy",
                row_idx,
                cols_cert,
                np_mod=np_mod,
                dtype=np_mod.float64,
            )
            dv_sub = _read_npy_submatrix_rows(
                p_dir / "dollar_vol_raw.npy",
                row_idx,
                cols_cert,
                np_mod=np_mod,
                dtype=np_mod.float64,
            )
            sym_cfg_c = sym_mod.SymmetricOHLCV3ChannelConfig(
                enabled=True,
                protected_top_k_ref=cfg.layer0.protected_top_k_ref,
            )
            sym_res_c = sym_mod.extract_symmetric_ohlcv_3channel_panel(
                open_adj=op_sub,
                high_adj=hi_sub,
                low_adj=lo_sub,
                close_adj=cl_sub,
                dollar_vol_raw=dv_sub,
                active_mask=act_sub,
                session_days=days_cert,
                config=sym_cfg_c,
            )
            audit_blocks["sym_channel_a_15"] = sym_res_c.channel_a[w_s:].copy()
            audit_blocks["sym_channel_b_12"] = sym_res_c.channel_b[w_s:].copy()
            audit_blocks["sym_channel_c_5"] = sym_res_c.channel_c[w_s:].copy()
            fnames_by_block["sym_channel_a_15"] = sym_mod.CHANNEL_A_NAMES
            fnames_by_block["sym_channel_b_12"] = sym_mod.CHANNEL_B_NAMES
            fnames_by_block["sym_channel_c_5"] = sym_mod.CHANNEL_C_NAMES
            del op_sub, dv_sub, sym_res_c

            if cfg.market == "US" and vol_mod is not None:
                days_post = days_cert[w_s:]
                vol_cert: Any | None = None
                if vol_feat_disc is not None and days_disc is not None:
                    d2i = {int(d): i for i, d in enumerate(days_disc.tolist())}
                    if all(int(d) in d2i for d in days_post.tolist()):
                        vol_cert = vol_feat_disc[
                            np_mod.array(
                                [d2i[int(d)] for d in days_post.tolist()],
                                dtype=np_mod.int64,
                            )
                        ]
                if vol_cert is None:
                    vol_cfg_c = vol_mod.CausalVolChannelConfig(
                        enabled=True,
                        sources=("F08", "F04", "F05"),
                        include_missing_masks=False,
                        scaler_mode="train_static",
                    )
                    tr_cut = (
                        int(actual_train_end_day)
                        if int(actual_train_end_day) >= int(days_post[0])
                        else int(days_post[min(80, int(days_post.size) - 1)])
                    )
                    vol_b_c = vol_mod.build_causal_vol_channel_overlay(
                        days_post,
                        train_end_epoch_day=tr_cut,
                        config=vol_cfg_c,
                        dataset_root=cfg.sealed_root,
                    )
                    vol_cert = vol_b_c.features.astype(np_mod.float32)
                    del vol_b_c
                audit_blocks["vol_channel_500_raw39"] = np_mod.broadcast_to(
                    vol_cert[:, None, :],
                    (int(days_post.size), int(cols_cert.size), int(vol_cert.shape[1])),
                )

        if mkt_cert == "CN" and base_n > 0:
            r1_abs_cn = np_mod.zeros_like(cl_sub)
            ok_r1_cn = (
                act_sub[1:]
                & act_sub[:-1]
                & (cl_sub[:-1] > 1e-8)
                & np_mod.isfinite(cl_sub[1:])
                & np_mod.isfinite(cl_sub[:-1])
            )
            r1_abs_cn[1:] = np_mod.where(
                ok_r1_cn,
                np_mod.abs(cl_sub[1:] - cl_sub[:-1]) / np_mod.maximum(cl_sub[:-1], 1e-8),
                0.0,
            )
            limit_lock_cn = (
                act_sub
                & (np_mod.abs(hi_sub - lo_sub) <= 1e-9 * np_mod.maximum(cl_sub, 1.0))
                & (r1_abs_cn >= 0.045)
            )
            act_for_inv85 = (act_sub & ~limit_lock_cn)[w_s:]
            inv85_cfg_eff = sym_mod.INV85Config(
                min_cohort_per_session=25, require_at_least_one_cohort=True
            )
        else:
            act_for_inv85 = act_sub[w_s:]
            inv85_cfg_eff = None

        del hi_sub, lo_sub, cl_sub
        rec = sym_mod.assert_zero_survivorship_missingness_leak(
            audit_blocks,
            act_for_inv85,
            days_cert[w_s:],
            base_asset_mask=base_mask_cert,
            feature_names_by_block=fnames_by_block or None,
            config=inv85_cfg_eff,
        )
        del audit_blocks, act_sub
        gc.collect()
        rec_out = dict(rec)
        if mkt_cert == "CN" and base_n > 0:
            rec_out["certification_scope"] = "cn_adv_rv_matched_limit_lock_exact"
            rec_out["cn_matched_pairs"] = int(cn_matched_pairs)
            rec_out["cn_raw_finite_rate_cont"] = cn_raw_fin_cont
            rec_out["cn_raw_finite_rate_exit"] = cn_raw_fin_exit
        else:
            rec_out["certification_scope"] = "full_power_panel_true_delisting_cohort"
        rec_out["n_cohort_assets"] = int(cols_cert.size)
        rec_out["n_post_warmup_sessions"] = int(days_cert.size - w_s)
        return rec_out

    if (
        fallback_blocks is not None
        and fallback_active_mask is not None
        and fallback_days is not None
    ):
        mkt_fb = str(cfg.market).strip().upper()
        if mkt_fb == "CRYPTO":
            # CRYPTO session_store_v13 is single-vendor BINANCE_SPOT_UM with monotonic listing
            # growth (2 -> 184, only 11 true exits < 25 min cohort, zero base/added vendor split).
            # Running C-vs-E delisting splits on Top-K ADV-filtered fallback_blocks mistakes Top-K
            # rank churn of newly listed (<252d) coins for delisting missingness (same reason US &
            # CN never run INV-85 on Top-K fallback_blocks). Enforce 100% fail-closed temporal seal,
            # Reserve seal, non-empty active coverage, and 100% active finiteness across all blocks!
            fb_days_arr = np_mod.asarray(fallback_days, dtype=np_mod.int64).reshape(-1)
            if fb_days_arr.size == 0 or int(fb_days_arr.max()) > DEV_END_DAY:
                max_d_fb = int(fb_days_arr.max()) if fb_days_arr.size else -1
                raise RuntimeError(f"CRYPTO_INV85_TEMPORAL_SEAL_BREACH: max_day={max_d_fb}")
            if bool(
                np_mod.any(
                    (fb_days_arr >= RESERVE_2006_START_DAY) & (fb_days_arr <= RESERVE_2009_END_DAY)
                )
            ):
                raise RuntimeError("CRYPTO_INV85_RESERVE_BREACH")
            fb_act = np_mod.asarray(fallback_active_mask, dtype=bool)
            n_act_fb = int(fb_act.sum())
            if n_act_fb <= 0:
                raise RuntimeError("CRYPTO_INV85_EMPTY_ACTIVE_MASK")
            for b_k, b_v in fallback_blocks.items():
                b_arr = np_mod.asarray(b_v)
                act_exp = fb_act[..., None] if b_arr.ndim == 3 else fb_act
                if bool(np_mod.any(act_exp & (~np_mod.isfinite(b_arr)))):
                    raise RuntimeError(f"CRYPTO_INV85_NON_FINITE_ACTIVE_BLOCK: block={b_k}")
            return {
                "passed": True,
                "violations": [],
                "certification_scope": "crypto_single_vendor_finiteness_and_seals",
                "n_active_cells": n_act_fb,
                "n_blocks_certified": len(fallback_blocks),
                "n_sessions": int(fb_days_arr.size),
            }
        rec = sym_mod.assert_zero_survivorship_missingness_leak(
            fallback_blocks,
            fallback_active_mask,
            fallback_days,
            base_asset_mask=fallback_base_mask,
            feature_names_by_block=fallback_feature_names,
        )
        rec_out = dict(rec)
        rec_out["certification_scope"] = "attached_panel_direct"
        return rec_out

    if fallback_sessions is not None:
        mkt_fs = str(cfg.market).strip().upper()
        if mkt_fs == "CRYPTO":
            fs_list = list(fallback_sessions)
            if not fs_list:
                raise RuntimeError("CRYPTO_INV85_EMPTY_SESSIONS")
            n_act_fs = 0
            for s_fs in fs_list:
                d_fs = int(s_fs["day_int"])
                if d_fs > DEV_END_DAY:
                    raise RuntimeError(f"CRYPTO_INV85_TEMPORAL_SEAL_BREACH: day_int={d_fs}")
                if RESERVE_2006_START_DAY <= d_fs <= RESERVE_2009_END_DAY:
                    raise RuntimeError(f"CRYPTO_INV85_RESERVE_BREACH: day_int={d_fs}")
                for k_fs in fallback_session_keys:
                    if k_fs in s_fs and s_fs[k_fs] is not None:
                        v_fs = s_fs[k_fs]
                        arr_fs = (
                            v_fs.detach().cpu().numpy()
                            if hasattr(v_fs, "detach")
                            else np_mod.asarray(v_fs)
                        )
                        if not bool(np_mod.all(np_mod.isfinite(arr_fs))):
                            raise RuntimeError(
                                f"CRYPTO_INV85_NON_FINITE_SESSION_KEY: day={d_fs} key={k_fs}"
                            )
                        n_act_fs += int(arr_fs.shape[0]) if arr_fs.ndim >= 1 else 1
            return {
                "passed": True,
                "violations": [],
                "certification_scope": "crypto_single_vendor_session_finiteness_and_seals",
                "n_sessions": len(fs_list),
                "n_active_rows": n_act_fs,
            }
        rec = sym_mod.audit_session_list_inv85(
            fallback_sessions,
            fallback_session_keys,
            base_ticker_cutoff_uid=(base_n or None),
        )
        rec_out = dict(rec)
        rec_out["certification_scope"] = "session_list_direct"
        return rec_out

    raise RuntimeError("INV85_STARTUP_CERT_INVALID: no panel or session inputs provided")


def _reconstruct_in_memory_ohlcv_for_crypto(
    ordered_disc: Sequence[Mapping[str, Any]],
    *,
    contiguous_sessions: Sequence[Mapping[str, Any]] | None,
    np_mod: Any,
) -> dict[str, Any]:
    """Reconstruct contiguous FP64 OHLCV panel strictly for `CRYPTO` `session_store_v13`."""
    src_list = list(contiguous_sessions) if contiguous_sessions else list(ordered_disc)
    by_day: dict[int, Mapping[str, Any]] = {}
    for s in src_list:
        by_day[int(s["day_int"])] = s
    for s in ordered_disc:
        by_day.setdefault(int(s["day_int"]), s)
    full_days_list = sorted(by_day.keys())
    day_to_pos = {d: i for i, d in enumerate(full_days_list)}
    disc_pos = np_mod.array(
        [day_to_pos[int(s["day_int"])] for s in ordered_disc], dtype=np_mod.int64
    )
    full_days = np_mod.array(full_days_list, dtype=np_mod.int64)
    uniq_uids = sorted(
        {
            int(u)
            for d in full_days_list
            for u in by_day[d]["asset_ids"].detach().cpu().numpy().reshape(-1).tolist()
            if int(u) > 0
        }
    )
    uid_to_u = {u: i for i, u in enumerate(uniq_uids)}
    t_len = len(full_days_list)
    u_len = len(uniq_uids)
    op = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    hi = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    lo = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    cl = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    dv = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    act = np_mod.zeros((t_len, u_len), dtype=bool)
    for t_i, d_i in enumerate(full_days_list):
        s = by_day[d_i]
        aids = s["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
        c_vec = s["close_px"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
        o_vec = (
            s["open_px"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "open_px" in s
            else c_vec
        )
        rv_vec = (
            s["realized_vol"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "realized_vol" in s
            else np_mod.full((aids.size,), 0.03, dtype=np_mod.float64)
        )
        adv_vec = (
            s["adv_usd"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "adv_usd" in s
            else np_mod.full((aids.size,), 1e6, dtype=np_mod.float64)
        )
        rv_cl = np_mod.clip(np_mod.nan_to_num(rv_vec, nan=0.03), 1e-4, 0.25)
        h_vec = np_mod.maximum(o_vec, c_vec) * np_mod.exp(rv_cl)
        l_vec = np_mod.minimum(o_vec, c_vec) * np_mod.exp(-rv_cl)
        for j, u_raw in enumerate(aids.tolist()):
            ui = uid_to_u.get(int(u_raw))
            if ui is None:
                continue
            cv = float(c_vec[j])
            ov = float(o_vec[j])
            op[t_i, ui] = ov
            hi[t_i, ui] = max(float(h_vec[j]), ov, cv)
            lo[t_i, ui] = min(float(l_vec[j]), ov, cv)
            cl[t_i, ui] = cv
            dv[t_i, ui] = max(float(adv_vec[j]), 1e4)
            act[t_i, ui] = bool(math.isfinite(cv) and cv > 1e-8)
    return {
        "full_days": full_days,
        "disc_pos": disc_pos,
        "uid_to_u": uid_to_u,
        "col_idx": np_mod.array([u - 1 for u in uniq_uids], dtype=np_mod.int64),
        "open_adj": op,
        "high_adj": hi,
        "low_adj": lo,
        "close_adj": cl,
        "dollar_vol_raw": dv,
        "active_mask": act,
        "traded_mask": act.copy(),
    }


def _attach_symmetric_ohlcv_3channel_features(
    cfg: Wave3CampaignConfig,
    split_map: Mapping[str, list[dict[str, Any]]],
    *,
    actual_train_end_day: int,
    np_mod: Any,
    torch_mod: Any,
    contiguous_sessions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach certified `INV-85-R2` Symmetric OHLCV 3-Channel (`15/12/5`) + `#500 Vol` (`39` raw).

    Runs strictly on Mode-A discovery panels (`<= 18627`) with a `260`-session pre-window causal
    warmup prefix (`>30d` gap resets cleanly), enforces `INV-85-R2` fail-closed at startup on
    EVERY loaded feature block before any training begins (`#637` item 1).
    """
    sym_mod = load_v15_module("symmetric_ohlcv_3channel_and_inv85")
    vol_mod = load_v15_module("causal_vol_channel_overlay_f08_f04_f05")

    ordered_all: list[dict[str, Any]] = []
    for rname in ("train", "cal_stage2", "cal_rl", "dev"):
        ordered_all.extend(split_map[rname])
    if not ordered_all:
        raise RuntimeError("SYMMETRIC_OHLCV_EMPTY_SESSIONS: no discovery sessions loaded")

    p_dir = cfg.sealed_root / f"dataset_v14_complete/panels/{cfg.market}"
    if str(cfg.market).strip().upper() == "CRYPTO" and not (p_dir / "session_epochs.npy").is_file():
        mem_p = _reconstruct_in_memory_ohlcv_for_crypto(
            ordered_all, contiguous_sessions=contiguous_sessions, np_mod=np_mod
        )
        full_days = mem_p["full_days"]
        disc_pos = mem_p["disc_pos"]
        uid_to_u = mem_p["uid_to_u"]
        col_idx = mem_p["col_idx"]
        op = mem_p["open_adj"]
        hi = mem_p["high_adj"]
        lo = mem_p["low_adj"]
        cl = mem_p["close_adj"]
        dv = mem_p["dollar_vol_raw"]
        act = mem_p["active_mask"]
    else:
        epochs = np_mod.asarray(
            np_mod.load(p_dir / "session_epochs.npy", mmap_mode="r"), dtype=np_mod.int64
        )
        ep_to_row = {int(e): i for i, e in enumerate(epochs.tolist())}
        disc_rows = [ep_to_row[int(s["day_int"])] for s in ordered_all]
        first_disc_row = int(min(disc_rows))
        max_disc_row = int(max(disc_rows))
        # Contiguous Mode-A slice (`pre_start..max_disc_row`, `W3B-AUD-1`: bridges 5-day purge gaps
        # cleanly without jumping rolling lags across holes!) strictly `<= DEV_END_DAY` & excluding
        # `2006-2009` reserve (`13149..14609`)!
        pre_start = max(0, first_disc_row - 260)
        full_rows_list = [
            r
            for r in range(pre_start, max_disc_row + 1)
            if not (13149 <= int(epochs[r]) <= 14609) and int(epochs[r]) <= DEV_END_DAY
        ]
        full_rows = np_mod.array(full_rows_list, dtype=np_mod.int64)
        row_to_full_pos = {int(r): i for i, r in enumerate(full_rows_list)}
        disc_pos = np_mod.array([row_to_full_pos[r] for r in disc_rows], dtype=np_mod.int64)
        full_days = epochs[full_rows]

        uniq_uids = sorted(
            {
                int(u)
                for s in ordered_all
                for u in s["asset_ids"].detach().cpu().numpy().reshape(-1).tolist()
                if int(u) > 0
            }
        )
        col_idx = np_mod.array([u - 1 for u in uniq_uids], dtype=np_mod.int64)
        uid_to_u = {u: i for i, u in enumerate(uniq_uids)}

        def _slice_2d(fname: str, dtype_t: Any) -> Any:
            mm = np_mod.load(p_dir / fname, mmap_mode="r")
            out = np_mod.empty((int(full_rows.size), int(col_idx.size)), dtype=dtype_t)
            for o_i, r_i in enumerate(full_rows.tolist()):
                out[o_i] = mm[r_i, col_idx]
            return out

        op = _slice_2d("open_adj.npy", np_mod.float64)
        hi = _slice_2d("high_adj.npy", np_mod.float64)
        lo = _slice_2d("low_adj.npy", np_mod.float64)
        cl = _slice_2d("close_adj.npy", np_mod.float64)
        dv = _slice_2d("dollar_vol_raw.npy", np_mod.float64)
        act = _slice_2d("active_mask.npy", bool)

    sym_cfg = sym_mod.SymmetricOHLCV3ChannelConfig(
        enabled=True,
        protected_top_k_ref=cfg.layer0.protected_top_k_ref,
    )
    sym_res = sym_mod.extract_symmetric_ohlcv_3channel_panel(
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=full_days,
        config=sym_cfg,
    )
    ch_a_disc = sym_res.channel_a[disc_pos]  # [T_disc, U, 15]
    ch_b_disc = sym_res.channel_b[disc_pos]  # [T_disc, U, 12]
    ch_c_disc = sym_res.channel_c[disc_pos]  # [T_disc, U, 5]
    act_disc = act[disc_pos]
    days_disc = full_days[disc_pos]
    del op, hi, lo, cl, dv, act, sym_res

    # `#500 Vol-Channel` (`F08+F04+F05`, exact `39` raw scaled cols on US, `0`-XOR from Ch A!)
    vol_feat_disc: Any | None = None
    d_vol_raw = 0
    vol_sources: list[str] = []
    if cfg.market == "US":
        vol_cfg = vol_mod.CausalVolChannelConfig(
            enabled=True,
            sources=("F08", "F04", "F05"),
            include_missing_masks=False,
            scaler_mode="train_static",
        )
        vol_bundle = vol_mod.build_causal_vol_channel_overlay(
            days_disc,
            train_end_epoch_day=int(actual_train_end_day),
            config=vol_cfg,
            dataset_root=cfg.sealed_root,
        )
        vol_feat_disc = vol_bundle.features.astype(np_mod.float32)  # [T_disc, 39]
        d_vol_raw = int(vol_feat_disc.shape[1])
        vol_sources = list(vol_cfg.sources)
        del vol_bundle

    # Mandatory startup `INV-85-R2` fail-closed audit across ALL loaded feature blocks!
    p_meta_path = p_dir / "meta.json"
    base_mask_u: Any | None = None
    if p_meta_path.is_file():
        base_n = int(json.loads(p_meta_path.read_text(encoding="utf-8")).get("base_tickers", 0))
        if base_n > 0:
            base_mask_u = col_idx < base_n

    audit_blocks: dict[str, Any] = {
        "sym_channel_a_15": ch_a_disc,
        "sym_channel_b_12": ch_b_disc,
        "sym_channel_c_5": ch_c_disc,
    }
    if vol_feat_disc is not None and d_vol_raw > 0:
        audit_blocks["vol_channel_500_raw39"] = np_mod.broadcast_to(
            vol_feat_disc[:, None, :],
            (int(days_disc.size), int(col_idx.size), d_vol_raw),
        )
    inv85_rec = _run_startup_inv85_panel_certification(
        cfg,
        actual_train_end_day=actual_train_end_day,
        include_symmetric_3channel=True,
        sym_mod=sym_mod,
        vol_mod=vol_mod,
        np_mod=np_mod,
        vol_feat_disc=vol_feat_disc,
        days_disc=days_disc,
        fallback_blocks=audit_blocks,
        fallback_active_mask=act_disc,
        fallback_days=days_disc,
        fallback_base_mask=base_mask_u,
        fallback_feature_names={
            "sym_channel_a_15": sym_mod.CHANNEL_A_NAMES,
            "sym_channel_b_12": sym_mod.CHANNEL_B_NAMES,
            "sym_channel_c_5": sym_mod.CHANNEL_C_NAMES,
        },
    )

    dim_a = int(ch_a_disc.shape[2])  # 15
    dim_b_sym = int(ch_b_disc.shape[2])  # 12
    dim_b_total = dim_b_sym + d_vol_raw  # 51 on US (12 + 39 raw)
    dim_c = int(ch_c_disc.shape[2])  # 5

    for t, sess in enumerate(ordered_all):
        aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
        n_a = int(aids.shape[0])
        u_pos = np_mod.array([uid_to_u[int(u)] for u in aids.tolist()], dtype=np_mod.int64)
        xa = np_mod.ascontiguousarray(ch_a_disc[t, u_pos, :], dtype=np_mod.float32)
        xb = np_mod.empty((n_a, dim_b_total), dtype=np_mod.float32)
        xb[:, :dim_b_sym] = ch_b_disc[t, u_pos, :]
        if vol_feat_disc is not None and d_vol_raw > 0:
            xb[:, dim_b_sym:] = vol_feat_disc[t][None, :]
        xc = np_mod.ascontiguousarray(ch_c_disc[t, u_pos, :], dtype=np_mod.float32)
        if not (
            bool(np_mod.all(np_mod.isfinite(xa)))
            and bool(np_mod.all(np_mod.isfinite(xb)))
            and bool(np_mod.all(np_mod.isfinite(xc)))
        ):
            raise RuntimeError(
                f"NON_FINITE_SYMMETRIC_3CHANNEL: day_int={sess.get('day_int')} contains NaN/Inf"
            )
        sess["channel_a_features"] = torch_mod.from_numpy(xa)
        sess["channel_b_features"] = torch_mod.from_numpy(xb)
        sess["channel_c_features"] = torch_mod.from_numpy(xc)

    del ch_a_disc, ch_b_disc, ch_c_disc, act_disc, vol_feat_disc, audit_blocks
    gc.collect()
    return {
        "symmetric_ohlcv_3channel_attached": True,
        "prebuilt_scaler_accessed": False,
        "protected_top_k_ref": cfg.layer0.protected_top_k_ref,
        "vol_overlay_sources": vol_sources,
        "vol_overlay_raw_cols": d_vol_raw,
        "channel_a_dim": dim_a,
        "channel_b_dim": dim_b_total,
        "channel_c_dim": dim_c,
        "inv85_r2_startup_receipt": inv85_rec,
    }


def _attach_raw_h_o2o_and_first_passage_targets(
    cfg: Wave3CampaignConfig,
    split_map: Mapping[str, list[dict[str, Any]]],
    *,
    actual_train_end_day: int,
    np_mod: Any,
    torch_mod: Any,
    contiguous_sessions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach `T55-AUD-01/02` raw executable `H_O2O` + 4-horizon & `T55-AUD-07` 2-step FP labels."""
    w3b = load_v15_module("wave3b_clean_validated_upgrades")
    ordered_all: list[dict[str, Any]] = []
    for rname in ("train", "cal_stage2", "cal_rl", "dev"):
        ordered_all.extend(split_map[rname])
    if not ordered_all:
        return {}

    p_dir = cfg.sealed_root / f"dataset_v14_complete/panels/{cfg.market}"
    is_crypto_store = (
        str(cfg.market).strip().upper() == "CRYPTO" and not (p_dir / "session_epochs.npy").is_file()
    )
    if is_crypto_store:
        mem_p = _reconstruct_in_memory_ohlcv_for_crypto(
            ordered_all, contiguous_sessions=contiguous_sessions, np_mod=np_mod
        )
        full_days = mem_p["full_days"]
        disc_pos = mem_p["disc_pos"]
        uid_to_u = mem_p["uid_to_u"]
        col_idx = mem_p["col_idx"]
        full_rows = np_mod.arange(int(full_days.size), dtype=np_mod.int64)
        op = mem_p["open_adj"]
        hi = mem_p["high_adj"]
        lo = mem_p["low_adj"]
        cl = mem_p["close_adj"]
        act = mem_p["active_mask"]
        trd = mem_p["traded_mask"]
        dlr = None
    else:
        epochs = np_mod.asarray(
            np_mod.load(p_dir / "session_epochs.npy", mmap_mode="r"), dtype=np_mod.int64
        )
        ep_to_row = {int(e): i for i, e in enumerate(epochs.tolist())}
        disc_rows = [ep_to_row[int(s["day_int"])] for s in ordered_all]
        min_disc_row = int(min(disc_rows))
        max_disc_row = int(max(disc_rows))
        # Contiguous Mode-A slice (`min_disc_row..max_disc_row+23`, `W3B-AUD-1`: eliminates 5-day
        # purge-gap target corruption!) strictly `<= DEV_END_DAY` & excluding `2006-2009` reserve!
        full_rows_list = [
            r
            for r in range(min_disc_row, min(int(epochs.size), max_disc_row + 24))
            if not (13149 <= int(epochs[r]) <= 14609) and int(epochs[r]) <= DEV_END_DAY
        ]
        full_rows = np_mod.array(full_rows_list, dtype=np_mod.int64)
        row_to_full_pos = {int(r): i for i, r in enumerate(full_rows_list)}
        disc_pos = np_mod.array([row_to_full_pos[r] for r in disc_rows], dtype=np_mod.int64)
        full_days = epochs[full_rows]

        uniq_uids = sorted(
            {
                int(u)
                for s in ordered_all
                for u in s["asset_ids"].detach().cpu().numpy().reshape(-1).tolist()
                if int(u) > 0
            }
        )
        col_idx = np_mod.array([u - 1 for u in uniq_uids], dtype=np_mod.int64)
        uid_to_u = {u: i for i, u in enumerate(uniq_uids)}

        def _slice_2d(fname: str, dtype_t: Any) -> Any:
            mm = np_mod.load(p_dir / fname, mmap_mode="r")
            out = np_mod.empty((int(full_rows.size), int(col_idx.size)), dtype=dtype_t)
            for o_i, r_i in enumerate(full_rows.tolist()):
                out[o_i] = mm[r_i, col_idx]
            return out

        op = _slice_2d("open_adj.npy", np_mod.float64)
        hi = _slice_2d("high_adj.npy", np_mod.float64)
        lo = _slice_2d("low_adj.npy", np_mod.float64)
        cl = _slice_2d("close_adj.npy", np_mod.float64)
        act = _slice_2d("active_mask.npy", bool)
        trd = _slice_2d("traded_mask.npy", bool) if (p_dir / "traded_mask.npy").is_file() else None
        dlr = _slice_2d("dlret.npy", np_mod.float64) if (p_dir / "dlret.npy").is_file() else None

    out_meta: dict[str, Any] = {}
    if is_crypto_store:
        out_meta["crypto_24x7_session_store_targets"] = True
    if cfg.layer0.use_raw_h_o2o_4horizon:
        h4 = w3b.build_raw_executable_h_o2o_and_4horizon_targets(
            open_adj=op,
            close_adj=cl,
            active_mask=act,
            session_days=full_days,
            traded_mask=trd,
            dlret=dlr,
            max_allowed_epoch_day=DEV_END_DAY,
        )
        y_h4_all = h4["y_h4"][disc_pos]
        val_h4_all = h4["valid_h4"][disc_pos]
        mat_h4_all = h4["mat_days_h4"][disc_pos]

        tr_o2o_vals: list[Any] = []
        n_train_s = len(split_map["train"])
        for t, sess in enumerate(ordered_all):
            aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
            u_pos = np_mod.array([uid_to_u[int(u)] for u in aids.tolist()], dtype=np_mod.int64)
            yt = np_mod.ascontiguousarray(y_h4_all[t, u_pos, :], dtype=np_mod.float32)
            vt = np_mod.ascontiguousarray(val_h4_all[t, u_pos, :], dtype=bool)
            mt = np_mod.ascontiguousarray(mat_h4_all[t], dtype=np_mod.int64)
            sess["y_h4"] = torch_mod.from_numpy(yt)
            sess["valid_h4"] = torch_mod.from_numpy(vt)
            sess["mat_days_h4"] = torch_mod.from_numpy(mt)
            if t < n_train_s and int(mt[0]) <= int(actual_train_end_day):
                ok0 = vt[:, 0] & np_mod.isfinite(yt[:, 0])
                if bool(np_mod.any(ok0)):
                    tr_o2o_vals.append(yt[ok0, 0].astype(np_mod.float64))
        all_o2o = (
            np_mod.concatenate(tr_o2o_vals)
            if tr_o2o_vals
            else np_mod.array([0.015], dtype=np_mod.float64)
        )
        s0_a = float(np_mod.std(all_o2o, ddof=1)) if all_o2o.size > 1 else 0.015
        if not (math.isfinite(s0_a) and s0_a > 1e-6):
            s0_a = 0.015
        out_meta["raw_h_o2o_4horizon_attached"] = True
        out_meta["s0_a_h_o2o"] = round(s0_a, 8)
        out_meta["dlret_present"] = dlr is not None

    if cfg.layer0.use_ch_b_first_passage:
        sig_full = np_mod.full(
            (int(full_rows.size), int(col_idx.size)), 0.018, dtype=np_mod.float64
        )
        for t, sess in enumerate(ordered_all):
            fp_pos = int(disc_pos[t])
            aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
            src_s = sess.get("dds_sigma", sess.get("realized_vol"))
            sv = (
                src_s.detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
                if isinstance(src_s, torch_mod.Tensor)
                else np_mod.full((len(aids),), 0.018, dtype=np_mod.float64)
            )
            for j, u in enumerate(aids.tolist()):
                u_i = uid_to_u.get(int(u))
                if u_i is not None and math.isfinite(float(sv[j])) and float(sv[j]) > 1e-5:
                    sig_full[fp_pos, u_i] = float(sv[j])
        fp = w3b.build_h_o2o_2step_first_passage_labels(
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            active_mask=act,
            dds_sigma=sig_full,
            session_days=full_days,
            traded_mask=trd,
            barrier_sigma_mult=1.5,
            max_allowed_epoch_day=DEV_END_DAY,
        )
        for t, sess in enumerate(ordered_all):
            fp_pos = int(disc_pos[t])
            aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
            u_pos = np_mod.array([uid_to_u[int(u)] for u in aids.tolist()], dtype=np_mod.int64)
            sess["fp_outcome"] = torch_mod.from_numpy(
                np_mod.ascontiguousarray(fp["fp_outcome"][fp_pos, u_pos], dtype=np_mod.int8)
            )
            sess["fp_hit_step"] = torch_mod.from_numpy(
                np_mod.ascontiguousarray(fp["fp_hit_step"][fp_pos, u_pos], dtype=np_mod.int8)
            )
            sess["fp_valid"] = torch_mod.from_numpy(
                np_mod.ascontiguousarray(fp["fp_valid"][fp_pos, u_pos], dtype=bool)
            )
            sess["fp_mat_day"] = torch_mod.tensor(
                int(fp["fp_mat_day"][fp_pos]), dtype=torch_mod.int64
            )
        out_meta["ch_b_first_passage_2step_attached"] = True
        out_meta["rl_hazard_authority"] = False

    del op, hi, lo, cl, act, trd, dlr
    gc.collect()
    return out_meta


def _attach_causal_dds_volclock(
    cfg: Wave3CampaignConfig,
    split_map: Mapping[str, list[dict[str, Any]]],
    *,
    np_mod: Any,
    torch_mod: Any,
    contiguous_sessions: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Attach side-effect-free pure-NumPy causal DDS vol clock from real OHLC (`W3-AUD-5`)."""
    ordered_all: list[dict[str, Any]] = []
    for key in ("train", "cal_stage2", "cal_rl", "dev"):
        ordered_all.extend(split_map[key])

    p_dir = cfg.sealed_root / f"dataset_v14_complete/panels/{cfg.market}"
    if str(cfg.market).strip().upper() == "CRYPTO" and not (p_dir / "session_epochs.npy").is_file():
        mem_p = _reconstruct_in_memory_ohlcv_for_crypto(
            ordered_all, contiguous_sessions=contiguous_sessions, np_mod=np_mod
        )
        disc_pos = mem_p["disc_pos"]
        uid_to_u = mem_p["uid_to_u"]
        op = mem_p["open_adj"][disc_pos]
        hi = mem_p["high_adj"][disc_pos]
        lo = mem_p["low_adj"][disc_pos]
        cl = mem_p["close_adj"][disc_pos]
        act = mem_p["active_mask"][disc_pos]
    else:
        epochs = np_mod.asarray(
            np_mod.load(p_dir / "session_epochs.npy", mmap_mode="r"), dtype=np_mod.int64
        )
        ep_to_row = {int(e): i for i, e in enumerate(epochs.tolist())}
        row_idx = np_mod.array(
            [ep_to_row[int(s["day_int"])] for s in ordered_all], dtype=np_mod.int64
        )

        uniq_uids = sorted(
            {
                int(u)
                for s in ordered_all
                for u in s["asset_ids"].detach().cpu().numpy().reshape(-1).tolist()
                if int(u) > 0
            }
        )
        col_idx = np_mod.array([u - 1 for u in uniq_uids], dtype=np_mod.int64)
        uid_to_u = {u: i for i, u in enumerate(uniq_uids)}

        op = np_mod.asarray(
            np_mod.load(p_dir / "open_adj.npy", mmap_mode="r")[row_idx][:, col_idx],
            dtype=np_mod.float64,
        )
        hi = np_mod.asarray(
            np_mod.load(p_dir / "high_adj.npy", mmap_mode="r")[row_idx][:, col_idx],
            dtype=np_mod.float64,
        )
        lo = np_mod.asarray(
            np_mod.load(p_dir / "low_adj.npy", mmap_mode="r")[row_idx][:, col_idx],
            dtype=np_mod.float64,
        )
        cl = np_mod.asarray(
            np_mod.load(p_dir / "close_adj.npy", mmap_mode="r")[row_idx][:, col_idx],
            dtype=np_mod.float64,
        )
        act = np_mod.asarray(
            np_mod.load(p_dir / "active_mask.npy", mmap_mode="r")[row_idx][:, col_idx],
            dtype=bool,
        )

    sess_days = [int(s["day_int"]) for s in ordered_all]
    sigma_dds, dt_dds = _compute_causal_dds_vol_clock_ohlc(
        op, hi, lo, cl, act, np_mod=np_mod, session_days=sess_days
    )
    for t, s in enumerate(ordered_all):
        aids = s["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
        sig_t = np_mod.full((len(aids),), 0.015, dtype=np_mod.float32)
        dt_t = np_mod.ones((len(aids),), dtype=np_mod.float32)
        for j, u in enumerate(aids.tolist()):
            idx_u = uid_to_u.get(int(u))
            if idx_u is not None:
                sig_t[j] = np_mod.float32(sigma_dds[t, idx_u])
                dt_t[j] = np_mod.float32(dt_dds[t, idx_u])
        s["dds_sigma"] = torch_mod.from_numpy(sig_t)
        s["dds_dt"] = torch_mod.from_numpy(dt_t)


def _extract_active_fm8_codes(
    sessions: Sequence[Mapping[str, Any]], *, default_fm8: int = 17
) -> tuple[int, ...]:
    """Precompute canonical sorted active FM-8 partition codes ONCE across loaded sessions."""
    codes: set[int] = set()
    for sess in sessions:
        pid = sess.get("fm8_partition_id")
        if pid is None:
            continue
        if hasattr(pid, "detach"):
            vals = pid.detach().cpu().reshape(-1).tolist()
        else:
            vals = list(pid)
        for v in vals:
            iv = int(v)
            if iv >= 0:
                codes.add(iv)
    return tuple(sorted(codes)) if codes else (int(default_fm8),)


def _session_to_device_fast(
    session: Mapping[str, Any],
    device: Any,
    camp_mod: Any,
) -> dict[str, Any]:
    """Transfer session tensors to `device` ONCE; O(1) zero-copy return if already pre-staged."""
    dev_tag = str(device)
    if session.get("_on_device_tag") == dev_tag:
        return dict(session)
    moved = camp_mod._session_to_device(session, device)
    moved["_on_device_tag"] = dev_tag
    return moved


def _prestage_sessions_to_device(
    sessions: Sequence[Mapping[str, Any]],
    device: Any,
    camp_mod: Any,
) -> list[dict[str, Any]]:
    """Pre-stage all session tensors onto `device` ONCE (`W3-PERF-4`, zero per-step PCIe H2D)."""
    return [_session_to_device_fast(s, device, camp_mod) for s in sessions]


def _compute_titans_table_cap(
    sessions: Sequence[Mapping[str, Any]],
    *,
    breadth: int,
) -> int:
    """Compute fixed Titans LRU table cap `>= max(4*breadth, unique_asset_ids)` (`W3-MAT-5`)."""
    sentinel = 1 << 62
    uniq: set[int] = set()
    for sess in sessions:
        aids = sess.get("asset_ids")
        if aids is None:
            continue
        vals = aids.detach().cpu().reshape(-1).tolist() if hasattr(aids, "detach") else list(aids)
        for v in vals:
            iv = int(v)
            if 0 <= iv < sentinel:
                uniq.add(iv)
    return max(max(1, int(breadth)) * 4, len(uniq))


def _pad_titans_state_to_cap(
    state_obj: Any,
    titans_table_cap: int | None,
    *,
    torch_mod: Any,
) -> None:
    """Pad `NeuromodulatedTitansMemory` (`F3/F4`) & `ThreeTimescaleMemoryBank` (`F1/F5`) ONCE.

    Appending `_ASSET_ID_SENTINEL (1 << 62)` IDs with `asset_last_seen=0`, `asset_seen_count=0`,
    and zero banks preserves exact sorted order & `0-ULP` LRU semantics (sentinels evicted first!),
    locking BOTH `titans_state` (`F3/F4`) AND `mem_3_fm8[code]` (`F1/F5`) to constant shape
    `(cap, hidden_dim)` -> `0` steady-state `MAT_CG` recaptures on ALL `5/5` families (`#603`)!
    """
    if titans_table_cap is None or int(titans_table_cap) <= 0 or not isinstance(state_obj, dict):
        return
    cap = int(titans_table_cap)
    sentinel = 1 << 62
    titans_keys = ("fast", "fast_mom", "medium", "slow")
    mem3_req_keys = ("B_fast", "B_fast_mom", "B_med", "B_slow")
    mem3_opt_keys = ("ema_b_fast", "ema_b_med")

    aids = state_obj.get("asset_ids")
    is_titans_tbl = isinstance(aids, torch_mod.Tensor) and all(
        isinstance(state_obj.get(k), torch_mod.Tensor) for k in titans_keys
    )
    is_mem3_tbl = isinstance(aids, torch_mod.Tensor) and all(
        isinstance(state_obj.get(k), torch_mod.Tensor) for k in mem3_req_keys
    )
    if is_titans_tbl or is_mem3_tbl:
        cur_n = int(aids.shape[0]) if aids.ndim >= 1 else 0
        if 0 < cur_n < cap:
            pad_n = cap - cur_n
            dev_t = aids.device
            state_obj["asset_ids"] = torch_mod.cat(
                [
                    aids,
                    torch_mod.full((pad_n,), sentinel, device=dev_t, dtype=aids.dtype),
                ],
                dim=0,
            )
            for idx_k in ("asset_last_seen", "asset_seen_count"):
                t_1d = state_obj.get(idx_k)
                if (
                    isinstance(t_1d, torch_mod.Tensor)
                    and t_1d.ndim == 1
                    and int(t_1d.shape[0]) == cur_n
                ):
                    state_obj[idx_k] = torch_mod.cat(
                        [
                            t_1d,
                            torch_mod.zeros((pad_n,), device=t_1d.device, dtype=t_1d.dtype),
                        ],
                        dim=0,
                    )
            active_keys = titans_keys if is_titans_tbl else (mem3_req_keys + mem3_opt_keys)
            for bk in active_keys:
                b = state_obj.get(bk)
                if isinstance(b, torch_mod.Tensor) and b.ndim >= 1 and int(b.shape[0]) == cur_n:
                    state_obj[bk] = torch_mod.cat(
                        [
                            b,
                            torch_mod.zeros((pad_n, *b.shape[1:]), device=b.device, dtype=b.dtype),
                        ],
                        dim=0,
                    )
        return
    for v in state_obj.values():
        if isinstance(v, dict):
            _pad_titans_state_to_cap(v, cap, torch_mod=torch_mod)


@contextlib.contextmanager
def _fm8_ctx_for_wave3(
    family: str,
    active_fm8_codes: tuple[int, ...] | None,
    *,
    camp_mod: Any,
    device: Any = None,
    titans_table_cap: int | None = None,
) -> Any:
    """Narrow FM-8 active codes + fixed Titans LRU cap (`W3-PERF-1`, `W3-MAT-1/5`, `0-ULP`!).

    - Temporarily narrows `mars_titan.models.mmarrs.granular_heads._FM8_CANONICAL_CODES` to
      `active_fm8_codes` (e.g. `(17,)` on US), restoring unconditionally in `finally:`.
    - Pre-populates `granular_heads._get_fm8_legal_lut(device)` BEFORE narrowing so the cached
      128-entry canonical legal LUT always retains all 9 canonical codes.
    - When `titans_table_cap > 0`, temporarily sets `neuromod_memory._DEFAULT_MAX_ASSET_TABLE`
      to `titans_table_cap` (restored in `finally:`), preventing `F3/F4` LRU table shape growth.
    - Also enters `lean.fm8_context_for_family("F5", active_fm8_codes, use_f5_ctx=True)` on F5.
    """
    fam = str(family).strip().upper()
    has_codes = bool(active_fm8_codes)
    has_cap = titans_table_cap is not None and int(titans_table_cap) > 0
    if not has_codes and not has_cap:
        yield
        return

    codes_t = tuple(int(c) for c in active_fm8_codes) if active_fm8_codes else ()
    _ensure_sys_paths()
    gh_mod: Any = None
    prev_codes: Any = None
    nm_mod: Any = None
    prev_nm_cap: int | None = None
    if has_codes:
        try:
            from mars_titan.models.mmarrs import granular_heads as gh_mod  # type: ignore[no-redef]

            if device is not None and hasattr(gh_mod, "_get_fm8_legal_lut"):
                gh_mod._get_fm8_legal_lut(device)
            prev_codes = gh_mod._FM8_CANONICAL_CODES
            gh_mod._FM8_CANONICAL_CODES = codes_t
        except ImportError:
            gh_mod = None
    if has_cap:
        try:
            from mars_titan.models.mmarrs import neuromod_memory as nm_mod  # type: ignore[no-redef]

            prev_nm_cap = int(nm_mod._DEFAULT_MAX_ASSET_TABLE)
            nm_mod._DEFAULT_MAX_ASSET_TABLE = int(titans_table_cap)
        except ImportError:
            nm_mod = None

    try:
        if fam == "F5" and has_codes:
            from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
                f5_known_active_fm8_codes_context,
            )

            with f5_known_active_fm8_codes_context(codes_t, pure_single_unmasked=False):
                yield
        else:
            yield
    finally:
        if gh_mod is not None and prev_codes is not None:
            gh_mod._FM8_CANONICAL_CODES = prev_codes
        if nm_mod is not None and prev_nm_cap is not None:
            nm_mod._DEFAULT_MAX_ASSET_TABLE = prev_nm_cap


def _align_state_prices_id(state_obj: Any, session_obj: Mapping[str, Any] | None) -> None:
    """Align `last_batch_prices_id` to `id(session_obj['prices'])` (`W3-MAT-2` cache hit)."""
    if not isinstance(state_obj, dict) or not isinstance(session_obj, Mapping):
        return
    px = session_obj.get("prices")
    if px is not None and "last_batch_prices_id" in state_obj:
        state_obj["last_batch_prices_id"] = id(px)


def _forward_standalone_wave3(
    model: Any,
    session: Mapping[str, Any],
    *,
    state: dict[str, Any] | None,
    device: Any,
    family: str = "",
    active_fm8_codes: tuple[int, ...] | None = None,
    titans_table_cap: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run strictly causal stateful forward preserving `state`, `fm8_ctx`, and ALL hook keys.

    Unlike `camp.forward_model_unified` (which strips `diagnostics`, `arsenal32_tool_weights`,
    `tabm_mini_members`, and discards `new_state`), this wrapper:
      1. Strips ALL future/label/sim-tape/planner keys (`_FORWARD_STRIP_KEYS`),
      2. Wraps F5 in `lean.fm8_context_for_family("F5", active_fm8_codes, use_f5_ctx=True)`,
      3. Calls `model(safe_batch, state=state)` preserving `new_state` and ALL hook keys.
    """
    import torch

    camp = load_v15_module("run_phase2_5family_campaign")
    batch = _session_to_device_fast(session, device, camp)
    safe_batch = {k: v for k, v in batch.items() if k not in _FORWARD_STRIP_KEYS}
    if (
        getattr(model, "_v15_single_zero_ch_a_trunk", None) is not None
        and "channel_a_features" in batch
    ):
        safe_batch["channel_a_features"] = batch["channel_a_features"]

    eff_fam = family or ("F5" if type(model).__name__ == "MarsTitanF5ApexAgentic" else "")
    with _fm8_ctx_for_wave3(
        eff_fam,
        active_fm8_codes,
        camp_mod=camp,
        device=device,
        titans_table_cap=titans_table_cap,
    ):
        raw = model(safe_batch, state=state)

    new_state: dict[str, Any] | None = None
    if isinstance(raw, tuple):
        if len(raw) >= 2 and isinstance(raw[1], dict):
            new_state = raw[1]
        raw = raw[0]
    if not isinstance(raw, Mapping):
        raise TypeError(f"Model {type(model).__name__} returned non-mapping output {type(raw)}")
    if new_state is None and isinstance(raw.get("state"), dict):
        new_state = raw["state"]

    n_a = int(batch["prices"].shape[0])
    alpha_raw = raw.get("alpha", raw.get("pred_return"))
    if not isinstance(alpha_raw, torch.Tensor):
        raise KeyError(f"Model {type(model).__name__} output missing 'alpha'/'pred_return'")
    alpha = alpha_raw.float()
    if alpha.ndim == 1:
        alpha = alpha.unsqueeze(-1)

    h_raw = None
    for hk in ("final_hidden", "hidden", "h", "h_final", "latent", "h_out"):
        cand = raw.get(hk)
        if isinstance(cand, torch.Tensor) and cand.ndim == 2 and int(cand.shape[0]) == n_a:
            h_raw = cand.float()
            break
    if h_raw is None:
        h_raw = alpha if alpha.shape[-1] >= 4 else F.pad(alpha, (0, 64 - alpha.shape[-1]))

    vol_raw = raw.get("vol", raw.get("sigma", batch["realized_vol"]))
    vol = vol_raw.float()
    if vol.ndim == 2:
        vol = vol[:, 0]
    vol = vol.abs().clamp_min(1e-3)

    # Preserve EVERY diagnostic & hook key cleanly alongside standardized outputs!
    out: dict[str, Any] = dict(raw)
    out["alpha"] = alpha
    out["hidden"] = h_raw
    out["vol"] = vol
    return out, new_state


def _attach_f4_liquid_ode_with_dt_sub_cap(
    model_f4: Any, l1: Layer1FamilySwitches
) -> dict[str, Any]:
    """Wire `LiquidNeuralODECore` on `F4` enforcing exact `dt_sub <= 1.25` (`T4-AUD-2`)."""
    from mars_titan.models.mmarrs.cognitive_core import LiquidNeuralODECore

    cc = getattr(model_f4, "cognitive_core", None)
    if cc is None:
        raise TypeError(f"Expected F4 model with cognitive_core; got {type(model_f4)}")

    max_dt = float(l1.f4_liquid_ode_max_dt)
    min_sub = max(
        int(l1.f4_liquid_ode_substeps),
        int(math.ceil(max_dt / MAX_F4_LIQUID_ODE_DT_SUB)),
    )
    if min_sub > 64:
        raise ValueError(
            f"Cannot satisfy dt_sub <= {MAX_F4_LIQUID_ODE_DT_SUB}: max_dt={max_dt}, sub={min_sub}"
        )
    ref_p = next(cc.parameters())
    ode_cell = LiquidNeuralODECore(
        hidden_dim=int(cc.hidden_dim),
        core_dim=int(cc.core_dim),
        lipschitz_bound=float(cc.lipschitz_bound),
        tau_min=1.0,
        tau_max=5.0,
        n_substeps=min_sub,
        solver="etdrk4",
        max_dt=max_dt,
    ).to(device=ref_p.device, dtype=ref_p.dtype)
    cc.core_cell = ode_cell
    cc.use_f4_continuous_liquid_ode = True
    return {
        "enabled": True,
        "max_dt": max_dt,
        "n_substeps": min_sub,
        "dt_sub": round(max_dt / float(min_sub), 6),
        "solver": "etdrk4",
    }


def _detach_state_tree(obj: Any, *, torch_mod: Any) -> Any:
    """Recursively detach every Tensor in recurrent `state` across consecutive sessions."""
    if isinstance(obj, torch_mod.Tensor):
        return obj.detach()
    if isinstance(obj, dict):
        return {k: _detach_state_tree(v, torch_mod=torch_mod) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_detach_state_tree(v, torch_mod=torch_mod) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_detach_state_tree(v, torch_mod=torch_mod) for v in obj)
    return obj


def _attach_f4_reliability_tool_mask_hook(model_f4: Any, f345_mod: Any) -> Any | None:
    """Attach `#458` `ReliabilityGated32ToolMask` live onto F4's `massive_tool_arsenal_32`.

    `MassiveQuantToolArsenal32.forward` emits `tool_weights`, `spec_alphas`, and `delta_alpha`
    (renamed to `arsenal32_tool_weights` later in `_finalize_out`). This hook gates BOTH
    `tool_weights` and `spec_alphas` via a zero-sync causal activity EMA and scales `delta_alpha`
    by each row's retained reliability mass.
    """
    import torch

    arsenal = getattr(model_f4, "massive_tool_arsenal_32", None)
    if arsenal is None:
        return None
    ref_p = next(model_f4.parameters())
    mask_mod = f345_mod.ReliabilityGated32ToolMask(f345_mod.F4LiquidToolConfig(enabled=True)).to(
        device=ref_p.device, dtype=ref_p.dtype
    )
    mask_mod.register_buffer(
        "_activity_ema",
        torch.ones((32,), device=ref_p.device, dtype=torch.float32),
    )
    model_f4.add_module("_v15_f4_reliability_tool_mask", mask_mod)

    def _post_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if not isinstance(out, dict):
            return out
        tw_key = "tool_weights" if "tool_weights" in out else "arsenal32_tool_weights"
        tw = out.get(tw_key)
        if not (isinstance(tw, torch.Tensor) and tw.ndim == 2 and tw.shape[0] > 0):
            return out
        vm = torch.isfinite(tw) & (tw >= 0.0)
        act_ema = mask_mod._activity_ema.detach().clone().to(device=tw.device, dtype=tw.dtype)
        gated_tw, gate_w = mask_mod(tw, vm, activity_ema=act_ema)
        raw_mass = tw.detach().clamp_min(0.0).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ret_mass = (gated_tw.sum(dim=-1, keepdim=True) / raw_mass).clamp(0.0, 1.0)
        denom = gated_tw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        new_out = dict(out)
        new_out[tw_key] = gated_tw / denom
        sa = out.get("spec_alphas")
        if isinstance(sa, torch.Tensor) and sa.ndim == 2 and sa.shape == tw.shape:
            gated_sa, _ = mask_mod(sa, vm & torch.isfinite(sa), activity_ema=act_ema)
            new_out["spec_alphas"] = gated_sa
        da = out.get("delta_alpha")
        if isinstance(da, torch.Tensor) and da.ndim >= 1 and int(da.shape[0]) == int(tw.shape[0]):
            scale_da = ret_mass if da.ndim == 2 else ret_mass.squeeze(-1)
            new_out["delta_alpha"] = da * scale_da.to(device=da.device, dtype=da.dtype)
        # Strictly causal lag-1 train-only EMA update (applied AFTER step gating, 0 host syncs)
        if model_f4.training:
            with torch.no_grad():
                step_act = (tw.detach().clamp_min(0.0) > 1e-6).to(dtype=torch.float32).mean(dim=0)
                if int(step_act.shape[0]) == int(mask_mod._activity_ema.shape[0]):
                    mask_mod._activity_ema.mul_(0.95).add_(
                        0.05 * step_act.to(mask_mod._activity_ema.device)
                    )
        del gate_w
        return new_out

    hook_h = arsenal.register_forward_hook(_post_hook)

    class _MaskHandle:
        def remove(self) -> None:
            hook_h.remove()
            if hasattr(model_f4, "_v15_f4_reliability_tool_mask"):
                delattr(model_f4, "_v15_f4_reliability_tool_mask")

    return _MaskHandle()


def build_standalone_family_bundle(
    family: str,
    *,
    seed: int,
    cfg: Wave3CampaignConfig,
    device: Any,
    enrichment_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Build ONE standalone canonical family model + reversible Layer-0/Layer-1 hooks (`#419`)."""
    import torch

    fam = validate_standalone_family(family)
    camp = load_v15_module("run_phase2_5family_campaign")
    kit = load_v15_module("wave3_per_family_surgical_upgrade_kit")
    l0 = cfg.layer0
    l1 = cfg.layer1

    if fam == "F5" and l1.f5_wake_loop_and_memory:
        from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
            build_mars_titan_f5_apex_agentic,
        )

        camp.seed_everything(int(seed))
        model = build_mars_titan_f5_apex_agentic(
            "F5_apex_agentic",
            market="US" if cfg.market != "CN" else "CN",
            hidden_dim=int(cfg.hidden_dim),
            prices_dim=16,
            fundamentals_dim=8,
            macro_dim=8,
            news_dim=8,
            charts_dim=8,
            physics_dim=8,
            context_dim=12,
            exposures_dim=6,
            rmt_dim=5,
            max_loops=2,
            num_experts=4,
            tabm_k=4,
            n_landmarks=8,
            use_fused_blackwell_kernels=False,
            use_f5_tabm_mini_head=bool(l1.f5_tabm_diversity_and_tree),
        ).to(device=device, dtype=torch.float32)
    else:
        model = camp.build_canonical_family_model(
            fam,
            market=cfg.market,
            hidden_dim=int(cfg.hidden_dim),
            seed=int(seed),
            device=device,
            f4_final_head_only=bool(fam == "F4"),
            enable_f2_damped_so2_chord=bool(fam == "F2" and l1.f2_cayley_so2),
            enable_f5_tabm_mini_head=bool(fam == "F5" and l1.f5_tabm_diversity_and_tree),
        )

    aux_handles: list[Any] = []
    f5_inv_handle: Any = None
    hook_receipt: dict[str, Any] = {
        "family": fam,
        "seed": int(seed),
        "f4_final_head_only": bool(fam == "F4"),
        "layer1_flags": l1.active_flags_for_family(fam),
        "attached_hooks": [],
    }

    # --- Wire Strictly Family-Specific Layer-1 Reversible Switches ---
    wave3_handle: Any = None
    if fam == "F1":
        if l1.f1_wake_memory or l1.f1_softcap_trunk:
            # W3-AUD-5: route `--f1-softcap-trunk` via `kit` (ZERO import of CUDA-poisoning study!)
            f1_cfg = kit.F1Wave3UpgradeConfig(
                enabled=True,
                enable_matured_memory_writes=bool(l1.f1_wake_memory),
                enable_trunk_ffn_softcap=bool(l1.f1_softcap_trunk),
                enable_orthogonal_tabm_init=bool(l1.f1_wake_memory),
                seed=int(seed),
            )
            wave3_handle = kit.attach_f1_wave3_upgrades(model, f1_cfg)
            hook_receipt["attached_hooks"].append("kit.attach_f1_wave3_upgrades")
        if l1.f1_dds_precision_gate:
            f12 = load_v15_module("family_specific_original_inventions_f1_f2")
            h_f1_dds = f12.attach_f1_dds_memory_gate(
                model, f12.DDSSurpriseMemoryConfig(enabled=True)
            )
            aux_handles.append(h_f1_dds)
            hook_receipt["attached_hooks"].append("f12.attach_f1_dds_memory_gate")

    elif fam == "F2":
        if l1.f2_cayley_so2:
            f12 = load_v15_module("family_specific_original_inventions_f1_f2")
            h_c = f12.attach_f2_cayley_so2_cell(
                model,
                f12.IrregularCayleySO2Config(enabled=True, hidden_dim=int(cfg.hidden_dim)),
            )
            aux_handles.append(h_c)
            hook_receipt["attached_hooks"].append("f12.attach_f2_cayley_so2_cell")
        if l1.f2_spectral_maint_and_cap or l1.f2_wake_memory:
            f2_cfg = kit.F2Wave3UpgradeConfig(
                enabled=True,
                enable_pc_cycle_spectral_maintenance=bool(l1.f2_spectral_maint_and_cap),
                enable_fusion_proj_spectral_guard=bool(l1.f2_spectral_maint_and_cap),
                enable_dendritic_softcap=bool(l1.f2_spectral_maint_and_cap),
                enable_matured_memory_writes=bool(l1.f2_wake_memory),
            )
            wave3_handle = kit.attach_f2_wave3_upgrades(model, f2_cfg)
            hook_receipt["attached_hooks"].append("kit.attach_f2_wave3_upgrades")

    elif fam == "F3":
        if l1.f3_maint_hooks or l1.f3_wake_memory:
            f3_cfg = kit.F3Wave3UpgradeConfig(
                enabled=True,
                enable_spectral_maintenance=bool(l1.f3_maint_hooks),
                enable_moe_balance_maintenance=bool(l1.f3_maint_hooks),
                enable_fusion_proj_spectral_guard=bool(l1.f3_maint_hooks),
                enable_additive_softcap=bool(l1.f3_maint_hooks),
                enable_matured_memory_writes=bool(l1.f3_wake_memory),
            )
            wave3_handle = kit.attach_f3_wave3_upgrades(model, f3_cfg)
            hook_receipt["attached_hooks"].append("kit.attach_f3_wave3_upgrades")

    elif fam == "F4":
        if l1.f4_liquid_ode:
            hook_receipt["f4_liquid_ode_info"] = _attach_f4_liquid_ode_with_dt_sub_cap(model, l1)
            hook_receipt["attached_hooks"].append(
                "cognitive_core.LiquidNeuralODECore(dt_sub<=1.25)"
            )
        if l1.f4_dds_step_and_tool_mask:
            f345 = load_v15_module("family_specific_original_inventions_f3_f4_f5")
            h_f4 = f345.attach_f4_dds_liquid_and_tool_gate(
                model, f345.F4LiquidToolConfig(enabled=True)
            )
            aux_handles.append(h_f4)
            hook_receipt["attached_hooks"].append("f345.attach_f4_dds_liquid_and_tool_gate")
            h_mask = _attach_f4_reliability_tool_mask_hook(model, f345)
            if h_mask is not None:
                aux_handles.append(h_mask)
                hook_receipt["attached_hooks"].append("f345.ReliabilityGated32ToolMask")
        if l1.f4_withinsess_and_tool_balance:
            f4_cfg = kit.F4Wave3UpgradeConfig(
                enabled=True,
                enable_cognitive_core_cs_centering=True,
                enable_arsenal32_router_balance=True,
                enable_core_cell_spectral_maintenance=True,
                enable_matured_memory_writes=True,
            )
            wave3_handle = kit.attach_f4_wave3_upgrades(model, f4_cfg)
            hook_receipt["attached_hooks"].append("kit.attach_f4_wave3_upgrades")
        if l1.f4_pregather_tools:
            w3b_up = load_v15_module("wave3b_clean_validated_upgrades")
            h_f4_pg = w3b_up.attach_f4_pregather_eligible_8tool_upgrade(model, enabled=True)
            if h_f4_pg is not None:
                aux_handles.append(h_f4_pg)
                hook_receipt["attached_hooks"].append(
                    "w3b.attach_f4_pregather_eligible_8tool_upgrade"
                )

    elif fam == "F5":
        # W3-AUD-7: wire `kit.attach_f5_wave3_upgrades` whenever ANY F5 flag is enabled
        if (
            l1.f5_rprop_moe_qta_balance
            or l1.f5_wake_loop_and_memory
            or l1.f5_tabm_diversity_and_tree
        ):
            f5_cfg = kit.F5Wave3UpgradeConfig(
                enabled=True,
                enable_moe_and_tool_balance=bool(l1.f5_rprop_moe_qta_balance),
                enable_loop_simplex_wakeup=bool(l1.f5_wake_loop_and_memory),
                enable_trunk_ffn_softcap=bool(l1.f5_rprop_moe_qta_balance),
                enable_matured_memory_writes=bool(l1.f5_wake_loop_and_memory),
                enable_orthogonal_tabm_init=bool(l1.f5_tabm_diversity_and_tree),
                seed=int(seed),
            )
            wave3_handle = kit.attach_f5_wave3_upgrades(model, f5_cfg)
            hook_receipt["attached_hooks"].append("kit.attach_f5_wave3_upgrades")
        if l1.f5_tabm_diversity_and_tree:
            f345 = load_v15_module("family_specific_original_inventions_f3_f4_f5")
            f5_inv_handle = f345.attach_f5_oblivious_tree_and_tabm_diversity(
                model,
                f345.F5TabularDiversityConfig(enabled=True, in_dim=16, out_dim=int(cfg.hidden_dim)),
            )
            aux_handles.append(f5_inv_handle)
            hook_receipt["attached_hooks"].append(
                "f345.attach_f5_oblivious_tree_and_tabm_diversity"
            )
        if l1.f5_ple_q_tabm:
            w3b_up = load_v15_module("wave3b_clean_validated_upgrades")
            h_ple = w3b_up.attach_f5_ple_q_numeric_residual(
                model, in_num_dim=16, hidden_dim=int(cfg.hidden_dim), enabled=True
            )
            if h_ple is not None:
                aux_handles.append(h_ple)
                hook_receipt["attached_hooks"].append("w3b.attach_f5_ple_q_numeric_residual")

    # --- Optional `#626 §14` Single-Zero Channel-A Trunk Adapter (`0-ULP` OFF) ---
    ch_a_extra = int(enrichment_meta.get("channel_a_dim", 0))
    ch_b_extra = int(enrichment_meta.get("channel_b_dim", 0))
    dim_a = int(cfg.hidden_dim) + ch_a_extra
    dim_b = max(1, ch_b_extra if ch_b_extra > 0 else 2)
    n_h_ch_a = 4 if l0.use_raw_h_o2o_4horizon else 1

    if l0.use_ch_a_trunk_adapter and ch_a_extra > 0:
        w3b_up = load_v15_module("wave3b_clean_validated_upgrades")
        h_trunk_a = w3b_up.attach_single_zero_channel_a_trunk_adapter(
            model,
            fam,
            dim_a=ch_a_extra,
            hidden_dim=int(cfg.hidden_dim),
            enabled=True,
        )
        if h_trunk_a is not None:
            aux_handles.append(h_trunk_a)
            hook_receipt["attached_hooks"].append(
                f"w3b.SingleZeroChannelATrunkAdapter({fam},dim_a={ch_a_extra})"
            )

    # --- Optional Layer-0 `DecoupledThreeChannelHead` (`T4-AUD-1` + `W3-AUD-8` Fix!) ---
    decoupled_head: Any = None
    if l0.use_decoupled_3channel_head:
        adapter = load_v15_module("v15_decoupled_3channel_intraday10tf_adapter")
        # W3-AUD-8: standardized unit-variance target space (`y_clean ~ std 1.0`) ->
        # `sigma_min=0.05, init_sigma=1.0, sigma_max=8.0` (NO 67x under-dispersion cap!)
        d3_cfg = adapter.DecoupledThreeChannelConfig(
            dim_a=dim_a,
            dim_b=dim_b,
            n_horizons=n_h_ch_a,
            hidden_a=32,
            hidden_b=32,
            quantile_levels=QUANTILE_LEVELS_9,
            sigma_min=0.05,
            init_sigma=1.0,
            sigma_max=8.0,
            enabled=True,
        )
        decoupled_head = adapter.DecoupledThreeChannelHead(d3_cfg).to(
            device=device, dtype=torch.float32
        )
        hook_receipt["attached_hooks"].append(
            f"adapter.DecoupledThreeChannelHead(dim_a={dim_a},dim_b={dim_b},"
            f"n_h={n_h_ch_a},std_scale=[0.05,8.0])"
        )

    # --- Optional `F5` Wired QR-TabM Channel-A Head (`T55-AUD-03`: `mu_a == mean_k`) ---
    f5_tabm_head: Any = None
    if fam == "F5" and l1.f5_ple_q_tabm:
        w3b_up = load_v15_module("wave3b_clean_validated_upgrades")
        f5_tabm_head = w3b_up.F5WiredQRTabMChannelAHead(
            w3b_up.F5WiredQRTabMConfig(
                dim_a=dim_a,
                n_horizons=n_h_ch_a,
                k_members=4,
                bottleneck=48,
                seed=int(seed),
                enabled=True,
            )
        ).to(device=device, dtype=torch.float32)
        hook_receipt["attached_hooks"].append(
            f"w3b.F5WiredQRTabMChannelAHead(dim_a={dim_a},n_h={n_h_ch_a},K=4)"
        )

    # --- Optional Channel-B-ONLY 2-Step `H_O2O` `FirstPassageHazardHead` (`T55-AUD-07`) ---
    fp_head_b: Any = None
    if l0.use_ch_b_first_passage:
        w3b_up = load_v15_module("wave3b_clean_validated_upgrades")
        fp_head_b = w3b_up.ChannelBFirstPassageHazardWrapper(
            dim_b=dim_b,
            hidden_dim=32,
            num_steps=2,
            loss_weight=0.25,
            rl_hazard_authority=False,
            enabled=True,
        ).to(device=device, dtype=torch.float32)
        hook_receipt["attached_hooks"].append(
            f"w3b.ChannelBFirstPassageHazardWrapper(dim_b={dim_b},steps=2,rl_auth=False)"
        )

    return {
        "family": fam,
        "seed": int(seed),
        "model": model,
        "wave3_handle": wave3_handle,
        "f5_inv_handle": f5_inv_handle,
        "aux_handles": aux_handles,
        "decoupled_head": decoupled_head,
        "f5_tabm_head": f5_tabm_head,
        "fp_head_b": fp_head_b,
        "hook_receipt": hook_receipt,
    }


def _build_strict_fp32_optimizer(
    params_or_module: Any,
    *,
    optimizer_kind: str,
    lr: float,
    weight_decay: float,
    muon_lr_scale: float,
) -> Any:
    """Build strict IEEE-754 FP32 optimizer (`adamw`, `muon_pe_k5`, `sf_muon_pe_k5`, `0` syncs)."""
    import torch

    if optimizer_kind == "adamw":
        params = (
            params_or_module.parameters()
            if isinstance(params_or_module, torch.nn.Module)
            else params_or_module
        )
        return torch.optim.AdamW(
            params, lr=float(lr), weight_decay=float(weight_decay), foreach=True
        )

    from mars_titan.models.mmarrs.wave4_innovations_sota import (
        ScheduleFreeMuonOptimizer,
    )

    if optimizer_kind == "muon_pe_k5":
        opt = ScheduleFreeMuonOptimizer(
            params_or_module,
            lr=float(lr),
            betas=(0.0, 0.95),
            weight_decay=float(weight_decay),
            muon_lr_scale=float(muon_lr_scale),
            muon_momentum=0.95,
            nesterov_muon=True,
            ns_steps=5,
            rms_match_adamw=True,
            use_polar_express=True,
            use_bf16_ns=False,
        )
        opt.train()
        return opt

    if optimizer_kind == "sf_muon_pe_k5":
        opt = ScheduleFreeMuonOptimizer(
            params_or_module,
            lr=float(lr),
            betas=(0.9, 0.95),
            weight_decay=float(weight_decay),
            muon_lr_scale=float(muon_lr_scale),
            ns_steps=5,
            rms_match_adamw=True,
            use_polar_express=True,
            use_bf16_ns=False,
        )
        opt.train()
        return opt

    raise ValueError(f"Unsupported optimizer_kind={optimizer_kind!r}")


def _verify_zero_ulp_off_invariance(
    family: str,
    sample_session: Mapping[str, Any],
    *,
    cfg: Wave3CampaignConfig,
    device: Any,
    active_fm8_codes: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Prove ALL Wave-3 hooks & decoupled head (`enabled=False`) are `0`-XOR (`W3-AUD-12`)."""
    import torch

    camp = load_v15_module("run_phase2_5family_campaign")
    kit = load_v15_module("wave3_per_family_surgical_upgrade_kit")
    adapter = load_v15_module("v15_decoupled_3channel_intraday10tf_adapter")
    fam = validate_standalone_family(family)

    m_base = camp.build_canonical_family_model(
        fam,
        market=cfg.market,
        hidden_dim=int(cfg.hidden_dim),
        seed=901,
        device=device,
        f4_final_head_only=bool(fam == "F4"),
    )
    m_off = camp.build_canonical_family_model(
        fam,
        market=cfg.market,
        hidden_dim=int(cfg.hidden_dim),
        seed=901,
        device=device,
        f4_final_head_only=bool(fam == "F4"),
    )
    m_base.eval()
    m_off.eval()

    off_cfg_map = {
        "F1": kit.F1Wave3UpgradeConfig(enabled=False),
        "F2": kit.F2Wave3UpgradeConfig(enabled=False),
        "F3": kit.F3Wave3UpgradeConfig(enabled=False),
        "F4": kit.F4Wave3UpgradeConfig(enabled=False),
        "F5": kit.F5Wave3UpgradeConfig(enabled=False),
    }
    h_off = kit.attach_family_wave3_upgrades(fam, m_off, off_cfg_map[fam])
    extra_off: list[Any] = []
    if fam in ("F1", "F2"):
        f12 = load_v15_module("family_specific_original_inventions_f1_f2")
        extra_off.append(
            f12.attach_f1_dds_memory_gate(m_off, f12.DDSSurpriseMemoryConfig(enabled=False))
            if fam == "F1"
            else f12.attach_f2_cayley_so2_cell(
                m_off,
                f12.IrregularCayleySO2Config(enabled=False, hidden_dim=int(cfg.hidden_dim)),
            )
        )
    elif fam in ("F4", "F5"):
        f345 = load_v15_module("family_specific_original_inventions_f3_f4_f5")
        extra_off.append(
            f345.attach_f4_dds_liquid_and_tool_gate(m_off, f345.F4LiquidToolConfig(enabled=False))
            if fam == "F4"
            else f345.attach_f5_oblivious_tree_and_tabm_diversity(
                m_off,
                f345.F5TabularDiversityConfig(
                    enabled=False, in_dim=16, out_dim=int(cfg.hidden_dim)
                ),
            )
        )

    d3_off = adapter.DecoupledThreeChannelHead(
        adapter.DecoupledThreeChannelConfig(dim_a=int(cfg.hidden_dim), dim_b=2, enabled=False)
    ).to(device=device, dtype=torch.float32)

    # Verify Clean Wave 3B switches (`enabled=False`) are literal no-op / 0-XOR too (`#637`!)
    w3b_up = load_v15_module("wave3b_clean_validated_upgrades")
    if (
        w3b_up.attach_single_zero_channel_a_trunk_adapter(
            m_off, fam, dim_a=15, hidden_dim=int(cfg.hidden_dim), enabled=False
        )
        is not None
    ):
        raise RuntimeError(f"ZERO_ULP_OFF_VIOLATION [{fam}]: ch_a_trunk_adapter enabled=False")
    if (
        fam == "F4"
        and w3b_up.attach_f4_pregather_eligible_8tool_upgrade(m_off, enabled=False) is not None
    ):
        raise RuntimeError("ZERO_ULP_OFF_VIOLATION [F4]: f4_pregather_tools enabled=False")
    if (
        fam == "F5"
        and w3b_up.attach_f5_ple_q_numeric_residual(
            m_off, in_num_dim=16, hidden_dim=int(cfg.hidden_dim), enabled=False
        )
        is not None
    ):
        raise RuntimeError("ZERO_ULP_OFF_VIOLATION [F5]: f5_ple_q_numeric_residual enabled=False")
    fp_off = w3b_up.ChannelBFirstPassageHazardWrapper(dim_b=2, enabled=False).to(device=device)
    csmfr_off = w3b_up.SameDaySignedCSMFRHead(
        w3b_up.SameDayCSMFRConfig(hidden_dim=int(cfg.hidden_dim), target_dim=15, enabled=False)
    ).to(device=device)

    def _xor_cnt(ta: Any, tb: Any) -> int:
        a32 = ta.detach().to(dtype=torch.float32).contiguous()
        b32 = tb.detach().to(dtype=torch.float32).contiguous()
        return int(
            torch.bitwise_xor(a32.view(torch.int32), b32.view(torch.int32)).ne(0).sum().item()
        )

    try:
        with torch.no_grad():
            o_base, _ = _forward_standalone_wave3(
                m_base,
                sample_session,
                state=None,
                device=device,
                family=fam,
                active_fm8_codes=active_fm8_codes,
            )
            o_off, _ = _forward_standalone_wave3(
                m_off,
                sample_session,
                state=None,
                device=device,
                family=fam,
                active_fm8_codes=active_fm8_codes,
            )
            xor_alpha = _xor_cnt(o_base["alpha"], o_off["alpha"])
            xor_hidden = _xor_cnt(o_base["hidden"], o_off["hidden"])
            p_mu = o_base["alpha"][:, :1]
            p_sig = o_base["vol"].unsqueeze(-1)
            p_q = p_mu.unsqueeze(-1).expand(-1, -1, len(QUANTILE_LEVELS_9)).contiguous()
            d3_out = d3_off(
                o_base["hidden"],
                torch.zeros((o_base["hidden"].shape[0], 2), device=device, dtype=torch.float32),
                parent_mu=p_mu,
                parent_sigma=p_sig,
                parent_quantiles=p_q,
            )
            xor_d3 = _xor_cnt(p_mu, d3_out.mu_a) + _xor_cnt(p_q, d3_out.quantiles_b)
            fp_loss_off = fp_off.compute_loss(
                torch.zeros((o_base["hidden"].shape[0], 2), device=device, dtype=torch.float32),
                torch.zeros((o_base["hidden"].shape[0],), device=device, dtype=torch.int8),
                torch.zeros((o_base["hidden"].shape[0],), device=device, dtype=torch.int8),
            )
            csmfr_loss_off = csmfr_off.compute_loss(
                o_base["hidden"],
                torch.zeros((o_base["hidden"].shape[0], 15), device=device, dtype=torch.float32),
                torch.ones((o_base["hidden"].shape[0], 15), device=device, dtype=torch.bool),
            )
            if float(fp_loss_off.item()) != 0.0 or float(csmfr_loss_off.item()) != 0.0:
                raise RuntimeError(
                    f"ZERO_ULP_OFF_VIOLATION [{fam}]: fp_off={float(fp_loss_off.item())}, "
                    f"csmfr_off={float(csmfr_loss_off.item())}"
                )
    finally:
        h_off.remove()
        for eh in extra_off:
            if hasattr(eh, "remove"):
                eh.remove()
        del m_base, m_off, d3_off, fp_off, csmfr_off
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_xor = xor_alpha + xor_hidden + xor_d3
    if total_xor != 0:
        raise RuntimeError(
            f"ZERO_ULP_OFF_VIOLATION [{fam}]: xor_alpha={xor_alpha}, "
            f"xor_hidden={xor_hidden}, xor_d3={xor_d3}"
        )
    return {
        "family": fam,
        "xor_alpha": xor_alpha,
        "xor_hidden": xor_hidden,
        "xor_decoupled_off": xor_d3,
        "pass": True,
    }


def _build_channel_inputs(
    hidden: Any,
    sess_dev: Mapping[str, Any],
    *,
    torch_mod: Any,
) -> tuple[Any, Any, Any | None]:
    """Assemble strictly disjoint `(x_a, x_b, x_c)` tensors on device (ZERO host syncs!)."""
    ch_a = sess_dev.get("channel_a_features")
    x_a = torch_mod.cat([hidden, ch_a], dim=-1) if isinstance(ch_a, torch_mod.Tensor) else hidden

    ch_b = sess_dev.get("channel_b_features")
    if isinstance(ch_b, torch_mod.Tensor):
        x_b = ch_b
    else:
        rv = sess_dev["realized_vol"].reshape(-1, 1)
        px = sess_dev["prices"]
        z_rv = px[:, 10:11] if px.ndim == 2 and px.shape[1] > 10 else rv
        x_b = torch_mod.cat([rv, z_rv], dim=-1)

    ch_c = sess_dev.get("channel_c_features")
    x_c = ch_c if isinstance(ch_c, torch_mod.Tensor) else None
    return x_a, x_b, x_c


def _standardize_matured_targets_1d(
    prev_sess: Mapping[str, Any],
    *,
    use_dds_volclock: bool,
    inv_s_train: float,
    torch_mod: Any,
    use_raw_h_o2o: bool = False,
) -> Any:
    """Return `[N, 1]` standardized matured targets matching `prev_preds` units (`W3-R2-1`)."""
    if use_raw_h_o2o and isinstance(prev_sess.get("y_h4"), torch_mod.Tensor):
        y_raw = prev_sess["y_h4"][:, 0]
        vm_p = prev_sess["valid_h4"][:, 0].reshape(-1).bool()
    else:
        yr_p = prev_sess["target_returns"]
        y_raw = yr_p[:, 0] if yr_p.ndim == 2 else yr_p.reshape(-1)
        vm_p = prev_sess["target_valid_mask"].reshape(-1).bool()
    if use_dds_volclock and isinstance(prev_sess.get("dds_sigma"), torch_mod.Tensor):
        y_sc = y_raw / prev_sess["dds_sigma"].clamp_min(1e-4)
    else:
        y_sc = y_raw * float(inv_s_train)
    ok_p = vm_p & torch_mod.isfinite(y_sc)
    return torch_mod.where(ok_p, y_sc, torch_mod.zeros_like(y_sc)).unsqueeze(-1)


def _clone_tensor_tree(obj: Any, *, torch_mod: Any) -> Any:
    """Recursively detach-clone every Tensor leaf (preserving nested container structure)."""
    if isinstance(obj, torch_mod.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_tensor_tree(v, torch_mod=torch_mod) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_tensor_tree(v, torch_mod=torch_mod) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tensor_tree(v, torch_mod=torch_mod) for v in obj)
    return obj


def _copy_tensor_tree_inplace(dst: Any, src: Any, *, torch_mod: Any) -> bool:
    """Copy every Tensor leaf from `src` into `dst` in-place; return False on any mismatch."""
    if isinstance(dst, torch_mod.Tensor):
        if not isinstance(src, torch_mod.Tensor):
            return False
        if dst.shape != src.shape or dst.dtype != src.dtype:
            return False
        dst.copy_(src.detach())
        return True
    if isinstance(dst, dict):
        if not isinstance(src, Mapping) or len(dst) != len(src):
            return False
        for k, dv in dst.items():
            if k not in src:
                return False
            if not _copy_tensor_tree_inplace(dv, src[k], torch_mod=torch_mod):
                return False
        return True
    if isinstance(dst, list | tuple):
        if not isinstance(src, list | tuple) or len(dst) != len(src):
            return False
        for dv, sv in zip(dst, src, strict=True):
            if not _copy_tensor_tree_inplace(dv, sv, torch_mod=torch_mod):
                return False
        return True
    return (dst is None) == (src is None)


def _copy_session_tensors_inplace(
    dst_sess: Mapping[str, Any],
    src_sess: Mapping[str, Any],
    *,
    torch_mod: Any,
) -> bool:
    """Copy every Tensor entry from `src_sess` into `dst_sess` in-place (`0` allocs, exact keys)."""
    for k, sv in src_sess.items():
        if isinstance(sv, torch_mod.Tensor) and k not in dst_sess:
            return False
    for k, dv in dst_sess.items():
        if isinstance(dv, torch_mod.Tensor):
            sv = src_sess.get(k)
            if not isinstance(sv, torch_mod.Tensor) or dv.shape != sv.shape or dv.dtype != sv.dtype:
                return False
            dv.copy_(sv.detach())
    return True


def _extract_maint_diag(out: Mapping[str, Any], *, torch_mod: Any) -> dict[str, Any]:
    """Extract compact tensor diagnostics consumed by `w3_handle.post_step_maintenance`."""
    res: dict[str, Any] = {}
    tw = out.get("arsenal32_tool_weights")
    if isinstance(tw, torch_mod.Tensor):
        res["arsenal32_tool_weights"] = tw.detach()
    diag = out.get("diagnostics")
    if isinstance(diag, Mapping):
        clean_diag: dict[str, Any] = {}
        for dk, dv in diag.items():
            if isinstance(dv, torch_mod.Tensor):
                clean_diag[dk] = dv.detach()
            elif isinstance(dv, Mapping):
                sub: dict[str, Any] = {}
                for sk, sv in dv.items():
                    if isinstance(sv, torch_mod.Tensor):
                        sub[sk] = sv.detach()
                    elif isinstance(sv, list | tuple) and all(
                        isinstance(x, torch_mod.Tensor) for x in sv
                    ):
                        sub[sk] = [x.detach() for x in sv]
                if sub:
                    clean_diag[dk] = sub
        if clean_diag:
            res["diagnostics"] = clean_diag
    return res


def _zero_grads_inplace(modules: Sequence[Any]) -> None:
    """Zero every already-allocated `p.grad` in-place (preserves GPU `data_ptr()` & `None`s)."""
    for mod in modules:
        if mod is None:
            continue
        for p in mod.parameters():
            if p.grad is not None:
                p.grad.zero_()


def _grad_l2_norm_fp64(modules: Sequence[Any], *, torch_mod: Any) -> float:
    """Compute scalar FP64 L2 norm across active `p.grad` buffers (parity check helper only)."""
    sq = 0.0
    for mod in modules:
        if mod is None:
            continue
        for p in mod.parameters():
            if p.grad is not None:
                g64 = p.grad.detach().to(dtype=torch_mod.float64)
                sq += float((g64 * g64).sum().item())
    return math.sqrt(sq)


class _MultiModuleInPlaceSnapshot:
    """Step-0 snapshot/restore across `[model, d3_head, ...]` using `lean.InPlaceStateSnapshot`."""

    def __init__(self, modules: Sequence[Any], camp_mod: Any) -> None:
        lean = camp_mod._import_lean_track_a()
        self._modules = [m for m in modules if m is not None]
        self._snaps = [lean.InPlaceStateSnapshot.capture(m, opt=None) for m in self._modules]
        self._grad_ptrs: dict[int, int] = {}

    def record_grad_ptrs(self) -> None:
        self._grad_ptrs = {
            id(p): int(p.grad.data_ptr())
            for m in self._modules
            for p in m.parameters()
            if p.grad is not None
        }

    def restore(self, *, verify_ptrs: bool = True) -> None:
        for m, snap in zip(self._modules, self._snaps, strict=True):
            snap.restore_inplace(m, opt=None, verify_ptrs=verify_ptrs)
        _zero_grads_inplace(self._modules)
        if verify_ptrs and self._grad_ptrs:
            for m in self._modules:
                for p in m.parameters():
                    exp_ptr = self._grad_ptrs.get(id(p))
                    if exp_ptr is not None and (
                        p.grad is None or int(p.grad.data_ptr()) != exp_ptr
                    ):
                        raise RuntimeError(
                            f"CAPTURED_GRAD_PTR_MUTATED: expected={exp_ptr}, "
                            f"actual={None if p.grad is None else int(p.grad.data_ptr())}"
                        )


def _session_schema_key(
    s_dev: Mapping[str, Any],
    *,
    torch_mod: Any,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    """Canonical `(key, shape, dtype)` signature for multi-slot graph cache (`W3B-CG-POOL-2`)."""
    return tuple(
        sorted(
            (k, tuple(int(d) for d in v.shape), str(v.dtype))
            for k, v in s_dev.items()
            if isinstance(v, torch_mod.Tensor)
        )
    )


class _Wave3TrainCUDAGraphRunner:
    """Static `CUDAGraph` micro-step capture for SSL & SFT (`W3-PERF-4`, `W3B-CG-POOL-2`)."""

    def __init__(
        self,
        *,
        stage: str,
        family: str,
        modules: Sequence[Any],
        step_fn: Any,
        device: Any,
        stream: Any,
        camp_mod: Any,
        max_recaptures: int = 24,
        max_schema_slots: int = 1,
    ) -> None:
        import torch

        self.stage = stage
        self.family = family
        self._modules = [m for m in modules if m is not None]
        self._step_fn = step_fn
        self.device = device
        if stream is not None:
            self.stream = stream
        else:
            cur_s = torch.cuda.current_stream(device)
            def_s = torch.cuda.default_stream(device)
            self.stream = cur_s if cur_s != def_s else torch.cuda.Stream(device=device)
        self._camp = camp_mod
        self.max_schema_slots = max(1, int(max_schema_slots))
        self.pool = torch.cuda.graph_pool_handle() if self.max_schema_slots == 1 else None
        self.max_recaptures = int(max_recaptures)
        self._schema_runners: dict[Any, _Wave3TrainCUDAGraphRunner] = {}
        self._schema_order: list[Any] = []

        self._graph: Any = None
        self._static_sess: dict[str, Any] | None = None
        self._static_state_in: Any = None
        self._static_scale: Any = None
        self._static_loss_a: Any = None
        self._static_loss_b: Any = None
        self._static_pred: Any = None
        self._static_state_out: Any = None
        self._static_maint_out: dict[str, Any] | None = None

        self._parity_verified: bool = False
        self.disabled: bool = False
        self.status: str = "uninitialized"
        self.replays: int = 0
        self.recaptures: int = 0
        self.eager_fallbacks: int = 0
        self.parity_max_abs_diff: float | None = None

    def release(self) -> None:
        if self._schema_runners:
            if self.stream is not None and hasattr(self.stream, "synchronize"):
                self.stream.synchronize()
            for sub in self._schema_runners.values():
                sub.release()
            self._schema_runners.clear()
            self._schema_order.clear()
        self._graph = None
        self._static_sess = None
        self._static_state_in = None
        self._static_scale = None
        self._static_loss_a = None
        self._static_loss_b = None
        self._static_pred = None
        self._static_state_out = None
        self._static_maint_out = None

    def _capture_for_shape(self, s_dev: Mapping[str, Any], state_in: Any, scale_t: Any) -> bool:
        import torch

        if self._graph is not None:
            if self.recaptures >= self.max_recaptures:
                return False
            self.recaptures += 1
            # `W3B-CG-POOL-2`: never re-capture into a reused private graph pool on PyTorch 2.14!
            if self.stream is not None and hasattr(self.stream, "synchronize"):
                self.stream.synchronize()
            self.release()
            gc.collect()
            self.pool = torch.cuda.graph_pool_handle()
        self._graph = None

        snap = _MultiModuleInPlaceSnapshot(self._modules, self._camp)
        try:
            static_sess = _clone_tensor_tree(dict(s_dev), torch_mod=torch)
            static_state_in = _clone_tensor_tree(state_in, torch_mod=torch)
            static_scale = scale_t.detach().clone().to(device=self.device, dtype=torch.float32)

            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            # 1) Eager step-0 reference (also allocates exact active `p.grad` buffers!)
            with torch.cuda.stream(self.stream):
                _zero_grads_inplace(self._modules)
                la_e, lb_e, pred_e, st_e, maint_e = self._step_fn(
                    static_sess, static_state_in, static_scale
                )
            self.stream.synchronize()
            snap.record_grad_ptrs()

            ref_la = float(la_e.detach().item())
            ref_pred = pred_e.detach().clone() if isinstance(pred_e, torch.Tensor) else None
            ref_gn = _grad_l2_norm_fp64(self._modules, torch_mod=torch)

            static_loss_a = la_e.detach().clone()
            static_loss_b = (
                lb_e.detach().clone()
                if isinstance(lb_e, torch.Tensor)
                else torch.zeros((), device=self.device, dtype=torch.float32)
            )
            static_pred = pred_e.detach().clone() if isinstance(pred_e, torch.Tensor) else None
            static_state_out = _clone_tensor_tree(st_e, torch_mod=torch)
            static_maint_out = _clone_tensor_tree(maint_e, torch_mod=torch)

            snap.restore(verify_ptrs=True)
            # 2) Two warm-up runs on capture stream
            with torch.cuda.stream(self.stream):
                for _ in range(2):
                    _zero_grads_inplace(self._modules)
                    self._step_fn(static_sess, static_state_in, static_scale)
            self.stream.synchronize()
            snap.restore(verify_ptrs=True)

            # 3) Capture pure micro-step (`forward + loss + scaled backward + static copies`)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool, stream=self.stream):
                la_c, lb_c, pred_c, st_c, maint_c = self._step_fn(
                    static_sess, static_state_in, static_scale
                )
                static_loss_a.copy_(la_c.detach())
                if isinstance(lb_c, torch.Tensor):
                    static_loss_b.copy_(lb_c.detach())
                if static_pred is not None and isinstance(pred_c, torch.Tensor):
                    static_pred.copy_(pred_c.detach())
                if not _copy_tensor_tree_inplace(static_state_out, st_c, torch_mod=torch):
                    raise RuntimeError("STATE_OUT_SHAPE_MISMATCH_IN_CAPTURE")
                if not _copy_tensor_tree_inplace(static_maint_out, maint_c, torch_mod=torch):
                    raise RuntimeError("MAINT_OUT_SHAPE_MISMATCH_IN_CAPTURE")
            self.stream.synchronize()
            snap.restore(verify_ptrs=True)

            # 4) Step-0 Eager vs Captured-Graph parity verification (first capture only!)
            if not self._parity_verified:
                with torch.cuda.stream(self.stream):
                    g.replay()
                self.stream.synchronize()
                g_la = float(static_loss_a.item())
                g_gn = _grad_l2_norm_fp64(self._modules, torch_mod=torch)
                diff_la = abs(g_la - ref_la)
                diff_pred = (
                    float((static_pred - ref_pred).abs().max().item())
                    if (ref_pred is not None and static_pred is not None)
                    else 0.0
                )
                diff_gn = abs(g_gn - ref_gn)
                snap.restore(verify_ptrs=True)

                tol_la = 1e-5 * max(1.0, abs(ref_la))
                tol_pred = (
                    1e-5 * max(1.0, float(ref_pred.abs().max().item()))
                    if ref_pred is not None
                    else 1e-5
                )
                tol_gn = 1e-4 * max(1.0, abs(ref_gn))
                if not (
                    math.isfinite(diff_la)
                    and math.isfinite(diff_pred)
                    and math.isfinite(diff_gn)
                    and diff_la <= tol_la
                    and diff_pred <= tol_pred
                    and diff_gn <= tol_gn
                ):
                    raise RuntimeError(
                        f"PARITY_FAIL(loss={diff_la:.2e},pred={diff_pred:.2e},gn={diff_gn:.2e})"
                    )
                self._parity_verified = True
                self.parity_max_abs_diff = round(max(diff_la, diff_pred), 10)

            self._graph = g
            self._static_sess = static_sess
            self._static_state_in = static_state_in
            self._static_scale = static_scale
            self._static_loss_a = static_loss_a
            self._static_loss_b = static_loss_b
            self._static_pred = static_pred
            self._static_state_out = static_state_out
            self._static_maint_out = static_maint_out
            self.status = "captured_verified"
            return True
        except Exception as exc:
            try:
                snap.restore(verify_ptrs=False)
            except Exception:
                pass
            self.release()
            self.disabled = True
            self.status = f"fallback_eager: {type(exc).__name__}: {str(exc)[:180]}"
            return False

    def try_step(
        self,
        s_dev: Mapping[str, Any],
        state_in: Any,
        scale_t: Any,
        *,
        allow_capture: bool,
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]] | None:
        """Replay captured micro-step on `(s_dev, state_in, scale_t)` or return `None` for eager."""
        import torch

        if self.disabled or state_in is None:
            self.eager_fallbacks += 1
            return None

        if self.max_schema_slots > 1:
            skey = _session_schema_key(s_dev, torch_mod=torch)
            sub = self._schema_runners.get(skey)
            if sub is None:
                if not allow_capture:
                    self.eager_fallbacks += 1
                    return None
                while len(self._schema_runners) >= self.max_schema_slots:
                    evict_k = self._schema_order.pop(0)
                    old_sub = self._schema_runners.pop(evict_k, None)
                    if old_sub is not None:
                        if old_sub.stream is not None and hasattr(old_sub.stream, "synchronize"):
                            old_sub.stream.synchronize()
                        old_sub.release()
                        gc.collect()
                        self.recaptures += 1
                sub = _Wave3TrainCUDAGraphRunner(
                    stage=self.stage,
                    family=self.family,
                    modules=self._modules,
                    step_fn=self._step_fn,
                    device=self.device,
                    stream=self.stream,
                    camp_mod=self._camp,
                    max_recaptures=self.max_recaptures,
                    max_schema_slots=1,
                )
                self._schema_runners[skey] = sub
                self._schema_order.append(skey)
            else:
                if skey in self._schema_order:
                    self._schema_order.remove(skey)
                self._schema_order.append(skey)
            prev_rep, prev_rec, prev_eag = sub.replays, sub.recaptures, sub.eager_fallbacks
            res = sub.try_step(s_dev, state_in, scale_t, allow_capture=allow_capture)
            self.replays += sub.replays - prev_rep
            self.recaptures += sub.recaptures - prev_rec
            self.eager_fallbacks += sub.eager_fallbacks - prev_eag
            if sub.parity_max_abs_diff is not None:
                self.parity_max_abs_diff = max(
                    self.parity_max_abs_diff or 0.0, float(sub.parity_max_abs_diff)
                )
            statuses = [r.status for r in self._schema_runners.values()]
            if statuses and all(st == "captured_verified" for st in statuses):
                self.status = "captured_verified"
            elif statuses:
                self.status = next(
                    (st for st in statuses if st != "captured_verified"), statuses[-1]
                )
            return res

        need_capture = self._graph is None
        if not need_capture:
            ok_s = _copy_session_tensors_inplace(self._static_sess or {}, s_dev, torch_mod=torch)
            ok_st = _copy_tensor_tree_inplace(self._static_state_in, state_in, torch_mod=torch)
            if not (ok_s and ok_st):
                need_capture = True

        if need_capture:
            if not allow_capture:
                self.eager_fallbacks += 1
                return None
            if not self._capture_for_shape(s_dev, state_in, scale_t):
                self.eager_fallbacks += 1
                return None
            # Reload fresh inputs into the newly captured static buffers before replay
            _copy_session_tensors_inplace(self._static_sess or {}, s_dev, torch_mod=torch)
            _copy_tensor_tree_inplace(self._static_state_in, state_in, torch_mod=torch)

        caller_stream = torch.cuda.current_stream(self.device)
        if caller_stream != self.stream:
            self.stream.wait_stream(caller_stream)
        with torch.cuda.stream(self.stream):
            self._static_scale.copy_(scale_t)
            self._graph.replay()
        if caller_stream != self.stream:
            caller_stream.wait_stream(self.stream)
        self.replays += 1
        out_state = _clone_tensor_tree(self._static_state_out, torch_mod=torch)
        _align_state_prices_id(out_state, s_dev)
        out_pred = (
            self._static_pred.detach().clone()
            if isinstance(self._static_pred, torch.Tensor)
            else None
        )
        return (
            self._static_loss_a.detach(),
            self._static_loss_b.detach(),
            out_pred,
            out_state,
            self._static_maint_out or {},
        )


class _Wave3EvalCUDAGraphRunner:
    """Static `torch.no_grad()` `CUDAGraph` runner for val & eval (`W3-PERF-4`, safe fallback)."""

    def __init__(
        self,
        *,
        family: str,
        modules: Sequence[Any],
        eval_fn: Any,
        device: Any,
        camp_mod: Any,
        stream: Any = None,
        max_recaptures: int = 24,
    ) -> None:
        import torch

        self.family = family
        self._modules = [m for m in modules if m is not None]
        self._eval_fn = eval_fn
        self.device = device
        if stream is not None:
            self.stream = stream
        else:
            cur_s = torch.cuda.current_stream(device)
            def_s = torch.cuda.default_stream(device)
            self.stream = cur_s if cur_s != def_s else torch.cuda.Stream(device=device)
        self._camp = camp_mod
        self.pool = torch.cuda.graph_pool_handle()
        self.max_recaptures = int(max_recaptures)

        self._graph: Any = None
        self._static_sess: dict[str, Any] | None = None
        self._static_state_in: Any = None
        self._static_outs: Any = None
        self._static_state_out: Any = None
        self._parity_verified: bool = False
        self.disabled: bool = False
        self.status: str = "uninitialized"
        self.replays: int = 0
        self.recaptures: int = 0

    def release(self) -> None:
        self._graph = None
        self._static_sess = None
        self._static_state_in = None
        self._static_outs = None
        self._static_state_out = None

    def _capture_for_shape(self, s_dev: Mapping[str, Any], state_in: Any) -> bool:
        import torch

        if self._graph is not None:
            if self.recaptures >= self.max_recaptures:
                return False
            self.recaptures += 1
            if self.stream is not None and hasattr(self.stream, "synchronize"):
                self.stream.synchronize()
            self.release()
            gc.collect()
            self.pool = torch.cuda.graph_pool_handle()
        self._graph = None

        snap = _MultiModuleInPlaceSnapshot(self._modules, self._camp)
        try:
            static_sess = _clone_tensor_tree(dict(s_dev), torch_mod=torch)
            static_state_in = _clone_tensor_tree(state_in, torch_mod=torch)

            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream), torch.no_grad():
                outs_e, st_e = self._eval_fn(static_sess, static_state_in)
            self.stream.synchronize()
            ref_first = outs_e[0].detach().clone()
            static_outs = _clone_tensor_tree(outs_e, torch_mod=torch)
            static_state_out = _clone_tensor_tree(st_e, torch_mod=torch)

            snap.restore(verify_ptrs=True)
            with torch.cuda.stream(self.stream), torch.no_grad():
                for _ in range(2):
                    self._eval_fn(static_sess, static_state_in)
            self.stream.synchronize()
            snap.restore(verify_ptrs=True)

            g = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(g, pool=self.pool, stream=self.stream),
                torch.no_grad(),
            ):
                outs_c, st_c = self._eval_fn(static_sess, static_state_in)
                if not _copy_tensor_tree_inplace(static_outs, outs_c, torch_mod=torch):
                    raise RuntimeError("EVAL_OUT_SHAPE_MISMATCH_IN_CAPTURE")
                if not _copy_tensor_tree_inplace(static_state_out, st_c, torch_mod=torch):
                    raise RuntimeError("EVAL_STATE_OUT_SHAPE_MISMATCH_IN_CAPTURE")
            self.stream.synchronize()
            snap.restore(verify_ptrs=True)

            if not self._parity_verified:
                with torch.cuda.stream(self.stream), torch.no_grad():
                    g.replay()
                self.stream.synchronize()
                diff = float((static_outs[0] - ref_first).abs().max().item())
                tol = 1e-5 * max(1.0, float(ref_first.abs().max().item()))
                snap.restore(verify_ptrs=True)
                if not (math.isfinite(diff) and diff <= tol):
                    raise RuntimeError(f"EVAL_PARITY_FAIL(diff={diff:.2e} > {tol:.2e})")
                self._parity_verified = True

            self._graph = g
            self._static_sess = static_sess
            self._static_state_in = static_state_in
            self._static_outs = static_outs
            self._static_state_out = static_state_out
            self.status = "captured_verified"
            return True
        except Exception as exc:
            try:
                snap.restore(verify_ptrs=False)
            except Exception:
                pass
            self.release()
            self.disabled = True
            self.status = f"fallback_eager: {type(exc).__name__}: {str(exc)[:180]}"
            return False

    def try_eval(self, s_dev: Mapping[str, Any], state_in: Any) -> tuple[Any, Any] | None:
        import torch

        if self.disabled or state_in is None:
            return None
        need_capture = self._graph is None
        if not need_capture:
            ok_s = _copy_session_tensors_inplace(self._static_sess or {}, s_dev, torch_mod=torch)
            ok_st = _copy_tensor_tree_inplace(self._static_state_in, state_in, torch_mod=torch)
            if not (ok_s and ok_st):
                need_capture = True
        if need_capture:
            if not self._capture_for_shape(s_dev, state_in):
                return None
            _copy_session_tensors_inplace(self._static_sess or {}, s_dev, torch_mod=torch)
            _copy_tensor_tree_inplace(self._static_state_in, state_in, torch_mod=torch)

        caller_stream = torch.cuda.current_stream(self.device)
        if caller_stream != self.stream:
            self.stream.wait_stream(caller_stream)
        with torch.cuda.stream(self.stream), torch.no_grad():
            self._graph.replay()
        if caller_stream != self.stream:
            caller_stream.wait_stream(self.stream)
        self.replays += 1
        out_state = _clone_tensor_tree(self._static_state_out, torch_mod=torch)
        _align_state_prices_id(out_state, s_dev)
        return self._static_outs, out_state


def _shallow_copy_dicts(obj: Any) -> Any:
    """Shallow-copy dict/list containers while preserving exact Tensor leaf `data_ptr()`s."""
    if isinstance(obj, dict):
        return {k: _shallow_copy_dicts(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_shallow_copy_dicts(v) for v in obj]
    return obj


def _tree_max_abs_diff_and_amax(a: Any, b: Any, *, torch_mod: Any) -> tuple[float, float]:
    """Compute `(max_abs_diff, max_ref_abs)` recursively across Tensor leaves (parity check)."""
    if isinstance(a, torch_mod.Tensor) and isinstance(b, torch_mod.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return float("inf"), 1.0
        if a.numel() == 0:
            return 0.0, 0.0
        if a.dtype == torch_mod.bool:
            return (0.0 if bool(torch_mod.equal(a, b)) else 1.0), 1.0
        a64 = a.detach().to(dtype=torch_mod.float64)
        b64 = b.detach().to(dtype=torch_mod.float64)
        if not bool((torch_mod.isfinite(a64) == torch_mod.isfinite(b64)).all().item()):
            return float("inf"), 1.0
        fin = torch_mod.isfinite(a64)
        if not bool(fin.any().item()):
            return 0.0, 0.0
        return float((a64[fin] - b64[fin]).abs().max().item()), float(b64[fin].abs().max().item())
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if len(a) != len(b):
            return float("inf"), 1.0
        md, ma = 0.0, 0.0
        for k, av in a.items():
            if k not in b:
                return float("inf"), 1.0
            d, m = _tree_max_abs_diff_and_amax(av, b[k], torch_mod=torch_mod)
            md, ma = max(md, d), max(ma, m)
        return md, ma
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        if len(a) != len(b):
            return float("inf"), 1.0
        md, ma = 0.0, 0.0
        for av, bv in zip(a, b, strict=True):
            d, m = _tree_max_abs_diff_and_amax(av, bv, torch_mod=torch_mod)
            md, ma = max(md, d), max(ma, m)
        return md, ma
    return 0.0, 0.0


class _Wave3MaturedCUDAGraphRunner:
    """Static `torch.no_grad()` `CUDAGraph` runner for `step_matured_causal` (`W3-MAT-3`).

    Captures steady-state matured memory writes (`keep_grad=False`) from matured call #1 onward
    (call #0 runs eagerly so `mem_3_fm8` / `titans_state` / `_dds_ema_dir` schema is allocated),
    aligns `last_batch_prices_id` (`W3-MAT-2`) on static capture copies so pre-memory encoding is
    NEVER redundantly re-run, verifies full state-tree parity (`<= 1e-5`), and falls back safely
    to eager on any mismatch or capture restriction.
    """

    def __init__(
        self,
        *,
        stage: str,
        family: str,
        modules: Sequence[Any],
        mat_fn: Any,
        device: Any,
        camp_mod: Any,
        stream: Any = None,
        max_recaptures: int = 24,
    ) -> None:
        import torch

        self.stage = stage
        self.family = family
        self._modules = [m for m in modules if m is not None]
        self._mat_fn = mat_fn
        self.device = device
        if stream is not None:
            self.stream = stream
        elif device.type == "cuda":
            cur_s = torch.cuda.current_stream(device)
            def_s = torch.cuda.default_stream(device)
            self.stream = cur_s if cur_s != def_s else torch.cuda.Stream(device=device)
        else:
            self.stream = None
        self._camp = camp_mod
        self.pool = torch.cuda.graph_pool_handle() if device.type == "cuda" else None
        self.max_recaptures = int(max_recaptures)

        self._graph: Any = None
        self._static_state_in: Any = None
        self._static_prev_sess: dict[str, Any] | None = None
        self._static_y_prev: Any = None
        self._static_prev_preds: Any = None
        self._static_state_out: Any = None

        self._parity_verified: bool = False
        self.disabled: bool = device.type != "cuda"
        self.status: str = "uninitialized" if device.type == "cuda" else "disabled_non_cuda"
        self.replays: int = 0
        self.recaptures: int = 0
        self.eager_fallbacks: int = 0
        self.parity_max_abs_diff: float | None = None
        self._replay_wall_s: float = 0.0

    @property
    def ms_per_replay(self) -> float | None:
        if self.replays <= 0:
            return None
        return round(1000.0 * self._replay_wall_s / float(self.replays), 3)

    def release(self) -> None:
        self._graph = None
        self._static_state_in = None
        self._static_prev_sess = None
        self._static_y_prev = None
        self._static_prev_preds = None
        self._static_state_out = None

    def _capture_for_shape(
        self,
        state_in: Any,
        prev_sess: Mapping[str, Any],
        y_prev: Any,
        prev_preds: Any,
    ) -> bool:
        import torch

        if self._graph is not None:
            if self.recaptures >= self.max_recaptures:
                return False
            self.recaptures += 1
            if self.stream is not None and hasattr(self.stream, "synchronize"):
                self.stream.synchronize()
            self.release()
            gc.collect()
            self.pool = torch.cuda.graph_pool_handle()
        self._graph = None

        snap = _MultiModuleInPlaceSnapshot(self._modules, self._camp)
        try:
            orig_state_in = _clone_tensor_tree(state_in, torch_mod=torch)
            static_state_in = _clone_tensor_tree(state_in, torch_mod=torch)
            static_prev_sess = _clone_tensor_tree(dict(prev_sess), torch_mod=torch)
            static_y_prev = y_prev.detach().clone()
            static_prev_preds = (
                prev_preds.detach().clone() if isinstance(prev_preds, torch.Tensor) else None
            )
            _align_state_prices_id(static_state_in, static_prev_sess)

            def _reset_inputs() -> None:
                snap.restore(verify_ptrs=True)
                _copy_tensor_tree_inplace(static_state_in, orig_state_in, torch_mod=torch)
                _align_state_prices_id(static_state_in, static_prev_sess)

            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            # 1) Eager reference run (strictly on `self.stream`)
            with torch.cuda.stream(self.stream), torch.no_grad():
                st_e = self._mat_fn(
                    _shallow_copy_dicts(static_state_in),
                    static_prev_sess,
                    static_y_prev,
                    static_prev_preds,
                )
            self.stream.synchronize()
            if not isinstance(st_e, dict):
                raise RuntimeError(f"MAT_NON_DICT_STATE: {type(st_e).__name__}")
            ref_state_out = _clone_tensor_tree(st_e, torch_mod=torch)
            static_state_out = _clone_tensor_tree(st_e, torch_mod=torch)

            # 2) Two warm-up runs on `self.stream`
            for _ in range(2):
                _reset_inputs()
                with torch.cuda.stream(self.stream), torch.no_grad():
                    self._mat_fn(
                        _shallow_copy_dicts(static_state_in),
                        static_prev_sess,
                        static_y_prev,
                        static_prev_preds,
                    )
                self.stream.synchronize()
            _reset_inputs()

            # 3) Capture pure `step_matured_causal` + static output copy
            g = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(g, pool=self.pool, stream=self.stream),
                torch.no_grad(),
            ):
                st_c = self._mat_fn(
                    _shallow_copy_dicts(static_state_in),
                    static_prev_sess,
                    static_y_prev,
                    static_prev_preds,
                )
                if not _copy_tensor_tree_inplace(static_state_out, st_c, torch_mod=torch):
                    raise RuntimeError("MAT_STATE_OUT_SHAPE_MISMATCH_IN_CAPTURE")
            self.stream.synchronize()
            _reset_inputs()

            # 4) Step-0 full state-tree parity guard (first capture only)
            if not self._parity_verified:
                with torch.cuda.stream(self.stream), torch.no_grad():
                    g.replay()
                self.stream.synchronize()
                diff, amax = _tree_max_abs_diff_and_amax(
                    static_state_out, ref_state_out, torch_mod=torch
                )
                tol = 1e-5 * max(1.0, amax)
                _reset_inputs()
                if not (math.isfinite(diff) and diff <= tol):
                    raise RuntimeError(f"MAT_PARITY_FAIL(diff={diff:.2e} > {tol:.2e})")
                self._parity_verified = True
                self.parity_max_abs_diff = round(diff, 10)

            self._graph = g
            self._static_state_in = static_state_in
            self._static_prev_sess = static_prev_sess
            self._static_y_prev = static_y_prev
            self._static_prev_preds = static_prev_preds
            self._static_state_out = static_state_out
            self.status = "captured_verified"
            return True
        except Exception as exc:
            try:
                snap.restore(verify_ptrs=False)
            except Exception:
                pass
            self.release()
            self.disabled = True
            self.status = f"fallback_eager: {type(exc).__name__}: {str(exc)[:180]}"
            return False

    def try_step_matured(
        self,
        state_in: Any,
        prev_sess: Mapping[str, Any],
        y_prev: Any,
        prev_preds: Any,
        *,
        allow_capture: bool,
    ) -> dict[str, Any] | None:
        """Replay captured `step_matured_causal` or return `None` for safe eager fallback."""
        import torch

        if self.disabled or not isinstance(state_in, dict):
            self.eager_fallbacks += 1
            return None

        need_capture = self._graph is None
        if not need_capture:
            ok_st = _copy_tensor_tree_inplace(self._static_state_in, state_in, torch_mod=torch)
            ok_s = _copy_session_tensors_inplace(
                self._static_prev_sess or {}, prev_sess, torch_mod=torch
            )
            ok_y = _copy_tensor_tree_inplace(self._static_y_prev, y_prev, torch_mod=torch)
            ok_p = _copy_tensor_tree_inplace(self._static_prev_preds, prev_preds, torch_mod=torch)
            if not (ok_st and ok_s and ok_y and ok_p):
                need_capture = True

        if need_capture:
            if not allow_capture:
                self.eager_fallbacks += 1
                return None
            if not self._capture_for_shape(state_in, prev_sess, y_prev, prev_preds):
                self.eager_fallbacks += 1
                return None
            _copy_tensor_tree_inplace(self._static_state_in, state_in, torch_mod=torch)
            _copy_session_tensors_inplace(self._static_prev_sess or {}, prev_sess, torch_mod=torch)
            _copy_tensor_tree_inplace(self._static_y_prev, y_prev, torch_mod=torch)
            _copy_tensor_tree_inplace(self._static_prev_preds, prev_preds, torch_mod=torch)

        _align_state_prices_id(self._static_state_in, self._static_prev_sess)
        t_r0 = time.perf_counter()
        caller_stream = torch.cuda.current_stream(self.device)
        if caller_stream != self.stream:
            self.stream.wait_stream(caller_stream)
        with torch.cuda.stream(self.stream), torch.no_grad():
            self._graph.replay()
        if caller_stream != self.stream:
            caller_stream.wait_stream(self.stream)
        self._replay_wall_s += time.perf_counter() - t_r0
        self.replays += 1
        return _clone_tensor_tree(self._static_state_out, torch_mod=torch)


def _pack_dense_arrays(
    sessions: Sequence[Mapping[str, Any]],
    pred_bundle: Mapping[str, Any],
    *,
    max_n: int,
    use_raw_h_o2o: bool = False,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    import numpy as np

    t_len = len(sessions)
    days = np.zeros((t_len,), dtype=np.int64)
    y_pred = np.zeros((t_len, max_n), dtype=np.float64)
    y_true = np.zeros((t_len, max_n), dtype=np.float64)
    vm = np.zeros((t_len, max_n), dtype=bool)
    aids = np.full((t_len, max_n), -1, dtype=np.int64)
    qs = np.zeros((t_len, max_n, 9), dtype=np.float64)
    sig = np.full((t_len, max_n), 0.015, dtype=np.float64)

    for t, sess in enumerate(sessions):
        days[t] = int(sess["day_int"])
        p_t = np.asarray(pred_bundle["preds"][t], dtype=np.float64).reshape(-1)
        q_t = np.asarray(pred_bundle["quantiles"][t], dtype=np.float64)
        s_t = np.asarray(pred_bundle["sigmas"][t], dtype=np.float64).reshape(-1)
        if use_raw_h_o2o and "y_h4" in sess and "valid_h4" in sess:
            y_t = sess["y_h4"][:, 0].detach().cpu().numpy().astype(np.float64).reshape(-1)
            v_t = sess["valid_h4"][:, 0].detach().cpu().numpy().astype(bool).reshape(-1)
        else:
            y_raw = sess["target_returns"].detach().cpu().numpy().astype(np.float64)
            y_t = y_raw[:, 0].reshape(-1) if y_raw.ndim == 2 else y_raw.reshape(-1)
            v_t = sess["target_valid_mask"].detach().cpu().numpy().astype(bool).reshape(-1)
        a_t = sess["asset_ids"].detach().cpu().numpy().astype(np.int64).reshape(-1)
        n = min(max_n, len(p_t), len(y_t), len(v_t), len(a_t))
        if n <= 0:
            continue
        ok = v_t[:n] & np.isfinite(p_t[:n]) & np.isfinite(y_t[:n])
        y_pred[t, :n] = np.where(ok, p_t[:n], 0.0)
        y_true[t, :n] = np.where(ok, y_t[:n], 0.0)
        vm[t, :n] = ok
        aids[t, :n] = a_t[:n]
        sig[t, :n] = np.where(ok & np.isfinite(s_t[:n]) & (s_t[:n] > 1e-6), s_t[:n], 0.015)
        if q_t.ndim == 2 and q_t.shape[1] >= 9:
            qs[t, :n, :] = np.where(np.isfinite(q_t[:n, :9]), q_t[:n, :9], 0.0)
    return days, y_pred, y_true, vm, aids, qs, sig


def seed_everything(seed: int) -> None:
    """Deterministic global RNG seed across Python, NumPy, and PyTorch."""
    from mars_titan.v15.campaigns.canonical_family_factory import (
        seed_everything as _seed_everything,
    )

    _seed_everything(seed)


def build_canonical_family_model(*args: Any, **kwargs: Any) -> Any:
    """Construct a strictly standalone canonical `F1..F5` family model (`#419`)."""
    from mars_titan.v15.campaigns.canonical_family_factory import (
        build_canonical_family_model as _build_canonical_family_model,
    )

    return _build_canonical_family_model(*args, **kwargs)


def _session_to_device(session: Mapping[str, Any], device: Any) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for k, v in session.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device)
        else:
            out[k] = v
    return out


def _asof_weight_valid_mask(sess: Mapping[str, Any], device: Any) -> Any:
    """H1 causal guard: strictly as-of tradability mask (NEVER future `target_valid_mask`/`y`)."""
    import torch

    fva = sess.get("feature_valid_asof")
    if isinstance(fva, torch.Tensor):
        return fva.to(device=device, dtype=torch.bool)
    aids = sess["asset_ids"].to(device=device)
    px = sess["prices"].to(device=device)
    rv = sess["realized_vol"].to(device=device)
    return (aids > 0) & torch.isfinite(px).all(dim=-1) & torch.isfinite(rv)


def forward_model_unified(
    model: Any,
    session: Mapping[str, Any],
    *,
    device: Any,
    state: dict[str, Any] | None = None,
    use_etblom: bool = False,
    use_coherent_dist_v2: bool = False,
    use_bugfix_metrics_v2: bool = False,
) -> dict[str, Any]:
    """Run canonical `F1..F5` and extract standardized `(alpha, quantiles, vol, hidden)`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _ = use_bugfix_metrics_v2
    batch = _session_to_device(session, device)
    strip_keys = (
        "target_returns",
        "y_returns",
        "target_y",
        "target_valid_mask",
        "micro_noise_target",
        "target_valid_h",
        "target_maturity_day_h",
        "feature_valid_asof",
        "ssl_next_high",
        "ssl_next_low",
        "ssl_next_dv",
        "ssl_next_valid_mask",
        "ssl_next_day_int",
        "sim_real_gap_ret",
        "sim_real_o2c_ret",
        "sim_real_c2c_ret",
        "sim_real_valid_mask",
        "sim_real_open_quality_flags_u16",
        "sim_real_exit_gap_by_uid",
        "sim_real_exit_o2c_by_uid",
        "sim_real_exit_open_quality_flags_by_uid",
        "sim_real_tape_kind",
        "raw_target_returns_1d",
    )
    safe_batch = {k: v for k, v in batch.items() if k not in strip_keys}
    if hasattr(model, "forward_session") and callable(model.forward_session):
        raw = model.forward_session(safe_batch, state=state)
    else:
        raw = model(safe_batch, state=state)

    if isinstance(raw, tuple) and len(raw) >= 1:
        raw = raw[0]

    if not isinstance(raw, Mapping):
        raise TypeError(f"Model {type(model).__name__} returned non-mapping output {type(raw)}")

    n_a = int(batch["prices"].shape[0])
    alpha_raw = raw.get("alpha", raw.get("pred_return"))
    if not isinstance(alpha_raw, torch.Tensor):
        raise KeyError(f"Model {type(model).__name__} output missing 'alpha'/'pred_return'")
    alpha = alpha_raw.float()
    if alpha.ndim == 1:
        alpha = alpha.unsqueeze(-1)

    h_raw = None
    for hk in ("final_hidden", "hidden", "h", "h_final", "latent", "h_out"):
        cand = raw.get(hk)
        if isinstance(cand, torch.Tensor) and cand.ndim == 2 and int(cand.shape[0]) == n_a:
            h_raw = cand.float()
            break
    if h_raw is None:
        h_raw = alpha if alpha.shape[-1] >= 4 else F.pad(alpha, (0, 64 - alpha.shape[-1]))

    asof_vm = _asof_weight_valid_mask(batch, device)

    et_aux: dict[str, Any] = {}
    et_organ = getattr(model, "v15_etblom_organ", None)
    if use_etblom and isinstance(et_organ, nn.Module):
        h_enriched, et_aux = et_organ(
            h_raw,
            valid_mask=asof_vm,
            fm8_partition_id=batch.get("fm8_partition_id"),
        )
        alpha = et_organ.refine_alpha(alpha, h_raw, h_enriched)
        h_raw = h_enriched

    cd_head = getattr(model, "v15_coherent_dist_head", None)
    if use_coherent_dist_v2 and isinstance(cd_head, nn.Module):
        dist = cd_head(h_raw, batch["realized_vol"], valid_mask=asof_vm)
        res_cd: dict[str, Any] = {
            "alpha": dist.mean.unsqueeze(-1).float(),
            "quantiles": dist.quantiles.float(),
            "vol": dist.std.float(),
            "prob_up": dist.p_up.float(),
            "es05": dist.es05.float(),
            "var05": dist.var05.float(),
            "hidden": h_raw,
            "coherent_dist": dist,
        }
        ep_std_raw = raw.get("tabm_epistemic_std")
        if isinstance(ep_std_raw, torch.Tensor) and int(ep_std_raw.shape[0]) == n_a:
            res_cd["epistemic_std"] = (
                ep_std_raw[:, 0].float() if ep_std_raw.ndim >= 2 else ep_std_raw.float()
            )
        for ak, av in et_aux.items():
            if isinstance(av, torch.Tensor):
                res_cd[ak] = av
        return res_cd

    q_raw = raw.get("quantiles")
    if isinstance(q_raw, torch.Tensor):
        qf = q_raw.float()
        if qf.ndim == 3:
            qf = qf[:, 0, :]
    else:
        spread = batch["realized_vol"].float().unsqueeze(-1).clamp_min(1e-3)
        z_levels = torch.tensor(
            [-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326],
            device=device,
            dtype=torch.float32,
        )
        qf = alpha[:, :1] + spread * z_levels.unsqueeze(0)

    q_sorted, _ = torch.sort(qf, dim=-1)

    vol_raw = raw.get("vol", raw.get("sigma", batch["realized_vol"]))
    vol = vol_raw.float()
    if vol.ndim == 2:
        vol = vol[:, 0]
    vol = vol.abs().clamp_min(1e-3)

    res: dict[str, Any] = {
        "alpha": alpha,
        "quantiles": q_sorted,
        "vol": vol,
        "hidden": h_raw,
    }
    ep_std_raw = raw.get("tabm_epistemic_std")
    if isinstance(ep_std_raw, torch.Tensor) and int(ep_std_raw.shape[0]) == n_a:
        res["epistemic_std"] = (
            ep_std_raw[:, 0].float() if ep_std_raw.ndim >= 2 else ep_std_raw.float()
        )
    for ak, av in et_aux.items():
        if isinstance(av, torch.Tensor):
            res[ak] = av
    return res
