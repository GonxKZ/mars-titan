"""Receipts and fingerprints of the V13 campaign.

A receipt is one JSON line per job attempt. It names the job, the data and the code it ran on,
what it really did (epochs, optimizer steps, time per phase, memory) and the artefacts it left
(checkpoint and prediction files with their SHA-256).
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import numbers
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mars_titan.training.campaign_v13.jobs import PRE_2024_DAY_LIMIT
from mars_titan.training.campaign_v13.telemetry import _json_safe

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[4]
CODE_FILES: tuple[str, ...] = (
    "scripts/run_family_campaign_v13_fp32.py",
    "scripts/train_and_certify_5families_fp32.py",
    "scripts/run_dgx_10h_full_dataset_large_models_fp32.py",
    "scripts/full_dataset_autosize_hpo_fp32.py",
    "scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py",
    "scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py",
    "scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py",
    "src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py",
    "src/mars_titan/models/mmarrs/dl_lifecycle_masterpiece_sota.py",
)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "cal", "eval")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path | str | None) -> dict[str, Any] | None:
    """Path, size and SHA-256 of an artefact (None when it does not exist)."""
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256_file(path))


@functools.lru_cache(maxsize=4)
def code_fingerprint(repo_root: str | None = None) -> dict[str, Any]:
    """Git revision (when there is one) plus the SHA-256 of the files that define a run."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    files: dict[str, str] = {}
    package = root / "src" / "mars_titan" / "training" / "campaign_v13"
    names = list(CODE_FILES) + sorted(
        str(p.relative_to(root)) for p in package.glob("*.py") if p.is_file()
    )
    for rel in names:
        path = root / rel
        if path.is_file():
            files[rel] = sha256_file(path)
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    git_sha, dirty = None, None
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if head.returncode == 0:
            git_sha = head.stdout.strip()
            status = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return dict(sha256=combined, git_sha=git_sha, git_dirty=dirty, files=files)


def _extract_strict_pre2024_day(raw: Any, *, label: str) -> int:
    """Validate one strictly integral, finite, uniform pre-2024 day value across all elements."""
    if isinstance(raw, bool):
        raise RuntimeError(f"SEAL VIOLATION ({label}): boolean day value {raw!r}")
    if isinstance(raw, numbers.Integral):
        dv = int(raw)
        if dv >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(f"SEAL VIOLATION ({label}): day={dv} >= {PRE_2024_DAY_LIMIT}")
        return dv
    if isinstance(raw, float):
        raise RuntimeError(f"SEAL VIOLATION ({label}): float day value {raw!r}")
    if hasattr(raw, "detach") and hasattr(raw, "numel") and hasattr(raw, "dtype"):
        if int(raw.numel()) == 0:
            raise RuntimeError(f"SEAL VIOLATION ({label}): empty tensor")
        dt_s = str(raw.dtype)
        if dt_s not in (
            "torch.int64",
            "torch.int32",
            "torch.int16",
            "torch.int8",
            "torch.uint8",
        ):
            raise RuntimeError(f"SEAL VIOLATION ({label}): non-integral tensor dtype={dt_s}")
        flat = raw.detach().reshape(-1)
        dv_max = int(flat.max().item())
        dv_min = int(flat.min().item())
        if dv_max >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(f"SEAL VIOLATION ({label}): day={dv_max} >= {PRE_2024_DAY_LIMIT}")
        if dv_min != dv_max:
            raise RuntimeError(f"SEAL VIOLATION ({label}): mixed session days [{dv_min}, {dv_max}]")
        return dv_max
    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            raise RuntimeError(f"SEAL VIOLATION ({label}): empty ndarray")
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise RuntimeError(f"SEAL VIOLATION ({label}): non-integral ndarray dtype={raw.dtype}")
        dv_max = int(np.max(raw))
        dv_min = int(np.min(raw))
        if dv_max >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(f"SEAL VIOLATION ({label}): day={dv_max} >= {PRE_2024_DAY_LIMIT}")
        if dv_min != dv_max:
            raise RuntimeError(f"SEAL VIOLATION ({label}): mixed session days [{dv_min}, {dv_max}]")
        return dv_max
    if isinstance(raw, (list, tuple)):
        if not raw:
            raise RuntimeError(f"SEAL VIOLATION ({label}): empty sequence")
        vals: list[int] = []
        for elem in raw:
            if isinstance(elem, bool) or not isinstance(elem, numbers.Integral):
                raise RuntimeError(f"SEAL VIOLATION ({label}): non-integral element {elem!r}")
            vals.append(int(elem))
        dv_max = max(vals)
        dv_min = min(vals)
        if dv_max >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(f"SEAL VIOLATION ({label}): day={dv_max} >= {PRE_2024_DAY_LIMIT}")
        if dv_min != dv_max:
            raise RuntimeError(f"SEAL VIOLATION ({label}): mixed session days [{dv_min}, {dv_max}]")
        return dv_max
    raise RuntimeError(
        f"SEAL VIOLATION ({label}): invalid day value {raw!r} ({type(raw).__name__})"
    )


def _day_of(session: Mapping[str, Any]) -> int:
    found: int | None = None
    for key in ("day_int", "session_day"):
        val = session.get(key)
        if val is not None:
            dv = _extract_strict_pre2024_day(val, label=key)
            if found is not None and dv != found:
                raise RuntimeError(
                    f"SEAL VIOLATION: conflicting day_int={found} != session_day={dv}"
                )
            found = dv
    if found is None:
        raise RuntimeError("SEAL CHECK FAILED: a session has no day_int/session_day")
    return found


def is_trusted_lazy_session_store(sessions: Any) -> bool:
    """True ONLY for exact immutable mmap `SessionSequence`/`SessionStore`/`PrefetchSessions`.

    Never trusts arbitrary `list` subclasses or custom objects defining `day_ints()`.
    """
    from mars_titan.models.mmarrs.pareto_v12_sota import _is_trusted_lazy_session_sequence

    return bool(_is_trusted_lazy_session_sequence(sessions))


def _days_of(sessions: Any) -> list[int]:
    """Day of every session; ONLY trusted immutable mmap stores may use the `day_ints` index."""
    if is_trusted_lazy_session_store(sessions):
        raw_attr = sessions.day_ints
        raw_days = raw_attr() if callable(raw_attr) else raw_attr
        out: list[int] = []
        for d in raw_days:
            if isinstance(d, bool) or not isinstance(d, numbers.Integral):
                raise RuntimeError(f"SEAL VIOLATION: non-integral lazy day_int={d!r}")
            dv = int(d)
            if dv >= PRE_2024_DAY_LIMIT:
                raise RuntimeError(
                    f"SEAL VIOLATION: lazy day_int={dv} >= {PRE_2024_DAY_LIMIT} (2024-01-01)"
                )
            out.append(dv)
        return out
    if hasattr(sessions, "__len__") and hasattr(sessions, "__getitem__"):
        return [_day_of(sessions[idx]) for idx in range(int(len(sessions)))]
    return [_day_of(s) for s in sessions]


def verify_npz_pre2024(npz_path: Path) -> int:
    """Fail-closed `< 2024-01-01` validation on cached canonical NPZ artifacts before reuse."""
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as z:
        files = set(z.files)
        for pred_k, day_k in (
            ("cal_pred", "cal_day"),
            ("ev_pred", "ev_day"),
            ("cal_y", "cal_day"),
            ("ev_y", "ev_day"),
            ("pred", "day"),
        ):
            if pred_k in files:
                p_arr = np.asarray(z[pred_k])
                n_pred = int(p_arr.shape[0]) if p_arr.ndim >= 1 else int(p_arr.size)
                if n_pred > 0:
                    if day_k not in files:
                        raise RuntimeError(
                            f"SEAL VIOLATION in cached NPZ {p.name!r}: missing {day_k}"
                        )
                    d_arr = np.asarray(z[day_k])
                    if d_arr.ndim != 1 or int(d_arr.shape[0]) != n_pred:
                        raise RuntimeError(
                            f"SEAL VIOLATION in cached NPZ {p.name!r}: "
                            f"{day_k} shape={d_arr.shape} != {pred_k} rows={n_pred}"
                        )
        day_keys = [
            k
            for k in sorted(files)
            if k
            in (
                "cal_day",
                "ev_day",
                "day",
                "days",
                "date",
                "dates",
                "val_day",
                "train_day",
                "session_dates",
                "day_int",
                "session_day",
            )
            or k.endswith(("_day", "_days", "_date", "_dates"))
        ]
        if not day_keys:
            raise RuntimeError(
                f"SEAL VIOLATION in cached NPZ {p.name!r}: missing required day array"
            )
        max_day = 0
        for dk in day_keys:
            arr = np.asarray(z[dk])
            if arr.ndim != 1:
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {p.name!r}[{dk}]: non-1D shape={arr.shape}"
                )
            if arr.size == 0:
                continue
            if np.issubdtype(arr.dtype, np.datetime64):
                if bool(np.isnat(arr).any()):
                    raise RuntimeError(f"SEAL VIOLATION in cached NPZ {p.name!r}[{dk}]: NaT dates")
                _dt_unit = np.datetime_data(arr.dtype)[0]
                if _dt_unit in ("Y", "M", "W", "D") and bool(
                    (arr >= np.datetime64("2024-01-01", _dt_unit)).any()
                ):
                    raise RuntimeError(
                        f"SEAL VIOLATION in cached NPZ {p.name!r}[{dk}]: date >= 2024-01-01"
                    )
                arr = arr.astype("datetime64[D]").astype(np.int64)
            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {p.name!r}[{dk}]: non-integral dtype={arr.dtype}"
                )
            d_max = int(np.max(arr))
            if d_max >= PRE_2024_DAY_LIMIT:
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {p.name!r}[{dk}]: "
                    f"max day={d_max} >= {PRE_2024_DAY_LIMIT} (2024-01-01)"
                )
            max_day = max(max_day, d_max)
        return max_day


def _check_session_fp32(session: Mapping[str, Any], *, split_name: str, idx: int) -> None:
    """Fail closed if any floating-point tensor/ndarray in `session` is not strict float32."""
    for key, value in session.items():
        dtype = getattr(value, "dtype", None)
        is_float = getattr(value, "is_floating_point", None)
        if callable(is_float) and is_float() and str(dtype) != "torch.float32":
            raise RuntimeError(f"FP32 VIOLATION in {split_name}[{idx}][{key!r}]: dtype={dtype}")
        if (
            isinstance(value, np.ndarray)
            and np.issubdtype(value.dtype, np.floating)
            and value.dtype != np.float32
        ):
            raise RuntimeError(
                f"FP32 VIOLATION in {split_name}[{idx}][{key!r}]: dtype={value.dtype}"
            )


def _read_npy_header_dtype(path: Path) -> np.dtype[Any]:
    """Read the exact NumPy dtype from an on-disk `.npy` binary header (zero full-file read)."""
    from numpy.lib import format as np_fmt

    with path.open("rb") as fh:
        major, minor = np_fmt.read_magic(fh)
        if (major, minor) == (1, 0):
            _shape, _fortran, dtype = np_fmt.read_array_header_1_0(fh)
        elif (major, minor) in ((2, 0), (3, 0)):
            _shape, _fortran, dtype = np_fmt.read_array_header_2_0(fh)
        else:
            raise RuntimeError(f"Unsupported .npy header version {(major, minor)} in {path}")
    return np.dtype(dtype)


def _check_trusted_store_chunks_fp32(sessions: Any, *, split_name: str) -> bool:
    """Verify FP32 on every chunk referenced by a trusted lazy `SessionStore`/`SessionSequence`.

    Inspects BOTH chunk manifest schemas AND actual on-disk `.npy` / `__bcast.npy` headers.
    Fails closed on any non-FP32 float dtype (including `bfloat16`/unparseable manifest dtypes)
    and returns `False` whenever transforms cannot prove FP32 preservation.
    """
    try:
        from mars_titan.data.session_store_v13 import SessionSequence, SessionStore
        from mars_titan.training.campaign_v13.sessions import AblatedSessions, PrefetchSessions
    except Exception:
        return False
    unwrapped = sessions
    while type(unwrapped) in (PrefetchSessions, AblatedSessions):
        unwrapped = unwrapped._base
    store_chunks: list[tuple[Any, set[int]]] = []
    if type(unwrapped) is SessionStore:
        store_chunks.append((unwrapped, set(range(len(getattr(unwrapped, "_chunks", ()))))))
    elif type(unwrapped) is SessionSequence:
        transforms = getattr(unwrapped, "_transforms", ())
        if not all(bool(getattr(fn, "_preserves_fp32", False)) for fn in transforms):
            return False
        parts = getattr(unwrapped, "_parts", None)
        if not isinstance(parts, list) or not all(
            isinstance(part, tuple) and len(part) == 2 and type(part[0]) is SessionStore
            for part in parts
        ):
            return False
        by_store: dict[int, tuple[Any, set[int]]] = {}
        for st, part_ix in parts:
            sess_tbl = getattr(st, "_sessions", None)
            if sess_tbl is None:
                return False
            cids = {int(sess_tbl[int(i), 0]) for i in part_ix}
            if id(st) not in by_store:
                by_store[id(st)] = (st, cids)
            else:
                by_store[id(st)][1].update(cids)
        store_chunks = list(by_store.values())
    else:
        return False
    if not store_chunks:
        return False
    for st, ref_cids in store_chunks:
        chunks = getattr(st, "_chunks", ())
        for cid in sorted(ref_cids):
            if cid < 0 or cid >= len(chunks):
                return False
            cmeta = chunks[cid]
            keys_meta = cmeta.get("keys") if isinstance(cmeta, Mapping) else None
            cdir_rel = cmeta.get("dir") if isinstance(cmeta, Mapping) else None
            if not isinstance(keys_meta, Mapping) or not cdir_rel:
                return False
            cdir = Path(st.root) / str(cdir_rel)
            for key, km in keys_meta.items():
                if not isinstance(km, Mapping):
                    return False
                if km.get("kind") == "json":
                    continue
                raw_dt = km.get("dtype")
                if raw_dt is None:
                    raise RuntimeError(
                        f"FP32 VIOLATION in {split_name} chunk={cid}[{key!r}]: missing dtype"
                    )
                raw_dt_s = str(raw_dt).strip().lower()
                if "bfloat" in raw_dt_s or "float16" in raw_dt_s or "float64" in raw_dt_s:
                    raise RuntimeError(
                        f"FP32 VIOLATION in {split_name} chunk={cid}[{key!r}]: dtype={raw_dt}"
                    )
                try:
                    np_dt = np.dtype(str(raw_dt))
                except TypeError as exc:
                    raise RuntimeError(
                        f"FP32 VIOLATION in {split_name} chunk={cid}[{key!r}]: "
                        f"unparseable dtype={raw_dt!r}"
                    ) from exc
                if np.issubdtype(np_dt, np.floating) and np_dt != np.float32:
                    raise RuntimeError(
                        f"FP32 VIOLATION in {split_name} chunk={cid}[{key!r}]: dtype={raw_dt}"
                    )
                npy_p = cdir / f"{key}.npy"
                if not npy_p.is_file():
                    return False
                hdr_dt = _read_npy_header_dtype(npy_p)
                if (np_dt == np.float32 and hdr_dt != np.dtype(np.float32)) or (
                    np.issubdtype(hdr_dt, np.floating) and hdr_dt != np.float32
                ):
                    raise RuntimeError(
                        f"FP32 VIOLATION in {split_name} chunk={cid}[{key!r}]: "
                        f"on-disk header dtype={hdr_dt} (manifest declared {raw_dt!r})"
                    )
                if "broadcast_cols" in km and len(km.get("broadcast_cols") or ()) > 0:
                    bcast_p = cdir / f"{key}__bcast.npy"
                    if not bcast_p.is_file():
                        return False
                    b_dt = _read_npy_header_dtype(bcast_p)
                    if (np_dt == np.float32 and b_dt != np.dtype(np.float32)) or (
                        np.issubdtype(b_dt, np.floating) and b_dt != np.float32
                    ):
                        raise RuntimeError(
                            f"FP32 VIOLATION in {split_name} chunk={cid}[{key!r}__bcast]: "
                            f"on-disk header dtype={b_dt}"
                        )
    return True


def verify_splits(splits: Mapping[str, Any], *, market: str) -> dict[str, Any]:
    """Fail closed unless every session is before 2024-01-01 and floating data is float32."""
    if str(splits.get("market", market)).upper() != str(market).upper():
        raise RuntimeError(f"market mismatch: splits={splits.get('market')!r} job={market!r}")
    summary: dict[str, Any] = {}
    max_day = -1
    for name in SPLIT_NAMES:
        sessions: Sequence[Mapping[str, Any]] = splits.get(name)
        if sessions is None:
            sessions = []
        days = _days_of(sessions)
        for day in days:
            if day >= PRE_2024_DAY_LIMIT:
                raise RuntimeError(
                    f"SEAL VIOLATION in {name}: day_int={day} >= {PRE_2024_DAY_LIMIT} (2024-01-01)"
                )
        n_sess = len(sessions)
        if n_sess:
            if _check_trusted_store_chunks_fp32(sessions, split_name=name):
                # Every chunk schema verified FP32; also verify edge materialized outputs
                edge_idx = (0, n_sess - 1) if n_sess > 1 else (0,)
                for idx in edge_idx:
                    sess = (
                        sessions[idx] if hasattr(sessions, "__getitem__") else sessions.get(idx)  # type: ignore[attr-defined]
                    )
                    _check_session_fp32(sess, split_name=name, idx=idx)
            elif hasattr(sessions, "__getitem__"):
                for idx in range(n_sess):
                    _check_session_fp32(sessions[idx], split_name=name, idx=idx)
            elif callable(getattr(sessions, "get", None)):
                for idx in range(n_sess):
                    _check_session_fp32(sessions.get(idx), split_name=name, idx=idx)  # type: ignore[attr-defined]
            else:
                for idx, sess in enumerate(sessions):
                    _check_session_fp32(sess, split_name=name, idx=idx)
        summary[name] = dict(
            sessions=n_sess,
            first_day=min(days) if days else None,
            last_day=max(days) if days else None,
        )
        max_day = max([max_day, *days])
    summary["max_day"] = max_day
    summary["strictly_pre_2024"] = bool(max_day < PRE_2024_DAY_LIMIT)
    return summary


def data_fingerprint(
    splits: Mapping[str, Any], *, market: str, arm: str, dataset: str, verified: Mapping[str, Any]
) -> dict[str, Any]:
    """Identity of the data a job trained on (loader hash when present, else its structure)."""
    meta = {
        key: value
        for key, value in splits.items()
        if key not in SPLIT_NAMES and isinstance(value, str | int | float | bool)
    }
    structure = dict(market=market, arm=arm, dataset=dataset, splits=dict(verified), meta=meta)
    structural = hashlib.sha256(
        json.dumps(structure, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    declared = splits.get("dataset_sha256")
    return dict(
        sha256=str(declared) if declared else structural,
        source="loader_dataset_sha256" if declared else "structural",
        structural_sha256=structural,
        market=market,
        arm=arm,
        dataset=dataset,
        enrichment_mode=splits.get("enrichment_mode"),
        dims=dict(splits.get("dims") or {}),
        splits=dict(verified),
        blocks=splits.get("campaign_blocks"),
        base_dataset_sha256=splits.get("base_dataset_sha256"),
        purge_sessions=splits.get("purge_sessions"),
        block_columns={
            str(name): {
                key: entry.get(key)
                for key in ("physics_offset", "physics_feature_width", "physics_mask_width", "keys")
            }
            for name, entry in dict(splits.get("block_layout") or {}).items()
        },
    )


def ablation_fingerprint(base: Mapping[str, Any], ablation: Mapping[str, Any]) -> dict[str, Any]:
    """Data fingerprint of a job that trains with some feature blocks zeroed.

    The identity changes with the blocks removed (so no receipt of an ablated job can be taken
    for one on the full data) and keeps the hash of the data it was derived from.
    """
    out = dict(base)
    spec = dict(
        base=base.get("sha256"),
        blocks=list(ablation.get("blocks") or []),
        columns=[[c["start"], c["stop"]] for c in ablation.get("columns") or []],
        value=ablation.get("value", 0.0),
    )
    out.update(
        sha256=hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest(),
        source=f"{base.get('source')}+ablation",
        unablated_sha256=base.get("sha256"),
        ablation=dict(ablation),
    )
    return out


def append_jsonl_locked(path: Path, record: Mapping[str, Any]) -> None:
    """Append one JSON line; an advisory lock keeps concurrent workers from interleaving."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_safe(dict(record)), sort_keys=True, default=str) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        if fcntl is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        fh.write(line)
        fh.flush()
        if fcntl is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out
