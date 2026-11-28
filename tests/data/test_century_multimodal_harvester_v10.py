"""Offline unit tests for Century Multimodal Pre-2000 Harvester v10."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mars_titan.data.century_multimodal_harvester_v10 import (
    parse_kenneth_french_csv_text,
    write_century_manifest,
)


def test_parse_kenneth_french_daily_and_era_separation() -> None:
    sample = (
        "This file was created by CMPT_ME_BEME_RETS using CRSP.\n"
        "\n"
        ",Mkt-RF,SMB,HML,RF\n"
        "19260701,  0.10, -0.25, -0.27, 0.009\n"
        "19991231,  0.50,  0.10, -99.99, 0.020\n"
        "20000103, -0.71,  0.44, -1.20, 0.021\n"
        "20240102, -0.57, -0.60,  0.80, 0.021\n"
        "\n"
        "Copyright 2026 Kenneth R. French\n"
    )
    df = parse_kenneth_french_csv_text(sample)
    assert len(df) == 4
    assert list(df["date"]) == ["1926-07-01", "1999-12-31", "2000-01-03", "2024-01-02"]
    assert list(df["era"]) == [
        "century_pre2000",
        "century_pre2000",
        "modern_2000_2023",
        "post2023_holdout",
    ]
    assert float(df["Mkt-RF"].iloc[0]) == pytest.approx(0.001)
    assert np.isnan(float(df["HML"].iloc[1]))


def test_write_century_manifest_records_exact_cut_policy(tmp_path: Path) -> None:
    mpath = write_century_manifest(tmp_path, {"test": True})
    assert mpath.exists()
    txt = mpath.read_text(encoding="utf-8")
    assert '"zero_synthetic_policy": true' in txt
    assert '"US_modern_audited": "2000-01-01 .. 2023-12-31"' in txt
    assert '"CN_century_pre2006": "1990-12-19 .. 2005-12-31"' in txt
