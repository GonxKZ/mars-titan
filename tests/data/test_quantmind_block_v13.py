"""Tests of the V13 QuantMind news block (causality, 2024 seal, time zones, determinism, mask).

The events built here are synthetic fixtures; the last tests read a few real tickers from the
pre-2024 news edition and the real panel grid when those files are on this machine.
"""

from __future__ import annotations

import bisect
import datetime as dt
import hashlib
import json
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.data import quantmind_block_v13 as qb
from mars_titan.data import quantmind_knowledge_enrichment_v11 as qm
from mars_titan.data.crypto_context_v13 import SealViolationError

TZ = {"US": ZoneInfo("America/New_York"), "CN": ZoneInfo("Asia/Shanghai")}
CLOSE = {"US": dt.time(16, 0), "CN": dt.time(15, 0)}
SOURCE = {"US": "us_fnspid", "CN": "cn_broker_research"}
EPOCH = dt.date(1970, 1, 1)
UTC0 = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
THANKSGIVING = dt.date(2023, 11, 23)
TICKERS = ("AAA", "BBB", "CCC", "DDD", "EEE")
HEADLINES = (
    "AAA beats quarterly earnings and raises guidance",
    "Regulator opens antitrust probe",
    "Plain company note",
    "Shares plunge after profit warning",
    "Merger agreed with rival",
    "公司业绩超预期，维持买入评级",
)


def _weekdays(first: dt.date, last: dt.date, holidays: tuple[dt.date, ...] = ()) -> list[dt.date]:
    days, day = [], first
    while day <= last:
        if day.weekday() < 5 and day not in holidays:
            days.append(day)
        day += dt.timedelta(days=1)
    return days


AUTUMN = _weekdays(dt.date(2023, 11, 1), dt.date(2023, 12, 15), (THANKSGIVING,))
SUMMER = _weekdays(dt.date(2023, 7, 3), dt.date(2023, 7, 21))


def _epochs(days: list[dt.date]) -> np.ndarray:
    return np.asarray([(d - EPOCH).days for d in days], dtype=np.int32)


def _us_of(stamp: dt.datetime) -> int:
    return (stamp.astimezone(dt.UTC) - UTC0) // dt.timedelta(microseconds=1)


def _event(
    market: str,
    key: str,
    local: dt.datetime,
    headline: str = HEADLINES[2],
    ticker: str | None = "AAA",
    sentiment: str = "neutral",
) -> qb.RealNewsEvent:
    stamp = local if local.tzinfo is not None else local.replace(tzinfo=TZ[market])
    return qb.RealNewsEvent(SOURCE[market], key, _us_of(stamp), headline, ticker, sentiment)


def _expected_row(event: qb.RealNewsEvent, market: str, days: list[dt.date]) -> int | None:
    """Independent statement of the alignment rule (first close ahead, then one session)."""
    local = (UTC0 + dt.timedelta(microseconds=event.timestamp_us)).astimezone(TZ[market])
    day = local.date()
    if local.weekday() >= 5 or local.time() >= CLOSE[market]:
        day += dt.timedelta(days=1)
        while day.weekday() >= 5:
            day += dt.timedelta(days=1)
    if day < days[0]:
        return None
    row = bisect.bisect_left(days, day) + 1
    return row if row < len(days) else None


def _block(events, days=AUTUMN, market="US", tickers=TICKERS, n_groups=1) -> qb.BlockArrays:
    return qb.compute_block(
        events, session_epochs=_epochs(days), tickers=tickers, market=market, n_groups=n_groups
    )


def _scattered_events(market: str, days: list[dt.date], n: int = 160) -> list[qb.RealNewsEvent]:
    """Deterministic spread of events over days, hours, tickers and headlines."""
    hours = ((8, 5), (10, 30), (14, 59), (15, 0), (15, 59), (16, 0), (19, 45), (0, 0))
    span = (days[-1] - days[0]).days
    out = []
    for i in range(n):
        day = days[0] + dt.timedelta(days=(i * 7) % (span + 1))
        hh, mm = hours[i % len(hours)]
        local = dt.datetime(day.year, day.month, day.day, hh, mm, (i * 13) % 60)
        sentiment = ("neutral", "positive", "negative")[i % 3] if market == "CN" else "neutral"
        out.append(
            _event(
                market,
                f"k{i}",
                local,
                HEADLINES[i % len(HEADLINES)],
                TICKERS[(i * 3) % len(TICKERS)],
                sentiment,
            )
        )
    return out


def _digest(block: qb.BlockArrays) -> str:
    h = hashlib.sha256(np.ascontiguousarray(block.features).tobytes())
    h.update(np.ascontiguousarray(block.mask).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Time zones and alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("market", "days", "local", "expected_day"),
    [
        # US, winter time: in-session news reaches the next session, after-close one more
        ("US", AUTUMN, dt.datetime(2023, 11, 6, 10, 0), dt.date(2023, 11, 7)),
        ("US", AUTUMN, dt.datetime(2023, 11, 6, 15, 59, 59), dt.date(2023, 11, 7)),
        ("US", AUTUMN, dt.datetime(2023, 11, 6, 16, 0, 0), dt.date(2023, 11, 8)),
        ("US", AUTUMN, dt.datetime(2023, 11, 7, 8, 0), dt.date(2023, 11, 8)),
        # weekend -> Monday is the first close ahead -> Tuesday
        ("US", AUTUMN, dt.datetime(2023, 11, 4, 12, 0), dt.date(2023, 11, 7)),
        # Friday after the close -> Monday -> Tuesday
        ("US", AUTUMN, dt.datetime(2023, 11, 3, 18, 0), dt.date(2023, 11, 7)),
        # eve of a market holiday after the close: Thursday is closed, Friday is the first
        # close ahead, the features land on Monday
        ("US", AUTUMN, dt.datetime(2023, 11, 22, 17, 0), dt.date(2023, 11, 27)),
        ("US", AUTUMN, dt.datetime(2023, 11, 23, 11, 0), dt.date(2023, 11, 27)),
        # US, summer time (16:00 New York is 20:00 UTC instead of 21:00 UTC)
        ("US", SUMMER, dt.datetime(2023, 7, 10, 15, 59), dt.date(2023, 7, 11)),
        ("US", SUMMER, dt.datetime(2023, 7, 10, 16, 0), dt.date(2023, 7, 12)),
        # CN closes at 15:00 Shanghai
        ("CN", AUTUMN, dt.datetime(2023, 11, 6, 14, 59, 59), dt.date(2023, 11, 7)),
        ("CN", AUTUMN, dt.datetime(2023, 11, 6, 15, 0, 0), dt.date(2023, 11, 8)),
        ("CN", AUTUMN, dt.datetime(2023, 11, 5, 9, 0), dt.date(2023, 11, 7)),
    ],
)
def test_event_reaches_one_session_after_the_first_close_ahead(market, days, local, expected_day):
    event = _event(market, "one", local)
    block = _block([event], days=days, market=market)
    rows, cols = np.nonzero(block.mask)
    assert cols.tolist() == [0]
    assert [days[int(r)] for r in rows] == [expected_day]
    assert _expected_row(event, market, days) == days.index(expected_day)


def test_same_utc_instant_is_in_session_in_winter_and_after_close_in_summer():
    winter = qb.RealNewsEvent(
        "us_fnspid", "w", _us_of(dt.datetime(2023, 11, 6, 20, 30, tzinfo=dt.UTC)), "note", "AAA"
    )
    summer = qb.RealNewsEvent(
        "us_fnspid", "s", _us_of(dt.datetime(2023, 7, 10, 20, 30, tzinfo=dt.UTC)), "note", "AAA"
    )
    row_w = int(np.nonzero(_block([winter]).mask)[0][0])
    row_s = int(np.nonzero(_block([summer], days=SUMMER).mask)[0][0])
    assert AUTUMN[row_w] == dt.date(2023, 11, 7)  # 15:30 EST, session still open -> next session
    assert SUMMER[row_s] == dt.date(2023, 7, 12)  # 16:30 EDT, session closed -> one more


def test_date_only_stamps_reach_the_first_session_after_their_date():
    # the US feed stores a date as midnight UTC, the CN feed as midnight Shanghai
    us = qb.RealNewsEvent(
        "us_fnspid", "d", _us_of(dt.datetime(2023, 11, 8, tzinfo=dt.UTC)), "note", "AAA"
    )
    cn = _event("CN", "d", dt.datetime(2023, 11, 8, 0, 0))
    assert AUTUMN[int(np.nonzero(_block([us]).mask)[0][0])] == dt.date(2023, 11, 9)
    assert AUTUMN[int(np.nonzero(_block([cn], market="CN").mask)[0][0])] == dt.date(2023, 11, 9)
    # dated on a Friday -> Monday; dated on the holiday eve -> the session after the holiday
    fri = qb.RealNewsEvent(
        "us_fnspid", "f", _us_of(dt.datetime(2023, 11, 10, tzinfo=dt.UTC)), "note", "AAA"
    )
    eve = qb.RealNewsEvent(
        "us_fnspid", "e", _us_of(dt.datetime(2023, 11, 22, tzinfo=dt.UTC)), "note", "AAA"
    )
    assert AUTUMN[int(np.nonzero(_block([fri]).mask)[0][0])] == dt.date(2023, 11, 13)
    assert AUTUMN[int(np.nonzero(_block([eve]).mask)[0][0])] == dt.date(2023, 11, 24)
    # dated on a day without session (Saturday, Thanksgiving): the second session after it
    sat = qb.RealNewsEvent(
        "us_fnspid", "s", _us_of(dt.datetime(2023, 11, 11, tzinfo=dt.UTC)), "note", "AAA"
    )
    hol = qb.RealNewsEvent(
        "us_fnspid", "h", _us_of(dt.datetime(2023, 11, 23, tzinfo=dt.UTC)), "note", "AAA"
    )
    assert AUTUMN[int(np.nonzero(_block([sat]).mask)[0][0])] == dt.date(2023, 11, 14)
    assert AUTUMN[int(np.nonzero(_block([hol]).mask)[0][0])] == dt.date(2023, 11, 27)


def test_events_before_the_grid_or_too_late_for_it_leave_no_trace():
    early = _event("US", "early", dt.datetime(2023, 10, 20, 11, 0))
    last_day = _event("US", "late", dt.datetime(2023, 12, 15, 11, 0))
    block = _block([early, last_day])
    assert not block.mask.any()
    assert float(np.abs(block.features).max()) == 0.0


# ---------------------------------------------------------------------------
# Causality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
@pytest.mark.parametrize("cut", [3, 11, 20])
def test_events_on_or_after_a_session_never_change_rows_up_to_it(market, cut):
    base = _scattered_events(market, AUTUMN)
    reference = _block(base, market=market)
    day = AUTUMN[cut]
    midnight_us = _us_of(dt.datetime(day.year, day.month, day.day, tzinfo=TZ[market]))
    before = [ev for ev in base if ev.timestamp_us < midnight_us]
    after = [ev for ev in base if ev.timestamp_us >= midnight_us]
    assert before and after
    # drop one later event, rewrite the others and add new ones from the first minute of the day
    rewritten = [
        qb.RealNewsEvent(
            ev.source,
            ev.key,
            ev.timestamp_us,
            "Bankruptcy fraud lawsuit crisis",
            ev.ticker,
            ev.sentiment,
        )
        for ev in after[1:]
    ]
    added = [
        _event(
            market, f"new{i}", dt.datetime(day.year, day.month, day.day, hh, mm), HEADLINES[i], tk
        )
        for i, (hh, mm, tk) in enumerate(
            ((0, 0, "AAA"), (9, 31, "BBB"), (12, 0, "CCC"), (18, 0, "DDD"))
        )
    ]
    mutated = _block(before + rewritten + added, market=market)
    assert np.array_equal(mutated.features[: cut + 1], reference.features[: cut + 1])
    assert np.array_equal(mutated.mask[: cut + 1], reference.mask[: cut + 1])
    assert not np.array_equal(mutated.features[cut + 1 :], reference.features[cut + 1 :])
    # and with every later event removed, earlier rows still do not move
    truncated = _block(before, market=market)
    assert np.array_equal(truncated.features[: cut + 1], reference.features[: cut + 1])
    assert np.array_equal(truncated.mask[: cut + 1], reference.mask[: cut + 1])


def test_row_t_only_contains_events_published_before_the_close_of_t_minus_1():
    events = _scattered_events("US", AUTUMN)
    block = _block(events)
    for row, col in zip(*np.nonzero(block.mask), strict=True):
        feeding = [
            ev
            for ev in events
            if ev.ticker == TICKERS[int(col)] and _expected_row(ev, "US", AUTUMN) == int(row)
        ]
        assert feeding
        prev = AUTUMN[int(row) - 1]
        close_prev = dt.datetime(prev.year, prev.month, prev.day, 16, 0, tzinfo=TZ["US"])
        assert all(ev.timestamp_us < _us_of(close_prev) for ev in feeding)


# ---------------------------------------------------------------------------
# 2024 seal
# ---------------------------------------------------------------------------


def test_event_stamped_in_2024_fails_closed():
    ok = _event("US", "ok", dt.datetime(2023, 11, 6, 10, 0))
    first_2024 = qb.RealNewsEvent("us_fnspid", "x", qb.PRE_2024_CUTOFF_US, "note", "AAA")
    last_2023 = qb.RealNewsEvent("us_fnspid", "y", qb.PRE_2024_CUTOFF_US - 1, "note", "AAA")
    with pytest.raises(SealViolationError):
        _block([ok, first_2024])
    with pytest.raises(qm.CausalViolationError):
        qb.build_causal_index([first_2024])
    assert len(qb.build_causal_index([ok, last_2023])) == 2
    assert _block([ok, last_2023]).mask.sum() == 1
    # Shanghai starts 2024 at 16:00 UTC of 2023-12-31: a report dated 2024-01-01 there is sealed
    assert qb.seal_cutoff_us("US") == qb.PRE_2024_CUTOFF_US
    assert qb.seal_cutoff_us("CN") == qb.PRE_2024_CUTOFF_US - 8 * 3600 * 1_000_000
    cn_2024 = _event("CN", "c", dt.datetime(2024, 1, 1, 0, 0))
    assert cn_2024.timestamp_us < qb.PRE_2024_CUTOFF_US
    with pytest.raises(SealViolationError):
        _block([cn_2024], market="CN")


def test_grid_session_in_2024_fails_closed():
    days = [*AUTUMN, dt.date(2024, 1, 2)]
    with pytest.raises(SealViolationError):
        _block([_event("US", "ok", dt.datetime(2023, 11, 6, 10, 0))], days=days)
    with pytest.raises(SealViolationError):
        qb.validate_grid(np.asarray([qb.PRE_2024_CUTOFF_US // qb.US_PER_DAY]), TICKERS)


def _write_cn_reports(path: Path, rows: list[tuple[str, dt.datetime, str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "ticker": pa.array([r[0] for r in rows], type=pa.large_string()),
            "title": pa.array([r[2] for r in rows], type=pa.large_string()),
            "rating": pa.array([r[3] for r in rows], type=pa.large_string()),
            "info_code": pa.array([r[4] for r in rows], type=pa.large_string()),
            "timestamp_utc": pa.array([r[1] for r in rows], type=pa.timestamp("us", tz="UTC")),
        }
    )
    pq.write_table(table, path)


def _cn_news_dir(tmp_path: Path, rows) -> Path:
    news_dir = tmp_path / "news" / "CN" / "noticias_y_politica"
    _write_cn_reports(
        news_dir / "cn_broker_research" / "eastmoney_broker_reports_810.parquet", rows
    )
    return news_dir


def _cn_row(ticker: str, local: dt.datetime, title: str, rating: str, code: str):
    return (ticker, local.replace(tzinfo=TZ["CN"]).astimezone(dt.UTC), title, rating, code)


def test_source_file_with_a_2024_row_fails_closed(tmp_path):
    rows = [
        _cn_row("AAA", dt.datetime(2023, 11, 6), "业绩超预期", "买入", "A1"),
        _cn_row("AAA", dt.datetime(2024, 1, 1), "年报点评", "买入", "A2"),
    ]
    news_dir = _cn_news_dir(tmp_path, rows)
    with pytest.raises(SealViolationError):
        qb.load_market_events("CN", news_dir)
    # the last microsecond before the Shanghai seal is still readable
    last = UTC0 + dt.timedelta(microseconds=qb.seal_cutoff_us("CN") - 1)
    rows[1] = ("AAA", last, "年报点评", "买入", "A2")
    events, _ = qb.load_market_events("CN", _cn_news_dir(tmp_path / "ok", rows))
    assert len(events) == 2


def test_sealed_names_and_2024_year_files_are_refused(tmp_path):
    year_file = tmp_path / "fnspid_news" / "2024.parquet"
    year_file.parent.mkdir(parents=True)
    pq.write_table(
        pa.table({"timestamp_utc": pa.array([], type=pa.timestamp("us", tz="UTC"))}), year_file
    )
    with pytest.raises(SealViolationError):
        qb.read_parquet_pre2024(year_file, [])
    with pytest.raises(SealViolationError):
        qb.read_parquet_pre2024(tmp_path / "holdout_2024" / "x.parquet", [])
    with pytest.raises(SealViolationError):
        qb.load_market_events("CN", tmp_path / "holdout_2024_news")
    with pytest.raises(SealViolationError):
        qb.load_panel_grid(tmp_path / "panel_holdout_2024", "CN")


# ---------------------------------------------------------------------------
# Determinism and asset-group invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
def test_two_runs_and_any_input_order_give_the_same_bytes(market):
    events = _scattered_events(market, AUTUMN)
    first = _block(events, market=market)
    again = _block(list(events), market=market)
    shuffled = [events[i] for i in np.random.default_rng(7).permutation(len(events))]
    assert _digest(first) == _digest(again) == _digest(_block(shuffled, market=market))
    assert first.features.dtype == np.float32 and first.mask.dtype == np.bool_
    assert first.info["groups"][0]["index_sha256"] == again.info["groups"][0]["index_sha256"]


@pytest.mark.parametrize("n_groups", [2, 3, 5])
def test_asset_groups_are_bit_identical_to_a_single_pass(n_groups):
    events = _scattered_events("US", AUTUMN)
    # one event without a ticker: the extractor broadcasts it to every asset of each call
    wire = qb.RealNewsEvent(
        "us_wire_reuters",
        "w",
        _us_of(dt.datetime(2023, 11, 14, 15, tzinfo=dt.UTC)),
        "Fed raises rates as inflation bites",
        None,
    )
    single = _block([*events, wire])
    grouped = _block([*events, wire], n_groups=n_groups)
    assert np.array_equal(single.features, grouped.features)
    assert np.array_equal(single.mask, grouped.mask)
    assert len(grouped.info["groups"]) == n_groups
    row = AUTUMN.index(dt.date(2023, 11, 15))
    assert single.mask[row].all() and bool((single.features[row, :, 7] > 0).all())


def test_ticker_named_like_a_broadcast_keyword_stays_in_its_own_column():
    # "ALL" is Allstate; the extractor used to read it as "every asset" and broadcast its news
    tickers = ("AAA", "ALL", "BBB", "MARKET")
    stamp = dt.datetime(2023, 11, 6, 15, 0, tzinfo=dt.UTC)
    raw = qm.extract_causal_news_factor_enrichment(
        [
            {"headline": "Allstate beats quarterly earnings", "as_of": stamp, "entities": ["ALL"]},
            {"headline": "Plain company note", "as_of": stamp, "entities": ["MARKET"]},
        ],
        session_epoch_days=_epochs(AUTUMN),
        asset_ids=tickers,
        market="US",
    )
    assert raw.observed_mask.any(axis=0).tolist() == [False, True, False, True]
    # the keywords keep their meaning when no asset carries that name
    wide = qm.extract_causal_news_factor_enrichment(
        [{"headline": "Plain market note", "as_of": stamp, "entities": ["ALL"]}],
        session_epoch_days=_epochs(AUTUMN),
        asset_ids=("AAA", "BBB"),
        market="US",
    )
    assert wide.observed_mask.any(axis=0).all()
    events = [
        qb.RealNewsEvent(
            "us_fnspid", f"a{i}", _us_of(stamp) + i * qb.US_PER_DAY, HEADLINES[i % 5], tk
        )
        for i, tk in enumerate(("ALL", "AAA", "ALL", "MARKET", "BBB", "ALL"))
    ]
    single = _block(events, tickers=tickers)
    assert single.mask.sum(axis=0).tolist() == [1, 3, 1, 1]
    for n_groups in (2, 4):
        grouped = _block(events, tickers=tickers, n_groups=n_groups)
        assert np.array_equal(single.features, grouped.features)
        assert np.array_equal(single.mask, grouped.mask)


def test_news_of_a_ticker_outside_the_panel_is_not_broadcast():
    # fed raw to the extractor, a macro headline of an unknown ticker lands on every asset ...
    stamp = dt.datetime(2023, 11, 6, 15, 0, tzinfo=dt.UTC)
    raw = qm.extract_causal_news_factor_enrichment(
        [{"headline": "Fed raises rates as inflation bites", "as_of": stamp, "entities": ["ZZZ"]}],
        session_epoch_days=_epochs(AUTUMN),
        asset_ids=TICKERS,
        market="US",
    )
    assert raw.observed_mask.any(axis=0).all()
    # ... so the block never hands such an event over
    stray = qb.RealNewsEvent(
        "us_fnspid", "z", _us_of(stamp), "Fed raises rates as inflation bites", "ZZZ"
    )
    block = _block([stray])
    assert not block.mask.any()
    assert block.info["n_events_off_grid_ticker"] == 1


# ---------------------------------------------------------------------------
# Mask semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
def test_mask_marks_exactly_the_cells_with_a_real_event(market):
    events = _scattered_events(market, AUTUMN)
    block = _block(events, market=market)
    expected = np.zeros_like(block.mask)
    for ev in events:
        row = _expected_row(ev, market, AUTUMN)
        if row is not None:
            expected[row, TICKERS.index(ev.ticker)] = True
    assert expected.any() and not expected.all()
    assert np.array_equal(block.mask, expected)
    assert float(np.abs(block.features[~block.mask]).max()) == 0.0
    assert bool(np.isfinite(block.features).all())
    assert float(np.abs(block.features).max()) <= 8.0
    assert block.features.shape == (len(AUTUMN), len(TICKERS), 14)
    assert qb.FEATURE_NAMES == qm.ENRICHMENT_FEATURE_NAMES and len(set(qb.FEATURE_NAMES)) == 14


def test_channels_follow_the_category_and_the_tone_of_the_event():
    good = _event("US", "g", dt.datetime(2023, 11, 6, 10, 0), "AAA beats quarterly earnings", "AAA")
    bad = _event(
        "US", "b", dt.datetime(2023, 11, 6, 10, 5), "Regulator opens fraud investigation", "BBB"
    )
    plain = _event("US", "p", dt.datetime(2023, 11, 6, 10, 9), "Plain company note", "CCC")
    block = _block([good, bad, plain])
    row = AUTUMN.index(dt.date(2023, 11, 7))
    names = list(qb.FEATURE_NAMES)
    assert block.features[row, 0, names.index("qm_earnings_surprise_signed")] > 0
    assert block.features[row, 0, names.index("qm_earnings_surprise_intensity")] > 0
    assert block.features[row, 1, names.index("qm_regulatory_policy_shock_signed")] < 0
    assert block.features[row, 1, names.index("qm_net_materiality_sentiment")] < 0
    # an event that matches no category still marks its cell (burst channel only)
    assert block.mask[row, 2]
    assert float(np.abs(block.features[row, 2, :13]).max()) == 0.0
    assert block.features[row, 2, 13] > 0
    assert not block.mask[row, 3:].any()


def test_active_gate_zeroes_cells_of_assets_that_are_not_in_the_panel_that_session():
    block = _block(_scattered_events("US", AUTUMN))
    active = np.ones_like(block.mask)
    active[:, 1] = False
    active[:10, 0] = False
    before = int(block.mask.sum())
    removed = qb.apply_active_gate(block.features, block.mask, active)
    assert removed > 0 and int(block.mask.sum()) == before - removed
    assert not block.mask[:, 1].any() and not block.mask[:10, 0].any()
    assert float(np.abs(block.features[~block.mask]).max()) == 0.0
    with pytest.raises(ValueError, match="does not match"):
        qb.apply_active_gate(block.features, block.mask, active[:, :2])


# ---------------------------------------------------------------------------
# Records, taxonomy and the QuantMind bridge
# ---------------------------------------------------------------------------


def test_records_carry_deterministic_uuid_identifiers_and_validate():
    event = _event(
        "CN", "000001.SZ|AP1", dt.datetime(2023, 11, 6), HEADLINES[5], "000001.SZ", "positive"
    )
    one, two = qb.build_news_record(event), qb.build_news_record(event)
    assert one.record_id == two.record_id and uuid.UUID(one.record_id).version == 5
    assert one.as_of == one.timestamp and one.as_of.tzinfo is not None
    assert one.entities == ("000001.SZ",) and one.sentiment == "positive"
    assert one.event_type == "broker_research_report" and one.tags == ("src:cn_broker_research",)
    other = qb.build_news_record(_event("CN", "000001.SZ|AP2", dt.datetime(2023, 11, 6)))
    assert other.record_id != one.record_id
    with pytest.raises(ValueError, match="share a key"):
        qb.build_causal_index([event, event])
    with pytest.raises(ValueError, match="headline"):
        qb.build_news_record(qb.RealNewsEvent("us_fnspid", "k", 0, "", "AAA"))
    with pytest.raises(ValueError, match="sentiment"):
        qb.build_news_record(qb.RealNewsEvent("us_fnspid", "k", 0, "x", "AAA", "bullish"))


def test_source_labels_add_no_category_of_their_own():
    for name, spec in qb.SOURCE_SPECS.items():
        flags = qm.classify_quantmind_news_taxonomy(" ", event_type=spec.event_type, tags=spec.tags)
        hit = {cat for cat, value in flags.items() if value > 0}
        assert hit == ({"earnings_surprise"} if name == "us_earnings_call" else set()), name
    assert set(qb.CN_RATING_SENTIMENT.values()) == {"positive", "neutral", "negative"}


@pytest.mark.parametrize(
    ("headline", "category"),
    [
        ("Cigna, Stitch Fix, Pepsico and Costco highlighted", "earnings_surprise"),
        ("Nvidia leads rally on upbeat forecast", "earnings_surprise"),
        ("Gas Commission approves the project", "earnings_surprise"),
        ("Suburban Propane Partners declares dividend", "regulatory_policy_shock"),
        ("Why CrowdStrike Stock Fell Today", "uncertainty_conflict"),
        ("Third Point Has Issued Letter", "uncertainty_conflict"),
        ("Timing Of Its Arrival", "sector_contagion"),
        ("Paychex Announces Deal for SurePayroll", "macro_central_bank_shock"),
    ],
)
def test_taxonomy_keywords_do_not_fire_in_the_middle_of_a_word(headline, category):
    assert qm.classify_quantmind_news_taxonomy(headline)[category] == 0.0


@pytest.mark.parametrize(
    ("headline", "category"),
    [
        ("AAPL beats quarterly earnings and raises guidance", "earnings_surprise"),
        ("ConAgra Reports 15% Decline In FQ2 Net Income", "earnings_surprise"),
        ("Q3 EPS beat", "earnings_surprise"),
        ("Fed raises rates as inflation bites", "macro_central_bank_shock"),
        ("SEC probe widens; ban on exports", "regulatory_policy_shock"),
        ("Company acquires rival in takeover", "mna_distress"),
        ("Union strike and lawsuit", "uncertainty_conflict"),
        ("公司业绩超预期", "earnings_surprise"),
        ("央行降准释放流动性", "macro_central_bank_shock"),
        ("行业景气上行，产业链受益", "sector_contagion"),
    ],
)
def test_taxonomy_keywords_still_fire_at_the_start_of_a_word(headline, category):
    assert qm.classify_quantmind_news_taxonomy(headline)[category] == 1.0


def test_quantmind_bridge_round_trips_block_records_natively():
    records = [qb.build_news_record(ev) for ev in _scattered_events("CN", AUTUMN, n=12)]
    out = qb.validate_records_with_bridge(records, batch=5)
    if not out["available"]:
        pytest.skip("QuantMind virtualenv not present on this host")
    assert out["probe"]["ok"] is True and "News" in out["probe"]["available_models"]
    assert out["n_sent"] == out["n_validated"] == 12
    assert out["n_round_trip_mismatch"] == 0


# ---------------------------------------------------------------------------
# Loaders and the block on disk
# ---------------------------------------------------------------------------


def test_loader_cleans_orders_and_drops_feed_floods(tmp_path):
    day = dt.datetime(2023, 11, 6)
    rows = [
        _cn_row("BBB", day, "行业景气上行", "中性", "B1"),
        _cn_row("AAA", day, "业绩超预期", "买入", "A1"),
        _cn_row("AAA", day, "业绩超预期", "买入", "A1"),  # same key twice
        _cn_row("AAA", day, "   ", "买入", "A2"),  # no headline
        _cn_row("AAA", day + dt.timedelta(days=1), "下调评级", "卖出", "A3"),
        _cn_row("AAA", day + dt.timedelta(days=2), "点评", "未知评级", "A4"),
    ]
    rows += [_cn_row("CCC", day, f"generic item {i}", "", f"C{i}") for i in range(6)]
    news_dir = _cn_news_dir(tmp_path, rows)
    events, stats = qb.load_market_events("CN", news_dir, max_events_per_ticker_day=5)
    info = stats["cn_broker_research"]
    assert [ev.key for ev in events] == ["AAA|A1", "BBB|B1", "AAA|A3", "AAA|A4"]
    assert [ev.sentiment for ev in events] == ["positive", "neutral", "negative", "neutral"]
    assert info["dropped_duplicate_key"] == 1 and info["dropped_empty_headline"] == 1
    assert info["dropped_flood_events"] == 6 and info["dropped_flood_ticker_days"] == 1
    assert info["unmapped_ratings"] == {"未知评级": 1}
    only_b, _ = qb.load_market_events("CN", news_dir, tickers=["BBB"])
    assert [ev.ticker for ev in only_b] == ["BBB"]
    unlimited, _ = qb.load_market_events("CN", news_dir)
    assert sum(ev.ticker == "CCC" for ev in unlimited) == 6


def test_wire_headlines_load_as_events_without_a_ticker(tmp_path):
    path = tmp_path / "US" / "institutional_wires" / "reuters_2006_2013.parquet"
    path.parent.mkdir(parents=True)
    stamps = [
        dt.datetime(2010, 3, 1, 14, 30, tzinfo=dt.UTC),
        dt.datetime(2010, 3, 1, 22, 5, tzinfo=dt.UTC),
    ]
    table = pa.table(
        {
            "Headline": pa.array(["Fed holds rates", "  "], type=pa.large_string()),
            "Link": pa.array(["http://example.invalid/a", ""], type=pa.large_string()),
            "timestamp_utc": pa.array(stamps, type=pa.timestamp("ms", tz="UTC")),
        }
    )
    pq.write_table(table, path)
    events, stats = qb.load_market_events("US", tmp_path / "US", sources=["us_wire_reuters"])
    assert [(ev.ticker, ev.headline) for ev in events] == [(None, "Fed holds rates")]
    assert events[0].timestamp_us == _us_of(stamps[0])
    assert stats["us_wire_reuters"]["dropped_empty_headline"] == 1
    record = qb.build_news_record(events[0])
    assert record.entities == () and record.source.kind == "http"
    # a source without ticker tags cannot feed the per-asset block
    with pytest.raises(ValueError, match="without a ticker tag"):
        qb.materialize_quantmind_block("US", out_root=tmp_path, sources=["us_wire_reuters"])


def _tmp_panel(
    tmp_path: Path, days: list[dt.date], tickers, active: np.ndarray | None = None
) -> Path:
    panel = tmp_path / "out" / "panels" / "CN"
    panel.mkdir(parents=True)
    np.save(panel / "session_epochs.npy", _epochs(days))
    (panel / "tickers.json").write_text(json.dumps(list(tickers)), encoding="utf-8")
    act = np.ones((len(days), len(tickers)), dtype=bool) if active is None else active
    np.save(panel / "active_mask.npy", act)
    return tmp_path / "out"


def _report_rows(n: int = 60):
    tickers = ("000001.SZ", "000002.SZ", "600000.SS", "600519.SS")
    titles = (
        "业绩超预期，维持买入评级",
        "行业景气上行，产业链受益",
        "事件点评",
        "监管处罚落地，风险释放",
    )
    ratings = ("买入", "增持", "中性", "卖出")
    rows = []
    for i in range(n):
        day = dt.datetime(2023, 11, 1) + dt.timedelta(days=(i * 5) % 40)
        rows.append(
            _cn_row(tickers[i % 4], day, titles[i % 4], ratings[(i // 4) % 4], f"AP{i:04d}")
        )
    return tickers, rows


def test_materialized_block_is_deterministic_and_group_invariant(tmp_path):
    tickers, rows = _report_rows()
    news_root = tmp_path / "news"
    _cn_news_dir(tmp_path, rows)
    active = np.ones((len(AUTUMN), 4), dtype=bool)
    active[:, 3] = False  # an asset that never trades in the panel
    hashes = []
    for name, groups in (("a", 1), ("b", 1), ("c", 3)):
        out_root = _tmp_panel(tmp_path / name, AUTUMN, tickers, active)
        manifest = qb.materialize_quantmind_block(
            "CN", out_root=out_root, news_root=news_root, n_groups=groups, bridge_sample=0
        )
        hashes.append(
            (manifest["files"]["features.npy"]["sha256"], manifest["files"]["mask.npy"]["sha256"])
        )
    assert hashes[0] == hashes[1] == hashes[2]

    block_dir = tmp_path / "c" / "out" / "blocks" / "CN" / "quantmind"
    features, mask = np.load(block_dir / "features.npy"), np.load(block_dir / "mask.npy")
    assert features.dtype == np.float32 and features.shape == (len(AUTUMN), 4, 14)
    assert (
        mask.dtype == np.uint8 and mask.shape == (len(AUTUMN), 4) and set(np.unique(mask)) <= {0, 1}
    )
    assert mask[:, :3].any() and not mask[:, 3].any()
    assert float(np.abs(features[mask == 0]).max()) == 0.0
    assert hashlib.sha256((block_dir / "features.npy").read_bytes()).hexdigest() == hashes[2][0]
    assert manifest["schema_version"] == "v13_feature_block_1"
    assert manifest["feature_names"] == list(qb.FEATURE_NAMES)
    assert manifest["shape"] == [len(AUTUMN), 4, 14] and manifest["mask_shape"] == [len(AUTUMN), 4]
    assert (
        manifest["session_epochs_sha256"]
        == hashlib.sha256(_epochs(AUTUMN).astype("<i8").tobytes()).hexdigest()
    )
    assert (
        manifest["tickers_sha256"] == hashlib.sha256(json.dumps(list(tickers)).encode()).hexdigest()
    )
    assert manifest["max_session_epoch_day"] < manifest["pre2024_epoch_day_limit"] == 19723
    assert manifest["extractor"]["cells_zeroed_by_active_gate"] > 0
    assert manifest["self_verification"]["features_identical"] is True
    assert manifest["observed_cells"] == int(mask.sum())
    assert manifest["coverage_cells_by_year"]["2023"]["observed_cells"] == int(mask.sum())
    assert manifest["event_stats"]["n_events"] == 60
    assert manifest["sources"]["cn_broker_research"]["events"] == 60


def test_finalize_rejects_values_under_a_zero_mask(tmp_path):
    tickers, rows = _report_rows(12)
    _cn_news_dir(tmp_path, rows)
    out_root = _tmp_panel(tmp_path, AUTUMN, tickers)
    manifest = qb.materialize_quantmind_block(
        "CN", out_root=out_root, news_root=tmp_path / "news", bridge_sample=0, verify_columns=0
    )
    block_dir = out_root / "blocks" / "CN" / "quantmind"
    features = np.load(block_dir / "features.npy")
    mask = np.load(block_dir / "mask.npy")
    row, col = (int(x[0]) for x in np.nonzero(mask == 0))
    features[row, col, 0] = 0.5
    np.save(block_dir / "features.npy", features)
    with pytest.raises(ValueError, match="exact zeros"):
        qb.finalize_quantmind_block(
            block_dir, session_epochs=_epochs(AUTUMN), tickers_sha256=manifest["tickers_sha256"]
        )


def test_block_is_readable_by_the_v13_dataset_loader(tmp_path):
    dataset_v13 = pytest.importorskip("mars_titan.data.dataset_v13")
    if not hasattr(dataset_v13, "FeatureBlock"):
        pytest.skip("dataset_v13.FeatureBlock is not available")
    tickers, rows = _report_rows()
    _cn_news_dir(tmp_path, rows)
    out_root = _tmp_panel(tmp_path, AUTUMN, tickers)
    manifest = qb.materialize_quantmind_block(
        "CN", out_root=out_root, news_root=tmp_path / "news", bridge_sample=0, verify_columns=0
    )
    block = dataset_v13.FeatureBlock(
        out_root / "blocks" / "CN" / "quantmind",
        grid_epochs=_epochs(AUTUMN).astype(np.int64),
        n_assets=len(tickers),
        grid_tickers_sha=manifest["tickers_sha256"],
    )
    assert block.per_asset and block.on_panel_grid
    assert block.feat_shape == (14,) and block.mask_width == 1
    stored_f = np.load(out_root / "blocks" / "CN" / "quantmind" / "features.npy")
    stored_m = np.load(out_root / "blocks" / "CN" / "quantmind" / "mask.npy")
    row = int(np.nonzero(stored_m.any(axis=1))[0][0])
    feats, mask = block.rows(int(_epochs(AUTUMN)[row]), np.asarray([3, 0, 2, 1], dtype=np.int64))
    assert feats.shape == (4, 14) and mask.shape == (4, 1)
    assert np.array_equal(feats, stored_f[row][[3, 0, 2, 1]])
    assert np.array_equal(mask[:, 0], stored_m[row][[3, 0, 2, 1]].astype(np.float32))
    assert block.verify_files() == 2


# ---------------------------------------------------------------------------
# Small real data (skipped when the pre-2024 edition or the panel is not on this machine)
# ---------------------------------------------------------------------------

REAL_CASES = {
    "CN": ("000001.SZ", "300059.SZ", "600519.SS"),
    "US": ("AAPL", "MSFT"),
}


@pytest.mark.parametrize("market", ["CN", "US"])
def test_real_news_of_a_few_tickers_on_the_real_panel_grid(market):
    news_dir = qb.DEFAULT_NEWS_DATASET / market / "noticias_y_politica"
    panel_dir = qb.DEFAULT_OUT_ROOT / "panels" / market
    if not news_dir.is_dir() or not (panel_dir / "tickers.json").is_file():
        pytest.skip("real news edition or panel grid not present on this host")
    grid = qb.load_panel_grid(panel_dir, market)
    tickers = tuple(t for t in REAL_CASES[market] if t in grid.tickers)
    if not tickers:
        pytest.skip("reference tickers are not in the panel")
    events, stats = qb.load_market_events(
        market, news_dir, tickers=tickers, max_events_per_ticker_day=200
    )
    assert events and {ev.ticker for ev in events} <= set(tickers)
    assert max(ev.timestamp_us for ev in events) < qb.PRE_2024_CUTOFF_US
    assert all(info["null_ts"] == 0 for info in stats.values())
    block = qb.compute_block(
        events, session_epochs=grid.session_epochs, tickers=tickers, market=market
    )

    days = [EPOCH + dt.timedelta(days=int(d)) for d in grid.session_epochs.tolist()]
    expected = np.zeros_like(block.mask)
    for ev in events:
        row = _expected_row(ev, market, days)
        if row is not None:
            expected[row, tickers.index(ev.ticker)] = True
    assert expected.any()
    assert np.array_equal(block.mask, expected)
    assert float(np.abs(block.features[~block.mask]).max()) == 0.0
    first_news_day = (
        UTC0 + dt.timedelta(microseconds=min(ev.timestamp_us for ev in events))
    ).date()
    first_row = int(np.nonzero(block.mask.any(axis=1))[0][0])
    assert days[first_row] > first_news_day
    assert not block.mask[:first_row].any()
    assert _digest(block) == _digest(
        qb.compute_block(
            events,
            session_epochs=grid.session_epochs,
            tickers=tickers,
            market=market,
            n_groups=len(tickers),
        )
    )

    # real events published from a given session day onwards never reach rows up to that session
    rows_with_news = np.nonzero(block.mask.any(axis=1))[0]
    cut = int(rows_with_news[rows_with_news.size // 2])
    midnight = dt.datetime(days[cut].year, days[cut].month, days[cut].day, tzinfo=TZ[market])
    past = [ev for ev in events if ev.timestamp_us < _us_of(midnight)]
    assert 0 < len(past) < len(events)
    truncated = qb.compute_block(
        past, session_epochs=grid.session_epochs, tickers=tickers, market=market
    )
    assert np.array_equal(truncated.features[: cut + 1], block.features[: cut + 1])
    assert np.array_equal(truncated.mask[: cut + 1], block.mask[: cut + 1])
    assert not np.array_equal(truncated.mask[cut + 1 :], block.mask[cut + 1 :])

    block_dir = qb.DEFAULT_OUT_ROOT / "blocks" / market / qb.BLOCK_NAME
    if not (block_dir / "manifest.json").is_file():
        return
    manifest = json.loads((block_dir / "manifest.json").read_text(encoding="utf-8"))
    params = manifest["parameters"]
    module_now = hashlib.sha256(Path(qm.__file__).read_bytes()).hexdigest()
    if (
        manifest["quantmind"]["module_sha256"] != module_now
        or params["max_events_per_ticker_day"] != 200
    ):
        return
    cols = [grid.tickers.index(t) for t in tickers]
    if params["gate_inactive"]:
        active = np.load(panel_dir / "active_mask.npy", mmap_mode="r")
        qb.apply_active_gate(block.features, block.mask, np.asarray(active)[:, cols])
    stored_f = np.load(block_dir / "features.npy", mmap_mode="r")
    stored_m = np.load(block_dir / "mask.npy", mmap_mode="r")
    assert np.array_equal(np.asarray(stored_f[:, cols, :]), block.features)
    assert np.array_equal(np.asarray(stored_m[:, cols]).astype(bool), block.mask)
