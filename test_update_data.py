"""Offline tests: run with  python -m pytest -q"""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import update_data as u

TRADE = json.loads((Path(__file__).parent / "trade_idea.json").read_text(encoding="utf-8"))


def fake_closes(start=7500.0, vol=0.18, n=520, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-17", periods=n)
    r = rng.normal(0, vol / math.sqrt(252), n)
    return pd.Series(start * np.exp(np.cumsum(r)), index=idx)


def test_black_scholes_reference():
    assert u.bs_price(100, 100, 1, 0.05, 0.2, "call") == pytest.approx(10.4506, abs=1e-4)
    assert u.bs_price(100, 100, 1, 0.05, 0.2, "put") == pytest.approx(5.5735, abs=1e-4)
    assert u.bs_price(110, 100, 0, 0.05, 0.2, "call") == 10


def test_realised_vol_recovers_input():
    s = fake_closes(vol=0.25, n=3000, seed=1)
    assert u.realised_vol(s, 2000).dropna().iloc[-1] == pytest.approx(0.25, rel=0.05)


def test_build_end_to_end_and_trade_entry():
    closes = {"CAC40": fake_closes(7500, seed=2), "SX5E": fake_closes(5000, seed=3)}
    vstoxx = pd.Series([18.0, 19.5], index=pd.bdate_range(end="2026-12-17", periods=2))
    market, trade = u.build(closes, vstoxx, copy.deepcopy(TRADE))
    assert market["as_of"] == "2026-12-17"
    assert len(market["indices"]["SX5E"]["history"]["close"]) == 252
    assert market["note"] and all(isinstance(x, str) for x in market["note"])
    assert trade["entry"]["date"] == "2026-12-17"
    assert trade["mark"]["pnl"] == pytest.approx(0.0, abs=1e-6)       # marked on entry day
    assert trade["mark"]["vol_source"].startswith("VSTOXX")
    json.dumps(market)                                                  # serialisable


def test_trade_is_marked_after_entry():
    closes = {"CAC40": fake_closes(7500, seed=2), "SX5E": fake_closes(5000, seed=3)}
    t = copy.deepcopy(TRADE)
    t["entry"] = {"date": "2026-11-17", "spot": round(float(closes["SX5E"].iloc[-1]) / 1.03, 2), "vol": 0.18}
    _, trade = u.build(closes, None, t)
    assert trade["mark"]["days_left"] == 63 - int(np.busday_count("2026-11-17", "2026-12-17"))
    assert trade["mark"]["underlying_move"] == pytest.approx(0.03, abs=1e-3)
    assert trade["mark"]["pnl"] > 0                                     # index up 3%: call spread gains
    assert trade["mark"]["vol_source"] == "30-day realised vol"
