"""Daily data update for the Equity Derivatives Desk Monitor.

Run every weekday morning by GitHub Actions (.github/workflows/update.yml):
1. downloads one year of daily closes for the CAC 40 and the Euro Stoxx 50
   from Yahoo Finance, plus the VSTOXX implied-volatility index when available;
2. computes returns, moving averages and realised volatility (10, 30, 90 days);
3. writes a short rule-based morning note;
4. marks the trade idea of the week (trade_idea.json) to market.

Everything is written to market.json, which index.html reads.
If the download fails, the previous market.json is kept and the script exits
with an error, so the page never shows half-updated data.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MARKET_FILE = ROOT / "market.json"
TRADE_FILE = ROOT / "trade_idea.json"

INDICES = {
    "CAC40": {"ticker": "^FCHI", "name": "CAC 40"},
    "SX5E": {"ticker": "^STOXX50E", "name": "Euro Stoxx 50"},
}
VSTOXX_TICKER = "^V2TX"          # Euro Stoxx 50 implied volatility index (optional)
DAYS_PER_YEAR = 252
RATE = 0.02                      # flat rate assumption used to mark the trade idea


# ------------------------------------------------------------------ Black-Scholes
def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(S: float, K: float, T: float, r: float, vol: float, kind: str) -> float:
    if T <= 0:
        return max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * vol**2) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    if kind == "call":
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


# ------------------------------------------------------------------ metrics
def realised_vol(closes: pd.Series, window: int) -> pd.Series:
    returns = np.log(closes).diff()
    return returns.rolling(window).std() * math.sqrt(DAYS_PER_YEAR)


def pct_change(closes: pd.Series, days: int) -> float | None:
    if len(closes) <= days:
        return None
    return float(closes.iloc[-1] / closes.iloc[-1 - days] - 1.0)


def index_metrics(closes: pd.Series) -> dict:
    closes = closes.dropna()
    last = float(closes.iloc[-1])
    vols = {w: realised_vol(closes, w) for w in (10, 30, 90)}
    ma50 = closes.rolling(50).mean()
    ma200 = closes.rolling(200).mean()
    last_year = closes.iloc[-DAYS_PER_YEAR:]
    return {
        "last": last,
        "date": closes.index[-1].strftime("%Y-%m-%d"),
        "chg_1d": pct_change(closes, 1),
        "chg_1w": pct_change(closes, 5),
        "chg_1m": pct_change(closes, 21),
        "chg_ytd": _ytd(closes),
        "high_52w": float(last_year.max()),
        "low_52w": float(last_year.min()),
        "ma50": _last(ma50),
        "ma200": _last(ma200),
        "rv10": _last(vols[10]),
        "rv30": _last(vols[30]),
        "rv90": _last(vols[90]),
        "history": {
            "dates": [d.strftime("%Y-%m-%d") for d in last_year.index],
            "close": [round(float(x), 2) for x in last_year],
            "ma50": [_round(x) for x in ma50.iloc[-DAYS_PER_YEAR:]],
            "rv10": [_round(x, 4) for x in vols[10].iloc[-DAYS_PER_YEAR:]],
            "rv30": [_round(x, 4) for x in vols[30].iloc[-DAYS_PER_YEAR:]],
            "rv90": [_round(x, 4) for x in vols[90].iloc[-DAYS_PER_YEAR:]],
        },
    }


def _ytd(closes: pd.Series) -> float | None:
    this_year = closes[closes.index.year == closes.index[-1].year]
    prev = closes[closes.index.year < closes.index[-1].year]
    if prev.empty or this_year.empty:
        return None
    return float(this_year.iloc[-1] / prev.iloc[-1] - 1.0)


def _last(s: pd.Series):
    s = s.dropna()
    return float(s.iloc[-1]) if len(s) else None


def _round(x, nd=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


# ------------------------------------------------------------------ morning note
def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.2%}"


def morning_note(metrics: dict, vstoxx: dict | None) -> list[str]:
    """Short rule-based commentary on the latest session."""
    notes = []
    cac, sx5e = metrics["CAC40"], metrics["SX5E"]
    for key, m in (("CAC 40", cac), ("Euro Stoxx 50", sx5e)):
        move = m["chg_1d"] or 0.0
        verb = "rallied" if move > 0.01 else "gained" if move > 0 else "fell" if move < -0.01 else "slipped"
        size = "n/a" if m["chg_1d"] is None else f"{abs(m['chg_1d']):.2%}"
        notes.append(f"{key} {verb} {size} to {m['last']:,.0f} "
                     f"({_pct(m['chg_1w'])} on the week, {_pct(m['chg_ytd'])} year-to-date).")

    if cac["chg_1d"] is not None and sx5e["chg_1d"] is not None:
        gap = cac["chg_1d"] - sx5e["chg_1d"]
        if abs(gap) >= 0.003:
            leader = "outperformed" if gap > 0 else "underperformed"
            notes.append(f"Paris {leader} the euro area benchmark by {abs(gap):.2%}.")

    for key, m in (("Euro Stoxx 50", sx5e), ("CAC 40", cac)):
        if m["rv10"] and m["rv90"]:
            ratio = m["rv10"] / m["rv90"]
            if ratio > 1.25:
                notes.append(f"{key} short-term realised vol is picking up: 10-day at {m['rv10']:.1%} vs "
                             f"{m['rv90']:.1%} over 90 days. Gamma is getting more expensive to be short.")
            elif ratio < 0.8:
                notes.append(f"{key} markets are calming down: 10-day realised vol at {m['rv10']:.1%} vs "
                             f"{m['rv90']:.1%} over 90 days.")
        if m["ma50"]:
            pos = "above" if m["last"] > m["ma50"] else "below"
            notes.append(f"{key} trades {pos} its 50-day moving average ({m['ma50']:,.0f}).")
        if m["last"] >= 0.99 * m["high_52w"]:
            notes.append(f"{key} is within 1% of its 52-week high ({m['high_52w']:,.0f}).")
        elif m["last"] <= 1.01 * m["low_52w"]:
            notes.append(f"{key} is within 1% of its 52-week low ({m['low_52w']:,.0f}).")

    if vstoxx and sx5e["rv30"]:
        spread = vstoxx["last"] / 100 - sx5e["rv30"]
        notes.append(f"VSTOXX (implied) at {vstoxx['last']:.1f} vs 30-day realised {sx5e['rv30']:.1%}: options "
                     f"price {'more' if spread > 0 else 'less'} movement than the market delivered "
                     f"({spread * 100:+.1f} vol points).")
    return notes


# ------------------------------------------------------------------ trade idea
def mark_trade(trade: dict, metrics: dict, vstoxx: dict | None, today: str) -> dict:
    """Record the entry on the first run, then mark the position to market every day."""
    m = metrics[trade["underlying"]]
    spot = m["last"]
    vol_source = "VSTOXX (implied)" if (vstoxx and trade["underlying"] == "SX5E") else "30-day realised vol"
    vol = vstoxx["last"] / 100 if vol_source.startswith("VSTOXX") else (m["rv30"] or 0.2)

    if not trade.get("entry"):
        trade["entry"] = {"date": today, "spot": round(spot, 2), "vol": round(vol, 4)}
    entry = trade["entry"]
    elapsed = int(np.busday_count(entry["date"], today))
    T_entry = trade["maturity_days"] / DAYS_PER_YEAR
    T_now = max(trade["maturity_days"] - elapsed, 0) / DAYS_PER_YEAR

    def value(S, T, v, base_spot):
        return sum(leg["quantity"] * bs_price(S, leg["strike_pct"] / 100 * base_spot, T, RATE, v, leg["type"])
                   for leg in trade["legs"])

    premium = value(entry["spot"], T_entry, entry["vol"], entry["spot"])
    current = value(spot, T_now, vol, entry["spot"])
    trade["entry"]["premium"] = round(premium, 2)
    trade["mark"] = {
        "date": today, "spot": round(spot, 2), "vol": round(vol, 4), "vol_source": vol_source,
        "days_left": max(trade["maturity_days"] - elapsed, 0), "value": round(current, 2),
        "pnl": round(current - premium, 2),
        "pnl_pct_of_premium": round((current - premium) / abs(premium), 4) if premium else None,
        "underlying_move": round(spot / entry["spot"] - 1, 4),
    }
    return trade


# ------------------------------------------------------------------ download
def download(ticker: str) -> pd.Series:
    import yfinance as yf

    data = yf.download(ticker, period="2y", interval="1d", auto_adjust=False, progress=False, threads=False)
    if data is None or data.empty:
        raise RuntimeError(f"No data for {ticker}")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.dropna()


def build(closes: dict[str, pd.Series], vstoxx_closes: pd.Series | None, trade: dict) -> tuple[dict, dict]:
    metrics = {k: {**index_metrics(s), "name": INDICES[k]["name"]} for k, s in closes.items()}
    vstoxx = None
    if vstoxx_closes is not None and len(vstoxx_closes) > 1:
        vstoxx = {"last": float(vstoxx_closes.iloc[-1]), "chg_1d": float(vstoxx_closes.iloc[-1] - vstoxx_closes.iloc[-2]),
                  "date": vstoxx_closes.index[-1].strftime("%Y-%m-%d")}
    today = max(m["date"] for m in metrics.values())
    trade = mark_trade(trade, metrics, vstoxx, today)
    market = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": today,
        "source": "Yahoo Finance (via yfinance), daily closes",
        "rate": RATE,
        "indices": metrics,
        "vstoxx": vstoxx,
        "note": morning_note(metrics, vstoxx),
        "trade": trade,
    }
    return market, trade


def main() -> int:
    try:
        closes = {k: download(v["ticker"]) for k, v in INDICES.items()}
    except Exception as exc:  # keep yesterday's file rather than publish broken data
        print(f"Download failed, market.json left unchanged: {exc}", file=sys.stderr)
        return 1
    try:
        vstoxx = download(VSTOXX_TICKER)
    except Exception as exc:
        print(f"VSTOXX unavailable, using realised vol only: {exc}", file=sys.stderr)
        vstoxx = None

    trade = json.loads(TRADE_FILE.read_text(encoding="utf-8"))
    market, trade = build(closes, vstoxx, trade)
    MARKET_FILE.write_text(json.dumps(market, indent=1), encoding="utf-8")
    TRADE_FILE.write_text(json.dumps(trade, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated: as of {market['as_of']}, {len(market['note'])} note lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
