# Equity Derivatives Desk Monitor

A daily-updated equity derivatives dashboard on the **CAC 40** and the **Euro Stoxx 50**, by
[Safa Chenguel](https://www.linkedin.com/in/safa-chenguel-4230b920b).

**▶ Live page: [LIEN_GITHUB_PAGES](LIEN_GITHUB_PAGES)**

## What it shows

- **Market cards**: last close, 1-day, 1-week, 1-month and year-to-date moves, 30-day realised volatility,
  and the VSTOXX implied volatility index when available.
- **Morning note**: a short commentary written automatically every morning from the data (moves, relative
  performance, volatility regime, moving averages, 52-week highs and lows, implied vs realised vol).
- **Realised volatility** (10, 30 and 90 days) and **price vs 50-day average** over the last 12 months.
- **Option pricer on today's close**: Black-Scholes price, delta, gamma, vega, theta, breakeven, payoff
  chart and a P&L scenario grid (spot move × vol move).
- **Trade idea of the week**: thesis, risks, and a position marked to market every morning since entry.

## How it updates

Every weekday morning, a GitHub Actions workflow runs `update_data.py`:

1. downloads daily closes from Yahoo Finance with `yfinance` (CAC 40, Euro Stoxx 50, VSTOXX);
2. computes returns, moving averages and close-to-close realised volatility (annualised on 252 days);
3. writes the morning note and marks the trade idea to market (Black-Scholes, VSTOXX or realised vol);
4. saves everything to `market.json` and commits it. GitHub Pages then serves the updated page.

If a download fails, the previous data is kept, so the page never shows half-updated numbers.

## Change the trade idea

Edit `trade_idea.json` on GitHub (title, legs, thesis, risks) and set `"entry": null`.
The next morning run records the entry level and starts tracking the P&L.

## Run locally

```bash
pip install -r requirements.txt pytest
python update_data.py          # downloads data and writes market.json
python -m http.server          # then open http://localhost:8000
python -m pytest -q            # offline tests
```

## Limits

Daily closes only, Black-Scholes with flat volatility and a flat 2% rate, realised volatility as a proxy
where implied volatility is unavailable. A learning project, not investment advice.
