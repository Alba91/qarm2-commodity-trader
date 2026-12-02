# The Commodity Trader's Portfolio — QARM II project (HEC Lausanne, autumn 2026)

A portfolio tool for a Geneva commodity trader whose bonus depends on the volatility of the commodity
he trades. Because volatility spikes in crises, his job already insures him against market crashes;
the tool uses this to recommend a portfolio with fewer Treasuries and more growth assets than a
standard client's, **using only methods from the QARM II lectures**.

## Team

Alexandre Levenishti, Matthieu Pagot, Jennifer Shao, Nathan Vuilleumier (MScF, HEC Lausanne).

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests -q                 # the engine reproduces the slides' examples
streamlit run app/streamlit_app.py        # the app (results are precomputed in results/)
```

Optional:

```bash
python -m src.data --download             # refresh raw data from Yahoo Finance
python -m src.data                        # rebuild data/processed from data/raw
python -m scripts.precompute              # rerun all backtests (13 commodities x 3 profiles, ~2 min)
```

**Streamlit Cloud:** point the app to `app/streamlit_app.py`; `requirements.txt` is at the root.

## Repository

| Path | Content |
| --- | --- |
| `src/config.py` | Universe (9 ETFs), benchmark, constraints, exclusions, client presets |
| `src/data.py` | Monthly returns, commodity realised volatility, calm/volatile regimes |
| `src/estimation.py` | Ledoit-Wolf shrinkage (LN3), bonus series, expected bonus by regime, covariance with the bonus |
| `src/engine.py` | Course engine: QP, tracking error (LN2), turnover (LN3), implied premia (LN4), Michaud (LN3), risk contributions and ERC (LN5), Gaussian ES (LN6) |
| `src/model.py` | The client's problem: the bonus as a fixed-weight asset in the course QP |
| `src/backtest.py` | Walk-forward backtest and statistics |
| `scripts/precompute.py` | Precomputes the backtests used by the app |
| `src/outside_check.py` | Trading-house profits vs volatility (used by the app and the script) |
| `scripts/trading_house_check.py` | Outside check of the bonus assumption with trading-house profits (`data/external/trading_houses.csv`) |
| `app/streamlit_app.py` | The app (5 tabs: profile and constraints · job risk and trading-house check · recommendation and guardrails · what we tried · evidence and recommendation) |
| `tests/` | Reproduction of LN2 Ex.3, LN3 Ex.5, LN3 Ex.12, LN6 Ex.8; cross-check with `scipy.optimize.minimize` (SLSQP, as in the labs); hedgeability rule |

## Method in brief

1. **Inputs:** commodity traded (13), wealth, average bonus, tracking-error budget.
2. **Bonus assumption:** the bonus is proportional to the commodity's average realised volatility over
   the year (front-month futures, elasticity 1). Its link with each asset class is measured on 12-month
   changes because the bonus is paid yearly.
3. **Regime:** calm or volatile versus the commodity's past median volatility; it sets the expected bonus.
4. **Covariance (LN3):** Ledoit-Wolf, constant-correlation target, plus a bonus row shrunk towards zero.
5. **Expected returns (LN4):** implied premia of the benchmark (Sharpe 0.30).
6. **Optimisation (LN3):** gamma-problem on z = (x, h), the bonus weight h = expected bonus / wealth fixed
   by an equality constraint:
   `min 1/2 z'Mz - z'R  <=>  min 1/2 x'Σx - x'(γπ - h σ_B)`.
7. **Constraints:** long-only, max 40% per asset, equities 30–70%, bonds 15–60%, real assets ≤ 25%,
   tracking error ≤ budget (LN2), turnover ≤ 10% a month in the backtest (LN3).
8. **Compliance rule:** no asset containing the traded commodity — DBC for every client (its prospectus,
   amended 10 Nov 2025, lists all 13 commodities, cocoa, coffee and cotton included), GLD as well for gold traders.
9. **Hedgeability rule:** R² = σ_B′Σ⁻¹σ_B / σ_B² is the share of the bonus explained by the investable
   assets (the regression of the bonus on the assets, read from the model's own estimates). If R² < 15%
   the bonus is treated as unhedgeable with markets (its covariances with the assets are set to zero) and the
   recommendation stays on the benchmark. Today this applies to natural gas (10%) and cocoa (14%);
   WTI is at 40%. In the backtest the rule is applied every month with data known at that date.
10. **Robustness (LN3):** Michaud resampling.
11. **Solver:** cvxpy (Clarabel). `tests/test_scipy_crosscheck.py` solves the same problem with
   `scipy.optimize.minimize` (SLSQP), the labs' solver, and finds the same weights (within 0.1 pp).

## Results (Jun 2012 to Oct 2026, out of sample, TE 3%)

- Total-wealth return per unit of total risk is higher than the benchmark's in 36 of 39
  commodity × profile cases (exceptions: Senior wheat and cotton, Confirmed natural gas).
- Portfolio return +1.1 pp a year on average (+0.2 to +1.5); total risk within −0.4 to +1.3 pp.
  The active return is significant (t ≥ 2) for 8 commodities out of 13.
- Turnover 1–2% a month.
- **Limit:** the gain comes from holding more growth assets in a bull market. These cases are one bet
  repeated, not independent proofs. The value of the model is to say which client can carry that extra
  risk (oil, gold, silver traders) and when not to act (gas, cocoa: the bonus is not hedgeable with markets).
- **Profiles:** the 3% tracking-error cap binds for most commodities (an oil trader would want 5–7%),
  so the three profiles often get the same weights; the profile then changes total risk, not the portfolio.
- **Stress tests:** in crises the bonus jumps and the recommended portfolio, which holds less crash
  insurance, can lose more than the benchmark (WTI 2008: total wealth +26% vs +32%). The gain comes in calm
  years when the bonus falls (WTI 2017: −9.4% vs −10.8%; 2021: −10.0% vs −12.7%).

## Outside check of the bonus assumption

Trader bonuses are not public, but bonus pools follow profits, and trading houses publish theirs.
`python -m scripts.trading_house_check` correlates (in logs) yearly profits with the average realised
volatility of the commodities they trade, 2015–2025 (n = 11):

| Profits | Energy & metals volatility | Oil volatility only |
|---|---|---|
| Trafigura net profit (FY to September) | r = 0.62 (p = 0.04) | r = 0.08 (p = 0.82) |
| Glencore Marketing Adjusted EBIT | r = 0.61 (p = 0.05) | r = 0.28 (p = 0.41) |

Reading: profits rise with turbulence across energy and metals markets (record years 2020 and 2022;
Vitol, which does not publish accounts, reported a record USD 15.1bn profit in 2022 and doubled average
staff pay), but only weakly with oil volatility alone: the 2015–16 oil crash was very volatile while
profits stayed flat. The direction of our assumption is supported; its strength for a single commodity is not.
The app's oil trader therefore uses WTI volatility as a proxy for the turbulence of the markets his desk trades.

Sources: Trafigura annual reports 2016, 2021 and 2025; Glencore preliminary results 2016–2025
(Marketing Adjusted EBIT); Vitol: Bloomberg, "Oil Trader Vitol Doubled Average Pay on Record $15.1 Billion
Profit", July 2023, and Financial Times reporting on 2023–2024 results.

## Limitations

The bonus model is an assumption (supported by trading-house profits, which rise with energy and metals
volatility, r ≈ 0.6 over 2015–2025, but weakly with oil volatility alone); the 15% R² threshold is a
judgement call; 2008 is outside the backtest (covered by a stress test);
job loss is not modelled; one commodity per client. Data: Yahoo Finance, frozen at October 2026.
