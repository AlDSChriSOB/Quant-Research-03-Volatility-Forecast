# R03 | Volatility Forecast Robustness

**Research question.** Does rolling log-HAR improve the one-session-ahead variance forecast over a simple fixed EWMA?

**Data and target.** [S&P 500 daily closes, supplied by S&P Dow Jones Indices via FRED](https://fred.stlouisfed.org/series/SP500), January 2017–December 2025. Drop dates with no published close rather than appending synthetic prices; adjacent-available-close log returns are squared. Score the common 2020–2025 trading-session test range.

**Benchmarks and estimation.** Fixed EWMA decay 0.94; rolling mean of the previous 22 squared returns; or rolling log-HAR using lagged, five-session and 22-session log variance proxies with a two-trading-year fit (504 observations), floor 1e−9, and Duan smearing estimated only within that fit. A fixed hyperparameter policy and cutoffs apply to all sessions; each refit uses only information before the target. QLIKE is log(h) + r²/h; lower is better, and negative levels are valid. Report annual and full-test QLIKE and absolute squared-return prediction error. For HAR minus EWMA loss, use a paired circular moving block bootstrap (1,000 draws; 5, 20 and 60-session blocks).

**Result.** On 1,508 sessions, EWMA had best mean QLIKE (−8.09743): log-HAR was −8.06638 and rolling 22-day mean −8.06103. HAR minus EWMA = +0.03105 and 20-day block 95% interval [−0.03772, +0.12274]; 5- and 60-day block intervals also include zero. HAR had marginally lower variance MAE. No robust superiority claim.

**Caveats.** Daily squared close-to-close return is an imperfect proxy for latent variance. This design does not cover intraday realised variance, multi-asset generalisation, executable strategies, turnover, or investment advice. Block intervals are heuristic and depend on sample stability.

**Reproduce.** Open index.html offline or use the results CSV. Python 3.10+ with requirements.txt: `python run.py --download` downloads the hash-locked provider file to ignored .raw. The source's ten-year lookback may change; altered bytes are rejected because exact reconstruction requires the evaluated snapshot. No market levels, daily raw returns or daily forecast paths are bundled. `python -m unittest discover -v` checks causality and released data contracts.
