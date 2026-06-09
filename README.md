# Delphi

**A forecasting agent that refuses to predict without backtesting.**

Most forecasting demos hand you a confident line into the future and hope you don't ask how it did in the past. Delphi does the opposite: ask it a plain-English question, and it returns a forecast that ships with **calibrated prediction intervals**, a **walk-forward backtest**, and a **grounded report whose every number is computed from the data** — never invented. If the model can't beat a random walk, the report says so.

![Delphi forecast](docs/forecast.png)

```text
$ delphi forecast "where are Austin home prices headed over the next 12 months?"

Question: where are Austin home prices headed over the next 12 months?
Series:   Austin home value index  [source: synthetic]
History:  180 months, 2011-07-01 -> 2026-06-01

FORECAST  (12 months -> 2027-06-01)
  last observed : 724,960 USD
  point         : 815,196 USD  (+12.4%)
  80% interval  : 763,558 USD – 870,325 USD

BACKTEST  (walk-forward, 21 origins, model: gradient-boosted momentum)
  MAPE          : 2.40%   (random walk: 5.40%)
  MASE          : 2.94    (random walk: 6.85; lower is better)
  verdict       : model beats the random-walk forecast by 57.1% MAE

The 80% band is a split-conformal interval (finite-sample corrected)
built from this model's absolute walk-forward errors at each horizon.
```

And every model has to survive the same gauntlet — `delphi backtest` ranks them all through an identical walk-forward eval, including an *out-of-sample* check that the intervals keep their promised coverage:

```text
$ delphi backtest "where are Austin home prices headed over the next 12 months?"

WALK-FORWARD LEADERBOARD  (Austin home value index, h=12 months, 21 origins)
model                           MAPE   MASE  vs naive  80% holdout cov.
-----------------------------------------------------------------------
SARIMAX(1,1,1)x(0,1,1,12)      1.72%   2.24    +67.3%             90.7%
drift (random walk + drift)    2.24%   2.86    +58.3%             85.2%
gradient-boosted momentum      2.40%   2.94    +57.1%             97.2%
naive (random walk)            5.40%   6.85     +0.0%             77.8%
seasonal naive                 9.60%  12.15    -77.4%             64.8%

vs naive = % lower MAE than the random-walk forecast at the same horizon.
holdout cov. = how often later origins landed inside the 80% finite-
sample conformal band built from earlier origins only — an honest,
out-of-sample calibration check.
```

(Yes — on this smooth series the classical SARIMAX beats the ML model. The leaderboard exists precisely so the headline model has to *earn* its spot rather than be assumed.)

> The default data source is **synthetic** so the whole pipeline runs offline with zero credentials. Point it at real housing data with `--source zillow`, or any monthly series with `--source csv`.

## Why this is different

There are a hundred "predict the price" repos. Delphi is built around three commitments that make a forecast trustworthy:

1. **It always backtests before it answers.** Every forecast is preceded by a walk-forward replay of history and benchmarked against a random walk. The verdict — *did we actually add value?* — is reported up front, in the model's own error units. `delphi backtest` extends this into a full model leaderboard (GBM, SARIMAX, drift, seasonal naive, naive) run through the identical eval.
2. **Honest, calibrated uncertainty.** The prediction band isn't a textbook ±1.96σ assumption. By default it's a **split-conformal interval with the finite-sample correction**, built from the model's own out-of-sample log errors at each horizon — and its coverage claim is *checked*, not asserted: the leaderboard's holdout column builds the band from earlier origins only and scores it on later ones. Calibration happens in **log space** because on a growing price series level-space (USD) errors scale with the price level; bands calibrated in dollars on cheap early years are systematically too narrow later. (Delphi's own holdout check is what catches that mistake — it's how we caught it.) An asymmetric `--intervals empirical` band is available when you want signed-error quantiles that capture bias.
3. **Grounded by design.** The report is generated from a dict of computed facts. No figure appears that isn't a backtest metric, a data fact, or a model output. The optional LLM narrator only ever rewrites *those same facts* into prose — it is structurally incapable of making a number up.

## Quickstart

```bash
git clone <your-fork-url> delphi && cd delphi
python -m venv .venv && source .venv/bin/activate
pip install -e .

delphi forecast "where are Denver home prices headed over the next 2 years?" --plot denver.png
delphi forecast --region "Seattle" --horizon 18 --level 0.9
delphi forecast "Austin housing next 12 months" --json    # grounded facts as JSON
delphi forecast "..." --intervals empirical               # asymmetric signed-error band
delphi backtest "Austin housing next 12 months"           # model leaderboard
```

Optional extras:

```bash
pip install -e '.[app]'       # Streamlit dashboard:  streamlit run app/dashboard.py
pip install -e '.[realdata]'  # live Zillow ZHVI:     delphi forecast --source zillow --region "Austin, TX"
pip install -e '.[llm]'       # LLM narrative:        delphi forecast "..." --llm   (needs ANTHROPIC_API_KEY)
```

## How it works

```
question ──► data ──► walk-forward backtest ──► fit on all history ──► forecast + band ──► grounded report ──► (optional) LLM narrative
```

| Stage | What happens | The quant substance |
|---|---|---|
| **Data** (`data.py`) | Load a monthly series. Synthetic housing is an AR(1) log-return process with drift + seasonality — autocorrelated, so a momentum model *can* beat a random walk. | Realistic generative process; pluggable real loaders (Zillow, CSV). |
| **Model** (`models.py`) | Gradient-boosted trees on lagged log-returns, rolled forward recursively. Baselines: random walk, drift, seasonal naive, SARIMAX(1,1,1)×(0,1,1,12). | Returns modeled in stationary log space; recursive multi-step; a classical econometric benchmark in the mix. |
| **Backtest** (`backtest.py`, `leaderboard.py`) | Expanding-window walk-forward over many origins; no look-ahead. Every model through the identical gauntlet. | RMSE / MAE / MAPE / **MASE**, benchmarked against the naive forecast → skill score; ranked leaderboard. |
| **Intervals** (`backtest.py`) | Per-horizon bands from walk-forward **log** errors: split-conformal with finite-sample correction (default) or signed empirical quantiles. | Distribution-free, scale-invariant, and *verified* via holdout coverage — not an `±σ` assumption. |
| **Report** (`report.py`) | Assemble computed facts → deterministic, fully grounded text/markdown. | Single source of truth for every number. |
| **Agent** (`agent/llm.py`) | Optional: an LLM rewrites the grounded facts into prose, forbidden from introducing new numbers. | The "agent skill" surface, kept honest. |

### A note on MASE

MASE scales error by the **one-step** in-sample naive error, so on a 12-month-ahead forecast a MASE above 1 is normal and expected — it does *not* mean "worse than a random walk." Whether the model beats the random walk is judged against the **naive forecast over the same horizon** (the `verdict` line). Getting this distinction right is exactly the kind of thing the backtest is there to make explicit.

## Project layout

```
delphi/
  data.py         # synthetic + Zillow + CSV loaders, with provenance
  models.py       # naive / drift / seasonal-naive / SARIMAX baselines, GBM momentum model
  backtest.py     # walk-forward, metrics (RMSE/MAE/MAPE/MASE/pinball),
                  #   conformal + empirical bands, holdout coverage check
  leaderboard.py  # `delphi backtest` — every model through the same eval
  forecast.py     # end-to-end pipeline
  report.py       # grounded report (the "won't bullshit you" core)
  viz.py          # forecast chart
  cli.py          # `delphi forecast ...`, `delphi backtest ...`
  agent/llm.py    # optional grounded LLM narrative (Anthropic)
app/dashboard.py  # Streamlit UI
tests/            # incl. beats-random-walk and holdout-coverage assertions
```

## Tests

```bash
pip install -e '.[dev]' && pytest -q
```

The suite includes the project's whole premise as assertions: the momentum model beats a random walk on the autocorrelated series, the leaderboard ranks it above naive, the conformal band is log-symmetric and conservative, and — the honest one — **holdout coverage of the 80% band lands at or above target** when calibrated on earlier origins and scored on later ones.

## Roadmap

- [x] **SARIMAX** baseline for a classical econometric benchmark.
- [x] **Conformal** intervals (finite-sample corrected, log-space) + out-of-sample coverage check.
- [x] **Leaderboard** eval harness (`delphi backtest`).
- [ ] **Quantile regression** (direct multi-horizon pinball-loss models) as a third interval method.
- [ ] **Auto-select**: let the leaderboard winner drive the headline forecast.
- [ ] **Macro pack** — nowcast inflation / GDP from FRED (a second domain that reuses the same engine).
- [ ] **Markets pack** — factor/return forecasting with the same honesty contract.
- [ ] Richer agent: parse the question into a full task spec (data source + model + horizon) before running.

## License

MIT — see [LICENSE](LICENSE).
