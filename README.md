# Delphi

[![tests](https://github.com/kutayuysaler/delphi/actions/workflows/ci.yml/badge.svg)](https://github.com/kutayuysaler/delphi/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3b82f6)
![license](https://img.shields.io/badge/license-MIT-22c55e)

**A forecasting agent that refuses to predict without backtesting.**

Most forecasting demos hand you a confident line into the future and hope you don't ask how it did in the past. Delphi does the opposite: ask it a plain-English question, and it returns a forecast that ships with **calibrated prediction intervals**, a **walk-forward backtest**, and a **grounded report whose every number is computed from the data** — never invented. If the model can't beat a random walk, the report says so.

## The idea in 30 seconds

Anyone can draw a line going up and call it a forecast. The hard questions are the ones a forecast usually dodges:

1. **"How wrong are you, typically?"** — Before answering, Delphi rewinds history and makes the same forecast at 21 past moments where it can check the answer. Your forecast arrives with that track record attached.
2. **"Compared to what?"** — Every model must beat *"assume nothing changes"* (the random walk). Most don't, most of the time. When the lazy guess wins, Delphi tells you instead of hiding it.
3. **"What's the realistic range?"** — The shaded band isn't a textbook formula; it's sized from the method's *actual past misses*, so "80%" means it really contained the truth about 80% of the time.
4. **"Which method should forecast?"** — Five compete. The winner is picked on older data and scored on newer data it never saw — like hiring after a work trial, then judging by the first months on the job, not the trial it was coached for.

Every report leads with a plain-English summary; the full quant detail follows for those who want it.

![Delphi forecast](docs/forecast.png)

```text
$ delphi forecast "where are Austin home prices headed over the next 12 months?"

Question: where are Austin home prices headed over the next 12 months?
Series:   Austin home value index  [source: synthetic]
History:  180 months, 2011-07-01 -> 2026-06-01

IN PLAIN ENGLISH
  Austin home value index is forecast to rise about 11% over the next 12
  months, to around 806,573 USD. Based on how wrong this method has actually
  been before, the true value should land between 762,211 USD and 853,517
  USD about 80% of the time. Before showing you this, Delphi re-ran the same
  method at 21 points in the past and compared its predictions to what
  really happened: it was typically off by 2.1%, versus 6.1% for simply
  assuming nothing changes. So the method has earned some trust here — its
  past misses were 65% smaller than the lazy guess. (5 forecasting methods
  competed for this job on older data; SARIMAX(1,1,1)x(0,1,1,12) won, and
  the track record above comes from newer data it had never seen during the
  tryout.)

FORECAST  (12 months -> 2027-06-01)
  last observed : 724,960 USD
  point         : 806,573 USD  (+11.3%)
  80% interval  : 762,211 USD – 853,517 USD
  implied YoY   : +11.3% at horizon end

BACKTEST  (walk-forward, 21 origins, model: SARIMAX(1,1,1)x(0,1,1,12))
  MAPE          : 2.10%   (random walk: 6.06%)
  MASE          : 3.44    (random walk: 9.81; lower is better)
  verdict       : model beats the random-walk forecast by 65.0% MAE
  selection     : auto — won the 12 earlier selection origins
  scoring       : metrics above are from the 9 later validation origins
                  (nested selection — no winner's curse in the reported skill)

The 80% band is a split-conformal interval (finite-sample corrected)
built from this model's absolute walk-forward errors at each horizon.
```

Notice the selection lines: Delphi defaults to `--model auto`, which backtests five candidate forecasters and lets the winner produce the headline forecast — here the classical SARIMAX earned the spot over the ML model. Selection is **nested**: the winner is picked on the *earlier* backtest origins, and the skill you're shown comes from *later* origins it was never selected on. (On this series that honesty costs ~2 points of reported skill — 65.0% instead of 67.3% — which is exactly the winner's-curse optimism a naive setup would have quietly pocketed.)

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

## Real data: ask it about the economy

Macro questions route to live [FRED](https://fred.stlouisfed.org) data automatically (keyless CSV endpoint, stdlib-only fetch, cached). This is a **real forecast of US inflation** from actual CPI data:

```text
$ delphi forecast "where is US inflation headed over the next 12 months?"

Question: where is US inflation headed over the next 12 months?
Series:   US Consumer Price Index (CPIAUCSL)  [source: FRED (CPIAUCSL)]
History:  180 months, 2011-05-01 -> 2026-04-01

IN PLAIN ENGLISH
  US Consumer Price Index (CPIAUCSL) is forecast to rise about 3% over the
  next 12 months, to around 341 index 1982-84=100. Based on how wrong this
  method has actually been before, the true value should land between 326
  index 1982-84=100 and 357 index 1982-84=100 about 80% of the time. Before
  showing you this, Delphi re-ran the same method at 21 points in the past
  and compared its predictions to what really happened: it was typically off
  by 1.1%, versus 2.3% for simply assuming nothing changes. So the method
  has earned some trust here — its past misses were 52% smaller than the
  lazy guess. (5 forecasting methods competed for this job on older data;
  drift (random walk + drift) won, and the track record above comes from
  newer data it had never seen during the tryout.)

FORECAST  (12 months -> 2027-04-01)
  last observed : 332 index 1982-84=100
  point         : 341 index 1982-84=100  (+2.7%)
  80% interval  : 326 index 1982-84=100 – 357 index 1982-84=100
  implied YoY   : +2.7% at horizon end

BACKTEST  (walk-forward, 21 origins, model: drift (random walk + drift))
  MAPE          : 1.13%   (random walk: 2.29%)
  MASE          : 4.59    (random walk: 9.58; lower is better)
  verdict       : model beats the random-walk forecast by 52.0% MAE
  selection     : auto — won the 12 earlier selection origins
  scoring       : metrics above are from the 9 later validation origins
                  (nested selection — no winner's curse in the reported skill)
```

![CPI forecast](docs/fred_cpi.png)

Two honest things worth noticing. First, on real CPI the auto-select picked the humble **drift model** — it beat both the GBM and SARIMAX. Simple models win on smooth series, and Delphi doesn't pretend otherwise. Second, holdout coverage on real CPI runs **70–76% against the 80% target**: the calibration window includes the 2021-22 inflation surge, a genuine regime break, and conformal guarantees are only approximate under distribution shift. The leaderboard reports that number instead of hiding it.

`"unemployment"` routes to UNRATE and `"interest rates"`/`"fed funds"` to FEDFUNDS; any monthly FRED series works explicitly via `--series ID`:

```bash
delphi forecast "where is US unemployment headed over the next year?"
delphi backtest --series FEDFUNDS --horizon 6
```

(Run that last one: on fed funds **the random walk wins** — monetary policy isn't forecastable from its own history, and SARIMAX outright diverges on near-zero ZIRP-era rates, which the leaderboard reports as `— diverged on this series —` rather than pretending it produced a number.)

> The default data source is **synthetic** so the whole pipeline runs offline with zero credentials. Ask a macro question and it pulls **live FRED data** (CPI, unemployment, fed funds — see below); point it at real housing data with `--source zillow`, or any monthly series with `--source csv`.

## Why this is different

There are a hundred "predict the price" repos. Delphi is built around three commitments that make a forecast trustworthy:

1. **It always backtests before it answers — and the backtest picks the forecaster, honestly.** Every forecast is preceded by a walk-forward replay of history, benchmarked against a random walk, and by default (`--model auto`) the winner among five candidates (GBM, SARIMAX, drift, seasonal naive, naive) produces the headline forecast. Selection is **nested**: the winner is chosen on earlier origins and its reported skill comes from later origins it was never selected on — so the skill number carries no winner's-curse optimism. `delphi backtest` shows the full leaderboard.
2. **Honest, calibrated uncertainty.** The prediction band isn't a textbook ±1.96σ assumption. By default it's a **split-conformal interval with the finite-sample correction**, built from the model's own out-of-sample log errors at each horizon — and its coverage claim is *checked*, not asserted: the leaderboard's holdout column builds the band from earlier origins only and scores it on later ones. Calibration happens in **log space** because on a growing price series level-space (USD) errors scale with the price level; bands calibrated in dollars on cheap early years are systematically too narrow later. (Delphi's own holdout check is what catches that mistake — it's how we caught it.) An asymmetric `--intervals empirical` band is available when you want signed-error quantiles that capture bias.
3. **Grounded by design.** The report is generated from a dict of computed facts. No figure appears that isn't a backtest metric, a data fact, or a model output. Even the plain-English summary is assembled from those computed numbers, so the friendly version can never drift from the honest one. The optional LLM narrator only ever rewrites *those same facts* into prose — it is structurally incapable of making a number up.

## The jargon, translated

| Term in the report | What it actually means |
|---|---|
| **Walk-forward backtest** | Rewind to a past month, forecast forward using only data available *then*, check against what really happened. Repeat at many past moments ("origins"). No peeking at the future. |
| **Random walk / naive** | The laziest possible forecast: "it'll stay exactly where it is." Surprisingly hard to beat — any method that can't is worthless, so it's the benchmark everywhere here. |
| **MAPE** | "Typically off by X%." The average percentage miss across all backtested forecasts. |
| **MASE** | The same misses measured in units of a one-*month* naive error. Over a 12-month horizon a MASE above 1 is normal — compare it to the random walk's MASE on the same horizon, not to 1. |
| **vs naive / skill** | How much smaller the model's misses were than the random walk's, over the same horizon. The single most important number in the report. |
| **Conformal interval** | A range sized from the method's *actual past misses* (with a small-sample safety correction), instead of a textbook ±σ assumption. That's why "80%" is a checked claim, not a vibe. |
| **Holdout coverage** | The check itself: build the band from earlier origins only, then count how often later reality landed inside. If an "80%" band covers 50%, you'd see it in the leaderboard. |
| **Nested selection** | The model that forecasts is picked on older data and scored on newer data it never saw — like judging a hire by their first months on the job, not by the work trial they were coached for. Removes "winner's curse" optimism. |

## Quickstart

```bash
git clone <your-fork-url> delphi && cd delphi
python -m venv .venv && source .venv/bin/activate
pip install -e .

delphi forecast "where are Denver home prices headed over the next 2 years?" --plot denver.png
delphi forecast "where is US inflation headed over the next year?"   # live FRED data
delphi forecast --region "Seattle" --horizon 18 --level 0.9
delphi forecast "Austin housing next 12 months" --json    # grounded facts as JSON
delphi forecast "..." --model gbm                         # pin a model (default: auto)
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
question ──► data (synthetic / FRED / Zillow / CSV)
         ──► walk-forward bake-off (5 models) ──► winner fits on all history
         ──► forecast + conformal band ──► grounded report ──► (optional) LLM narrative
```

| Stage | What happens | The quant substance |
|---|---|---|
| **Data** (`data.py`) | Load a monthly series. Synthetic housing is an AR(1) log-return process with drift + seasonality — autocorrelated, so a momentum model *can* beat a random walk. | Realistic generative process; real loaders for FRED (keyless, stdlib-only, cached), Zillow, and CSV. |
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
  data.py         # synthetic + FRED + Zillow + CSV loaders, with provenance
  models.py       # naive / drift / seasonal-naive / SARIMAX baselines, GBM momentum model
  backtest.py     # walk-forward, metrics (RMSE/MAE/MAPE/MASE/pinball),
                  #   conformal + empirical bands, holdout coverage check
  leaderboard.py  # `delphi backtest` — every model through the same eval; feeds auto-select
  forecast.py     # end-to-end pipeline (--model auto: bake-off winner forecasts)
  report.py       # grounded report (the "won't bullshit you" core)
  viz.py          # forecast chart
  cli.py          # `delphi forecast ...`, `delphi backtest ...`, FRED question routing
  agent/llm.py    # optional grounded LLM narrative (Anthropic)
app/dashboard.py  # Streamlit UI
tests/            # incl. beats-random-walk, holdout-coverage, auto-select, FRED tests
```

## Tests

```bash
pip install -e '.[dev]' && pytest -q
```

The suite includes the project's whole premise as assertions: the momentum model beats a random walk on the autocorrelated series, the leaderboard ranks it above naive, auto-select picks the nested-selection winner and reports validation-origin metrics, the conformal band is log-symmetric and conservative, the FRED loader parses real CSVs (with a live test that skips offline), and — the honest one — **holdout coverage of the 80% band lands at or above target** when calibrated on earlier origins and scored on later ones.

## Roadmap

- [x] **SARIMAX** baseline for a classical econometric benchmark.
- [x] **Conformal** intervals (finite-sample corrected, log-space) + out-of-sample coverage check.
- [x] **Leaderboard** eval harness (`delphi backtest`).
- [x] **Auto-select**: the leaderboard winner drives the headline forecast.
- [x] **Macro pack** — live FRED series (CPI, unemployment, fed funds) with plain-English routing.
- [x] **Nested selection** — the winner is picked on early origins and scored on later ones, so reported skill has no winner's-curse optimism.
- [ ] **Quantile regression** (direct multi-horizon pinball-loss models) as a third interval method.
- [ ] **Markets pack** — factor/return forecasting with the same honesty contract.
- [ ] Richer agent: parse the question into a full task spec (data source + model + horizon) before running.

## License

MIT — see [LICENSE](LICENSE).
