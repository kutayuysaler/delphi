# Delphi

[![tests](https://github.com/kutayuysaler/delphi/actions/workflows/ci.yml/badge.svg)](https://github.com/kutayuysaler/delphi/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3b82f6)
![license](https://img.shields.io/badge/license-MIT-22c55e)

**A forecasting agent that refuses to predict without backtesting.**

Most forecasting demos hand you a confident line into the future and hope you don't ask how it did in the past. Delphi does the opposite: ask it a plain-English question, and it returns a forecast that ships with **calibrated prediction intervals**, a **walk-forward backtest**, and a **grounded report whose every number is computed from the data** — never invented. If the model can't beat a random walk, the report says so.

## The idea in 30 seconds

Anyone can draw a line going up and call it a forecast. The hard questions are the ones a forecast usually dodges:

1. **"How wrong are you, typically?"** — Before answering, Delphi rewinds history and makes the same forecast at 21 past moments where it can check the answer. Your forecast arrives with that track record attached.
2. **"Compared to what?"** — Every model must beat *"assume nothing changes"* (the random walk). Most don't, most of the time. When nothing beats the lazy guess on data it hadn't seen, Delphi's forecast **is** that baseline, clearly labeled — it refuses to be clever without proof.
3. **"What's the realistic range?"** — The shaded band isn't a textbook formula; it's sized from the method's *actual past misses*, so "80%" means it really contained the truth about 80% of the time.
4. **"Which method should forecast?"** — Five compete. The winner is picked on older data and scored on newer data it never saw — like hiring after a work trial, then judging by the first months on the job, not the trial it was coached for.

Every report leads with a plain-English summary; the full quant detail follows for those who want it.

> Real data, no API keys: **~900 US metros** via Zillow, **US macro** (CPI, unemployment, fed funds) via FRED — or **any monthly CSV** you bring. A synthetic demo mode means the whole pipeline also runs offline.

This is a **real forecast of New York home values**, from live Zillow data:

![Delphi forecast](docs/forecast.png)

```text
$ delphi forecast "where are New York home prices headed over the next 12 months?" --source zillow

Question: where are New York home prices headed over the next 12 months?
Series:   New York, NY home value (ZHVI)  [source: Zillow ZHVI]
History:  180 months, 2011-05-01 -> 2026-04-01

IN PLAIN ENGLISH
  New York, NY home value (ZHVI) is forecast to rise about 3% over the next
  12 months, to around 740,675 USD. Based on how wrong this method has
  actually been before, the true value should land between 703,614 USD and
  779,688 USD about 80% of the time. Before showing you this, Delphi re-ran
  the same method at 21 points in the past and compared its predictions to
  what really happened: it was typically off by 1.3%, versus 2.8% for simply
  assuming nothing changes. So the method has earned some trust here — its
  past misses were 55% smaller than the lazy guess. (5 forecasting methods
  competed for this job on older data; SARIMAX(1,1,1)x(0,1,1,12) won, and
  the track record above comes from newer data it had never seen during the
  tryout.)

FORECAST  (12 months -> 2027-04-01)
  last observed : 718,397 USD
  point         : 740,675 USD  (+3.1%)
  80% interval  : 703,614 USD – 779,688 USD
  implied YoY   : +3.1% at horizon end

BACKTEST  (walk-forward, 21 origins, model: SARIMAX(1,1,1)x(0,1,1,12))
  MAPE          : 1.28%   (random walk: 2.84%)
  MASE          : 3.81    (random walk: 8.48; lower is better)
  verdict       : model beats the random-walk forecast by 55.1% MAE
  selection     : auto — won the 12 earlier selection origins
  scoring       : metrics above are from the 9 later validation origins
                  (nested selection — no winner's curse in the reported skill)

The 80% band is a split-conformal interval (finite-sample corrected)
built from this model's absolute walk-forward errors at each horizon.
```

Notice the selection lines: Delphi defaults to `--model auto`, which backtests five candidate forecasters and lets the winner produce the headline forecast — on real New York data the classical SARIMAX earned the spot over the ML model, with a +55% out-of-sample edge. Selection is **nested**: the winner is picked on the *earlier* backtest origins, and the skill you're shown comes from *later* origins it was never selected on — so there is no winner's-curse optimism in that number.

And every model has to survive the same gauntlet — `delphi backtest` ranks them all through an identical walk-forward eval, including an *out-of-sample* check that the intervals keep their promised coverage:

```text
$ delphi backtest "New York housing" --source zillow

WALK-FORWARD LEADERBOARD  (New York, NY home value (ZHVI), h=12 months, 21 origins)
model                           MAPE   MASE  vs naive  80% holdout cov.
-----------------------------------------------------------------------
SARIMAX(1,1,1)x(0,1,1,12)      1.24%   3.20    +55.0%             93.5%
drift (random walk + drift)    1.42%   3.68    +48.3%            100.0%
gradient-boosted momentum      1.55%   4.13    +42.0%             90.7%
naive (random walk)            2.73%   7.11     +0.0%             99.1%
seasonal naive                 4.87%  12.65    -77.9%             75.0%

vs naive = % lower MAE than the random-walk forecast at the same horizon.
holdout cov. = how often later origins landed inside the 80% finite-
sample conformal band built from earlier origins only — an honest,
out-of-sample calibration check.
```

(Real data, and the classical SARIMAX beats the ML model. The leaderboard exists precisely so the headline model has to *earn* its spot rather than be assumed.)

## When nothing works, Delphi says so

The same command on **Austin** — a market that boomed in 2021 and busted in 2022 — produces the most honest output in this README. Every model that won the tryout fell apart on validation data, so Delphi *declines to be clever*:

![Austin: no model earned the right to forecast](docs/austin_honest.png)

```text
$ delphi forecast "where are Austin home prices headed over the next 12 months?" --source zillow

IN PLAIN ENGLISH
  Austin, TX home value (ZHVI) is forecast to stay roughly flat over the
  next 12 months, to around 430,490 USD. Based on how wrong this method has
  actually been before, the true value should land between 350,661 USD and
  528,492 USD about 80% of the time. ... All 5 forecasting methods competed
  — and none kept a real edge over simply assuming no change on data they
  hadn't seen. So rather than pretend, this forecast IS that humble
  no-change baseline, with honestly-sized uncertainty around it.

BACKTEST  (walk-forward, 21 origins, model: naive (random walk))
  verdict       : no candidate beat the random walk out-of-sample
  selection     : auto — the selection winner LOST its edge on the 9
                  validation origins, so Delphi declines to be clever:
                  this forecast is the no-change baseline, stated plainly.
```

Across real metros this split is the norm, not the exception: New York (+55%), Chicago (+23%), Miami (+15%) have genuine out-of-sample skill; Austin, Phoenix, Dallas and the national index don't, and Delphi says so. A forecasting tool that can't tell you *when it doesn't work* can't be trusted when it says it does.

## The hard exam: one real year, 20 cities

A backtest is still the method's own homework. So here is a plain exam: hide everything after April 2025, let Delphi forecast 20 big US cities one year ahead, then open the envelope.

```text
$ python scripts/replay_year.py

city                real price           Delphi range   Delphi off  no change off
New York, NY           718,397      696,323 - 758,583         1.2%           4.0%
Los Angeles, CA        969,589    933,632 - 1,128,031         5.8%           0.0%
Chicago, IL            349,901      316,533 - 361,774         3.3%           4.1%
Dallas, TX             366,743      342,321 - 403,323         1.3%           3.6%
Houston, TX            308,211      290,941 - 320,537         0.9%           2.1%
Washington, DC         582,461      578,416 - 639,957         4.5%           0.5%
Philadelphia, PA       386,647      375,043 - 411,702         1.6%           2.6%
Miami, FL              473,725      452,693 - 523,586         2.8%           3.6%
Atlanta, GA            381,835      332,064 - 389,954         5.8%           2.3%
Boston, MA             736,881      702,690 - 783,134         0.7%           1.5%
Phoenix, AZ            448,933      384,994 - 543,084  no forecast           1.9%
San Francisco, CA    1,145,541  1,127,572 - 1,346,538         7.6%           1.5%
Riverside, CA          586,623      574,970 - 708,443         8.8%           1.1%
Detroit, MI            266,496      264,029 - 292,200         4.2%           2.9%
Seattle, WA            755,116      638,337 - 768,912         7.2%           1.9%
Minneapolis, MN        391,192      347,010 - 416,127         2.9%           2.0%
San Diego, CA          943,055    915,015 - 1,135,005         8.1%           1.5%
Tampa, FL              359,150      322,537 - 378,916         2.7%           3.9%
Denver, CO             575,130      516,223 - 682,153  no forecast           3.2%
Baltimore, MD          402,887      381,253 - 423,080         0.3%           0.8%

real price inside the 80% range : 20 of 20
closer than 'nothing changes'   : 9
farther than 'nothing changes'  : 9
refused to name a price         : 2
```

What this says, without decoration:

- **The range kept its promise.** It aims at 8 in 10, and the real price was inside it in all 20 cities. The bands are on the careful side.
- **The single best guess is no miracle.** It was closer than "nothing changes" in 9 cities, farther in 9, and in 2 Delphi refused to name a price. A good track record in the backtest did not guarantee a better guess in this one year.

One year is one draw: these cities share one national market, so this is closer to one test than to twenty. You can play the same exam yourself on [kutayuysaler.github.io](https://kutayuysaler.github.io/#more).

## Where the data comes from

| Source | Coverage | Real? |
|---|---|---|
| `--source zillow` | ~900 US metros, monthly since 2000 (Zillow ZHVI, keyless) | ✅ real |
| World inflation routing | Euro area, Germany, France, Italy, Spain, Netherlands, Türkiye (Eurostat HICP via FRED) | ✅ real |
| Markets routing | S&P 500, USD/EUR, JPY/USD, USD/GBP, 10-year Treasury yield (FRED) | ✅ real |
| US macro routing / `--series ID` | CPI, unemployment, fed funds — or any monthly/daily FRED series | ✅ real |
| `--source csv` | Anything you have (`date,value`, monthly) | ✅ yours |
| `--source synthetic` (default) | Any city name seeds a realistic offline generator | 🧪 demo |

Every FRED series in the catalog was **verified against the live endpoint before shipping** — stale or discontinued series (UK and Japan CPI on FRED, for instance) were excluded rather than listed and broken. Why not every world *city* out of the box? There is no free, keyless, *monthly city-level* housing index covering the world. Rather than fake one, Delphi ships real US metros, real world economies, real markets — and labels the demo generator as a demo, everywhere it appears. `delphi sources` lists it all.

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

And it's not just the US. Plain-English questions route to a **live-verified catalog of world economies and markets** (Eurostat HICP and market series via FRED — every ID tested against the live endpoint before shipping):

```bash
delphi forecast "where is inflation in Germany headed over the next 12 months?"
delphi forecast "turkish inflation over the next year"
delphi forecast "where is the S&P 500 headed?"
delphi forecast "where is the euro headed?"        # USD per EUR
delphi forecast "10 year treasury yield"
delphi sources                                     # list everything that's available
```

Each one tells its own honest story on real data: on the **S&P 500**, the drift model beats the random walk by 39% out-of-sample (equity drift is real — and the 80% band still spans 6,100 to 11,700 points, because that's what honest equity uncertainty looks like). On **Türkiye's** high-inflation series, momentum is genuinely forecastable (+44% vs naive). On **Germany**, where inflation has gone flat since 2023, *nothing* beats no-change — so Delphi says so and shows the baseline.

`"unemployment"` routes to UNRATE, `"fed funds"` to FEDFUNDS; any monthly (or daily — auto-averaged) FRED series works explicitly via `--series ID`:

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
3. **Grounded by design.** The report is generated from a dict of computed facts. No figure appears that isn't a backtest metric, a data fact, or a model output. Even the plain-English summary is assembled from those computed numbers, so the friendly version can never drift from the honest one. The optional LLM narrator is given only *those same facts* and told to use no other number; the computed report always stays the source of truth.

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
| **Fallback to baseline** | If the tryout winner shows *no* edge over "nothing changes" on its validation data, Delphi's forecast becomes the no-change baseline itself, clearly labeled. Refusing to be clever without proof is a feature. |

## Quickstart

```bash
git clone https://github.com/kutayuysaler/delphi.git && cd delphi
python -m venv .venv && source .venv/bin/activate
pip install -e .

delphi forecast "where are Miami home prices headed?" --source zillow   # real Zillow data
delphi forecast "where is inflation in Germany headed over the next year?"  # live FRED
delphi forecast "where is the S&P 500 headed?"                           # markets too
delphi forecast --region "Seattle" --horizon 18 --level 0.9
delphi forecast "Austin housing next 12 months" --json    # grounded facts as JSON
delphi forecast "..." --model gbm                         # pin a model (default: auto)
delphi forecast "..." --intervals empirical               # asymmetric signed-error band
delphi backtest "Austin housing next 12 months"           # model leaderboard
python scripts/replay_year.py                             # the 20-city exam above
```

Optional extras:

```bash
pip install -e '.[app]'       # interactive dashboard:  streamlit run app/dashboard.py
pip install -e '.[llm]'       # LLM narrative:           delphi forecast "..." --llm   (needs ANTHROPIC_API_KEY)
# real data (Zillow, FRED) needs no extra — it's stdlib-only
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
scripts/replay_year.py  # one real year, 20 cities: what Delphi said, what happened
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
