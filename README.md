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
  80% interval  : 789,565 USD – 838,576 USD

BACKTEST  (walk-forward, 21 origins, model: gradient-boosted momentum)
  MAPE          : 2.40%   (random walk: 5.40%)
  MASE          : 2.94    (random walk: 6.85; lower is better)
  verdict       : model beats the random-walk forecast by 57.1% MAE

The 80% band is the empirical range of this model's walk-forward
errors at each horizon — a measured interval, not an assumption.
```

> The default data source is **synthetic** so the whole pipeline runs offline with zero credentials. Point it at real housing data with `--source zillow`, or any monthly series with `--source csv`.

## Why this is different

There are a hundred "predict the price" repos. Delphi is built around three commitments that make a forecast trustworthy:

1. **It always backtests before it answers.** Every forecast is preceded by a walk-forward replay of history and benchmarked against a random walk. The verdict — *did we actually add value?* — is reported up front, in the model's own error units.
2. **Honest, calibrated uncertainty.** The prediction band isn't a textbook ±1.96σ assumption. It's the **empirical distribution of the model's own out-of-sample errors at each horizon** — a conformal-style interval that's calibrated by construction and widens the way real uncertainty does.
3. **Grounded by design.** The report is generated from a dict of computed facts. No figure appears that isn't a backtest metric, a data fact, or a model output. The optional LLM narrator only ever rewrites *those same facts* into prose — it is structurally incapable of making a number up.

## Quickstart

```bash
git clone <your-fork-url> delphi && cd delphi
python -m venv .venv && source .venv/bin/activate
pip install -e .

delphi forecast "where are Denver home prices headed over the next 2 years?" --plot denver.png
delphi forecast --region "Seattle" --horizon 18 --level 0.9
delphi forecast "Austin housing next 12 months" --json   # grounded facts as JSON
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
| **Model** (`models.py`) | Gradient-boosted trees on lagged log-returns, rolled forward recursively. Baselines: random walk and drift. | Returns modeled in stationary log space; recursive multi-step. |
| **Backtest** (`backtest.py`) | Expanding-window walk-forward over many origins; no look-ahead. | RMSE / MAE / MAPE / **MASE**, benchmarked against the naive forecast → skill score. |
| **Intervals** (`backtest.py`) | The band is the per-horizon empirical quantiles of walk-forward errors. | Conformal-style, distribution-free, calibrated — not an `±σ` assumption. |
| **Report** (`report.py`) | Assemble computed facts → deterministic, fully grounded text/markdown. | Single source of truth for every number. |
| **Agent** (`agent/llm.py`) | Optional: an LLM rewrites the grounded facts into prose, forbidden from introducing new numbers. | The "agent skill" surface, kept honest. |

### A note on MASE

MASE scales error by the **one-step** in-sample naive error, so on a 12-month-ahead forecast a MASE above 1 is normal and expected — it does *not* mean "worse than a random walk." Whether the model beats the random walk is judged against the **naive forecast over the same horizon** (the `verdict` line). Getting this distinction right is exactly the kind of thing the backtest is there to make explicit.

## Project layout

```
delphi/
  data.py        # synthetic + Zillow + CSV loaders, with provenance
  models.py      # naive / drift baselines, gradient-boosted momentum model
  backtest.py    # walk-forward, metrics (RMSE/MAE/MAPE/MASE/pinball), empirical intervals
  forecast.py    # end-to-end pipeline
  report.py      # grounded report (the "won't bullshit you" core)
  viz.py         # forecast chart
  cli.py         # `delphi forecast ...`
  agent/llm.py   # optional grounded LLM narrative (Anthropic)
app/dashboard.py # Streamlit UI
tests/           # incl. a test asserting the model beats a random walk
```

## Tests

```bash
pip install -e '.[dev]' && pytest -q
```

The suite includes the project's whole premise as an assertion — that the momentum model beats a random walk on the autocorrelated series — plus interval-ordering and rough-coverage checks on the prediction band.

## Roadmap

- **Quantile-regression** point intervals alongside the empirical band; **conformalized** intervals with formal coverage guarantees.
- **SARIMAX** baseline for a classical econometric benchmark.
- **Macro pack** — nowcast inflation / GDP from FRED (a second domain that reuses the same engine).
- **Markets pack** — factor/return forecasting with the same honesty contract.
- Richer agent: parse the question into a full task spec (data source + model + horizon) before running.

## License

MIT — see [LICENSE](LICENSE).
