# From Signal to Dollars: CS 4973 Final Project

A long-only US equity strategy at about 5% tracking error against the supplied benchmark, rebalanced
monthly on a $1bn fund. This README shows how to reproduce every number on our slides.

The course's description of the data, units and timing conventions is in [DATA_README.md](DATA_README.md).

## Setup

```bash
pip install numpy pandas
```

Nothing else is needed (tested with Python 3.13, numpy 2.1, pandas 2.2). Run every command from this folder.
matplotlib is optional: only `risk_research.py --strategy` uses it, for one chart.

## The strategy in one paragraph

Each month-end, `strategy.py` (the sealed-test entry point) calls three modules:

1. **Alpha model** (`alpha.py`): five signals (`momentum_3_1`, `cash_flow_yield`, `earnings_yield`,
   `investment`, `cash_flow_to_equity`) are winsorised, z-scored across benchmark members and combined with
   equal weights; expected active return = IC x volatility x score (IC = 0.0651).
2. **Risk model** (`risk_model.py`): a statistical (PCA) factor model, K = 5 factors on 120 months of
   returns, plus an alpha factor so the optimiser cannot treat its own bet as diversifiable.
3. **Optimiser** (`portfolio.py`): long-only, fully invested, about 5% predicted tracking error, at most
   +/-3% active weight per stock and +/-5% per sector, holdings at most 1 day of trading volume, and a
   trading-cost penalty (the supplied cost model, cost aversion 8).

The strategy is frozen: settings were chosen on 2001-2014 only, and the 2015-2020 validation period was
looked at once, after everything was final.

## Reproducing the results, stage by stage

Times are on a laptop. Commands marked **logs** append rows to a log file every time they run.

### 1. Research (signals)

| Command | What it gives | Output | Time |
|---|---|---|---|
| `python signals.py` | IC, IC t-stat, quintile spread and t-stat of every signal, research period (2001-2014) | `research_summary.csv`, **logs** to `signal_log.csv` | |
| `python signals.py --check` | the same, plus a look-ahead check: every signal rebuilt from data cut off at four dates must match | printed | |
| `python validation.py` | the ONE look at 2015-2020: the final composite and its five signals, research vs validation | `validation_summary.csv`, **logs** to `signal_log.csv` | <1 min |

`validation.py` refuses to run again once `signal_log.csv` has validation rows. Every signal and variation
tried is in `signal_log.csv`; some research rows appear twice because the script was re-run, so count
distinct (signal, variant) pairs (26 in research).

### 2. Alpha model

| Command | What it gives | Output | Time |
|---|---|---|---|
| `python alpha_model_prep.py` | correlations between the five scores, equal vs IC weights, the IC used in `alpha.py`, forecast sizes | printed, **logs** to `signal_log.csv` | |

### 3. Risk model

See [RISK_MODEL.md](RISK_MODEL.md) for details.

| Command | What it gives | Output |
|---|---|---|
| `python risk_research.py --check` | look-ahead, HW5 match, positive-definite checks | printed |
| `python risk_research.py` | PCA only: predicted vs realised TE of test portfolios, research period (the 2.48x on the risk model slide) | `risk_summary.csv`, `risk_monthly.csv`, `risk_scree.csv`, **logs** to `risk_log.csv` |
| `python risk_research.py --alpha --ks 3 5 10 20 --windows 36 60 120` | with the alpha factor: choice of K and window (the 1.13x on the risk model slide, appendix B) | `risk_summary_alpha.csv`, `risk_monthly_alpha.csv`, `risk_scree_alpha.csv`, **logs** to `risk_log.csv` |
| `python risk_research.py --strategy` | the strategy's own predicted vs realised TE, by period and by month, and the range of realised TE over any 5 years (used for the sealed-test TE range); needs the final backtest's files | `risk_strategy_te.csv`, `risk_strategy_te_monthly.csv`, `risk_strategy_te.png` (only if matplotlib is installed) |
| `python fundamental_research.py` | the fundamental risk model we compared against (not used by the strategy) | `fundamental_results/` |

`--strategy` re-runs nothing and takes seconds: it reads the monthly predicted TE from
`portfolio_diagnostics_aum1e9.csv` (column `predicted_te`, from the same risk model) and the realised active
returns from `practice_results_aum1e9.csv`.

### 4-5. Portfolio construction and backtest

| Command | What it gives | Output | Time |
|---|---|---|---|
| `python run_portfolio.py --aum 1e9 --tag aum1e9` | **the final backtest**, 2001-2020 on $1bn: active return before and after costs, TE, IR, turnover, worst drawdown, active share, predicted TE, transfer coefficient | `practice_results_aum1e9.csv`, `portfolio_diagnostics_aum1e9.csv` | ~8 min |
| `python run_practice.py --strategy strategy.py` | the same backtest through the course's own runner (what the sealed test runs) | `practice_results.csv` | ~8 min |

Choosing the settings (research period only; every configuration tried is in `portfolio_tuning_log.csv`):

```bash
python run_portfolio.py --end 2014-11-30 --tag tune_ca1 --set cost_aversion=1
python run_portfolio.py --end 2014-11-30 --tag tune_ca2 --set cost_aversion=2
python run_portfolio.py --end 2014-11-30 --tag tune_ca4 --set cost_aversion=4
python run_portfolio.py --end 2014-11-30 --tag tune_ca8 --set cost_aversion=8
python run_portfolio.py --end 2014-11-30 --tag tune_to10 --set cost_aversion=1 max_turnover=0.10
python run_portfolio.py --end 2014-11-30 --tag tune_to05 --set cost_aversion=1 max_turnover=0.05
```

`--set` overrides any entry of `SETTINGS` in `portfolio.py`; `--tag` keeps each run's files separate.
Running several at once is faster with `OMP_NUM_THREADS=1` set.

### 6. Attribution, road to dollars, capacity

Capacity needs the backtest at several fund sizes first (about 8 minutes each; they can run in parallel):

```bash
python run_portfolio.py --aum 3e9   --tag aum3e9
python run_portfolio.py --aum 10e9  --tag aum10e9
python run_portfolio.py --aum 30e9  --tag aum30e9
python run_portfolio.py --aum 100e9 --tag aum100e9
```

Then (a few seconds):

```bash
python attribution.py --tag aum1e9 --split --capacity
```

| Section | What it gives | Output |
|---|---|---|
| 1. Attribution | active return before costs split into market, size, value, momentum, sectors and unexplained, for 2001-2020, 2001-2014 and 2015-2020 | `attribution_aum1e9.csv`, `factor_returns_aum1e9.csv` |
| 2. Road to dollars | paper long-short return -> after portfolio limits -> after costs -> dollars, per period | `road_to_dollars_aum1e9.csv` |
| 3. Capacity | active return after costs and dollars a year at $1bn to $100bn | `capacity.csv` |

## Headline numbers ($1bn)

| | 2001-2014 (research) | 2015-2020 (validation) | 2001-2020 |
|---|---|---|---|
| Paper long-short, composite | 14.84% | 2.89% | |
| Active return before costs | 4.15% | -0.51% | 2.75% |
| Trading costs | 0.48% | 0.42% | 0.46% |
| Active return after costs | 3.67% | -0.93% | 2.29% |
| Dollars a year | $37m | -$9m | $23m |
| Tracking error | 4.95% | 4.92% | 4.97% |
| Information ratio after costs | 0.74 | -0.19 | 0.46 |

From `python attribution.py --tag aum1e9 --split`. The 2001-2020 figures, turnover (51% a year), active
share (78%), average holdings (147), worst drawdown (-18.9%), predicted TE (4.76%) and transfer coefficient
(0.25) are printed by `python run_portfolio.py --aum 1e9 --tag aum1e9`.

## The sealed test

`strategy.py` defines `build_portfolio(data, date, current_weights)` as the brief requires. It uses only the
data it is given, needs no saved files, and takes about 2.5 s a month (about 2.5 minutes for 60 months).

## Files

| File | Stage | What it is |
|---|---|---|
| `signals.py` | 1 | every signal (point-in-time) and the IC / quintile tests |
| `validation.py` | 1 | the one-time validation test |
| `alpha.py`, `alpha_model_prep.py` | 2 | the alpha model and the research behind its weights and IC |
| `risk_model.py`, `risk_research.py`, `RISK_MODEL.md` | 3 | the risk model, its calibration, and how to use it |
| `fundamental_risk.py`, `fundamental_research.py` | 3 | the fundamental risk model we compared (not used) |
| `portfolio.py` | 4 | the optimiser and its settings (each one justified in comments) |
| `strategy.py` | 4-5 | the sealed-test entry point |
| `run_portfolio.py` | 5 | backtest runner that also saves the optimiser's diagnostics |
| `attribution.py` | 6 | attribution, road to dollars, capacity |
| `fp_engine.py`, `run_practice.py`, `example_strategy.py`, `data/` | | supplied by the course |
| `signal_log.csv`, `risk_log.csv`, `portfolio_tuning_log.csv` | | everything we tried |
