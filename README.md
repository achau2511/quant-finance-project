# CS 4973 Final Project: From Signal to Dollars

A long-only US equity strategy run at about 5% tracking error against the supplied benchmark,
rebalanced monthly on a $1bn fund. This file explains how to reproduce every number on our slides.


## Setup

```
pip install numpy pandas
```

Tested with Python 3.13, numpy 2.1 and pandas 2.2. matplotlib is optional and is only used to draw
risk_strategy_te.png. Run every command from this folder.


## The strategy

strategy.py is the file the sealed test runs. Each month-end it does three things.

1. Alpha model (alpha.py). Five signals (momentum_3_1, cash_flow_yield, earnings_yield, investment,
   cash_flow_to_equity) are winsorised at the 1st and 99th percentiles, z-scored across benchmark
   members, capped at +/-3 with missing values set to 0, and combined with equal weights. Expected
   active return = IC x volatility x score, with IC = 0.0651.
2. Risk model (risk_model.py). A statistical (PCA) factor model with 5 factors estimated on 120 months
   of returns, plus one extra factor built from the alpha score so the optimiser cannot treat its own
   bet as diversifiable risk.
3. Optimiser (portfolio.py). Long-only and fully invested, about 5% predicted tracking error, at most
   +/-3% active weight per stock and +/-5% per sector, no holding larger than 1 day of trading volume,
   and a trading-cost penalty from the supplied cost model with cost aversion 8.

All settings were chosen on 2001-2014. The 2015-2020 validation period was looked at once, after
everything was final.


## Order to run

Steps 1 to 3 must run in this order, because each result was copied by hand into the next file: the
chosen signals and the IC into alpha.py, then K and the window into risk_model.py.

Commands marked "(logs)" add rows to a log file every time they run.

### 1. Signals

```
python signals.py              (logs to signal_log.csv)
python signals.py --check
```

Tests all 24 signals on 2001-2014: monthly IC, IC t-stat, top-minus-bottom quintile spread and its
t-stat. Writes research_summary.csv and monthly_research.csv. With --check it also rebuilds every
signal from data cut off at three dates (2003-06-30, 2009-03-31, 2014-11-30) and checks that it
matches, to catch look-ahead.

### 2. Alpha model

```
python alpha_model_prep.py     (logs to signal_log.csv)
```

Prints the correlations between the five scores, equal weights against IC weights, the composite IC
used in alpha.py, and the size of the forecasts.

### 3. Risk model

```
python risk_research.py --check
python risk_research.py                                              (logs to risk_log.csv)
python risk_research.py --alpha --ks 3 5 10 20 --windows 36 60 120   (logs to risk_log.csv)
```

--check runs the look-ahead, HW5-match and positive-definite checks. The second command is the PCA-only
model (K = 1, 3, 5, 10, 20 and windows of 36, 60, 120 months) and writes risk_summary.csv,
risk_monthly.csv and risk_scree.csv. The third adds the alpha factor and writes the same files with an
_alpha suffix. K = 5 and 120 months were chosen from this last grid.

### 4. Fundamental risk model (compared, not used)

```
python fundamental_research.py
```

Writes fundamental_results/summary.csv and fundamental_results/monthly.csv.

### 5. Choosing the portfolio settings (2001-2014 only)

```
python run_portfolio.py --end 2014-11-30 --tag tune_ca1 --set cost_aversion=1
python run_portfolio.py --end 2014-11-30 --tag tune_ca2 --set cost_aversion=2
python run_portfolio.py --end 2014-11-30 --tag tune_ca4 --set cost_aversion=4
python run_portfolio.py --end 2014-11-30 --tag tune_ca8 --set cost_aversion=8
python run_portfolio.py --end 2014-11-30 --tag tune_to10 --set cost_aversion=1 max_turnover=0.10
python run_portfolio.py --end 2014-11-30 --tag tune_to05 --set cost_aversion=1 max_turnover=0.05
```

--set overrides an entry of SETTINGS in portfolio.py and --tag keeps each run's output files separate.
Running several at once is faster with OMP_NUM_THREADS=1 set.

No script writes portfolio_tuning_log.csv. It was filled in by hand from the summary that each of these
six runs prints.

### 6. Validation (once only)

```
python validation.py           (logs to signal_log.csv)
```

The one look at 2015-2020, for the final composite and its five signals. Writes validation_summary.csv.
It refuses to run again once signal_log.csv has validation rows, so the saved file is the result.

### 7. Final backtest, and the runs needed for capacity

```
python run_portfolio.py --aum 1e9   --tag aum1e9
python run_portfolio.py --aum 3e9   --tag aum3e9
python run_portfolio.py --aum 10e9  --tag aum10e9
python run_portfolio.py --aum 30e9  --tag aum30e9
python run_portfolio.py --aum 100e9 --tag aum100e9
```

About 8 minutes each; they can run in parallel. The $1bn run is the final backtest for 2001-2020. It
prints active return before and after costs, tracking error, information ratio, turnover, worst
drawdown, active share, predicted tracking error and transfer coefficient, and writes
practice_results_aum1e9.csv and portfolio_diagnostics_aum1e9.csv. Those two files are kept in the
repository. The other fund sizes are only needed for capacity and their output is not kept.

`python run_practice.py --strategy strategy.py` runs the same backtest through the course's own runner,
which is what the sealed test uses. It writes practice_results.csv but not the optimiser diagnostics.

### 8. Predicted against realised tracking error of our own holdings

```
python risk_research.py --strategy
```

Reads the files from step 7 and takes seconds. Writes risk_strategy_te.csv,
risk_strategy_te_monthly.csv and, if matplotlib is installed, risk_strategy_te.png.

### 9. Attribution, road to dollars and capacity

```
python attribution.py --tag aum1e9 --split --capacity
```

Takes a few seconds. Writes attribution_aum1e9.csv, factor_returns_aum1e9.csv,
road_to_dollars_aum1e9.csv and capacity.csv.

### 10. Every number on the slides

```
python final_output.py
python final_output.py --slow
```

Reads the saved files and prints every number on the slides, grouped by slide. It re-runs nothing and
writes nothing. --slow also rebuilds the signals on 2001-2014 (a few minutes) for the signal
correlations and the forecast sizes.


## Where each slide's numbers come from

final_output.py prints all of these. The files they are read from:

- Slides 1 and 12, Appendix C: practice_results_aum1e9.csv (step 7)
- Slides 2, 4, 5 and Appendix A: research_summary.csv and signal_log.csv (step 1)
- Slide 5, correlations between signals: final_output.py --slow
- Slide 6: signal_log.csv (step 2); forecast sizes from final_output.py --slow; forecast against
  realised return from portfolio_diagnostics_aum1e9.csv and practice_results_aum1e9.csv (step 7)
- Slide 7 and Appendix B: risk_summary.csv and risk_summary_alpha.csv (step 3)
- Slide 8: risk_strategy_te.csv and risk_strategy_te_monthly.csv (step 8)
- Slide 9: fundamental_results/summary.csv (step 4)
- Slide 10: portfolio_diagnostics_aum1e9.csv and practice_results_aum1e9.csv (step 7)
- Slide 11: portfolio_tuning_log.csv (step 5)
- Slide 13: validation_summary.csv (step 6)
- Slide 15: attribution_aum1e9.csv (step 9)
- Slide 16: road_to_dollars_aum1e9.csv (step 9)
- Slide 17: capacity.csv (steps 7 and 9)
- Slide 18: the inputs to the forecast are printed by final_output.py; the forecast itself is the
  group's judgement


## Headline numbers ($1bn)

```
                                 2001-2014     2015-2020     2001-2020
                                 (research)    (validation)
Paper long-short, composite      14.84%        2.89%
Active return before costs        4.15%       -0.51%         2.75%
Trading costs                     0.48%        0.42%         0.46%
Active return after costs         3.67%       -0.93%         2.29%
Dollars a year                    $37m         -$9m          $23m
Tracking error                    4.95%        4.92%         4.97%
Information ratio after costs     0.74        -0.19          0.46
```

From `python attribution.py --tag aum1e9 --split`. The 2001-2020 turnover (51% a year), active share
(78%), average holdings (147), worst drawdown against the benchmark (-18.9%), predicted tracking error
(4.76%) and transfer coefficient (0.25) are printed by the $1bn run in step 7.

The fund starts as a copy of the benchmark and moves away from it slowly, so average holdings are 184
in 2001-2014 and 60 in 2015-2020.


## How many things we tried

- Signals: signal_log.csv has 26 distinct (signal, variant) pairs for the research period: 24 signals
  and 2 ways of combining the chosen five. Some rows appear twice because a script was re-run. An
  earlier version of earnings_yield and of roa, from before the change logged as earnings_clean_v2, was
  also run and then left out when the log was rewritten; those rows are in the git history at commit
  85f8b03. That makes 28 research tests in all.
- Validation: one look, 6 tests (the composite and its five signals).
- Risk model: 15 PCA-only configurations, 12 with the alpha factor, 9 for the fundamental model. Every
  run is in risk_log.csv and fundamental_results/.
- Portfolio settings: 6 configurations, all on 2001-2014, in portfolio_tuning_log.csv.


## The sealed test

strategy.py defines build_portfolio(data, date, current_weights) as the brief requires. It uses only
the data it is given, needs no saved files, and takes about 2.5 seconds a month, so about 2.5 minutes
for 60 months.


## Files

Our code:

- signals.py: every signal, built point-in-time, and the IC and quintile tests (stage 1)
- validation.py: the one-time validation test (stage 1)
- alpha.py: the alpha model (stage 2)
- alpha_model_prep.py: the research behind the alpha model's weights and IC (stage 2)
- risk_model.py: the risk model the strategy uses (stage 3)
- risk_research.py: choice of K and window, and the checks of predicted against realised risk (stage 3)
- fundamental_risk.py, fundamental_research.py: the fundamental risk model we compared, not used (stage 3)
- portfolio.py: the optimiser and its settings, each explained in comments (stage 4)
- strategy.py: the sealed-test entry point (stages 4 and 5)
- run_portfolio.py: backtest runner that also saves the optimiser's diagnostics (stage 5)
- attribution.py: attribution, road to dollars and capacity (stage 6)
- final_output.py: prints every number on the slides

Supplied by the course: fp_engine.py, run_practice.py, example_strategy.py, data/ (including
data/cost_model.py) and DATA_README.md.

Logs of everything we tried: signal_log.csv, risk_log.csv, portfolio_tuning_log.csv.

Saved results: research_summary.csv, monthly_research.csv, validation_summary.csv, risk_summary*.csv,
risk_monthly*.csv, risk_scree*.csv, fundamental_results/, practice_results_aum1e9.csv,
portfolio_diagnostics_aum1e9.csv, risk_strategy_te*, attribution_aum1e9.csv,
factor_returns_aum1e9.csv, road_to_dollars_aum1e9.csv, capacity.csv.
