"""
run_portfolio.py - run strategy.py through the backtest engine (same as run_practice.py) and
also save the optimiser's monthly diagnostics, for the portfolio-construction slides.

    python run_portfolio.py                                    # 2001-2020 on $1bn
    python run_portfolio.py --start 2010-12-31 --end 2012-11-30   # quick test

Writes practice_results.csv (the engine's monthly results) and portfolio_diagnostics.csv
(predicted TE, transfer coefficient, active share, turnover, ... per month), and prints
predicted vs realised tracking error.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fp_engine as fe

p = argparse.ArgumentParser()
p.add_argument("--strategy", default=os.path.join(HERE, "strategy.py"))
p.add_argument("--start", default="2000-12-31")
p.add_argument("--end", default="2020-11-30")
p.add_argument("--aum", type=float, default=1e9)
p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
               help="override portfolio.SETTINGS, e.g. --set max_active=0.02 cost_aversion=0.5")
p.add_argument("--tag", default="", help="suffix for the output files, e.g. --tag ca05")
a = p.parse_args()

spec = importlib.util.spec_from_file_location("strategy", os.path.abspath(a.strategy))
strat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strat)

import portfolio
portfolio.SETTINGS["aum"] = a.aum          # liquidity limits and cost penalties follow the fund size
for kv in a.set:
    k, v = kv.split("=")
    if k not in portfolio.SETTINGS:
        raise SystemExit(f"unknown setting {k}; choose from {list(portfolio.SETTINGS)}")
    portfolio.SETTINGS[k] = None if v.lower() == "none" else float(v)
print("Settings:", portfolio.SETTINGS)

data = fe.load_data(os.path.join(HERE, "data"))
cm = fe.load_cost_model(os.path.join(HERE, "data"))
print(f"Running {os.path.basename(a.strategy)} from {a.start} to {a.end} on ${a.aum/1e9:g}bn ...")
monthly, summary = fe.run_backtest(strat.build_portfolio, data, cm, a.start, a.end, aum=a.aum)
fe.print_summary(summary, a.aum)

diag = pd.DataFrame(strat.DIAGNOSTICS).set_index("date")
sfx = f"_{a.tag}" if a.tag else ""
monthly.to_csv(os.path.join(HERE, f"practice_results{sfx}.csv"), index=False)
diag.to_csv(os.path.join(HERE, f"portfolio_diagnostics{sfx}.csv"))

print("\n  Portfolio construction (averages over the months run):")
print(f"  Predicted tracking error:   {100*diag['predicted_te'].mean():6.2f}% a year")
print(f"  Realised tracking error:    {100*summary['tracking_error_pa']:6.2f}% a year")
print(f"  Transfer coefficient:       {diag['transfer_coefficient'].mean():6.2f}")
print(f"  Expected alpha (pre-cost):  {100*diag['expected_alpha'].mean():6.2f}% a year")
print(f"  Active share:               {100*diag['active_share'].mean():6.1f}%")
print(f"  Months TE target reached:   {100*diag['te_target_reached'].mean():6.0f}%")
print(f"  Solver passes per month:    {diag['solver_passes'].mean():6.1f}")
print(f"\n  Written: practice_results{sfx}.csv, portfolio_diagnostics{sfx}.csv")
