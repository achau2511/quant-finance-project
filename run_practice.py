"""
run_practice.py - run your strategy through the released years, exactly as the sealed test will.

Usage (from the project folder):
    python run_practice.py --strategy strategy.py
    python run_practice.py --strategy strategy.py --start 2010-12-31 --end 2020-11-30 --aum 1e9

--start and --end are REBALANCE dates (month-ends). Returns are earned over the month after each
rebalance, so the defaults (2000-12-31 to 2020-11-30) produce returns for Jan 2001 to Dec 2020.
Writes practice_results.csv (one row per month) next to your strategy file.
"""
import argparse, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fp_engine as fe

p = argparse.ArgumentParser()
p.add_argument("--strategy", required=True)
p.add_argument("--data", default=os.path.join(HERE, "data"))
p.add_argument("--start", default="2000-12-31")
p.add_argument("--end", default="2020-11-30")
p.add_argument("--aum", type=float, default=1e9)
a = p.parse_args()

strategy_path = os.path.abspath(a.strategy)
data = fe.load_data(a.data)
cm = fe.load_cost_model(a.data)
os.chdir(os.path.dirname(strategy_path))
build = fe.load_strategy(strategy_path)
print(f"Running {os.path.basename(strategy_path)} from {a.start} to {a.end} on ${a.aum/1e9:g}bn ...")
monthly, summary = fe.run_backtest(build, data, cm, a.start, a.end, aum=a.aum)
fe.print_summary(summary, a.aum)
out = os.path.join(os.path.dirname(strategy_path), "practice_results.csv")
monthly.to_csv(out, index=False)
print(f"\n  Monthly results written to {out}")
if summary["months"] and summary["run_seconds"] / summary["months"] * 60 > 600:
    print("  WARNING: at this speed 60 months would take more than 10 minutes, the sealed-test limit.")
