"""
example_strategy.py - a deliberately simple example that shows the required interface.
It is NOT a good strategy: it tilts the benchmark towards stocks with strong 12-1 momentum,
with no risk model and no cost control. Use it to check that the runners work.

Your strategy.py must define build_portfolio(data, date, current_weights) and return a pandas
Series of weights indexed by company_id: non-negative, adding up to 1, benchmark members only.
If your strategy needs its own files (saved parameters, a fitted model), open them with paths
relative to this file:  os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.json")
"""
import numpy as np
import pandas as pd


def build_portfolio(data, date, current_weights):
    bench = data["benchmark"]
    w_b = bench.loc[bench["date"] == date].set_index("company_id")["weight"]

    r = data["returns"]
    r = r.loc[r["date"] > date - pd.DateOffset(months=13)]
    R = r.pivot(index="date", columns="company_id", values="ret").sort_index()
    mom = (1 + R.iloc[-13:-1]).prod() - 1          # months t-12 to t-1 ... skipping the latest month
    mom = mom.reindex(w_b.index)
    z = (mom - mom.mean()) / mom.std()
    z = z.fillna(0).clip(-3, 3)

    w = w_b * (1 + 0.5 * z)
    w = w.clip(lower=0)
    return w / w.sum()
