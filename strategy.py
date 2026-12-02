"""
strategy.py - the file the sealed test runs.

    build_portfolio(data, date, current_weights) -> Series of weights (benchmark members only)

Each month:
  1. alpha model (alpha.py):       expected active return per member, alpha = IC x vol x score (MONTHLY)
  2. risk model (risk_model.py):   PCA factor model, K = 5, 120-month window, plus the alpha factor
                                   built from the SAME alpha vector (see RISK_MODEL.md, section 3)
  3. optimiser (portfolio.py):     long-only, fully invested, ~5% predicted TE, limits and costs

alpha.py and risk_model.py work in monthly units; portfolio.py works in annual units, so both are
multiplied by 12 here.

Diagnostics for every month (predicted TE, transfer coefficient, active share, ...) are kept in
DIAGNOSTICS; run_portfolio.py saves them to portfolio_diagnostics.csv.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import alpha
import portfolio
import risk_model

DIAGNOSTICS = []


def build_portfolio(data, date, current_weights):
    bench = data["benchmark"]
    bench_w = bench.loc[bench["date"] == date].set_index("company_id")["weight"]
    members = bench_w.index

    a_month = alpha.alpha(data, date).reindex(members).fillna(0.0)    # monthly expected active return
    rm = risk_model.build(data, date, alpha_score=a_month)             # monthly B, F, D
    risk = portfolio.FactorRisk(rm.B, rm.F * 12, rm.D * 12)            # annual units for the optimiser

    sectors = data["sectors"].set_index("company_id")["sector"]
    cost_info = portfolio.cost_inputs(data, date, members)

    w, info = portfolio.optimize(12 * a_month, risk, bench_w, current_weights, sectors, cost_info, date.year)

    info["date"] = date
    DIAGNOSTICS.append(info)
    return w
