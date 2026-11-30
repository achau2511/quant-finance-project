"""
fp_engine.py - backtest engine for the CS 4973 final project.

The SAME engine runs your strategy in the practice runner (run_practice.py, on the released
years) and in the instructor's sealed test (2021-2025). If your strategy runs cleanly here,
it will run the same way in the sealed test.

How a backtest works, month by month:
  1. At each month-end t, the engine cuts every data file off at t (see cut_data) and calls
         build_portfolio(data, t, current_weights)
     current_weights are the weights you hold going into t, after a month of price drift.
     They can add up to slightly less than 1 after a delisting; the rest is cash.
  2. Your returned weights are checked: non-negative, adding up to 1 (within 1e-6), and only
     companies that are benchmark members at t.
  3. Trading costs are charged on every change in weight, using cost_model.one_way_cost_bp
     on a fund of AUM dollars (default $1bn), with each company's ADV and market cap at t and
     its daily volatility estimated from the trailing 12 monthly returns up to t.
  4. The portfolio earns each holding's return over month t+1 (delisting returns included);
     the fund's return is compared with the benchmark's.
  5. Weights drift with returns; a company that delists turns into cash at its final price.
The fund starts as a copy of the benchmark at the first rebalance date, so the first month
is not charged for buying the whole portfolio from cash.
"""
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))

FILES = {
    "returns": ("returns.csv", "date"),
    "market_cap": ("market_cap.csv", "date"),
    "benchmark": ("benchmark.csv", "date"),
    "benchmark_returns": ("benchmark_returns.csv", "date"),
    "sectors": ("sectors.csv", "ipo_date"),
    "fundamentals": ("fundamentals.csv", "report_date"),
    "estimates": ("estimates.csv", "date"),
    "alt_data": ("alt_data.csv", "date"),
    "liquidity": ("liquidity.csv", "date"),
    "risk_free": ("risk_free.csv", "date"),
}
DATE_COLS = {"returns": ["date"], "market_cap": ["date"], "benchmark": ["date"], "benchmark_returns": ["date"],
             "sectors": ["ipo_date"], "fundamentals": ["fiscal_period_end", "report_date"], "estimates": ["date"],
             "alt_data": ["date"], "liquidity": ["date"], "risk_free": ["date"]}


def load_data(folder, extra_folder=None):
    """Load every CSV in `folder` into a dict of DataFrames. If `extra_folder` is given (the
    instructor's sealed rows), its rows are appended to each table."""
    data = {}
    for key, (fname, _) in FILES.items():
        df = pd.read_csv(os.path.join(folder, fname), parse_dates=DATE_COLS[key])
        if extra_folder is not None:
            p = os.path.join(extra_folder, fname)
            if os.path.exists(p):
                df = pd.concat([df, pd.read_csv(p, parse_dates=DATE_COLS[key])], ignore_index=True)
        data[key] = df
    return data


def cut_data(data, t):
    """Everything that was known at month-end t: rows dated on or before t; fundamentals whose
    report_date is on or before t; companies whose ipo_date is on or before t."""
    out = {}
    for key, (_, col) in FILES.items():
        df = data[key]
        out[key] = df.loc[df[col] <= t].copy()
    return out


def load_cost_model(folder):
    spec = importlib.util.spec_from_file_location("cost_model", os.path.join(folder, "cost_model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_strategy(path):
    spec = importlib.util.spec_from_file_location("strategy", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_portfolio"):
        raise AttributeError("strategy file has no build_portfolio function")
    return mod.build_portfolio


def daily_vol_panel(returns):
    """Daily volatility estimate used for costs: std of the trailing 12 monthly returns (at
    least 6) / sqrt(21). Companies without enough history get that month's median."""
    R = returns.pivot(index="date", columns="company_id", values="ret").sort_index()
    v = R.rolling(12, min_periods=6).std() / np.sqrt(21)
    med = v.median(axis=1)
    return v.apply(lambda col: col.fillna(med))


class StrategyError(Exception):
    pass


def _check_weights(w, members, t):
    if not isinstance(w, pd.Series):
        raise StrategyError(f"{t.date()}: build_portfolio must return a pandas Series, got {type(w).__name__}")
    if w.isna().any():
        raise StrategyError(f"{t.date()}: weights contain NaN")
    if (w < -1e-9).any():
        raise StrategyError(f"{t.date()}: negative weights, e.g. {w[w < -1e-9].head(3).to_dict()}")
    s = float(w.sum())
    if abs(s - 1.0) > 1e-6:
        raise StrategyError(f"{t.date()}: weights add up to {s:.8f}, not 1")
    bad = w.index[(w.abs() > 1e-12) & ~w.index.isin(members)]
    if len(bad):
        raise StrategyError(f"{t.date()}: {len(bad)} companies are not benchmark members, e.g. {list(bad[:3])}")
    return w.clip(lower=0.0)


def run_backtest(build_portfolio, data, cost_model, first_rebalance, last_rebalance, aum=1e9,
                 time_limit_s=None, verbose=True):
    """Run the monthly backtest. Rebalances at every month-end from first_rebalance to
    last_rebalance; returns are earned over the following month. Returns (monthly DataFrame,
    summary dict)."""
    first_rebalance, last_rebalance = pd.Timestamp(first_rebalance), pd.Timestamp(last_rebalance)
    ret = data["returns"]
    R = ret.pivot(index="date", columns="company_id", values="ret").sort_index()
    D = ret.loc[ret["delist_flag"] == 1].set_index(["date", "company_id"]).index
    cap = data["market_cap"].pivot(index="date", columns="company_id", values="market_cap").sort_index()
    adv = data["liquidity"].pivot(index="date", columns="company_id", values="adv_usd_m").sort_index()
    vol = daily_vol_panel(ret)
    bench = data["benchmark"]
    bw = {d: g.set_index("company_id")["weight"] for d, g in bench.groupby("date")}
    bret = data["benchmark_returns"].set_index("date")["bench_ret"]
    rf = data["risk_free"].set_index("date")["rf"]
    dates = sorted(d for d in bw if first_rebalance <= d <= last_rebalance)
    all_months = list(R.index)
    nxt = {all_months[i]: all_months[i + 1] for i in range(len(all_months) - 1)}

    w_drift = bw[dates[0]].copy()          # start as a copy of the benchmark
    cash = 0.0
    rows, t0 = [], time.time()
    for k, t in enumerate(dates):
        if t not in nxt:
            break
        t1 = nxt[t]
        members = bw[t].index
        try:
            w_new = build_portfolio(cut_data(data, t), t, w_drift.copy())
        except StrategyError:
            raise
        except Exception as exc:
            raise StrategyError(f"{t.date()}: build_portfolio raised {type(exc).__name__}: {exc}") from exc
        w_new = _check_weights(w_new, members, t)
        w_new = w_new[w_new > 1e-12]

        # trading costs on every change in weight (cash moves are free)
        idx = w_new.index.union(w_drift.index)
        dw = w_new.reindex(idx, fill_value=0.0) - w_drift.reindex(idx, fill_value=0.0)
        dw = dw[dw.abs() > 1e-12]
        cost = 0.0
        if len(dw):
            a = adv.loc[t].reindex(dw.index); m = cap.loc[t].reindex(dw.index); v = vol.loc[t].reindex(dw.index)
            a = a.fillna(a.median()); m = m.fillna(m.median()); v = v.fillna(vol.loc[t].median())
            tr = dw.abs().values * aum
            bp = cost_model.one_way_cost_bp(tr, a.values, v.values, m.values, t.year)
            cost = float((tr * bp / 1e4).sum() / aum)
        turnover = 0.5 * (float(dw.abs().sum()) + cash)
        active_share = 0.5 * float((w_new.reindex(members.union(w_new.index), fill_value=0.0)
                                    - bw[t].reindex(members.union(w_new.index), fill_value=0.0)).abs().sum())

        # earn month t+1
        r = R.loc[t1].reindex(w_new.index)
        if r.isna().any():
            raise StrategyError(f"{t1.date()}: no return for held companies {list(r.index[r.isna()][:3])}")
        gross = float((w_new * r).sum())
        net = gross - cost
        b = float(bret.loc[t1])
        rows.append({"rebalance_date": t, "month": t1, "fund_gross": gross, "fund_net": net, "benchmark": b,
                     "active_gross": gross - b, "active_net": net - b, "cost": cost, "turnover": turnover,
                     "active_share": active_share, "n_holdings": int(len(w_new)), "rf": float(rf.get(t1, np.nan))})

        # drift; delisted companies become cash
        val = w_new * (1 + r)
        dl = [c for c in val.index if (t1, c) in D]
        cash_val = float(val[dl].sum()) if dl else 0.0
        val = val.drop(dl)
        total = float(val.sum()) + cash_val
        w_drift = val / total
        cash = cash_val / total
        if verbose and (k % 12 == 0):
            print(f"  {t.date()}  holdings {len(w_new):4d}  active net this month {100*(net-b):+.2f}%", flush=True)
        if time_limit_s and time.time() - t0 > time_limit_s:
            raise StrategyError(f"time limit of {time_limit_s:.0f} s exceeded at {t.date()}")

    m = pd.DataFrame(rows)
    return m, summarise(m, time.time() - t0)


def summarise(m, seconds):
    def ann(x): return 12 * x.mean()
    def te(x): return np.sqrt(12) * x.std(ddof=1)
    cum = (1 + m["active_net"]).cumprod()
    return {
        "months": int(len(m)),
        "first_month": str(m["month"].iloc[0].date()), "last_month": str(m["month"].iloc[-1].date()),
        "active_return_gross_pa": ann(m["active_gross"]), "active_return_net_pa": ann(m["active_net"]),
        "tracking_error_pa": te(m["active_net"]),
        "information_ratio_net": ann(m["active_net"]) / te(m["active_net"]) if te(m["active_net"]) > 0 else float("nan"),
        "cost_pa": ann(m["cost"]), "turnover_one_way_pa": 12 * m["turnover"].mean(),
        "avg_active_share": m["active_share"].mean(), "avg_holdings": m["n_holdings"].mean(),
        "worst_active_drawdown": float((cum / cum.cummax() - 1).min()),
        "run_seconds": seconds,
    }


def print_summary(s, aum=1e9):
    print(f"\n  Months: {s['months']} ({s['first_month']} to {s['last_month']})")
    print(f"  Active return before costs: {100*s['active_return_gross_pa']:6.2f}% a year")
    print(f"  Trading costs:              {100*s['cost_pa']:6.2f}% a year")
    print(f"  Active return after costs:  {100*s['active_return_net_pa']:6.2f}% a year  (about ${s['active_return_net_pa']*aum/1e6:,.0f}m a year on ${aum/1e9:,.0f}bn)")
    print(f"  Tracking error:             {100*s['tracking_error_pa']:6.2f}% a year")
    print(f"  Information ratio (net):    {s['information_ratio_net']:6.2f}")
    print(f"  Turnover (one-way):         {100*s['turnover_one_way_pa']:6.0f}% a year")
    print(f"  Average active share:       {100*s['avg_active_share']:6.1f}%   average holdings {s['avg_holdings']:.0f}")
    print(f"  Worst drawdown vs benchmark:{100*s['worst_active_drawdown']:6.2f}%")
    print(f"  Run time: {s['run_seconds']:.0f} s")
