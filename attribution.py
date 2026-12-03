"""
attribution.py - step 6 of the project: where the active return comes from, and what is left in dollars.

    python attribution.py                      # attribution + road to dollars for the $1bn run
    python attribution.py --capacity           # also the capacity table from the --aum runs
    python attribution.py --tag aum1e9         # which run_portfolio.py output to read
    python attribution.py --split              # ALSO split research (2001-14) / validation (2015-20).
                                               # Only for the FINAL, frozen strategy: never tune after it.

Needs the output of run_portfolio.py, e.g.
    python run_portfolio.py --aum 1e9 --tag aum1e9
    (and for --capacity: the same with --aum 3e9, 10e9, 30e9, 100e9 and matching tags)

1. ATTRIBUTION (returns-based). Each month's active return BEFORE costs is regressed on factor returns:
       active_t = a + b_mkt*MKT_t + b_smb*SMB_t + b_hml*HML_t + b_mom*MOM_t + sum_s c_s*SECTOR_s,t + e_t
   - MKT   = benchmark return - risk-free (a beta away from 1 shows up here)
   - SMB   = small minus big: cap-weighted bottom 30% minus top 30% of members by market cap
   - HML   = value: cap-weighted top 30% minus bottom 30% by book-to-market (point-in-time, signals.py)
   - MOM   = momentum: cap-weighted top 30% minus bottom 30% by 12-1 momentum (signals.py)
   - SECTOR_s = cap-weighted return of sector s minus the benchmark return
   All sorts use benchmark members and data known at the rebalance date t; returns are for month t+1
   (delisting returns included), so factors line up exactly with the backtest's months.
   Factor contribution = coefficient x average factor return (annualised). Unexplained = intercept.
   Costs are not a factor: they are reported separately on the road to dollars.

2. ROAD TO DOLLARS: paper long-short return of the alpha composite -> in validation -> after portfolio
   limits (backtest active return before costs) -> after costs -> dollars a year on $1bn.

3. CAPACITY: dollars a year = AUM x active return after costs, for each fund size run.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fp_engine as fe
import signals

BUCKET = 0.3


# ------------------------------------------------------------------------------------------
# Factor returns
# ------------------------------------------------------------------------------------------

def _cap_weighted(r, cap):
    ok = r.notna() & cap.notna()
    return float((r[ok] * cap[ok]).sum() / cap[ok].sum()) if ok.any() else np.nan


def _long_short(score, r, cap):
    """Cap-weighted top 30% minus bottom 30% by score (higher score = long)."""
    s = score.dropna()
    s = s[r.reindex(s.index).notna()]
    if len(s) < 50:
        return np.nan
    hi = s.index[s >= s.quantile(1 - BUCKET)]
    lo = s.index[s <= s.quantile(BUCKET)]
    return _cap_weighted(r.reindex(hi), cap.reindex(hi)) - _cap_weighted(r.reindex(lo), cap.reindex(lo))


def factor_returns(data, rebalance_dates):
    """One row per rebalance date t: factor returns earned over month t+1."""
    R = signals.returns_panel(data)
    cap = signals.market_cap_panel(data)
    bm = signals.book_to_market(data)
    mom = signals.momentum_12_1(data)
    bench = data["benchmark"]
    bret = data["benchmark_returns"].set_index("date")["bench_ret"]
    rf = data["risk_free"].set_index("date")["rf"]
    sector = data["sectors"].set_index("company_id")["sector"]
    months = list(R.index)
    nxt = {months[i]: months[i + 1] for i in range(len(months) - 1)}

    rows = []
    for t in rebalance_dates:
        t1 = nxt[t]
        bw = bench.loc[bench["date"] == t].set_index("company_id")["weight"]
        names = bw.index
        r = R.loc[t1].reindex(names)
        c = cap.loc[t].reindex(names)
        row = {"rebalance_date": t, "month": t1,
               "MKT": bret.loc[t1] - rf.loc[t1],
               "SMB": _long_short(-c, r, c),
               "HML": _long_short(bm.loc[t].reindex(names), r, c),
               "MOM": _long_short(mom.loc[t].reindex(names), r, c)}
        sec = sector.reindex(names)
        for s, idx in sec.groupby(sec).groups.items():
            row["SEC_" + s] = _cap_weighted(r.reindex(idx), bw.reindex(idx)) - bret.loc[t1]
        rows.append(row)
    return pd.DataFrame(rows).set_index("month")


# ------------------------------------------------------------------------------------------
# Attribution
# ------------------------------------------------------------------------------------------

def attribute(active, F):
    """OLS of monthly active returns on factor returns. Returns (table, summary)."""
    X = F.reindex(active.index).fillna(0.0)
    Z = np.column_stack([np.ones(len(X)), X.values])
    y = active.values
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    resid = y - Z @ coef
    T, k = Z.shape
    s2 = resid @ resid / (T - k)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(Z.T @ Z)))

    names = ["unexplained (alpha)"] + list(X.columns)
    contrib = np.r_[coef[0], coef[1:] * X.mean().values] * 12
    table = pd.DataFrame({"coefficient": coef, "t_stat": coef / se, "contribution_pa": contrib}, index=names)

    explained_var = np.var(Z[:, 1:] @ coef[1:])
    summary = {
        "active_pa": 12 * y.mean(),
        "explained_pa": contrib[1:].sum(),
        "unexplained_pa": contrib[0],
        "unexplained_t": coef[0] / se[0],
        "r_squared": 1 - resid.var() / y.var(),
        "te_pa": np.sqrt(12) * y.std(ddof=1),
        "te_explained_pa": np.sqrt(12 * explained_var),
        "te_residual_pa": np.sqrt(12) * resid.std(ddof=1),
        "months": T,
    }
    return table, summary


def grouped(table):
    """Collapse the 11 sector rows into one, for the slide."""
    sec = table.index.str.startswith("SEC_")
    out = table.loc[~sec, ["contribution_pa", "t_stat"]].copy()
    out.loc["sectors (11, combined)"] = [table.loc[sec, "contribution_pa"].sum(), np.nan]
    return out


# ------------------------------------------------------------------------------------------
# Road to dollars and capacity
# ------------------------------------------------------------------------------------------

def composite_paper_returns():
    """Latest logged quintile spread of the equal-weight alpha composite (alpha_model_prep.py),
    for the research period and, once it has been run, the validation period."""
    log = pd.read_csv(os.path.join(HERE, "signal_log.csv"))
    rows = log[log["signal"] == "alpha_equal"]
    out = {}
    for period in ["research", "validation"]:
        r = rows[rows["period"] == period]
        out[period] = r.iloc[-1] if len(r) else None
    return out


def capacity_table():
    rows = []
    for f in glob.glob(os.path.join(HERE, "practice_results_aum*.csv")):
        aum = float(re.search(r"aum([0-9.e+]+)\.csv$", f).group(1))
        m = pd.read_csv(f)
        net = 12 * m["active_net"].mean()
        rows.append({"aum_bn": aum / 1e9, "active_gross_pa": 12 * m["active_gross"].mean(),
                     "cost_pa": 12 * m["cost"].mean(), "active_net_pa": net,
                     "te_pa": np.sqrt(12) * m["active_net"].std(ddof=1),
                     "turnover_pa": 12 * m["turnover"].mean(), "avg_holdings": m["n_holdings"].mean(),
                     "dollars_m_pa": net * aum / 1e6})
    return pd.DataFrame(rows).sort_values("aum_bn").set_index("aum_bn") if rows else None


# ------------------------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="aum1e9", help="which practice_results_<tag>.csv to attribute")
    p.add_argument("--capacity", action="store_true")
    p.add_argument("--split", action="store_true",
                   help="also attribute 2001-2014 and 2015-2020 separately (final strategy only)")
    a = p.parse_args()
    pd.set_option("display.width", 200)

    res = pd.read_csv(os.path.join(HERE, f"practice_results_{a.tag}.csv"),
                      parse_dates=["rebalance_date", "month"]).set_index("month")
    data = fe.load_data(os.path.join(HERE, "data"))
    F = factor_returns(data, list(res["rebalance_date"]))
    F.to_csv(os.path.join(HERE, f"factor_returns_{a.tag}.csv"))

    # ---- 1. attribution, full period and research/validation split
    print(f"\n1. ATTRIBUTION of active return before costs ({a.tag})")
    out = []
    periods = [("2001-2020", "2001", "2020")]
    if a.split:
        periods += [("2001-2014 research", "2001", "2014"), ("2015-2020 validation", "2015", "2020")]
    for label, lo, hi in periods:
        act = res.loc[lo:hi, "active_gross"]
        table, s = attribute(act, F.drop(columns="rebalance_date").loc[lo:hi])
        print(f"\n  {label}: active {100*s['active_pa']:.2f}%/yr = explained {100*s['explained_pa']:.2f}% "
              f"+ unexplained {100*s['unexplained_pa']:.2f}% (t = {s['unexplained_t']:.2f}); "
              f"R^2 {s['r_squared']:.2f}; TE {100*s['te_pa']:.2f}% of which factor {100*s['te_explained_pa']:.2f}%, "
              f"residual {100*s['te_residual_pa']:.2f}%")
        g = grouped(table)
        g["contribution_pa"] = (100 * g["contribution_pa"]).round(2)
        print(g.rename(columns={"contribution_pa": "contribution_%pa"}).round(2).to_string())
        table.insert(0, "period", label)
        out.append(table)
    pd.concat(out).to_csv(os.path.join(HERE, f"attribution_{a.tag}.csv"))

    # ---- 2. road to dollars
    paper = composite_paper_returns()
    aum = float(re.search(r"aum([0-9.e+]+)$", a.tag).group(1)) if a.tag.startswith("aum") else 1e9
    # one column per period, every step measured on that period's months only
    cols = {"2001-2020": ("2001", "2020", None)}
    if a.split:
        cols = {"2001-2014 research": ("2001", "2014", "research"),
                "2015-2020 validation": ("2015", "2020", "validation"), **cols}
    road = {}
    for label, (lo, hi, paper_period) in cols.items():
        s = res.loc[lo:hi]
        gross = 12 * s["active_gross"].mean()
        net = 12 * s["active_net"].mean()
        te = np.sqrt(12) * s["active_net"].std(ddof=1)
        pp = paper.get(paper_period) if paper_period else None
        road[label] = {
            "paper long-short, composite (%/yr)": 100 * pp["spread_ann"] if pp is not None else np.nan,
            "after portfolio limits, before costs (%/yr)": 100 * gross,
            "trading costs (%/yr)": 100 * (gross - net),
            "after costs (%/yr)": 100 * net,
            "dollars a year ($m)": net * aum / 1e6,
            "tracking error (%/yr)": 100 * te,
            "information ratio, after costs": net / te,
        }
    road = pd.DataFrame(road)
    print(f"\n2. ROAD TO DOLLARS (${aum/1e9:g}bn); every column uses only its own period's months")
    print(road.round(2).to_string())
    if not a.split:
        print("  (paper long-short is logged per period only: run with --split for research vs validation)")
    road.to_csv(os.path.join(HERE, f"road_to_dollars_{a.tag}.csv"))

    # ---- 3. capacity
    if a.capacity:
        cap = capacity_table()
        if cap is None:
            print("\n3. CAPACITY: no practice_results_aum*.csv files found")
        else:
            print("\n3. CAPACITY (2001-2020)")
            show = cap.copy()
            for col in ["active_gross_pa", "cost_pa", "active_net_pa", "te_pa", "turnover_pa"]:
                show[col] = (100 * show[col]).round(2)
            print(show.round(1).to_string())
            print(f"  Most dollars at ${cap['dollars_m_pa'].idxmax():g}bn of the sizes run")
            cap.to_csv(os.path.join(HERE, "capacity.csv"))
