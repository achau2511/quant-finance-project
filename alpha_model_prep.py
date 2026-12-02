import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import fp_engine as fe
import signals
import alpha as am

SPLIT = pd.Timestamp("2007-12-31")


def research_dates(data):
    start, end = signals.PERIODS["research"]
    dates = sorted(data["benchmark"]["date"].unique())
    return [d for d in dates if pd.Timestamp(start) <= d <= pd.Timestamp(end)]


def build_scores(data, panels, dates):
    z = {}
    for d in dates:
        z[d] = am.signal_scores(panels, am.members(data, d), d)
    return z


def to_panel(by_date):
    return pd.DataFrame(by_date).T.sort_index()


def correlation_table(z, dates):
    tables = [z[d].corr() for d in dates]
    return sum(tables) / len(tables)


def composite_panel(z, dates, weights):
    return to_panel({d: am.combine(z[d], weights) for d in dates})


def ic_halves(name, panel, data, variant, log):
    res, monthly = signals.evaluate(name, panel, data, period="research", variant=variant, log=log)
    first = monthly.loc[monthly.index <= SPLIT, "ic"]
    second = monthly.loc[monthly.index > SPLIT, "ic"]
    return res, first.mean(), second.mean()


def ic_weights(z, data, dates):
    first_ic = {}
    for name in am.SIGNALS:
        panel = to_panel({d: z[d][name] for d in dates})
        _, first, _ = ic_halves(name, panel, data, "prep_single", log=False)
        first_ic[name] = max(first, 0.0)
    total = sum(first_ic.values())
    return {name: v / total for name, v in first_ic.items()}


def forecast_sizes(data, panels, dates, ic):
    rows = []
    for d in dates:
        a = am.alpha(data, d, panels, ic=ic)
        rows.append({
            "date": d,
            "median_abs": a.abs().median(),
            "p99_abs": a.abs().quantile(0.99),
            "max_abs": a.abs().max(),
            "share_over_1pct": (a.abs() > 0.01).mean(),
        })
    return pd.DataFrame(rows).set_index("date")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    data = fe.load_data(os.path.join(HERE, "data"))
    data = fe.cut_data(data, pd.Timestamp("2014-12-31"))
    panels = am.signal_panels(data)
    dates = research_dates(data)
    z = build_scores(data, panels, dates)

    print("1. Average monthly correlation between the five scores, 2001 to 2014")
    print(correlation_table(z, dates).round(2).to_string(), "\n")

    w_equal = am.WEIGHTS
    w_ic = ic_weights(z, data, dates)
    print("2. Equal weights vs IC weights (IC weights fitted on 2001 to 2007 only)")
    print("   IC weights:", {k: round(v, 3) for k, v in w_ic.items()})
    rows = []
    for label, w in [("equal", w_equal), ("ic_weighted", w_ic)]:
        res, first, second = ic_halves("alpha_" + label, composite_panel(z, dates, w), data, "prep", log=True)
        rows.append({"weights": label, "ic_2001_07": first, "ic_2008_14": second,
                     "ic_full": res["mean_ic"], "ic_t": res["ic_t"],
                     "spread_ann": res["spread_ann"], "spread_t": res["spread_t"],
                     "autocorr": res["signal_autocorr"]})
    print(pd.DataFrame(rows).set_index("weights").round(4).to_string(), "\n")

    ic_model = rows[0]["ic_full"]
    print(f"3. IC_MODEL for alpha.py (equal weights, full research period): {ic_model:.4f}\n")

    sizes = forecast_sizes(data, panels, dates, ic_model)
    print("4. Forecast sizes, alpha = IC x 12-month monthly vol x score, monthly units")
    print(f"   median |alpha|:              {sizes['median_abs'].mean():.4%} a month")
    print(f"   99th percentile |alpha|:     {sizes['p99_abs'].mean():.4%} a month")
    print(f"   largest |alpha| in any month: {sizes['max_abs'].max():.4%} a month")
    print(f"   share of forecasts over 1% a month: {sizes['share_over_1pct'].mean():.2%}")