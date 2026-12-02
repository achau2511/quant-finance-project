"""
signals.py - step 1 of the project: build the signals and test which ones predict returns.

Put this file next to fp_engine.py and the data/ folder, then run:

    python signals.py            # build all 24 signals and test them on the research period
    python signals.py --check    # also check sampled dates for look-ahead

What it does:
  1. Builds 24 signals. Each is a "panel": rows = month-ends, columns = companies,
     higher value = we expect higher returns. Row t uses only information known at month-end t.
  2. Tests each one on the RESEARCH period: monthly IC, top-minus-bottom quintile return, t-stats.
  3. Saves a results table (research_summary.csv) and adds every test to signal_log.csv.

Later, the alpha model and strategy.py import the signal functions from this file:
    import signals
    panel = signals.earnings_yield(data)      # data = what build_portfolio receives
    today = panel.iloc[-1]                     # this month's value for each company
"""
import os
import sys
import datetime
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(HERE, "signal_log.csv")


# =====================================================================================
# PART 1: THE SIGNALS
# =====================================================================================

STALE_MONTHS = 6     # a fundamental figure is used for at most 6 months after it is published


# ---------- helpers ----------

def month_ends(data):
    return pd.DatetimeIndex(sorted(data["returns"]["date"].unique()))


def market_cap_panel(data):
    return data["market_cap"].pivot(index="date", columns="company_id", values="market_cap").sort_index()


def returns_panel(data):
    return data["returns"].pivot(index="date", columns="company_id", values="ret").sort_index()


def size_vs_past(f, col):
    size = f[col].abs()
    past_median = size.groupby(f["company_id"]).transform(
        lambda x: x.shift(1).rolling(4, min_periods=2).median())
    return size / past_median


def clean_fundamentals(f):
    f = f.sort_values(["company_id", "fiscal_period_end"]).copy()

    for col in ["sales", "total_assets"]:
        f.loc[f[col] < 0, col] = np.nan

    for col in ["book_equity", "sales", "total_assets"]:
        ratio = size_vs_past(f, col)
        bad = (ratio > 20) | (ratio < 1 / 20)
        f.loc[bad, col] = np.nan

    for col in ["earnings", "operating_cash_flow"]:
        ratio = size_vs_past(f, col)
        f.loc[ratio > 300, col] = np.nan
    return f


def fundamentals_panels(data):
    """Turn quarterly fundamentals into monthly panels, available from the month-end of report_date.
    Returns a dict of panels: ttm_earnings, ttm_sales, book_equity, total_assets, asset_growth."""
    f = clean_fundamentals(data["fundamentals"])
    g = f.groupby("company_id")

    # Trailing twelve months = latest 4 quarters added up (all 4 must be there)
    f["ttm_earnings"] = g["earnings"].transform(lambda x: x.rolling(4, min_periods=4).sum())
    f["ttm_sales"] = g["sales"].transform(lambda x: x.rolling(4, min_periods=4).sum())
    f["ttm_cash_flow"] = g["operating_cash_flow"].transform(lambda x: x.rolling(4, min_periods=4).sum())
    # Asset growth over the last year (4 quarters back)
    f["asset_growth"] = f["total_assets"] / g["total_assets"].shift(4) - 1

    # A quarter becomes usable at the month-end on or after its report_date
    f["known_at"] = f["report_date"] + pd.offsets.MonthEnd(0)
    f = f.sort_values(["company_id", "known_at", "fiscal_period_end"])
    f = f.drop_duplicates(["company_id", "known_at"], keep="last")

    months = month_ends(data)
    panels = {}
    for col in ["ttm_earnings", "ttm_sales", "ttm_cash_flow", "book_equity", "total_assets", "asset_growth"]:
        p = f.pivot(index="known_at", columns="company_id", values=col)
        p = p.reindex(p.index.union(months)).sort_index()
        p = p.ffill(limit=STALE_MONTHS)
        panels[col] = p.reindex(months)
    return panels


# ---------- the twenty-four signals ----------
# Value

def earnings_yield(data, fp=None):
    """E/P: trailing 12-month earnings / market cap. Cheap stocks tend to be underpriced."""
    fp = fp or fundamentals_panels(data)
    mcap = market_cap_panel(data).reindex(month_ends(data))
    return fp["ttm_earnings"] / mcap


def book_to_market(data, fp=None):
    """B/M: latest book equity / market cap. Negative book is set to missing."""
    fp = fp or fundamentals_panels(data)
    mcap = market_cap_panel(data).reindex(month_ends(data))
    be = fp["book_equity"].where(fp["book_equity"] > 0)
    return be / mcap


def sales_to_price(data, fp=None):
    """S/P: trailing 12-month sales / market cap. Value measure that works even when earnings are negative."""
    fp = fp or fundamentals_panels(data)
    mcap = market_cap_panel(data).reindex(month_ends(data))
    return fp["ttm_sales"] / mcap


# Quality

def roa(data, fp=None):
    """Return on assets: trailing 12-month earnings / total assets. Profitable firms get too little credit."""
    fp = fp or fundamentals_panels(data)
    ta = fp["total_assets"].where(fp["total_assets"] > 0)
    return fp["ttm_earnings"] / ta


def investment(data, fp=None):
    """Low asset growth. Firms that grow assets fast (big spending, acquisitions) tend to underperform.
    Sign flipped so that higher = better."""
    fp = fp or fundamentals_panels(data)
    return -fp["asset_growth"]


# Momentum

def momentum_12_1(data):
    """Return over months t-11 to t-1, skipping the latest month (t), which tends to reverse.
    Investors react slowly to news, so winners keep winning for a while."""
    R = returns_panel(data)
    log_r = np.log1p(R)
    mom = log_r.shift(1).rolling(11, min_periods=11).sum()
    return np.expm1(mom)


# Low risk

def low_volatility(data):
    """Minus the standard deviation of the last 36 monthly returns (at least 12).
    Investors overpay for exciting, risky stocks, so calm stocks earn more per unit of risk."""
    R = returns_panel(data)
    return -R.rolling(36, min_periods=12).std()


# New information

def analyst_revisions(data):
    """3-month change in the consensus 12-month earnings forecast, divided by market cap.
    Analysts update slowly, so upward revisions tend to keep coming and prices follow."""
    e = data["estimates"].copy()
    e.loc[e["n_analysts"] == 0, "earnings_forecast_12m"] = np.nan
    F = e.pivot(index="date", columns="company_id", values="earnings_forecast_12m").sort_index()
    mcap = market_cap_panel(data).reindex(F.index)
    return (F - F.shift(3)) / mcap


def web_traffic(data):
    """3-month growth in the web-traffic index (log change). More visits can mean sales growth
    before it shows up in published accounts. Only exists from 2012, for some companies."""
    a = data["alt_data"]
    W = a.pivot(index="date", columns="company_id", values="web_traffic_index").sort_index()
    W = W.reindex(month_ends(data))
    return np.log(W / W.shift(3))


def cash_flow_yield(data, fp=None):
    """Trailing reported operating cash flow / market cap. Cash-generating cheap firms may outperform."""
    fp = fp or fundamentals_panels(data)
    cap = market_cap_panel(data).reindex(month_ends(data))
    return fp["ttm_cash_flow"] / cap.where(cap > 0)


def forward_earnings_yield(data):
    """Current consensus forecast / market cap. Expected profits may be underpriced."""
    e = data["estimates"].copy()
    e.loc[e["n_analysts"] == 0, "earnings_forecast_12m"] = np.nan
    forecast = e.pivot(index="date", columns="company_id", values="earnings_forecast_12m").sort_index().reindex(month_ends(data))
    cap = market_cap_panel(data).reindex(forecast.index)
    return forecast / cap.where(cap > 0)


def reversal_1m(data):
    """Negative latest completed monthly return. Temporary price pressure may reverse."""
    return -returns_panel(data)


def additional_signals(data, fp=None):
    """Fixed batch of additional research candidates, including unsuccessful trials."""
    fp = fp or fundamentals_panels(data)
    r = returns_panel(data)
    c = market_cap_panel(data).where(lambda x: x > 0)
    e = data['estimates']
    F = e.assign(earnings_forecast_12m=e.earnings_forecast_12m.where(e.n_analysts > 0)).pivot(index='date', columns='company_id', values='earnings_forecast_12m').reindex(r.index)
    candidates = {'momentum_6_1':np.expm1(np.log1p(r).shift(1).rolling(5).sum()),'revision_1m':(F-F.shift(1))/c,'cash_flow_roa':fp['ttm_cash_flow']/fp['total_assets'].where(lambda x:x>0),'roe':fp['ttm_earnings']/fp['book_equity'].where(lambda x:x>0),'cash_flow_to_equity':fp['ttm_cash_flow']/fp['book_equity'].where(lambda x:x>0),'small_size':-np.log(c),'earnings_growth':(fp['ttm_earnings']-fp['ttm_earnings'].shift(12))/fp['ttm_earnings'].shift(12).abs().replace(0,np.nan),'forward_roa':F/fp['total_assets'].where(lambda x:x>0),'forward_roe':F/fp['book_equity'].where(lambda x:x>0),'forecast_growth':(F-fp['ttm_earnings'])/c,'cash_flow_growth':(fp['ttm_cash_flow']-fp['ttm_cash_flow'].shift(12))/c,'momentum_3_1':np.expm1(np.log1p(r).shift(1).rolling(2).sum())}
    return {name: panel.replace([np.inf, -np.inf], np.nan) for name, panel in candidates.items()}


def all_signals(data):
    """Build every signal once (fundamentals are shared to save time)."""
    fp = fundamentals_panels(data)
    return {
        "earnings_yield": earnings_yield(data, fp),
        "book_to_market": book_to_market(data, fp),
        "sales_to_price": sales_to_price(data, fp),
        "roa": roa(data, fp),
        "investment": investment(data, fp),
        "momentum_12_1": momentum_12_1(data),
        "low_volatility": low_volatility(data),
        "analyst_revisions": analyst_revisions(data),
        "web_traffic": web_traffic(data),
        "cash_flow_yield": cash_flow_yield(data, fp),
        "forward_earnings_yield": forward_earnings_yield(data),
        "reversal_1m": reversal_1m(data),
        **additional_signals(data, fp),
    }


# =====================================================================================
# PART 2: TESTING TOOLS
# =====================================================================================

# Signal dates (month-ends). The returns tested are for the FOLLOWING month.
# Research:   signals Dec 2000 - Nov 2014  ->  returns Jan 2001 - Dec 2014
# Validation: signals Dec 2014 - Nov 2020  ->  returns Jan 2015 - Dec 2020  (look ONCE, at the end)
PERIODS = {
    "research": ("2000-12-31", "2014-11-30"),
    "validation": ("2014-12-31", "2020-11-30"),
}


# ---------- panels used by the tests ----------

def forward_returns(data):
    """Row t holds the return earned over month t+1 (what a signal at t is trying to predict)."""
    return returns_panel(data).shift(-1)


def members_panel(data):
    """True where a company is a benchmark member at month-end t."""
    w = data["benchmark"].pivot(index="date", columns="company_id", values="weight")
    return w.notna()


# ---------- cleaning, used by the tests and later by the alpha model ----------

def winsorize(x, lower=0.01, upper=0.99):
    """Cap extreme values at the 1st and 99th percentile of this month's values."""
    lo = x.quantile(lower)
    hi = x.quantile(upper)
    return x.clip(lo, hi)


def zscore(x):
    """Standardise one month's values: mean 0, standard deviation 1."""
    return (x - x.mean()) / x.std()


# ---------- the test ----------

def monthly_stats(signal, fwd, members, dates):
    """For each month: rank IC and top-minus-bottom quintile return, among benchmark members."""
    rows = []
    for t in dates:
        if t not in signal.index or t not in fwd.index or t not in members.index:
            continue
        names = members.columns[members.loc[t]]
        s = signal.loc[t].reindex(names)
        r = fwd.loc[t].reindex(names)
        ok = s.notna() & r.notna()
        s = s[ok]
        r = r[ok]
        if len(s) < 50:          # too few companies to say anything this month
            continue

        s = winsorize(s)
        ic = s.rank().corr(r.rank())           # Spearman rank correlation

        quint = pd.qcut(s.rank(method="first"), 5, labels=False)   # 0 = lowest, 4 = highest
        spread = r[quint == 4].mean() - r[quint == 0].mean()

        rows.append({"date": t, "ic": ic, "spread": spread, "n": len(s)})
    return pd.DataFrame(rows).set_index("date")


def t_stat(x):
    x = x.dropna()
    return x.mean() / x.std() * np.sqrt(len(x))


def evaluate(name, signal, data, period="research", variant="main", note="", log=True):
    """Test one signal on one period and add a line to the signal log."""
    start, end = PERIODS[period]
    if period == "validation":
        print("*** VALIDATION PERIOD: this should be run once, at the end, for the final signals ***")

    fwd = forward_returns(data)
    members = members_panel(data)
    dates = signal.index[(signal.index >= start) & (signal.index <= end)]
    m = monthly_stats(signal, fwd, members, dates)

    # How much the signal changes month to month (high = more persistent rankings, potentially lower turnover)
    autocorr = []
    for i in range(1, len(dates)):
        a = signal.loc[dates[i - 1]]
        b = signal.loc[dates[i]]
        ok = a.notna() & b.notna()
        if ok.sum() > 50:
            autocorr.append(a[ok].rank().corr(b[ok].rank()))

    result = {
        "signal": name,
        "variant": variant,
        "period": period,
        "months": len(m),
        "avg_names": round(m["n"].mean(), 0) if len(m) else 0,
        "mean_ic": m["ic"].mean(),
        "ic_t": t_stat(m["ic"]),
        "pct_ic_pos": (m["ic"] > 0).mean(),
        "spread_ann": 12 * m["spread"].mean(),
        "spread_t": t_stat(m["spread"]),
        "signal_autocorr": np.mean(autocorr) if autocorr else np.nan,
        "note": note,
        "run_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    if log:
        row = pd.DataFrame([result])
        row.to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)
    return result, m


# =====================================================================================
# PART 3: RUN IT
# =====================================================================================

def check_lookahead(data, full):
    """Rebuild every signal from data cut off at a date (what build_portfolio sees) and check
    it matches row t of the full-data signal. If it matches, row t used nothing after t."""
    import fp_engine
    all_ok = True
    for t in pd.to_datetime(["2003-06-30", "2009-03-31", "2014-11-30"]):
        cut = all_signals(fp_engine.cut_data(data, t))
        for name in full:
            a = full[name].loc[t]
            b = cut[name].reindex(index=[t], columns=a.index).loc[t]
            same = np.allclose(a.fillna(-999), b.fillna(-999), rtol=1e-9)
            if not same:
                all_ok = False
                print(f"LOOK-AHEAD: {name} at {t.date()} does not match")
    print("Look-ahead check: " + ("passed at sampled dates." if all_ok else "FAILED, see above."))


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    import fp_engine

    data = fp_engine.load_data(os.path.join(HERE, "data"))
    data = fp_engine.cut_data(data, pd.Timestamp("2014-12-31"))
    sigs = all_signals(data)

    additional_signals_names = set(additional_signals(data))
    results = []
    monthly_results = []
    for name, panel in sigs.items():
        res, monthly = evaluate(name, panel, data, period="research",
                                variant="earnings_clean_v2" if name in {"earnings_yield", "roa"} else ("ic_batch" if name in additional_signals_names else "main"))
        results.append(res)
        monthly_results.append(monthly.assign(signal=name).reset_index())

    table = pd.DataFrame(results).drop(columns=["note", "run_at", "period", "variant"])
    table["passes_threshold"] = (table["ic_t"] > 3)
    print("Passing signals:", table.loc[table["passes_threshold"], "signal"].tolist())
    print("Signals evaluated this run:", len(table))
    pd.concat(monthly_results, ignore_index=True).to_csv(os.path.join(HERE, "monthly_research.csv"), index=False)
    table = table.set_index("signal")
    table.to_csv(os.path.join(HERE, "research_summary.csv"))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(table)

    if "--check" in sys.argv:
        print()
        check_lookahead(data, sigs)