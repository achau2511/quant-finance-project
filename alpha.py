import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import signals

SIGNALS = ["momentum_3_1", "cash_flow_yield", "earnings_yield", "investment", "cash_flow_to_equity"]
WEIGHTS = {name: 1 / len(SIGNALS) for name in SIGNALS}
CAP = 3.0
MIN_NAMES = 50
VOL_MONTHS = 12
IC_MODEL = 0.0651


def signal_panels(data):
    fp = signals.fundamentals_panels(data)
    extra = signals.additional_signals(data, fp)
    return {
        "momentum_3_1": extra["momentum_3_1"],
        "cash_flow_yield": signals.cash_flow_yield(data, fp),
        "earnings_yield": signals.earnings_yield(data, fp),
        "investment": signals.investment(data, fp),
        "cash_flow_to_equity": extra["cash_flow_to_equity"],
    }


def members(data, date):
    bench = data["benchmark"]
    return pd.Index(bench.loc[bench["date"] == date, "company_id"])


def standardise(x, cap=CAP):
    x = x.replace([np.inf, -np.inf], np.nan)
    if x.notna().sum() < MIN_NAMES:
        return pd.Series(0.0, index=x.index)
    x = signals.winsorize(x)
    z = (x - x.mean()) / x.std(ddof=0)
    return z.clip(-cap, cap).fillna(0.0)


def signal_scores(panels, names, date):
    out = {}
    for name in SIGNALS:
        p = panels[name]
        raw = p.loc[date].reindex(names) if date in p.index else pd.Series(np.nan, index=names)
        out[name] = standardise(raw)
    return pd.DataFrame(out)


def combine(z, weights=WEIGHTS):
    total = sum(w * z[name] for name, w in weights.items())
    return standardise(total)


def score(data, date, panels=None, weights=WEIGHTS):
    panels = panels or signal_panels(data)
    names = members(data, date)
    return combine(signal_scores(panels, names, date), weights)


def volatility(data, date, names):
    R = signals.returns_panel(data)
    window = R.loc[R.index <= date].iloc[-VOL_MONTHS:].reindex(columns=names)
    vol = window.std(ddof=0).where(window.notna().sum() == VOL_MONTHS)
    return vol.fillna(vol.median())


def alpha(data, date, panels=None, ic=None):
    ic = IC_MODEL if ic is None else ic
    if ic is None:
        raise ValueError("IC_MODEL is not set yet. Run alpha_model_prep.py and copy its IC into alpha.py.")
    s = score(data, date, panels)
    return ic * volatility(data, date, s.index) * s