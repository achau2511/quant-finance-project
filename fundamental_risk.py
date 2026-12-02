"""Point-in-time fundamental covariance model; monthly units, annualised TE.
Sector dummies without intercept (span the market); historical exposures predict
next-month returns. Missing style values are neutral; specific variance shrinks
20% toward sector median, with fallback for histories shorter than 12 months.
"""
import numpy as np
import pandas as pd
import alpha
import signals
import fp_engine
from risk_model import RiskModel

K, WINDOW = 17, 120  # best unconstrained TE calibration on common research sample
SECTORS = 11

def prepare(data):
    R = signals.returns_panel(data)
    panels = alpha.signal_panels(data)
    panels['size'] = np.log(signals.market_cap_panel(data).where(lambda x: x > 0))
    panels['volatility'] = R.rolling(12, min_periods=6).std()
    sector = data['sectors'].set_index('company_id').sector
    labels = sorted(sector.unique())
    if len(labels) != SECTORS:
        raise ValueError('Expected 11 sectors')
    exposures = {}
    for t, g in data['benchmark'].groupby('date'):
        if t not in R.index: continue
        names = pd.Index(g.company_id)
        sec = sector.reindex(names)
        if sec.isna().any(): raise ValueError('Missing sector')
        B = pd.DataFrame({f'Sector:{s}': (sec == s).astype(float) for s in labels}, index=names)
        z = alpha.signal_scores(panels, names, t)
        B['Value'] = alpha.standardise((z.earnings_yield + z.cash_flow_yield)/2)
        B['Momentum'] = z.momentum_3_1
        B['Investment'] = z.investment
        B['Profitability'] = z.cash_flow_to_equity
        for s in ['size','volatility']:
            p = panels[s]
            B[s] = alpha.standardise(p.loc[t].reindex(names)) if t in p.index else 0.
        exposures[t] = B
    return R, exposures, sector, panels

def history(R, exposures, k):
    factors, residuals = [], []
    for t, u in zip(R.index[:-1], R.index[1:]):
        if t not in exposures: continue
        B = exposures[t].iloc[:, :k]
        y = R.loc[u].reindex(B.index).dropna()
        X = B.loc[y.index].values
        if len(y) <= k or np.linalg.matrix_rank(X) < k: continue
        f = np.linalg.lstsq(X, y.values, rcond=None)[0]
        factors.append(pd.Series(f, index=B.columns, name=u))
        residuals.append(pd.Series(y.values-X@f, index=y.index, name=u))
    return pd.DataFrame(factors), pd.DataFrame(residuals)

def fit(date, exposures, sector, hist, k=K, window=WINDOW):
    date = pd.Timestamp(date)
    B = exposures[date].iloc[:, :k]
    f,e = hist
    f = f.loc[:date].tail(window)
    if len(f) < max(k+2, 24): raise ValueError('Insufficient factor history')
    e = e.reindex(index=f.index, columns=B.index)
    F = np.cov(f.values, rowvar=False, ddof=1)
    # Small diagonal shrinkage stabilises correlated factors.
    F = .9*F + .1*np.diag(np.diag(F))
    v = e.var(ddof=1).where(e.count() >= 12)
    sec = sector.reindex(B.index)
    med = v.groupby(sec).transform('median').fillna(v.median())
    if med.isna().any(): raise ValueError('No specific variance history')
    D = (.8*v + .2*med).fillna(med).clip(lower=1e-6)
    return RiskModel(B,F,D,date,k,window,len(f),0,int(v.isna().sum()),np.array([]))

def build(data, date, k=K, window=WINDOW, R=None, alpha_score=None):
    """Drop-in risk_model.build interface; R and alpha_score unnecessary here."""
    date = pd.Timestamp(date)
    R, B, sector, _ = prepare(fp_engine.cut_data(data,date))
    return fit(date,B,sector,history(R,B,k),k,window)
