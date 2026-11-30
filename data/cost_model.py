"""
cost_model.py - one-way transaction cost model for the CS 4973 final project.

    one_way_cost_bp(trade_usd, adv_usd_m, daily_vol, mcap_usd_m, year=2020)

    trade_usd  : dollar value traded in the name, in US DOLLARS (a negative value is read
                 as a sale of the same size)
    adv_usd_m  : average daily dollar volume in $ MILLIONS, as in liquidity.csv
    daily_vol  : daily return volatility as a decimal (e.g. 0.015); a common estimate is
                 trailing monthly return volatility / sqrt(21)
    mcap_usd_m : market capitalisation in $ MILLIONS, as in market_cap.csv
    year       : calendar year of the trade (spreads were wider before about 2004). Years
                 outside 1998-2025 are clamped to the nearest year in that range.

Returns the one-way cost in basis points of the traded value:
    min(MAX_COST_BP, half_spread_bp(mcap, year) + Y * daily_vol_in_bp * sqrt(trade / ADV))

Inputs are validated and ValueError is raised for: NaN or infinite values (including the
year), a zero or negative ADV or market cap, a negative volatility, and values that look like
the wrong units (adv_usd_m above 1e6 or mcap_usd_m above 1e8, which means dollars were passed
instead of $ millions; a daily_vol above 1, which means percent instead of a decimal; a trade
above $1e12). Arguments may be numpy arrays (broadcast elementwise); empty arrays return an
empty array. Total cost in dollars of a trade = abs(trade_usd) * one_way_cost_bp(...) / 1e4.
"""
import numpy as np

Y_IMPACT = 0.6135
MAX_COST_BP = 500.0
SPREAD_MEGA_BP = 1.00       # half-spread of the largest companies in 2016-2020
SPREAD_SMALL_BP = 9.00      # half-spread of the smallest benchmark members in 2016-2020
MCAP_MEGA_USD_M = 200000
MCAP_SMALL_USD_M = 2000
SPREAD_YEAR_MULT = {1998: 2.60, 1999: 2.60, 2000: 2.50, 2001: 2.00, 2002: 1.60, 2003: 1.50, 2004: 1.35, 2005: 1.30, 2006: 1.25, 2007: 1.25, 2008: 1.60, 2009: 1.50, 2010: 1.20, 2011: 1.20, 2012: 1.15, 2013: 1.10, 2014: 1.10, 2015: 1.05, 2016: 1.00, 2017: 1.00, 2018: 1.00, 2019: 1.00, 2020: 1.05, 2021: 0.95, 2022: 1.00, 2023: 0.95, 2024: 0.90, 2025: 0.90}
_YEARS = np.array(sorted(SPREAD_YEAR_MULT))
_MULTS = np.array([SPREAD_YEAR_MULT[y] for y in _YEARS])


def _arr(x, name, positive=False, nonneg=False, max_value=None, hint=''):
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return a
    if not np.all(np.isfinite(a)):
        raise ValueError('%s contains NaN or infinite values' % name)
    if positive and np.any(a <= 0):
        raise ValueError('%s must be strictly positive' % name)
    if nonneg and np.any(a < 0):
        raise ValueError('%s must be non-negative' % name)
    if max_value is not None and np.any(np.abs(a) > max_value):
        raise ValueError('%s has values above %g: %s' % (name, max_value, hint))
    return a


def spread_multiplier(year):
    y = _arr(year, 'year')
    if y.size == 0:
        return y
    yi = np.clip(np.round(y), _YEARS[0], _YEARS[-1]).astype(int)
    return _MULTS[yi - _YEARS[0]]


def half_spread_bp(mcap_usd_m, year=2020):
    m = _arr(mcap_usd_m, 'mcap_usd_m', positive=True, max_value=1e8,
             hint='market cap must be in $ millions (did you pass dollars?)')
    if m.size == 0:
        return m
    x = (np.log(MCAP_MEGA_USD_M) - np.log(m)) / (np.log(MCAP_MEGA_USD_M) - np.log(MCAP_SMALL_USD_M))
    base = SPREAD_MEGA_BP + (SPREAD_SMALL_BP - SPREAD_MEGA_BP) * np.clip(x, 0.0, 1.0)
    return base * spread_multiplier(year)


def one_way_cost_bp(trade_usd, adv_usd_m, daily_vol, mcap_usd_m, year=2020):
    trade = np.abs(_arr(trade_usd, 'trade_usd', max_value=1e12, hint='trade size must be in dollars and below $1e12'))
    adv = _arr(adv_usd_m, 'adv_usd_m', positive=True, max_value=1e6,
               hint='ADV must be in $ millions (did you pass dollars?)')
    vol = _arr(daily_vol, 'daily_vol', nonneg=True, max_value=1.0, hint='daily_vol must be a decimal, e.g. 0.015')
    m = _arr(mcap_usd_m, 'mcap_usd_m', positive=True, max_value=1e8,
             hint='market cap must be in $ millions (did you pass dollars?)')
    yr = _arr(year, 'year')
    if min(trade.size, adv.size, vol.size, m.size, yr.size) == 0:
        return np.zeros(np.broadcast(trade, adv, vol, m, yr).shape)
    impact = Y_IMPACT * vol * 1e4 * np.sqrt(trade / (adv * 1e6))
    return np.minimum(half_spread_bp(m, yr) + impact, MAX_COST_BP)
