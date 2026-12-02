"""
risk_model.py - step 3 of the project: a statistical (PCA) factor risk model, re-estimated every month.

Used by strategy.py / the optimiser:

    import risk_model
    rm = risk_model.build(data, date)          # data = what build_portfolio receives (cut off at date)
    Sigma = rm.cov()                           # members x members covariance of MONTHLY returns
    te = rm.tracking_error(w - w_bench)        # predicted tracking error, annualised (0.05 = 5%)
    rm.decompose(w - w_bench)                  # factor vs specific part of that risk

How it is built at month-end t (only data dated on or before t is used):
  1. Universe = benchmark members at t.
  2. Returns of those members over the last WINDOW months (fewer if the data is shorter).
  3. PCA on the members with a return in EVERY month of the window (as in HW5): demean, covariance
     dividing by T, eigenvectors largest first, each flipped so its entries add up to a positive number.
     Factor returns f = centred returns x first K eigenvectors; F = their covariance.
  4. Every member with at least MIN_OBS months is regressed (OLS with intercept) on f over the months
     it has: slopes = exposures B, residual variance = specific variance D. For a member with the full
     window this gives exactly HW5's stat_model (B = eigenvectors, D = residual variance).
  5. Members with fewer than MIN_OBS months (recent listings) get the median B and median D of their
     sector among the members that were estimated (all members if the sector has none).
  6. Sigma = B F B' + diag(D).
  7. Optional alpha factor (pass alpha_score, the alpha model's score at t): PCA factors do not see the
     direction the alpha model bets on, so an optimiser treats that risk as diversifiable specific risk
     (risk_research.py found this under-predicts an optimised portfolio's TE about 3x). The fix adds one
     factor with exposure x = the score, standardised across members (missing -> 0, capped at +/-3).
     Its return in each past month s is the cross-sectional regression of the step-4 residuals on x,
     h_s = sum_i x_i e_si / sum_i x_i^2 (members with a residual that month); F becomes cov_T([f, h]).
     Only past returns and today's score are used. D is left as it is, so this errs slightly high.
"""
import numpy as np
import pandas as pd

# Chosen with risk_research.py --alpha on the research period (risk_summary_alpha.csv); change them only
# together with that evidence. 120 months was the best-calibrated window at every K; K = 5 balances the
# optimised test portfolio (bias rises with K) against the signal tilts (K = 3 under-predicts momentum).
K = 5           # number of statistical factors
WINDOW = 120    # estimation window in months
MIN_OBS = 24    # fewest months of returns for a company's own regression


# ---------- helpers (as in HW5) ----------

def cov_T(Y):
    """Covariance matrix of the columns of Y, dividing by T. Y: months x series."""
    Y = np.asarray(Y, dtype=float)
    Yc = Y - Y.mean(axis=0)
    return Yc.T @ Yc / len(Y)


def pca(Y):
    """Eigenvalues (largest first) and unit eigenvectors (columns) of cov_T(Y), each eigenvector
    flipped so that its entries add up to a positive number."""
    lam, V = np.linalg.eigh(cov_T(Y))
    lam, V = lam[::-1], V[:, ::-1].copy()
    V[:, V.sum(axis=0) < 0] *= -1
    return lam, V


# ---------- the model ----------

class RiskModel:
    """B: DataFrame (company x factor), F: ndarray (factor x factor), D: Series (company),
    all in MONTHLY units. `lam` holds every PCA eigenvalue (for scree plots)."""

    def __init__(self, B, F, D, date, k, window, n_months, n_pca, n_fallback, lam):
        self.B, self.F, self.D = B, F, D
        self.date, self.k, self.window = date, k, window
        self.n_months = n_months        # months actually used (can be < window early in the data)
        self.n_pca = n_pca              # companies with a full history, used for the PCA
        self.n_fallback = n_fallback    # companies given their sector's median B and D
        self.lam = lam

    @property
    def names(self):
        return self.B.index

    def cov(self):
        """Covariance matrix of monthly returns, DataFrame indexed by company_id both ways."""
        B = self.B.values
        S = B @ self.F @ B.T + np.diag(self.D.values)
        return pd.DataFrame(S, index=self.names, columns=self.names)

    def _align(self, w):
        w = pd.Series(w, dtype=float)
        outside = w.index.difference(self.names)
        if len(outside) and w[outside].abs().sum() > 1e-10:
            raise ValueError(f"{len(outside)} weights are on companies outside the model, e.g. {list(outside[:3])}")
        return w.reindex(self.names, fill_value=0.0).values

    def decompose(self, w):
        """Monthly factor variance, specific variance, and the annualised risk, for weights w
        (a Series indexed by company_id; pass ACTIVE weights for tracking error)."""
        a = self._align(w)
        b = self.B.values.T @ a
        factor_var = float(b @ self.F @ b)
        specific_var = float((a ** 2 * self.D.values).sum())
        total = factor_var + specific_var
        out = {"factor_var": factor_var, "specific_var": specific_var,
               "factor_share": factor_var / total if total > 0 else np.nan,
               "risk_ann": float(np.sqrt(12 * total))}
        if self.has_alpha:
            out["alpha_factor_var"] = float(b[-1] ** 2 * self.F[-1, -1])   # the alpha factor on its own
        return out

    @property
    def has_alpha(self):
        return "ALPHA" in self.B.columns

    def tracking_error(self, active_w):
        """Predicted annualised tracking error of the active weights (0.05 = 5% a year)."""
        return self.decompose(active_w)["risk_ann"]


def alpha_exposure(alpha_score, members):
    """The alpha factor's exposures: the score standardised across members, missing -> 0, capped at +/-3."""
    s = pd.Series(alpha_score, dtype=float).reindex(members).replace([np.inf, -np.inf], np.nan)
    if s.notna().sum() < 2 or s.std() == 0:
        raise ValueError("alpha_score has too few usable values among the members")
    return ((s - s.mean()) / s.std()).fillna(0.0).clip(-3, 3)


def fit(Rw, members, sector, ks, date=None, min_obs=MIN_OBS, alpha_score=None):
    """Estimate the model for several numbers of factors at once (one eigen-decomposition).
    Rw: months x companies DataFrame of returns (the estimation window, nothing after `date`).
    members: company_ids to cover. sector: Series company_id -> sector. ks: list of K.
    alpha_score: optional Series company_id -> the alpha model's score at `date` (adds the alpha factor).
    Returns {k: RiskModel}."""
    members = pd.Index(members)
    X = Rw.reindex(columns=members).values.astype(float)
    T = X.shape[0]
    obs = ~np.isnan(X)
    n_obs = obs.sum(axis=0)
    full = n_obs == T
    kmax = max(ks)
    if full.sum() <= kmax:
        raise ValueError(f"only {full.sum()} companies with a full {T}-month history; need more than K = {kmax}")

    Yf = X[:, full]
    lam, V = pca(Yf)
    fac_all = (Yf - Yf.mean(axis=0)) @ V[:, :kmax]          # T x kmax factor returns

    partial = np.where(~full & (n_obs >= min_obs))[0]
    short = np.where(n_obs < min_obs)[0]
    sec = sector.reindex(members)

    models = {}
    for k in ks:
        f = fac_all[:, :k]
        F = cov_T(f)
        B = np.full((len(members), k), np.nan)
        D = np.full(len(members), np.nan)
        E = np.full(X.shape, np.nan)                       # residuals, for the alpha factor

        # full-history companies: all regressions at once
        Z = np.column_stack([np.ones(T), f])
        coef = np.linalg.lstsq(Z, Yf, rcond=None)[0]
        B[full] = coef[1:].T
        E[:, full] = Yf - Z @ coef
        D[full] = E[:, full].var(axis=0)

        # companies with gaps (mostly recent listings): own regression on the months they have
        for j in partial:
            m = obs[:, j]
            c = np.linalg.lstsq(Z[m], X[m, j], rcond=None)[0]
            B[j] = c[1:]
            E[m, j] = X[m, j] - Z[m] @ c
            D[j] = E[m, j].var()

        # too short a history: sector median of the estimated companies
        Bdf = pd.DataFrame(B, index=members, columns=[f"PC{i + 1}" for i in range(k)])
        Ds = pd.Series(D, index=members)
        if len(short):
            est = Ds.notna()
            Bmed = Bdf[est].groupby(sec[est]).median()
            Dmed = Ds[est].groupby(sec[est]).median()
            for j in short:
                name, s = members[j], sec.iloc[j]
                if s in Bmed.index:
                    Bdf.loc[name] = Bmed.loc[s].values
                    Ds.loc[name] = Dmed.loc[s]
                else:
                    Bdf.loc[name] = Bdf[est].median().values
                    Ds.loc[name] = Ds[est].median()

        if alpha_score is not None:
            x = alpha_exposure(alpha_score, members)
            has = ~np.isnan(E)
            xv = x.values[None, :] * has
            h = np.nansum(np.where(has, E, 0.0) * x.values[None, :], axis=1) / (xv ** 2).sum(axis=1)
            F = cov_T(np.column_stack([f, h]))
            Bdf["ALPHA"] = x.values

        models[k] = RiskModel(Bdf, F, Ds, date, k, None, T, int(full.sum()), len(short), lam)
    return models


def returns_panel(returns):
    return returns.pivot(index="date", columns="company_id", values="ret").sort_index()


def build(data, date, k=K, window=WINDOW, R=None, alpha_score=None):
    """The risk model at month-end `date` from `data` (a dict of DataFrames as build_portfolio
    receives it). Pass R (the pivoted returns panel) to skip re-pivoting. Pass alpha_score (a Series
    company_id -> the alpha model's score at `date`, the same one the optimiser uses) to add the
    alpha factor; without it the model is pure PCA."""
    date = pd.Timestamp(date)
    if R is None:
        R = returns_panel(data["returns"])
    Rw = R.loc[R.index <= date].iloc[-window:]
    bench = data["benchmark"]
    members = bench.loc[bench["date"] == date, "company_id"].values
    sector = data["sectors"].set_index("company_id")["sector"]
    m = fit(Rw, members, sector, [k], date=date, alpha_score=alpha_score)[k]
    m.window = window
    return m
