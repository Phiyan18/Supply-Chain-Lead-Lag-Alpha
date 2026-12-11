"""Statistics expected of a quant research paper. Pure numpy/pandas/scipy (no statsmodels)."""
import numpy as np
import pandas as pd
from scipy import stats

ANN = 252


# ---------------------------------------------------------------- basic performance
def sharpe(r, ann=ANN):
    r = pd.Series(r).dropna()
    return float(np.sqrt(ann) * r.mean() / r.std()) if r.std() > 0 else np.nan


def drawdown(r):
    eq = (1 + pd.Series(r)).cumprod()
    return eq / eq.cummax().clip(lower=1.0) - 1


def max_dd_duration(dd):
    under, best, cur = dd < 0, 0, 0
    for u in under.values:
        cur = cur + 1 if u else 0
        best = max(best, cur)
    return best


def newey_west_se_mean(x, lags=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    lags = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    v = e @ e / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return np.sqrt(v / n)


def psr(r, sr_bench=0.0):
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012), per-period SR."""
    r = pd.Series(r).dropna()
    n, sr = len(r), r.mean() / r.std()
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - sr_bench) * np.sqrt(n - 1) / denom))


def dsr(r, n_trials, trial_sr_var=None):
    """Deflated Sharpe Ratio: PSR against the expected max SR of `n_trials` unskilled trials."""
    r = pd.Series(r).dropna()
    sr = r.mean() / r.std()
    v = trial_sr_var if trial_sr_var is not None else 1.0 / len(r)   # per-period SR variance under H0
    emc = 0.5772156649
    e_max = np.sqrt(v) * ((1 - emc) * stats.norm.ppf(1 - 1 / n_trials) +
                          emc * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    return psr(r, sr_bench=e_max), e_max * np.sqrt(ANN)


def min_track_record_len(r, sr_bench=0.0, prob=0.95):
    r = pd.Series(r).dropna()
    sr = r.mean() / r.std()
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    if sr <= sr_bench:
        return np.inf
    return float(1 + (1 - sk * sr + (ku - 1) / 4 * sr ** 2) * (stats.norm.ppf(prob) / (sr - sr_bench)) ** 2)


def stationary_bootstrap_idx(n, B, avg_block, rng):
    p = 1.0 / avg_block
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    for t in range(1, n):
        new = rng.random(B) < p
        idx[:, t] = np.where(new, rng.integers(0, n, B), (idx[:, t - 1] + 1) % n)
    return idx


def bootstrap_sharpe(r, B=2000, avg_block=20, seed=0):
    x = pd.Series(r).dropna().values
    rng = np.random.default_rng(seed)
    X = x[stationary_bootstrap_idx(len(x), B, avg_block, rng)]
    srs = np.sqrt(ANN) * X.mean(1) / X.std(1, ddof=1)
    return srs, tuple(np.percentile(srs, [2.5, 97.5]))


def perf_table(r: pd.Series, turnover=None, n_trials=1, B=2000, seed=0) -> pd.Series:
    r = r.dropna()
    dd = drawdown(r)
    ann_ret, ann_vol = r.mean() * ANN, r.std() * np.sqrt(ANN)
    neg = r[r < 0]
    srs, ci = bootstrap_sharpe(r, B=B, seed=seed)
    se = newey_west_se_mean(r)
    out = {
        "Ann. return": ann_ret, "Ann. volatility": ann_vol, "Sharpe": ann_ret / ann_vol,
        "Sharpe 95% CI low (bootstrap)": ci[0], "Sharpe 95% CI high (bootstrap)": ci[1],
        "t-stat of mean (Newey-West)": r.mean() / se,
        "Sortino": ann_ret / (np.sqrt((neg ** 2).sum() / len(r)) * np.sqrt(ANN)) if len(neg) else np.nan,
        "Max drawdown": dd.min(), "Calmar": ann_ret / abs(dd.min()) if dd.min() < 0 else np.nan,
        "Longest drawdown (days)": max_dd_duration(dd),
        "Skew": stats.skew(r), "Excess kurtosis": stats.kurtosis(r),
        "Hit rate": (r > 0).mean(),
        "Profit factor": r[r > 0].sum() / abs(r[r < 0].sum()) if (r < 0).any() else np.nan,
        "VaR 95% (daily)": r.quantile(.05), "CVaR 95% (daily)": r[r <= r.quantile(.05)].mean(),
        "Best day": r.max(), "Worst day": r.min(),
        "PSR (SR>0)": psr(r),
    }
    d, hurdle = dsr(r, n_trials)
    out[f"Deflated Sharpe prob. ({n_trials} trials)"] = d
    out["SR hurdle after multiple testing"] = hurdle
    out["Min. track record (days, 95%)"] = min_track_record_len(r)
    if turnover is not None:
        out["Avg daily turnover"] = turnover.mean()
        out["Avg holding period (days)"] = 2 / turnover.mean() if turnover.mean() > 0 else np.nan
    return pd.Series(out)


# ---------------------------------------------------------------- regression helpers
def ols_hac(y, X, lags=5, names=None):
    """OLS with Newey-West (HAC) standard errors. X must include the intercept column."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    m = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[m], X[m]
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lags + 1):
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += (1 - l / (lags + 1)) * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    names = names or [f"x{i}" for i in range(k)]
    return pd.DataFrame({"coef": b, "se": se, "t": b / se,
                         "p": 2 * (1 - stats.norm.cdf(np.abs(b / se)))}, index=names), float(r2), n


def factor_attribution(r: pd.Series, F: pd.DataFrame, cols, lags=5):
    X = pd.concat([r.rename("y"), F[cols]], axis=1).dropna()
    tab, r2, n = ols_hac(X["y"].values, np.column_stack([np.ones(len(X)), X[cols].values]),
                         lags, ["alpha (daily)"] + list(cols))
    return tab, r2, n


# ---------------------------------------------------------------- signal diagnostics
def forward_returns(R: pd.DataFrame, h: int) -> pd.DataFrame:
    """Compound h holding returns after the next-close fill, preserving missing marks."""
    if h < 1:
        raise ValueError("Expected a positive holding horizon")
    gross = 1 + R.replace([np.inf, -np.inf], np.nan)
    held = gross.shift(-2)
    for offset in range(3, h + 2):
        held *= gross.shift(-offset)
    return held - 1


def rank_ic(signal: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    mask = (signal.abs().sum(axis=1) > 0)
    s, f = signal[mask], fwd.reindex(signal.index)[mask]
    ok = s.notna() & f.notna()
    a, b = s.where(ok).rank(axis=1), f.where(ok).rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    ic = (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return ic.dropna()


def ic_summary(ic: pd.Series) -> dict:
    se = newey_west_se_mean(ic.values)
    return dict(mean=ic.mean(), t=ic.mean() / se, icir=ic.mean() / ic.std() * np.sqrt(ANN),
                pos_frac=(ic > 0).mean(), n=len(ic), se=se)


def quantile_returns(score: pd.DataFrame, R: pd.DataFrame, q=5) -> pd.DataFrame:
    """Mean first post-fill return by score quantile (score = neutralised signal), active days only."""
    nxt = forward_returns(R, 1).reindex(score.index)
    act = score.abs().sum(axis=1) > 0
    s, n = score[act], nxt[act]
    ranks = s.rank(axis=1, method="first")
    cnt = s.notna().sum(axis=1)
    bucket = ((ranks.sub(1)).mul(q).div(cnt, axis=0)).apply(np.floor)
    res = {}
    for k in range(q):
        res[k + 1] = n.where(bucket == k).mean(axis=1)
    return pd.DataFrame(res)


def fama_macbeth(signal, R, expo, h=1, lags=5):
    """Daily cross-sectional regressions of post-fill h-day return on the standardised signal + controls."""
    fwd = forward_returns(R, h)
    cols = ["const", "signal", "beta", "log_vol", "ret_21d"]
    betas = []
    idx = []
    for t in signal.index[signal.abs().sum(axis=1) > 0]:
        s = signal.loc[t].values
        y = fwd.loc[t].values
        b, v, m = expo["beta"].loc[t].values, expo["logvol"].loc[t].values, expo["mom21"].loc[t].values
        ok = np.isfinite(y) & np.isfinite(b) & np.isfinite(v) & np.isfinite(m)
        if ok.sum() < 30 or s[ok].std() == 0:
            continue
        z = lambda a: (a - a.mean()) / (a.std() or 1)
        X = np.column_stack([np.ones(ok.sum()), z(s[ok]), z(b[ok]), z(v[ok]), z(m[ok])])
        coef, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
        betas.append(coef)
        idx.append(t)
    B = pd.DataFrame(betas, index=idx, columns=cols)
    rows = {}
    for c in cols:
        se = newey_west_se_mean(B[c].values, lags=max(lags, h))
        rows[c] = dict(mean=B[c].mean(), se=se, t=B[c].mean() / se)
    return pd.DataFrame(rows).T, B


# ---------------------------------------------------------------- event study
def event_study(events, graphs, R_sup, mkt, beta, pre=5, post=20, min_w=0.3, top_frac=1 / 3):
    """Average market-model CAR of linked suppliers around customer earnings shocks.

    tau=0 is the signal date (end of the customer's CAR window). Returns for positive-shock (top
    tercile) and negative-shock (bottom tercile) events plus the sign-adjusted long-short path.
    """
    dates = R_sup.index
    hi, lo = events["shock_z"].quantile(1 - top_frac), events["shock_z"].quantile(top_frac)
    sup_idx = {s: i for i, s in enumerate(R_sup.columns)}
    A = R_sup.values - beta.shift(1).reindex(R_sup.index).values * mkt.reindex(dates).values[:, None]
    taus = np.arange(-pre, post + 1)
    eff = [g[0] for g in graphs]
    out = {"pos": [], "neg": []}
    for c, d, z in events[["customer", "signal_date", "shock_z"]].itertuples(index=False):
        if lo < z < hi:
            continue
        i = dates.searchsorted(d)
        if i - pre < 0 or i + post >= len(dates):
            continue
        k = np.searchsorted(eff, d, side="right") - 1
        if k < 0:
            continue
        W = graphs[k][1]
        if c not in W.columns:
            continue
        linked = W.index[W[c] >= min_w]
        for s in linked:
            if s not in sup_idx:
                continue
            path = A[i - pre:i + post + 1, sup_idx[s]]
            if np.isfinite(path).all():
                out["pos" if z >= hi else "neg"].append(np.cumsum(path))   # CAR from tau=-pre
    return taus, {k_: np.array(v) for k_, v in out.items()}


def car_stats(M):
    if len(M) == 0:
        return np.full(1, np.nan), np.full(1, np.nan)
    mu = M.mean(0)
    se = M.std(0, ddof=1) / np.sqrt(len(M))
    return mu, se


# ---------------------------------------------------------------- placebo / permutation
def p_value_upper(actual, null):
    null = np.asarray(null)
    return float((1 + (null >= actual).sum()) / (1 + len(null)))
