"""Synthetic market with a *known, planted* lead-lag effect.

Purpose: lets the whole pipeline (signal -> backtest -> statistics -> figures) be run and
unit-tested offline with ground truth. Results from this module are NOT evidence about
real markets and every output is stamped accordingly.
"""
import numpy as np
import pandas as pd
from config import CUSTOMER_TICKERS, START_DATE, END_DATE, SyntheticParams

FACTORS = ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"]
FACTOR_VOL = dict(MKT=.16, SMB=.07, HML=.08, RMW=.05, CMA=.05, MOM=.10)
FACTOR_MU = dict(MKT=.07, SMB=.00, HML=.00, RMW=.02, CMA=.01, MOM=.04)


def _t_noise(rng, size, df=5):
    return rng.standard_t(df, size) / np.sqrt(df / (df - 2))


def generate(sp: SyntheticParams | None = None, passthrough: float | None = None):
    sp = sp or SyntheticParams()
    rng = np.random.default_rng(sp.seed)
    pass_ = sp.passthrough if passthrough is None else passthrough
    dates = pd.bdate_range(START_DATE, END_DATE)
    T = len(dates)
    cust = list(CUSTOMER_TICKERS)
    sups = [f"SUP{i:03d}" for i in range(sp.n_suppliers)]
    nC, nS = len(cust), len(sups)

    # --- factors with a persistent stochastic-volatility regime
    logv = np.zeros(T)
    for t in range(1, T):
        logv[t] = 0.985 * logv[t - 1] + 0.12 * rng.standard_normal()
    volmult = np.exp(logv - logv.var() / 2)
    F = pd.DataFrame({f: FACTOR_MU[f] / 252 + FACTOR_VOL[f] / np.sqrt(252) * volmult * _t_noise(rng, T)
                      for f in FACTORS}, index=dates)
    F["RF"] = 0.0001

    def stock_block(n, vol_lo, vol_hi):
        beta = np.column_stack([rng.normal(1.0, .3, n)] + [rng.normal(0, .5, n) for _ in FACTORS[1:]])
        idio = rng.uniform(vol_lo, vol_hi, n)
        eps = _t_noise(rng, (T, n)) * idio * np.sqrt(volmult)[:, None]
        return beta, eps, idio

    bC, eC, _ = stock_block(nC, .010, .018)
    bS, eS, idioS = stock_block(nS, .015, .028)

    # --- earnings events: 4 per customer-year, jittered; shock lands on day d
    quarter_md = [(1, 28), (4, 25), (7, 25), (10, 25)]
    ev = []
    for j, c in enumerate(cust):
        off = rng.integers(-10, 10)
        for y in range(dates[0].year, dates[-1].year + 1):
            for m, d in quarter_md:
                dt = pd.Timestamp(y, m, d) + pd.Timedelta(days=int(off + rng.integers(-3, 4)))
                i = dates.searchsorted(dt)
                if 260 < i < T - 25:
                    ev.append((j, i))
    shock = rng.normal(0, sp.shock_sd, len(ev))

    # --- true graph W_true[supplier, customer]
    Wt = np.zeros((nS, nC))
    for i in range(nS):
        k = rng.choice([1, 2, 3], p=[.55, .3, .15])
        js = rng.choice(nC, k, replace=False)
        Wt[i, js] = rng.uniform(.3, 1.0, k)

    # --- inject customer jump on d (known to the market on d or d+1) and supplier diffusion
    g = np.exp(-np.arange(0, 15) / sp.tau_days)
    g /= g.sum()                                  # g[0] falls on d+1 (inside CAR window, not capturable)
    for (j, i), s in zip(ev, shock):
        eC[i, j] += s
        for k, gk in enumerate(g):
            eS[i + 1 + k, :] += pass_ * s * gk * Wt[:, j]

    RF = F["RF"].values[:, None]
    rC = F[FACTORS].values @ bC.T + eC + RF
    rS = F[FACTORS].values @ bS.T + eS + RF
    Rc = pd.DataFrame(rC, index=dates, columns=cust)
    Rs = pd.DataFrame(rS, index=dates, columns=sups)

    # --- estimated, point-in-time graphs (noisy recovery of truth), effective 1 Mar each year
    graphs = []
    for y in range(dates[0].year, dates[-1].year + 1):
        We = np.zeros_like(Wt)
        keep = (rng.random(Wt.shape) < sp.graph_recall) & (Wt > 0)
        We[keep] = Wt[keep] * rng.uniform(.7, 1.1, keep.sum())
        for i in range(nS):
            if rng.random() < sp.graph_false_rate:
                j = rng.integers(nC)
                if We[i, j] == 0:
                    We[i, j] = rng.uniform(.15, .5)
        graphs.append((pd.Timestamp(y, 3, 1), pd.DataFrame(We, index=sups, columns=cust)))

    # event table (signal_date = d+1, the first date the CAR is fully known)
    sig_i = np.array([i + 1 for _, i in ev])
    events = pd.DataFrame({"customer": [cust[j] for j, _ in ev],
                           "event_date": dates[[i for _, i in ev]],
                           "signal_date": dates[sig_i]}).sort_values("signal_date").reset_index(drop=True)

    return dict(returns_sup=Rs, returns_cust=Rc, factors=F, events=events, graphs=graphs,
                truth_W=pd.DataFrame(Wt, index=sups, columns=cust), mode="synthetic",
                meta=dict(passthrough=pass_, seed=sp.seed))
