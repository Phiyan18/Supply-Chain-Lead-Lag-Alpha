"""Earnings shocks (customers) -> decayed signal -> propagated supplier signal."""
import numpy as np
import pandas as pd
from config import StrategyParams


def rolling_beta(R: pd.DataFrame, mkt: pd.Series, window: int, min_periods: int = 100) -> pd.DataFrame:
    """Beta estimated with data through the *current* close only (point-in-time)."""
    mkt = mkt.reindex(R.index)
    cov = R.rolling(window, min_periods=min_periods).cov(mkt)
    var = mkt.rolling(window, min_periods=min_periods).var()
    return cov.div(var, axis=0)


def event_shocks(ds: dict, p: StrategyParams) -> pd.DataFrame:
    """Customer earnings shock = market-model CAR over [d, d+1], scaled by trailing vol.

    Everything used is known at the close of d+1 (the `signal_date`): beta and vol come from
    data strictly before d.
    """
    Rc, mkt = ds["returns_cust"], ds["factors"]["MKT"]
    dates = Rc.index
    mkt = mkt.reindex(dates)
    beta = rolling_beta(Rc, mkt, p.beta_window).shift(1)          # through the prior close
    vol = Rc.rolling(p.shock_vol_window, min_periods=100).std().shift(1)
    rows = []
    for _, e in ds["events"].iterrows():
        i = dates.searchsorted(e["event_date"])
        if i > len(dates) - p.car_window or i < 1:
            continue
        c = e["customer"]
        b, v = beta[c].iloc[i], vol[c].iloc[i]
        if not np.isfinite(b) or not np.isfinite(v) or v <= 0:
            continue
        r = Rc[c].iloc[i:i + p.car_window].values
        m = mkt.iloc[i:i + p.car_window].values
        if not np.isfinite(r).all() or not np.isfinite(m).all():
            continue
        car = float((r - b * m).sum())
        z = float(np.clip(car / (v * np.sqrt(p.car_window)), -5, 5))
        rows.append((c, dates[i], dates[i + p.car_window - 1], car, z))
    return pd.DataFrame(rows, columns=["customer", "event_date", "signal_date", "car", "shock_z"])


def shock_matrix(events: pd.DataFrame, dates: pd.DatetimeIndex, customers) -> pd.DataFrame:
    S = pd.DataFrame(0.0, index=dates, columns=list(customers))
    for c, d, z in events[["customer", "signal_date", "shock_z"]].itertuples(index=False):
        if c in S.columns:
            S.at[d, c] += z
    return S


def decay_shocks(S: pd.DataFrame, halflife: float, max_age: int) -> pd.DataFrame:
    """Sum only shocks inside the finite exponential window."""
    X = S.to_numpy(dtype=float)
    D = np.zeros_like(X)
    for age in range(min(max_age, len(X))):
        D[age:] += 0.5 ** (age / halflife) * X[:len(X) - age]
    return pd.DataFrame(D, index=S.index, columns=S.columns)


def prepare_graph(W: pd.DataFrame, min_w: float) -> pd.DataFrame:
    """Prune weak edges; cap each supplier's total exposure at 1 (never inflate weak links)."""
    W = W.where(W >= min_w, 0.0)
    return W.div(np.maximum(W.sum(axis=1), 1.0), axis=0)


def propagate(D: pd.DataFrame, graphs, suppliers, min_w: float, col_perm=None) -> pd.DataFrame:
    """C[i,t] = sum_j W_t[i,j] * D[j,t], with W_t = latest graph effective on/before t."""
    out = np.zeros((len(D), len(suppliers)))
    eff = [g[0] for g in graphs]
    Dv = D.values if col_perm is None else D.values[:, col_perm]
    for k, (d0, W) in enumerate(graphs):
        d1 = eff[k + 1] if k + 1 < len(graphs) else D.index[-1] + pd.Timedelta(days=1)
        m = (D.index >= d0) & (D.index < d1)
        if not m.any():
            continue
        Wp = prepare_graph(W.reindex(index=suppliers, columns=D.columns).fillna(0.0), min_w)
        out[m] = Dv[m] @ Wp.values.T
    return pd.DataFrame(out, index=D.index, columns=list(suppliers))
