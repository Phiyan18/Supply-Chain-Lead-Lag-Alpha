"""All research figures. One consistent style; every figure is stamped when data is synthetic."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
import analytics as an

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY, INK, INK2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
DIV = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE])
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#338ced", "#0e3d7e"])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 9.5, "legend.frameon": False, "lines.linewidth": 1.8,
    "font.family": "DejaVu Sans", "figure.constrained_layout.use": True,
})

_STAMP = {"on": False}
_REG = []


def configure(synthetic: bool):
    _STAMP["on"] = synthetic


def _save(fig, outdir, name, title_note=None):
    if _STAMP["on"]:
        fig.text(0.995, -0.01, "SYNTHETIC DATA - pipeline validation only, not evidence about real markets",
                 ha="right", va="top", fontsize=7, color=RED, alpha=.85)
    fig.savefig(f"{outdir}/{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    _REG.append(name)
    return name


def _fmt_pct(ax, axis="y", dec=0):
    f = matplotlib.ticker.PercentFormatter(1.0, decimals=dec)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def _zero(ax):
    ax.axhline(0, color="#999999", lw=.8, zorder=1)


# ------------------------------------------------------------------ performance
def equity(o, d):
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for s, lab, c, ls in [(o["net"], "Strategy, net of costs", BLUE, "-"),
                          (o["gross_ret"], "Strategy, gross", AQUA, "--"),
                          (o["bench"], "Market (MKT + RF)", GRAY, "-")]:
        eq = (1 + s).cumprod()
        ax.plot(eq.index, eq, label=lab, color=c, ls=ls, lw=2 if c == BLUE else 1.4)
        ax.annotate(f"{eq.iloc[-1]:.2f}x", (eq.index[-1], eq.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8.5, color=INK2, va="center")
    ax.set_yscale("log"); ax.set_ylabel("Growth of $1 (log)"); ax.legend(loc="upper left")
    ax.set_title("Net equity curve vs. gross and market")
    ax.set_xlim(right=eq.index[-1] + pd.Timedelta(days=150))
    return _save(fig, d, "02_equity_curve")


def underwater(o, d):
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    dd = an.drawdown(o["net"]); ddm = an.drawdown(o["bench"])
    ax.fill_between(dd.index, dd, 0, color=ORANGE, alpha=.55, lw=0, label="Strategy (net)")
    ax.plot(ddm.index, ddm, color=GRAY, lw=1, label="Market")
    _fmt_pct(ax); ax.set_title(f"Drawdowns: max {dd.min():.1%}, longest {an.max_dd_duration(dd)} trading days")
    ax.legend(loc="lower left"); return _save(fig, d, "03_underwater")


def rolling(o, d, F):
    fig, axs = plt.subplots(2, 1, figsize=(9.5, 6), sharex=True)
    r = o["net"]
    rs = r.rolling(252).mean() / r.rolling(252).std() * np.sqrt(252)
    axs[0].plot(rs.index, rs, color=BLUE); _zero(axs[0])
    axs[0].axhline(o["perf_net"]["Sharpe"], color=GRAY, ls=":", lw=1)
    axs[0].set_title("Rolling 1-year Sharpe ratio"); axs[0].set_ylabel("Sharpe")
    m = F["MKT"].reindex(r.index)
    rb = r.rolling(252).cov(m) / m.rolling(252).var()
    axs[1].plot(rb.index, rb, color=ORANGE); _zero(axs[1])
    axs[1].set_title("Rolling 1-year market beta of the strategy (target: zero)")
    axs[1].set_ylabel("Beta")
    return _save(fig, d, "04_rolling_sharpe_beta")


def monthly_heatmap(o, d):
    m = (1 + o["net"]).groupby([o["net"].index.year, o["net"].index.month]).prod() - 1
    M = m.unstack().reindex(columns=range(1, 13))
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(M) + 1.6))
    v = np.nanmax(np.abs(M.values))
    im = ax.imshow(M.values, cmap=DIV, vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(M)), M.index); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(12):
            x = M.values[i, j]
            if np.isfinite(x):
                ax.text(j, i, f"{x*100:.1f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(x) > .6 * v else INK)
    ax.set_title("Monthly net returns (%)"); 
    return _save(fig, d, "05_monthly_heatmap")


def annual(o, d):
    y = o["yearly"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    for ax, col, ttl, f in [(axs[0], "ret", "Calendar-year net return", lambda v: f"{v:.1%}"),
                            (axs[1], "sharpe", "Calendar-year Sharpe", lambda v: f"{v:.1f}")]:
        v = y[col].astype(float)
        ax.bar(v.index.astype(str), v, color=[BLUE if x >= 0 else ORANGE for x in v], width=.7)
        for i, x in enumerate(v):
            ax.text(i, x, f(x), ha="center", va="bottom" if x >= 0 else "top", fontsize=7.5, color=INK2)
        _zero(ax); ax.set_title(ttl); ax.tick_params(axis="x", rotation=60)
    _fmt_pct(axs[0])
    return _save(fig, d, "06_annual")


def distribution(o, d):
    r = o["net"].dropna()
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    ax = axs[0]
    ax.hist(r, bins=80, density=True, color=BLUE, alpha=.8, label="Daily net returns")
    x = np.linspace(r.min(), r.max(), 300)
    ax.plot(x, stats.norm.pdf(x, r.mean(), r.std()), color=ORANGE, label="Normal fit")
    ax.set_yscale("log"); ax.set_ylim(bottom=.05); ax.legend()
    ax.set_title(f"Daily returns (skew {stats.skew(r):.2f}, ex-kurt {stats.kurtosis(r):.1f})")
    (q, v), (slope, ic, _) = stats.probplot(r, dist="norm")
    axs[1].scatter(q, v, s=5, color=BLUE, alpha=.6); axs[1].plot(q, slope * q + ic, color=ORANGE)
    axs[1].set_title("Normal Q-Q plot")
    axs[1].set_xlabel("Theoretical quantiles"); axs[1].set_ylabel("Sample quantiles")
    return _save(fig, d, "07_distribution")


def legs(o, d):
    fig, ax = plt.subplots(figsize=(9.5, 4))
    L = o["long_short"].cumsum()
    ax.plot(L.index, L["Long leg"], color=BLUE, label="Long leg (gross P&L)")
    ax.plot(L.index, L["Short leg"], color=ORANGE, label="Short leg (gross P&L)")
    ax.plot(L.index, L.sum(axis=1), color=INK, lw=1.2, ls="--", label="Combined")
    _zero(ax); _fmt_pct(ax); ax.legend(loc="upper left")
    ax.set_title("Gross P&L by leg (cumulative, sum of daily returns)")
    return _save(fig, d, "08_long_short_legs")


def turnover_gross(o, d):
    b = o["base"]; s = o["start"]
    fig, axs = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True)
    t = b["turnover"].loc[s:]
    axs[0].plot(t.rolling(60).mean(), color=BLUE); axs[0].set_title(
        f"Daily turnover, 60d average (mean {t.mean():.0%}; ~{2/t.mean():.0f}-day holding period)")
    _fmt_pct(axs[0])
    axs[1].plot(b["gross_exposure"].loc[s:].rolling(20).mean(), color=BLUE, label="Gross")
    axs[1].plot(b["net_exposure"].loc[s:].rolling(20).mean(), color=ORANGE, label="Net (dollar exposure)")
    axs[1].legend(); axs[1].set_title("Exposure, 20d average"); _zero(axs[1])
    return _save(fig, d, "09_turnover_exposure")


def cost_sens(o, d, tc_grid, hl_grid, p):
    g = o["grid"]
    hl = min(hl_grid, key=lambda h: abs(h - p.halflife_days))
    s = g.loc[hl]
    be = None
    xs, ys = np.array(s.index, float), s.values.astype(float)
    if ys[0] > 0 and (ys < 0).any():
        k = np.argmax(ys < 0); be = xs[k - 1] + (0 - ys[k - 1]) * (xs[k] - xs[k - 1]) / (ys[k] - ys[k - 1])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(xs, ys, marker="o", color=BLUE); _zero(ax)
    ax.axvline(p.tc_bps, color=GRAY, ls=":"); ax.text(p.tc_bps, ys.max(), " base case", color=INK2, fontsize=8, va="top")
    if be:
        ax.axvline(be, color=ORANGE, ls="--"); ax.text(be, ys.min(), f" break-even ~{be:.0f} bps", color=ORANGE, fontsize=8.5, va="bottom")
    ax.set_xlabel("One-way transaction cost (bps)"); ax.set_ylabel("Net Sharpe")
    ax.set_title("Net Sharpe sensitivity to trading cost")
    return _save(fig, d, "10_cost_sensitivity")


# ------------------------------------------------------------------ signal evidence
def ic_decay(o, d):
    s = o["ic_summary"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    ax = axs[0]
    ax.bar(s.index.astype(str), s["mean"], yerr=1.96 * s["se"], color=BLUE, width=.65, capsize=3, ecolor=INK2)
    for i, (m, t) in enumerate(zip(s["mean"], s["t"])):
        ax.text(i, 0, f"t={t:.1f}", ha="center", va="bottom", fontsize=7.5, color="white")
    ax.set_xlabel("Forward horizon (trading days)"); ax.set_ylabel("Mean daily rank IC")
    ax.set_title("Rank IC by forward horizon (95% CI)"); _zero(ax)
    ic1 = o["ic"][1]
    cum = ic1.cumsum()
    axs[1].plot(cum.index, cum, color=BLUE, label="Cumulative IC (1d)")
    axs[1].set_title("Cumulative 1-day IC")
    return _save(fig, d, "11_ic_decay")


def rolling_ic(o, d):
    ic = o["ic"][1]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    r = ic.rolling(252).mean()
    se = ic.rolling(252).std() / np.sqrt(252)
    ax.plot(r.index, r, color=BLUE); ax.fill_between(r.index, r - 1.96 * se, r + 1.96 * se, color=BLUE, alpha=.15, lw=0)
    _zero(ax); ax.set_title("Rolling 1-year mean daily IC with ~95% band (naive, ignores autocorrelation)")
    return _save(fig, d, "12_rolling_ic")


def quantiles(o, d):
    rel = o["quantiles"].sub(o["quantiles"].mean(axis=1), axis=0)
    q = rel.mean() * 1e4
    n = len(rel.dropna(how="all"))
    se = rel.std() / np.sqrt(n) * 1e4
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(q.index.astype(str), q, yerr=1.96 * se, color=BLUE, capsize=3, width=.65, ecolor=INK2)
    spread = q.iloc[-1] - q.iloc[0]
    ax.set_title(f"First post-fill return by signal quintile, relative to daily mean (Q5-Q1 {spread:.1f} bps)")
    ax.set_xlabel("Neutralised-signal quintile (Q1 = most negative)"); ax.set_ylabel("Mean first post-fill return (bps)")
    _zero(ax); return _save(fig, d, "13_quantile_returns")


def binned_scatter(o, d):
    pl = o["pipeline"]; sig = o["base"]["signal"]
    fwd = an.forward_returns(pl.Rs, 3)
    x = sig.values.ravel(); y = fwd.values.ravel()
    m = np.isfinite(y) & (np.abs(x) > 0.1)
    x, y = x[m], y[m]
    bins = pd.qcut(x, 25, duplicates="drop")
    df = pd.DataFrame({"x": x, "y": y, "b": bins}).groupby("b", observed=True).agg(x=("x", "mean"), y=("y", "mean"), se=("y", lambda v: v.std() / np.sqrt(len(v))))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.errorbar(df.x, df.y * 1e4, yerr=1.96 * df.se * 1e4, fmt="o", color=BLUE, ecolor="#9dc8f7", ms=5)
    sl, ic = np.polyfit(df.x, df.y, 1)
    xx = np.linspace(df.x.min(), df.x.max(), 50); ax.plot(xx, (sl * xx + ic) * 1e4, color=ORANGE)
    _zero(ax); ax.axvline(0, color="#999999", lw=.8)
    ax.set_xlabel("Propagated supply-chain signal"); ax.set_ylabel("Next-3-day return (bps)")
    ax.set_title("Signal vs. next-3-day return (binned)")
    return _save(fig, d, "14_binned_scatter")


def fama_macbeth(o, d):
    fm, B = o["fm"], o["fm_series"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    t = fm["t"].drop("const")
    axs[0].barh(t.index[::-1], t.values[::-1], color=[BLUE if k == "signal" else GRAY for k in t.index[::-1]], height=.6)
    axs[0].axvline(1.96, color=ORANGE, ls="--", lw=1); axs[0].axvline(-1.96, color=ORANGE, ls="--", lw=1)
    axs[0].set_xlabel("Newey-West t-statistic"); axs[0].set_title("Fama-MacBeth t-statistics (dashed = 1.96)")
    c = B["signal"].cumsum()
    axs[1].plot(c.index, c, color=BLUE); _zero(axs[1])
    axs[1].set_title("Cumulative FM coefficient on signal")
    return _save(fig, d, "15_fama_macbeth")


def event_study(o, d):
    taus, car = o["event_taus"], o["event_car"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axs[0]
    mp, sp_ = an.car_stats(car["pos"]); mn, sn = an.car_stats(car["neg"])
    for mu, se, c, lab in [(mp, sp_, BLUE, f"After positive customer shocks (n={len(car['pos'])})"),
                           (mn, sn, ORANGE, f"After negative customer shocks (n={len(car['neg'])})")]:
        ax.plot(taus, mu * 1e4, color=c, label=lab)
        ax.fill_between(taus, (mu - 1.96 * se) * 1e4, (mu + 1.96 * se) * 1e4, color=c, alpha=.15, lw=0)
    ax.axvline(0, color=GRAY, ls="--", lw=1); ax.text(0.3, ax.get_ylim()[0] * .95, "signal date", fontsize=8, color=INK2)
    _zero(ax); ax.set_xlabel("Trading days relative to signal date"); ax.set_ylabel("Supplier CAR (bps)")
    ax.legend(loc="upper left"); ax.set_title("Supplier drift after customer earnings shocks")
    ax = axs[1]
    n = min(len(car["pos"]), len(car["neg"]))
    spread = mp - mn; se = np.sqrt(sp_ ** 2 + sn ** 2)
    ax.plot(taus, spread * 1e4, color=INK); ax.fill_between(taus, (spread - 1.96 * se) * 1e4, (spread + 1.96 * se) * 1e4, color=GRAY, alpha=.25, lw=0)
    ax.axvline(0, color=GRAY, ls="--", lw=1); _zero(ax)
    ax.set_title("Long-short spread of event paths (+ minus -)"); ax.set_xlabel("Trading days relative to signal date")
    ax.text(.02, .03, "Bands assume independent events; events cluster in time, so true\nuncertainty is wider. Use as a picture, not a test.", transform=ax.transAxes, fontsize=7, color=INK2)
    return _save(fig, d, "16_event_study")


def factor_loadings(o, d):
    cols = o["fa_cols"]
    pre, post = o["fa_pre"][0], o["fa_post"][0]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(cols))
    for off, tab, c, lab in [(-.15, pre, ORANGE, "Raw signal (no neutralisation)"), (.15, post, BLUE, "Neutralised (strategy)")]:
        ax.errorbar(tab.loc[cols, "coef"], y + off, xerr=1.96 * tab.loc[cols, "se"], fmt="o", color=c, label=lab, capsize=3, ms=6)
    ax.set_yticks(y, cols); ax.invert_yaxis(); ax.axvline(0, color="#999999", lw=.8)
    ax.set_xlabel("Factor loading (OLS, Newey-West 95% CI)"); ax.legend(loc="best")
    ax.set_title("Measured factor exposures before vs. after neutralisation")
    return _save(fig, d, "17_factor_loadings")


def alpha_panel(o, d):
    tab = o["fa_post"][0]
    a = tab.loc["alpha (daily)"]
    fig, ax = plt.subplots(figsize=(7, 3.4)); ax.axis("off"); ax.grid(False)
    txt = (f"{len(o['fa_cols'])}-factor alpha: {a.coef*252:.2%} per year  (t = {a.t:.2f}, p = {a.p:.3f})\n"
           f"R-squared: {o['fa_post'][1]:.3f}   Observations: {o['fa_post'][2]}")
    ax.text(0, .8, "Factor-adjusted alpha", fontsize=12, fontweight="bold")
    ax.text(0, .4, txt, fontsize=11, va="center")
    return _save(fig, d, "18_alpha_panel")


# ------------------------------------------------------------------ robustness / inference
def placebo(o, d):
    nul, act = o["placebo"], o["perf_gross"]["Sharpe"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(nul, bins=30, color=GRAY, alpha=.7, label=f"Placebo: customer-shock labels shuffled ({len(nul)} runs)")
    ax.axvline(act, color=BLUE, lw=2.2, label=f"Actual gross Sharpe {act:.2f}")
    ax.set_title(f"Permutation test: actual beats {np.mean(nul < act):.0%} of placebos (p = {o['placebo_p']:.3f})")
    ax.set_xlabel("Gross Sharpe (pure signal, before costs)"); ax.legend(); return _save(fig, d, "19_placebo")


def bootstrap(o, d):
    srs, (lo, hi) = o["srs_boot"], o["sr_ci"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(srs, bins=50, color=BLUE, alpha=.75)
    ax.axvline(o["perf_net"]["Sharpe"], color=INK, lw=1.5, label=f"Point estimate {o['perf_net']['Sharpe']:.2f}")
    ax.axvspan(lo, hi, color=BLUE, alpha=.12, label=f"95% CI [{lo:.2f}, {hi:.2f}]")
    ax.axvline(o["perf_net"]["SR hurdle after multiple testing"], color=ORANGE, ls="--",
               label=f"Hurdle after {int([c for c in o['perf_net'].index if 'trials' in c][0].split('(')[1].split()[0])} trials: {o['perf_net']['SR hurdle after multiple testing']:.2f}")
    ax.axvline(0, color="#999999", lw=.8); ax.legend(); ax.set_xlabel("Annualised Sharpe")
    ax.set_title("Stationary-bootstrap Sharpe distribution (20-day mean block)")
    return _save(fig, d, "20_bootstrap_sharpe")


def robustness(o, d):
    g = o["grid"].astype(float)
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    v = np.nanmax(np.abs(g.values))
    ax.imshow(g.values, cmap=DIV, vmin=-v, vmax=v, aspect="auto"); ax.grid(False)
    ax.set_xticks(range(g.shape[1]), [f"{c:g}" for c in g.columns]); ax.set_yticks(range(g.shape[0]), [f"{i}d" for i in g.index])
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f"{g.values[i,j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(g.values[i, j]) > .6 * v else INK)
    ax.set_xlabel("One-way cost (bps)"); ax.set_ylabel("Signal half-life")
    ax.set_title("Net Sharpe by signal half-life and cost")
    return _save(fig, d, "21_robustness_grid")


def ablation(o, d):
    a = o["ablation"]
    names = {"none": "No neutralisation", "demean": "Dollar-neutral only", "full": "Beta + vol neutral"}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar([names[k] for k in a.index], a.values, color=[GRAY, GRAY, BLUE], width=.6)
    for i, v in enumerate(a.values): ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Net Sharpe"); ax.set_title("Neutralisation ablation (net Sharpe)"); _zero(ax)
    return _save(fig, d, "22_ablation")


def oos(o, d):
    r, k = o["oos"]["r"], o["oos"]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    cut = k["split"]
    eq = (1 + r).cumprod()
    ax.plot(eq[eq.index < cut], color=GRAY, label=f"In-sample (SR {k['sr_is']:.2f}; half-life chosen = {k['halflife']}d)")
    ax.plot(eq[eq.index >= cut], color=BLUE, label=f"Out-of-sample (SR {k['sr_oos']:.2f})")
    ax.axvline(cut, color=ORANGE, ls="--"); ax.set_yscale("log"); ax.legend(loc="upper left")
    ax.set_title("Parameter chosen in-sample, evaluated out-of-sample"); ax.set_ylabel("Growth of $1 (log)")
    return _save(fig, d, "23_in_out_of_sample")


def regimes(o, d):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    v = o["regime"]
    axs[0].bar(v.index.astype(str), v.values, color=BLUE, width=.6); _zero(axs[0])
    for i, x in enumerate(v.values): axs[0].text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=9)
    axs[0].set_title("Sharpe by market-volatility regime"); axs[0].set_ylabel("Net Sharpe")
    g = o["grid"].astype(float)
    col = min(g.columns, key=lambda c: abs(c - 5))
    axs[1].plot(g.index, g[col], marker="o", color=BLUE); _zero(axs[1])
    axs[1].set_xlabel("Signal half-life (days)"); axs[1].set_ylabel("Net Sharpe")
    axs[1].set_title(f"Sharpe vs. signal half-life ({col:g} bps cost)")
    return _save(fig, d, "24_regimes")


def contributions(o, d):
    c = o["contrib"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
    top = pd.concat([c.head(10), c.tail(10)])
    axs[0].barh(top.index, top.values, color=[BLUE if v >= 0 else ORANGE for v in top.values], height=.7)
    axs[0].tick_params(axis="y", labelsize=7); axs[0].set_title("Gross P&L: 10 worst / 10 best suppliers")
    _fmt_pct(axs[0], "x")
    a = np.sort(np.abs(c.values))[::-1]; share = np.cumsum(a) / a.sum()
    axs[1].plot(np.arange(1, len(a) + 1) / len(a), share, color=BLUE); axs[1].plot([0, 1], [0, 1], color=GRAY, ls=":")
    k10 = share[int(len(a) * .1) - 1]
    axs[1].set_title(f"Concentration: top 10% of names = {k10:.0%} of |P&L|")
    axs[1].set_xlabel("Share of suppliers"); axs[1].set_ylabel("Share of |P&L|")
    return _save(fig, d, "25_contribution_concentration")


# ------------------------------------------------------------------ signal & graph diagnostics
def signal_diag(o, d):
    pl = o["pipeline"]; sig = o["base"]["signal"]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
    z = pl.events["shock_z"]
    axs[0].hist(z, bins=50, density=True, color=BLUE, alpha=.8)
    x = np.linspace(-5, 5, 200); axs[0].plot(x, stats.norm.pdf(x), color=ORANGE)
    axs[0].set_title(f"Customer shock z (n={len(z)})"); axs[0].set_xlabel("z-score of 2-day CAR")
    v = sig.values.ravel(); v = v[np.abs(v) > 1e-9]
    axs[1].hist(v, bins=80, color=BLUE, alpha=.8); axs[1].set_yscale("log")
    axs[1].set_title(f"Non-zero signals ({(np.abs(sig.values)>1e-9).mean():.0%} of cells)")
    A = sig.loc[o["start"]:]
    acf = [np.nanmean([A[c].autocorr(l) for c in A.columns[:80] if A[c].abs().sum() > 0]) for l in range(1, 31)]
    axs[2].bar(range(1, 31), acf, color=BLUE, width=.7); axs[2].set_title("Signal autocorrelation"); axs[2].set_xlabel("Lag (days)")
    return _save(fig, d, "26_signal_diagnostics")


def graph_overview(o, d, ds):
    d0, W = ds["graphs"][-1]
    E = (W.values > 0)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    order = np.argsort(-E.sum(0)); sorder = np.argsort(-E.sum(1))
    axs[0].imshow(E[np.ix_(sorder, order)], cmap=LinearSegmentedColormap.from_list("b", ["white", BLUE]), aspect="auto", interpolation="nearest")
    axs[0].grid(False); axs[0].set_xlabel("Customers"); axs[0].set_ylabel("Suppliers")
    axs[0].set_title(f"Adjacency, as of {d0:%Y-%m-%d}")
    deg = E.sum(0)
    axs[1].bar(np.arange(len(deg)), np.sort(deg)[::-1], color=BLUE, width=.8); axs[1].set_title("Suppliers linked per customer"); axs[1].set_xlabel("Customers (ranked)")
    w = W.values[W.values > 0]
    axs[2].hist(w, bins=30, color=BLUE, alpha=.8); axs[2].set_title("Edge-weight distribution"); axs[2].set_xlabel("Edge weight")
    return _save(fig, d, "27_graph_overview")


def network(o, d, ds, n_cust=14, max_sup=70):
    import networkx as nx
    d0, W = ds["graphs"][-1]
    cu = W.gt(0).sum(0).sort_values(ascending=False).index[:n_cust]
    sub = W[cu]; sub = sub[(sub > 0).any(axis=1)]
    sub = sub.loc[sub.max(axis=1).sort_values(ascending=False).index[:max_sup]]
    G = nx.Graph()
    for c in cu: G.add_node(c, kind="c")
    for s in sub.index: G.add_node(s, kind="s")
    for s in sub.index:
        for c in cu:
            if sub.at[s, c] > 0: G.add_edge(c, s, w=sub.at[s, c])
    pos = nx.spring_layout(G, seed=3, k=.35, iterations=200)
    fig, ax = plt.subplots(figsize=(9.5, 7)); ax.axis("off"); ax.grid(False)
    for u, v, dat in G.edges(data=True):
        ax.plot(*zip(pos[u], pos[v]), color=GRAY, alpha=.15 + .5 * min(dat["w"], 1), lw=.6 + 1.4 * dat["w"], zorder=1)
    cs = [n for n in G if G.nodes[n]["kind"] == "c"]; ss = [n for n in G if G.nodes[n]["kind"] == "s"]
    ax.scatter(*zip(*[pos[n] for n in ss]), s=40, color=ORANGE, ec="white", lw=1.2, zorder=2, label="Suppliers")
    ax.scatter(*zip(*[pos[n] for n in cs]), s=620, color=BLUE, ec="white", lw=1.5, zorder=3, label="Customers")
    for n in cs: ax.text(*pos[n], n, ha="center", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=4)
    ax.legend(loc="lower left"); ax.set_title(f"Supply-chain graph (top-{n_cust} customers by degree, {d0:%Y} vintage)")
    return _save(fig, d, "28_network_graph")


def tearsheet(o, d, F):
    fig = plt.figure(figsize=(13, 9.2))
    gs = fig.add_gridspec(3, 3)
    a = fig.add_subplot(gs[0, :2]); 
    for s, c, lab in [(o["net"], BLUE, "Net"), (o["bench"], GRAY, "Market")]:
        eq = (1 + s).cumprod(); a.plot(eq.index, eq, color=c, label=lab)
    a.set_yscale("log"); a.legend(loc="upper left"); a.set_title("Growth of $1 (log)")
    b = fig.add_subplot(gs[0, 2]); b.axis("off"); b.grid(False)
    P = o["perf_net"]
    rows = [("Sharpe", f"{P['Sharpe']:.2f}"), ("95% CI", f"[{o['sr_ci'][0]:.2f}, {o['sr_ci'][1]:.2f}]"),
            ("Ann. return", f"{P['Ann. return']:.1%}"), ("Ann. vol", f"{P['Ann. volatility']:.1%}"),
            ("Max DD", f"{P['Max drawdown']:.1%}"), ("NW t-stat", f"{P['t-stat of mean (Newey-West)']:.2f}"),
            ("Placebo p", f"{o['placebo_p']:.3f}"), ("Turnover/day", f"{P['Avg daily turnover']:.0%}"),
            ("OOS Sharpe", f"{o['oos']['sr_oos']:.2f}")]
    for i, (k, v) in enumerate(rows):
        b.text(0, 1 - i * .11, k, fontsize=10, color=INK2, va="top"); b.text(1, 1 - i * .11, v, fontsize=10.5, ha="right", fontweight="bold", va="top")
    dd = an.drawdown(o["net"]); c = fig.add_subplot(gs[1, 0]); c.fill_between(dd.index, dd, 0, color=ORANGE, alpha=.6, lw=0); _fmt_pct(c); c.set_title("Underwater")
    r = o["net"]; e = fig.add_subplot(gs[1, 1]); rs = r.rolling(252).mean() / r.rolling(252).std() * np.sqrt(252); e.plot(rs, color=BLUE); _zero(e); e.set_title("Rolling 1y Sharpe")
    s_ = o["ic_summary"]; f = fig.add_subplot(gs[1, 2]); f.bar(s_.index.astype(str), s_["mean"], color=BLUE, width=.65); f.set_title("Mean IC by horizon (days)")
    y = o["yearly"]["ret"].astype(float); g = fig.add_subplot(gs[2, 0]); g.bar(y.index.astype(str), y, color=[BLUE if v >= 0 else ORANGE for v in y]); _fmt_pct(g); g.tick_params(axis="x", rotation=60); g.set_title("Annual net return")
    q = o["quantiles"].sub(o["quantiles"].mean(axis=1), axis=0).mean() * 1e4; h = fig.add_subplot(gs[2, 1]); h.bar(q.index.astype(str), q, color=BLUE); _zero(h); h.set_title("Quintile return vs. daily mean (bps)")
    i = fig.add_subplot(gs[2, 2]); i.hist(o["placebo"], bins=25, color=GRAY, alpha=.7); i.axvline(o["perf_gross"]["Sharpe"], color=BLUE, lw=2); i.set_title("Placebo vs actual gross Sharpe")
    import matplotlib.dates as mdates
    for ax_ in (a, c, e):
        ax_.xaxis.set_major_locator(mdates.YearLocator(4)); ax_.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Supply-chain lead-lag: one-page tearsheet", x=.01, ha="left", fontsize=15, fontweight="bold")
    return _save(fig, d, "01_tearsheet")


def build_all(o, ds, p, rp, outdir):
    configure(ds["mode"] == "synthetic")
    _REG.clear()
    F = ds["factors"]
    steps = [tearsheet(o, outdir, F), equity(o, outdir), underwater(o, outdir), rolling(o, outdir, F),
             monthly_heatmap(o, outdir), annual(o, outdir), distribution(o, outdir), legs(o, outdir),
             turnover_gross(o, outdir), cost_sens(o, outdir, rp.tc_grid, rp.halflife_grid, p),
             ic_decay(o, outdir), rolling_ic(o, outdir), quantiles(o, outdir), binned_scatter(o, outdir),
             fama_macbeth(o, outdir), event_study(o, outdir), factor_loadings(o, outdir),
             placebo(o, outdir), bootstrap(o, outdir), robustness(o, outdir), ablation(o, outdir),
             oos(o, outdir), regimes(o, outdir), contributions(o, outdir), signal_diag(o, outdir),
             graph_overview(o, outdir, ds), network(o, outdir, ds)]
    return list(_REG)
