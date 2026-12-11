"""Compare fixed supplier short, long, continuation and reversal hypotheses."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import analytics
from audit import ledger
from config import ROOT, StrategyParams
from portfolio import neutralize, to_weights
from price_evidence import restore_marks
from research import FACTOR_COLS, Pipeline


def candidates(signal, exposures, p):
    relative = to_weights(neutralize(signal, exposures, p.neutralization), p)
    # Keep one-sided legs at their original magnitude to preserve name caps.
    direct = to_weights(signal, p, preserve_neutrality=False)
    return {
        "relative_continuation": relative,
        "relative_reversal": -relative,
        "short_relative_losers": relative.clip(upper=0),
        "short_relative_winners": -relative.clip(lower=0),
        "long_relative_winners": relative.clip(lower=0),
        "short_negative_linked_shock": direct.clip(upper=0),
        "short_positive_linked_shock": -direct.clip(lower=0),
    }


def select_annually(weights, returns):
    """Use only returns strictly before each year's first decision session."""
    dates = returns.index
    first = next(iter(weights.values()))
    combined = first * 0.
    rows = []
    for year in sorted(set(dates.year))[4:]:
        test = dates[dates.year == year]
        train = returns.loc[dates < test[0]]
        ratios = train.apply(analytics.sharpe).dropna()
        winner = ratios.idxmax() if len(ratios) and ratios.max() > 0 else "cash"
        if winner != "cash":
            combined.loc[test] = weights[winner].loc[test]
        rows.append((test[0], test[-1], train.index[-1], len(train), winner, ratios.get(winner, 0.)))
    folds = pd.DataFrame(rows, columns=["decision_start","decision_end","training_end","training_sessions","selected","training_net_sharpe"])
    return combined, folds


def summarize(book, market, family_size):
    net = book.net
    se = analytics.newey_west_se_mean(net, 20)
    t = net.mean()/se if se > 0 else np.nan
    equity = (1+net).cumprod()
    return dict(net_sharpe=analytics.sharpe(net), annual_net=252*net.mean(),
                annual_gross=252*book.gross.mean(), total_net=equity.iloc[-1]-1,
                max_drawdown=(equity/equity.cummax().clip(lower=1)-1).min(),
                avg_gross_exposure=book.gross_exposure.mean(),avg_net_exposure=book.net_exposure.mean(),
                market_beta=net.cov(market)/market.var(), annual_borrow=252*book.borrow.mean(),
                annual_trading_cost=252*book.trading_cost.mean(), avg_turnover=book.turnover.mean(),
                adjusted_mean_p=min(1.,2*family_size*norm.sf(abs(t))) if np.isfinite(t) else np.nan)


def matched_targets(targets, exposures):
    """Assign each holding to its closest other supplier in beta and log volatility."""
    features = np.stack([exposures[key].reindex_like(targets).to_numpy()
                         for key in ("beta", "logvol")], axis=-1)
    control = np.zeros(targets.shape)
    for i, weights in enumerate(targets.to_numpy()):
        active = np.flatnonzero(weights)
        if not len(active):
            continue
        x = features[i]
        valid = np.isfinite(x).all(axis=1)
        peers = np.flatnonzero(valid)
        if len(peers) < 2 or not valid[active].all():
            raise ValueError(f"Insufficient matching observations on {targets.index[i]}")
        scale = x[peers].std(axis=0)
        distance = ((x[active, None] - x[peers]) / np.where(scale > 0, scale, 1)) ** 2
        distance = distance.sum(axis=2)
        distance[active[:, None] == peers] = np.inf
        np.add.at(control[i], peers[distance.argmin(axis=1)], weights[active])
    return pd.DataFrame(control, index=targets.index, columns=targets.columns)


def run(ds, out, p, acceptance=False, linked_challenger=False):
    pipeline = Pipeline(ds, p)
    weights = candidates(pipeline.signal(), pipeline.expo, p)
    if linked_challenger:
        weights["long_positive_linked_shock"] = to_weights(pipeline.signal(), p, preserve_neutrality=False).clip(lower=0)
    net = pd.DataFrame(index=pipeline.Rs.index)
    metrics = {}
    out.mkdir(parents=True, exist_ok=True)
    market = ds["factors"]["MKT"]
    start = next(iter(weights.values())).abs().sum(axis=1)
    if not start.gt(0).any():
        raise ValueError("No active benchmark target in the supplied sample")
    first = start[start.gt(0)].index[0]
    for name, target in weights.items():
        book, _, _, _ = ledger(target, pipeline.Rs, p)
        net[name] = book.net
        metrics[name] = summarize(book.loc[first:],market.loc[first:],len(weights))
    ranking = pd.DataFrame(metrics).T.sort_values("net_sharpe",ascending=False,kind="stable")
    selected, folds = select_annually(weights, net.loc[first:])
    if folds.empty:
        raise ValueError("Annual selection requires at least five calendar years")
    book, trades, pnl, positions = ledger(selected,pipeline.Rs,p)
    evaluation = book.loc[folds.decision_start.min():]
    matched = matched_targets(selected, pipeline.expo)
    control = ledger(matched, pipeline.Rs, p)[0].loc[evaluation.index]
    spread = evaluation.net - control.net
    comparison = pd.DataFrame(dict(strategy=evaluation.net, matched=control.net, difference=spread))
    comparison.to_csv(out/"matched_daily.csv")
    stressed = ledger(selected, pipeline.Rs, replace(p, tc_bps=2*p.tc_bps,
                    borrow_bps_annual=2*p.borrow_bps_annual))[0].loc[evaluation.index]
    pd.Series(summarize(stressed,market.reindex(stressed.index),1)).to_csv(out/"double_cost_metrics.csv",header=["value"])
    factors = [col for col in FACTOR_COLS if col in ds["factors"]]
    for label, series in comparison.items():
        excess = series if label == "difference" else series - ds["factors"]["RF"].reindex(series.index)
        analytics.factor_attribution(excess, ds["factors"], factors, lags=20)[0].to_csv(out/f"{label}_factors.csv")
    ranking.to_csv(out/"hypothesis_ranking.csv",index_label="hypothesis")
    net.loc[first:].to_csv(out/"candidate_daily_net.csv.gz")
    folds.to_csv(out/"annual_selections.csv",index=False)
    evaluation.to_csv(out/"walk_forward_daily.csv")
    pd.Series(summarize(evaluation,market.reindex(evaluation.index),1)).to_csv(out/"walk_forward_metrics.csv",header=["value"])
    best = ranking.index[0]
    weights[best].loc[first:].to_csv(out/"best_historical_targets.csv.gz")
    (out/"experiment.json").write_text(json.dumps(dict(best_historical=best,rank_by="net_sharpe",mode=ds["mode"],
        candidates=list(weights),parameters=asdict(p),selection="expanding annual net Sharpe; cash if all nonpositive",
        assumptions="Next-close proxy; all shorts locatable at configured flat borrow rate; historical sample research-exposed."),indent=2))
    if acceptance:
        from acceptance import assess
        assess(pipeline, p, selected, folds, evaluation, stressed, trades, pnl, positions, out)
    return ranking


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["real","synthetic"],default="real")
    args = parser.parse_args()
    if args.mode == "real":
        ds = pd.read_pickle(ROOT/"outputs/real/data/dataset.pkl")
        ds["returns_sup"], _ = restore_marks(ds["returns_sup"],ROOT/"outputs/real_reconciliation")
    else:
        from config import SyntheticParams
        from synthetic import generate
        ds = generate(SyntheticParams())
    destination = ROOT/"outputs"/args.mode/"hypotheses"
    print(run(ds,destination,StrategyParams()).to_string())
    print(f"Results saved to {destination}")
