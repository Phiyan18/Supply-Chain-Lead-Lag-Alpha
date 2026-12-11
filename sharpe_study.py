"""Exploratory comparison on the previously examined R4 archive."""
from dataclasses import replace

import pandas as pd

from analytics import sharpe
from audit import ledger
from config import ROOT, StrategyParams
from portfolio import to_weights
from price_evidence import restore_marks
from research import Pipeline
from signals import decay_shocks


def customer_targets(returns, shocks, params):
    # Rebalance on the first session of each week. Orders fill next close.
    weeks = returns.index.to_period("W")
    rebalance = ~weeks.duplicated()
    vol = returns.rolling(63).std()
    momentum = (1 + returns).rolling(252).apply(lambda x: x.prod(), raw=True)
    momentum = momentum / (1 + returns).rolling(21).apply(lambda x: x.prod(), raw=True)
    drift = decay_shocks(shocks, 20, 63)
    valid = vol.gt(0) & momentum.notna()
    trend_rank = momentum.where(valid).rank(axis=1, pct=True)
    shock_rank = drift.where(valid).rank(axis=1, pct=True)
    weekly_return = (1 + returns).rolling(5).apply(lambda x: x.prod(), raw=True) - 1
    reversal = (-weekly_return / vol).where(valid).rank(axis=1, pct=True)
    scores = {
        "weekly_reversal": reversal.fillna(0),
        "earnings_pullback": (reversal * shock_rank).fillna(0),
        "equal_weight": valid.astype(float),
        "earnings_drift": drift.clip(lower=0).where(valid, 0),
        "momentum": trend_rank.where(trend_rank > .5, 0),
        "earnings_momentum": (trend_rank + shock_rank).where(valid & drift.gt(0), 0),
    }
    for name, score in scores.items():
        if name != "equal_weight":
            score = score.div(vol.where(valid)).fillna(0)
        total = score.sum(axis=1)
        target = score.div(total.where(total > 0), axis=0).fillna(0).clip(upper=params.max_weight)
        yield name, target.loc[rebalance].reindex(returns.index).ffill()


def main():
    out = ROOT / "outputs" / "sharpe_study"
    out.mkdir(parents=True, exist_ok=True)
    ds = pd.read_pickle(ROOT / "outputs/real_archive_replay/data/dataset.pkl")
    ds["returns_sup"], _ = restore_marks(ds["returns_sup"], ROOT / "outputs/real_reconciliation")
    customers, repairs = restore_marks(ds["returns_cust"], ROOT / "data/customer_marks")
    repairs.to_csv(out / "customer_repairs.csv", index=False)
    ds["returns_cust"] = customers
    params = StrategyParams()
    pipeline = Pipeline(ds, params)
    suppliers = to_weights(pipeline.signal(), params, preserve_neutrality=False).clip(lower=0)
    books = {"supplier_positive": (suppliers, pipeline.Rs)}
    for name, target in customer_targets(customers, pipeline.S, params):
        books[name] = (target, customers)
    # Reduce exposure when trailing market risk rises. No borrowing to lever quiet periods.
    market_vol = pipeline.mkt.rolling(21).std() * 252 ** .5
    risk_scale = (.10 / market_vol).clip(upper=1).fillna(0)
    for name, (target, returns) in list(books.items()):
        books[name + "_risk_scaled"] = (target.mul(risk_scale, axis=0), returns)
        books[name + "_variance_scaled"] = (target.mul(risk_scale.pow(2), axis=0), returns)
    daily = pd.DataFrame(index=customers.index)
    rows = []
    for name, (target, returns) in books.items():
        for multiplier in (1, 2):
            settings = replace(params, tc_bps=params.tc_bps * multiplier)
            book = ledger(target, returns, settings)[0]
            daily[f"{name}_{multiplier}x"] = book.net
            for period, sample in [("2015-2018", book.loc["2015":"2018"]), ("2019-2025", book.loc["2019":"2025"]),
                                   ("2015-2025", book.loc["2015":"2025"])]:
                net = sample.net
                equity = (1 + net).cumprod()
                rows.append(dict(strategy=name, costs=multiplier, period=period,
                                 net_sharpe=sharpe(net), excess_sharpe=sharpe(net-ds["factors"].RF.loc[net.index]),
                                 annual_net=252*net.mean(), gross_exposure=sample.gross_exposure.mean(),
                                 drawdown=(equity/equity.cummax().clip(lower=1)-1).min()))
    daily.to_csv(out / "daily.csv")
    results = pd.DataFrame(rows)
    results.to_csv(out / "comparison.csv", index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
