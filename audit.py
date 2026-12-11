"""Daily close execution audit. Target weights use NAV immediately before trading."""
import json
import numpy as np
import pandas as pd


def ledger(targets, returns, p):
    if not targets.index.equals(returns.index) or not targets.columns.equals(returns.columns):
        raise ValueError("Target and return axes differ")
    if not targets.index.is_unique or not targets.index.is_monotonic_increasing or not targets.columns.is_unique:
        raise ValueError("Expected unique names and ordered, unique sessions")
    if not np.isfinite(targets.to_numpy()).all():
        raise ValueError("Non-finite target")
    # A signal using close t can first fill at close t+1 in this daily model.
    fills = targets.shift(1, fill_value=0.0)
    held = np.zeros(len(returns.columns))
    daily, trades, attribution, positions = [], [], [], []
    for day, target, ret in zip(returns.index, fills.to_numpy(), returns.to_numpy()):
        missing = ~np.isfinite(ret)
        if (missing & ((held != 0) | (target != 0))).any():
            raise ValueError(f"Missing mark or fill proxy on {day} for {list(returns.columns[missing & ((held != 0) | (target != 0))])}")
        pnl = np.multiply(held, ret, out=np.zeros_like(held), where=~missing)
        gross = pnl.sum()
        borrow = -held.clip(max=0).sum() * p.borrow_bps_annual / 1e4 / 252
        nav = 1 + gross - borrow
        if nav <= 0:
            raise ValueError(f"Non-positive equity on {day}")
        change = nav * target - (held + pnl)
        turnover = np.abs(change).sum()
        fee = turnover * p.tc_bps / 1e4
        if nav <= fee:
            raise ValueError(f"Costs exhaust equity on {day}")
        daily.append((gross, borrow, turnover, fee, gross-borrow-fee, held.sum(), np.abs(held).sum()))
        trades.append(change)
        attribution.append(pnl)
        positions.append(held)
        held = nav * target / (nav-fee)
    frame = lambda rows: pd.DataFrame(rows, index=returns.index, columns=returns.columns)
    daily = pd.DataFrame(daily, index=returns.index, columns=["gross","borrow","turnover","trading_cost","net","net_exposure","gross_exposure"])
    return daily, frame(trades), frame(attribution), frame(positions)


def run(ds, p, out, membership=None):
    from research import Pipeline
    from portfolio import neutralize, to_weights
    pipeline = Pipeline(ds, p)
    signal = pipeline.signal()
    exposures = pipeline.expo
    if membership is not None:
        from universe import eligibility
        mask = eligibility(membership, signal.index, signal.columns)
        if not mask.to_numpy().any():
            raise ValueError("No membership identifiers matched eligible return-panel sessions")
        exposures = {key: value.where(mask) for key, value in exposures.items()}
        signal = signal.where(mask, 0.0)
    scores = neutralize(signal, exposures, p.neutralization)
    targets = to_weights(scores, p)
    daily, trades, pnl, positions = ledger(targets, pipeline.Rs, p)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in dict(daily_returns=daily, trades=trades, positions=positions, targets=targets).items():
        table.to_csv(out / f"{name}.csv.gz")
    from validation import evaluate
    folds, ic = evaluate(scores, pipeline.Rs, daily)
    folds.to_csv(out/"folds.csv", index=False)
    ic.to_csv(out/"fold_ic.csv", index=False)
    pipeline.events.to_csv(out / "shocks.csv", index=False)
    active = daily.loc[(daily.gross_exposure > 0) | (daily.turnover > 0), "net"]
    days = active.nsmallest(20).index.union(active.nlargest(20).index)
    rows = []
    for day in days:
        subset = (positions.loc[day] != 0) | (trades.loc[day] != 0)
        for name in subset.index[subset]:
            rows.append((day,name,positions.at[day,name],pipeline.Rs.at[day,name],pnl.at[day,name],trades.at[day,name]))
    pd.DataFrame(rows, columns=["date","ticker","start_weight","adjusted_return","gross_contribution","trade"]).to_csv(out/"tail_days.csv",index=False)
    (out/"status.json").write_text(json.dumps(dict(mode=ds["mode"], execution="next session close proxy", data_gate="unresolved", unresolved=["point-in-time eligibility","independent corporate actions and identifiers","release and ingestion timestamps","event-level attribution"]),indent=2))
