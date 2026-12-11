"""Exact degree-preserving relationship test for the small reviewed semiconductor graph."""
from itertools import combinations, product
import pandas as pd

from audit import ledger
from config import ROOT, StrategyParams
from portfolio import neutralize, to_weights
from price_evidence import restore_marks
from research import Pipeline
from signals import propagate
from validation import evaluate


def alternatives(frame, buyer_groups=None):
    if not frame.isin([0, 1]).all().all():
        raise ValueError("This test requires binary relationships")
    active = frame.loc[frame.any(axis=1), frame.any(axis=0)]
    choices = [combinations(active.columns, int(n)) for n in active.sum(axis=1)]
    result = [frame]
    for rows in product(*choices):
        if not rows:
            break
        proposal = active * 0
        for supplier, buyers in zip(active.index, rows):
            proposal.loc[supplier, list(buyers)] = 1
        if buyer_groups is not None:
            groups = pd.Series([buyer_groups[c] for c in active.columns], index=active.columns)
            if not proposal.T.groupby(groups).sum().equals(active.T.groupby(groups).sum()):
                continue
        if proposal.equals(active) or not proposal.sum().equals(active.sum()):
            continue
        full = frame.copy()
        full.loc[active.index, active.columns] = proposal
        result.append(full)
    return result


def compare(ds, graphs, destination, buyer_groups=None):
    p = StrategyParams()
    pl = Pipeline(ds, p)
    regimes, menus = [], []
    for date, graph in graphs:
        if not menus or not graph.equals(menus[-1][0]):
            regimes.append(date)
            menus.append(alternatives(graph, buyer_groups))
    pd.DataFrame({"effective":regimes,"possible_graphs":[len(m) for m in menus]}).to_csv(
        destination/"regimes.csv", index=False)
    decayed = pl.decayed(p.halflife_days)
    results = []
    for ids in product(*(range(len(menu)) for menu in menus)):
        path = [(date, menu[i]) for date, menu, i in zip(regimes, menus, ids)]
        signal = propagate(decayed, path, pl.Rs.columns, p.graph_min_weight)
        target = to_weights(neutralize(signal, pl.expo, p.neutralization), p).clip(lower=0)
        # The incumbent selector picked this one specification every evaluation year.
        target.loc[target.index < "2023-01-01"] = 0.
        book = ledger(target, pl.Rs, p)[0].loc["2023":"2025"]
        _, ic = evaluate(target.loc[book.index], pl.Rs.loc[book.index], book, training_years=0)
        results.append((str(ids), not any(ids), len(book), len(ic), ic.rank_ic.mean(), (1+book.net).prod()-1))
    scores = pd.DataFrame(results, columns=["path","observed","sessions","ic_days","rank_ic","net_return"])
    scores.to_csv(destination/"scores.csv",index=False)
    print(destination.name, len(scores), "graph paths")
    for metric in ["rank_ic","net_return"]:
        real = scores.loc[0,metric]
        print(metric, real, "exact upper-tail fraction",
              (scores[metric]>=real-1e-12).mean() if len(scores)>1 else "unidentified")


def main():
    base = ROOT/"outputs/real_reviewed"
    ds = pd.read_pickle(base/"data/dataset.pkl")
    ds["returns_sup"], _ = restore_marks(ds["returns_sup"], ROOT/"outputs/real_reconciliation")
    disclosures = pd.read_csv(ROOT/"supplier_disclosures.csv", parse_dates=["accepted_eastern"])
    expanded = []
    for date, graph in ds["graphs"]:
        graph = graph.copy()
        for row in disclosures.itertuples():
            if row.accepted_eastern < date and row.supplier in graph.index and row.customer in graph.columns:
                graph.loc[row.supplier,row.customer] = 1.
        expanded.append((date,graph))
    for name, graphs in [("reviewed",ds["graphs"]),("expanded",expanded)]:
        destination = base/"link_placebo"/name
        destination.mkdir(parents=True,exist_ok=True)
        compare(ds,graphs,destination)
    destination = base/"link_placebo"/"expanded_industry"
    destination.mkdir(parents=True, exist_ok=True)
    compare(ds, expanded, destination, {"AAPL":"electronics","AMD":"semiconductor",
            "AVGO":"semiconductor","NVDA":"semiconductor"})


if __name__ == "__main__":
    main()
