"""Research gates for the annual selector on the reviewed relationship graph."""
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import norm

import analytics
from audit import ledger
from config import ResearchParams
from hypotheses import candidates
from portfolio import to_weights
from validation import evaluate


def assess(pipeline, p, selected, folds, book, stress, trades, pnl, positions, out):
    dates = book.index
    rows = []

    def check(name, value, passed, rule):
        status = "pending" if pd.isna(value) else ("pass" if passed else "fail")
        rows.append((name, value, status, rule))

    sr = analytics.sharpe(book.net)
    check("Walk-forward net Sharpe", sr, sr > 1, "Above 1 on historically exposed annual test folds")
    _, daily = evaluate(selected.loc[dates], pipeline.Rs.loc[dates], book, training_years=0)
    daily.to_csv(out/"selector_rank_ic.csv", index=False)
    ic = daily.rank_ic.mean()
    se = analytics.newey_west_se_mean(daily.rank_ic, 20) if len(daily) > 20 else np.nan
    prob = 2*norm.sf(abs(ic/se)) if se > 0 else np.nan
    check("Mean rank IC", ic, ic > 0 and prob < .05,
          f"Positive three-session post-entry rank IC; HAC p < 0.05 (p={prob:.4f}, n={len(daily)})")
    alpha = pd.read_csv(out/"strategy_factors.csv", index_col=0).loc["alpha (daily)"]
    check("Annual six-factor alpha", 252*alpha.coef, alpha.coef > 0 and alpha.p < .05,
          f"Positive excess-return intercept; HAC p < 0.05 (p={alpha.p:.4f})")
    trials = ResearchParams().n_trials_for_dsr + 3
    dsr = analytics.dsr(book.net, trials)[0]
    check("Deflated Sharpe probability", dsr, dsr > .95,
          f"Above 95%; assumed {trials} trials including the new candidate and two sensitivity runs")
    total = (1+stress.net).prod()-1
    check("Double-cost total net return", total, total > 0, "Positive compounded net return with fixed decisions")

    neighbors = []
    for hl in (p.halflife_days*.75, p.halflife_days*1.25):
        settings = replace(p, halflife_days=hl)
        weights = candidates(pipeline.signal(hl=hl), pipeline.expo, settings)
        if "long_positive_linked_shock" in folds.selected.values:
            weights["long_positive_linked_shock"] = to_weights(pipeline.signal(hl=hl), settings, preserve_neutrality=False).clip(lower=0)
        target = selected*0.
        for fold in folds.itertuples():
            if fold.selected != "cash":
                span = slice(fold.decision_start, fold.decision_end)
                target.loc[span] = weights[fold.selected].loc[span]
        net = ledger(target, pipeline.Rs, settings)[0].net.loc[dates]
        neighbors.append((hl, analytics.sharpe(net)))
    pd.DataFrame(neighbors, columns=["half_life","net_sharpe"]).to_csv(out/"neighbor_sharpes.csv",index=False)
    floor = np.min([s for _,s in neighbors])
    check("Neighboring half-life stability", floor, sr > 0 and floor >= .8*sr,
          "Both neighboring half-lives retain at least 80% of positive base Sharpe with annual choices fixed")

    by_name = pnl.loc[dates] - trades.loc[dates].abs()*p.tc_bps/1e4
    by_name -= (-positions.loc[dates].clip(upper=0))*p.borrow_bps_annual/1e4/252
    start_nav = (1+book.net).cumprod().shift(1,fill_value=1)
    contribution = by_name.mul(start_nav, axis=0).sum()
    np.testing.assert_allclose(contribution.sum(), (1+book.net).prod()-1, atol=1e-10)
    contribution.sort_values(ascending=False).to_csv(out/"name_contributions.csv",header=["net_pnl_per_initial_dollar"])
    positive = contribution.clip(lower=0)
    share = positive.max()/positive.sum() if positive.sum() else np.nan
    check("Largest share of positive name P&L", share, share <= .25,
          f"Largest positive contributor ({positive.idxmax()}) accounts for at most 25% of positive contributions")
    check("Prospective performance", np.nan, False, "Requires dated, frozen decisions and subsequently observed returns")
    result = pd.DataFrame(rows,columns=["criterion","value","status","rule"])
    result.to_csv(out/"acceptance.csv",index=False)
    print(result.to_string(index=False))
