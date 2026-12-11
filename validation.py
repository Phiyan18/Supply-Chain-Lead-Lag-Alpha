"""Calendar-year expanding folds for a fixed, untrained daily benchmark."""
import numpy as np
import pandas as pd


def evaluate(score, returns, daily, horizon=3, training_years=4):
    # Decision at close t, entry at close t+1, first return ending t+2.
    from analytics import forward_returns
    future = forward_returns(returns, horizon).reindex_like(score)
    paired = score.notna() & future.notna()
    score_rank = score.where(paired).rank(axis=1)
    return_rank = future.where(paired).rank(axis=1)
    score_rank = score_rank.sub(score_rank.mean(axis=1), axis=0)
    return_rank = return_rank.sub(return_rank.mean(axis=1), axis=0)
    scale = np.sqrt(score_rank.pow(2).sum(axis=1) * return_rank.pow(2).sum(axis=1))
    rank_ic = (score_rank * return_rank).sum(axis=1).div(scale.where(scale > 0))
    names = paired.sum(axis=1)
    sessions = score.index
    end = pd.Series(sessions,index=sessions).shift(-(1+horizon))
    folds, daily_ics = [], []
    for year in sorted(set(sessions.year))[training_years:]:
        test = sessions[sessions.year == year]
        train = sessions[(sessions < test[0]) & (end < test[0])]
        valid = test[end.loc[test].le(test[-1]).to_numpy()]
        if not len(train) or not len(valid):
            continue
        values = rank_ic.loc[valid].dropna()
        daily_ics.extend((day, year, ic, names.at[day]) for day, ic in values.items())
        window = daily.loc[test]
        def sharpe(x):
            return np.sqrt(252)*x.mean()/x.std() if x.std()>0 else np.nan
        folds.append((year,train[0],train[-1],test[0],test[-1],len(train),len(valid),len(values),
                      values.mean(),sharpe(window.gross),sharpe(window.net),window.turnover.mean()))
    return (pd.DataFrame(folds,columns=["year","train_start","train_end","test_start","test_end","train_sessions","eligible_label_sessions","ic_sessions","rank_ic","gross_sharpe","net_sharpe","mean_turnover"]),
            pd.DataFrame(daily_ics,columns=["decision_date","fold","rank_ic","names"]))
