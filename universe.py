"""Historical membership intervals with explicit data publication dates."""
import pandas as pd


def eligibility(history, sessions, names):
    """Project positive membership records onto session dates. End dates are exclusive.

    Each interval and its end must be known on available_date. Use new snapshots
    for revisions. Date-only publication becomes usable on the following session.
    """
    required = {"security_id", "available_date", "start_date", "end_date"}
    if required.difference(history.columns):
        raise ValueError(f"Missing universe columns: {sorted(required.difference(history.columns))}")
    records = history.copy()
    for col in ("available_date", "start_date", "end_date"):
        records[col] = pd.to_datetime(records[col], errors="raise")
    if records[["security_id","available_date","start_date"]].isna().any().any():
        raise ValueError("Missing identifier or required membership date")
    if (records.end_date <= records.start_date).any():
        raise ValueError("Invalid membership interval")
    mask = pd.DataFrame(False,index=sessions,columns=names)
    for row in records.itertuples(index=False):
        if row.security_id not in mask:
            continue
        active = (sessions > row.available_date) & (sessions >= row.start_date)
        if pd.notna(row.end_date):
            active &= sessions < row.end_date
        mask.loc[active,row.security_id] = True
    return mask
