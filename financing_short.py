"""Financing announcement short study. See README for input contracts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import StrategyParams


def timestamps(series):
    parsed = series.map(pd.Timestamp)
    if parsed.isna().any() or any(t.tzinfo is None for t in parsed):
        raise ValueError("Every timestamp must include an explicit timezone")
    return pd.to_datetime(parsed, utc=True)


def simulate(events, bars, cost_bps):
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("Expected finite nonnegative one-way costs")
    events, bars = events.copy(), bars.copy()
    for table in (events, bars):
        if table.ticker.isna().any():
            raise ValueError("Missing issuer ticker")
        table["ticker"] = table.ticker.astype(str).str.strip().str.upper()
        if table.ticker.eq("").any():
            raise ValueError("Empty issuer ticker")
    events["announced_at"] = timestamps(events.announced_at)
    bars["session_open"] = timestamps(bars.session_open)
    if bars.duplicated(["ticker", "session_open"]).any():
        raise ValueError("Duplicate issuer/session price row")
    sessions = pd.DatetimeIndex(bars.session_open.unique()).sort_values()
    if sessions.empty:
        raise ValueError("Empty session calendar")
    prices = bars.set_index(["session_open", "ticker"])
    rows = []
    seen = set()
    for e in events.sort_values("announced_at", kind="stable").itertuples():
        i = sessions.searchsorted(e.announced_at, side="right")
        entry, gross, net = pd.NaT, np.nan, np.nan
        if e.announced_at < sessions[0]:
            status = "before_calendar"
        elif i == len(sessions):
            status = "after_last_open"
        else:
            entry = sessions[i]
            key = (entry, e.ticker)
            if key in seen:
                status = "same_issuer_and_entry"
            elif key not in prices.index:
                status = "missing_bar"
            else:
                bar = prices.loc[key]
                marks = pd.to_numeric(bar[["open", "close"]], errors="coerce").to_numpy(dtype=float)
                if not np.isfinite(marks).all() or marks.min() <= 0:
                    status = "missing_bar"
                else:
                    ratio = marks[1] / marks[0]
                    gross = 1 - ratio
                    net = gross - (1 + ratio) * cost_bps / 10000
                    status = "modeled"
                    seen.add(key)
        rows.append((e.ticker, e.announced_at, entry, status, gross, net))
    return pd.DataFrame(rows, columns=["ticker", "announced_at", "session_open", "status",
                                       "gross_short_return", "net_short_return"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Run the archived two-event IOVA case study")
    mode.add_argument("--demo", action="store_true", help="Run the bundled fictional example")
    parser.add_argument("--events", type=Path)
    parser.add_argument("--bars", type=Path)
    parser.add_argument("--cost-bps", type=float, default=StrategyParams().tc_bps)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.pilot:
        if args.events or args.bars:
            parser.error("--pilot uses its archived events and bars.")
        folder = Path(__file__).resolve().parent / "data" / "financing_pilot"
        events = pd.read_csv(folder / "events.csv")
        chart = json.loads((folder / "iova_chart.json").read_bytes())["chart"]["result"][0]
        quotes = chart["indicators"]["quote"][0]
        bars = pd.DataFrame({"ticker": chart["meta"]["symbol"],
                             "session_open": pd.to_datetime(chart["timestamp"], unit="s", utc=True),
                             "open": quotes["open"], "close": quotes["close"]})
        local = bars.session_open.dt.tz_convert("America/New_York")
        if not ((local.dt.hour == 9) & (local.dt.minute == 30)).all():
            parser.error("Unexpected session opening timestamps in archived chart.")
        print("Historical pilot: two selected financing announcements from one issuer.")
    elif args.demo:
        if args.events or args.bars:
            parser.error("--demo uses its own example files. Omit --events and --bars.")
        folder = Path(__file__).resolve().parent / "examples" / "financing_short"
        args.events, args.bars = folder / "events.csv", folder / "bars.csv"
        print("Demo using fictional events and prices.")
    elif not (args.events and args.bars):
        parser.error("Supply --events and --bars for historical data, or run with --demo.")
    if not args.pilot:
        missing = [str(path.resolve()) for path in (args.events, args.bars) if not path.is_file()]
        if missing:
            parser.error("Missing input files: " + ", ".join(missing)
                         + ". Supply historical CSV paths or run with --pilot.")
        events, bars = pd.read_csv(args.events), pd.read_csv(args.bars)
    if args.out is None:
        name = "financing_short_pilot" if args.pilot else "financing_short"
        args.out = Path("outputs") / ("financing_short_demo" if args.demo else name)
    trades = simulate(events, bars, args.cost_bps)
    if args.pilot:
        events["announced_at"] = timestamps(events.announced_at)
        trades = trades.merge(events, on=["ticker", "announced_at"], validate="one_to_one")
        trades = trades.merge(bars, on=["ticker", "session_open"], how="left", validate="many_to_one")
    args.out.mkdir(parents=True, exist_ok=True)
    trades.to_csv(args.out / "events.csv", index=False)
    modeled = trades.loc[trades.status.eq("modeled")]
    print(trades.status.value_counts().to_string())
    print(f"Mean net return per modeled trade: {modeled.net_short_return.mean():.3%}")


if __name__ == "__main__":
    main()
