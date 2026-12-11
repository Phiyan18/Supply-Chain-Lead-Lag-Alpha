"""Real-data ingestion: prices (yfinance), earnings dates, SEC 10-Ks, Fama-French factors.

Everything is cached under outputs/real/data so re-runs are cheap. Network access required.
"""
import io, json, pickle, re, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from config import CUSTOMER_TICKERS, START_DATE, END_DATE, MARKET_TICKER

UA = "QuantResearch research@example.com"     # SEC requires a descriptive User-Agent: put YOUR contact here
FF5 = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOM = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"


# ----------------------------------------------------------------- prices
def download_prices(tickers, start, end):
    import yfinance as yf
    end_incl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")   # yfinance `end` is exclusive
    px = yf.download(list(tickers), start=start, end=end_incl, auto_adjust=True, progress=False,
                     group_by="column", threads=True)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    return px.dropna(how="all")


def to_returns(px: pd.DataFrame):
    if (px <= 0).any().any() or not px.index.is_unique or not px.index.is_monotonic_increasing:
        raise ValueError("Expected positive adjusted prices on unique ordered sessions")
    return px.pct_change(fill_method=None)


# ----------------------------------------------------------------- earnings dates
def map_to_reaction_day(ts: pd.Timestamp, trading_days: pd.DatetimeIndex):
    """Announcement after the close (>= 16:00 local) reacts on the next trading day."""
    local = ts.tz_convert("America/New_York") if ts.tzinfo else ts
    day = pd.Timestamp(local.date())
    if trading_days.empty or day < trading_days[0]:
        return None
    i = trading_days.searchsorted(day)
    if i >= len(trading_days):
        return None
    if local.hour >= 16 and trading_days[i] == day:
        i += 1
    return trading_days[i] if i < len(trading_days) else None


def download_earnings(tickers, trading_days, log=print):
    import yfinance as yf
    rows = []
    for t in tickers:
        try:
            df = yf.Ticker(t).get_earnings_dates(limit=80)
        except Exception as e:
            log(f"    earnings dates failed for {t}: {e}")
            continue
        if df is None or df.empty:
            continue
        for ts, row in df.iterrows():
            d = map_to_reaction_day(pd.Timestamp(ts), trading_days)
            if d is not None and pd.Timestamp(START_DATE) <= d <= pd.Timestamp(END_DATE):
                stamp = pd.Timestamp(ts)
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize("America/New_York")
                estimate = pd.to_numeric(row.get("EPS Estimate"), errors="coerce")
                actual = pd.to_numeric(row.get("Reported EPS"), errors="coerce")
                rows.append((t, d, stamp.tz_convert("UTC"), estimate, actual, actual - estimate))
    ev = pd.DataFrame(rows, columns=["customer", "event_date", "vendor_timestamp_utc",
                                    "eps_estimate", "reported_eps", "eps_surprise"])
    ev = ev.sort_values(["event_date", "vendor_timestamp_utc"]).drop_duplicates(["customer", "event_date"])
    ev["signal_date"] = ev["event_date"]     # recomputed from the CAR window in signals.event_shocks
    log(f"    {len(ev)} earnings events for {ev['customer'].nunique()} customers")
    return ev.reset_index(drop=True)


# ----------------------------------------------------------------- SEC
def download_filings(tickers, folder, log=print):
    from sec_edgar_downloader import Downloader
    dl = Downloader("QuantResearch", UA.split()[-1], folder)
    for t in tickers:
        if (Path(folder) / "sec-edgar-filings" / t / "10-K").exists():
            continue
        log(f"    10-K filings for {t}")
        try:
            dl.get("10-K", t, after=START_DATE, before=END_DATE)
        except Exception as e:
            log(f"    could not fetch {t}: {e}")


def sec_company_tickers():
    req = urllib.request.Request("https://www.sec.gov/files/company_tickers.json", headers={"User-Agent": UA})
    return json.load(urllib.request.urlopen(req, timeout=60))


# ----------------------------------------------------------------- Fama-French
def parse_french_csv(text: str) -> pd.DataFrame:
    """Ken French daily files: preamble, header row, rows starting with YYYYMMDD, then a footer. Percent units."""
    lines = text.splitlines()
    first = next(i for i, l in enumerate(lines) if re.match(r"\s*\d{8}\s*,", l))
    header = [h.strip() for h in lines[first - 1].split(",")]
    rows = []
    for l in lines[first:]:
        if not re.match(r"\s*\d{8}\s*,", l):
            break
        rows.append([x.strip() for x in l.split(",")])
    df = pd.DataFrame(rows, columns=["date"] + header[1:])
    df.index = pd.to_datetime(df.pop("date"), format="%Y%m%d")
    return df.astype(float) / 100.0


def download_factors():
    def fetch(url):
        with urllib.request.urlopen(url, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        return parse_french_csv(z.read(z.namelist()[0]).decode("latin-1"))
    f5, mom = fetch(FF5), fetch(MOM)
    mom.columns = [c.strip() for c in mom.columns]
    F = f5.join(mom.rename(columns={mom.columns[0]: "MOM"}), how="inner")
    return F.rename(columns={"Mkt-RF": "MKT"})[["MKT", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]]


# ----------------------------------------------------------------- driver
def load_or_build(datadir: Path, skip_download=False, log=print) -> dict:
    datadir = Path(datadir)
    cache = datadir / "dataset.pkl"
    if skip_download and not cache.exists():
        raise FileNotFoundError(f"Requested cached dataset is missing: {cache}")
    if skip_download:
        return pickle.loads(cache.read_bytes())
    import nlp_pipeline as nlp

    log("  customer prices + market")
    cust_px = download_prices(CUSTOMER_TICKERS + [MARKET_TICKER], START_DATE, END_DATE)
    Rc_all = to_returns(cust_px)
    Rc = Rc_all[[c for c in CUSTOMER_TICKERS if c in Rc_all.columns]]
    log("  earnings dates")
    events = download_earnings(list(Rc.columns), Rc.index, log)
    log("  SEC filings")
    download_filings(list(Rc.columns), str(datadir), log)
    log("  NLP: extracting supplier mentions")
    recs = nlp.parse_all_filings(datadir / "sec-edgar-filings", datadir / "nlp_cache.json", log)
    resolver = nlp.NameResolver(sec_company_tickers())
    graphs, suppliers = nlp.build_vintages(recs, resolver, list(Rc.columns), START_DATE, END_DATE)
    log(f"  {len(suppliers)} resolved supplier tickers, {len(graphs)} graph vintages")
    log("  supplier prices")
    sup_px = download_prices(suppliers, START_DATE, END_DATE)
    Rs = to_returns(sup_px)
    Rs = Rs.loc[:, Rs.notna().mean() > 0.5]
    log("  factors")
    try:
        F = download_factors()
    except Exception as e:
        log(f"  WARNING: Fama-French download failed ({e}); falling back to SPY as the only factor")
        F = pd.DataFrame({"MKT": Rc_all[MARKET_TICKER], "RF": 0.0})
    idx = Rs.index.intersection(F.index)
    ds = dict(returns_sup=Rs.loc[idx], returns_cust=Rc.reindex(idx), factors=F.reindex(idx).fillna(0.0),
              events=events, graphs=graphs, mode="real", meta={})
    datadir.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(ds))
    return ds
