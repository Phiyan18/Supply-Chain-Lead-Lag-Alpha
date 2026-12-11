import yfinance as yf
import pandas as pd
from sec_edgar_downloader import Downloader
import os
from config import CUSTOMER_TICKERS, START_DATE, END_DATE

def download_market_data(tickers, start_date, end_date):
    """Downloads daily adjusted close prices and volume for calculating PEAD."""
    print(f"Downloading daily price data from {start_date} to {end_date}...")
    # Fetch data (auto-adjusts for splits/dividends in yfinance)
    data = yf.download(tickers, start=start_date, end=end_date, group_by='ticker')
    data.to_pickle("market_data.pkl")
    print("Market data downloaded and saved to market_data.pkl")
    return data

def download_sec_filings(tickers):
    """Downloads 10-K filings from SEC EDGAR for the customer universe."""
    print("Downloading SEC 10-K filings...")
    # The Downloader requires a user-agent string (Company Name, Email)
    dl = Downloader("QuantResearch", "research@quantproject.com")
    
    for ticker in tickers:
        print(f"Fetching 10-K for {ticker}")
        try:
            dl.get("10-K", ticker, after="2014-01-01", before="2026-01-01")
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")

if __name__ == "__main__":
    download_market_data(CUSTOMER_TICKERS, START_DATE, END_DATE)
    download_sec_filings(CUSTOMER_TICKERS)
