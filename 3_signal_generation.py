import pandas as pd
import numpy as np
from config import CUSTOMER_TICKERS, START_DATE, END_DATE

def calculate_pead():
    """Calculate Post-Earnings Announcement Drift (Proxy for Shock)."""
    print("Calculating Earnings Shocks (PEAD)...")
    
    # Mocking historical shocks (t-1 to t+1 return around earnings dates)
    dates = pd.date_range(start=START_DATE, end=END_DATE, freq='B')
    shocks = pd.DataFrame(np.random.randn(len(dates), len(CUSTOMER_TICKERS)) * 0.05, index=dates, columns=CUSTOMER_TICKERS)
    
    # Apply sparsity (shocks only occur 4 times a year per company on earnings dates)
    mask = np.random.rand(*shocks.shape) > 0.98 
    shocks = shocks * mask 
    
    return shocks

def propagate_signal(shocks, W):
    """Compute: C_{i,t} = sum_j (W_{i,j} * S_{j,t})"""
    print("Propagating Shocks to Suppliers...")
    
    # W shape: (suppliers, customers)
    # Shocks shape: (dates, customers)
    # Target signal shape: (dates, suppliers)
    signals = shocks.dot(W.T)
    signals.to_pickle("raw_signals.pkl")
    print("Raw aggregated supply chain signals saved to raw_signals.pkl")
    return signals

if __name__ == "__main__":
    shocks = calculate_pead()
    W = pd.read_pickle("supply_chain_graph.pkl")
    propagate_signal(shocks, W)
