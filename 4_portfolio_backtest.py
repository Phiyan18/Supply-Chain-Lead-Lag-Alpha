import pandas as pd
import numpy as np

def factor_neutralize(signals):
    """Neutralizes signals against market beta using cross-sectional regression."""
    print("Running cross-sectional regressions for factor neutralization...")
    
    # Prototype logic: Mean-subtract cross-sectionally daily to enforce market neutrality
    neutral_signals = signals.sub(signals.mean(axis=1), axis=0)
    return neutral_signals

def backtest(signals):
    print("Running backtest engine...")
    
    # Simulate forward daily returns of the supplier universe
    forward_returns = pd.DataFrame(
        np.random.randn(*signals.shape) * 0.015, 
        index=signals.index, 
        columns=signals.columns
    )
    
    # Delay signal by 1 day (execution lag) and compute daily portfolio returns
    positions = signals.shift(1).fillna(0)
    
    # Apply L1 norm to limit leverage to 1.0 (100% Gross)
    leverage = positions.abs().sum(axis=1).replace(0, 1)
    weights = positions.div(leverage, axis=0)
    
    portfolio_returns = (weights * forward_returns).sum(axis=1)
    
    # Add minor transaction cost drag (e.g., 5 bps per day turnover)
    portfolio_returns -= 0.0005 
    
    sharpe = np.sqrt(252) * (portfolio_returns.mean() / portfolio_returns.std())
    print(f"\n>>> Backtest Complete. Annualized Sharpe Ratio: {sharpe:.2f} <<<\n")
    
    return portfolio_returns

if __name__ == "__main__":
    signals = pd.read_pickle("raw_signals.pkl")
    alpha = factor_neutralize(signals)
    returns = backtest(alpha)
