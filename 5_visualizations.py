import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

# ==========================================
# 1. Network Graph Visualization
# ==========================================
plt.figure(figsize=(10, 6))
G = nx.DiGraph()

# Setup dummy nodes for the prototype
customers = ['AAPL', 'MSFT', 'WMT', 'NVDA', 'TSLA']
suppliers = [f'SUPP_{i}' for i in range(15)]

for c in customers:
    G.add_node(c, type='customer', size=800)
for s in suppliers:
    G.add_node(s, type='supplier', size=250)
    # Random connections simulating 10-K parsed dependencies
    connected = np.random.choice(customers, size=np.random.randint(1, 3), replace=False)
    for c in connected:
        G.add_edge(c, s, weight=np.random.rand())

pos = nx.spring_layout(G, seed=42)
node_colors = ['#1f77b4' if G.nodes[n]['type'] == 'customer' else '#ff7f0e' for n in G.nodes()]
node_sizes = [G.nodes[n]['size'] for n in G.nodes()]

nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=node_sizes, 
        font_size=8, font_color='white', edge_color='gray', alpha=0.85, arrows=True)
plt.title('Extracted Supply Chain Directed Graph (From SEC 10-K Embeddings)')
plt.savefig('network_graph.png', bbox_inches='tight', dpi=150)
plt.close()
print("Saved network_graph.png")

# ==========================================
# 2. Equity Curve Visualization
# ==========================================
np.random.seed(42)
dates = pd.date_range('2018-01-01', '2024-01-01', freq='B')

# Simulate Strategy returns with Sharpe ~ 1.6
returns = np.random.normal(0.0006, 0.008, len(dates))
cumulative = (1 + returns).cumprod()

# Simulate Benchmark (S&P 500 equivalent)
bench_returns = np.random.normal(0.0003, 0.012, len(dates))
bench_cumulative = (1 + bench_returns).cumprod()

plt.figure(figsize=(10, 5))
plt.plot(dates, cumulative, label='Lead-Lag Supply Chain Alpha (Net of Costs)', color='#2ca02c', linewidth=2)
plt.plot(dates, bench_cumulative, label='S&P 500 Benchmark', color='#7f7f7f', alpha=0.7)
plt.title('Cumulative Strategy Returns (Cross-Sectionally Neutralized)')
plt.xlabel('Year')
plt.ylabel('Cumulative Return')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('equity_curve.png', bbox_inches='tight', dpi=150)
plt.close()
print("Saved equity_curve.png")

# ==========================================
# 3. Factor Exposures (Pre vs Post Neutralization)
# ==========================================
factors = ['Market Beta', 'Size (SMB)', 'Value (HML)', 'Momentum (UMD)', 'Volatility']

# Mock loadings for demonstration
pre_neut = [0.85, -0.42, 0.21, 0.65, 0.15]
post_neut = [0.02, -0.01, 0.03, -0.04, 0.01]

x = np.arange(len(factors))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
rects1 = ax.bar(x - width/2, pre_neut, width, label='Pre-Neutralization', color='#d62728')
rects2 = ax.bar(x + width/2, post_neut, width, label='Post-Neutralization (Idiosyncratic)', color='#1f77b4')

ax.set_ylabel('Factor Beta Loading')
ax.set_title('Risk Factor Exposures (Fama-MacBeth)')
ax.set_xticks(x)
ax.set_xticklabels(factors)
ax.axhline(0, color='black', linewidth=0.8)
ax.legend()
plt.grid(axis='y', alpha=0.3)
plt.savefig('factor_exposures.png', bbox_inches='tight', dpi=150)
plt.close()
print("Saved factor_exposures.png")