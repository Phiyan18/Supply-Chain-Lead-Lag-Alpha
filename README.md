# R4 · Supply-chain signals and equity returns

**Do suppliers’ stock prices continue to react after a major customer reports earnings?**

R4 combines SEC filings, earnings announcements and daily equity returns to test whether disclosed customer–supplier relationships predict subsequent returns. It also examines how much of the observed performance can be explained by holding customer stocks and adjusting market exposure.

[Research paper (PDF)](outputs/paper/R4_integrated.pdf) · [Editable paper](outputs/paper/R4_integrated.docx) · [Architecture](#research-architecture) · [Results](#empirical-results) · [Reproduction](#reproduce-the-research)

> **Main finding**  
> The reviewed supplier portfolio earned a net Sharpe ratio of **0.036**. The broader supplier replay produced **0.015**. Both confidence intervals include zero. The highest Sharpe in the 21-portfolio comparison, **1.218**, came from an equal-weight customer portfolio that reduced exposure as market volatility rose. That rule uses no supplier links.

## Research architecture

```mermaid
flowchart TD
    A["SEC 10-K filings"] --> B["Extract and date supplier links"]
    B --> C["Customer–supplier graph by quarter"]
    D["Earnings dates and adjusted prices"] --> E["Customer earnings shocks"]
    F["Market and factor returns"] --> E
    C --> G["Propagate shocks to suppliers"]
    E --> G
    G --> H["Neutralize scores and size positions"]
    D --> I["Customer portfolios and volatility scaling"]
    E --> I
    H --> J["Next-close execution ledger"]
    I --> J
    J --> K["Net returns, exposures and drawdowns"]
    K --> L["Inference and robustness tests"]
    L --> M["Research tables and figures"]
    N["Financing releases and intraday prices"] --> O["Next-open short, same-day cover"]
    O --> P["Separate event ledger"]
```

### From a filing to a portfolio return

1. **Construct the network.** The extraction pipeline identifies supply-related sentences in 10-K filings, scores them against purchasing descriptions with MiniLM embeddings and extracts organization names with spaCy. Each quarterly graph uses the latest available filing for each customer. The paper also examines a smaller set of manually reviewed relationships.
2. **Measure the announcement shock.** For each customer, sum market-adjusted returns over the announcement session and the next session. Standardize the result using volatility estimated before the event. This is a price-based measure of news.
3. **Transmit the signal.** Multiply decaying customer shocks by the supplier exposure weights in effect on each decision date. The default half-life is four trading sessions. Shocks expire after 20 sessions.
4. **Construct the portfolio.** Regress active supplier scores on an intercept, estimated market beta and log volatility. Scale residuals by trailing signal strength and enforce the 5% name cap through proportional scaling.
5. **Account for execution.** The current ledger measures trades against drifted holdings. It charges 5 basis points per dollar traded and 50 basis points annually on short exposure. Missing prices on required fill or holding dates stop the run.
6. **Evaluate the evidence.** Rank correlations, Fama–MacBeth regressions, factor attribution, Newey–West standard errors, bootstrap intervals and customer-label permutations test different aspects of the hypothesis.

| Current ledger | Close *t* | Close *t* + 1 | Close *t* + 2 |
|---|---|---|---|
| Portfolio action | Observe the completed signal and set targets | Fill orders and pay trading costs | Record the first close-to-close holding return |

The original reviewed baseline in the paper assumes execution at the decision close. Its annual selection experiment and the current replay use the next close. Differences in execution, network coverage and sample dates affect comparisons.

## Empirical results

### Supplier predictability

| Experiment | Sample | Annualized net return | Net Sharpe | 95% bootstrap interval |
|---|---|---:|---:|---:|
| Reviewed baseline · six disclosed pairs | Apr 2019–Dec 2025 | 0.63% | 0.036 | −0.76 to 0.65 |
| Archived replay · 47 supplier series | Feb 2015–Dec 2025 | 0.027% | 0.015 | −0.49 to 0.49 |

In the broader replay, annualized gross return was **0.473%**. Trading and borrowing costs absorbed nearly all of it. The gross Sharpe permutation test yielded *p* = 0.204 across 200 customer-label shuffles. Choosing the signal half-life on the earlier half of the sample produced a later-half Sharpe of **−0.269**. [Performance](outputs/real_archive_replay/tables/performance.csv) · [Inference](outputs/real_archive_replay/tables/inference.csv)

The reviewed annual selector chose the same long-only supplier rule in 2023, 2024 and 2025. It earned 10.43% annualized after costs, with an estimated six-factor alpha of 3.56% (*p* = 0.548). The evidence for incremental returns from supplier selection remains weak. [Paper, sections 3–7](outputs/paper/R4_integrated.pdf)

### Customer portfolios and risk management

The comparison crosses seven portfolio rules with three exposure policies. Six rules trade customers directly. One holds suppliers receiving positive linked shocks. The table reports annualized net Sharpe ratios for 2015–2025 at the standard trading cost.

| Portfolio | Unscaled | Volatility scaled | Variance scaled |
|---|---:|---:|---:|
| Equal-weight customers | 1.087 | **1.218** | 1.125 |
| Price momentum | 0.981 | 1.028 | 0.928 |
| Earnings drift | 0.924 | 1.004 | 0.905 |
| Earnings and momentum | 0.943 | 0.998 | 0.875 |
| Weekly reversal | 0.896 | 0.985 | 0.906 |
| Earnings and reversal | 0.888 | 0.972 | 0.888 |
| Positive supplier shock | 0.301 | 0.355 | 0.317 |

Customer portfolios reset weights on the first trading session of each week. The volatility rule scales daily exposure by 10% divided by trailing 21-session annualized market volatility, capped at one. The variance rule squares that multiplier. Uninvested cash earns zero.

![Growth of one dollar in equal-weight and volatility-scaled customer portfolios after costs, 2015–2025](outputs/paper/wealth.png)

**Why did Sharpe rise while ending wealth fell?** Volatility scaling reduced annualized volatility from 17.31% to 9.74% and maximum drawdown from 31.6% to 11.7%. Annualized arithmetic return also fell, from 18.8% to 11.9%. The proportional reduction in risk was larger.

| Volatility-scaled equal-weight customers | 2015–2018 | 2019–2025 | 2015–2025 |
|---|---:|---:|---:|
| Net Sharpe at 5 bps | 1.247 | 1.200 | **1.218** |
| Net Sharpe at 10 bps | 1.225 | 1.170 | 1.191 |
| Excess-return Sharpe at 5 bps | 1.186 | 0.906 | 1.012 |

Net Sharpe uses the daily net mean divided by its standard deviation, multiplied by √252. The excess-return measure first subtracts the daily risk-free rate. All 21 variants were evaluated on previously examined history. The later period measures retrospective stability. [Full comparison](outputs/sharpe_study/comparison.csv) · [Daily portfolio returns](outputs/sharpe_study/daily.csv)

### Financing announcements

A separate case study models selling short at the first regular open after a financing release and covering at that session’s close. Each side incurs 5 bps on traded value.

| Iovance Biotherapeutics release | Entry date | Open | Close | Net short return |
|---|---|---:|---:|---:|
| Proposed offering | 11 Jul 2023 | $7.82 | $7.93 | −1.51% |
| Pricing announcement | 20 Feb 2024 | $11.65 | $12.03 | −3.36% |

The mean was **−2.435% per trade**. Two selected disclosures from one issuer provide too little information to estimate an annualized strategy Sharpe. The pilot assumes short availability and omits locate fees, borrowing costs and market impact. [Release timestamps and sources](data/financing_pilot/events.csv) · [Trade ledger](outputs/financing_short_pilot/events.csv)

## Reproduce the research

Run the commands from the repository root. The examples use PowerShell and an isolated Python environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

### 1. Verify the pipeline offline

```powershell
python main.py --mode synthetic --tag planted --quick
python main.py --mode synthetic --passthrough 0 --tag null --quick
python financing_short.py --demo
```

The two simulations share market noise and customer events. The planted simulation adds supplier drift. The null simulation sets that effect to zero. Compare `outputs/synthetic_planted/report.html` with `outputs/synthetic_null/report.html`. The demo uses fictional financing events. Omit `--quick` for the full bootstrap and permutation counts.

### 2. Rerun the archived experiments

These commands use fixed local snapshots. The original six-pair estimates are documented in the paper and require the original reviewed inputs and execution assumptions for exact replication.

```powershell
python main.py --mode real --tag archive_replay --skip-download
python sharpe_study.py
python financing_short.py --pilot
```

| Run | Required local inputs | Main output |
|---|---|---|
| Supplier replay | `outputs/real_archive_replay/data/dataset.pkl` and price windows in `outputs/real_reconciliation/` | `outputs/real_archive_replay/report.html` |
| Portfolio comparison | Same archive plus `data/customer_marks/` | `outputs/sharpe_study/comparison.csv` |
| Financing pilot | `data/financing_pilot/events.csv` and `iova_chart.json` | `outputs/financing_short_pilot/events.csv` |

If the replay directory is missing, restore the dataset from the frozen snapshot before running the first two commands. The separate price windows are still required.

```powershell
New-Item -ItemType Directory -Force outputs/real_archive_replay/data
Copy-Item baseline_v1/replay/outputs/real/data/dataset.pkl outputs/real_archive_replay/data/dataset.pkl
```

<details>
<summary><strong>Build a fresh dataset and audit execution</strong></summary>

Set `UA` in [data_ingestion.py](data_ingestion.py) to your organization and contact email for SEC requests. The first run needs internet access for filings, prices, factors and language models.

```powershell
python -m spacy download en_core_web_sm
python main.py --mode real
python main.py --mode real --skip-download
python main.py --mode real --skip-download --audit-only
```

The fresh run writes `outputs/real/data/dataset.pkl`. Coverage depends on issuer resolution, filing availability and price history. Sparse links can leave too few active suppliers to form the benchmark.

The audit exports positions, trades, daily returns, tail-day attribution and calendar-year folds under `outputs/real/audit/`. Add `--supplier-membership PATH` for historical eligibility or `--price-evidence PATH` for verified price windows. See [membership rules](universe.py) and [price reconciliation](price_evidence.py).

</details>

<details>
<summary><strong>Evaluate directional strategies and annual selection</strong></summary>

```powershell
python hypotheses.py --mode synthetic
python hypotheses.py --mode real
```

Real mode requires the standard real cache. After four calendar years, the selector chooses the highest positive training Sharpe among seven rules, holding cash if none qualifies. One continuous ledger accounts for strategy switches. Inspect `annual_selections.csv`, `walk_forward_daily.csv` and `walk_forward_metrics.csv` inside the run’s `hypotheses/` directory.

</details>

<details>
<summary><strong>Supply a new financing event sample</strong></summary>

Replace the paths with your exports. See the example [events](examples/financing_short/events.csv) and [bars](examples/financing_short/bars.csv) for the schemas.

```powershell
python financing_short.py --events financing_events.csv --bars issuer_bars.csv
```

Use timezone-qualified timestamps. Supply each issuer’s first public disclosure time and regular-session opening and closing prices on the same adjustment basis. Include at least one bar for every exchange session from before the first disclosure through the session following the last disclosure. Missing sessions can move simulated entries. The ledger records duplicate entries, missing bars and out-of-window events.

</details>

## Code map

| Component | Implementation |
|---|---|
| Orchestration and research settings | [main.py](main.py), [config.py](config.py) |
| Data ingestion and relationship extraction | [data_ingestion.py](data_ingestion.py), [nlp_pipeline.py](nlp_pipeline.py), [reviewed_relationships.py](reviewed_relationships.py) |
| Synthetic controls and event signals | [synthetic.py](synthetic.py), [signals.py](signals.py) |
| Portfolio construction and execution | [portfolio.py](portfolio.py), [audit.py](audit.py) |
| Statistical tests and validation | [research.py](research.py), [analytics.py](analytics.py), [validation.py](validation.py) |
| Strategy comparisons | [hypotheses.py](hypotheses.py), [sharpe_study.py](sharpe_study.py), [financing_short.py](financing_short.py) |
| Figures, reporting and regression tests | [visuals.py](visuals.py), [report.py](report.py), [tests](tests/) |

## Interpretation and limitations

The paper’s reviewed network covers six pairs across 30 filings. The broader archive contains known issuer-matching errors. A fixed customer list introduces survivorship bias, and date-only earnings records limit the precision of announcement timing. The comparison across 21 variants also creates selection bias.

A prospective test would freeze the portfolio rules, use historically eligible constituents, verify relationships against contemporaneous disclosures and evaluate performance on newly observed returns. The [original research proposal](R4.md), [correction history](BUGS_FIXED.md) and [frozen baseline](baseline_v1/reported_baseline.md) document how the specification evolved.
