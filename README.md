# HMM Regime Switching

A **Hidden Markov Model** that detects market regimes in weekly SPY returns and uses the predicted
regime to split the portfolio between SPY (equities) and GLD (gold), tested walk-forward. Written for a BSIC article.

## How it works

```mermaid
flowchart LR
    D["SPY.csv · GLD.csv<br/>daily prices"] --> W["Weekly log returns<br/>(Friday close)"]
    W --> T["Training window<br/>last 104 weeks of SPY returns"]
    T --> S["StandardScaler"]
    S --> H["GaussianHMM<br/>2 hidden states"]
    H --> R["Next-week state probabilities<br/>π_t · transition matrix"]
    R --> A["Allocation<br/>GLD weight = P(state flagged high-risk)<br/>SPY weight = 1 − GLD weight"]
    A --> B["Strategy return"]
    B -->|"roll forward 1 week"| T
    B --> O["hmm_weighted_results.csv<br/>equity curve vs SPY / GLD"]
```

## Repository structure

```
.
├── strat1.ipynb               # walk-forward HMM strategy
├── StratTommi.ipynb           # variant of the strategy
├── SPY.csv, GLD.csv           # price data
└── hmm_weighted_results.csv   # weekly results of the weighted strategy
```

## Run

```bash
pip install pandas numpy matplotlib scikit-learn hmmlearn
jupyter notebook strat1.ipynb
```
Set `OMP_NUM_THREADS=1` (done in the first cell) to keep `hmmlearn` stable inside the loop, and
point the data paths to `SPY.csv` / `GLD.csv` in this folder.
