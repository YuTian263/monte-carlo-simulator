# Monte Carlo Stock Price Simulator

A Geometric Brownian Motion (GBM) simulator built from scratch in Python — derived term by term from first principles, validated against closed-form theory, stress-tested for sensitivity to its own assumptions, and backtested against real historical prices.

Built as a deliberate, deep dive into the statistics behind quantitative finance — not just a working script, but a project meant to demonstrate understanding of *why* the model works, where it breaks, and how confident its outputs actually are.

## Highlights

- Derived and implemented the GBM formula from the ground up, including the convexity correction (−½σ²) and why it's necessary
- Validated the simulator's output against exact closed-form theory (mean, median, standard deviation)
- Computed percentiles, probability queries, and Value at Risk (VaR) from simulated outcomes
- Ran a volatility sensitivity analysis and found a genuinely interesting result: **mean is completely insensitive to σ, while VaR and spread scale dramatically with it**
- Backtested against real AAPL price history using a proper train/test split — and found the model passed its own 90% confidence check, while also surfacing a real limitation in the process (see [Key Insight](#key-insight-passing-≠-precise))

## The Model

Stock prices are simulated using Geometric Brownian Motion:

```
S(t+dt) = S(t) · exp[ (μ − ½σ²)·dt + σ·√dt·Z ]
```

Where:

| Symbol | Meaning |
|---|---|
| `S(t)` | Price at the current step |
| `μ` | Annualized drift (expected return) |
| `σ` | Annualized volatility |
| `dt` | Size of one time step (e.g. 1/252 for one trading day) |
| `Z` | A fresh standard normal random draw, independent at every step |

The `−½σ²` term corrects a subtle bias: exponentiating symmetric random outcomes (e.g. +10%/−10%) produces an *upward*-skewed average, not a neutral one. Subtracting half the variance cancels that bias so simulated growth matches μ exactly, on average.

This produces a **log-normal** distribution of prices — right-skewed, with a hard floor at $0 and unlimited upside — the correct shape for an asset that can't go negative.

## Project Structure

| File | Purpose |
|---|---|
| `simulator.py` | Core engine — `simulate_gbm()`, vectorized over all simulations and time steps |
| `analysis.py` | Percentiles, probability queries, and Value at Risk from a single simulation run |
| `sensitivity.py` | Sensitivity analysis — how the output distribution shifts as σ (and μ) change |
| `convergence.py` | Validates that the simulated mean converges to the theoretical mean as n_sim grows |
| `backtest.py` | Pulls real historical prices via `yfinance`, computes real μ/σ, and checks the simulation against what actually happened |

## Setup

```bash
pip install numpy matplotlib pandas yfinance
python simulator.py
```

Each file can also be run independently (`python analysis.py`, `python sensitivity.py`, etc.) — every script has its own `main()`.

## Results

### 1. Simulating price paths

Base case: S0=$100, μ=8%, σ=20%, T=1 year, 1,000 simulated paths, seed=42.

| Metric | Simulated (n=1,000) | Analytical (closed-form) |
|---|---|---|
| Mean final price | $108.40 | $108.33 |
| Median final price | $106.58 | $106.18 |
| Std deviation | $22.10 | $21.89 |

The simulated values track the exact closed-form GBM formulas (`mean = S0·e^(μT)`, `median = S0·e^((μ−½σ²)T)`) closely — confirming the implementation is correct, not just plausible-looking.

Note mean ≠ median: the mean sits above the median because of the log-normal skew — a handful of high-outlier paths pull the *average* up more than the *typical* outcome. This isn't noise; it's the direct, exact fingerprint of `−½σ²` showing up again at the level of the full distribution.

### 2. Reading the distribution: percentiles and Value at Risk

Using the same base case, the closed-form log-normal quantiles give:

| Percentile | Price |
|---|---|
| 5th | ≈ $76 |
| 50th (median) | ≈ $106 |
| 95th | ≈ $148 |

**Value at Risk (95% confidence):** `VaR = S0 − 5th percentile ≈ $24` — in 95% of simulated outcomes, the loss over the year stays under $24 (24% of S0). VaR deliberately excludes the worst 5% tail; it's a "bad but plausible" threshold, not a worst-case figure.

### 3. Volatility sensitivity analysis

Holding S0, μ, and T fixed, varying only σ:

| σ | Mean | Median | Std dev | VaR (95%) |
|---|---|---|---|---|
| 0.10 | $108.33 | $107.79 | $10.86 | $8.60 |
| 0.20 | $108.33 | $106.18 | $21.89 | $23.60 |
| 0.40 | $108.33 | $100.00 | $45.12 | $48.20 |

**Key finding:** mean final price is controlled entirely by μ — mathematically, `E[price] = S0·e^(μT)` contains no σ term at all, so volatility has *zero* effect on the expected outcome. Risk, however, is dominated by σ: quadrupling σ (0.10 → 0.40) roughly quintuples both the spread and the 95% VaR. In short — **μ tells you where the distribution centers; σ tells you how much to worry.**

At σ=0.40, the median shows *zero* growth despite an 8% positive drift — a direct, visible consequence of the `−½σ²` correction dominating at high volatility.

### 4. Convergence

Running the same simulation at increasing `n_sim` (10 → 100,000) shows the simulated mean wobbling significantly at low sample counts, then settling in and closely tracking the theoretical mean by ~10,000+ simulations — the law of large numbers, directly observed rather than assumed. This justifies the choice of `n_sim=1,000` for everyday use: well past the point of high wobble, without unnecessary computation.

### 5. Backtest against real data (AAPL)

Trained on AAPL's actual 2023 daily prices (computing real μ and σ from log returns), then simulated forward one year and compared against the real 2024 closing price:

```
Real final price:            $248.62
Simulated range (5th–95th):  $209.38 – $404.71
Simulated median:            $291.27
Inside model's 90% range?    True
```

The real outcome fell inside the model's 90% confidence range — a pass.

#### Key insight: passing ≠ precise

The real price landed *below* the simulated median, not near it. The training window (2023) was an unusually strong year for AAPL, which fed the model an optimistically high μ — and GBM has no mechanism to know that growth rate might not continue. The result: a technically correct backtest that also exposes GBM's core weakness in practice — it assumes whatever drift you feed it holds forever, with no sense of mean reversion or regime change.

## Model Assumptions and Limitations

GBM assumes:

- Constant μ and σ for the entire simulation period
- Log returns are normally distributed
- Each day's random shock is independent of every other day's
- Continuous price movement — no jumps or gaps

Where real markets break these assumptions:

- **Fat tails** — extreme days happen more often than a normal distribution predicts
- **Volatility clustering** — calm and turbulent periods persist rather than resetting daily (this is what GARCH models are built to capture)
- **Jumps** — earnings surprises and crises cause sudden, discontinuous price gaps (addressed by jump-diffusion models, e.g. Merton's)
- **Mean reversion** — some assets drift back toward a long-run average rather than wandering freely, which GBM cannot represent

None of this makes GBM useless — it's a deliberately simple starting point, wrong in specific, well-understood, and nameable ways.

## Future Work

- **Interactive live simulator** — a Streamlit app exposing S0, μ, σ, and T as sliders, redrawing the simulated fan and distribution in real time
- **GARCH volatility modeling** — replacing GBM's fixed σ with a volatility process that updates based on recent price shocks
- **Multi-stock backtesting** — running the train/test backtest across many tickers and time periods to measure calibration (does the real price fall inside the 90% range roughly 90% of the time, across many independent tests?)

## Motivation

Built as a structured, from-scratch deep dive into the statistics underlying quantitative finance — prioritizing understanding *why* each piece of the model works over simply producing a working script.
