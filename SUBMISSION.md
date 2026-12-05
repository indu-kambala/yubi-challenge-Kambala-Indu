**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Kambala Indu  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** [GitHub Repository URL]  
**Target Commit Hash:** [Target Commit SHA]

## 1. Problem Definition
Automated market makers earn the bid-ask spread from two-way flow while defending against **adverse selection** from informed traders, price jumps, and spoofed order books. The objective is a deterministic agent ("GlassBox Market Maker") that quotes profitably in normal flow, adapts to toxic regimes without accessing hidden simulator state, enforces hard risk invariants, and explains every quote from live math.

## 2. Solution Approach with Use Case
User workflow:
1. Run `make run` (or `docker run --rm glassbox-mm`) to execute 27 automated tests and a 30-seed comparison against fixed-spread and never-quote baselines.
2. Inspect per-tick `QuoteExplanation` records (CLI/trace logs) to verify exact fair value, volatility, skew, toxicity adjustments, and risk overrides behind every bid/ask.
3. Swap `SimulatorAdapter` (`src/adapter.py`) for any live/tournament API without changing agent code.

**Trade-Off:** When 1-tick volatility exceeds noise-trader dispersion, continuous quoting loses EV. GlassBox prioritizes capital preservation by halting new passive quotes above `0.0011` public volatility while safely unwinding open inventory.

## 3. User Interface Design
Implemented as a deterministic CLI benchmark and per-tick `QuoteExplanation` audit interface (`src/explain.py`). Each quote emits a one-line human reason plus exact numeric terms (`fair_value`, `vol_half_spread`, `inventory_adjustment`, `bid/ask_toxicity_adj`, `risk_override`, `final_bid`, `final_ask`) that mathematically reconstruct the output quotes.

## 4. System Architecture & Technical Approach
- **Adapter Boundary (`src/adapter.py`, `src/types.py`):** Exposes only public `MarketSnapshot` and `FillEvent` to `MarketAgent`.
- **Fair Value (`src/agents/glassbox.py`):** Huber-clipped EWMA ($\alpha=0.95$, clip $\pm 2.5\sigma_\$$) tracks real moves while damping 1-tick spoof spikes.
- **Volatility Spread:** EWMA return variance ($\lambda=0.08$) sets $h_{\text{vol}} = \max(0.05, 1.40\,\sigma_\$)$.
- **Avellaneda-Stoikov Skew:** Reservation price $r_t = \hat{S}_t - q_t \gamma \sigma_{\text{eff}}^2 \tau$ ($\gamma=0.70, \tau=2.0$, clamped $\pm 0.35$) mean-reverts inventory.
- **Asymmetric Toxicity Defense:** Tracks 5-tick post-fill adverse markouts and same-side fill streaks ($T_t \in [0,1]$), widening and shrinking **only the risk-increasing side** (`bid` when long, `ask` when short) so toxic inventory unwinds quickly.
- **Primitives:** $O(1)$ scalar state and bounded pending-markout list in pure Python 3.11 stdlib yield microsecond latency with zero external runtime dependencies.

## 5. Invariants, Concurrency & Edge Conditions
Enforced by `RiskManager` (`src/risk.py`) and `AccountingLedger` (`src/ledger.py`), proven by 27 `pytest` cases:
- **Inventory Cap:** `bid_size <= max_inv - q`, `ask_size <= max_inv + q` guarantees $|q| \le 8.0$ even on 100% fills.
- **Reduce-Only Kill Switch:** Latches at `loss >= 40` or `drawdown >= 40`, allowing only size-capped (`<= |q|`) unwinds that never increase or flip position.
- **No Crossed Quotes & Accounting:** Enforces `bid < ask`, deduplicates `fill_id`, and reconciles `cash + q * mark == equity` after every fill (PnL decomposition error `<= 1.5e-11`).
- **Bad Data Shield:** Rejects `NaN`/`Inf`/non-positive prices, crossed books, out-of-order sequences, and stale gaps (`dt > 5s`).

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on **100 unseen seeds (`12000–12099`)**, 2,000 ticks/episode, Python 3.11.11 (`Sharpe(ep) = mean(dPnL)/stdev(dPnL)`, unannualized):

- **Calm (`vol=0.0004, inf=0.08`):** Baseline `+17.97 ± 35.64` (`CI ±6.98`, `MaxDD=37.62`, `neg=28/100`) vs. GlassBox **`+21.34 ± 2.43`** (`CI ±0.48`, `Sharpe=+0.1968`, `MaxDD=1.06`, `neg=0/100`).
- **Normal (`vol=0.0008, inf=0.15`):** Baseline `-17.23 ± 114.87` (`CI ±22.52`, `MaxDD=122.19`, `neg=54/100`) vs. GlassBox **`+7.84 ± 5.55`** (`CI ±1.09`, `Sharpe=+0.0430`, `MaxDD=4.31`, `neg=9/100`, paired `vsBase +25.07 ± 22.53`).
- **Harsh (`vol=0.0015, inf=0.22`):** Baseline `-121.99 ± 211.02` (`CI ±41.36`, `MaxDD=285.97`, `neg=74/100`) vs. GlassBox **`-0.01 ± 1.08`** (`CI ±0.21`, `Sharpe=+0.0068`, `MaxDD=0.67`, `fills=3.8`, `neg=35/100`, halts passive risk above `0.0011` vol).
- **Ablations (`12000–12099`):** In Normal, disabling toxicity drops PnL `+7.84 → +3.35` (`MaxDD 4.31 → 10.12`); disabling vol scaling drops PnL to `+4.21`; disabling skew raises `MaxDD` to `7.04`. In Harsh, disabling extreme-vol halt drops PnL `-0.01 → -9.84` (`MaxDD 0.67 → 15.16`).
- **Latency/Throughput (`Normal`):** `p50=28.7 us`, `p99=219.7 us`, `15,100 ticks/sec`.

## 7. Trade-Offs & Scalability Limits
- **Trade-Off:** Pausing in Harsh (`3.8` fills/ep) forfeits occasional calm rebates to avoid `-121.99` Baseline pick-off losses. Pure Python scalar math prioritizes reproducibility over C-level throughput.
- **10× Scale Bottlenecks:** `StepTrace` retention scales $O(N)$ in memory; single-threaded Python `on_snapshot` saturates around ~15k–30k ticks/s. **Fix:** Ring-buffer trace streaming, Cython/Rust EWMA+risk kernel, and async logging.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Antigravity coding assistant (scaffolding, simulator, risk/explainability modules, tests).
- **Real Flaw Caught & Fixed:** Phase 3 AI-generated toxicity defense initially shrank sizes and widened spreads **symmetrically** on both sides (`bid_size = ask_size = 0.25`) after toxic fills, trapping losing inventory (`-13.74` inventory loss in Harsh dev runs). Diagnosed via exact 4-way PnL decomposition on dev seeds `1000–1099` and fixed with asymmetric unwind protection (`bid` restricted when long, `ask` kept full-size to exit).
