**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Kambala Indu  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** [GitHub Repository URL]  
**Target Commit Hash:** [Target Commit SHA]

## 1. Problem Definition
Automated market makers earn spread from two-way flow while defending against **adverse selection** from informed traders, price jumps, and spoofed order books. The goal is a deterministic agent ("GlassBox Market Maker") that quotes profitably under normal flow, adapts to toxic regimes without seeing hidden simulator state, enforces hard risk invariants, and explains every quote from live math.

## 2. Solution Approach with Use Case
User workflow:
1. Run `make run` (or `docker run --rm glassbox-mm`) to run 30 automated tests and a 30-seed multi-regime comparison.
2. Run `make dashboard` (`http://127.0.0.1:8080`) to replay synchronized GlassBox vs. Baseline sessions, click any tick to inspect exact quote arithmetic, and inject adversarial attacks (`JUMP`, `MOMENTUM`, `SPOOF`).
3. Swap `SimulatorAdapter` (`src/adapter.py`) for any live/tournament feed without modifying agent logic.

**Trade-Off:** When 1-tick volatility exceeds noise dispersion, continuous quoting loses EV. GlassBox halts new passive quotes above `0.0011` public volatility while safely unwinding open inventory.

## 3. User Interface Design
Built in `src/dashboard/` (stdlib `ThreadingHTTPServer` + HTML5 Canvas, zero external dependencies). Displays side-by-side GlassBox vs. Baseline price, quotes, fills, inventory, and PnL charts, a timeline scrubber, a live "Attack Both Bots" trigger, and a click-to-inspect breakdown reproducing `final_bid`/`final_ask` from exact logged terms.

## 4. System Architecture & Technical Approach
- **Adapter Boundary (`src/adapter.py`, `src/types.py`):** Exposes only public `MarketSnapshot` and `FillEvent`.
- **Fair Value (`src/agents/glassbox.py`):** Huber-clipped EWMA ($\alpha=0.95$, clip $\pm 2.5\sigma_\$$) tracks diffusion while damping 1-tick spoof spikes.
- **Volatility Spread:** EWMA return variance ($\lambda=0.08$) sets $h_{\text{vol}} = \max(0.05, 1.40\,\sigma_\$)$.
- **Avellaneda-Stoikov Skew:** Reservation price $r_t = \hat{S}_t - q_t \gamma \sigma_{\text{eff}}^2 \tau$ ($\gamma=0.70, \tau=2.0$, clamped $\pm 0.35$) mean-reverts inventory.
- **Asymmetric Toxicity Defense:** Tracks 5-tick post-fill adverse markouts and fill streaks ($T_t \in [0,1]$), widening and shrinking **only the risk-increasing side** so toxic inventory unwinds fast.
- **Primitives:** $O(1)$ scalar state in pure Python 3.11 stdlib yields microsecond latency with zero runtime dependencies.

## 5. Invariants, Concurrency & Edge Conditions
Enforced by `RiskManager` (`src/risk.py`) and `AccountingLedger` (`src/ledger.py`), verified by 30 `pytest` cases:
- **Inventory Cap:** `bid_size <= max_inv - q`, `ask_size <= max_inv + q` guarantees $|q| \le 8.0$ even on 100% fills.
- **Reduce-Only Kill Switch:** Latches at `loss >= 40` or `drawdown >= 40`, allowing only size-capped (`<= |q|`) unwinds that never increase or flip position.
- **No Crossed Quotes & Accounting:** Enforces `bid < ask`, deduplicates `fill_id`, reconciles `cash + q * mark == equity` after every fill (decomposition error `<= 5.2e-12`).
- **Bad Data Shield:** Rejects `NaN`/`Inf`/non-positive prices, crossed books, out-of-order sequences, and stale gaps (`dt > 5s`).

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on **100 unseen seeds (`12000–12099`)**, 2,000 ticks/episode, Python 3.11/3.12 (`Sharpe(ep) = mean(dPnL)/stdev(dPnL)`, unannualized):

- **Calm (`vol=0.0004, inf=0.08`):** Baseline `+31.60 ± 30.57` (`CI ±5.99`, `MaxDD=31.14`, `neg=11/100`) vs. GlassBox **`+21.36 ± 2.25`** (`CI ±0.44`, `Sharpe=+0.1954`, `MaxDD=1.11`, `neg=0/100`).
- **Normal (`vol=0.0008, inf=0.15`):** Baseline `-22.66 ± 108.21` (`CI ±21.21`, `MaxDD=117.57`, `neg=50/100`) vs. GlassBox **`+7.69 ± 4.97`** (`CI ±0.97`, `Sharpe=+0.0428`, `MaxDD=3.89`, `neg=8/100`, paired `vsBase +30.35 ± 21.16`).
- **Harsh (`vol=0.0015, inf=0.22`):** Baseline `-77.55 ± 219.72` (`CI ±43.06`, `MaxDD=268.57`, `neg=65/100`) vs. GlassBox **`-0.25 ± 0.73`** (`CI ±0.14`, `Sharpe=-0.0035`, `MaxDD=0.80`, `fills=3.8`, `neg=52/100`, halts passive risk above `0.0011` vol).
- **Ablations (`12000–12099`):** In Normal, disabling toxicity drops PnL `+7.69 → +5.00` (`MaxDD 3.89 → 9.85`); disabling vol scaling drops PnL to `+3.95`; disabling skew raises `MaxDD` to `6.86`. In Harsh, disabling extreme-vol halt drops PnL `-0.25 → -11.80` (`MaxDD 0.80 → 16.24`).
- **Latency/Throughput (`Normal`):** `p50=29.4 us`, `p99=196.2 us`, `14,435 ticks/s` (mean `26.4 us` decision-only vs. `~7–8 us` in Phase 3 due to eager `7.53 us` explanation formatting, `1.57 us` input validation, and frozen-dataclass allocations).

## 7. Trade-Offs & Scalability Limits
- **Trade-Off:** Pausing in Harsh (`3.8` fills/ep) sacrifices calm rebates to avoid `-77.55` Baseline pick-off losses. Pure Python scalar math favors reproducibility over C speed.
- **10× Scale Bottlenecks:** Eager per-tick f-string formatting (`7.53 us`), frozen-dataclass allocations, and $O(N)$ `StepTrace` retention. **Fix:** Lazy explanation string formatting, `__slots__` structs, ring-buffer traces, and Cython/Rust EWMA+risk kernel.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Antigravity coding assistant (scaffolding, simulator, risk/explainability modules, dashboard, tests).
- **Real Flaws Fixed:** (1) Phase 3 AI-generated toxicity defense shrank sizes **symmetrically** (`0.25`), trapping losing inventory (`-13.74` Harsh dev loss); fixed with asymmetric unwind protection. (2) Simulator conditional tape print shared `_rng` with fair price, desynchronizing dual-bot replay; fixed by splitting `_price_rng` and `_flow_rng`.
