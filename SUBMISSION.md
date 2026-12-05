**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Kambala Indu  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE7447  
**GitHub Repository Link:** https://github.com/indu-kambala/yubi-challenge-Kambala-Indu  
**Target Commit Hash:** 408a93537d9e147558b08b24c125e4d5c115d039

## 1. Problem Definition
Automated market makers earn spread from two-way flow while defending against **adverse selection** from informed traders, price jumps, and spoofed order books. The goal is a deterministic agent ("GlassBox Market Maker") that quotes profitably under normal flow, adapts to toxic regimes without seeing hidden simulator state, enforces hard risk invariants, and explains every quote from live math.

## 2. Solution Approach with Use Case
User workflow:
1. Run `make run` (or `docker run --rm glassbox-mm`) to execute 30 automated tests and a 30-seed multi-regime comparison.
2. Run `make dashboard` (`http://127.0.0.1:8080`) to replay synchronized GlassBox vs. Baseline sessions, click any tick to inspect exact quote arithmetic, and inject adversarial attacks (`JUMP`, `MOMENTUM`, `SPOOF`).
3. Swap `SimulatorAdapter` (`src/adapter.py`) for any live/tournament feed without modifying agent logic.

**Trade-Off:** When 1-tick volatility exceeds noise dispersion, continuous quoting loses EV. GlassBox halts new passive quotes above `0.0011` public volatility while safely unwinding open inventory.

## 3. User Interface Design
Built in `src/dashboard/` (stdlib `ThreadingHTTPServer` + HTML5 Canvas, zero external dependencies). Displays side-by-side GlassBox vs. Baseline price, quotes, fills, inventory, and PnL charts, a timeline scrubber, a live "Attack Both Bots" trigger, and a click-to-inspect breakdown reproducing `final_bid`/`final_ask` from exact logged terms.

## 4. System Architecture & Technical Approach
- **Adapter Boundary (`src/adapter.py`, `src/types.py`):** Exposes only public `MarketSnapshot` and `FillEvent`.
- **Fair Value (`src/agents/glassbox.py`):** Huber-clipped EWMA ($\alpha=0.95$, clip $\pm 2.5\sigma_{usd}$) tracks diffusion while damping 1-tick spoof spikes.
- **Volatility Spread:** EWMA return variance ($\lambda=0.08$) sets $h_{\text{vol}} = \max(0.05, 1.40\,\sigma_{usd})$.
- **Avellaneda-Stoikov Skew:** Reservation price $r_t = \hat{S}_t - q_t \gamma \sigma_{\text{eff}}^2 \tau$ ($\gamma=0.70, \tau=2.0$, clamped $\pm 0.35$) mean-reverts inventory.
- **Asymmetric Toxicity Defense:** Tracks 5-tick post-fill adverse markouts and fill streaks ($T_t \in [0,1]$), widening and shrinking **only the risk-increasing side** so toxic inventory unwinds fast.
- **Primitives:** $O(1)$ scalar state in pure Python 3.11 stdlib yields microsecond latency with zero runtime dependencies.

## 5. Invariants, Concurrency & Edge Conditions
Enforced by `RiskManager` (`src/risk.py`) and `AccountingLedger` (`src/ledger.py`), verified by 30 `pytest` cases:
- **Inventory Cap:** `bid_size <= max_inv - q`, `ask_size <= max_inv + q` guarantees $|q| \le 8.0$ even on 100% fills.
- **Reduce-Only Kill Switch:** Latches at `loss >= 40` or `drawdown >= 40`, allowing only size-capped (`<= |q|`) unwinds that never increase or flip position.
- **No Crossed Quotes & Accounting:** Enforces `bid < ask`, deduplicates `fill_id`, reconciles `cash + q * mark == equity` after every fill (decomposition error `<= 1.2e-11`).
- **Bad Data Shield:** Rejects `NaN`/`Inf`/non-positive prices, crossed books, out-of-order sequences, and stale gaps (`dt > 5s`).

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on **100 unseen seeds (`20000–20099`)**, 2,000 ticks/episode, Python 3.11/3.12 (`Sharpe(ep) = mean(dPnL)/stdev(dPnL)`, unannualized):

- **Calm (`vol=0.0004, inf=0.08`):** Baseline `+20.26 ± 38.10` (`CI ±7.47`, `MaxDD=37.44`, `neg=28/100`) vs. GlassBox **`+20.93 ± 2.21`** (`CI ±0.43`, `Sharpe=+0.1908`, `MaxDD=1.15`, `neg=0/100`).
- **Normal (`vol=0.0008, inf=0.15`):** Baseline `-12.54 ± 96.69` (`CI ±18.95`, `MaxDD=110.20`, `neg=51/100`) vs. GlassBox **`+7.22 ± 4.36`** (`CI ±0.85`, `Sharpe=+0.0376`, `MaxDD=4.13`, `neg=3/100`, paired `vsBase +19.76 ± 18.85`).
- **Harsh (`vol=0.0015, inf=0.22`):** Baseline `-83.59 ± 246.79` (`CI ±48.37`, `MaxDD=282.01`, `neg=63/100`) vs. GlassBox **`-0.25 ± 0.96`** (`CI ±0.19`, `Sharpe=-0.0008`, `MaxDD=0.81`, `fills=4.0`, `neg=50/100`, halts passive risk above `0.0011` vol).
- **Ablations (`20000–20099`):** In Normal, disabling toxicity drops PnL `+7.22 → +3.53` (`MaxDD 4.13 → 10.24`); disabling vol scaling drops PnL to `+3.54`; disabling skew raises `MaxDD` to `7.41`. In Harsh, disabling extreme-vol halt drops PnL `-0.25 → -11.44` (`MaxDD 0.81 → 16.15`).
- **Latency/Throughput (`Normal`):** `p50=18.6 us`, `p99=76.2 us`, `23,396 ticks/s` (vs. `~7–8 us` in Phase 3 due to eager `7.53 us` explanation formatting, `1.57 us` validation, and frozen-dataclass allocations).

## 7. Trade-Offs & Scalability Limits
- **Trade-Off:** Pausing in Harsh (`4.0` fills/ep) gives up trading opportunities to avoid `-83.59` Baseline pick-off losses. Pure Python scalar math favors reproducibility over C speed.
- **10× Scale Bottlenecks:** Eager per-tick f-string formatting (`7.53 us`), frozen-dataclass allocations, and $O(N)$ `StepTrace` retention. **Fix:** Lazy explanation formatting, `__slots__` structs, ring-buffer traces, and Cython/Rust EWMA+risk kernel.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Antigravity coding assistant (scaffolding, simulator, risk/explainability modules, dashboard, tests).
- **Real Flaws Fixed:** (1) Phase 3 AI-generated toxicity defense shrank sizes **symmetrically** (`0.25`), trapping losing inventory (`-13.74` Harsh dev loss); fixed with asymmetric unwind protection. (2) Simulator conditional tape print shared `_rng` with fair price, desynchronizing dual-bot replay; fixed by splitting `_price_rng` and `_flow_rng`.
