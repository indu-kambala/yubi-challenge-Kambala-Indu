# GlassBox Market Maker (`yubi-challenge-Kambala-Indu`)

**Problem 3: Adversarial Market-Making Agent** — An automated market-making agent that quotes adaptively against adverse selection, toxic order flow, momentum/spoof bursts, and price jumps, enforces hard risk invariants, explains every decision from its live arithmetic, and provides an interactive side-by-side replay & attack dashboard.

## Architecture & Execution Flow

```text
AdversarialMarketSimulator (hidden true value V_t, normal/informed/momentum/spoof flow)
        │  exposes ONLY public MarketSnapshot + FillEvent
        ▼
MarketAdapter (src/adapter.py)  <── swap point for any live/tournament API
        │
        ▼
GlassBoxAgent (src/agents/glassbox.py)
  ├─► RiskManager.validate_snapshot (src/risk.py): seq/stale/NaN/crossed-book shield
  ├─► Huber-clipped EWMA Fair Value + EWMA Volatility + Regime Vol
  ├─► Avellaneda-Stoikov Inventory Skew + Asymmetric Markout Toxicity Defense
  ├─► RiskManager.enforce: reduce-only kill switch, extreme-vol halt/unwind, inventory cap, bid < ask
  └─► QuoteExplanation (src/explain.py): exact logged terms reproducing final bid/ask
        │
        ▼
AccountingLedger (src/ledger.py) & Engine (src/engine.py) ──► Dashboard (src/dashboard/server.py)
```

## Repository Layout

- `src/types.py`, `src/adapter.py` — Public data contracts and exchange adapter interface.
- `src/simulator.py` — Seeded adversarial market simulator with decoupled `_price_rng` and `_flow_rng` streams.
- `src/ledger.py`, `src/engine.py` — Double-entry cash/inventory/equity ledger, exact 4-way PnL decomposition, and episode runner.
- `src/agents/baseline.py` — `BaselineFixedSpreadAgent` and `NeverQuoteAgent`.
- `src/agents/glassbox.py` — `GlassBoxAgent` combining clipped EWMA fair value, volatility spread, Avellaneda-Stoikov skew, and asymmetric post-fill markout toxicity.
- `src/risk.py` — Hard inventory caps, reduce-only kill switch, public-volatility throttle/halt, and bad-data shield.
- `src/explain.py` — Per-quote `QuoteExplanation` and arithmetic reconstruction check.
- `src/dashboard/` — Local Replay & Attack Lab (`server.py`, `index.html`) showing side-by-side GlassBox vs. Baseline price, quotes, fills, inventory, PnL, click-to-inspect explanations, and live attack injection.
- `src/cli.py`, `src/eval.py`, `src/investigate.py` — End-to-end sample runner, 100-seed ablation benchmark (`20000–20099`), and PnL diagnostics.
- `tests/` — 30 unit, invariant, edge-case, and dashboard tests.

## Run Commands

### 1. One-command `make run` (30 tests + 30-seed sample comparison, finishes on its own < 3 min)
```bash
make run
```
Other Make targets:
- `make test` — Run all 30 unit, invariant, edge-case, and dashboard tests (`pytest -v`).
- `make eval` — Run the full 100-seed out-of-sample evaluation & ablation suite (`20000–20099`).
- `make dashboard` — Start the interactive Replay & Attack Dashboard at `http://127.0.0.1:8080`.

### 2. Docker (Python 3.11.11, strictly pinned in `requirements.txt`)
```bash
docker build -t glassbox-mm .
docker run --rm glassbox-mm
docker run --rm glassbox-mm python -m pytest -v
```

### 3. Direct Python (Windows / Linux without `make`)
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -v
.venv\Scripts\python -m src.cli
.venv\Scripts\python -m src.dashboard.server
```

## Notes on Market Behavior & Latency
- Agents see only public top-of-book/trade snapshots and their own fills.
- On 100 unseen seeds (`20000–20099`), GlassBox achieves `+20.93 +/- 2.21` (`0/100` negative) in **Calm** and `+7.22 +/- 4.36` (`3/100` negative, vs. Baseline `-12.54 +/- 96.69`) in **Normal**.
- In **Harsh** (`volatility=0.0015/tick`, larger than normal-trader dispersion `$0.12`, plus `22%` informed flow), GlassBox's public extreme-volatility halt stops opening new passive risk once smoothed public volatility reaches `0.0011` (`4.0` fills/episode, `-0.25 +/- 0.96` PnL vs. Baseline `-83.59 +/- 246.79`).
- Decision latency on `20000–20099` (`Normal`) is `18.6 us` p50 / `76.2 us` p99 (`23,396 ticks/sec`), up from `~7–8 us` in Phase 3 due to eager per-tick `QuoteExplanation` f-string formatting (`7.53 us`), `RiskManager` validation (`1.57 us`), and frozen-dataclass allocations.
