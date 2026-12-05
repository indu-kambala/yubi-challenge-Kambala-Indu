# GlassBox Market Maker (`yubi-challenge-kambala-indu`)

**Problem 3: Adversarial Market-Making Agent** — An automated market-making agent that quotes adaptively against adverse selection, toxic order flow, momentum/spoof bursts, and price jumps, enforces hard risk invariants, and explains every quoting decision directly from its live arithmetic.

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
AccountingLedger (src/ledger.py) & Engine (src/engine.py): fill deduplication & double-entry reconciliation
```

## Repository Layout

- `src/types.py`, `src/adapter.py` — Public data contracts and exchange adapter interface.
- `src/simulator.py` — Seeded adversarial market simulator (GBM + jumps + normal/informed/momentum/spoof flow).
- `src/ledger.py`, `src/engine.py` — Double-entry cash/inventory/equity ledger, exact 4-way PnL decomposition, and episode runner.
- `src/agents/baseline.py` — `BaselineFixedSpreadAgent` and `NeverQuoteAgent`.
- `src/agents/glassbox.py` — `GlassBoxAgent` combining clipped EWMA fair value, volatility spread, Avellaneda-Stoikov skew, and asymmetric post-fill markout toxicity.
- `src/risk.py` — Hard inventory caps, reduce-only kill switch, public-volatility throttle/halt, and bad-data shield.
- `src/explain.py` — Per-quote `QuoteExplanation` and arithmetic reconstruction check.
- `src/cli.py`, `src/eval.py`, `src/investigate.py` — End-to-end sample runner, 100-seed ablation benchmark, and PnL decomposition diagnostics.
- `tests/` — 27 unit, invariant, and edge-case tests (`test_simulator.py`, `test_agents.py`, `test_invariants.py`, `test_edge_cases.py`).

## Run Commands

### Option 1: One-command `make run` (tests + 30-seed sample comparison, < 30s)
```bash
make run
```
Other Make targets:
- `make test` — Run all 27 unit, invariant, and edge-case tests (`pytest -v`).
- `make eval` — Run the full 100-seed out-of-sample evaluation & ablation suite (`12000–12099`).

### Option 2: Docker (Python 3.11.11, strictly pinned in `requirements.txt`)
```bash
docker build -t glassbox-mm .
docker run --rm glassbox-mm
docker run --rm glassbox-mm python -m pytest -v
```

### Option 3: Direct Python (Windows / Linux without `make`)
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -v
.venv\Scripts\python -m src.cli
```

## Notes on Market Behavior
- All benchmarks use deterministic seeds with zero lookahead: agents see only public top-of-book/trade snapshots and their own fills.
- In the **Harsh** setting (`volatility=0.0015/tick`, larger than normal-trader dispersion `$0.12`, plus `22%` informed flow), GlassBox's public extreme-volatility halt stops opening new passive risk once smoothed public volatility reaches `0.0011` (averaging `3.8` fills/episode, `-0.01 +/- 1.08` PnL vs. Baseline `-121.99 +/- 211.02`).
