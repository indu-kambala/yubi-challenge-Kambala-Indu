"""Simulation engine running agents through a MarketAdapter with reconciled accounting."""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass

from src.adapter import MarketAdapter
from src.agents.base import MarketAgent
from src.ledger import AccountingLedger
from src.simulator import AdversarialMarketSimulator, SimulatorAdapter
from src.types import FillEvent, MarketSnapshot, QuoteAction


@dataclass(frozen=True)
class StepTrace:
    """Per-tick execution and accounting record for replay and diagnostics."""

    seq: int
    timestamp: float
    snapshot: MarketSnapshot
    quote: QuoteAction
    fills: tuple[FillEvent, ...]
    cash: float
    inventory: float
    mark_price: float
    equity: float
    pnl: float
    max_drawdown: float
    latency_ns: int
    true_value: float | None = None
    regime: str | None = None


@dataclass(frozen=True)
class EpisodeMetrics:
    """Aggregate performance and risk summary for one simulation episode."""

    seed: int
    agent_name: str
    steps: int
    total_fills: int
    final_cash: float
    final_inventory: float
    final_mark_price: float
    final_pnl: float
    max_abs_inventory: float
    max_drawdown: float
    episode_sharpe: float
    adverse_selection_cost: float
    latency_p50_us: float
    latency_p99_us: float
    throughput_ticks_per_sec: float


@dataclass(frozen=True)
class EpisodeResult:
    """Complete episode output containing summary metrics and per-step trace."""

    metrics: EpisodeMetrics
    traces: list[StepTrace]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_episode_sharpe(pnl_series: list[float]) -> float:
    """Compute unannualized per-episode Sharpe ratio from tick PnL changes.

    Formula:
        dPnl_t = PnL_t - PnL_{t-1}
        Sharpe_episode = mean(dPnl) / stdev(dPnl)   (0.0 if stdev == 0)
    """
    if len(pnl_series) < 2:
        return 0.0
    diffs = [pnl_series[i] - pnl_series[i - 1] for i in range(1, len(pnl_series))]
    if len(diffs) < 2:
        return 0.0
    sd = statistics.stdev(diffs)
    if sd <= 1e-12:
        return 0.0
    return statistics.mean(diffs) / sd


def run_episode(
    adapter: MarketAdapter,
    agent: MarketAgent,
    seed: int,
    simulator_for_audit: AdversarialMarketSimulator | None = None,
) -> EpisodeResult:
    """Run one complete episode of ``agent`` against ``adapter`` with strict ledger checks."""
    snap = adapter.reset(seed=seed)
    agent.reset()
    ledger = AccountingLedger(initial_cash=0.0)

    traces: list[StepTrace] = []
    pnl_series: list[float] = [0.0]
    latencies_ns: list[int] = []
    pending_fills: list[FillEvent] = []
    max_abs_inv = 0.0
    adverse_selection_cost = 0.0
    last_mark = snap.mid_price or snap.last_trade_price or 100.0

    t_start = time.perf_counter_ns()

    while not adapter.is_done():
        current_mark = snap.mid_price or snap.last_trade_price or last_mark
        last_mark = current_mark
        current_pnl = ledger.pnl(current_mark)

        t0 = time.perf_counter_ns()
        quote = agent.on_snapshot(
            snapshot=snap,
            fills=pending_fills,
            inventory=ledger.inventory,
            pnl=current_pnl,
        )
        t1 = time.perf_counter_ns()
        lat_ns = max(0, t1 - t0)
        latencies_ns.append(lat_ns)

        next_snap, fills = adapter.step(quote)

        # Mark price after step (use next public mid if available, else current mark)
        step_mark = (
            next_snap.mid_price
            if (next_snap is not None and next_snap.mid_price is not None)
            else (
                simulator_for_audit.current_true_value
                if simulator_for_audit is not None
                else current_mark
            )
        )

        # Apply fills and verify cash/inventory/equity reconciliation after every fill
        for fill in fills:
            applied = ledger.apply_fill(fill)
            if applied:
                ledger.assert_reconciled(step_mark)
                if simulator_for_audit is not None:
                    # Immediate execution edge lost relative to latent fair value
                    sign = 1.0 if fill.side == "BUY" else -1.0
                    adverse_selection_cost += (
                        sign * (fill.price - simulator_for_audit.current_true_value) * fill.size
                    )

        snap_ledger = ledger.mark_to_market(step_mark)
        max_abs_inv = max(max_abs_inv, abs(snap_ledger.inventory))
        pnl_series.append(snap_ledger.pnl)

        audit_tv = None
        audit_regime = None
        if simulator_for_audit is not None and simulator_for_audit.step_records:
            rec = simulator_for_audit.step_records[-1]
            audit_tv = rec.true_value
            audit_regime = rec.regime

        traces.append(
            StepTrace(
                seq=snap.seq,
                timestamp=snap.timestamp,
                snapshot=snap,
                quote=quote,
                fills=tuple(fills),
                cash=snap_ledger.cash,
                inventory=snap_ledger.inventory,
                mark_price=step_mark,
                equity=snap_ledger.equity,
                pnl=snap_ledger.pnl,
                max_drawdown=snap_ledger.max_drawdown,
                latency_ns=lat_ns,
                true_value=audit_tv,
                regime=audit_regime,
            )
        )

        pending_fills = fills
        if next_snap is None:
            break
        snap = next_snap

    total_elapsed_s = max(1e-9, (time.perf_counter_ns() - t_start) / 1e9)
    sorted_lat_us = sorted(ns / 1000.0 for ns in latencies_ns)
    final_trace = traces[-1] if traces else None

    metrics = EpisodeMetrics(
        seed=seed,
        agent_name=agent.name,
        steps=len(traces),
        total_fills=ledger.fill_count,
        final_cash=ledger.cash,
        final_inventory=ledger.inventory,
        final_mark_price=final_trace.mark_price if final_trace else last_mark,
        final_pnl=final_trace.pnl if final_trace else 0.0,
        max_abs_inventory=max_abs_inv,
        max_drawdown=ledger.max_drawdown,
        episode_sharpe=compute_episode_sharpe(pnl_series),
        adverse_selection_cost=adverse_selection_cost,
        latency_p50_us=_percentile(sorted_lat_us, 50.0),
        latency_p99_us=_percentile(sorted_lat_us, 99.0),
        throughput_ticks_per_sec=len(traces) / total_elapsed_s,
    )
    return EpisodeResult(metrics=metrics, traces=traces)


def run_simulator_episode(
    agent: MarketAgent,
    seed: int,
    sim_config=None,
) -> EpisodeResult:
    """Convenience helper running ``agent`` on a fresh ``AdversarialMarketSimulator``."""
    sim = AdversarialMarketSimulator(config=sim_config, seed=seed)
    adapter = SimulatorAdapter(sim)
    return run_episode(adapter=adapter, agent=agent, seed=seed, simulator_for_audit=sim)
