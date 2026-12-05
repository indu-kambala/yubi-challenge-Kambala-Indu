"""CLI entrypoint comparing Baseline vs GlassBox across identical seeds."""

from __future__ import annotations

import statistics

from src.agents import BaselineFixedSpreadAgent, GlassBoxAgent
from src.engine import EpisodeMetrics, run_simulator_episode
from src.simulator import SimConfig


def _summarize(name: str, results: list[EpisodeMetrics]) -> None:
    pnls = [r.final_pnl for r in results]
    sharpes = [r.episode_sharpe for r in results]
    dds = [r.max_drawdown for r in results]
    invs = [r.max_abs_inventory for r in results]
    advs = [r.adverse_selection_cost for r in results]
    p50s = [r.latency_p50_us for r in results]
    p99s = [r.latency_p99_us for r in results]
    tps = [r.throughput_ticks_per_sec for r in results]

    mean_pnl = statistics.mean(pnls)
    sd_pnl = statistics.stdev(pnls) if len(pnls) > 1 else 0.0
    print(f"\n=== {name} ({len(results)} seeds, 2000 ticks/episode) ===")
    print(f"PnL Mean +/- SD     : {mean_pnl:+.2f} +/- {sd_pnl:.2f} (min={min(pnls):+.2f}, max={max(pnls):+.2f})")
    print(f"Episode Sharpe Mean : {statistics.mean(sharpes):+.4f}  [formula: mean(dPnL)/stdev(dPnL), unannualized]")
    print(f"Max Drawdown Mean   : {statistics.mean(dds):.2f} (worst={max(dds):.2f})")
    print(f"Max |Inventory| Mean: {statistics.mean(invs):.2f} (worst={max(invs):.2f})")
    print(f"Adverse Sel. Cost   : {statistics.mean(advs):+.2f}")
    print(f"Decision Latency    : p50={statistics.median(p50s):.2f} us | p99={max(p99s):.2f} us")
    print(f"Throughput Mean     : {statistics.mean(tps):,.0f} ticks/sec")


def main() -> None:
    seeds = list(range(2000, 2030))  # 30 unseen evaluation seeds
    sim_cfg = SimConfig(n_steps=2000)

    baseline_metrics: list[EpisodeMetrics] = []
    glassbox_metrics: list[EpisodeMetrics] = []

    for seed in seeds:
        base_res = run_simulator_episode(BaselineFixedSpreadAgent(), seed=seed, sim_config=sim_cfg)
        gb_res = run_simulator_episode(GlassBoxAgent(), seed=seed, sim_config=sim_cfg)
        baseline_metrics.append(base_res.metrics)
        glassbox_metrics.append(gb_res.metrics)

    _summarize("BaselineFixedSpread", baseline_metrics)
    _summarize("GlassBox (Phase 3)", glassbox_metrics)

    losses = [
        (g.seed, g.final_pnl, b.final_pnl)
        for g, b in zip(glassbox_metrics, baseline_metrics)
        if g.final_pnl < 0.0 or g.final_pnl < b.final_pnl
    ]
    print(f"\nGlassBox negative or underperforming seeds ({len(losses)}/{len(seeds)}):")
    for seed, gpnl, bpnl in losses[:8]:
        print(f"  seed={seed}: GlassBox={gpnl:+.2f}, Baseline={bpnl:+.2f}")


if __name__ == "__main__":
    main()
