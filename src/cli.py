"""CLI entrypoint comparing Baseline, GlassBox, and NeverQuote across unseen seeds."""

from __future__ import annotations

import statistics

from src.agents import BaselineFixedSpreadAgent, GlassBoxAgent, NeverQuoteAgent
from src.engine import EpisodeMetrics, run_simulator_episode
from src.investigate import REGIMES, print_decomp_report


def _run_suite(regime_name: str, seeds: list[int]) -> None:
    cfg = REGIMES[regime_name]
    base_metrics: list[EpisodeMetrics] = []
    gb_metrics: list[EpisodeMetrics] = []
    nq_metrics: list[EpisodeMetrics] = []

    for seed in seeds:
        base_metrics.append(run_simulator_episode(BaselineFixedSpreadAgent(), seed=seed, sim_config=cfg).metrics)
        gb_metrics.append(run_simulator_episode(GlassBoxAgent(), seed=seed, sim_config=cfg).metrics)
        nq_metrics.append(run_simulator_episode(NeverQuoteAgent(), seed=seed, sim_config=cfg).metrics)

    print(f"\n=== Regime: {regime_name} ({len(seeds)} unseen seeds {seeds[0]}..{seeds[-1]}, {cfg.n_steps} ticks) ===")
    print_decomp_report("BaselineFixedSpread", base_metrics)
    print_decomp_report("GlassBox           ", gb_metrics, baseline=base_metrics)
    print_decomp_report("NeverQuote         ", nq_metrics, baseline=base_metrics)
    print(
        f"GlassBox Latency: p50={statistics.median(m.latency_p50_us for m in gb_metrics):.2f} us | "
        f"p99={max(m.latency_p99_us for m in gb_metrics):.2f} us | "
        f"throughput={statistics.mean(m.throughput_ticks_per_sec for m in gb_metrics):,.0f} ticks/sec"
    )


def main() -> None:
    seeds = list(range(20000, 20030))
    _run_suite("calm", seeds)
    _run_suite("normal", seeds)
    _run_suite("harsh", seeds)


if __name__ == "__main__":
    main()
