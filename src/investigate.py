"""Diagnostic investigation: PnL decomposition, regime sweeps, and unseen 5000-5099 evaluation."""

from __future__ import annotations

import statistics
from dataclasses import replace

from src.agents import BaselineFixedSpreadAgent, GlassBoxAgent, NeverQuoteAgent
from src.engine import EpisodeMetrics, run_simulator_episode
from src.simulator import SimConfig

REGIMES: dict[str, SimConfig] = {
    "calm": SimConfig(
        n_steps=2000,
        volatility=0.0004,
        jump_prob=0.001,
        jump_std=0.005,
        informed_share=0.08,
        burst_prob=0.002,
        spoof_prob=0.002,
    ),
    "normal": SimConfig(
        n_steps=2000,
        volatility=0.0008,
        jump_prob=0.003,
        jump_std=0.008,
        informed_share=0.15,
        burst_prob=0.005,
        spoof_prob=0.004,
    ),
    "harsh": SimConfig(n_steps=2000),  # Exact Phase 1 default
}


def run_batch(agent_factory, seeds: list[int], cfg: SimConfig) -> list[EpisodeMetrics]:
    return [run_simulator_episode(agent_factory(), seed=s, sim_config=cfg).metrics for s in seeds]


def print_decomp_report(
    label: str, metrics: list[EpisodeMetrics], baseline: list[EpisodeMetrics] | None = None
) -> None:
    n = len(metrics)
    pnls = [m.final_pnl for m in metrics]
    fills = [m.total_fills for m in metrics]
    vols = [m.total_volume for m in metrics]
    decomps = [m.pnl_decomp for m in metrics if m.pnl_decomp is not None]

    spread_mean = statistics.mean(d.spread_earned for d in decomps)
    adv_mean = statistics.mean(d.adverse_selection_loss for d in decomps)
    inv_mean = statistics.mean(d.inventory_gain_loss for d in decomps)
    jump_mean = statistics.mean(d.jump_loss for d in decomps)
    parts_sum = spread_mean + adv_mean + inv_mean + jump_mean
    max_err = max(abs(d.sum_of_parts - d.total_pnl) for d in decomps)

    tot_fills = sum(fills)
    tot_pnl = sum(pnls)
    pnl_per_fill = tot_pnl / tot_fills if tot_fills > 0 else 0.0

    neg_count = sum(1 for p in pnls if p < 0.0)
    worse_str = ""
    if baseline is not None:
        worse_count = sum(1 for m, b in zip(metrics, baseline) if m.final_pnl < b.final_pnl)
        worse_str = f" | worse_than_baseline={worse_count}/{n}"

    print(
        f"[{label}] PnL={statistics.mean(pnls):+.2f} +/- {statistics.stdev(pnls):.2f} | "
        f"Sharpe(ep)={statistics.mean(m.episode_sharpe for m in metrics):+.4f} | "
        f"MaxDD={statistics.mean(m.max_drawdown for m in metrics):.2f} | "
        f"fills={statistics.mean(fills):.1f} | vol={statistics.mean(vols):.1f} | "
        f"PnL/fill={pnl_per_fill:+.4f} | neg={neg_count}/{n}{worse_str}"
    )
    print(
        f"   Decomp: spread={spread_mean:+.2f} + adv_sel={adv_mean:+.2f} "
        f"+ inv={inv_mean:+.2f} + jump={jump_mean:+.2f} "
        f"= {parts_sum:+.2f} (actual={statistics.mean(pnls):+.2f}, max_err={max_err:.2e})"
    )


def main() -> None:
    unseen_seeds = list(range(5000, 5100))  # 100 completely unseen evaluation seeds

    print("=== FINAL EVALUATION ON UNSEEN SEEDS 5000-5099 (Calm / Normal / Harsh) ===")
    for rname in ("calm", "normal", "harsh"):
        cfg = REGIMES[rname]
        b_m = run_batch(BaselineFixedSpreadAgent, unseen_seeds, cfg)
        g_m = run_batch(GlassBoxAgent, unseen_seeds, cfg)
        nq_m = run_batch(NeverQuoteAgent, unseen_seeds, cfg)
        print(f"\n-- Regime: {rname} (vol={cfg.volatility}, informed={cfg.informed_share}, jump_prob={cfg.jump_prob}) --")
        print_decomp_report("BaselineFixedSpread", b_m)
        print_decomp_report("GlassBox (After)   ", g_m, baseline=b_m)
        print_decomp_report("NeverQuote         ", nq_m, baseline=b_m)

    print("\n=== VOLATILITY vs NOISE DISPERSION ($0.12) EXPERIMENT ON UNSEEN 5000-5099 ===")
    for vol in (0.0004, 0.0008, 0.0012, 0.0015):
        cfg = replace(REGIMES["harsh"], volatility=vol)
        b_m = run_batch(BaselineFixedSpreadAgent, unseen_seeds, cfg)
        g_m = run_batch(GlassBoxAgent, unseen_seeds, cfg)
        print(f"-- volatility={vol:.4f} (~${vol*100:.2f}/tick vs $0.12 noise std) --")
        print_decomp_report("  Baseline", b_m)
        print_decomp_report("  GlassBox", g_m, baseline=b_m)


if __name__ == "__main__":
    main()
