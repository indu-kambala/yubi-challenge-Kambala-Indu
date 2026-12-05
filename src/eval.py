"""Phase 7: Multi-seed out-of-sample evaluation, confidence intervals, and ablations."""

from __future__ import annotations

import math
import statistics
from typing import Callable

from src.agents import BaselineFixedSpreadAgent, GlassBoxAgent, MarketAgent, NeverQuoteAgent
from src.agents.glassbox import GlassBoxConfig
from src.engine import EpisodeMetrics, run_simulator_episode
from src.investigate import REGIMES
from src.risk import RiskConfig
from src.simulator import SimConfig


def _ci95(values: list[float]) -> tuple[float, float, float]:
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    half = 1.96 * sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, sd, half


def _run_variant(factory: Callable[[], MarketAgent], seeds: list[int], cfg: SimConfig) -> list[EpisodeMetrics]:
    return [run_simulator_episode(factory(), seed=s, sim_config=cfg).metrics for s in seeds]


def _print_row(
    label: str,
    metrics: list[EpisodeMetrics],
    baseline: list[EpisodeMetrics] | None = None,
) -> None:
    n = len(metrics)
    pnls = [m.final_pnl for m in metrics]
    mean_p, sd_p, ci_p = _ci95(pnls)
    sharpe = statistics.mean(m.episode_sharpe for m in metrics)
    dd_mean = statistics.mean(m.max_drawdown for m in metrics)
    dd_max = max(m.max_drawdown for m in metrics)
    inv_mean = statistics.mean(m.max_abs_inventory for m in metrics)
    inv_max = max(m.max_abs_inventory for m in metrics)
    adv_mean = statistics.mean(m.adverse_selection_cost for m in metrics)
    p50 = statistics.median(m.latency_p50_us for m in metrics)
    p99 = max(m.latency_p99_us for m in metrics)
    tps = statistics.mean(m.throughput_ticks_per_sec for m in metrics)
    fills_mean = statistics.mean(m.total_fills for m in metrics)
    neg_cnt = sum(1 for p in pnls if p < 0.0)

    paired_str = ""
    if baseline is not None:
        diffs = [m.final_pnl - b.final_pnl for m, b in zip(metrics, baseline)]
        d_mean, _, d_ci = _ci95(diffs)
        worse_cnt = sum(1 for d in diffs if d < 0.0)
        paired_str = f" | vsBase={d_mean:+.2f}+/-{d_ci:.2f} | worse={worse_cnt}/{n}"

    print(
        f"  {label:<24} PnL={mean_p:+.2f}+/-{sd_p:.2f} (95%CI +/-{ci_p:.2f}) | "
        f"Sharpe(ep)={sharpe:+.4f} | MaxDD={dd_mean:.2f}(max {dd_max:.2f}) | "
        f"Max|Inv|={inv_mean:.2f}(max {inv_max:.2f}) | AdvCost={adv_mean:+.2f} | "
        f"fills={fills_mean:.1f} | neg={neg_cnt}/{n}{paired_str} | "
        f"lat={p50:.1f}/{p99:.1f}us | {tps:,.0f} t/s",
        flush=True,
    )


def main() -> None:
    seeds = list(range(12000, 12100))  # 100 unseen seeds after final Phase 7 kill-switch update

    variants: list[tuple[str, Callable[[], MarketAgent]]] = [
        ("BaselineFixedSpread", BaselineFixedSpreadAgent),
        ("GlassBox (Full)", GlassBoxAgent),
        ("NeverQuote", NeverQuoteAgent),
        ("Abl: No Inv Skew", lambda: GlassBoxAgent(GlassBoxConfig(use_inventory_skew=False))),
        ("Abl: No Toxicity", lambda: GlassBoxAgent(GlassBoxConfig(use_toxicity=False))),
        ("Abl: No Vol Scaling", lambda: GlassBoxAgent(GlassBoxConfig(use_vol_spread=False))),
        ("Abl: No Ext-Vol Halt", lambda: GlassBoxAgent(risk_config=RiskConfig(use_extreme_vol_halt=False))),
    ]

    print(
        "GlassBox Phase 7 Out-of-Sample Evaluation | seeds=12000..12099 (N=100, 2000 ticks/ep)\n"
        "Sharpe(ep) = mean(dPnL_t) / stdev(dPnL_t) per episode, unannualized.\n"
        "Note: In harsh (vol=0.0015), GlassBox extreme-vol halt stops passive quoting once public vol >= 0.0011.",
        flush=True,
    )

    for rname in ("calm", "normal", "harsh"):
        cfg = REGIMES[rname]
        print(f"\n=== Regime: {rname.upper()} (vol={cfg.volatility}, informed={cfg.informed_share}, jump={cfg.jump_prob}) ===", flush=True)
        results: dict[str, list[EpisodeMetrics]] = {}
        for label, factory in variants:
            results[label] = _run_variant(factory, seeds, cfg)

        base_res = results["BaselineFixedSpread"]
        for label, _ in variants:
            _print_row(label, results[label], baseline=None if label == "BaselineFixedSpread" else base_res)

        gb_res = results["GlassBox (Full)"]
        losing = sorted(
            [(g.seed, g.final_pnl, b.final_pnl) for g, b in zip(gb_res, base_res) if g.final_pnl < 0.0],
            key=lambda x: x[1],
        )
        print(f"  Worst negative GlassBox seeds in {rname}: {losing[:5]}", flush=True)


if __name__ == "__main__":
    main()
