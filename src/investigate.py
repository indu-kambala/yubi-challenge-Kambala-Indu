"""Diagnostic investigation: PnL decomposition, regime sweeps, and unseen 5000-5099 evaluation."""

from __future__ import annotations

import statistics
from dataclasses import replace

from src.agents import BaselineFixedSpreadAgent, GlassBoxAgent, NeverQuoteAgent
from src.agents.glassbox import GlassBoxConfig
from src.engine import EpisodeMetrics, run_simulator_episode
from src.risk import RiskConfig
from src.simulator import SimConfig, round_to_tick
from src.types import FillEvent, MarketSnapshot, QuoteAction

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


class OldGlassBoxAgent(GlassBoxAgent):
    """Exact pre-fix Phase 3 GlassBox (symmetric toxicity + fv_alpha=0.60, mult=0.70)."""

    name = "GlassBox (Before)"

    def __init__(self) -> None:
        super().__init__(
            GlassBoxConfig(
                fv_alpha=0.60,
                fv_clip_sigma=2.0,
                vol_spread_mult=0.70,
                gamma=0.35,
                tox_spread_max=0.15,
            )
        )

    def on_snapshot(
        self,
        snapshot: MarketSnapshot,
        fills: list[FillEvent],
        inventory: float,
        pnl: float,
    ) -> QuoteAction:
        cfg = self.config
        obs_price = self._extract_public_price(snapshot) or self._fair_value
        if obs_price is None:
            return QuoteAction(None, None, 0.0, 0.0, "no_valid_public_price")
        sigma_ret, _ = self._update_volatility(obs_price)
        prelim_fv = self._fair_value if self._fair_value is not None else obs_price
        fair_value = self._update_fair_value(obs_price, sigma_ret * prelim_fv)
        sigma_dollar = sigma_ret * fair_value
        vol_h = max(cfg.min_half_spread, cfg.vol_spread_mult * sigma_dollar)
        eff_sigma = max(sigma_dollar, cfg.skew_vol_floor)
        inv_skew = max(-cfg.max_skew, min(cfg.max_skew, inventory * cfg.gamma * (eff_sigma ** 2) * cfg.horizon_tau))
        res = fair_value - inv_skew
        tox = self._update_toxicity(fills, obs_price, sigma_dollar)
        half = vol_h + cfg.tox_spread_max * tox
        bid = round_to_tick(res - half, cfg.tick_size)
        ask = round_to_tick(res + half, cfg.tick_size)
        if bid >= ask:
            ask = round_to_tick(bid + cfg.tick_size, cfg.tick_size)
        sz = round(max(cfg.min_size, cfg.base_size * max(0.0, 1.0 - cfg.tox_size_shrink * tox)), 4)
        return QuoteAction(bid, ask, sz, sz, "old_symmetric")


def main() -> None:
    unseen_seeds = list(range(9000, 9100))  # 100 completely unseen evaluation seeds

    print("=== FINAL EVALUATION ON UNSEEN SEEDS 9000-9099 (Calm / Normal / Harsh) ===")
    for rname in ("calm", "normal", "harsh"):
        cfg = REGIMES[rname]
        b_m = run_batch(BaselineFixedSpreadAgent, unseen_seeds, cfg)
        old_m = run_batch(OldGlassBoxAgent, unseen_seeds, cfg)
        no_halt_m = run_batch(
            lambda: GlassBoxAgent(risk_config=RiskConfig(use_extreme_vol_halt=False)),
            unseen_seeds,
            cfg,
        )
        g_m = run_batch(GlassBoxAgent, unseen_seeds, cfg)
        nq_m = run_batch(NeverQuoteAgent, unseen_seeds, cfg)
        print(f"\n-- Regime: {rname} (vol={cfg.volatility}, informed={cfg.informed_share}, jump_prob={cfg.jump_prob}) --")
        print_decomp_report("BaselineFixedSpread", b_m)
        print_decomp_report("GlassBox (Before)  ", old_m, baseline=b_m)
        print_decomp_report("GlassBox (NoVolHalt)", no_halt_m, baseline=b_m)
        print_decomp_report("GlassBox (Ph4+5)   ", g_m, baseline=b_m)
        print_decomp_report("NeverQuote         ", nq_m, baseline=b_m)


if __name__ == "__main__":
    main()
