"""CLI entrypoint for GlassBox Market Maker (Phase 1 simulator smoke check)."""

from __future__ import annotations

from src.simulator import AdversarialMarketSimulator, SimConfig, SimulatorAdapter
from src.types import QuoteAction


def main() -> None:
    cfg = SimConfig(n_steps=500)
    sim = AdversarialMarketSimulator(config=cfg, seed=42)
    adapter = SimulatorAdapter(sim)

    snap = adapter.reset(seed=42)
    total_fills = 0
    while not adapter.is_done():
        mid = snap.mid_price or cfg.initial_price
        quote = QuoteAction(
            bid_price=round(mid - 0.05, 2),
            ask_price=round(mid + 0.05, 2),
            bid_size=1.0,
            ask_size=1.0,
            reason="smoke_fixed_quote",
        )
        next_snap, fills = adapter.step(quote)
        total_fills += len(fills)
        if next_snap is None:
            break
        snap = next_snap

    records = sim.step_records
    regimes = {r.regime for r in records}
    print(
        f"Simulator smoke run complete: steps={len(records)}, "
        f"final_true_value={sim.current_true_value:.4f}, "
        f"fills={total_fills}, regimes_observed={sorted(regimes)}"
    )


if __name__ == "__main__":
    main()
