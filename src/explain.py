"""Phase 5: Structured quote explainability derived strictly from live calculation terms."""

from __future__ import annotations

from dataclasses import dataclass

from src.simulator import round_to_tick


@dataclass(frozen=True)
class QuoteExplanation:
    """Complete audit trail for one quoting decision."""

    seq: int
    timestamp: float
    fair_value: float | None
    volatility: float
    vol_half_spread: float
    inventory: float
    inventory_adjustment: float
    toxicity_score: float
    bid_toxicity_adj: float
    ask_toxicity_adj: float
    risk_override: str
    final_bid: float | None
    final_ask: float | None
    final_bid_size: float
    final_ask_size: float
    reason: str


def build_quote_explanation(
    seq: int,
    timestamp: float,
    fair_value: float | None,
    volatility: float,
    vol_half_spread: float,
    inventory: float,
    inventory_adjustment: float,
    toxicity_score: float,
    bid_toxicity_adj: float,
    ask_toxicity_adj: float,
    risk_override: str,
    final_bid: float | None,
    final_ask: float | None,
    final_bid_size: float,
    final_ask_size: float,
) -> QuoteExplanation:
    """Construct a ``QuoteExplanation`` and synthesize a deterministic one-line reason."""
    if fair_value is None:
        reason = f"risk={risk_override} pulled_all_quotes"
    else:
        bid_str = f"{final_bid:.2f}x{final_bid_size:.2f}" if final_bid is not None else "NONE"
        ask_str = f"{final_ask:.2f}x{final_ask_size:.2f}" if final_ask is not None else "NONE"
        reason = (
            f"fv={fair_value:.2f} vol={volatility:.3f}(h={vol_half_spread:.3f}) "
            f"inv={inventory:+.2f}(adj={inventory_adjustment:+.3f}) "
            f"tox={toxicity_score:.2f}(+{bid_toxicity_adj:.3f}/+{ask_toxicity_adj:.3f}) "
            f"risk={risk_override} -> {bid_str} / {ask_str}"
        )

    return QuoteExplanation(
        seq=seq,
        timestamp=timestamp,
        fair_value=fair_value,
        volatility=volatility,
        vol_half_spread=vol_half_spread,
        inventory=inventory,
        inventory_adjustment=inventory_adjustment,
        toxicity_score=toxicity_score,
        bid_toxicity_adj=bid_toxicity_adj,
        ask_toxicity_adj=ask_toxicity_adj,
        risk_override=risk_override,
        final_bid=final_bid,
        final_ask=final_ask,
        final_bid_size=final_bid_size,
        final_ask_size=final_ask_size,
        reason=reason,
    )


def reconstruct_quote_from_explanation(
    exp: QuoteExplanation, tick_size: float = 0.01
) -> tuple[float | None, float | None]:
    """Recompute (bid, ask) purely from the numeric fields inside ``QuoteExplanation``.

    Used to verify that explanations faithfully reflect the actual quoting math.
    """
    if exp.fair_value is None:
        return None, None

    reservation = exp.fair_value + exp.inventory_adjustment
    raw_bid = round_to_tick(reservation - (exp.vol_half_spread + exp.bid_toxicity_adj), tick_size)
    raw_ask = round_to_tick(reservation + (exp.vol_half_spread + exp.ask_toxicity_adj), tick_size)
    if raw_bid >= raw_ask:
        raw_ask = round_to_tick(raw_bid + tick_size, tick_size)

    rec_bid = raw_bid if exp.final_bid is not None else None
    rec_ask = raw_ask if exp.final_ask is not None else None
    return rec_bid, rec_ask
