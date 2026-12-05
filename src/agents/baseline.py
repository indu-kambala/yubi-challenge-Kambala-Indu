"""Phase 2: Simple fixed-spread baseline market-making agent."""

from __future__ import annotations

from dataclasses import dataclass

from src.agents.base import MarketAgent
from src.simulator import round_to_tick
from src.types import FillEvent, MarketSnapshot, QuoteAction


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration for the fixed-spread baseline agent."""

    half_spread: float = 0.06
    order_size: float = 1.0
    tick_size: float = 0.01


class BaselineFixedSpreadAgent(MarketAgent):
    """Naive fixed-spread market maker quoting symmetrically around public mid."""

    name = "BaselineFixedSpread"

    def __init__(self, config: BaselineConfig | None = None) -> None:
        self.config = config or BaselineConfig()
        self._last_valid_mid: float | None = None

    def reset(self) -> None:
        self._last_valid_mid = None

    def on_snapshot(
        self,
        snapshot: MarketSnapshot,
        fills: list[FillEvent],
        inventory: float,
        pnl: float,
    ) -> QuoteAction:
        cfg = self.config
        ref = snapshot.mid_price
        if ref is None:
            ref = snapshot.last_trade_price
        if ref is None:
            ref = self._last_valid_mid
        if ref is None:
            return QuoteAction(
                bid_price=None,
                ask_price=None,
                bid_size=0.0,
                ask_size=0.0,
                reason="no_reference_price",
            )

        self._last_valid_mid = ref
        bid = round_to_tick(ref - cfg.half_spread, cfg.tick_size)
        ask = round_to_tick(ref + cfg.half_spread, cfg.tick_size)
        if bid >= ask:
            ask = round_to_tick(bid + cfg.tick_size, cfg.tick_size)

        return QuoteAction(
            bid_price=bid,
            ask_price=ask,
            bid_size=cfg.order_size,
            ask_size=cfg.order_size,
            reason=f"fixed_spread mid={ref:.2f} half={cfg.half_spread:.2f}",
        )


class NeverQuoteAgent(MarketAgent):
    """Zero-risk reference agent that never posts quotes (always PnL = 0)."""

    name = "NeverQuote"

    def reset(self) -> None:
        return None

    def on_snapshot(
        self,
        snapshot: MarketSnapshot,
        fills: list[FillEvent],
        inventory: float,
        pnl: float,
    ) -> QuoteAction:
        return QuoteAction(
            bid_price=None,
            ask_price=None,
            bid_size=0.0,
            ask_size=0.0,
            reason="never_quote",
        )
