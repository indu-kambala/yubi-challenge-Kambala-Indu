"""Core public data contracts shared across adapters, simulators, and agents."""

from dataclasses import dataclass
from typing import Literal

Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class MarketSnapshot:
    """Public market observation visible to a market-making agent.

    Contains strictly public market data (top-of-book and last public trade).
    Hidden simulator variables such as latent fair value or trader types
    must never be added here.
    """

    seq: int
    timestamp: float
    best_bid: float | None
    best_ask: float | None
    mid_price: float | None
    last_trade_price: float | None
    last_trade_size: float
    last_trade_side: Side | None


@dataclass(frozen=True)
class QuoteAction:
    """Two-sided quote submitted by a market-making agent for one tick.

    A price of ``None`` or size of ``0.0`` indicates that side is pulled.
    """

    bid_price: float | None
    ask_price: float | None
    bid_size: float = 0.0
    ask_size: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class FillEvent:
    """Confirmed execution of an agent's resting quote.

    ``side`` is from the agent's perspective:
    - ``"BUY"`` means the agent bought at its bid price (inventory increases).
    - ``"SELL"`` means the agent sold at its ask price (inventory decreases).
    """

    fill_id: int
    seq: int
    timestamp: float
    side: Side
    price: float
    size: float
