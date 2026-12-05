"""Base interface for all market-making agents."""

from abc import ABC, abstractmethod

from src.types import FillEvent, MarketSnapshot, QuoteAction


class MarketAgent(ABC):
    """Abstract market-making agent operating strictly on public observations and own fills."""

    name: str

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal state before a new episode."""

    @abstractmethod
    def on_snapshot(
        self,
        snapshot: MarketSnapshot,
        fills: list[FillEvent],
        inventory: float,
        pnl: float,
    ) -> QuoteAction:
        """Compute the next two-sided quote from public market data and own fills."""
