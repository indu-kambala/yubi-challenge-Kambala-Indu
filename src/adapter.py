"""Minimal market adapter interface decoupling agents from the simulator or live API."""

from abc import ABC, abstractmethod

from src.types import FillEvent, MarketSnapshot, QuoteAction


class MarketAdapter(ABC):
    """Abstract feed/execution adapter for a market-making agent."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> MarketSnapshot:
        """Reset the market episode and return the initial public snapshot."""

    @abstractmethod
    def step(self, quote: QuoteAction) -> tuple[MarketSnapshot | None, list[FillEvent]]:
        """Submit a quote for the current tick and advance the market one step.

        Returns:
            A tuple ``(next_snapshot, fills)`` where ``next_snapshot`` is
            ``None`` when the episode has ended.
        """

    @abstractmethod
    def is_done(self) -> bool:
        """Return True if the current episode has finished."""
