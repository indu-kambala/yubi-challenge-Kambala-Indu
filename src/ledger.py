"""Double-entry accounting ledger for cash, inventory, equity, and drawdown."""

from __future__ import annotations

from dataclasses import dataclass

from src.types import FillEvent


@dataclass(frozen=True)
class LedgerSnapshot:
    """Point-in-time reconciled account state."""

    cash: float
    inventory: float
    mark_price: float
    equity: float
    pnl: float
    max_drawdown: float
    fill_count: int


class AccountingLedger:
    """Tracks fills, cash, inventory, equity, and exact double-entry reconciliation."""

    def __init__(self, initial_cash: float = 0.0) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.inventory = 0.0
        self.total_bought_qty = 0.0
        self.total_sold_qty = 0.0
        self.total_bought_notional = 0.0
        self.total_sold_notional = 0.0
        self.fill_count = 0
        self.peak_equity = initial_cash
        self.max_drawdown = 0.0
        self._seen_fill_ids: set[int] = set()

    def apply_fill(self, fill: FillEvent) -> bool:
        """Apply a fill to cash and inventory, deduplicating by ``fill_id``.

        Returns:
            True if the fill was applied, False if ``fill_id`` was already seen.
        """
        if fill.fill_id in self._seen_fill_ids:
            return False
        self._seen_fill_ids.add(fill.fill_id)

        notional = fill.price * fill.size
        if fill.side == "BUY":
            self.inventory += fill.size
            self.cash -= notional
            self.total_bought_qty += fill.size
            self.total_bought_notional += notional
        elif fill.side == "SELL":
            self.inventory -= fill.size
            self.cash += notional
            self.total_sold_qty += fill.size
            self.total_sold_notional += notional
        else:
            raise ValueError(f"Unknown fill side: {fill.side}")

        self.fill_count += 1
        return True

    def equity(self, mark_price: float) -> float:
        """Return total mark-to-market account equity."""
        return self.cash + self.inventory * mark_price

    def pnl(self, mark_price: float) -> float:
        """Return net profit and loss relative to ``initial_cash``."""
        return self.equity(mark_price) - self.initial_cash

    def mark_to_market(self, mark_price: float) -> LedgerSnapshot:
        """Update peak equity and max drawdown, and verify accounting invariants."""
        self.assert_reconciled(mark_price)
        eq = self.equity(mark_price)
        if eq > self.peak_equity:
            self.peak_equity = eq
        drawdown = self.peak_equity - eq
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown
        return LedgerSnapshot(
            cash=self.cash,
            inventory=self.inventory,
            mark_price=mark_price,
            equity=eq,
            pnl=eq - self.initial_cash,
            max_drawdown=self.max_drawdown,
            fill_count=self.fill_count,
        )

    def assert_reconciled(self, mark_price: float, tol: float = 1e-7) -> None:
        """Verify cash, inventory, and equity satisfy exact accounting identities."""
        expected_inv = self.total_bought_qty - self.total_sold_qty
        if abs(self.inventory - expected_inv) > tol:
            raise AssertionError(
                f"Inventory mismatch: {self.inventory} != {expected_inv}"
            )

        expected_cash = (
            self.initial_cash + self.total_sold_notional - self.total_bought_notional
        )
        if abs(self.cash - expected_cash) > tol:
            raise AssertionError(f"Cash mismatch: {self.cash} != {expected_cash}")

        expected_eq = self.cash + self.inventory * mark_price
        if abs(self.equity(mark_price) - expected_eq) > tol:
            raise AssertionError("Equity reconciliation failed")
