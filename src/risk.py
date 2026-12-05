"""Phase 4: Risk limits, kill switch, extreme-volatility throttle, and bad-data validation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.simulator import round_to_tick
from src.types import MarketSnapshot, QuoteAction


@dataclass(frozen=True)
class RiskConfig:
    """Configuration for hard risk limits, kill switch, and bad-data protection."""

    max_inventory: float = 8.0
    max_loss: float = 40.0
    max_drawdown: float = 40.0
    max_stale_dt: float = 5.0
    tick_size: float = 0.01

    # Public-data extreme-volatility rule
    use_extreme_vol_halt: bool = True
    vol_reduce_threshold: float = 0.0009
    vol_halt_threshold: float = 0.0011


@dataclass(frozen=True)
class DataValidationResult:
    """Result of validating an incoming ``MarketSnapshot``."""

    is_valid: bool
    reason: str
    reference_price: float | None


class RiskManager:
    """Enforces hard invariants: bad-data rejection, kill switch, vol halt, and inventory cap."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self.kill_switch_active: bool = False
        self.kill_reason: str = ""
        self._peak_pnl: float = 0.0
        self._last_seq: int | None = None
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        self.kill_switch_active = False
        self.kill_reason = ""
        self._peak_pnl = 0.0
        self._last_seq = None
        self._last_timestamp = None

    @staticmethod
    def _is_valid_pos(val: float | None) -> bool:
        return val is not None and math.isfinite(val) and val > 0.0

    def validate_snapshot(self, snapshot: MarketSnapshot) -> DataValidationResult:
        """Validate sequence monotonicity, staleness, crossed book, and finite prices."""
        if not math.isfinite(snapshot.timestamp):
            return DataValidationResult(False, "BAD_DATA_NAN_TIMESTAMP", None)

        if self._last_seq is not None and snapshot.seq <= self._last_seq:
            return DataValidationResult(False, "BAD_DATA_OUT_OF_ORDER", None)

        if self._last_timestamp is not None:
            if snapshot.timestamp < self._last_timestamp:
                return DataValidationResult(False, "BAD_DATA_OUT_OF_ORDER", None)
            if (snapshot.timestamp - self._last_timestamp) > self.config.max_stale_dt:
                self._last_seq = snapshot.seq
                self._last_timestamp = snapshot.timestamp
                return DataValidationResult(False, "BAD_DATA_STALE", None)

        self._last_seq = snapshot.seq
        self._last_timestamp = snapshot.timestamp

        bid = snapshot.best_bid
        ask = snapshot.best_ask
        mid = snapshot.mid_price
        last_px = snapshot.last_trade_price

        # Reject explicitly NaN/Inf/non-positive book or trade fields if present
        if bid is not None and not self._is_valid_pos(bid):
            return DataValidationResult(False, "BAD_DATA_INVALID_BID", None)
        if ask is not None and not self._is_valid_pos(ask):
            return DataValidationResult(False, "BAD_DATA_INVALID_ASK", None)
        if mid is not None and not self._is_valid_pos(mid):
            return DataValidationResult(False, "BAD_DATA_INVALID_MID", None)
        if last_px is not None and not self._is_valid_pos(last_px):
            return DataValidationResult(False, "BAD_DATA_INVALID_LAST_TRADE", None)
        if bid is not None and ask is not None and bid >= ask:
            return DataValidationResult(False, "BAD_DATA_CROSSED_BOOK", None)

        if self._is_valid_pos(bid) and self._is_valid_pos(ask):
            ref = 0.5 * (bid + ask)  # type: ignore[operator]
            return DataValidationResult(True, "NONE", ref)

        if self._is_valid_pos(mid):
            return DataValidationResult(True, "NONE", mid)

        if self._is_valid_pos(last_px):
            return DataValidationResult(True, "NONE", last_px)

        return DataValidationResult(False, "BAD_DATA_MISSING_OR_NAN", None)

    def update_kill_switch(self, inventory: float, pnl: float) -> bool:
        """Update drawdown tracking and latch kill switch on account-limit breach."""
        if self.kill_switch_active:
            return True

        if not math.isfinite(pnl) or not math.isfinite(inventory):
            self.kill_switch_active = True
            self.kill_reason = "KILL_SWITCH_NON_FINITE"
            return True

        if pnl > self._peak_pnl:
            self._peak_pnl = pnl
        drawdown = self._peak_pnl - pnl

        if pnl <= -self.config.max_loss:
            self.kill_switch_active = True
            self.kill_reason = "KILL_SWITCH_MAX_LOSS"
            return True

        if drawdown >= self.config.max_drawdown:
            self.kill_switch_active = True
            self.kill_reason = "KILL_SWITCH_MAX_DRAWDOWN"
            return True

        return False

    def enforce(
        self,
        quote: QuoteAction,
        inventory: float,
        rel_vol: float,
    ) -> tuple[QuoteAction, str]:
        """Apply extreme-volatility throttle, hard inventory caps, and no-crossed-quote guard."""
        cfg = self.config
        override = "NONE"

        if self.kill_switch_active:
            base_reason = self.kill_reason or "KILL_SWITCH"
            if inventory > 1e-9 and quote.ask_price is not None and math.isfinite(quote.ask_price):
                unwind_sz = round(min(max(0.0, quote.ask_size), inventory), 6)
                if unwind_sz > 1e-9:
                    ask = round_to_tick(quote.ask_price, cfg.tick_size)
                    override = f"{base_reason}_REDUCE_ONLY"
                    return QuoteAction(None, ask, 0.0, unwind_sz, override), override
            elif inventory < -1e-9 and quote.bid_price is not None and math.isfinite(quote.bid_price):
                unwind_sz = round(min(max(0.0, quote.bid_size), abs(inventory)), 6)
                if unwind_sz > 1e-9:
                    bid = round_to_tick(quote.bid_price, cfg.tick_size)
                    override = f"{base_reason}_REDUCE_ONLY"
                    return QuoteAction(bid, None, unwind_sz, 0.0, override), override
            return (
                QuoteAction(None, None, 0.0, 0.0, base_reason),
                base_reason,
            )

        bid = quote.bid_price
        ask = quote.ask_price
        bid_sz = max(0.0, quote.bid_size) if bid is not None else 0.0
        ask_sz = max(0.0, quote.ask_size) if ask is not None else 0.0

        # 1. Public-data extreme-volatility protection (allows safely unwinding existing inventory)
        if cfg.use_extreme_vol_halt and math.isfinite(rel_vol):
            if rel_vol >= cfg.vol_halt_threshold:
                if inventory > 1e-9:
                    bid, bid_sz = None, 0.0
                    ask_sz = min(ask_sz, inventory)
                    override = "EXTREME_VOL_UNWIND"
                elif inventory < -1e-9:
                    ask, ask_sz = None, 0.0
                    bid_sz = min(bid_sz, abs(inventory))
                    override = "EXTREME_VOL_UNWIND"
                else:
                    return (
                        QuoteAction(None, None, 0.0, 0.0, "EXTREME_VOL_HALT"),
                        "EXTREME_VOL_HALT",
                    )
            elif rel_vol > cfg.vol_reduce_threshold:
                span = max(1e-9, cfg.vol_halt_threshold - cfg.vol_reduce_threshold)
                scale = max(0.25, 1.0 - 0.75 * (rel_vol - cfg.vol_reduce_threshold) / span)
                if inventory >= 0.0:
                    bid_sz = round(bid_sz * scale, 4)
                if inventory <= 0.0:
                    ask_sz = round(ask_sz * scale, 4)
                override = "HIGH_VOL_REDUCE"

        # 2. Hard inventory limit: guarantee |inventory + fill| <= max_inventory even on full fill
        buy_room = max(0.0, cfg.max_inventory - inventory)
        sell_room = max(0.0, cfg.max_inventory + inventory)

        if bid_sz > buy_room:
            bid_sz = round(buy_room, 6)
            if override == "NONE":
                override = "INVENTORY_CAP_BID"
        if ask_sz > sell_room:
            ask_sz = round(sell_room, 6)
            if override == "NONE":
                override = "INVENTORY_CAP_ASK"

        if bid_sz <= 1e-9 or bid is None or not math.isfinite(bid) or bid <= 0.0:
            bid, bid_sz = None, 0.0
        if ask_sz <= 1e-9 or ask is None or not math.isfinite(ask) or ask <= 0.0:
            ask, ask_sz = None, 0.0

        # 3. Guarantee strict bid < ask whenever both sides are quoted
        if bid is not None and ask is not None:
            bid = round_to_tick(bid, cfg.tick_size)
            ask = round_to_tick(ask, cfg.tick_size)
            if bid >= ask:
                ask = round_to_tick(bid + cfg.tick_size, cfg.tick_size)

        return (
            QuoteAction(bid, ask, bid_sz, ask_sz, quote.reason),
            override,
        )
