"""Adversarial market simulator with latent fair value, jumps, informed flow, and bursts."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from src.adapter import MarketAdapter
from src.types import FillEvent, MarketSnapshot, QuoteAction, Side

TraderType = Literal["NORMAL", "INFORMED", "MOMENTUM"]
RegimeType = Literal["NORMAL", "JUMP", "MOMENTUM_BURST", "SPOOF_BURST"]


@dataclass(frozen=True)
class SimConfig:
    """Configuration for an adversarial market simulation episode."""

    n_steps: int = 2000
    dt: float = 1.0
    initial_price: float = 100.0
    tick_size: float = 0.01
    drift: float = 0.0
    volatility: float = 0.0015
    jump_prob: float = 0.006
    jump_std: float = 0.012
    base_half_spread: float = 0.06
    arrival_rate: float = 1.2
    informed_share: float = 0.22
    burst_prob: float = 0.008
    burst_length: int = 8
    spoof_prob: float = 0.006
    spoof_length: int = 6
    spoof_skew: float = 0.15
    default_order_size: float = 1.0


@dataclass(frozen=True)
class SimulatorStepRecord:
    """Internal ground-truth diagnostic record for evaluation and replay (hidden from agent)."""

    seq: int
    timestamp: float
    true_value_prev: float
    true_value: float
    non_jump_delta: float
    jump_delta: float
    regime: RegimeType
    public_mid: float | None
    informed_fills: int
    normal_fills: int
    momentum_fills: int


def round_to_tick(price: float, tick_size: float) -> float:
    """Round a price cleanly to the nearest discrete tick."""
    if tick_size <= 0:
        return price
    return round(round(price / tick_size) * tick_size, 8)


class AdversarialMarketSimulator:
    """Deterministic market simulator producing adverse selection, jumps, and bursts.

    The simulator tracks a hidden latent fair value ``_true_value`` and simulates
    normal, informed, and momentum/spoof-like order flow. Only public
    ``MarketSnapshot`` and ``FillEvent`` objects cross the adapter boundary.
    """

    def __init__(self, config: SimConfig | None = None, seed: int = 42) -> None:
        self.config = config or SimConfig()
        self._seed = seed
        self._price_rng = random.Random(seed)
        self._flow_rng = random.Random(seed ^ 0x9E3779B9)
        self._seq = 0
        self._next_fill_id = 1
        self._true_value = self.config.initial_price
        self._last_trade_price: float | None = self.config.initial_price
        self._last_trade_size: float = 0.0
        self._last_trade_side: Side | None = None
        self._burst_dir = 0
        self._burst_remaining = 0
        self._spoof_dir = 0
        self._spoof_remaining = 0
        self._records: list[SimulatorStepRecord] = []
        self._current_snapshot = self._build_snapshot(regime="NORMAL")

    def reset(self, seed: int | None = None) -> MarketSnapshot:
        """Reset simulator state and return the initial public snapshot."""
        if seed is not None:
            self._seed = seed
        self._price_rng = random.Random(self._seed)
        self._flow_rng = random.Random(self._seed ^ 0x9E3779B9)
        self._seq = 0
        self._next_fill_id = 1
        self._true_value = self.config.initial_price
        self._last_trade_price = self.config.initial_price
        self._last_trade_size = 0.0
        self._last_trade_side = None
        self._burst_dir = 0
        self._burst_remaining = 0
        self._spoof_dir = 0
        self._spoof_remaining = 0
        self._records = []
        self._current_snapshot = self._build_snapshot(regime="NORMAL")
        return self._current_snapshot

    @property
    def is_done(self) -> bool:
        """Return True once ``n_steps`` have been simulated."""
        return self._seq >= self.config.n_steps

    @property
    def current_true_value(self) -> float:
        """Hidden latent fair value for offline evaluation only (never expose to agents)."""
        return self._true_value

    @property
    def step_records(self) -> list[SimulatorStepRecord]:
        """Return internal per-step diagnostics for evaluation and replay."""
        return list(self._records)

    def inject_attack(self, kind: Literal["JUMP_UP", "JUMP_DOWN", "MOMENTUM_BUY", "MOMENTUM_SELL", "SPOOF_UP", "SPOOF_DOWN"]) -> None:
        """Inject an immediate adversarial shock (used by stress tests and dashboard attacks)."""
        if kind == "JUMP_UP":
            self._true_value *= math.exp(2.0 * self.config.jump_std)
        elif kind == "JUMP_DOWN":
            self._true_value *= math.exp(-2.0 * self.config.jump_std)
        elif kind == "MOMENTUM_BUY":
            self._burst_dir = 1
            self._burst_remaining = self.config.burst_length
        elif kind == "MOMENTUM_SELL":
            self._burst_dir = -1
            self._burst_remaining = self.config.burst_length
        elif kind == "SPOOF_UP":
            self._spoof_dir = 1
            self._spoof_remaining = self.config.spoof_length
        elif kind == "SPOOF_DOWN":
            self._spoof_dir = -1
            self._spoof_remaining = self.config.spoof_length

    def step(self, quote: QuoteAction) -> tuple[MarketSnapshot | None, list[FillEvent]]:
        """Process incoming orders against ``quote``, advance fair price, and emit next snapshot."""
        if self.is_done:
            return None, []

        cfg = self.config
        self._seq += 1
        timestamp = self._seq * cfg.dt

        # 1. Evolve latent fair value (GBM + occasional jump + burst drift)
        prev_true_value = self._true_value
        regime, non_jump_delta, jump_delta = self._advance_fair_value()

        # 2. Match incoming order arrivals against the agent's current quotes
        fills, counts = self._simulate_orders(quote=quote, timestamp=timestamp)

        # 3. Record public snapshot for the end of this tick
        next_snap = self._build_snapshot(regime=regime)
        self._current_snapshot = next_snap
        self._records.append(
            SimulatorStepRecord(
                seq=self._seq,
                timestamp=timestamp,
                true_value_prev=prev_true_value,
                true_value=self._true_value,
                non_jump_delta=non_jump_delta,
                jump_delta=jump_delta,
                regime=regime,
                public_mid=next_snap.mid_price,
                informed_fills=counts["INFORMED"],
                normal_fills=counts["NORMAL"],
                momentum_fills=counts["MOMENTUM"],
            )
        )

        # Decrement active burst/spoof timers after emitting this tick's state
        if self._burst_remaining > 0:
            self._burst_remaining -= 1
            if self._burst_remaining == 0:
                self._burst_dir = 0
        if self._spoof_remaining > 0:
            self._spoof_remaining -= 1
            if self._spoof_remaining == 0:
                self._spoof_dir = 0

        if self.is_done:
            return None, fills
        return next_snap, fills

    def _advance_fair_value(self) -> tuple[RegimeType, float, float]:
        cfg = self.config
        regime: RegimeType = "NORMAL"
        prev_val = self._true_value

        # Diffusion step
        z = self._price_rng.gauss(0.0, 1.0)
        diff_ret = (cfg.drift - 0.5 * cfg.volatility ** 2) * cfg.dt + cfg.volatility * math.sqrt(cfg.dt) * z

        # Occasional price jump
        jump_ret = 0.0
        if self._price_rng.random() < cfg.jump_prob:
            jump_ret = self._price_rng.gauss(0.0, cfg.jump_std)
            regime = "JUMP"

        # Momentum burst activation or continuation
        if self._burst_remaining == 0 and self._price_rng.random() < cfg.burst_prob:
            self._burst_dir = 1 if self._price_rng.random() < 0.5 else -1
            self._burst_remaining = cfg.burst_length

        if self._burst_remaining > 0:
            # Directional drift accompanies momentum order flow
            diff_ret += self._burst_dir * cfg.volatility * 0.8
            if regime == "NORMAL":
                regime = "MOMENTUM_BURST"

        # Spoof-like book imbalance activation or continuation
        if self._spoof_remaining == 0 and self._price_rng.random() < cfg.spoof_prob:
            self._spoof_dir = 1 if self._price_rng.random() < 0.5 else -1
            self._spoof_remaining = cfg.spoof_length

        if self._spoof_remaining > 0 and regime == "NORMAL":
            regime = "SPOOF_BURST"

        pre_jump_val = max(cfg.tick_size, prev_val * math.exp(diff_ret))
        new_val = max(cfg.tick_size, prev_val * math.exp(diff_ret + jump_ret))
        non_jump_delta = pre_jump_val - prev_val
        jump_delta = new_val - pre_jump_val

        self._true_value = new_val
        return regime, non_jump_delta, jump_delta

    def _sample_poisson(self, lam: float) -> int:
        if lam <= 0.0:
            return 0
        limit = math.exp(-lam)
        k = 0
        prod = 1.0
        while prod > limit:
            k += 1
            prod *= self._flow_rng.random()
        return k - 1

    def _is_valid_quote(self, quote: QuoteAction) -> bool:
        if quote.bid_price is not None and quote.ask_price is not None:
            if quote.bid_price >= quote.ask_price:
                return False
        return True

    def _simulate_orders(
        self, quote: QuoteAction, timestamp: float
    ) -> tuple[list[FillEvent], dict[TraderType, int]]:
        cfg = self.config
        fills: list[FillEvent] = []
        counts: dict[TraderType, int] = {"NORMAL": 0, "INFORMED": 0, "MOMENTUM": 0}

        if not self._is_valid_quote(quote):
            return fills, counts

        rem_bid = max(0.0, quote.bid_size) if quote.bid_price is not None else 0.0
        rem_ask = max(0.0, quote.ask_size) if quote.ask_price is not None else 0.0

        rate = cfg.arrival_rate * (2.5 if self._burst_remaining > 0 else 1.0)
        n_orders = self._sample_poisson(rate)

        for _ in range(n_orders):
            trader_type = self._choose_trader_type()
            order_size = cfg.default_order_size
            order = self._generate_order(
                trader_type=trader_type,
                quote=quote,
                rem_bid=rem_bid,
                rem_ask=rem_ask,
            )
            if order is None:
                continue
            side, willingness = order

            if side == "BUY" and quote.ask_price is not None and rem_ask > 0.0:
                if quote.ask_price <= willingness:
                    fill_sz = min(order_size, rem_ask)
                    rem_ask -= fill_sz
                    fill = FillEvent(
                        fill_id=self._next_fill_id,
                        seq=self._seq,
                        timestamp=timestamp,
                        side="SELL",
                        price=quote.ask_price,
                        size=fill_sz,
                    )
                    self._next_fill_id += 1
                    fills.append(fill)
                    counts[trader_type] += 1
                    self._last_trade_price = quote.ask_price
                    self._last_trade_size = fill_sz
                    self._last_trade_side = "BUY"
            elif side == "SELL" and quote.bid_price is not None and rem_bid > 0.0:
                if quote.bid_price >= willingness:
                    fill_sz = min(order_size, rem_bid)
                    rem_bid -= fill_sz
                    fill = FillEvent(
                        fill_id=self._next_fill_id,
                        seq=self._seq,
                        timestamp=timestamp,
                        side="BUY",
                        price=quote.bid_price,
                        size=fill_sz,
                    )
                    self._next_fill_id += 1
                    fills.append(fill)
                    counts[trader_type] += 1
                    self._last_trade_price = quote.bid_price
                    self._last_trade_size = fill_sz
                    self._last_trade_side = "SELL"

        # Background market tape print (always consume RNG draws to keep flow stream invariant across agents)
        bg_roll = self._flow_rng.random()
        bg_side_roll = self._flow_rng.random()
        if not fills and bg_roll < 0.35:
            bg_side: Side = "BUY" if bg_side_roll < 0.5 else "SELL"
            bg_offset = cfg.base_half_spread * (1.0 if bg_side == "BUY" else -1.0)
            self._last_trade_price = round_to_tick(self._true_value + bg_offset, cfg.tick_size)
            self._last_trade_size = cfg.default_order_size
            self._last_trade_side = bg_side

        return fills, counts

    def _choose_trader_type(self) -> TraderType:
        if self._burst_remaining > 0 and self._flow_rng.random() < 0.8:
            return "MOMENTUM"
        if self._flow_rng.random() < self.config.informed_share:
            return "INFORMED"
        return "NORMAL"

    def _generate_order(
        self,
        trader_type: TraderType,
        quote: QuoteAction,
        rem_bid: float,
        rem_ask: float,
    ) -> tuple[Side, float] | None:
        cfg = self.config
        if trader_type == "INFORMED":
            # Informed traders know _true_value and pick off whichever quote is stale/mispriced.
            ask_edge = (
                self._true_value - quote.ask_price
                if (quote.ask_price is not None and rem_ask > 0.0)
                else -1.0
            )
            bid_edge = (
                quote.bid_price - self._true_value
                if (quote.bid_price is not None and rem_bid > 0.0)
                else -1.0
            )
            if ask_edge > 0.0 and ask_edge >= bid_edge:
                return "BUY", self._true_value
            if bid_edge > 0.0:
                return "SELL", self._true_value
            return None

        if trader_type == "MOMENTUM":
            side: Side = "BUY" if self._burst_dir >= 0 else "SELL"
            edge = 3.0 * cfg.base_half_spread
            willingness = self._true_value + (edge if side == "BUY" else -edge)
            return side, willingness

        # NORMAL noise trader: random direction with mild valuation noise
        side = "BUY" if self._flow_rng.random() < 0.5 else "SELL"
        noise = self._flow_rng.gauss(0.0, 2.0 * cfg.base_half_spread)
        willingness = self._true_value + noise
        return side, willingness

    def _build_snapshot(self, regime: RegimeType) -> MarketSnapshot:
        cfg = self.config
        # Public top-of-book includes tiny observation noise plus any spoof-like skew
        pub_noise = self._price_rng.gauss(0.0, cfg.tick_size * 1.5)
        spoof_shift = self._spoof_dir * cfg.spoof_skew if self._spoof_remaining > 0 else 0.0
        center = self._true_value + pub_noise + spoof_shift

        bid_half = cfg.base_half_spread
        ask_half = cfg.base_half_spread
        if self._spoof_remaining > 0:
            # Spoofers layer tight fake liquidity on the spoof side to pull perceived mid
            if self._spoof_dir > 0:
                bid_half = max(cfg.tick_size, cfg.base_half_spread * 0.25)
                ask_half = cfg.base_half_spread * 1.5
            elif self._spoof_dir < 0:
                ask_half = max(cfg.tick_size, cfg.base_half_spread * 0.25)
                bid_half = cfg.base_half_spread * 1.5

        best_bid = round_to_tick(max(cfg.tick_size, center - bid_half), cfg.tick_size)
        best_ask = round_to_tick(max(best_bid + cfg.tick_size, center + ask_half), cfg.tick_size)
        mid_price = round((best_bid + best_ask) * 0.5, 8)

        return MarketSnapshot(
            seq=self._seq,
            timestamp=self._seq * cfg.dt,
            best_bid=best_bid,
            best_ask=best_ask,
            mid_price=mid_price,
            last_trade_price=self._last_trade_price,
            last_trade_size=self._last_trade_size,
            last_trade_side=self._last_trade_side,
        )


class SimulatorAdapter(MarketAdapter):
    """Adapter wrapping ``AdversarialMarketSimulator`` behind ``MarketAdapter``."""

    def __init__(self, simulator: AdversarialMarketSimulator) -> None:
        self._sim = simulator

    def reset(self, seed: int | None = None) -> MarketSnapshot:
        return self._sim.reset(seed=seed)

    def step(self, quote: QuoteAction) -> tuple[MarketSnapshot | None, list[FillEvent]]:
        return self._sim.step(quote)

    def is_done(self) -> bool:
        return self._sim.is_done
