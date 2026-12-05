"""Phase 3-5: GlassBox adaptive market-making agent with risk controls and explainability."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.agents.base import MarketAgent
from src.explain import QuoteExplanation, build_quote_explanation
from src.risk import RiskConfig, RiskManager
from src.simulator import round_to_tick
from src.types import FillEvent, MarketSnapshot, QuoteAction


@dataclass(frozen=True)
class GlassBoxConfig:
    """Configuration for the GlassBox adaptive market maker."""

    tick_size: float = 0.01
    base_size: float = 1.0
    min_size: float = 0.25

    # Fair value estimator (Huber-clipped EWMA)
    fv_alpha: float = 0.95
    fv_clip_sigma: float = 2.5

    # Realized volatility estimator (EWMA)
    vol_lambda: float = 0.08
    regime_vol_lambda: float = 0.03
    init_vol: float = 0.0008
    min_half_spread: float = 0.05
    vol_spread_mult: float = 1.40

    # Avellaneda-Stoikov inventory skew: r = S_hat - q * gamma * sigma^2 * tau
    gamma: float = 0.70
    horizon_tau: float = 2.0
    skew_vol_floor: float = 0.12
    max_skew: float = 0.35

    # Post-fill adverse selection / toxicity detector
    markout_horizon: int = 5
    tox_decay: float = 0.08
    tox_spread_max: float = 0.20
    tox_size_shrink: float = 0.75
    tox_streak_threshold: int = 3
    tox_streak_bump: float = 0.12

    # Modular feature toggles (used for ablation tests in Phase 7)
    use_robust_fv: bool = True
    use_vol_spread: bool = True
    use_inventory_skew: bool = True
    use_toxicity: bool = True


@dataclass(frozen=True)
class QuoteComponents:
    """Intermediate math terms captured for explainability and diagnostics."""

    raw_mid: float | None
    fair_value: float
    dollar_vol: float
    vol_half_spread: float
    inventory_skew: float
    reservation_price: float
    toxicity_score: float
    toxicity_spread: float
    bid_price: float | None
    ask_price: float | None
    bid_size: float
    ask_size: float


class GlassBoxAgent(MarketAgent):
    """Adaptive market maker with risk controls, extreme-vol protection, and full explainability."""

    name = "GlassBox"

    def __init__(
        self,
        config: GlassBoxConfig | None = None,
        risk_config: RiskConfig | None = None,
    ) -> None:
        self.config = config or GlassBoxConfig()
        self.risk = RiskManager(risk_config)
        self._fair_value: float | None = None
        self._last_obs_price: float | None = None
        self._vol_sq: float = self.config.init_vol ** 2
        self._regime_vol_sq: float = self.config.init_vol ** 2
        self._toxicity: float = 0.0
        # Each entry: [side_sign (+1 BUY / -1 SELL), fill_price, ticks_remaining, max_adverse_seen]
        self._pending_markouts: list[list[float]] = []
        self._streak_side: int = 0
        self._streak_count: int = 0
        self.last_components: QuoteComponents | None = None
        self.last_explanation: QuoteExplanation | None = None

    def reset(self) -> None:
        self.risk.reset()
        self._fair_value = None
        self._last_obs_price = None
        self._vol_sq = self.config.init_vol ** 2
        self._regime_vol_sq = self.config.init_vol ** 2
        self._toxicity = 0.0
        self._pending_markouts = []
        self._streak_side = 0
        self._streak_count = 0
        self.last_components = None
        self.last_explanation = None

    def _extract_public_price(self, snapshot: MarketSnapshot) -> float | None:
        if (
            snapshot.best_bid is not None
            and snapshot.best_ask is not None
            and math.isfinite(snapshot.best_bid)
            and math.isfinite(snapshot.best_ask)
            and snapshot.best_bid > 0.0
            and snapshot.best_bid < snapshot.best_ask
        ):
            return 0.5 * (snapshot.best_bid + snapshot.best_ask)
        if snapshot.mid_price is not None and math.isfinite(snapshot.mid_price) and snapshot.mid_price > 0.0:
            return snapshot.mid_price
        if (
            snapshot.last_trade_price is not None
            and math.isfinite(snapshot.last_trade_price)
            and snapshot.last_trade_price > 0.0
        ):
            return snapshot.last_trade_price
        return None

    def _update_volatility(self, obs_price: float) -> tuple[float, float]:
        cfg = self.config
        if self._last_obs_price is not None and self._last_obs_price > 0.0:
            ret = (obs_price - self._last_obs_price) / self._last_obs_price
            self._vol_sq = (1.0 - cfg.vol_lambda) * self._vol_sq + cfg.vol_lambda * (ret * ret)
            # Clip extreme 1-tick spikes when updating regime volatility so spoofs do not false-trigger
            clipped_ret = max(-0.004, min(0.004, ret))
            self._regime_vol_sq = (
                (1.0 - cfg.regime_vol_lambda) * self._regime_vol_sq
                + cfg.regime_vol_lambda * (clipped_ret * clipped_ret)
            )
        self._last_obs_price = obs_price
        return math.sqrt(max(0.0, self._vol_sq)), math.sqrt(max(0.0, self._regime_vol_sq))

    def _update_fair_value(self, obs_price: float, sigma_dollar: float) -> float:
        cfg = self.config
        if self._fair_value is None or not cfg.use_robust_fv:
            self._fair_value = obs_price
            return self._fair_value

        clip_band = max(cfg.tick_size * 2.0, cfg.fv_clip_sigma * sigma_dollar)
        innovation = obs_price - self._fair_value
        clipped_innov = max(-clip_band, min(clip_band, innovation))
        self._fair_value = self._fair_value + cfg.fv_alpha * clipped_innov
        return self._fair_value

    def _update_toxicity(self, fills: list[FillEvent], obs_price: float, sigma_dollar: float) -> float:
        cfg = self.config
        if not cfg.use_toxicity:
            self._toxicity = 0.0
            return 0.0

        self._toxicity *= 1.0 - cfg.tox_decay

        for fill in fills:
            sign = 1.0 if fill.side == "BUY" else -1.0
            self._pending_markouts.append([sign, fill.price, float(cfg.markout_horizon), 0.0])

            int_sign = 1 if fill.side == "BUY" else -1
            if int_sign == self._streak_side:
                self._streak_count += 1
            else:
                self._streak_side = int_sign
                self._streak_count = 1
            if self._streak_count >= cfg.tox_streak_threshold:
                self._toxicity = min(1.0, self._toxicity + cfg.tox_streak_bump)

        tox_scale = max(cfg.tick_size * 5.0, 1.5 * sigma_dollar)
        next_pending: list[list[float]] = []
        for entry in self._pending_markouts:
            sign, fill_price, ticks_left, max_adv_seen = entry
            adverse = max(0.0, sign * (fill_price - obs_price))
            delta_adv = max(0.0, adverse - max_adv_seen)
            if delta_adv > 0.0:
                self._toxicity = min(1.0, self._toxicity + delta_adv / tox_scale)
                entry[3] = adverse
            entry[2] = ticks_left - 1.0
            if entry[2] > 0.0:
                next_pending.append(entry)
        self._pending_markouts = next_pending

        return max(0.0, min(1.0, self._toxicity))

    def _pull_all(
        self, snapshot: MarketSnapshot, inventory: float, risk_override: str
    ) -> QuoteAction:
        exp = build_quote_explanation(
            seq=snapshot.seq,
            timestamp=snapshot.timestamp,
            fair_value=None,
            volatility=0.0,
            vol_half_spread=0.0,
            inventory=inventory,
            inventory_adjustment=0.0,
            toxicity_score=self._toxicity,
            bid_toxicity_adj=0.0,
            ask_toxicity_adj=0.0,
            risk_override=risk_override,
            final_bid=None,
            final_ask=None,
            final_bid_size=0.0,
            final_ask_size=0.0,
        )
        self.last_components = None
        self.last_explanation = exp
        return QuoteAction(None, None, 0.0, 0.0, exp.reason)

    def on_snapshot(
        self,
        snapshot: MarketSnapshot,
        fills: list[FillEvent],
        inventory: float,
        pnl: float,
    ) -> QuoteAction:
        cfg = self.config

        # Phase 4A: Bad/stale/crossed/out-of-order market data check (always pull on invalid data)
        validation = self.risk.validate_snapshot(snapshot)
        if not validation.is_valid or validation.reference_price is None:
            return self._pull_all(snapshot, inventory, validation.reason)

        # Phase 4B: Kill switch check (if flat, pull all; if holding inventory, compute reduce-only exit)
        kill_active = self.risk.update_kill_switch(inventory=inventory, pnl=pnl)
        if kill_active and abs(inventory) <= 1e-9:
            return self._pull_all(snapshot, inventory, self.risk.kill_reason)

        obs_price = validation.reference_price

        # 1. Online realized volatility (fast + smoothed regime vol)
        sigma_ret, regime_vol_ret = self._update_volatility(obs_price)
        prelim_fv = self._fair_value if self._fair_value is not None else obs_price
        sigma_dollar = sigma_ret * prelim_fv

        # 2. Robust fair value estimate
        fair_value = self._update_fair_value(obs_price, sigma_dollar)
        sigma_dollar = sigma_ret * fair_value

        # 3. Volatility-based base half-spread
        vol_half_spread = (
            max(cfg.min_half_spread, cfg.vol_spread_mult * sigma_dollar)
            if cfg.use_vol_spread
            else cfg.min_half_spread
        )

        # 4. Avellaneda-Stoikov inventory skew: r = S_hat - q * gamma * sigma^2 * tau
        if cfg.use_inventory_skew:
            eff_sigma = max(sigma_dollar, cfg.skew_vol_floor)
            raw_skew = inventory * cfg.gamma * (eff_sigma ** 2) * cfg.horizon_tau
            inv_skew = max(-cfg.max_skew, min(cfg.max_skew, raw_skew))
        else:
            inv_skew = 0.0
        inv_adjustment = -inv_skew
        reservation_price = fair_value + inv_adjustment

        # 5. Asymmetric toxicity defense (protects risk-increasing side, keeps unwind eager)
        toxicity = self._update_toxicity(fills, obs_price, sigma_dollar)
        tox_spread = cfg.tox_spread_max * toxicity if cfg.use_toxicity else 0.0
        if inventory > 0.5:
            bid_tox_adj = tox_spread
            ask_tox_adj = 0.25 * tox_spread
        elif inventory < -0.5:
            bid_tox_adj = 0.25 * tox_spread
            ask_tox_adj = tox_spread
        else:
            bid_tox_adj = tox_spread
            ask_tox_adj = tox_spread

        raw_bid = round_to_tick(reservation_price - (vol_half_spread + bid_tox_adj), cfg.tick_size)
        raw_ask = round_to_tick(reservation_price + (vol_half_spread + ask_tox_adj), cfg.tick_size)
        if raw_bid >= raw_ask:
            raw_ask = round_to_tick(raw_bid + cfg.tick_size, cfg.tick_size)

        size_factor = max(0.0, 1.0 - cfg.tox_size_shrink * toxicity)
        shrunk_size = round(max(cfg.min_size, cfg.base_size * size_factor), 4)
        if kill_active:
            raw_bid_sz, raw_ask_sz = cfg.base_size, cfg.base_size
        elif inventory > 0.5:
            raw_bid_sz, raw_ask_sz = shrunk_size, cfg.base_size
        elif inventory < -0.5:
            raw_bid_sz, raw_ask_sz = cfg.base_size, shrunk_size
        else:
            raw_bid_sz, raw_ask_sz = shrunk_size, shrunk_size

        # Phase 4C: Enforce hard inventory limit, extreme-vol rule, and no-crossed-quotes
        final_quote, risk_override = self.risk.enforce(
            QuoteAction(raw_bid, raw_ask, raw_bid_sz, raw_ask_sz),
            inventory=inventory,
            rel_vol=regime_vol_ret,
        )

        # Phase 5: Construct exact explanation from actual calculation terms
        exp_fv = None if (final_quote.bid_price is None and final_quote.ask_price is None) else fair_value
        exp = build_quote_explanation(
            seq=snapshot.seq,
            timestamp=snapshot.timestamp,
            fair_value=exp_fv,
            volatility=sigma_dollar,
            vol_half_spread=vol_half_spread,
            inventory=inventory,
            inventory_adjustment=inv_adjustment,
            toxicity_score=toxicity,
            bid_toxicity_adj=bid_tox_adj,
            ask_toxicity_adj=ask_tox_adj,
            risk_override=risk_override,
            final_bid=final_quote.bid_price,
            final_ask=final_quote.ask_price,
            final_bid_size=final_quote.bid_size,
            final_ask_size=final_quote.ask_size,
        )

        self.last_components = QuoteComponents(
            raw_mid=obs_price,
            fair_value=fair_value,
            dollar_vol=sigma_dollar,
            vol_half_spread=vol_half_spread,
            inventory_skew=inv_skew,
            reservation_price=reservation_price,
            toxicity_score=toxicity,
            toxicity_spread=tox_spread,
            bid_price=final_quote.bid_price,
            ask_price=final_quote.ask_price,
            bid_size=final_quote.bid_size,
            ask_size=final_quote.ask_size,
        )
        self.last_explanation = exp

        return QuoteAction(
            bid_price=final_quote.bid_price,
            ask_price=final_quote.ask_price,
            bid_size=final_quote.bid_size,
            ask_size=final_quote.ask_size,
            reason=exp.reason,
        )
