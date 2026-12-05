"""Invariant tests for Phase 4: inventory limits, no crossed quotes, kill switch, and vol halt."""

from src.agents import GlassBoxAgent
from src.agents.glassbox import GlassBoxConfig
from src.engine import run_simulator_episode
from src.risk import RiskConfig
from src.simulator import SimConfig
from src.types import MarketSnapshot


def _snap(seq: int, price: float, spread: float = 0.10, ts: float | None = None) -> MarketSnapshot:
    half = spread * 0.5
    return MarketSnapshot(
        seq=seq,
        timestamp=float(seq) if ts is None else ts,
        best_bid=round(price - half, 4),
        best_ask=round(price + half, 4),
        mid_price=price,
        last_trade_price=price,
        last_trade_size=1.0,
        last_trade_side="BUY",
    )


def test_inventory_never_exceeds_limit_even_if_all_orders_fill() -> None:
    max_inv = 4.0
    agent = GlassBoxAgent(risk_config=RiskConfig(max_inventory=max_inv, use_extreme_vol_halt=False))

    # Near long limit: remaining buy room is only 0.35
    q_near_long = agent.on_snapshot(_snap(1, 100.0), [], inventory=3.65, pnl=0.0)
    assert q_near_long.bid_size <= 0.35 + 1e-9
    assert 3.65 + q_near_long.bid_size <= max_inv + 1e-9

    # Exactly at long limit: bid must be completely pulled, ask still allowed
    q_at_long = agent.on_snapshot(_snap(2, 100.0), [], inventory=4.0, pnl=0.0)
    assert q_at_long.bid_price is None and q_at_long.bid_size == 0.0
    assert q_at_long.ask_price is not None and q_at_long.ask_size > 0.0

    # Near short limit: remaining sell room is only 0.25
    q_near_short = agent.on_snapshot(_snap(3, 100.0), [], inventory=-3.75, pnl=0.0)
    assert q_near_short.ask_size <= 0.25 + 1e-9
    assert abs(-3.75 - q_near_short.ask_size) <= max_inv + 1e-9

    # Exactly at short limit: ask must be pulled
    q_at_short = agent.on_snapshot(_snap(4, 100.0), [], inventory=-4.0, pnl=0.0)
    assert q_at_short.ask_price is None and q_at_short.ask_size == 0.0
    assert q_at_short.bid_price is not None and q_at_short.bid_size > 0.0


def test_stress_episode_respects_inventory_cap_and_bid_below_ask() -> None:
    max_inv = 5.0
    stress_cfg = SimConfig(
        n_steps=800,
        arrival_rate=6.0,
        volatility=0.0020,
        jump_prob=0.03,
        burst_prob=0.05,
        spoof_prob=0.04,
    )
    agent = GlassBoxAgent(
        risk_config=RiskConfig(max_inventory=max_inv, max_loss=500.0, max_drawdown=500.0, use_extreme_vol_halt=False)
    )
    res = run_simulator_episode(agent, seed=314, sim_config=stress_cfg)
    assert res.metrics.max_abs_inventory <= max_inv + 1e-9

    for tr in res.traces:
        assert abs(tr.inventory) <= max_inv + 1e-9
        if tr.quote.bid_price is not None and tr.quote.ask_price is not None:
            assert tr.quote.bid_price < tr.quote.ask_price


def test_kill_switch_latches_on_max_loss_and_max_drawdown() -> None:
    agent_loss = GlassBoxAgent(risk_config=RiskConfig(max_loss=15.0, max_drawdown=100.0))
    q_ok = agent_loss.on_snapshot(_snap(1, 100.0), [], inventory=0.0, pnl=-5.0)
    assert q_ok.bid_price is not None

    q_tripped = agent_loss.on_snapshot(_snap(2, 100.0), [], inventory=0.0, pnl=-15.5)
    assert q_tripped.bid_price is None and q_tripped.ask_price is None
    assert agent_loss.risk.kill_switch_active is True

    # Even if PnL improves later, kill switch stays latched
    q_later = agent_loss.on_snapshot(_snap(3, 100.0), [], inventory=0.0, pnl=10.0)
    assert q_later.bid_price is None and q_later.ask_price is None

    # Drawdown kill switch test: peak +20, drop to +4 -> drawdown = 16 >= 15
    # With inventory=+1.0, kill switch allows ONLY a reduce-only ask <= 1.0 (never flips or increases)
    agent_dd = GlassBoxAgent(risk_config=RiskConfig(max_loss=100.0, max_drawdown=15.0))
    agent_dd.on_snapshot(_snap(1, 100.0), [], inventory=0.0, pnl=20.0)
    q_dd = agent_dd.on_snapshot(_snap(2, 100.0), [], inventory=1.0, pnl=4.0)
    assert q_dd.bid_price is None and q_dd.bid_size == 0.0
    assert q_dd.ask_price is not None and 0.0 < q_dd.ask_size <= 1.0
    assert agent_dd.risk.kill_reason == "KILL_SWITCH_MAX_DRAWDOWN"

    # With tiny short inventory -0.30, kill switch allows ONLY reduce-only bid <= 0.30 (cannot flip positive)
    q_short_dd = agent_dd.on_snapshot(_snap(3, 100.0), [], inventory=-0.30, pnl=10.0)
    assert q_short_dd.ask_price is None and q_short_dd.ask_size == 0.0
    assert q_short_dd.bid_price is not None and 0.0 < q_short_dd.bid_size <= 0.30

    # Once flat again, kill switch stays latched and pulls both sides
    q_flat_dd = agent_dd.on_snapshot(_snap(4, 100.0), [], inventory=0.0, pnl=15.0)
    assert q_flat_dd.bid_price is None and q_flat_dd.ask_price is None


def test_kill_switch_reduce_only_never_increases_or_flips_position() -> None:
    # Tight loss limit + high informed stress so kill switch trips mid-episode while holding inventory
    agent = GlassBoxAgent(
        risk_config=RiskConfig(max_inventory=8.0, max_loss=0.4, max_drawdown=0.4, use_extreme_vol_halt=False)
    )
    cfg = SimConfig(n_steps=600, volatility=0.0025, informed_share=0.5, arrival_rate=4.0)
    res = run_simulator_episode(agent, seed=4242, sim_config=cfg)
    assert agent.risk.kill_switch_active is True

    # Find first tick after kill switch latched and verify |inv| never grows or flips sign
    tripped_idx = next(
        i for i, tr in enumerate(res.traces)
        if tr.explanation is not None and "KILL_SWITCH" in tr.explanation.risk_override
    )
    inv_at_trip = res.traces[tripped_idx].inventory
    for tr in res.traces[tripped_idx + 1:]:
        if abs(inv_at_trip) <= 1e-9:
            assert abs(tr.inventory) <= 1e-9
        elif inv_at_trip > 0:
            assert -1e-9 <= tr.inventory <= inv_at_trip + 1e-9
        else:
            assert inv_at_trip - 1e-9 <= tr.inventory <= 1e-9


def test_extreme_vol_halts_flat_and_safely_unwinds_existing_inventory() -> None:
    agent = GlassBoxAgent(
        config=GlassBoxConfig(regime_vol_lambda=0.50, init_vol=0.0004),
        risk_config=RiskConfig(vol_reduce_threshold=0.0010, vol_halt_threshold=0.0012),
    )
    # Feed calm initial tick, then sustained large public moves (> 0.12% per tick)
    prices = [100.0, 100.35, 99.95, 100.40, 99.90, 100.35]
    for i, px in enumerate(prices, start=1):
        agent.on_snapshot(_snap(i, px), [], inventory=0.0, pnl=0.0)

    # Flat in extreme vol -> halt both sides
    q_flat = agent.on_snapshot(_snap(7, 100.0), [], inventory=0.0, pnl=0.0)
    assert q_flat.bid_price is None and q_flat.ask_price is None
    assert agent.last_explanation is not None
    assert agent.last_explanation.risk_override == "EXTREME_VOL_HALT"

    # Holding long +0.50 in extreme vol -> pull bid, allow ask <= 0.50 to safely unwind
    q_long = agent.on_snapshot(_snap(8, 100.25), [], inventory=0.50, pnl=0.0)
    assert q_long.bid_price is None and q_long.bid_size == 0.0
    assert q_long.ask_price is not None and 0.0 < q_long.ask_size <= 0.50
    assert agent.last_explanation is not None
    assert agent.last_explanation.risk_override == "EXTREME_VOL_UNWIND"

    # Holding short -0.50 in extreme vol -> pull ask, allow bid <= 0.50 to safely unwind
    q_short = agent.on_snapshot(_snap(9, 100.0), [], inventory=-0.50, pnl=0.0)
    assert q_short.ask_price is None and q_short.ask_size == 0.0
    assert q_short.bid_price is not None and 0.0 < q_short.bid_size <= 0.50
