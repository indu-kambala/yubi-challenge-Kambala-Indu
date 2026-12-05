"""Unit and behavioral tests for Phase 2 (ledger/engine/baseline) and Phase 3 (GlassBox)."""

from src.agents import BaselineFixedSpreadAgent, GlassBoxAgent, NeverQuoteAgent
from src.agents.glassbox import GlassBoxConfig
from src.engine import compute_episode_sharpe, run_simulator_episode
from src.explain import reconstruct_quote_from_explanation
from src.ledger import AccountingLedger
from src.risk import RiskConfig
from src.simulator import SimConfig
from src.types import FillEvent, MarketSnapshot


def test_ledger_reconciles_after_every_fill_and_deduplicates() -> None:
    ledger = AccountingLedger(initial_cash=0.0)
    f1 = FillEvent(fill_id=1, seq=1, timestamp=1.0, side="BUY", price=100.0, size=2.0)
    f2 = FillEvent(fill_id=2, seq=2, timestamp=2.0, side="SELL", price=100.5, size=1.0)
    f_dup = FillEvent(fill_id=2, seq=2, timestamp=2.0, side="SELL", price=100.5, size=1.0)

    assert ledger.apply_fill(f1) is True
    ledger.assert_reconciled(mark_price=100.2)
    assert ledger.inventory == 2.0
    assert ledger.cash == -200.0
    assert abs(ledger.equity(100.2) - 0.4) < 1e-9

    assert ledger.apply_fill(f2) is True
    assert ledger.apply_fill(f_dup) is False  # Duplicate fill_id ignored
    ledger.assert_reconciled(mark_price=100.5)
    assert ledger.inventory == 1.0
    assert ledger.cash == -99.5
    assert abs(ledger.equity(100.5) - 1.0) < 1e-9


def test_both_agents_determinism_and_reconciliation_on_same_seed() -> None:
    cfg = SimConfig(n_steps=400)
    r1 = run_simulator_episode(BaselineFixedSpreadAgent(), seed=55, sim_config=cfg)
    r2 = run_simulator_episode(BaselineFixedSpreadAgent(), seed=55, sim_config=cfg)
    g1 = run_simulator_episode(GlassBoxAgent(), seed=55, sim_config=cfg)
    g2 = run_simulator_episode(GlassBoxAgent(), seed=55, sim_config=cfg)

    assert r1.metrics.final_pnl == r2.metrics.final_pnl
    assert g1.metrics.final_pnl == g2.metrics.final_pnl
    assert r1.traces[0].snapshot == g1.traces[0].snapshot
    for tr in r1.traces + g1.traces:
        assert abs(tr.equity - (tr.cash + tr.inventory * tr.mark_price)) < 1e-7


def test_glassbox_inventory_skew_direction() -> None:
    agent = GlassBoxAgent(GlassBoxConfig(use_robust_fv=False))
    s1 = MarketSnapshot(1, 1.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    s2 = MarketSnapshot(2, 2.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    s3 = MarketSnapshot(3, 3.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    q_flat = agent.on_snapshot(s1, [], inventory=0.0, pnl=0.0)
    q_long = agent.on_snapshot(s2, [], inventory=4.0, pnl=0.0)
    q_short = agent.on_snapshot(s3, [], inventory=-4.0, pnl=0.0)

    assert q_long.bid_price is not None and q_flat.bid_price is not None and q_short.bid_price is not None
    assert q_long.ask_price is not None and q_flat.ask_price is not None and q_short.ask_price is not None
    assert q_long.bid_price < q_flat.bid_price < q_short.bid_price
    assert q_long.ask_price < q_flat.ask_price < q_short.ask_price


def test_glassbox_toxicity_widens_spread_and_shrinks_size() -> None:
    agent = GlassBoxAgent(GlassBoxConfig(use_robust_fv=False))
    s1 = MarketSnapshot(1, 1.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    q_calm = agent.on_snapshot(s1, [], inventory=0.0, pnl=0.0)

    # Agent bought at 100.00, then price drops sharply to 99.70 -> toxic adverse selection
    toxic_fill = FillEvent(fill_id=1, seq=1, timestamp=1.0, side="BUY", price=100.0, size=1.0)
    s2 = MarketSnapshot(2, 2.0, 99.65, 99.75, 99.70, 99.70, 1.0, "SELL")
    q_toxic = agent.on_snapshot(s2, [toxic_fill], inventory=1.0, pnl=-0.30)

    assert q_calm.bid_price is not None and q_calm.ask_price is not None
    assert q_toxic.bid_price is not None and q_toxic.ask_price is not None
    calm_spread = q_calm.ask_price - q_calm.bid_price
    toxic_spread = q_toxic.ask_price - q_toxic.bid_price
    assert toxic_spread > calm_spread
    assert q_toxic.bid_size < q_calm.bid_size
    assert agent.last_components is not None and agent.last_components.toxicity_score > 0.0


def test_glassbox_spoof_spike_is_damped_by_clipped_fv() -> None:
    agent = GlassBoxAgent()
    s1 = MarketSnapshot(1, 1.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    agent.on_snapshot(s1, [], inventory=0.0, pnl=0.0)
    # Sudden +1.00 spoof spike in public top-of-book
    s_spoof = MarketSnapshot(2, 2.0, 100.98, 101.02, 101.0, 100.0, 1.0, "BUY")
    agent.on_snapshot(s_spoof, [], inventory=0.0, pnl=0.0)
    assert agent.last_components is not None
    assert 100.0 < agent.last_components.fair_value < 100.90


def test_glassbox_asymmetric_unwind_preserves_exit_size() -> None:
    agent = GlassBoxAgent(GlassBoxConfig(use_robust_fv=False))
    s1 = MarketSnapshot(1, 1.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    agent.on_snapshot(s1, [], inventory=0.0, pnl=0.0)
    toxic_fill = FillEvent(fill_id=1, seq=1, timestamp=1.0, side="BUY", price=100.0, size=1.0)
    s2 = MarketSnapshot(2, 2.0, 99.65, 99.75, 99.70, 99.70, 1.0, "SELL")
    q_long_toxic = agent.on_snapshot(s2, [toxic_fill], inventory=2.0, pnl=-0.60)
    # Long inventory: bid shrinks to protect against more buys, ask stays full size to unwind
    assert q_long_toxic.bid_size < q_long_toxic.ask_size
    assert q_long_toxic.ask_size == agent.config.base_size


def test_episode_sharpe_is_unannualized() -> None:
    # Step diffs: [+1, +3, +1, +3] -> mean = 2.0, stdev = sqrt(4/3) = 1.1547005...
    sharpe = compute_episode_sharpe([0.0, 1.0, 4.0, 5.0, 8.0])
    assert abs(sharpe - (2.0 / (4.0 / 3.0) ** 0.5)) < 1e-9


def test_never_quote_agent_always_zero_pnl() -> None:
    res = run_simulator_episode(NeverQuoteAgent(), seed=77, sim_config=SimConfig(n_steps=200))
    assert res.metrics.total_fills == 0
    assert res.metrics.total_volume == 0.0
    assert res.metrics.final_pnl == 0.0
    assert res.metrics.pnl_decomp is not None
    assert res.metrics.pnl_decomp.sum_of_parts == 0.0


def test_pnl_decomposition_sums_exactly_to_total_pnl() -> None:
    cfg = SimConfig(n_steps=500)
    for agent in (BaselineFixedSpreadAgent(), GlassBoxAgent()):
        res = run_simulator_episode(agent, seed=88, sim_config=cfg)
        d = res.metrics.pnl_decomp
        assert d is not None
        assert abs(d.sum_of_parts - res.metrics.final_pnl) < 1e-6
        assert d.spread_earned >= 0.0
        assert d.adverse_selection_loss <= 0.0


def test_every_explanation_reproduces_actual_bid_and_ask() -> None:
    cfg = SimConfig(n_steps=500, jump_prob=0.01, burst_prob=0.02, spoof_prob=0.02)
    agent = GlassBoxAgent(
        risk_config=RiskConfig(max_inventory=4.0, vol_reduce_threshold=0.0010, vol_halt_threshold=0.0013)
    )
    res = run_simulator_episode(agent, seed=1234, sim_config=cfg)
    assert len(res.traces) == 500

    for tr in res.traces:
        exp = tr.explanation
        assert exp is not None
        assert exp.reason != ""
        rec_bid, rec_ask = reconstruct_quote_from_explanation(exp, tick_size=agent.config.tick_size)
        assert rec_bid == tr.quote.bid_price
        assert rec_ask == tr.quote.ask_price
