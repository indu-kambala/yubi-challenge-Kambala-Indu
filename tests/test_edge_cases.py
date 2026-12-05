"""Edge-case tests for Phase 4: NaN, Inf, stale, out-of-order, missing, and crossed data."""

import math

from src.agents import GlassBoxAgent
from src.types import MarketSnapshot


def test_nan_and_inf_snapshots_pull_quotes_without_corrupting_state() -> None:
    agent = GlassBoxAgent()
    s1 = MarketSnapshot(1, 1.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    q1 = agent.on_snapshot(s1, [], inventory=0.0, pnl=0.0)
    assert q1.bid_price is not None and q1.ask_price is not None

    s_nan = MarketSnapshot(2, 2.0, math.nan, 100.05, math.nan, 100.0, 1.0, "BUY")
    q_nan = agent.on_snapshot(s_nan, [], inventory=0.0, pnl=0.0)
    assert q_nan.bid_price is None and q_nan.ask_price is None

    s_inf = MarketSnapshot(3, 3.0, 99.95, math.inf, math.inf, 100.0, 1.0, "BUY")
    q_inf = agent.on_snapshot(s_inf, [], inventory=0.0, pnl=0.0)
    assert q_inf.bid_price is None and q_inf.ask_price is None

    # Next valid tick must recover cleanly with finite fair value
    s4 = MarketSnapshot(4, 4.0, 99.96, 100.06, 100.01, 100.01, 1.0, "BUY")
    q4 = agent.on_snapshot(s4, [], inventory=0.0, pnl=0.0)
    assert q4.bid_price is not None and q4.ask_price is not None
    assert math.isfinite(q4.bid_price) and math.isfinite(q4.ask_price)


def test_crossed_input_book_pulls_quotes() -> None:
    agent = GlassBoxAgent()
    s_crossed = MarketSnapshot(1, 1.0, 100.10, 100.00, 100.05, 100.0, 1.0, "BUY")
    q = agent.on_snapshot(s_crossed, [], inventory=0.0, pnl=0.0)
    assert q.bid_price is None and q.ask_price is None
    assert agent.last_explanation is not None
    assert agent.last_explanation.risk_override == "BAD_DATA_CROSSED_BOOK"


def test_out_of_order_and_stale_snapshots_pull_quotes() -> None:
    agent = GlassBoxAgent()
    s1 = MarketSnapshot(10, 10.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    assert agent.on_snapshot(s1, [], 0.0, 0.0).bid_price is not None

    # Out-of-order seq
    s_old = MarketSnapshot(9, 11.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    q_old = agent.on_snapshot(s_old, [], 0.0, 0.0)
    assert q_old.bid_price is None and q_old.ask_price is None
    assert agent.last_explanation is not None
    assert agent.last_explanation.risk_override == "BAD_DATA_OUT_OF_ORDER"

    # Stale timestamp jump (> max_stale_dt=5.0)
    s_stale = MarketSnapshot(11, 25.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    q_stale = agent.on_snapshot(s_stale, [], 0.0, 0.0)
    assert q_stale.bid_price is None and q_stale.ask_price is None
    assert agent.last_explanation is not None
    assert agent.last_explanation.risk_override == "BAD_DATA_STALE"

    # Normal cadence resumes cleanly
    s_ok = MarketSnapshot(12, 26.0, 99.95, 100.05, 100.0, 100.0, 1.0, "BUY")
    q_ok = agent.on_snapshot(s_ok, [], 0.0, 0.0)
    assert q_ok.bid_price is not None and q_ok.ask_price is not None


def test_missing_book_falls_back_to_last_trade_and_fully_missing_pulls() -> None:
    agent = GlassBoxAgent()
    s_trade_only = MarketSnapshot(1, 1.0, None, None, None, 100.25, 1.0, "BUY")
    q_ok = agent.on_snapshot(s_trade_only, [], 0.0, 0.0)
    assert q_ok.bid_price is not None and q_ok.ask_price is not None
    assert q_ok.bid_price < 100.25 < q_ok.ask_price

    s_empty = MarketSnapshot(2, 2.0, None, None, None, None, 0.0, None)
    q_empty = agent.on_snapshot(s_empty, [], 0.0, 0.0)
    assert q_empty.bid_price is None and q_empty.ask_price is None
