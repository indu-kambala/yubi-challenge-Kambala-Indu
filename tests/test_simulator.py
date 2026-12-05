"""Unit and invariant tests for Phase 1: AdversarialMarketSimulator and MarketAdapter."""

from dataclasses import fields

from src.simulator import AdversarialMarketSimulator, SimConfig, SimulatorAdapter
from src.types import MarketSnapshot, QuoteAction


def _run_episode(seed: int, n_steps: int = 400) -> tuple[list[float | None], list[int], float]:
    cfg = SimConfig(n_steps=n_steps)
    sim = AdversarialMarketSimulator(config=cfg, seed=seed)
    adapter = SimulatorAdapter(sim)

    snap = adapter.reset(seed=seed)
    mids: list[float | None] = [snap.mid_price]
    fill_ids: list[int] = []

    while not adapter.is_done():
        mid = snap.mid_price or cfg.initial_price
        quote = QuoteAction(
            bid_price=round(mid - 0.04, 2),
            ask_price=round(mid + 0.04, 2),
            bid_size=2.0,
            ask_size=2.0,
        )
        next_snap, fills = adapter.step(quote)
        fill_ids.extend(f.fill_id for f in fills)
        if next_snap is None:
            break
        snap = next_snap
        mids.append(snap.mid_price)

    return mids, fill_ids, sim.current_true_value


def test_determinism_same_seed_gives_identical_results() -> None:
    mids1, fills1, tv1 = _run_episode(seed=123)
    mids2, fills2, tv2 = _run_episode(seed=123)
    assert mids1 == mids2
    assert fills1 == fills2
    assert tv1 == tv2


def test_different_seeds_produce_different_paths() -> None:
    mids1, _, tv1 = _run_episode(seed=101)
    mids2, _, tv2 = _run_episode(seed=202)
    assert mids1 != mids2 or tv1 != tv2


def test_snapshot_exposes_only_public_fields() -> None:
    sim = AdversarialMarketSimulator(seed=7)
    snap = sim.reset(seed=7)
    names = {f.name for f in fields(MarketSnapshot)}
    assert names == {
        "seq",
        "timestamp",
        "best_bid",
        "best_ask",
        "mid_price",
        "last_trade_price",
        "last_trade_size",
        "last_trade_side",
    }
    assert snap.best_bid is not None and snap.best_ask is not None
    assert snap.best_bid < snap.best_ask


def test_fill_ids_unique_and_respect_quoted_size() -> None:
    cfg = SimConfig(n_steps=200, arrival_rate=5.0)
    sim = AdversarialMarketSimulator(config=cfg, seed=9)
    adapter = SimulatorAdapter(sim)
    snap = adapter.reset(seed=9)

    seen_ids: set[int] = set()
    while not adapter.is_done():
        mid = snap.mid_price or cfg.initial_price
        quote = QuoteAction(
            bid_price=round(mid - 0.02, 2),
            ask_price=round(mid + 0.02, 2),
            bid_size=1.5,
            ask_size=1.5,
        )
        next_snap, fills = adapter.step(quote)
        buy_vol = sum(f.size for f in fills if f.side == "BUY")
        sell_vol = sum(f.size for f in fills if f.side == "SELL")
        assert buy_vol <= 1.5 + 1e-9
        assert sell_vol <= 1.5 + 1e-9
        for f in fills:
            assert f.fill_id not in seen_ids
            seen_ids.add(f.fill_id)
        if next_snap is None:
            break
        snap = next_snap

    assert len(seen_ids) > 0


def test_crossed_quote_never_fills() -> None:
    sim = AdversarialMarketSimulator(config=SimConfig(n_steps=50, arrival_rate=4.0), seed=5)
    sim.reset(seed=5)
    for _ in range(50):
        _, fills = sim.step(
            QuoteAction(bid_price=101.0, ask_price=99.0, bid_size=5.0, ask_size=5.0)
        )
        assert fills == []


def test_informed_flow_picks_off_stale_quote() -> None:
    cfg = SimConfig(
        n_steps=30,
        volatility=0.0,
        jump_prob=0.0,
        burst_prob=0.0,
        spoof_prob=0.0,
        informed_share=1.0,
        arrival_rate=3.0,
    )
    sim = AdversarialMarketSimulator(config=cfg, seed=11)
    sim.reset(seed=11)
    # True value stays at 100.0; quote ask strictly below true value (99.50)
    _, fills = sim.step(QuoteAction(bid_price=98.0, ask_price=99.5, bid_size=2.0, ask_size=2.0))
    assert all(f.side == "SELL" and f.price == 99.5 for f in fills)
    assert len(fills) >= 1


def test_all_adversarial_regimes_can_trigger() -> None:
    cfg = SimConfig(n_steps=800, jump_prob=0.02, burst_prob=0.02, spoof_prob=0.02)
    sim = AdversarialMarketSimulator(config=cfg, seed=77)
    sim.reset(seed=77)
    for _ in range(800):
        sim.step(QuoteAction(bid_price=None, ask_price=None))
    regimes = {r.regime for r in sim.step_records}
    assert {"NORMAL", "JUMP", "MOMENTUM_BURST", "SPOOF_BURST"}.issubset(regimes)


def test_inject_attack_shifts_true_value_or_triggers_burst() -> None:
    cfg = SimConfig(n_steps=20, volatility=0.0, jump_prob=0.0, burst_prob=0.0, spoof_prob=0.0)
    sim = AdversarialMarketSimulator(config=cfg, seed=1)
    sim.reset(seed=1)
    before = sim.current_true_value
    sim.inject_attack("JUMP_UP")
    assert sim.current_true_value > before
    sim.inject_attack("SPOOF_DOWN")
    sim.step(QuoteAction(bid_price=None, ask_price=None))
    assert sim.step_records[-1].regime == "SPOOF_BURST"
