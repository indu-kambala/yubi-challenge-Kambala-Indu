"""Phase 6: Lightweight local HTTP server for side-by-side replay and adversarial attacks."""

from __future__ import annotations

import argparse
import json
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

from src.agents import BaselineFixedSpreadAgent, GlassBoxAgent
from src.investigate import REGIMES
from src.ledger import AccountingLedger
from src.simulator import AdversarialMarketSimulator, SimConfig, SimulatorAdapter
from src.types import FillEvent, MarketSnapshot, QuoteAction

AttackKind = Literal[
    "JUMP_UP", "JUMP_DOWN", "MOMENTUM_BUY", "MOMENTUM_SELL", "SPOOF_UP", "SPOOF_DOWN"
]
VALID_ATTACKS = {
    "JUMP_UP",
    "JUMP_DOWN",
    "MOMENTUM_BUY",
    "MOMENTUM_SELL",
    "SPOOF_UP",
    "SPOOF_DOWN",
}

HTML_PATH = Path(__file__).with_name("index.html")


class _BotRunner:
    """Single-bot stateful stepper sharing exact MarketAdapter contract."""

    def __init__(self, agent, sim: AdversarialMarketSimulator) -> None:
        self.agent = agent
        self.sim = sim
        self.adapter = SimulatorAdapter(sim)
        self.ledger = AccountingLedger(initial_cash=0.0)
        self.snap: MarketSnapshot = self.adapter.reset()
        self.agent.reset()
        self.pending_fills: list[FillEvent] = []
        self.last_mark: float = self.snap.mid_price or self.sim.config.initial_price
        self.frames: list[dict[str, Any]] = []

    def step_one(self) -> bool:
        if self.adapter.is_done():
            return False

        current_mark = self.snap.mid_price or self.snap.last_trade_price or self.last_mark
        self.last_mark = current_mark
        current_pnl = self.ledger.pnl(current_mark)

        quote: QuoteAction = self.agent.on_snapshot(
            snapshot=self.snap,
            fills=self.pending_fills,
            inventory=self.ledger.inventory,
            pnl=current_pnl,
        )

        next_snap, fills = self.adapter.step(quote)
        step_mark = (
            next_snap.mid_price
            if (next_snap is not None and next_snap.mid_price is not None)
            else self.sim.current_true_value
        )

        for fill in fills:
            if self.ledger.apply_fill(fill):
                self.ledger.assert_reconciled(step_mark)

        snap_ledger = self.ledger.mark_to_market(step_mark)
        rec = self.sim.step_records[-1] if self.sim.step_records else None
        exp = getattr(self.agent, "last_explanation", None)

        self.frames.append(
            {
                "seq": self.snap.seq,
                "timestamp": self.snap.timestamp,
                "mid_price": self.snap.mid_price,
                "best_bid": self.snap.best_bid,
                "best_ask": self.snap.best_ask,
                "true_value": rec.true_value if rec else self.sim.current_true_value,
                "regime": rec.regime if rec else "NORMAL",
                "bid": quote.bid_price,
                "ask": quote.ask_price,
                "bid_size": quote.bid_size,
                "ask_size": quote.ask_size,
                "fills": [
                    {
                        "fill_id": f.fill_id,
                        "side": f.side,
                        "price": f.price,
                        "size": f.size,
                    }
                    for f in fills
                ],
                "inventory": round(snap_ledger.inventory, 6),
                "cash": round(snap_ledger.cash, 4),
                "equity": round(snap_ledger.equity, 4),
                "pnl": round(snap_ledger.pnl, 4),
                "max_drawdown": round(snap_ledger.max_drawdown, 4),
                "explanation": asdict(exp) if exp is not None else {"reason": quote.reason},
            }
        )

        self.pending_fills = fills
        if next_snap is not None:
            self.snap = next_snap
        return True

    def summary(self) -> dict[str, Any]:
        last = self.frames[-1] if self.frames else None
        return {
            "agent": self.agent.name,
            "steps": len(self.frames),
            "pnl": last["pnl"] if last else 0.0,
            "inventory": last["inventory"] if last else 0.0,
            "max_drawdown": last["max_drawdown"] if last else 0.0,
            "fills": self.ledger.fill_count,
            "risk_override": (
                last["explanation"].get("risk_override", "NONE") if last else "NONE"
            ),
        }


class DualReplaySession:
    """Synchronized GlassBox vs. Baseline session supporting replay and live attacks."""

    def __init__(
        self,
        seed: int = 12005,
        regime: str = "normal",
        n_steps: int = 2000,
        initial_steps: int = 200,
    ) -> None:
        self._lock = threading.Lock()
        self.seed = seed
        self.regime = regime if regime in REGIMES else "normal"
        self.n_steps = max(50, min(5000, n_steps))
        self.attacks: list[dict[str, Any]] = []
        self._reset_locked(initial_steps=initial_steps)

    def _build_config(self) -> SimConfig:
        base = REGIMES[self.regime]
        return SimConfig(
            n_steps=self.n_steps,
            dt=base.dt,
            initial_price=base.initial_price,
            tick_size=base.tick_size,
            drift=base.drift,
            volatility=base.volatility,
            jump_prob=base.jump_prob,
            jump_std=base.jump_std,
            base_half_spread=base.base_half_spread,
            arrival_rate=base.arrival_rate,
            informed_share=base.informed_share,
            burst_prob=base.burst_prob,
            burst_length=base.burst_length,
            spoof_prob=base.spoof_prob,
            spoof_length=base.spoof_length,
            spoof_skew=base.spoof_skew,
            default_order_size=base.default_order_size,
        )

    def _reset_locked(self, initial_steps: int) -> None:
        cfg = self._build_config()
        self.sim_gb = AdversarialMarketSimulator(config=cfg, seed=self.seed)
        self.sim_base = AdversarialMarketSimulator(config=cfg, seed=self.seed)
        self.gb = _BotRunner(GlassBoxAgent(), self.sim_gb)
        self.base = _BotRunner(BaselineFixedSpreadAgent(), self.sim_base)
        self.attacks = []
        for _ in range(max(1, min(initial_steps, self.n_steps))):
            self.gb.step_one()
            self.base.step_one()

    def reset(
        self, seed: int | None = None, regime: str | None = None, initial_steps: int = 200
    ) -> dict[str, Any]:
        with self._lock:
            if seed is not None:
                self.seed = int(seed)
            if regime is not None and regime in REGIMES:
                self.regime = regime
            self._reset_locked(initial_steps=initial_steps)
            return self._state_locked()

    def step(self, count: int = 25) -> dict[str, Any]:
        with self._lock:
            for _ in range(max(1, min(500, count))):
                ok_gb = self.gb.step_one()
                ok_base = self.base.step_one()
                if not (ok_gb and ok_base):
                    break
            return self._state_locked()

    def attack(self, kind: str, advance_steps: int = 25) -> dict[str, Any]:
        if kind not in VALID_ATTACKS:
            raise ValueError(f"Unsupported attack kind: {kind}")
        with self._lock:
            attack_seq = len(self.gb.frames)
            self.sim_gb.inject_attack(kind)  # type: ignore[arg-type]
            self.sim_base.inject_attack(kind)  # type: ignore[arg-type]
            self.attacks.append({"seq": attack_seq, "kind": kind})
            for _ in range(max(1, min(200, advance_steps))):
                ok_gb = self.gb.step_one()
                ok_base = self.base.step_one()
                if not (ok_gb and ok_base):
                    break
            return self._state_locked()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state_locked()

    def _state_locked(self) -> dict[str, Any]:
        return {
            "config": {
                "seed": self.seed,
                "regime": self.regime,
                "n_steps": self.n_steps,
                "current_steps": len(self.gb.frames),
                "max_inventory": self.gb.agent.risk.config.max_inventory,
            },
            "attacks": list(self.attacks),
            "glassbox": {
                "summary": self.gb.summary(),
                "frames": self.gb.frames,
            },
            "baseline": {
                "summary": self.base.summary(),
                "frames": self.base.frames,
            },
        }


def make_handler(session: DualReplaySession) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP handler bound to a shared ``DualReplaySession``."""

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep console clean

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                html = HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return
            if self.path == "/api/state":
                self._send_json(HTTPStatus.OK, session.get_state())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                data = self._read_json()
                if self.path == "/api/session":
                    state = session.reset(
                        seed=data.get("seed"),
                        regime=data.get("regime"),
                        initial_steps=int(data.get("initial_steps", 200)),
                    )
                    self._send_json(HTTPStatus.OK, state)
                    return
                if self.path == "/api/step":
                    state = session.step(count=int(data.get("count", 25)))
                    self._send_json(HTTPStatus.OK, state)
                    return
                if self.path == "/api/attack":
                    kind = str(data.get("kind", "JUMP_DOWN"))
                    state = session.attack(
                        kind=kind,
                        advance_steps=int(data.get("advance_steps", 25)),
                    )
                    self._send_json(HTTPStatus.OK, state)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return DashboardHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    session: DualReplaySession | None = None,
) -> ThreadingHTTPServer:
    """Instantiate the dashboard HTTP server."""
    active_session = session or DualReplaySession()
    return ThreadingHTTPServer((host, port), make_handler(active_session))


def main() -> None:
    parser = argparse.ArgumentParser(description="GlassBox Market Maker Replay & Attack Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    print(f"GlassBox Replay & Attack Dashboard running at http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
