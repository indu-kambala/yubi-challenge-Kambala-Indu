"""Tests for Phase 6 replay and attack dashboard backend and HTTP handler."""

from __future__ import annotations

import io
import json
from email.message import Message

from src.dashboard.server import DualReplaySession, make_handler
from src.explain import QuoteExplanation, reconstruct_quote_from_explanation


def _invoke_handler(
    handler_cls,
    method: str,
    path: str,
    body: dict | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    rfile = io.BytesIO(raw_body)
    wfile = io.BytesIO()

    class _FakeSocket:
        def makefile(self, mode: str, *args, **kwargs):
            return rfile if "r" in mode else wfile

        def sendall(self, data: bytes) -> None:
            wfile.write(data)

    # Instantiate BaseHTTPRequestHandler against in-memory buffers (no real socket required)
    handler = handler_cls.__new__(handler_cls)
    handler.rfile = rfile
    handler.wfile = wfile
    handler.client_address = ("127.0.0.1", 0)
    handler.request = _FakeSocket()
    handler.server = None  # type: ignore[assignment]
    handler.request_version = "HTTP/1.1"
    handler.requestline = f"{method} {path} HTTP/1.1"
    handler.command = method
    handler.path = path
    headers = Message()
    headers["Content-Length"] = str(len(raw_body))
    headers["Content-Type"] = "application/json"
    handler.headers = headers

    if method == "GET":
        handler.do_GET()
    else:
        handler.do_POST()

    raw_resp = wfile.getvalue()
    head, payload = raw_resp.split(b"\r\n\r\n", 1)
    status_line = head.splitlines()[0].decode("ascii")
    status_code = int(status_line.split(" ")[1])
    resp_headers: dict[str, str] = {}
    for line in head.splitlines()[1:]:
        k, v = line.decode("ascii").split(":", 1)
        resp_headers[k.strip()] = v.strip()
    return status_code, resp_headers, payload


def test_dual_replay_session_sync_and_explanations() -> None:
    session = DualReplaySession(seed=12005, regime="normal", initial_steps=100)
    state = session.get_state()

    gb_frames = state["glassbox"]["frames"]
    base_frames = state["baseline"]["frames"]
    assert len(gb_frames) == 100
    assert len(base_frames) == 100

    for gf, bf in zip(gb_frames, base_frames):
        assert gf["seq"] == bf["seq"]
        assert gf["mid_price"] == bf["mid_price"]
        assert gf["true_value"] == bf["true_value"]
        assert abs(gf["inventory"]) <= state["config"]["max_inventory"] + 1e-9

        exp = QuoteExplanation(**gf["explanation"])
        rec_bid, rec_ask = reconstruct_quote_from_explanation(exp)
        assert rec_bid == gf["bid"]
        assert rec_ask == gf["ask"]


def test_dual_replay_attack_modifies_both_bots_and_validates_kind() -> None:
    session = DualReplaySession(seed=12005, regime="normal", initial_steps=50)
    state = session.attack("JUMP_DOWN", advance_steps=20)
    assert len(state["attacks"]) == 1
    assert state["attacks"][0] == {"seq": 50, "kind": "JUMP_DOWN"}
    assert len(state["glassbox"]["frames"]) == 70
    assert len(state["baseline"]["frames"]) == 70

    # Verify both bots still share identical price path after attack
    for gf, bf in zip(state["glassbox"]["frames"], state["baseline"]["frames"]):
        assert gf["mid_price"] == bf["mid_price"]
        assert gf["true_value"] == bf["true_value"]

    try:
        session.attack("INVALID_ATTACK")
        raise AssertionError("Expected ValueError for invalid attack")
    except ValueError:
        pass


def test_dashboard_http_endpoints_end_to_end() -> None:
    session = DualReplaySession(initial_steps=30)
    handler_cls = make_handler(session)

    status, _, html = _invoke_handler(handler_cls, "GET", "/")
    assert status == 200
    assert b"GlassBox Market Maker" in html

    status, _, health = _invoke_handler(handler_cls, "GET", "/api/health")
    assert status == 200
    assert json.loads(health.decode("utf-8")) == {"status": "ok"}

    status, _, reset_body = _invoke_handler(
        handler_cls,
        "POST",
        "/api/session",
        {"seed": 12010, "regime": "calm", "initial_steps": 40},
    )
    assert status == 200
    data = json.loads(reset_body.decode("utf-8"))
    assert data["config"]["seed"] == 12010
    assert data["config"]["regime"] == "calm"
    assert len(data["glassbox"]["frames"]) == 40

    status, _, atk_body = _invoke_handler(
        handler_cls,
        "POST",
        "/api/attack",
        {"kind": "SPOOF_UP", "advance_steps": 15},
    )
    assert status == 200
    data = json.loads(atk_body.decode("utf-8"))
    assert len(data["glassbox"]["frames"]) == 55
    assert data["attacks"][-1]["kind"] == "SPOOF_UP"

    status, _, bad_body = _invoke_handler(
        handler_cls, "POST", "/api/attack", {"kind": "BOGUS"}
    )
    assert status == 400
    assert "error" in json.loads(bad_body.decode("utf-8"))
