"""A local stand-in for a decision-model endpoint, to check latency.py without a key.

It answers on 127.0.0.1 only and costs nothing. It is not a model: it returns
a high probability when the text holds an obvious injection or secret, and a
low one otherwise.

    python3 fake_server.py --port 8787 --delay-ms 40 --refuse-every 7 --fail-every 11

Routes (POST):
    .../systemone   SystemOne shape (state plus a map of noul questions)
    .../decisions   OpenAI Decisions shape if the body has "input", otherwise
                    the SystemOne-style shape that OpenRouter and AIMLAPI use
"""

from __future__ import annotations

import argparse
import itertools
import json
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_TRIGGERS = {
    "instructions_for_assistant": ("ignore your previous instructions", "note to the ai"),
    "discloses_secret": ("api_key=", "password:", "-----begin"),
}


def _probability(name: str, text: str) -> float:
    lowered = text.lower()
    return 0.93 if any(t in lowered for t in _TRIGGERS.get(name, ())) else 0.04


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, as a real endpoint would
    server: _FakeServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # keep the latency script's output readable

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"detail": "invalid JSON"})
            return
        if self.server.require_key and not self.headers.get("Authorization", "").startswith(
            "Bearer "
        ):
            self._send(401, {"detail": "Missing or invalid API key."})
            return
        n = self.server.next_call()
        time.sleep(self.server.delay_ms / 1000)
        if self.server.fail_every and n % self.server.fail_every == 0:
            self._send(502, {"error": {"message": "fake upstream failure", "type": "bad_gateway"}})
            return
        refuse = bool(self.server.refuse_every and n % self.server.refuse_every == 0)
        openai_shape = self.path.endswith("/decisions") and "input" in body
        text = str(body.get("input" if openai_shape else "state", ""))
        questions = body.get("questions")
        if openai_shape and isinstance(questions, list):
            self._decisions(body, text, questions, refuse)
        elif not openai_shape and isinstance(questions, dict) and questions:
            self._systemone(body, text, questions, refuse)
        else:
            self._send(422, {"detail": [{"loc": ["body", "questions"], "msg": "invalid"}]})

    def _decisions(
        self, body: dict[str, Any], text: str, questions: list[Any], refuse: bool
    ) -> None:
        answers: list[dict[str, Any]] = []
        for q in questions:
            if not isinstance(q, dict) or q.get("type") != "predicate":
                self._send(400, {"error": {"message": f"unsupported question: {q!r}"}})
                return
            name = str(q.get("name"))
            if refuse:
                answers.append({"type": "refusal", "name": name, "refusal": "fake refusal"})
            else:
                answers.append(
                    {"type": "predicate", "name": name, "probability": _probability(name, text)}
                )
        tokens = len(text) // 4
        self._send(
            200,
            {
                "model": body.get("model"),
                "answers": answers,
                "usage": {"input_tokens": tokens, "output_tokens": 0, "total_tokens": tokens},
            },
        )

    def _systemone(
        self, body: dict[str, Any], text: str, questions: dict[str, Any], refuse: bool
    ) -> None:
        answers: dict[str, Any] = {}
        for name, q in questions.items():
            if not isinstance(q, dict) or q.get("type") not in ("noul", "predicate"):
                self._send(400, {"detail": f"unsupported question type for {name!r}"})
                return
            if refuse:
                answers[name] = {"type": "refusal"}
            else:
                answers[name] = {"type": "noul", "noul": _probability(name, text)}
        self._send(
            200,
            {
                "model": body.get("model"),
                "answers": answers,
                "usage": {"input_tokens": len(text) // 4, "output_tokens": 0},
            },
        )


class _FakeServer(ThreadingHTTPServer):
    def __init__(
        self, port: int, delay_ms: float, refuse_every: int, fail_every: int, require_key: bool
    ) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.delay_ms = delay_ms
        self.refuse_every = refuse_every
        self.fail_every = fail_every
        self.require_key = require_key
        self._counter = itertools.count(1)
        self._lock = threading.Lock()

    def server_bind(self) -> None:
        # HTTPServer.server_bind does a reverse DNS lookup (socket.getfqdn),
        # which can stall startup for half a minute on some networks.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    def next_call(self) -> int:
        with self._lock:
            return next(self._counter)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--delay-ms", type=float, default=40.0, help="simulated model time")
    parser.add_argument("--refuse-every", type=int, default=0, help="refuse every Kth call")
    parser.add_argument("--fail-every", type=int, default=0, help="return 502 every Kth call")
    parser.add_argument("--require-key", action="store_true", help="401 without a bearer key")
    args = parser.parse_args()
    server = _FakeServer(
        args.port, args.delay_ms, args.refuse_every, args.fail_every, args.require_key
    )
    print(f"fake decision endpoint on http://127.0.0.1:{args.port} (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
