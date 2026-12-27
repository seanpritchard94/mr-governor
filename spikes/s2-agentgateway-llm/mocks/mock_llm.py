"""An OpenAI-compatible mock provider, plus TypeSafe's /v1/systemone (spike S2, throwaway).

Usage is fixed per call (1000 input, 500 output tokens) so budgets are easy to
reason about. A user message containing LEAK makes the reply contain a fake
secret, for the response guard to mask.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from recorder import add_seen_routes, headers_of

app = FastAPI()
SEEN: list[dict[str, Any]] = []
add_seen_routes(app, SEEN)

INPUT_TOKENS = 1000
OUTPUT_TOKENS = 500


@app.post("/v1/chat/completions")
async def chat(request: Request) -> dict[str, Any]:
    body = await request.json()
    SEEN.append(
        {"path": "/v1/chat/completions", "headers": headers_of(request.headers), "body": body}
    )
    last = next((m for m in reversed(body.get("messages", [])) if m.get("role") == "user"), {})
    text = "Here is the summary."
    if "LEAK" in str(last.get("content", "")):
        text = "The key is sk-live-0123456789abcdef, do not share it."
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "unknown"),
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": INPUT_TOKENS,
            "completion_tokens": OUTPUT_TOKENS,
            "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
        },
    }


def _answer(question: dict[str, Any]) -> dict[str, Any]:
    kind = question.get("type")
    if kind == "noul":
        return {"type": "noul", "noul": 0.91}
    if kind == "choice":
        options = list(question.get("criteria", {}))
        return {
            "type": "choice",
            "choice": options[0],
            "probabilities": {o: 1 / len(options) for o in options},
            "confidence": 0.6,
        }
    levels = question.get("criteria", [])
    return {
        "type": "score",
        "score": 0,
        "probabilities": {str(i): 1 / len(levels) for i in range(len(levels))},
        "confidence": 0.5,
    }


@app.post("/v1/systemone")
async def systemone(request: Request) -> dict[str, Any]:
    """TypeSafe's native API, as agentgateway's typesafe provider calls it."""
    body = await request.json()
    SEEN.append({"path": "/v1/systemone", "headers": headers_of(request.headers), "body": body})
    return {
        "model": body.get("model"),
        "answers": {key: _answer(q) for key, q in body.get("questions", {}).items()},
        "usage": {"input_tokens": 212, "output_tokens": 0},
    }


@app.post("/v1/decisions")
async def decisions(request: Request) -> dict[str, Any]:
    """OpenAI's Decisions API, for a decisions request routed to an openai provider."""
    body = await request.json()
    SEEN.append({"path": "/v1/decisions", "headers": headers_of(request.headers), "body": body})
    return {
        "model": body.get("model"),
        "answers": [
            {"type": "predicate", "name": q.get("name"), "probability": 0.5}
            for q in body["questions"]
        ],
        "usage": {"input_tokens": 100, "output_tokens": 0, "total_tokens": 100},
    }
