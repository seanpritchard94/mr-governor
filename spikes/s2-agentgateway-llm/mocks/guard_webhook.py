"""A mock guard-service for agentgateway's LLM guardrail webhook (spike S2, throwaway).

POST /request gets {"body": {"messages": [...]}}; POST /response gets
{"body": {"choices": [...]}}. Each answers {"action": ...}: pass, mask or reject.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from recorder import add_seen_routes, headers_of

app = FastAPI()
SEEN: list[dict[str, Any]] = []
add_seen_routes(app, SEEN)


@app.post("/request")
async def check_request(request: Request) -> dict[str, Any]:
    body = await request.json()
    SEEN.append({"path": "/request", "headers": headers_of(request.headers), "body": body})
    messages = body["body"]["messages"]
    if any("BLOCK_ME" in m.get("content", "") for m in messages):
        return {
            "action": {
                "body": "blocked by guard-service (G1)",
                "status_code": 403,
                "reason": "injection",
            }
        }
    if any("jane@example.com" in m.get("content", "") for m in messages):
        masked = [
            {**m, "content": m["content"].replace("jane@example.com", "[EMAIL]")} for m in messages
        ]
        return {"action": {"body": {"messages": masked}, "reason": "pii"}}
    return {"action": {"reason": "clean"}}


@app.post("/response")
async def check_response(request: Request) -> dict[str, Any]:
    body = await request.json()
    SEEN.append({"path": "/response", "headers": headers_of(request.headers), "body": body})
    choices = body["body"]["choices"]
    if any("sk-live-" in c["message"].get("content", "") for c in choices):
        masked = [
            {**c, "message": {**c["message"], "content": "The key is [SECRET], do not share it."}}
            for c in choices
        ]
        return {"action": {"body": {"choices": masked}, "reason": "secret"}}
    return {"action": {"reason": "clean"}}
