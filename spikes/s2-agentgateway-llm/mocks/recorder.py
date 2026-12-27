"""Shared helper: each mock records what it received and serves it at /_seen (throwaway)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI

KEEP_HEADERS = (
    "authorization",
    "traceparent",
    "tracestate",
    "x-mrg-sub",
    "x-mrg-role",
    "content-type",
)


def headers_of(raw: Any) -> dict[str, str]:
    out = {}
    for key in KEEP_HEADERS:
        value = raw.get(key)
        if value is not None:
            out[key] = value[:24] + "..." if key == "authorization" else value
    return out


def add_seen_routes(app: FastAPI, seen: list[dict[str, Any]]) -> None:
    @app.get("/_seen")
    def get_seen() -> list[dict[str, Any]]:
        return seen

    @app.delete("/_seen")
    def clear_seen() -> dict[str, int]:
        n = len(seen)
        seen.clear()
        return {"cleared": n}

    @app.get("/healthz")
    def healthz() -> str:
        return "ok"
