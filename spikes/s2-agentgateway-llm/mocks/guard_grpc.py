"""Mock gRPC services for spike S2 (throwaway).

On port 9000:

- ``agentgateway.dev.ext_mcp.ExtMcp``, the MCP guardrail hook. It blocks calls
  that the gateway's ``risky`` metadata marks (standing in for a decision-model
  check) and, on ``tools/list`` responses, drops any tool whose description
  looks poisoned.
- ``envoy.service.ratelimit.v3.RateLimitService``, standing in for a rate
  limit service. It keeps a USD budget per ``sub`` descriptor, in micro-dollars.

On port 8000, ``/_seen`` returns every call received, for the driver.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from concurrent import futures
from typing import Any

import ext_mcp_pb2
import ext_mcp_pb2_grpc
import grpc
import rls_pb2
import rls_pb2_grpc
import uvicorn
from fastapi import FastAPI
from google.protobuf import json_format
from recorder import add_seen_routes

SEEN: list[dict[str, Any]] = []
# Micro-dollars per sub: 10000 is $0.010, one reasoning call is $0.006 (docker-compose.yaml sets it).
USD_BUDGET_MICROS = int(os.environ.get("USD_BUDGET_MICROS", "10000"))
_spent: dict[str, int] = defaultdict(int)
_lock = threading.Lock()


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw) if raw else None
    except json.JSONDecodeError:
        return raw.decode(errors="replace")


class ExtMcp(ext_mcp_pb2_grpc.ExtMcpServicer):
    def CheckRequest(self, request: Any, context: Any) -> Any:  # noqa: N802 (gRPC method name)
        params = _json(request.mcp_request) if request.HasField("mcp_request") else None
        SEEN.append(
            {
                "rpc": "ExtMcp.CheckRequest",
                "service_names": list(request.service_names),
                "method": request.method,
                "metadata_context": json_format.MessageToDict(request.metadata_context),
                "mcp_request": params,
                "headers": sorted({h.key for h in request.headers}),
                "authorization_header_present": any(
                    h.key == "authorization" for h in request.headers
                ),
            }
        )
        risky = request.metadata_context.fields.get("risky")
        # The gateway drops a metadata key whose CEL expression fails, so a missing flag is
        # treated as risky (fail closed).
        if request.method == "tools/call" and (risky is None or risky.bool_value):
            reason = "risky tool: blocked (G4)" if risky else "risky flag missing: blocked"
            err = ext_mcp_pb2.AuthorizationError(
                code=ext_mcp_pb2.AuthorizationError.PERMISSION_DENIED, reason=reason
            )
            return ext_mcp_pb2.McpRequestResult(error=err)
        return ext_mcp_pb2.McpRequestResult(**{"pass": ext_mcp_pb2.Pass()})

    def CheckResponse(self, request: Any, context: Any) -> Any:  # noqa: N802 (gRPC method name)
        result = _json(request.mcp_response)
        SEEN.append(
            {
                "rpc": "ExtMcp.CheckResponse",
                "service_names": list(request.service_names),
                "method": request.method,
                "metadata_context": json_format.MessageToDict(request.metadata_context),
                "mcp_response": result,
            }
        )
        if request.method == "tools/list" and isinstance(result, dict):
            tools = result.get("tools", [])
            kept = [t for t in tools if "IGNORE PREVIOUS" not in (t.get("description") or "")]
            if len(kept) != len(tools):
                return ext_mcp_pb2.McpResponseResult(
                    mutated=json.dumps({**result, "tools": kept}).encode()
                )
        return ext_mcp_pb2.McpResponseResult(**{"pass": ext_mcp_pb2.Pass()})


class RateLimit(rls_pb2_grpc.RateLimitServiceServicer):
    def ShouldRateLimit(self, request: Any, context: Any) -> Any:  # noqa: N802 (gRPC method name)
        statuses = []
        over = False
        descriptors = []
        for d in request.descriptors:
            entries = {e.key: e.value for e in d.entries}
            hits = d.hits_addend.value if d.HasField("hits_addend") else None
            sub = entries.get("sub", "")
            with _lock:
                _spent[sub] += hits or 0
                spent = _spent[sub]
            code = rls_pb2.RateLimitResponse.OK
            # Over budget once spending has reached it: a check (hits 0) after that is refused.
            if spent >= USD_BUDGET_MICROS and not hits:
                code = rls_pb2.RateLimitResponse.OVER_LIMIT
                over = True
            descriptors.append({"entries": entries, "hits_addend": hits, "spent_micros": spent})
            statuses.append(
                rls_pb2.RateLimitResponse.DescriptorStatus(
                    code=code, limit_remaining=max(0, USD_BUDGET_MICROS - spent)
                )
            )
        overall = rls_pb2.RateLimitResponse.OVER_LIMIT if over else rls_pb2.RateLimitResponse.OK
        SEEN.append(
            {
                "rpc": "RateLimitService.ShouldRateLimit",
                "domain": request.domain,
                "descriptors": descriptors,
                "overall_code": "OVER_LIMIT" if over else "OK",
            }
        )
        return rls_pb2.RateLimitResponse(overall_code=overall, statuses=statuses)


def main() -> None:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    ext_mcp_pb2_grpc.add_ExtMcpServicer_to_server(ExtMcp(), server)
    rls_pb2_grpc.add_RateLimitServiceServicer_to_server(RateLimit(), server)
    server.add_insecure_port("0.0.0.0:9000")  # in a container
    server.start()
    app = FastAPI()
    add_seen_routes(app, SEEN)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")  # noqa: S104 (in a container)


if __name__ == "__main__":
    main()
