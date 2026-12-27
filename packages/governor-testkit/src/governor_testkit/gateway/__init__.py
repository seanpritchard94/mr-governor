"""The fake gateway: an in-process ``ToolSession`` that enforces the policy model (plan 0.6)."""

from governor_testkit.gateway.fake import (
    AUTHORIZATION_FAILED,
    UNKNOWN_RESOURCE,
    FakeGateway,
    FakeToolSession,
    UnauthenticatedError,
)
from governor_testkit.gateway.jobs import JobHandle, JobProtocol, JobResult, JobState, JobStatus
from governor_testkit.gateway.transport import WireTransport, through_json

__all__ = [
    "AUTHORIZATION_FAILED",
    "UNKNOWN_RESOURCE",
    "FakeGateway",
    "FakeToolSession",
    "JobHandle",
    "JobProtocol",
    "JobResult",
    "JobState",
    "JobStatus",
    "UnauthenticatedError",
    "WireTransport",
    "through_json",
]
