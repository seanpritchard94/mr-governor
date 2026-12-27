"""The ``Monitor`` contract, against the Phoenix adapter with an in-memory exporter."""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from governor_core.ports.monitor import Monitor
from governor_monitor_phoenix.content import CaptureContent, ContentPolicy
from governor_monitor_phoenix.monitor import PhoenixMonitor
from governor_testkit.contracts.monitor import MonitorContract


class TestPhoenixMonitor(MonitorContract):
    @pytest.fixture(params=list(CaptureContent))
    def monitor(self, request: pytest.FixtureRequest) -> Monitor:
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
        return PhoenixMonitor(provider, ContentPolicy(request.param))
