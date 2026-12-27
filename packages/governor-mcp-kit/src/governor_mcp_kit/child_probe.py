"""Child functions that exercise the child-process path, for tests and image smoke checks.

A child function must live in an importable module (the child imports it by
name), so these live in the package rather than in a test file. An image
built on the kit can run :func:`smoke` at build time to check that spawning a
child works there and how long it takes (record 0005: without compiled
bytecode a child costs about three times as much).
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
from collections.abc import Mapping
from typing import Any

from pydantic import Field

from governor_mcp_kit.child import ChildOutput, ChildTask, FunctionRef, Progress, run_child
from governor_mcp_kit.schemas import ToolOutput, ToolParams

__all__ = ["ProbeParams", "crash", "echo", "fail", "noisy", "sleep", "smoke"]


class ProbeParams(ToolParams):
    text: str = ""
    seconds: float = Field(default=0.0, ge=0)
    keys: list[str] = Field(default_factory=list)


def echo(inputs: Mapping[str, Any], params: ProbeParams, progress: Progress) -> ChildOutput:
    """Echo the text, report progress, and write the text under each of ``keys``.

    Its structured content carries the inputs it was given, the child's pid
    and its OpenMP thread count, so a test can check what crossed over.
    """
    progress(f"echoing {params.text!r}")
    return ChildOutput(
        output=ToolOutput(
            message=params.text,
            data={
                "inputs": {key: repr(value) for key, value in inputs.items()},
                "pid": os.getpid(),
                "omp_threads": os.environ.get("OMP_NUM_THREADS", ""),
            },
        ),
        writes={key: f"{params.text}:{key}" for key in params.keys},
    )


def sleep(inputs: Mapping[str, Any], params: ProbeParams, progress: Progress) -> ChildOutput:
    """Sleep for ``seconds``, then write ``keys`` (a stand-in for a long fit)."""
    progress("sleeping")
    time.sleep(params.seconds)
    return echo(inputs, params, progress)


def fail(inputs: Mapping[str, Any], params: ProbeParams, progress: Progress) -> ChildOutput:
    """Raise, as a fit with bad inputs does."""
    raise ValueError(params.text or "the probe failed")


def crash(inputs: Mapping[str, Any], params: ProbeParams, progress: Progress) -> ChildOutput:
    """Die with SIGSEGV, as GOVERNOR's in-process RealMLP fit did on macOS."""
    os.kill(os.getpid(), signal.SIGSEGV)
    raise AssertionError("unreachable")


def noisy(inputs: Mapping[str, Any], params: ProbeParams, progress: Progress) -> ChildOutput:
    """Print to stdout and stderr, as chatty libraries do, then echo."""
    print("library chatter on stdout")
    print("library chatter on stderr", file=sys.stderr)
    os.write(1, b"native chatter on fd 1\n")
    return echo(inputs, params, progress)


def smoke() -> float:
    """Run one child round trip and return how long it took, in seconds."""

    async def once() -> float:
        started = time.monotonic()
        await run_child(
            ChildTask(function=FunctionRef.of(echo), params=ProbeParams(text="ok")),
            progress=lambda _text: None,
        )
        return time.monotonic() - started

    return asyncio.run(once())


if __name__ == "__main__":
    print(f"child round trip: {smoke():.2f} s")
