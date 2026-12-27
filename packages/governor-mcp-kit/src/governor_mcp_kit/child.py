"""The kit's one child-process path for long fits and searches (decision record 0005).

It generalizes GOVERNOR's ``_run_realmlp_worker``. The parent:

1. pickles a :class:`ChildTask` (the function to run, by module and name,
   its parameters, and the ledger values it reads) into a fresh per-job
   directory;
2. **spawns** a fresh interpreter (``python -m governor_mcp_kit.child``),
   never forks: a child forked after GNU ``libgomp`` has run in the server
   hangs or crashes (record 0005). The child gets its own process group, and
   thread counts sized to the container's CPU limit;
3. reads progress and errors as JSON lines from the child's stdout, and
   drains its stderr into a bounded tail as it goes, so a chatty library
   cannot fill the pipe and stall the child;
4. reads the :class:`ChildOutput` file when the child says it is done.

A non-zero exit, a signal, or an ``error`` line fails the job with the
stderr tail. On cancel or timeout the parent kills the child's whole process
group with SIGKILL and waits for it, so the call returns only once the child
has stopped, and the result file is never read.

The child keeps the protocol on a private copy of stdout and points both
``sys.stdout`` and file descriptor 1 at stderr, so anything a library prints
lands in the stderr tail rather than corrupting the protocol.

A child function is a plain, importable, module-level function::

    def fit(inputs: Mapping[str, Any], params: FitParams, progress: Progress) -> ChildOutput

It must not be nested in another function, since the child imports it by
name, and its module should import only what the tool needs: each import
costs start-up time on every call.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import pickle
import shutil
import signal
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from pydantic import BaseModel

from governor_mcp_kit.schemas import ToolOutput
from governor_mcp_kit.threads import cpu_limit, thread_env

__all__ = [
    "ChildFailedError",
    "ChildFunction",
    "ChildOutput",
    "ChildTask",
    "FunctionRef",
    "Progress",
    "main",
    "run_child",
]

STDERR_TAIL_BYTES = 8192

type Progress = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class ChildOutput:
    """What a child function returns: the tool's output and the ledger writes to apply."""

    output: ToolOutput
    # Any: ledger values are arbitrary Python objects.
    writes: dict[str, Any] = field(default_factory=dict)


# Any: a child function's inputs are ledger values, and its parameters any model.
type ChildFunction = Callable[[Mapping[str, Any], Any, Progress], ChildOutput]


@dataclass(frozen=True, slots=True)
class FunctionRef:
    """A module-level function, named so the child can import it."""

    module: str
    qualname: str

    @classmethod
    def of(cls, fn: Callable[..., Any]) -> FunctionRef:
        """The reference to ``fn``. Raises :class:`ValueError` unless the child can import it."""
        ref = cls(module=fn.__module__, qualname=fn.__qualname__)
        if "<locals>" in ref.qualname or "<lambda>" in ref.qualname:
            raise ValueError(f"{ref}: a child function must be defined at module level")
        try:
            resolved = ref.resolve()
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"{ref}: the child cannot import it: {exc}") from exc
        if resolved is not fn:
            raise ValueError(f"{ref}: the name resolves to another object")
        return ref

    def resolve(self) -> Callable[..., Any]:
        target: Any = importlib.import_module(self.module)
        for part in self.qualname.split("."):
            target = getattr(target, part)
        if not callable(target):
            raise AttributeError(f"{self} is not callable")
        return target  # type: ignore[no-any-return]  # resolved by name at runtime

    def __str__(self) -> str:
        return f"{self.module}:{self.qualname}"


@dataclass(frozen=True, slots=True)
class ChildTask:
    """Everything the child needs: the function, its parameters and its inputs."""

    function: FunctionRef
    params: BaseModel
    # Any: ledger values are arbitrary Python objects.
    inputs: dict[str, Any] = field(default_factory=dict)


class ChildFailedError(RuntimeError):
    """The child did not finish cleanly (an error line, a crash or a signal)."""


class _Tail:
    """The last few kilobytes of a stream."""

    def __init__(self, limit: int = STDERR_TAIL_BYTES) -> None:
        self._limit = limit
        self._chunks: list[str] = []
        self._size = 0

    def add(self, chunk: str) -> None:
        self._chunks.append(chunk)
        self._size += len(chunk)
        while self._size > self._limit * 2 and len(self._chunks) > 1:
            self._size -= len(self._chunks.pop(0))

    def text(self) -> str:
        return "".join(self._chunks)[-self._limit :]


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError, PermissionError:
        proc.kill()


def _dump(path: Path, value: object) -> None:
    with path.open("wb") as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)


def _load_output(path: Path) -> ChildOutput:
    with path.open("rb") as f:
        loaded = pickle.load(f)  # noqa: S301 - our own child wrote it, in our own directory
    if not isinstance(loaded, ChildOutput):
        raise ChildFailedError(f"the child wrote {type(loaded).__name__}, not ChildOutput")
    return loaded


async def run_child(
    task: ChildTask,
    *,
    progress: Progress,
    on_start: Callable[[int], None] | None = None,
    label: str = "",
    python: str = sys.executable,
    env: Mapping[str, str] | None = None,
) -> ChildOutput:
    """Run ``task`` in a spawned child and return its output.

    ``on_start`` receives the child's pid (for resource sampling). Cancel
    the awaiting task to kill the child: the cancel returns once it has
    exited. ``label`` names the job in error messages.
    """
    name = label or str(task.function)
    workdir = Path(tempfile.mkdtemp(prefix="mrg-job-"))
    in_path, out_path = workdir / "input.pkl", workdir / "output.pkl"
    proc: asyncio.subprocess.Process | None = None
    try:
        progress("pickling inputs for the child process")
        await asyncio.to_thread(_dump, in_path, task)
        child_env = thread_env(env if env is not None else os.environ, cpu_limit())
        progress("starting the child process")
        proc = await asyncio.create_subprocess_exec(
            python,
            "-m",
            "governor_mcp_kit.child",
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
            start_new_session=True,
        )
        if on_start is not None:
            on_start(proc.pid)
        stdout, stderr = proc.stdout, proc.stderr
        assert stdout is not None and stderr is not None  # both are pipes
        tail = _Tail()
        outcome: dict[str, str | bool] = {}

        async def read_stdout() -> None:
            async for raw in stdout:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    tail.add(line + "\n")
                    continue
                if not isinstance(message, dict):
                    continue
                if "progress" in message:
                    progress(str(message["progress"]))
                if "error" in message:
                    outcome["error"] = str(message["error"])
                if message.get("done"):
                    outcome["done"] = True

        async def read_stderr() -> None:
            while chunk := await stderr.read(4096):
                tail.add(chunk.decode("utf-8", errors="replace"))

        async with asyncio.TaskGroup() as group:
            group.create_task(read_stdout())
            group.create_task(read_stderr())
        code = await proc.wait()
        if "error" in outcome:
            raise ChildFailedError(f"{name}: {outcome['error']}\n{tail.text()}".rstrip())
        if code != 0 or not outcome.get("done"):
            how = f"was killed by signal {-code}" if code < 0 else f"exited with code {code}"
            raise ChildFailedError(f"{name}: the child process {how}\n{tail.text()}".rstrip())
        progress("reading the child's result")
        return await asyncio.to_thread(_load_output, out_path)
    finally:
        if proc is not None and proc.returncode is None:
            _kill_group(proc)
            await asyncio.shield(proc.wait())
        shutil.rmtree(workdir, ignore_errors=True)


# ----- The child side ---------------------------------------------------------


def _protocol_stream() -> IO[str]:
    """A private copy of stdout for the protocol; fd 1 and ``sys.stdout`` go to stderr."""
    protocol = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return protocol


def main(argv: list[str] | None = None) -> int:
    """The child's entrypoint: run one :class:`ChildTask` and write its :class:`ChildOutput`."""
    parser = argparse.ArgumentParser(prog="python -m governor_mcp_kit.child")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = _protocol_stream()

    def send(message: dict[str, object]) -> None:
        protocol.write(json.dumps(message) + "\n")
        protocol.flush()

    try:
        with args.input.open("rb") as f:
            task = pickle.load(f)  # noqa: S301 - the parent wrote it, in its own directory
        if not isinstance(task, ChildTask):
            raise TypeError(f"the input holds {type(task).__name__}, not ChildTask")
        fn = task.function.resolve()
        result = fn(task.inputs, task.params, lambda text: send({"progress": text}))
        if not isinstance(result, ChildOutput):
            raise TypeError(f"{task.function} returned {type(result).__name__}, not ChildOutput")
        _dump(args.output, result)
    except BaseException as exc:  # report every failure, then exit non-zero
        traceback.print_exc(file=sys.stderr)
        send({"error": f"{type(exc).__name__}: {exc}"})
        return 1
    send({"done": True})
    return 0


if __name__ == "__main__":
    # Run the copy imported under the module's real name, so the classes the
    # parent pickled (governor_mcp_kit.child.ChildTask) are the ones checked
    # here, not this __main__ module's duplicates.
    from governor_mcp_kit.child import main as _main

    raise SystemExit(_main())
