"""Thread counts from the container's CPU limit (decision record 0005).

GOVERNOR pinned its RealMLP worker to one thread, a macOS workaround that
Linux does not need. The kit instead sizes native thread pools (OpenMP, BLAS,
torch) to the CPUs the container may use, read from the cgroup v2 quota, so
a library does not start one thread per host core in a container limited to
a few.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path

__all__ = ["THREAD_VARIABLES", "cpu_limit", "thread_env"]

CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")

THREAD_VARIABLES: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _host_cpus() -> int:
    return os.process_cpu_count() or os.cpu_count() or 1


def cpu_limit(cpu_max: Path = CGROUP_CPU_MAX) -> int:
    """The CPUs this process may use: the cgroup quota if there is one, else the host's."""
    host = _host_cpus()
    try:
        quota, period = cpu_max.read_text(encoding="ascii").split()[:2]
    except OSError, ValueError:
        return host
    if quota == "max":
        return host
    try:
        limit = math.ceil(int(quota) / int(period))
    except ValueError, ZeroDivisionError:
        return host
    return max(1, min(limit, host))


def thread_env(base: Mapping[str, str], cpus: int) -> dict[str, str]:
    """``base`` with each thread-count variable set to ``cpus``, unless already set."""
    env = dict(base)
    for name in THREAD_VARIABLES:
        env.setdefault(name, str(cpus))
    return env
