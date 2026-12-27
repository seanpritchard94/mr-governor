"""Spike S5, part 2: what does it cost to run a slow tool in a killable child process? (throwaway)

Plan 1.1 runs slow tools in a child process the MCP kit can kill, so cancellation is real. The
child needs the ledger's DataFrame in and must hand a fitted model and a DataFrame back, as
GOVERNOR's fit tools do (they write `model`, `train_data` and `test_data`). This measures that
round trip at a few dataset sizes, for four ways of running the tool:

* `thread`: today's GOVERNOR path (`asyncio.to_thread`), the baseline. Not killable.
* `fork`: fork the server process; the child reads the ledger through copy-on-write memory and
  writes its result to a pickle file the parent loads. `fork-matrix` shows this is unsafe when
  the forking thread has used OpenMP. Here the main thread forks, and the only OpenMP work in
  the parent (the `thread` runs) happened in short-lived worker threads, so fork works.
* `forkserver`: fork from a clean, single-threaded server process with numpy, pandas and
  scikit-learn preloaded; data goes in and out through pickle files.
* `spawn`: a fresh interpreter (GOVERNOR's `_run_realmlp_worker` approach); data goes in and out
  through pickle files.

The work itself is a small HistGradientBoosting fit (it uses OpenMP, like the real fits) plus a
prediction column, so `overhead = total - work` is what the child process adds.

Usage:
    python ipc_bench.py bench --sizes 10000x20 100000x50 440000x70 --repeats 3 --out ipc.json
    python ipc_bench.py fork-matrix --out fork.json
    python ipc_bench.py kill
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import pickle
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LEDGER: dict[str, Any] = {}


def make_frame(rows: int, cols: int) -> Any:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    data = rng.standard_normal((rows, cols))
    frame = pd.DataFrame(data, columns=[f"f{i}" for i in range(cols)])
    frame["target"] = (data[:, 0] + 0.5 * data[:, 1] + rng.standard_normal(rows) > 0).astype("int64")
    return frame


def work(frame: Any) -> tuple[Any, Any, float]:
    """The tool body: fit a model and return it with a new DataFrame (as fit tools do)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    t0 = time.monotonic()
    x = frame.drop(columns=["target"])
    model = HistGradientBoostingClassifier(max_iter=10, early_stopping=False).fit(x, frame["target"])
    out = frame.copy()
    out["pred"] = model.predict_proba(x)[:, 1]
    return model, out, time.monotonic() - t0


def rss_mb() -> dict[str, float]:
    import psutil

    info = psutil.Process().memory_full_info()
    out = {"rss_mb": info.rss / 2**20}
    if hasattr(info, "uss"):
        out["uss_mb"] = info.uss / 2**20
    return out


def dump(obj: Any, path: Path) -> float:
    t0 = time.monotonic()
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return time.monotonic() - t0


def load(path: Path) -> tuple[Any, float]:
    t0 = time.monotonic()
    with path.open("rb") as f:
        obj = pickle.load(f)  # noqa: S301 - our own files
    return obj, time.monotonic() - t0


# --- child entry points -------------------------------------------------------------------------


def child_fork(out_path: str, conn: Any, t_request: float) -> None:
    t_start = time.monotonic()
    frame = LEDGER["train_data"]  # inherited, copy-on-write
    model, out, work_s = work(frame)
    mem = rss_mb()
    dump_out_s = dump({"model": model, "train_data": out}, Path(out_path))
    conn.send({"start_s": t_start - t_request, "work_s": work_s, "dump_out_s": dump_out_s, **mem})
    conn.close()


def child_files(in_path: str, out_path: str, conn: Any, t_request: float) -> None:
    t_start = time.monotonic()
    payload, load_in_s = load(Path(in_path))
    model, out, work_s = work(payload["train_data"])
    mem = rss_mb()
    dump_out_s = dump({"model": model, "train_data": out}, Path(out_path))
    conn.send(
        {"start_s": t_start - t_request, "load_in_s": load_in_s, "work_s": work_s, "dump_out_s": dump_out_s, **mem}
    )
    conn.close()


def spawn_main(in_path: str, out_path: str, t_request: float, import_torch: bool) -> int:
    """`python ipc_bench.py child ...`: GOVERNOR's fresh-interpreter worker."""
    t_boot = time.monotonic()
    import pandas  # noqa: F401
    import sklearn.ensemble  # noqa: F401

    if import_torch:
        import torch  # noqa: F401
    t_imported = time.monotonic()
    payload, load_in_s = load(Path(in_path))
    model, out, work_s = work(payload["train_data"])
    mem = rss_mb()
    dump_out_s = dump({"model": model, "train_data": out}, Path(out_path))
    print(
        json.dumps(
            {
                "boot_s": t_boot - t_request,
                "import_s": t_imported - t_boot,
                "load_in_s": load_in_s,
                "work_s": work_s,
                "dump_out_s": dump_out_s,
                **mem,
            }
        )
    )
    return 0


# --- parent side -----------------------------------------------------------------------------


def run_thread(frame: Any) -> dict[str, Any]:
    t0 = time.monotonic()
    model, out, work_s = asyncio.run(asyncio.to_thread(work, frame))
    LEDGER["model"], LEDGER["train_data_out"] = model, out
    return {"work_s": work_s, "total_s": time.monotonic() - t0}


def run_fork(frame: Any, tmp: Path, timeout: float) -> dict[str, Any]:
    LEDGER["train_data"] = frame
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    out_path = tmp / "out.pkl"
    t0 = time.monotonic()
    proc = ctx.Process(target=child_fork, args=(str(out_path), child, t0))
    proc.start()
    child.close()
    if not parent.poll(timeout):
        # The child deadlocked (see `fork-safety`): kill it and report the hang.
        proc.kill()
        proc.join()
        return {"status": "hang", "work_s": float("nan"), "total_s": time.monotonic() - t0}
    stats = parent.recv()
    proc.join()
    result, load_out_s = load(out_path)
    LEDGER["model"], LEDGER["train_data_out"] = result["model"], result["train_data"]
    return {**stats, "status": "ok", "load_out_s": load_out_s, "total_s": time.monotonic() - t0, "rc": proc.exitcode}


def run_files(frame: Any, tmp: Path, ctx: Any) -> dict[str, Any]:
    in_path, out_path = tmp / "in.pkl", tmp / "out.pkl"
    parent, child = ctx.Pipe(duplex=False)
    t0 = time.monotonic()
    dump_in_s = dump({"train_data": frame}, in_path)
    proc = ctx.Process(target=child_files, args=(str(in_path), str(out_path), child, time.monotonic()))
    proc.start()
    child.close()
    stats = parent.recv()
    proc.join()
    result, load_out_s = load(out_path)
    LEDGER["model"], LEDGER["train_data_out"] = result["model"], result["train_data"]
    return {
        **stats,
        "dump_in_s": dump_in_s,
        "load_out_s": load_out_s,
        "total_s": time.monotonic() - t0,
        "rc": proc.exitcode,
    }


def run_spawn(frame: Any, tmp: Path, import_torch: bool) -> dict[str, Any]:
    in_path, out_path = tmp / "in.pkl", tmp / "out.pkl"
    t0 = time.monotonic()
    dump_in_s = dump({"train_data": frame}, in_path)
    cmd = [sys.executable, str(Path(__file__).resolve()), "child", str(in_path), str(out_path), repr(time.monotonic())]
    if import_torch:
        cmd.append("--import-torch")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)  # noqa: S603 - fixed argv
    stats = json.loads(proc.stdout.strip().splitlines()[-1])
    result, load_out_s = load(out_path)
    LEDGER["model"], LEDGER["train_data_out"] = result["model"], result["train_data"]
    return {**stats, "dump_in_s": dump_in_s, "load_out_s": load_out_s, "total_s": time.monotonic() - t0}


def server_like_threads() -> None:
    """Make the parent look like the MCP server: other threads, OpenMP pools already up."""
    stop = threading.Event()

    def ticker() -> None:
        while not stop.wait(0.05):
            pass

    for _ in range(2):
        threading.Thread(target=ticker, daemon=True).start()
    warm = make_frame(5000, 10)
    work(warm)  # initialises scikit-learn's OpenMP pool in the parent


def bench(args: argparse.Namespace) -> int:
    if not args.clean_parent:
        server_like_threads()
    forkserver = mp.get_context("forkserver")
    forkserver.set_forkserver_preload(["numpy", "pandas", "sklearn.ensemble"])
    results: list[dict[str, Any]] = []
    fork_hung = False
    for size in args.sizes:
        rows, cols = (int(v) for v in size.split("x"))
        frame = make_frame(rows, cols)
        frame_mb = frame.memory_usage(deep=True).sum() / 2**20
        for method in args.methods:
            for rep in range(args.repeats + 1):  # the first run of each warms caches and is dropped
                if method == "fork" and fork_hung:
                    break  # one deadlock is the answer; don't wait out the timeout again
                with tempfile.TemporaryDirectory(dir=args.tmp) as tmp_name:
                    tmp = Path(tmp_name)
                    if method == "thread":
                        r = run_thread(frame)
                    elif method == "fork":
                        r = run_fork(frame, tmp, args.timeout)
                        if r["status"] == "hang":
                            fork_hung = True
                            r.update({"method": method, "rows": rows, "cols": cols, "rep": rep})
                            print(json.dumps(r), flush=True)
                            results.append(r)
                            continue
                    elif method == "forkserver":
                        r = run_files(frame, tmp, forkserver)
                    elif method == "spawn":
                        r = run_spawn(frame, tmp, import_torch=False)
                    elif method == "spawn+torch":
                        r = run_spawn(frame, tmp, import_torch=True)
                    else:
                        raise ValueError(method)
                if rep == 0:
                    continue
                r.update(
                    {
                        "method": method,
                        "rows": rows,
                        "cols": cols,
                        "frame_mb": frame_mb,
                        "rep": rep,
                        "overhead_s": r["total_s"] - r["work_s"],
                    }
                )
                print(json.dumps(r), flush=True)
                results.append(r)
    meta = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
        "tmp": args.tmp or tempfile.gettempdir(),
        "clean_parent": args.clean_parent,
    }
    if args.out:
        Path(args.out).write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    return 0


# --- fork safety and kill ----------------------------------------------------------------------


LIBRARIES = ("sklearn", "lightgbm", "torch")


def _use(libs: list[str]) -> None:
    """Run a little OpenMP work in each library named."""
    frame = make_frame(20000, 20)
    x, y = frame.drop(columns=["target"]), frame["target"]
    if "sklearn" in libs:
        work(frame)
    if "lightgbm" in libs:
        import lightgbm as lgb

        lgb.LGBMClassifier(n_estimators=20, verbose=-1).fit(x, y)
    if "torch" in libs:
        import torch

        a = torch.randn(512, 512)
        for _ in range(20):
            a = torch.tanh(a @ a.T / 512)


def _fork_child(conn: Any, libs: list[str]) -> None:
    _use(libs)
    conn.send(("ok",))


def fork_safety(args: argparse.Namespace) -> int:
    """Warm some libraries' OpenMP pools in the parent (and start other threads, as a server has),
    fork, then use some libraries in the child. A crash or hang rules fork out for the kit."""
    for lib in (*args.warm, *args.use):
        __import__(lib)  # imported in both cases, so only the warm-up differs
    if args.threads:
        stop = threading.Event()
        for _ in range(2):
            threading.Thread(target=lambda: stop.wait(3600), daemon=True).start()
    # Where the warm-up runs, and which thread forks. A server runs fits in long-lived worker
    # threads (asyncio's default executor), and a kit job forked from one of them would fork
    # from a thread that may already own a pool.
    if args.warm_in == "main":
        _use(args.warm)
        outcomes = _fork_loop(args)
    else:
        from concurrent.futures import ThreadPoolExecutor

        worker = ThreadPoolExecutor(max_workers=1)  # kept alive, as the server's executor is
        worker.submit(_use, args.warm).result()
        if args.warm_in == "worker":
            outcomes = _fork_loop(args)  # fork from the main thread
        else:
            outcomes = worker.submit(_fork_loop, args).result()  # fork from the warmed thread
    for row in outcomes:
        print(json.dumps(row), flush=True)
    return 0


def _fork_loop(args: argparse.Namespace) -> list[dict[str, Any]]:
    ctx = mp.get_context("fork")
    outcomes = []
    for rep in range(args.repeats):
        parent, child = ctx.Pipe(duplex=False)
        t0 = time.monotonic()
        proc = ctx.Process(target=_fork_child, args=(child, args.use))
        proc.start()
        child.close()
        if not parent.poll(args.timeout):
            status = "hang"
            proc.kill()
        else:
            try:
                status = parent.recv()[0]
            except EOFError:  # the child died before it could answer
                status = "died"
        proc.join()
        outcomes.append(
            {
                "warm": args.warm,
                "use": args.use,
                "warm_in": args.warm_in,
                "threads": args.threads,
                "rep": rep,
                "status": status,
                "rc": proc.exitcode,
                "seconds": time.monotonic() - t0,
            }
        )
    return outcomes


def fork_matrix(args: argparse.Namespace) -> int:
    """Run `fork-safety` for each (parent warms, child uses) pair, each in a fresh parent process."""
    pairs = [([], [lib]) for lib in LIBRARIES] + [([lib], [lib]) for lib in LIBRARIES]
    pairs += [([w], [u]) for w in LIBRARIES for u in LIBRARIES if w != u]
    pairs += [(list(LIBRARIES), list(LIBRARIES))]
    runs = [(w, u, "main") for w, u in pairs]
    # The server's pattern: the warm-up in a live worker thread, then fork from another thread
    # or from that same thread.
    runs += [([lib], [lib], where) for lib in LIBRARIES for where in ("worker", "same-worker")]
    rows = []
    for warm, use, where in runs:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "fork-safety",
            "--repeats",
            str(args.repeats),
            "--timeout",
            str(args.timeout),
            "--warm",
            *warm,
            "--use",
            *use,
            "--warm-in",
            where,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603 - fixed argv
        for line in proc.stdout.splitlines():
            if line.startswith("{"):
                rows.append(json.loads(line))
                print(line, flush=True)
    if args.out:
        meta = {"platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count()}
        Path(args.out).write_text(json.dumps({"meta": meta, "results": rows}, indent=1))
    return 0


def _busy_child() -> None:
    frame = make_frame(400000, 50)
    while True:
        work(frame)


def kill(args: argparse.Namespace) -> int:
    """Start a busy child in each start method, SIGKILL it mid-fit, and time how fast it is gone."""
    for method in ("fork", "forkserver", "spawn"):
        ctx = mp.get_context(method)
        proc = ctx.Process(target=_busy_child)
        proc.start()
        time.sleep(args.after)
        t0 = time.monotonic()
        os.kill(proc.pid, signal.SIGKILL)
        proc.join()
        print(json.dumps({"method": method, "rc": proc.exitcode, "kill_to_exit_s": time.monotonic() - t0}), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--sizes", nargs="+", default=["10000x20", "100000x50", "440000x70"])
    b.add_argument("--methods", nargs="+", default=["thread", "fork", "forkserver", "spawn", "spawn+torch"])
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--tmp", default=None)
    b.add_argument("--timeout", type=float, default=120, help="give up on a deadlocked fork child")
    b.add_argument(
        "--clean-parent",
        action="store_true",
        help="skip the server-like threads and the main-thread OpenMP warm-up (fork then works)",
    )
    b.add_argument("--out")
    f = sub.add_parser("fork-safety")
    f.add_argument("--repeats", type=int, default=3)
    f.add_argument("--timeout", type=float, default=60)
    f.add_argument("--warm", nargs="*", choices=LIBRARIES, default=list(LIBRARIES))
    f.add_argument("--use", nargs="*", choices=LIBRARIES, default=list(LIBRARIES))
    f.add_argument("--threads", action="store_true", help="also start idle threads in the parent first")
    f.add_argument(
        "--warm-in",
        choices=("main", "worker", "same-worker"),
        default="main",
        help="warm up in the main thread, or in a live worker thread (then fork from main, or from it)",
    )
    fm = sub.add_parser("fork-matrix")
    fm.add_argument("--repeats", type=int, default=3)
    fm.add_argument("--timeout", type=float, default=60)
    fm.add_argument("--out")
    k = sub.add_parser("kill")
    k.add_argument("--after", type=float, default=3)
    c = sub.add_parser("child")
    c.add_argument("in_path")
    c.add_argument("out_path")
    c.add_argument("t_request", type=float)
    c.add_argument("--import-torch", action="store_true")
    args = parser.parse_args()
    if args.cmd == "child":
        return spawn_main(args.in_path, args.out_path, args.t_request, args.import_torch)
    commands = {"bench": bench, "fork-safety": fork_safety, "fork-matrix": fork_matrix, "kill": kill}
    return commands[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
