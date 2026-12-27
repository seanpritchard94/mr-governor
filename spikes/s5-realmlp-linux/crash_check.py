"""Spike S5, part 1: does GOVERNOR's RealMLP crash happen on Linux? (throwaway)

Each trial runs in a fresh Python process with a timeout, so a SIGSEGV shows as a negative
exit code and a hang shows as a timeout, never as a dead driver.

`inproc` repeats GOVERNOR's crash path exactly: the main thread runs an asyncio loop (the MCP
server); the tool runs through `asyncio.to_thread`, which makes a new event loop in the worker
thread and calls `run_until_complete` on the async tool (GOVERNOR's `JobManager._run_in_thread`);
the tool fits RealMLP-TD and then calls `predict_proba` (both hung or crashed on macOS). Before
that, the process imports and uses LightGBM, XGBoost and scikit-learn, as GOVERNOR's server does,
so their OpenMP runtimes are loaded too. No thread pinning: torch uses every core.

`subprocess` runs the same fit and predict through GOVERNOR's worker protocol
(`realmlp_worker.py`) and reports the time it adds.

Usage:
    python crash_check.py matrix --rows 600 20000 100000 --repeats 3 --epochs 8 --out results.json
    python crash_check.py matrix --modes inproc --rows 20000 --repeats 1 --cycles 10 --out cycles.json
    python crash_check.py trial --mode inproc --rows 20000 --epochs 8 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def make_data(rows: int, cols: int, seed: int) -> tuple[Any, Any]:
    import pandas as pd
    from sklearn.datasets import make_classification

    x, y = make_classification(n_samples=rows, n_features=cols, n_informative=max(2, cols // 3), random_state=seed)
    return pd.DataFrame(x, columns=[f"f{i}" for i in range(cols)]), pd.Series(y, name="target")


def openmp_libraries() -> list[str]:
    """The OpenMP runtimes mapped into this process (Linux only)."""
    try:
        maps = Path("/proc/self/maps").read_text()
    except OSError:
        return []
    names = ("libgomp", "libomp", "libiomp")
    libs = {line.split()[-1] for line in maps.splitlines() if any(n in line.rsplit("/", 1)[-1] for n in names)}
    return sorted(libs)


def warm_other_models(x: Any, y: Any) -> None:
    """Load and use the other OpenMP users, as GOVERNOR's MCP server process has them."""
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import HistGradientBoostingClassifier

    n = min(len(x), 5000)
    lgb.LGBMClassifier(n_estimators=10, verbose=-1).fit(x[:n], y[:n])
    xgb.XGBClassifier(n_estimators=10).fit(x[:n], y[:n])
    HistGradientBoostingClassifier(max_iter=10).fit(x[:n], y[:n])


def realmlp_params(epochs: int, seed: int) -> dict[str, Any]:
    return {"n_cv": 1, "random_state": seed, "n_epochs": epochs, "verbosity": 0}


def trial_inproc(rows: int, cols: int, epochs: int, seed: int, estimator: str, cycles: int = 1) -> dict[str, Any]:
    import asyncio

    import numpy as np
    from sklearn.metrics import roc_auc_score

    x, y = make_data(rows, cols, seed)
    split = int(rows * 0.8)
    warm_other_models(x, y)

    async def fit_tool() -> dict[str, Any]:
        import torch

        if estimator == "tabm":
            from pytabkit import TabM_D_Classifier as cls
        else:
            from pytabkit import RealMLP_TD_Classifier as cls
        t0 = time.monotonic()
        model = cls(**realmlp_params(epochs, seed))
        model.fit(x[:split], y[:split])
        t1 = time.monotonic()
        proba = np.asarray(model.predict_proba(x[split:]))
        t2 = time.monotonic()
        return {
            "fit_s": t1 - t0,
            "predict_s": t2 - t1,
            "auc": float(roc_auc_score(y[split:], proba[:, 1])),
            "torch_threads": torch.get_num_threads(),
        }

    def run_in_thread() -> dict[str, Any]:
        # GOVERNOR's JobManager._run_in_thread: a fresh loop inside the worker thread.
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(fit_tool())
        finally:
            loop.close()

    async def server() -> dict[str, Any]:
        # A long-lived server runs many fits in one process: `cycles` of them, one after another.
        runs = [await asyncio.to_thread(run_in_thread) for _ in range(cycles)]
        out = dict(runs[-1])
        if cycles > 1:
            out["per_cycle"] = [{k: v for k, v in r.items() if k in ("fit_s", "predict_s", "auc")} for r in runs]
        return out

    result = asyncio.run(server())
    result["openmp"] = openmp_libraries()
    return result


def trial_subprocess(rows: int, cols: int, epochs: int, seed: int, estimator: str) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    x, y = make_data(rows, cols, seed)
    split = int(rows * 0.8)
    warm_other_models(x, y)
    params = realmlp_params(epochs, seed)
    timings: dict[str, float] = {}

    def run_worker(payload: dict[str, Any], mode: str) -> tuple[Any, float]:
        with tempfile.TemporaryDirectory(prefix="realmlp_") as tmp:
            src, dst = Path(tmp) / "in.pkl", Path(tmp) / "out.pkl"
            t0 = time.monotonic()
            with src.open("wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            proc = subprocess.run(  # noqa: S603 - fixed argv
                [
                    sys.executable,
                    str(HERE / "realmlp_worker.py"),
                    "--input",
                    str(src),
                    "--output",
                    str(dst),
                    "--mode",
                    mode,
                ],
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"worker rc={proc.returncode}: {proc.stdout[-500:]} {proc.stderr[-2000:]}")
            with dst.open("rb") as f:
                out = pickle.load(f)  # noqa: S301 - our own worker's output
            return out, time.monotonic() - t0

    model, timings["fit_total_s"] = run_worker(
        {"x": x[:split], "y": y[:split], "params": params, "estimator": estimator}, "fit"
    )
    proba, timings["predict_total_s"] = run_worker({"model": model, "x": x[split:]}, "predict")
    timings["auc"] = float(roc_auc_score(y[split:], proba[:, 1]))
    timings["openmp_parent"] = openmp_libraries()  # type: ignore[assignment]
    return timings


def run_trial(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    if args.mode == "inproc":
        result = trial_inproc(args.rows, args.cols, args.epochs, args.seed, args.estimator, args.cycles)
    else:
        result = trial_subprocess(args.rows, args.cols, args.epochs, args.seed, args.estimator)
    result["wall_s"] = time.monotonic() - t0
    print(json.dumps(result))
    return 0


def run_matrix(args: argparse.Namespace) -> int:
    results: list[dict[str, Any]] = []
    meta = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
    }
    for mode in args.modes:
        for rows in args.rows:
            for seed in range(args.repeats):
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "trial",
                    "--mode",
                    mode,
                    "--rows",
                    str(rows),
                    "--cols",
                    str(args.cols),
                    "--epochs",
                    str(args.epochs),
                    "--seed",
                    str(seed),
                    "--estimator",
                    args.estimator,
                    "--cycles",
                    str(args.cycles),
                ]
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, check=False)  # noqa: S603
                    status = "ok" if proc.returncode == 0 else ("signal" if proc.returncode < 0 else "error")
                    entry: dict[str, Any] = {"rc": proc.returncode, "status": status}
                    if proc.returncode == 0:
                        entry.update(json.loads(proc.stdout.strip().splitlines()[-1]))
                    else:
                        entry["stderr_tail"] = proc.stderr[-1500:]
                except subprocess.TimeoutExpired:
                    entry = {"rc": None, "status": "hang"}
                entry.update(
                    {
                        "mode": mode,
                        "rows": rows,
                        "cols": args.cols,
                        "seed": seed,
                        "epochs": args.epochs,
                        "estimator": args.estimator,
                        "cycles": args.cycles,
                        "driver_wall_s": time.monotonic() - t0,
                    }
                )
                print(json.dumps(entry), flush=True)
                results.append(entry)
    if args.out:
        Path(args.out).write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    trial = sub.add_parser("trial")
    trial.add_argument("--mode", choices=("inproc", "subprocess"), required=True)
    trial.add_argument("--rows", type=int, required=True)
    trial.add_argument("--cols", type=int, default=60)
    trial.add_argument("--epochs", type=int, default=8)
    trial.add_argument("--seed", type=int, default=0)
    trial.add_argument("--estimator", choices=("realmlp", "tabm"), default="realmlp")
    trial.add_argument("--cycles", type=int, default=1)
    matrix = sub.add_parser("matrix")
    matrix.add_argument("--modes", nargs="+", default=["inproc", "subprocess"])
    matrix.add_argument("--rows", type=int, nargs="+", default=[600, 20000, 100000])
    matrix.add_argument("--cols", type=int, default=60)
    matrix.add_argument("--epochs", type=int, default=8)
    matrix.add_argument("--repeats", type=int, default=3)
    matrix.add_argument("--estimator", choices=("realmlp", "tabm"), default="realmlp")
    matrix.add_argument("--cycles", type=int, default=1, help="fits per process (inproc only)")
    matrix.add_argument("--timeout", type=float, default=1800)
    matrix.add_argument("--out")
    args = parser.parse_args()
    return run_trial(args) if args.cmd == "trial" else run_matrix(args)


if __name__ == "__main__":
    sys.exit(main())
