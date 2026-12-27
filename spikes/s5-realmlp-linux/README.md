# Spike S5: RealMLP on Linux

Throwaway code. It answers plan 0.2's S5 questions:

1. Does GOVERNOR's macOS-only RealMLP crash happen in a Linux container, and should the RealMLP subprocess stay?
2. What does it cost to run a slow tool in a child process that the MCP kit can kill (plan 1.1), passing a DataFrame in and a fitted model and a DataFrame out? Fork with copy-on-write, or spawn with files?

The answers and their consequences are in [decision record 0005](../../docs/decisions/0005-spike-s5-realmlp-linux.md).

## Environment

Docker Desktop on an Apple M1 Pro: a **linux/arm64** container (kernel 7.0.14-linuxkit, Debian trixie, glibc 2.41) with 10 CPUs and 7.7 GiB of memory. The main runs use **Python 3.14.11**, which `ds-tools` will run. A shorter set ran on Python 3.13.18, GOVERNOR's own minor version, and a first full run used Python 3.12 (`results/py3.12/`, on Debian bookworm). This is not amd64; see the caveats in the decision record.

The image pins the RealMLP stack that GOVERNOR's venv runs today (`requirements.txt`): pytabkit 1.7.3, torch 2.14.1 (CPU wheel), PyTorch Lightning 2.6.6, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1. All have cp314 Linux wheels. It installs them with `uv pip`, with bytecode compiled.

In the container, torch and LightGBM share the system GNU `libgomp`, and scikit-learn loads its own vendored copy. GOVERNOR's macOS venv instead carries two copies of LLVM's `libomp` (torch's and scikit-learn's).

## Files

| File | What it does |
|------|--------------|
| `Dockerfile`, `requirements.txt` | The image (`--build-arg PYTHON_VERSION=3.13` for GOVERNOR's Python). It runs batch scripts, so it has no health check. |
| `crash_check.py` | Part 1. `trial --mode inproc` repeats GOVERNOR's crash path: an asyncio loop in the main thread, the tool run through `asyncio.to_thread` and a new event loop (`JobManager._run_in_thread`), after LightGBM, XGBoost and scikit-learn have used OpenMP; it fits RealMLP-TD (or TabM) and calls `predict_proba`. No thread pinning. `--mode subprocess` runs the same fit and predict through GOVERNOR's worker protocol. `matrix` runs each trial in a fresh process with a timeout, so a crash shows as a signal and a hang as a timeout. |
| `realmlp_worker.py` | A cut-down copy of GOVERNOR's `realmlp_worker.py`: same pickle-file protocol, JSON-lines progress, and thread pinning. |
| `ipc_bench.py` | Part 2. `bench` times the round trip for `thread` (today's path), `fork`, `forkserver`, `spawn` and `spawn+torch`; `fork-matrix` checks whether a forked child survives OpenMP use; `kill` times SIGKILL on a busy child. |
| `run_crash_matrix.sh`, `run_ipc_bench.sh` | The runs recorded in `results/`. |
| `results/py3.14/`, `results/py3.13/`, `results/py3.12/` | Raw results. `results/py3.14/no-bytecode/` is a run of the image before it compiled bytecode. |

## Run it

The spike departs from CLAUDE.md (a bare `python` in the container, scripts outside the main test suite) in the way review queue item Spike S4, 10 describes.

```bash
cd spikes/s5-realmlp-linux
docker build -t mrg-spike-s5:py3.14 .
mkdir -p results/py3.14 && chmod 777 results/py3.14
run() { docker run --rm --shm-size=4g -v "$PWD":/spike:ro -v "$PWD/results/py3.14":/out mrg-spike-s5:py3.14 sh "/spike/$1"; }
run run_crash_matrix.sh   # about 35 minutes
run run_ipc_bench.sh      # about 15 minutes
```

## Results, part 1: the crash

Every trial finished with exit code 0, on every Python version. None crashed or hung.

Python 3.14:

| Mode | Estimator | Rows x 60 columns | Epochs | Trials | Fit (s) | Predict (s) |
|------|-----------|-------------------|--------|--------|---------|-------------|
| in process | RealMLP-TD | 600 | 8 | 5 | 0.4 to 0.9 | 0.01 to 0.04 |
| in process | RealMLP-TD | 20,000 | 8 | 5 | 16.2 to 17.3 | 0.1 |
| in process | RealMLP-TD | 20,000 | 8 | 10 fits in one process | 174 in all | |
| in process | RealMLP-TD | 100,000 | 8 | 3 | 82.2 to 86.6 | 0.4 to 0.5 |
| in process | RealMLP-TD | 400,000 | 4 | 1 | 162.8 | 1.3 |
| in process | RealMLP-TD | 560,000 | 4 | 1 | 233.8 | 1.8 |
| in process | TabM | 20,000 | 8 | 2 | 127.4 to 128.1 | 0.5 |
| subprocess | RealMLP-TD | 600 | 8 | 2 | 4.7 to 5.9 | 2.9 to 3.2 |
| subprocess | RealMLP-TD | 20,000 | 8 | 2 | 23.7 to 23.8 | 3.3 to 3.4 |
| subprocess | RealMLP-TD | 100,000 | 8 | 2 | 77.6 to 78.1 | 3.9 to 4.1 |

Python 3.13 (in process, RealMLP-TD): 600 rows three times, 20,000 rows three times (15.4 to 15.7 s), 100,000 rows once (77.4 s) and 560,000 rows once (214.1 s, 4 epochs). Python 3.12 (in process): the same matrix as 3.14, all passing.

In process, torch used all 10 threads. The subprocess times include starting Python, importing torch and pytabkit for each of the fit and the predict, the pickle files, and the worker's pin to one thread. The pin made no consistent difference to fit time: 77.6 to 78.1 s pinned against 82.2 to 86.6 s on all threads at 100,000 rows on Python 3.14, but 97 to 99 s against 78 to 86 s on Python 3.12. 560,000 rows is the size of GOVERNOR's run that hung on macOS. On Python 3.14, torch warns that `torch.jit.script` is not supported on 3.14 and may break; RealMLP and TabM worked regardless.

## Results, part 2: the child process

### Fork after OpenMP use

`fork-matrix` warms some libraries' OpenMP pools in the parent, forks, and uses some libraries in the child (two tries each, 30-second timeout). Python 3.14:

| Parent used | Child uses | Result |
|-------------|------------|--------|
| nothing | scikit-learn, LightGBM or torch | ok |
| scikit-learn | scikit-learn | SIGSEGV (both) |
| LightGBM | LightGBM | hang (both) |
| torch | torch | hang (both) |
| LightGBM | torch | hang (both) |
| torch | LightGBM | hang (both) |
| scikit-learn | LightGBM or torch | ok |
| LightGBM or torch | scikit-learn | ok |
| all three | all three | SIGSEGV (both) |

Python 3.12 gave the same table, except that scikit-learn after scikit-learn hung instead of crashing. GNU `libgomp` is not fork-safe: once the parent has used a `libgomp` thread pool, a forked child that uses the same copy deadlocks or crashes. Torch and LightGBM share one copy here, so either one breaks the other. The MCP server runs fits, so it cannot fork a child for the next one.

### Round trip

The work is a 10-iteration HistGradientBoosting fit and a prediction column, so `overhead = total - work` is what the child process adds. Medians of three runs (two for 1,000,000 rows) after a warm-up run, on Python 3.14. The parent is kept clean so that `fork` can be measured at all: its numbers are the best case copy-on-write could give. Files are pickles in `/tmp` (an overlay file system), except the 1,000,000-row run, which used `/dev/shm`; at 440,000 rows the two made no consistent difference.

| Rows x columns | Frame | thread | fork | forkserver | spawn | spawn, importing torch |
|----------------|-------|--------|------|------------|-------|------------------------|
| 10,000 x 20 | 1.6 MB | 0.00 | 0.01 | 0.02 | 1.09 | 1.87 |
| 100,000 x 50 | 39 MB | 0.00 | 0.04 | 0.05 | 1.10 | 2.14 |
| 440,000 x 70 | 238 MB | 0.00 | 0.10 | 0.25 | 1.42 | 2.26 |
| 1,000,000 x 100 | 771 MB | 0.01 | 1.00 | 2.54 | 3.96 | not run |

Overhead in seconds. For `spawn`, about 0.3 s is starting Python and 0.6 to 0.9 s is importing numpy, pandas and scikit-learn (1.3 to 1.4 s with torch). The rest grows with the data: 0.2 to 0.9 s for each of the four pickle steps at 770 MB.

**Bytecode matters.** Before the image compiled bytecode (`uv pip` does not by default), the same imports took 2.5 to 2.8 s (4.3 to 4.6 s with torch), so `spawn` cost 3.0 to 3.7 s per call (`results/py3.14/no-bytecode/`). The `ds-tools` image must compile bytecode at build time (`UV_COMPILE_BYTECODE=1`).

Memory: the child's private memory (USS) was 0.7 GB for the 238 MB frame and 1.7 GB for the 771 MB frame with `spawn` or `forkserver`, on top of the parent's copy. With `fork` it was 0.3 GB and 0.9 GB, because the inputs are shared.

### Kill

SIGKILL stopped a child busy in an OpenMP fit within 13 to 18 ms for each start method (`results/py3.14/kill.jsonl`).
