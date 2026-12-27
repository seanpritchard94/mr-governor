# Spike S5: RealMLP on Linux

Throwaway code. It answers plan 0.2's S5 questions:

1. Does GOVERNOR's macOS-only RealMLP crash happen in a Linux container, and should the RealMLP subprocess stay?
2. What does it cost to run a slow tool in a child process that the MCP kit can kill (plan 1.1), passing a DataFrame in and a fitted model and a DataFrame out? Fork with copy-on-write, or spawn with files?

The answers and their consequences are in [decision record 0005](../../docs/decisions/0005-spike-s5-realmlp-linux.md).

## Environment

Docker Desktop on an Apple M1 Pro: a **linux/arm64** container (kernel 7.0.14-linuxkit, glibc 2.36) with 10 CPUs and 7.7 GiB of memory. Python 3.12.16. The image pins the RealMLP stack that GOVERNOR's venv runs today (`requirements.txt`): pytabkit 1.7.3, torch 2.14.1 (CPU wheel), PyTorch Lightning 2.6.6, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1. This is not amd64; see the caveats in the decision record.

In the container, torch and LightGBM share the system GNU `libgomp`, and scikit-learn loads its own vendored copy. GOVERNOR's macOS venv instead carries two copies of LLVM's `libomp` (torch's and scikit-learn's).

## Files

| File | What it does |
|------|--------------|
| `Dockerfile`, `requirements.txt` | The image. It runs batch scripts, so it has no health check. |
| `crash_check.py` | Part 1. `trial --mode inproc` repeats GOVERNOR's crash path: an asyncio loop in the main thread, the tool run through `asyncio.to_thread` and a new event loop (`JobManager._run_in_thread`), after LightGBM, XGBoost and scikit-learn have used OpenMP; it fits RealMLP-TD (or TabM) and calls `predict_proba`. No thread pinning. `--mode subprocess` runs the same fit and predict through GOVERNOR's worker protocol. `matrix` runs each trial in a fresh process with a timeout, so a crash shows as a signal and a hang as a timeout. |
| `realmlp_worker.py` | A cut-down copy of GOVERNOR's `realmlp_worker.py`: same pickle-file protocol, JSON-lines progress, and thread pinning. |
| `ipc_bench.py` | Part 2. `bench` times the round trip for `thread` (today's path), `fork`, `forkserver`, `spawn` and `spawn+torch`; `fork-matrix` checks whether a forked child survives OpenMP use; `kill` times SIGKILL on a busy child. |
| `run_crash_matrix.sh`, `run_ipc_bench.sh` | The runs recorded in `results/`. |
| `results/*.json` | Raw results. |

## Run it

```bash
cd spikes/s5-realmlp-linux
docker build -t mrg-spike-s5 .
mkdir -p results && chmod 777 results
docker run --rm -v "$PWD":/spike:ro -v "$PWD/results":/out mrg-spike-s5 sh /spike/run_crash_matrix.sh          # about 35 minutes
docker run --rm --shm-size=4g -v "$PWD":/spike:ro -v "$PWD/results":/out mrg-spike-s5 sh /spike/run_ipc_bench.sh  # about 20 minutes
```

## Results, part 1: the crash

Every trial finished with exit code 0. None crashed or hung.

| Mode | Estimator | Rows x 60 columns | Epochs | Trials | Fit (s) | Predict (s) |
|------|-----------|-------------------|--------|--------|---------|-------------|
| in process | RealMLP-TD | 600 | 8 | 5 | 0.4 | 0.01 |
| in process | RealMLP-TD | 20,000 | 8 | 5 | 15.7 to 16.9 | 0.07 |
| in process | RealMLP-TD | 20,000 | 8 | 10 fits in one process | 193 in all | |
| in process | RealMLP-TD | 100,000 | 8 | 3 | 78.0 to 85.5 | 0.3 |
| in process | RealMLP-TD | 400,000 | 4 | 1 | 165.5 | 1.2 |
| in process | RealMLP-TD | 560,000 | 4 | 1 | 263.1 | 2.1 |
| in process | TabM | 20,000 | 8 | 2 | 131.2 to 133.1 | 0.5 to 0.6 |
| subprocess | RealMLP-TD | 600 | 8 | 2 | 5.6 to 5.9 | 3.2 to 3.4 |
| subprocess | RealMLP-TD | 20,000 | 8 | 2 | 24.1 to 31.7 | 3.5 to 4.3 |
| subprocess | RealMLP-TD | 100,000 | 8 | 2 | 97.2 to 99.3 | 4.3 to 4.9 |

In process, torch used all 10 threads. The subprocess times include starting Python, importing torch and pytabkit (about 3 seconds for each of the fit and the predict), the pickle files, and the worker's pin to one thread. 560,000 rows is the size of GOVERNOR's run that hung on macOS.

## Results, part 2: the child process

### Fork after OpenMP use

`fork-matrix` warms some libraries' OpenMP pools in the parent, forks, and uses some libraries in the child (two tries each, 60-second timeout):

| Parent used | Child uses | Result |
|-------------|------------|--------|
| nothing | scikit-learn, LightGBM or torch | ok |
| scikit-learn | scikit-learn | hang (both; a SIGSEGV in an earlier run) |
| LightGBM | LightGBM | hang (both) |
| torch | torch | hang (both) |
| LightGBM | torch | hang (both) |
| torch | LightGBM | hang (both) |
| scikit-learn | LightGBM or torch | ok |
| LightGBM or torch | scikit-learn | ok |
| all three | all three | SIGSEGV (both) |

GNU `libgomp` is not fork-safe: once the parent has used a `libgomp` thread pool, a forked child that uses the same copy deadlocks or crashes. Torch and LightGBM share one copy here, so either one poisons the other. The MCP server runs fits, so it cannot fork a child for the next one.

### Round trip

The work is a 10-iteration HistGradientBoosting fit and a prediction column, so `overhead = total - work` is what the child process adds. Medians of three runs (two for 1,000,000 rows) after a warm-up run. The parent is kept clean so that `fork` can be measured at all: its numbers are the best case copy-on-write could give. Files are pickles in `/tmp` (an overlay file system); `/dev/shm` made no consistent difference.

| Rows x columns | Frame | thread | fork | forkserver | spawn | spawn, importing torch |
|----------------|-------|--------|------|------------|-------|------------------------|
| 10,000 x 20 | 1.6 MB | 0.00 | 0.01 | 0.02 | 1.37 | 2.18 |
| 100,000 x 50 | 39 MB | 0.00 | 0.05 | 0.05 | 1.23 | 2.03 |
| 440,000 x 70 | 238 MB | 0.00 | 0.30 | 0.31 | 1.91 | 3.11 |
| 1,000,000 x 100 | 771 MB | 0.01 | 0.75 | 3.76 | 4.92 | not run |

Overhead in seconds. For `spawn`, about 0.3 s is starting Python and 0.8 to 1.0 s is importing numpy, pandas and scikit-learn (1.4 to 1.8 s with torch). The rest grows with the data: about 1 s for each of the four pickle steps per 770 MB.

Memory: the child's private memory (USS) was 0.7 GB for the 238 MB frame and 1.7 GB for the 771 MB frame with `spawn` or `forkserver`, on top of the parent's copy. With `fork` it was 0.3 GB and 0.9 GB, because the inputs are shared.

### Kill

SIGKILL stopped a child busy in an OpenMP fit within 18 to 20 ms for each start method (`results/kill.jsonl`).
