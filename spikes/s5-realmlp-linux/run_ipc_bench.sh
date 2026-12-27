#!/bin/sh
# Runs the S5 child-process measurements inside the container; results land in /out.
# Start the container with --shm-size=4g so /dev/shm can hold the largest frames.
set -e
cd /spike
# Is fork safe after the parent has used OpenMP? (Each pair runs in a fresh parent.)
python ipc_bench.py fork-matrix --repeats 2 --timeout 30 --out /out/fork_matrix.json
# How fast does SIGKILL stop a busy child, per start method?
python ipc_bench.py kill > /out/kill.jsonl
# Round-trip cost. The parent is kept clean (no OpenMP used before the fork), or fork would hang,
# so the fork rows are the best case that copy-on-write could give.
python ipc_bench.py bench --clean-parent --sizes 10000x20 100000x50 440000x70 --repeats 3 --out /out/ipc_tmp.json
python ipc_bench.py bench --clean-parent --sizes 440000x70 1000000x100 --methods thread fork forkserver spawn \
    --repeats 2 --tmp /dev/shm --out /out/ipc_shm.json
