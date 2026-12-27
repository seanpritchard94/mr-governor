#!/bin/sh
# Runs the S5 crash matrix inside the container; results land in /out.
# Pass "quick" for the shorter set used to compare another Python version.
set -e
cd /spike
m() { python crash_check.py matrix "$@"; }
if [ "$1" = "quick" ]; then
    m --modes inproc --rows 600 20000 --repeats 3 --epochs 8 --out /out/crash_inproc_small.json
    m --modes inproc --rows 100000 --repeats 1 --epochs 8 --out /out/crash_inproc_100k.json
    m --modes inproc --rows 560000 --repeats 1 --epochs 4 --out /out/crash_inproc_560k.json
    exit 0
fi
m --modes inproc --rows 600 20000 --repeats 5 --epochs 8 --out /out/crash_inproc_small.json
m --modes inproc --rows 100000 --repeats 3 --epochs 8 --out /out/crash_inproc_100k.json
m --modes inproc --rows 400000 --repeats 1 --epochs 4 --out /out/crash_inproc_400k.json
m --modes inproc --rows 560000 --repeats 1 --epochs 4 --out /out/crash_inproc_560k.json
m --modes inproc --rows 20000 --repeats 2 --epochs 8 --estimator tabm --out /out/crash_inproc_tabm.json
m --modes inproc --rows 20000 --repeats 1 --epochs 8 --cycles 10 --out /out/crash_inproc_cycles.json
m --modes subprocess --rows 600 20000 100000 --repeats 2 --epochs 8 --out /out/crash_subprocess.json
