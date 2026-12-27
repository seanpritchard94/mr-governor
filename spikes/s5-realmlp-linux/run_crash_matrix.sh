#!/bin/sh
# Runs the S5 crash matrix inside the container; results land in /out.
set -e
cd /spike
python crash_check.py matrix --modes inproc --rows 600 20000 --repeats 5 --epochs 8 --out /out/crash_inproc_small.json
python crash_check.py matrix --modes inproc --rows 100000 --repeats 3 --epochs 8 --out /out/crash_inproc_100k.json
python crash_check.py matrix --modes inproc --rows 400000 --repeats 1 --epochs 4 --out /out/crash_inproc_400k.json
python crash_check.py matrix --modes inproc --rows 20000 --repeats 2 --epochs 8 --estimator tabm --out /out/crash_inproc_tabm.json
python crash_check.py matrix --modes subprocess --rows 600 20000 100000 --repeats 2 --epochs 8 --out /out/crash_subprocess.json
python crash_check.py matrix --modes inproc --rows 20000 --repeats 1 --epochs 8 --cycles 10 --out /out/crash_inproc_cycles.json
python crash_check.py matrix --modes inproc --rows 560000 --repeats 1 --epochs 4 --out /out/crash_inproc_560k.json
