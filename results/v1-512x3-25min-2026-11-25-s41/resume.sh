#!/bin/sh
set -eu
cd /Users/camilacepeda/Codigos/gangfight
GF_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 /Users/camilacepeda/Codigos/gangfight/.venv/bin/python training/benchmarks/train_native.py /Users/camilacepeda/Codigos/gangfight/results/v1-512x3-25min-2026-11-25-s41/config.yaml --env=/Users/camilacepeda/Codigos/gangfight/builds/training-runs/v1-25min-2026-11-25/GangFight.app --run-id=v1-512x3 --results-dir=/Users/camilacepeda/Codigos/gangfight/results/v1-512x3-25min-2026-11-25-s41 --resume --seed=41 --num-envs=2 --base-port=62450 --torch-device=cpu --no-graphics --env-args --gf-mode ffa --gf-opponents chase --gf-opponent-pool chase,edge,random,passive --gf-arenas 4
