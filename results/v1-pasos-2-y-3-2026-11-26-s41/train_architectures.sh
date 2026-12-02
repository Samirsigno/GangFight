#!/bin/sh
set -eu
root="$PWD/results/v1-pasos-2-y-3-2026-11-26-s41"
player="$PWD/builds/training-runs/pasos-2-y-3-2026-11-26/GangFight.app"
export GF_TRAIN_SECONDS=480 GF_STOP_AT_STEP=32768
export GF_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for variant in v1_512x2_control v1_512x2_lstm128; do
    path="$root/$variant"
    GF_TIMING_FILE="$root/$variant-timing.json" /usr/bin/caffeinate -i .venv/bin/python training/benchmarks/train_timed.py \
        "training/config/$variant.yaml" --env="$player" --run-id="$variant" --results-dir="$root" \
        --seed=41 --num-envs=2 --base-port=62330 --torch-device=cpu --no-graphics \
        --env-args --gf-mode ffa --gf-opponents chase --gf-opponent-pool chase,edge,random,passive --gf-arenas 4 \
        > "$root/$variant-train.log" 2>&1
    mv "$root/$variant-train.log" "$path/train.log"
    mv "$root/$variant-timing.json" "$path/timing.json"
    .venv/bin/python training/evaluation/evaluate_policy.py \
        --player "$player" --checkpoint "$path/GangFightFighterV4/checkpoint.pt" \
        --units 512 --layers 2 --opponents edge --rounds 12 --seed 9001 --base-port 62332 \
        --output "$path/evaluation-python.json" > "$path/evaluation-python.log" 2>&1
done
