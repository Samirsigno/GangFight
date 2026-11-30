"""Evaluate the last V1 checkpoint and verify the outcomes against Unity events."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import onnx
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
BASELINE = ROOT.parent / 'v1-512x3-25min-2026-11-25-s41'
BEHAVIOR = 'GangFightFighterV4'
MODEL = ROOT / 'v1-512x3'
CHECKPOINT = MODEL / BEHAVIOR / 'checkpoint.pt'
BOTS = ('passive', 'random', 'chase', 'edge')
METRICS = ('Environment/Cumulative Reward', 'GangFight/LearnerWin',
           'GangFight/Timeout', 'GangFight/RoundSeconds', 'Policy/Entropy')


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def verify_training():
    metadata = read_json(ROOT / 'metadata.json')
    timing = read_json(ROOT / 'timing.json')
    step = timing['steps'][BEHAVIOR]
    state = torch.load(CHECKPOINT, map_location='cpu')
    assert state['global_step']['_GlobalSteps__global_step'].item() == step
    assert state['Policy']['network_body._body_endoder.seq_layers.0.weight'].shape == (512, 526)
    assert state['Policy']['network_body._body_endoder.seq_layers.4.weight'].shape == (512, 512)
    assert state['Optimizer:value_optimizer']['state']
    assert all(torch.isfinite(tensor).all() for tensor in state['Policy'].values())
    assert timing['stop_reason'] in ('max_steps', 'wall_clock_budget')
    if timing['stop_reason'] == 'max_steps':
        assert step >= 5_000_000
    else:
        assert timing['learning_seconds'] >= 4080
    assert hashlib.sha256(Path(metadata['original_checkpoint']).read_bytes()).hexdigest() == metadata['original_checkpoint_sha256']
    onnx.checker.check_model(onnx.load(str(MODEL / f'{BEHAVIOR}.onnx')))
    return metadata, timing


def run_bot(bot, index, player):
    folder = ROOT / 'evaluation' / bot
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / 'evaluation.json'
    if not output.exists():
        event_file = folder / f'evaluation-{bot}.jsonl'
        if event_file.exists():
            archive = folder / 'interrupted'
            archive.mkdir(exist_ok=False)
            event_file.rename(archive / event_file.name)
            (folder / 'evaluation.log').rename(archive / 'evaluation.log')
        command = [
            sys.executable, 'training/evaluation/evaluate_policy.py',
            '--player', player, '--checkpoint', str(CHECKPOINT), '--units', '512',
            '--layers', '3', '--opponents', bot, '--rounds', '100', '--seed', '9001',
            '--base-port', str(64200 + index * 10), '--output', str(output),
        ]
        with (folder / 'evaluation.log').open('w') as log:
            subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=1200)
    result, = read_json(output)
    print(bot, result['outcomes'], flush=True)
    return result, folder / f'evaluation-{bot}.jsonl'


def summarize(result, path):
    assert result['rounds'] == 100
    assert result['seed'] == 9001
    assert result['observation_count'] == 526
    grouped = defaultdict(list)
    endings = []
    with path.open() as stream:
        for line in stream:
            event = json.loads(line)
            grouped[(event['arena'], event['round'])].append(event)
            if event['type'] in ('winner', 'draw', 'timeout'):
                endings.append(event)
                if len(endings) == result['rounds']:
                    break
    outcomes = Counter()
    attributed = 0
    self_falls = 0
    for ending in endings:
        outcome = ending['type']
        if outcome == 'winner':
            outcome = 'win' if ending['slot'] == 0 else 'loss'
        outcomes[outcome] += 1
        for event in grouped[(ending['arena'], ending['round'])]:
            if event['type'] == 'elimination':
                attributed += event['slot'] == 1 and event['other'] == 0
                self_falls += event['slot'] == 0 and event['other'] == -1
    assert len(endings) == result['rounds'] and dict(outcomes) == result['outcomes']
    return dict(wins=outcomes['win'], losses=outcomes['loss'], draws=outcomes['draw'],
                timeouts=outcomes['timeout'], ejections=attributed, self_falls=self_falls,
                rounds=len(endings), wilson=result['wilson_95'])


def collect_curves(original_timing, timing):
    original = read_json(BASELINE / 'training-scalars.json')
    start = timing['started_unix_seconds']
    events = EventAccumulator(str(MODEL / BEHAVIOR), size_guidance={'scalars': 0}).Reload()
    curves = {}
    elapsed_before = original_timing['learning_seconds']
    for metric in METRICS:
        curves[metric] = [
            dict(**point, phase='original', minutes=point['wall_seconds'] / 60)
            for point in original[metric]
        ] + [
            dict(phase='continuation', step=p.step, value=p.value,
                 minutes=(elapsed_before + max(0, p.wall_time - start)) / 60)
            for p in events.Scalars(metric) if p.step > original_timing['steps'][BEHAVIOR]
        ]
    save_json(ROOT / 'training-curves.json', curves)
    with (ROOT / 'training-curves.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric', 'phase', 'step', 'minutes', 'value'])
        for metric, points in curves.items():
            writer.writerows((metric, p['phase'], p['step'], p['minutes'], p['value']) for p in points)
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    metadata, timing = verify_training()
    print('Checkpoint and ONNX verified at', timing['steps'][BEHAVIOR], flush=True)
    if args.validate_only:
        return
    original = {r['opponent']: r for r in read_json(BASELINE / 'evaluation-final.json')}
    results = {}
    with ThreadPoolExecutor(max_workers=len(BOTS)) as pool:
        futures = {pool.submit(run_bot, bot, i, metadata['player']): bot
                   for i, bot in enumerate(BOTS)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    combats = [
        dict(bot=bot,
             before=summarize(original[bot], BASELINE / f'evaluation-final-{bot}.jsonl'),
             after=summarize(*results[bot]))
        for bot in BOTS
    ]
    original_timing = read_json(BASELINE / 'timing.json')
    curves = collect_curves(original_timing, timing)
    count = len(list((MODEL / BEHAVIOR).glob(f'{BEHAVIOR}-*.pt')))
    summary = dict(timing=timing, start_step=metadata['start_step'],
                   final_step=timing['steps'][BEHAVIOR], checkpoints=count,
                   combined_minutes=(original_timing['learning_seconds'] + timing['learning_seconds']) / 60,
                   combats=combats)
    for phase in ('original', 'continuation'):
        summary[f'{phase}_last_30_intervals'] = {
            key: sum(values) / len(values)
            for key, points in curves.items()
            if (values := [p['value'] for p in points if p['phase'] == phase][-30:])
        }
    save_json(ROOT / 'summary.json', summary)
    with (ROOT / 'combat-metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['rival', 'fase', 'victorias', 'derrotas', 'empates',
                         'tiempo_agotado', 'expulsiones_atribuidas', 'caidas_propias',
                         'partidas', 'wilson_95_inferior', 'wilson_95_superior'])
        for matchup in combats:
            for phase in ('before', 'after'):
                row = matchup[phase]
                writer.writerow([matchup['bot'], phase, row['wins'], row['losses'],
                                 row['draws'], row['timeouts'], row['ejections'],
                                 row['self_falls'], row['rounds'], *row['wilson']])


if __name__ == '__main__':
    main()
