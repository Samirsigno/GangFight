"""Compare focused practice and the mixed run at approximately equal training budgets."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
RESULTS = ROOT.parent
PLAYER = PROJECT / 'builds/training-runs/pasos-2-y-3-2026-11-26/GangFight.app'
RUN25 = RESULTS / 'v1-512x3-25min-2026-11-25-s41'
MIXED = RESULTS / 'v1-512x3-continuacion-68min-2026-11-25-s41'
BEHAVIOR = 'GangFightFighterV4'
MODELS = {
    'initial': RUN25 / 'v1-512x3' / BEHAVIOR / 'checkpoint.pt',
    'mixed': MIXED / 'v1-512x3' / BEHAVIOR / f'{BEHAVIOR}-2299870.pt',
    'easy': ROOT / 'easy/v1-512x3' / BEHAVIOR / 'checkpoint.pt',
}


def read(path):
    return json.loads(path.read_text())


def evaluate(index, policy, scenario, opponent):
    folder = ROOT / 'matchups' / policy / scenario / opponent
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'evaluation.json'
    event_path = folder / f'evaluation-{opponent}.jsonl'
    if not result_path.is_file():
        if event_path.exists():
            previous = folder / 'interrupted'
            previous.mkdir(exist_ok=False)
            event_path.rename(previous / event_path.name)
            (folder / 'evaluation.log').rename(previous / 'evaluation.log')
        command = [
            sys.executable, 'training/evaluation/evaluate_policy.py',
            '--player', str(PLAYER), '--checkpoint', str(MODELS[policy]),
            '--units', '512', '--layers', '3', '--opponents', opponent,
            '--rounds', '100', '--seed', '9001', '--base-port', str(63200 + index),
            '--output', str(result_path),
        ]
        if scenario == 'easy':
            command += ['--half-size', '3.8', '--spawn-radius', '.75']
        with (folder / 'evaluation.log').open('w') as log:
            subprocess.run(command, cwd=PROJECT, check=True, timeout=1500, stdout=log, stderr=subprocess.STDOUT)
    record, = read(result_path)
    assert record['observation_count'] == 526 and record['rounds'] == 100
    rounds = defaultdict(list)
    outcomes = Counter()
    expulsions = 0
    self_falls = 0
    for line in event_path.read_text().splitlines():
        event = json.loads(line)
        key = (event['arena'], event['round'])
        rounds[key].append(event)
        if event['type'] in ('winner', 'draw', 'timeout'):
            outcome = event['type']
            if outcome == 'winner':
                outcome = 'win' if event['slot'] == 0 else 'loss'
            outcomes[outcome] += 1
            affected = [item for item in rounds.pop(key) if item['type'] == 'elimination']
            expulsions += sum(item['slot'] == 1 and item['other'] == 0 for item in affected)
            self_falls += sum(item['slot'] == 0 and item['other'] == -1 for item in affected)
            if outcomes.total() == record['rounds']:
                break
    assert dict(outcomes) == record['outcomes']
    result = dict(policy=policy, scenario=scenario, opponent=opponent, rounds=100,
                  wins=outcomes['win'], losses=outcomes['loss'], timeouts=outcomes['timeout'],
                  draws=outcomes['draw'], expulsions=expulsions, self_falls=self_falls,
                  wilson_95=record['wilson_95'])
    print(json.dumps(result), flush=True)
    return result


def main():
    timing = read(ROOT / 'easy/timing.json')
    if timing.get('stop_reason') != 'step_budget':
        raise RuntimeError(f'The planned experience budget was not reached: {timing}')
    jobs = [
        ('initial', 'easy', 'passive'),
        ('mixed', 'easy', 'passive'), ('easy', 'easy', 'passive'),
        ('mixed', 'normal', 'passive'), ('easy', 'normal', 'passive'),
        ('mixed', 'normal', 'chase'), ('easy', 'normal', 'chase'),
        ('mixed', 'normal', 'edge'), ('easy', 'normal', 'edge'),
    ]
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(evaluate, i, *job) for i, job in enumerate(jobs)]
        rows = [future.result() for future in as_completed(futures)]

    archival = read(MIXED / 'summary.json')
    for matchup in archival['combats']:
        if matchup['bot'] == 'random':
            continue
        before = matchup['before']
        rows.append(dict(policy='initial', scenario='normal', opponent=matchup['bot'], rounds=before['rounds'],
                         wins=before['wins'], losses=before['losses'], timeouts=before['timeouts'],
                         draws=before['draws'], expulsions=before['ejections'], self_falls=before['self_falls'],
                         wilson_95=before['wilson']))

    rows.sort(key=lambda row: (row['scenario'], row['opponent'], row['policy']))
    summary = dict(timing=timing, starting_step=1_343_182, mixed_step=2_299_870,
                   easy_half_size_metres=3.8, easy_duel_separation_metres=1.5, matchups=rows)
    (ROOT / 'easy-results.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (ROOT / 'easy-results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
