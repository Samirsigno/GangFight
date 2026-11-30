"""Verify the two PPO exports, and play both models using Unity's local inference."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import onnx
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
BEHAVIOR = 'GangFightFighterV4'
EDITOR = Path('/Users/camilacepeda/Applications/Unity/Hub/Editor/6000.3.18f1/Unity.app/Contents/MacOS/Unity')
VARIANTS = [('v1_512x2_control', 'V1ControlSmoke', 0),
            ('v1_512x2_lstm128', 'V1LstmSmoke', 256)]
REPORT = ROOT / 'architecture-validation.json'


def verify_export(variant, label, memory_size):
    folder = ROOT / variant
    timing = json.loads((folder / 'timing.json').read_text())
    assert timing['stop_reason'] == 'step_budget' and timing['steps'][BEHAVIOR] >= 32768
    checkpoint = torch.load(folder / BEHAVIOR / 'checkpoint.pt', map_location='cpu')
    policy = checkpoint['Policy']
    assert policy['network_body._body_endoder.seq_layers.0.weight'].shape == (512, 526)
    assert policy['network_body._body_endoder.seq_layers.2.weight'].shape == (512, 512)
    assert checkpoint['Optimizer:value_optimizer']['state']
    assert all(torch.isfinite(tensor).all() for tensor in policy.values())
    assert int(policy['memory_size_vector'].item()) == memory_size
    path = folder / (BEHAVIOR + '.onnx')
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    inputs = {value.name: value for value in model.graph.input}
    outputs = {value.name for value in model.graph.output}
    assert inputs['obs_0'].type.tensor_type.shape.dim[-1].dim_value == 526
    assert ('recurrent_in' in inputs) == ('recurrent_out' in outputs) == bool(memory_size)
    assert any(node.op_type == 'LSTM' for node in model.graph.node) == bool(memory_size)
    evaluation, = json.loads((folder / 'evaluation-python.json').read_text())
    assert evaluation['memory_size'] == memory_size
    assert evaluation['memory_resets'] >= 12 if memory_size else evaluation['memory_resets'] == 0
    return dict(variant=variant, label=label, steps=timing['steps'][BEHAVIOR],
                seconds=timing['learning_seconds'], memory_size=memory_size,
                evaluation_rounds=evaluation['rounds'], memory_resets=evaluation['memory_resets'],
                onnx=str(path), actor_parameters=sum(v.numel() for k, v in policy.items()
                                   if k.startswith(('network_body.', 'action_model.'))),
                critic_parameters=sum(v.numel() for v in checkpoint['Optimizer:critic'].values()))


def verify_native(player, entry):
    folder = ROOT / entry['variant']
    events = folder / 'unity-inference.jsonl'
    log = folder / 'unity-inference.log'
    command = [str(player), '-batchmode', '-nographics', '-logFile', str(log),
               '--gf-mode', 'evaluate', '--gf-roles', 'model:' + entry['label'] + ',edge',
               '--gf-seed', '9001', '--gf-timeout', '8', '--gf-events', str(events),
               '--gf-record-commands']
    subprocess.run(command, check=True, timeout=90, stdout=subprocess.DEVNULL)
    decoded = [json.loads(line) for line in events.read_text().splitlines()]
    controls = [event for event in decoded if event['type'] == 'command' and event['slot'] == 0]
    assert len(controls) > 10
    assert len({(event['x'], event['z'], event['buttons']) for event in controls}) > 1
    assert sum(event['type'] in ('winner', 'timeout', 'draw') for event in decoded) == 1
    for error in ('Exception:', 'Unsupported operator', 'NullReferenceException'):
        assert error not in log.read_text(), f'{error} in {log}'
    return dict(entry, native_decisions=len(controls), native_verified=True)


def main():
    torch.set_num_threads(1)
    checks = [verify_export(*variant) for variant in VARIANTS]
    print('Exported architectures and Python inference verified.', flush=True)
    player_copy = PROJECT / 'builds/training-runs/pasos-2-y-3-modelos-2026-11-26/GangFight.app'
    with tempfile.TemporaryDirectory(prefix='gangfight-onnx-') as name:
        project = Path(name)
        for folder in ('Assets', 'Packages', 'ProjectSettings'):
            shutil.copytree(PROJECT / folder, project / folder)
        policies = project / 'Assets/GangFight/Resources/Policies/V4'
        policies.mkdir(parents=True, exist_ok=True)
        for entry in checks:
            shutil.copy2(entry['onnx'], policies / (entry['label'] + '.onnx'))
        # Both models are imported and bundled in this isolated project.
        build_log = ROOT / 'build-onnx.log'
        build = [str(EDITOR), '-batchmode', '-nographics', '-quit', '-projectPath', str(project),
                 '-buildTarget', 'OSXUniversal', '-executeMethod', 'GangFight.Editor.BuildGangFight.MacTraining',
                 '-logFile', str(build_log)]
        subprocess.run(build, timeout=900, check=True, cwd=project, stdout=subprocess.DEVNULL)
        assert 'GANGFIGHT_BUILD_OK' in build_log.read_text()
        player_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(project / 'builds/macOS-training/GangFight.app', player_copy, symlinks=True)
    player = player_copy / 'Contents/MacOS/GangFight'
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = list(pool.map(lambda entry: verify_native(player, entry), checks))
    REPORT.write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
