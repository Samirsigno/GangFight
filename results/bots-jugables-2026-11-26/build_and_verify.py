from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile

RESULT = Path(__file__).resolve().parent
PROJECT = RESULT.parent.parent
UNITY = Path('/Users/camilacepeda/Applications/Unity/Hub/Editor/6000.3.18f1/Unity.app/Contents/MacOS/Unity')
POLICIES = Path('Assets/GangFight/Resources/Policies')
BUILD = PROJECT / 'builds/bots-jugables-2026-11-26/GangFight.app'


def run(command, path, timeout):
    return subprocess.run(command, cwd=path, timeout=timeout, check=True, stdout=subprocess.DEVNULL)


def ensure_clean(log):
    content = log.read_text()
    diagnostics = content
    if log.name == 'unity-play-mode.log':
        diagnostics = re.sub(
            r'Start Indexing on Editor startup\nArgumentOutOfRangeException:[\s\S]*?'
            r'\(Filename: [^\n]+/QuickSearch/Editor/Indexing/SearchDatabase\.cs Line: \d+\)',
            '', content)
    for error in ('Exception:', 'error CS', 'NullReferenceException', 'Unsupported operator'):
        if error in diagnostics:
            raise RuntimeError(f'Check {log} for {error!r}')
    return content


def verify_editor(project):
    editor_log = RESULT / 'unity-play-mode.log'
    event_file = RESULT / 'unity-play-mode.jsonl'
    command = [str(UNITY), '-batchmode', '-nographics', '-projectPath', str(project), '-executeMethod',
               'GangFight.Editor.VerifyPlayableBots.Run', '-logFile', str(editor_log),
               '--gf-events', str(event_file), '--gf-record-commands']
    if project is not None:
        run(command, project, 240)
    content = ensure_clean(editor_log)
    assert 'GANGFIGHT_PLAYABLE_BOTS_OK' in content
    stages = re.findall(r'GANGFIGHT_PLAYABLE_BOT stage=(\d+) round=(\d+) role=(\S+)', content)
    assert [role for _, _, role in stages] == ['model:Champion', 'model:Lstm128', 'model:Lstm128', 'edge', 'model:Champion']
    events = [json.loads(line) for line in event_file.read_text().splitlines()]
    report = []
    for stage, round_id, role in stages:
        commands = [event for event in events if event['type'] == 'command' and
                    event['slot'] == 1 and event['round'] == int(round_id)]
        distinct = len({(e['x'], e['z'], e['buttons']) for e in commands})
        assert len(commands) >= 18 and distinct > 1, (stage, role, len(commands), distinct)
        report.append(dict(stage=int(stage), round=int(round_id), role=role, commands=len(commands), distinct=distinct))
    return report


def verify_build(role, existing=False):
    label = role.split(':')[1]
    logfile = RESULT / f'{label}-native.log'
    events = RESULT / f'{label}-native.jsonl'
    command = [str(BUILD / 'Contents/MacOS/GangFight'), '-batchmode', '-nographics',
               '-logFile', str(logfile), '--gf-mode', 'evaluate', '--gf-roles', role + ',edge',
               '--gf-timeout', '12', '--gf-record-commands', '--gf-events', str(events)]
    if not existing:
        run(command, PROJECT, 45)
    ensure_clean(logfile)
    data = [json.loads(line) for line in events.read_text().splitlines()]
    assert sum(e['type'] in ('winner', 'timeout', 'draw') for e in data) == 1
    commands = [e for e in data if e['type'] == 'command' and e['slot'] == 0]
    distinct = len({(e['x'], e['z'], e['buttons']) for e in commands})
    assert len(commands) >= 18 and distinct > 1, (role, len(commands), distinct)
    return dict(role=role, commands=len(commands), distinct=distinct)


def main():
    with tempfile.TemporaryDirectory(prefix='gangfight-playable-bots-') as name:
        project = Path(name)
        for folder in ('Assets', 'Packages', 'ProjectSettings'):
            shutil.copytree(PROJECT / folder, project / folder)
        shutil.copy2(RESULT / 'VerifyPlayableBots.cs', project / 'Assets/GangFight/Editor/VerifyPlayableBots.cs')
        buildlog = RESULT / 'unity-build.log'
        build = [str(UNITY), '-batchmode', '-nographics', '-quit', '-projectPath', str(project),
                 '-buildTarget', 'OSXUniversal', '-executeMethod', 'GangFight.Editor.BuildGangFight.Mac',
                 '-logFile', str(buildlog)]
        run(build, project, 600)
        assert 'GANGFIGHT_BUILD_OK' in ensure_clean(buildlog)
        for asset in ('V4.meta', 'V4/Champion.onnx.meta', 'V4/Lstm128.onnx.meta'):
            destination = PROJECT / POLICIES / asset
            if not destination.exists():
                shutil.copy2(project / POLICIES / asset, destination)
        BUILD.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(project / 'builds/macOS/GangFight.app', BUILD, symlinks=True)
        print(f'Built {BUILD}', flush=True)
        with ThreadPoolExecutor() as pool:
            native_runner = pool.submit(lambda: [verify_build(role) for role in ('model:Champion', 'model:Lstm128')])
            editor = verify_editor(project)
            native = native_runner.result()
    write_report(editor, native)


def write_report(editor, native):
    assert 'GANGFIGHT_BUILD_OK' in ensure_clean(RESULT / 'unity-build.log')
    model_hashes = {}
    for label in ('Champion', 'Lstm128'):
        path = PROJECT / POLICIES / 'V4' / f'{label}.onnx'
        model_hashes[label] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(app=str(BUILD), editor_switches=editor, native=native, model_sha256=model_hashes)
    (RESULT / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    if sys.argv[1:] == ['--existing']:
        write_report(verify_editor(None), [verify_build(role, existing=True)
                     for role in ('model:Champion', 'model:Lstm128')])
    else:
        main()
