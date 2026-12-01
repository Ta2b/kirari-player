#!/usr/bin/env python3
"""Private RC11 diagnostic; prepare is CPU only, tune requires explicit authorization and both GPU locks."""
import argparse
import json
import subprocess
from pathlib import Path
from prepare import CANDIDATE, UP, SOURCE, SOURCE_SHA, here, compile_link, sha, need

PREVIOUS = here.parent / 'rife-fused-diagnostic/wide-private/motion-b2-private/span-private/retune4x8-private/prepare-v1.json'
BASE_SHA = '18e37f9635c77ff57364dfc7ffd2f10401b84d1afe1ae782687525f09fe936b8'
TSV_SHA = '10e619230f4f73cf33e32589c97801df1f60c7081b14dffdc09398d2eea55a3c'
SRC = here / 'full_precision_retune.cpp'
REC = here / 'full-precision-retune-prepare-v3.json'
RESULT = here / 'full-precision-retune-result-v3.json'
WORK = UP / 'span-full-precision-retune-v3'


def input_files():
    a = json.loads(PREVIOUS.read_text())
    artifact = Path(a['local_plan'])
    tsv = artifact.parent / 'autotune.tsv'
    need(a['local_plan_sha256'] == BASE_SHA and sha(artifact) == BASE_SHA and sha(tsv) == TSV_SHA,
         'local strict artifact/TSV changed')
    need(sha(SOURCE) == SOURCE_SHA, 'exact source model changed')
    return artifact, tsv


def prepare():
    artifact, tsv = input_files()
    need(not WORK.exists() and not REC.exists(), 'scratch/receipt must be fresh')
    WORK.mkdir()
    binary = WORK / 'retune'; obj = WORK / 'retune.o'
    compile_link(SRC, obj, binary, WORK)
    cmd = [str(binary), 'inspect', str(artifact), SOURCE_SHA, str(tsv)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    (WORK / 'inspect.log').write_text(result.stdout)
    book = {'scope': 'CPU audit only; no Vulkan device opened', 'artifact': str(artifact), 'artifact_sha256': BASE_SHA,
            'model_sha256': SOURCE_SHA, 'tsv': str(tsv), 'tsv_sha256': TSV_SHA,
            'source_tree': str(CANDIDATE), 'runner_source_sha256': sha(SRC), 'runner': str(binary),
            'runner_sha256': sha(binary), 'inspect_command': cmd, 'exit': result.returncode, 'stdout': result.stdout,
            'future_tune_requires_explicit_GPU_authorization': True}
    REC.write_text(json.dumps(book, indent=2)+'\n')
    input_files()
    print(result.stdout if result.returncode else '\n'.join(x for x in result.stdout.splitlines() if x.startswith('AUDIT')))
    need(result.returncode == 0 and result.stdout.count('affected\t') == 25 and '\nAUDIT\t25\t3\t' in result.stdout,
         'CPU audit red')


def tune(authorized):
    need(authorized, 'GPU run requires --local-authorized and allocation by root')
    artifact, tsv = input_files()
    r = json.loads(REC.read_text())
    binary = WORK / 'retune'
    gpu = WORK / 'gpu'
    need(r['exit'] == 0 and sha(binary) == r['runner_sha256'] and sha(SRC) == r['runner_source_sha256'], 'CPU proof stale')
    need(not RESULT.exists() and not gpu.exists(), 'GPU scratch must be fresh')
    gpu.mkdir()
    # -F exécute sans forker : le timeout ne peut pas laisser une sonde GPU orpheline.
    cmd = ['flock', '-n', '-F', '/run/user/1000/kirari-banc-zml-1000.lock', 'flock', '-n', '-F',
           str(UP.parent / 'rtx.lock'), str(binary), 'tune', str(artifact), SOURCE_SHA, str(tsv), str(gpu)]
    log = gpu / 'tune.log'
    timed_out = False
    with log.open('x') as out:
        try:
            exit_code = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, text=True, timeout=480).returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = 124
    input_files()
    stdout = log.read_text()
    plan = gpu / 'candidate.ajpvk'
    outcome = 'strict-candidate' if exit_code == 0 and '\nCANDIDATE_STRICT\t' in stdout else (
        'unchanged' if exit_code == 0 and '\nUNCHANGED\n' in stdout else 'red')
    need((outcome == 'strict-candidate') == plan.exists(), 'plan existence contradicts strict outcome')
    RESULT.write_text(json.dumps({'scope': 'full-only tuning and strict internal gate; independent image/reader still pending',
                                  'outcome': outcome, 'exit': exit_code, 'timed_out': timed_out, 'command': cmd, 'raw_log': str(log),
                                  'raw_sha256': sha(log), 'stdout': stdout, 'candidate': str(plan) if plan.exists() else None,
                                  'candidate_sha256': sha(plan) if plan.exists() else None}, indent=2)+'\n')
    print(outcome)
    for line in stdout.splitlines():
        if line.startswith(('TUNING', 'FIDELITY', 'CANDIDATE_', 'UNCHANGED', 'REFUS', 'decision')):
            print(line)
    raise SystemExit(exit_code)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['prepare', 'tune'], required=True)
    p.add_argument('--local-authorized', action='store_true')
    a = p.parse_args()
    if a.phase == 'prepare':
        prepare()
    else:
        tune(a.local_authorized)


if __name__ == '__main__':
    main()
