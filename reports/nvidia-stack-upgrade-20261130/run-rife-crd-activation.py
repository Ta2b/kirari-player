"""Pilote RIFE 4.25 D1 CRD : A0/A/B cache-seul, aucun chrono ni changement de recette."""

import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import time
import tomllib


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
SEED = UP / 'combined-11.5'
STOCK = UP / 'cert-exact-stage'
CANDIDATE = UP / 'crd-closure-exact-stage'
STAGE = CANDIDATE / 'stage'
CACHE = Path('profil/.cache/kirari/engines')
LOCKS = (Path('/run/user/1000/kirari-banc-zml-1000.lock'), ROOT / 'build/chantier-nvidia/rtx.lock')
GPU = 'NVIDIA GeForce RTX 4070 Ti'
DRIVER = '620.70.06'
MIB = 2**20
ARTIFACT_BUDGET = 192 * MIB
FILE_BUDGET = 48 * MIB
GRID = (30, 136, 1)
MIN_D1 = 30
KEY = r'aji-v3-[0-9a-f]{64}\.engine'
HIT = re.compile(rf'\[prepare\] ([^\n]+?) : moteur en cache ({KEY})(?![A-Za-z0-9_.-])')
WIDE = re.compile(r'glue_conv_kernelILi(\d+)ELi(\d+)ELi(\d+)ELNS\d+_3AccE(\d+)E'
                  r'Lb([01])ELb([01])ELb([01])ELb([01])ELb([01])E')
STAGED = re.compile(r'glue_stagedILi(\d+)ELb([01])ELb[01]ELi(\d+)ELNS\d+_3AccE(\d+)E')
PARITY = 'RIFE D1 CRD FP16 : retenu après parité exacte du flot et masque'
STAGE_SHAS = {STOCK: 'fdd109d9ba83fdc18f6fc4e2a8d9dd6f324d6e0a79a7dce7679d9802921d54d9',
              CANDIDATE: '878ac760628ca9f77aafb06b6441ea6a97438bfe18c0b79d1a380cd6ddcf4af2'}
SEED_SHAS = {'warm.log': '6740b21df0d6ddf4ac8052ae242b58e4616979f380e39f0a2b64671d0778548e',
             'warm.result.json': '88ce8ad38306b5b0806e388aea413b4578f9e63f6983e8849a33c72ff3772650',
             'fixture.json': '35b8cfb9591fd08dc16ef44a2b36011d014a1f3ad0129c7e4486a6250af73452'}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.dont_write_bytecode = True
REF = load('combined_reference', REPORT / 'run-combined-11.5.py')


def require(value, explanation):
    if not value:
        raise RuntimeError(explanation)


def record(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def frozen(path, digest):
    require(path.is_file() and REF.sha(path) == digest, f'preuve modifiée : {path}')


def stage_proof(path):
    proof = path / 'stage-proof.json'
    frozen(proof, STAGE_SHAS[path])
    return json.loads(proof.read_text())


def hits(log):
    result = {}
    for role, key in HIT.findall(log):
        require(key not in result or result[key] == role, f'clé de plan réutilisée pour un autre rôle : {key}')
        result[key] = role
    return result


def require_local_gpu():
    devices = list(Path('/proc/driver/nvidia/gpus').glob('*/information'))
    require(len(devices) == 1, 'un seul GPU NVIDIA local est requis')
    info = devices[0].read_text()
    require(re.search(rf'^Model:\s+{re.escape(GPU)}\s*$', info, re.M), 'autre GPU')
    require(DRIVER in Path('/proc/driver/nvidia/version').read_text().splitlines()[0], 'autre version de pilote')
    match = re.search(r'^GPU UUID:\s+(GPU-[0-9a-f-]+)\s*$', info, re.M)
    require(match, 'UUID absent')
    return match[1]


def plan_manifest():
    """Preflight en lecture seule : provenance et compatibilité avant la moindre copie."""
    subprocess.run([sys.executable, '-B', str(REPORT / 'plan-crd-closure.py')],
                   check=True, stdout=subprocess.DEVNULL, timeout=25)
    current, stock = stage_proof(CANDIDATE), stage_proof(STOCK)
    require(all(current[k] == stock[k] for k in ('lock_sha256', 'vendor', 'models')), 'piles/poids stage différents')
    require(all(current['binaries'][n]['sha256'] == stock['binaries'][n]['sha256'] for n in
                ('kirari', 'kirari_backend_vulkan.so')), 'app/Vulkan non identiques')
    for filename, digest in SEED_SHAS.items():
        frozen(SEED / filename, digest)
    warm = json.loads((SEED / 'warm.result.json').read_text())
    fixture = json.loads((SEED / 'fixture.json').read_text())
    require(fixture['video'] == str(REF.VIDEO) and fixture['module_sha256'] ==
            stock['binaries']['kirari_backend_tensorrt.so']['sha256'], 'fixture/comparateur différents')
    require(warm['grade'] is False and warm['cache_only'] is True and
            warm['reading']['rife_model'] == REF.RIFE and warm['reading']['work_height'] == 1080 and
            warm['reading']['span_variant'] == 'FP16 native' and warm['reading']['gpu'] == GPU and
            warm['cache_before'] == warm['cache_after'], 'preuve de lecture historique incompatible')
    uuid = require_local_gpu()
    roles = hits((SEED / 'warm.log').read_text())
    require(len(roles) == 11 and roles.keys() == warm['cache_before'].keys(), 'inventaire de clés non prouvé')
    require(sum(role.startswith('rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-') for role in roles.values()) == 6
            and sum(role.startswith('temporalfix_s1_v1.1_op18_fp16-fusion1-') for role in roles.values()) == 5,
            'les 11 clés ne correspondent pas à la pile SPAN natif/TFix Light/RIFE 4.25')
    result = {}
    for key, role in sorted(roles.items()):
        plan = SEED / CACHE / key
        receipt = plan.with_name(key + '.sha256')
        require(plan.is_file() and not plan.is_symlink() and receipt.is_file() and not receipt.is_symlink(),
                f'plan/reçu non local : {key}')
        signature = receipt.read_text().split()
        digest = warm['cache_before'][key]
        require(len(signature) == 3 and signature[:2] == [digest, str(plan.stat().st_size)] and
                re.fullmatch(r'-?[0-9]+', signature[2]), f'reçu plan invalide : {key}')
        frozen(plan, digest)
        build_log = plan.with_name(key + '.build.log').read_text()
        require(f'TensorRT.trtexec [TensorRT v110500] [b63] # {STOCK / "stage/trtexec"} ' in build_log and
                f'Selected Device UUID: {uuid}' in build_log and 'Compute Capability: 8.9' in build_log and
                f'Selected Device: {GPU}' in build_log and re.search(r'\bSMs: 60\b', build_log) and
                'Precision: Strongly Typed' in build_log and (role.rsplit(' ', 1)[0] + '.onnx') in build_log and
                f'--saveEngine={SEED / CACHE}/.aji-build-' in build_log and '&&&& PASSED TensorRT.trtexec' in build_log,
                f'constructeur, GPU ou modèle non prouvés : {key}')
        result[key] = {'role': role, 'sha256': digest, 'size': plan.stat().st_size,
                       'mtime_ns': plan.stat().st_mtime_ns, 'receipt_sha256': REF.sha(receipt)}
    return {'plans': result, 'fixture': fixture, 'gpu_uuid': uuid, 'driver': DRIVER}


def verify_plans(cache, plans):
    paths = {p.name: p for p in cache.glob('*.engine')}
    require(paths.keys() == plans.keys(), 'ensemble des plans modifié')
    for key, meta in plans.items():
        p = paths[key]
        require(p.is_file() and not p.is_symlink() and p.stat().st_mtime_ns == meta['mtime_ns'] and
                p.stat().st_size == meta['size'], f'taille/stamp du plan modifiés : {key}')
        frozen(p, meta['sha256'])
        frozen(p.with_name(key + '.sha256'), meta['receipt_sha256'])


def clone_plans(out, plans):
    cache = out / CACHE
    cache.mkdir(parents=True)
    for key in plans:
        for name in (key, key + '.sha256'):
            subprocess.run(['cp', '--reflink=always', '--preserve=mode,timestamps', '--',
                            str(SEED / CACHE / name), str(cache / name)], check=True, timeout=10)
    verify_plans(cache, plans)
    require(not list(out.rglob('*.verdict')), 'verdict étranger dans le nouveau profil')
    return cache


def verdict(cache):
    paths = list(cache.glob('*.verdict'))
    require(len(paths) == 1 and paths[0].is_file() and not paths[0].is_symlink() and
            re.fullmatch(r'rife-natif-[0-9a-f]{16}\.verdict', paths[0].name), 'verdict RIFE neuf et unique absent')
    path = paths[0]
    lines = path.read_text().splitlines()
    require(lines[0] == 'kirari-rife-natif-verdict 3', 'format de verdict inattendu')
    fields = {}
    for key in ('staged', 'fused_end'):
        values = [line.removeprefix(key + ' ') for line in lines if line.startswith(key + ' ')]
        require(len(values) == 1 and values[0] in ('0', '1'), f'champ {key} non prouvé')
        fields[key] = int(values[0])
    return {'name': path.name, 'sha256': REF.sha(path), **fields}


def classify(mangled, grid):
    if match := WIDE.search(mangled or ''):
        k, down, channels, acc, reuse, packed, taps, fixed, crd = map(int, match.groups())
        if down != 1:
            return 'other_reduction'
        if k != 4 or acc != 0 or channels != 16 or not reuse or taps or fixed or grid != GRID:
            return 'unknown_d1'
        if not packed:
            return 'chw_d1'
        return 'wide_crd' if crd else 'wide_stock'
    if match := STAGED.search(mangled or ''):
        k, packed, down, acc = map(int, match.groups())
        if down != 1:
            return 'other_reduction'
        if k != 4 or acc != 0 or grid != (60, 136, 1):
            return 'unknown_d1'
        return 'narrow_stock' if packed else 'chw_d1'
    return 'unknown_d1'


def trace_evidence(path):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as con:
        anchor = con.execute("""SELECT min(n.start) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE coalesce(n.text,s.value)='upscale.produce'""").fetchone()[0]
        require(anchor is not None, 'aucune ancre de lecture upscale.produce')
        rows = con.execute("""SELECT m.value,d.value,k.gridX,k.gridY,k.gridZ,count(*)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds d ON d.id=k.demangledName
            LEFT JOIN StringIds m ON m.id=k.mangledName
            WHERE k.start>=? AND k.graphNodeId>0 AND k.correlationId IS NOT NULL
            AND (d.value LIKE '%glue_conv_kernel%' OR d.value LIKE '%glue_staged%'
                 OR m.value LIKE '%glue_conv_kernel%' OR m.value LIKE '%glue_staged%')
            GROUP BY m.value,d.value,k.gridX,k.gridY,k.gridZ""", (anchor,)).fetchall()
    counts = dict.fromkeys(('wide_stock', 'wide_crd', 'narrow_stock', 'chw_d1', 'unknown_d1', 'other_reduction'), 0)
    detail = []
    for mangled, demangled, x, y, z, count in rows:
        route = classify(mangled, (x, y, z))
        counts[route] += count
        detail.append({'route': route, 'grid': [x, y, z], 'count': count,
                       'mangled': mangled, 'demangled': demangled})
    return {'anchor_ns': anchor, 'counts': counts, 'kernels': detail}


def only_route(evidence, route):
    counts = evidence['counts']
    return counts[route] >= MIN_D1 and not any(n for name, n in counts.items()
                                               if name not in (route, 'other_reduction'))


def candidate_status(result):
    lines = result['crd_log']
    kept = any(PARITY in line for line in lines)
    fell_back = any(re.search('refus|stock conservée|inchangée', line, re.I) for line in lines)
    if only_route(result['trace'], 'wide_crd') and kept and not fell_back:
        return 'activation-prouvee'
    if only_route(result['trace'], 'wide_stock') and fell_back and not kept:
        return 'stock-conserve'
    return 'activation-non-prouvee'


def identity_stamp(path):
    entry = path.stat()
    return (str(path.resolve()), entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_ctime_ns)


def immutable_inputs():
    proof = stage_proof(CANDIDATE)
    paths = [REF.VIDEO, *(STAGE / name for category in ('binaries', 'vendor') for name in proof[category]),
             *(STAGE / 'models' / name for name in proof['models']), *sorted((STAGE / 'luts').glob('*.cube'))]
    return tuple(identity_stamp(path) for path in paths)


def guard():
    for name in ('kirari', 'trtexec', 'nvcc', 'nsys', 'ncu', 'compute-sanitiz'):
        require(subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL, timeout=5).returncode == 1,
                f'GPU ou compilation non au repos : {name}')


def apparent_size(out):
    amount = 0
    for path in out.rglob('*'):
        try:
            entry = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(entry.st_mode):
            amount += entry.st_size
    return amount


def limited(argv, log, env, seconds, *, size_guard=None, file_budget=FILE_BUDGET):
    def limits():
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_budget, file_budget))
    deadline = time.monotonic() + seconds
    with log.open('x') as stream:
        with subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT,
                              start_new_session=True, preexec_fn=limits) as child:
            try:
                while True:
                    if size_guard is None:
                        require(apparent_size(log.parent) <= ARTIFACT_BUDGET, 'budget apparent du pilote dépassé')
                    else:
                        size_guard(log.parent)
                    left = deadline - time.monotonic()
                    require(left > 0, f'délai borné dépassé, consulter {log}')
                    try:
                        rc = child.wait(min(1, left))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                raise
    require(rc == 0, f'exit {rc}, consulter {log}')


def audit_space(out):
    p = out if out.is_dir() else out.parent
    require(shutil.disk_usage(p).free >= int(2.5 * 1024**3) + ARTIFACT_BUDGET, 'réserve disque du pilote insuffisante')
    require(apparent_size(out) <= ARTIFACT_BUDGET, 'budget apparent du pilote dépassé')


def phase(out, cache, plans, combine, tag, choice, traced, *, space_guard=audit_space, runner=limited):
    guard()
    space_guard(out)
    settings = out / ('settings-' + tag)
    combine.configure(settings, 'cuda-natif', grade=False)
    with (settings / 'play.toml').open('a') as stream:
        stream.write('\n[updates]\nmode = "never"\n')
    env = {k: v for k, v in combine.player_environment(out).items() if not k.startswith(('KIRARI_', 'LD_'))}
    for variable in ('CUDA_VISIBLE_DEVICES', 'CUDA_LAUNCH_BLOCKING', 'NVTOOLSEXT_PATH'):
        env.pop(variable, None)
    env.update(LD_LIBRARY_PATH=str(STAGE), SDL_VIDEODRIVER='wayland', KIRARI_AB_RIFE_D1_CRD=choice)
    stem = out / tag
    argv = [str(STAGE / 'kirari'), 'play', str(REF.VIDEO), '--debug', '--mute', '--no-resume', '--present=wayland',
            '--window=1280x720', '--seconds=5', '--start=220', '--work-height=1080',
            f'--model={STAGE / "models/onnx" / REF.SPAN}', '--rife=7', '--motion=rife',
            f'--rife-model={STAGE / "models/rife" / REF.RIFE}', f'--data-dir={settings}',
            f'--bench-out={stem}.toml', '--span-native', '--no-scene-map', '--sdr', '--trt-cache-only']
    if traced:
        argv = ['nsys', 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none', '--cuda-graph-trace=node',
                '--duration=18', '--stop-on-exit=true', '--kill=sigterm', f'--output={stem}', *argv]
    record(stem.with_suffix('.command.json'), {'argv': argv, 'choice': choice})
    log_file = stem.with_suffix('.log')
    runner(argv, log_file, env, 60)
    guard()
    text = log_file.read_text(errors='replace')
    require('TensorRT 110500 sur ' + GPU + ' (sm 8.9)' in text and
            'plans en cache uniquement, constructeur désactivé' in text and
            'stabilisation temporelle light fusionnée' in text and 'réseau à demi-taille' in text and
            'RIFE mouvement :' in text and 'RIFE natif' in text and
            '[app] [info] backend tensorrt (' + GPU + ') depuis stage/kirari_backend_tensorrt.so' in text and
            not re.search(r'DeviceLost|lecture sans elle|RIFE à la place|Vulkan à la place|construction de aji-v3-', text,
                          re.IGNORECASE), 'recette exacte ou cache seul non prouvés')
    require(hits(text) == {k: p['role'] for k, p in plans.items()}, 'les 11 clés recalculées ne correspondent pas au seed')
    reading = tomllib.loads(stem.with_suffix('.toml').read_text())
    require(reading['engine'] == 'tensorrt' and reading['gpu'] == GPU and reading['work_height'] == 1080 and
            reading['span_variant'] == 'FP16 native' and reading['rife_model'] == REF.RIFE and
            reading['new_frames'] > 30 and reading['gpu_stage'], 'lecture réelle ou réglages non prouvés')
    verify_plans(cache, plans)
    actual_verdict = verdict(cache)
    result = {'verdict': actual_verdict, 'new_frames': reading['new_frames'],
              'crd_log': [line for line in text.splitlines() if 'RIFE D1 CRD FP16' in line],
              'fresh_native_verdict': 'RIFE natif retenu (1920×1088' in text and 'repris du verdict gardé' not in text,
              'wide_log': 'colle 32 × 4 ou à part' in text,
              'narrow_log': 'colle 16 × 4' in text}
    if traced:
        require('RIFE natif repris du verdict gardé' in text and result['wide_log'] and
                not result['narrow_log'], 'route large chaude non relue')
        database = stem.with_suffix('.sqlite')
        runner(['nsys', 'export', '--type', 'sqlite', f'--output={database}', str(stem.with_suffix('.nsys-rep'))],
               stem.with_suffix('.export.log'), env, 30)
        result['trace'] = trace_evidence(database)
    space_guard(out)
    record(stem.with_suffix('.result.json'), result)
    return result


def run(out, manifest):
    require(out.parent == UP and not out.exists() and not out.is_symlink(), 'sortie neuve privée obligatoire')
    audit_space(out)
    with LOCKS[0].open('rb') as lock1, LOCKS[1].open('rb') as lock2:
        fcntl.flock(lock1, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock2, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        subprocess.run([sys.executable, '-B', str(REPORT / 'stage-crd-exact.py'), '--closure', '--verify', str(CANDIDATE)],
                       check=True, timeout=120)
        frozen(REF.VIDEO, manifest['fixture']['sha256'])
        frozen(STAGE / 'models/onnx' / REF.SPAN, manifest['fixture']['span_sha256'])
        frozen(STAGE / 'models/rife' / REF.RIFE, manifest['fixture']['rife_sha256'])
        require(require_local_gpu() == manifest['gpu_uuid'], 'UUID changé avant lancement')
        stamp = immutable_inputs()
        combine = load('lecture_combinee', ROOT / 'build/chantier-nvidia/lecture-combinee.py')
        out.mkdir()
        record(out / 'seed-proof.json', manifest)
        try:
            cache = clone_plans(out, manifest['plans'])
            a0 = phase(out, cache, manifest['plans'], combine, 'A0', '0', False)
            route = a0['verdict']
            require(a0['fresh_native_verdict'] and not a0['crd_log'], 'verdict frais absent ou CRD présent en env=0')
            require(immutable_inputs() == stamp, 'entrées modifiées après A0')
            if route['staged'] or not route['fused_end']:
                result = {'status': 'non-eligible-stock', 'verdict': route, 'B_executed': False}
            else:
                a = phase(out, cache, manifest['plans'], combine, 'A', '0', True)
                require(a['verdict'] == route and not a['crd_log'], 'route/verdict témoin modifiés')
                require(only_route(a['trace'], 'wide_stock'), 'A large stock seul non prouvé, B interdit')
                require(immutable_inputs() == stamp, 'entrées modifiées après A')
                b = phase(out, cache, manifest['plans'], combine, 'B', '425', True)
                require(b['verdict'] == route, 'verdict modifié entre A et B')
                require(immutable_inputs() == stamp, 'entrées modifiées après B')
                result = {'status': candidate_status(b), 'verdict': route, 'B_executed': True, 'A': a, 'B': b}
            frozen(CANDIDATE / 'stage-proof.json', STAGE_SHAS[CANDIDATE])
            verify_plans(SEED / CACHE, manifest['plans'])
            record(out / 'result.json', result)
            print(result['status'], flush=True)
        except Exception as error:
            record(out / 'refusal.json', {'status': 'inconcluant', 'reason': str(error)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--validate-only', action='store_true')
    modes.add_argument('--local-authorized', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.local_authorized != (args.out is not None):
        parser.error('--out est obligatoire seulement avec --local-authorized')
    manifest = plan_manifest()
    if args.validate_only:
        print(f"CPU : {len(manifest['plans'])} clés/signatures compatibles, aucune copie ni exécution GPU.")
    else:
        run(args.out.resolve(), manifest)


if __name__ == '__main__':
    main()
