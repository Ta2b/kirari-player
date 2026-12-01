#!/usr/bin/env python3
"""Inventaire RC11 en lecture seule; ne lance ni compilation, ni GPU."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess


JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[3]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
BUILD = UP / 'build'
BASE = UP / 'rc115-stack-only-candidate'
OLD = UP / 'src'
STAGE = UP / 'cert-exact-stage/stage'
STOCK_DIVERGENCE = 'src/gpu/cuda/backend/tensorrt_gmfss_fused.cpp'
PREPARE = 'src/prepare/libkirari_prepare.a'
PREPARE_TESTS = 'tests/unit/prepare/kirari_prepare_tests'
PREPARE_HELPER = 'tests/unit/prepare/kirari_prepare_helper'
PRODUCTION = ('src/app/kirari', 'src/gpu/cuda/backend/kirari_backend_tensorrt.so',
              'src/gpu/vulkan/backend/kirari_backend_vulkan.so',
              'src/gpu/vulkan/backend/kirari_onnx_info')
DEFAULT = ('src/prepare/builder.cpp', 'src/prepare/cache.cpp', 'src/prepare/cache.h')
P = '/dev/shm/KIRARI_PRIVATE'


def sha(file):
    with Path(file).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ninja(*args):
    return subprocess.check_output(['ninja', '-C', str(BUILD), '-t', *args], text=True)


def checked(ok, why):
    if not ok:
        raise RuntimeError(why)


def source_audit():
    result = {}
    for scope in ('src', 'tests', 'cmake', 'data'):
        a = {p.relative_to(BASE) for p in (BASE / scope).rglob('*') if p.is_file()}
        b = {p.relative_to(OLD) for p in (OLD / scope).rglob('*') if p.is_file()}
        changed = sorted(str(p) for p in a & b if sha(BASE / p) != sha(OLD / p))
        checked(a == b, f'{scope}: ensemble de sources différent')
        checked(changed == ([STOCK_DIVERGENCE] if scope == 'src' else []), f'{scope}: divergence nouvelle {changed}')
        result[scope] = {'files': len(a), 'differences': changed}
    proof = json.loads((STAGE.parent / 'stage-proof.json').read_text())
    binaries = {}
    for name, row in proof['binaries'].items():
        build_hash = sha(row['source']); stage_hash = sha(STAGE / name)
        checked(build_hash == stage_hash == row['sha256'], f'stage/objet lié divergent: {name}')
        binaries[name] = {'sha256': stage_hash, 'bytes': (STAGE / name).stat().st_size}
    return {'scopes': result, 'stage_binaries': binaries, 'stage_proof_sha256': sha(STAGE.parent / 'stage-proof.json'),
            'boundary_header_sha256': sha(BASE / 'src/gpu/backend.h')}


def compile_index():
    rows = json.loads((BUILD / 'compile_commands.json').read_text())
    index = {}
    for row in rows:
        args = shlex.split(row['command']); obj = args[args.index('-o') + 1]
        index[obj] = (row, args)
    return index


def dep_index():
    deps = defaultdict(set); current = ''; state = {}; raw = ninja('deps')
    for line in raw.splitlines():
        if line and not line[0].isspace():
            current = line.split(': #deps', 1)[0].rstrip(':')
            m = re.fullmatch(r'(.+): #deps \d+, deps mtime \d+ \(([^)]+)\)', line)
            if m:
                state[m[1]] = m[2]
        elif current and line.strip().startswith(str(OLD) + '/'):
            deps[current].add(str(Path(line.strip()).relative_to(OLD)))
    return deps, state, hashlib.sha256(raw.encode()).hexdigest()


def link_consumers():
    links = {}; archives = {}; current = ''
    for line in (BUILD / 'build.ninja').read_text().splitlines():
        if line.startswith('build '):
            current = line.split(':', 1)[0].removeprefix('build ').split()[0]
            if 'STATIC_LIBRARY_LINKER' in line:
                for obj in re.findall(r'[^\s]+\.dir/[^\s]+\.o(?=\s|$)', line):
                    checked(obj not in archives, f'objet archive en double: {obj}')
                    archives[obj] = current
        elif line.startswith('  LINK_LIBRARIES =') and PREPARE in line:
            links[current] = line
    checked(set(PRODUCTION).issubset(links), 'consommateurs produits inattendus')
    return links, archives


def private_obj(obj):
    return f'{P}/objects/{obj}'


def private_out(name):
    return f'{P}/linked/{name}'


def compile_args(row, args, obj):
    args = [a.replace(str(OLD), P + '/source') for a in args]
    args[args.index('-o') + 1] = private_obj(obj)
    # Les tests ne doivent pas exécuter le helper stock : cette macro est inline dans support.h.
    args = [re.sub(r'^-DKIRARI_PREPARE_HELPER=.*$', f'-DKIRARI_PREPARE_HELPER="{private_out(PREPARE_HELPER)}"', a)
            for a in args]
    checked('-O3' in args and '-DNDEBUG' in args, 'pas Release')
    checked('-std=c++23' in args and not row['file'].endswith('.cu'), 'nouvelle TU CUDA ou dialecte inattendu')
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('changed', nargs='*', default=DEFAULT, help='fichiers relatifs au RC11 (liste exacte du patch)')
    ap.add_argument('--all-consumers', action='store_true', help='inclure les cinq autres tests/outils non nécessaires au banc prepare')
    ap.add_argument('--output', type=Path, help='écrit exclusivement le reçu JSON du plan')
    ns = ap.parse_args()
    changed = set(ns.changed)
    checked(all(not Path(p).is_absolute() and '..' not in Path(p).parts and p.startswith(('src/prepare/', 'tests/unit/prepare/'))
                and Path(p).suffix in {'.h', '.hpp', '.cpp'} for p in changed), 'scope CMake/ABI nouveau : audit manuel')
    checked(all((BASE / p).exists() or Path(p).suffix in {'.h', '.hpp'} for p in changed), 'nouvelle TU .cpp : ajout CMake et règle Ninja à auditer manuellement')
    audit = source_audit(); rows = compile_index(); deps, state, dep_hash = dep_index(); links, archives = link_consumers()
    checked(all(state.get(obj) == 'VALID' for obj in rows), 'depfiles Ninja incomplets/stales : ne pas déduire le graphe')
    affected = defaultdict(set)
    for obj, (row, args) in rows.items():
        file = Path(row['file'])
        rel = str(file.relative_to(OLD)) if file.is_relative_to(OLD) else ''
        affected[obj].update(deps.get(obj, set()) & changed)
        if rel in changed | {STOCK_DIVERGENCE}:
            affected[obj].add(rel)
        if 'tests/unit/prepare/support.h' in deps.get(obj, set()):
            affected[obj].add('helper privé (macro KIRARI_PREPARE_HELPER)')
    affected = {obj: why for obj, why in affected.items() if why}
    # Tous les consommateurs du header sont conservés dans le plan, y compris tests hors scope de lancement.
    checked(all(p in rows for p in affected), 'objet sans commande')
    groups = defaultdict(list); compilation = []
    for obj, why in sorted(affected.items()):
        row, args = rows[obj]
        checked((BUILD / obj).is_file(), f'objet stock absent: {obj}')
        group = obj.split('.dir/', 1)[0]
        groups[group].append(obj)
        compilation.append({'object': obj, 'stock_sha256': sha(BUILD / obj), 'stock_bytes': (BUILD / obj).stat().st_size,
                            'source': str(Path(row['file']).relative_to(OLD)), 'causes': sorted(why),
                            'args': compile_args(row, args, obj)})
    changed_archives = defaultdict(list)
    for obj in affected:
        if obj in archives:
            changed_archives[archives[obj]].append(obj)
    archive_plan = []
    replacements = {}
    for path, objs in sorted(changed_archives.items()):
        members = subprocess.check_output(['ar', 't', str(BUILD / path)], text=True).splitlines()
        names = [Path(o).name for o in objs]
        checked(len(members) == len(set(members)) and all(n in members for n in names), f'archive collision/membre absent: {path}')
        dest = f'{P}/archives/{path}'
        replacements[path] = dest
        # Le basename de chaque objet privé est exactement celui du membre stock remplacé.
        archive_plan.append({'stock': path, 'stock_sha256': sha(BUILD / path), 'stock_bytes': (BUILD / path).stat().st_size,
                             'members': names, 'copy_to': dest, 'update': ['ar','rcs',dest,*map(private_obj, sorted(objs))]})
    for obj in affected:
        if obj not in archives:
            replacements[obj] = private_obj(obj)
    selected = set(links) if ns.all_consumers else set(PRODUCTION) | {PREPARE_TESTS, PREPARE_HELPER}
    link_plan = []
    for name in sorted(selected):
        command = shlex.split(ninja('commands', name).splitlines()[-1])
        checked(command[:2] == [':','&&'] and command[-2:] == ['&&',':'], f'commande lien inhabituelle: {name}')
        args = command[2:-2]; checked(args[args.index('-o')+1] == name, f'sortie inattendue: {name}')
        args[args.index('-o')+1] = private_out(name)
        args = [replacements.get(a,a) for a in args if not a.startswith('-Wl,--dependency-file=')]
        checked(PREPARE not in args, f'prepare stock resté dans lien {name}')
        link_plan.append({'target': name, 'stock_sha256': sha(BUILD / name), 'stock_bytes': (BUILD / name).stat().st_size,
                          'args': args, 'output': private_out(name)})
    totals = {'objects': sum(r['stock_bytes'] for r in compilation), 'archives': sum(r['stock_bytes'] for r in archive_plan),
              'links': sum(r['stock_bytes'] for r in link_plan)}
    totals['total_proxy_bytes'] = sum(totals.values())
    record = {'dry_run': True, 'gpu': False, 'changed': sorted(changed), 'cwd': str(BUILD), 'source': str(BASE),
              'mirror': f'{P}/source', 'stock_stage': str(STAGE), 'source_audit': audit,
              'compile_commands_sha256': sha(BUILD / 'compile_commands.json'), 'ninja_sha256': sha(BUILD / 'build.ninja'),
              'ninja_deps_sha256': dep_hash, 'compile_commands_with_valid_deps': len(rows),
              'groups': dict(groups), 'compile': compilation, 'archives': archive_plan, 'links': link_plan,
              'all_prepare_link_consumers': sorted(links), 'totals': totals}
    if ns.output:
        ns.output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'changed': record['changed'], 'groups': {k:len(v) for k,v in groups.items()},
                      'archives': [a['stock'] for a in archive_plan], 'links': sorted(selected), 'totals': totals}, indent=2))


if __name__ == '__main__':
    main()
