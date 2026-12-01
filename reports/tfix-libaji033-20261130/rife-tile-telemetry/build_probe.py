"""Construit la sonde RIFE RC11 en réemployant les objets Release attestés, sans CUDA actif."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from make_patch import BACKEND, HEADER, make_patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
BASE, OLD, BUILD = (UP / name for name in ('rc115-stack-only-candidate', 'src', 'build'))
RC11 = 'fb6b1b58d4d3054904bbaff3ec60e23b322b2168'
STOCK = UP / 'cert-exact-stage/stage'
MODULE = BACKEND / 'kirari_backend_tensorrt.so'
ARCHIVE = BACKEND / 'libkirari_backend_tensorrt_kernels.a'
GMFSS = BACKEND / 'tensorrt_gmfss_fused.cpp'
NET = BACKEND / 'rife_native_net.cu'
FUSED = BACKEND / 'tensorrt_rife_fused.cpp'
TRIAL = BACKEND / 'gmfss_trial.cpp'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def capture(*args, **kwargs):
    return subprocess.check_output(args, cwd=kwargs.pop('cwd', BUILD), timeout=30, **kwargs)


def run(out, name, args, **kwargs):
    args = list(map(str, args))
    with (out / f'{name}.log').open('x') as log:
        print(shlex.join(args), file=log, flush=True)
        subprocess.run(args, cwd=kwargs.pop('cwd', BUILD), stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=100, **kwargs)


def source_audit():
    require(capture('git', 'rev-parse', 'HEAD', cwd=BASE, text=True).strip() == RC11, 'commit RC11 différent')
    require(not capture('git', 'status', '--porcelain', '--untracked-files=all', '--', 'src', cwd=BASE),
            'sources RC11 modifiées')
    files = {path.relative_to(BASE) for path in (BASE / 'src').rglob('*') if path.is_file()}
    require(files == {path.relative_to(OLD) for path in (OLD / 'src').rglob('*') if path.is_file()},
            'ensemble source RC11 différent du build')
    require({rel for rel in files if sha(BASE / rel) != sha(OLD / rel)} == {GMFSS},
            'divergence source autre que l’ancienne intégration GMFSS')


def source_keys(overlay):
    backend = BASE / BACKEND

    def sources(patterns):
        return set().union(*(set(backend.glob(pattern)) for pattern in patterns))

    def digest(paths, prefix=''):
        text = prefix + ''.join(sha(overlay / p.relative_to(BASE) if (overlay / p.relative_to(BASE)).exists() else p)
                                for p in sorted(paths))
        return hashlib.sha256(text.encode()).hexdigest()

    cache = dict(re.findall(r'^([A-Za-z0-9_]+):[A-Z]+=(.*)$', (BUILD / 'CMakeCache.txt').read_text(), re.M))
    languages = ('CXX', 'CUDA')
    versions = [re.search(rf'set\(CMAKE_{lang}_COMPILER_VERSION "([^"]+)"\)',
                          next((BUILD / 'CMakeFiles').glob(f'*/CMake{lang}Compiler.cmake')).read_text())[1]
                for lang in languages]
    flags = [cache[f'CMAKE_{lang}_FLAGS{suffix}'] for suffix in ('', '_DEBUG', '_RELEASE', '_RELWITHDEBINFO',
                                                                 '_MINSIZEREL') for lang in languages]
    prefix = '|'.join([*versions, cache['CMAKE_CUDA_ARCHITECTURES'], sha(backend / 'CMakeLists.txt'), *flags])
    rife = sources(('rife_*', 'warp_lib*')) | {backend / HEADER}
    for name in ('rife_tile_shortlist.h', 'rife_tile_shortlist_data.h'):
        path = BACKEND / name
        if (overlay / path).is_file():
            rife.add(BASE / path)
    gmfss = sources(('gmfss_*', 'gmflow_*', 'native_mix*', 'native_sums*', 'rife_native*', 'conv_stream*',
                     'tensorrt_gmfss_*')) | set((BASE / 'src/prepare').glob('gmfss_*'))
    return {'RIFE': digest(rife)[:16], 'GMFSS': digest(gmfss, prefix)}


def commands():
    rows = json.loads((BUILD / 'compile_commands.json').read_text())
    return {Path(row['file']).relative_to(OLD): shlex.split(row['command']) for row in rows
            if Path(row['file']).is_relative_to(OLD)}


def compile_object(out, cmd, source, overlay=None, fingerprint=None):
    obj = out / (source.name + '.o')
    args = [value.replace(str(OLD), str(BASE)) for value in cmd]
    original = args[args.index('-o') + 1]
    args[args.index('-o') + 1] = str(obj)
    args[args.index('-c') + 1] = str(source)
    for key, path in (('-MT', obj), ('-MF', obj.with_suffix('.d'))):
        if key in args:
            args[args.index(key) + 1] = str(path)
    if overlay:
        args.insert(1, '-I' + str(overlay / 'src'))
    if fingerprint:
        key, value = fingerprint
        flag, = [a for a in args if a.startswith(f'-DKIRARI_{key}_NATIVE_SOURCES=')]
        require(value not in flag, f'empreinte {key} inchangée')
        args[args.index(flag)] = f'-DKIRARI_{key}_NATIVE_SOURCES="{value}"'
    require('-O3' in args and '-DNDEBUG' in args, 'compilation hors Release')
    args.append('-Werror=all-warnings' if source.suffix == '.cu' else '-Werror')
    run(out, obj.name + '.compile', args)
    return original, obj


def main(out, *, shortlist=False):
    source_audit()
    if shortlist:
        from generate_shortlist import generate

        data, selection = generate()
    else:
        data, selection = None, None
    patch = make_patch(BASE, data)
    out.mkdir()
    overlay = out / 'overlay'
    (overlay / BACKEND).mkdir(parents=True)
    for rel in (NET, FUSED):
        (overlay / rel).write_bytes((BASE / rel).read_bytes())
    patch_file = out / 'probe.patch'
    patch_file.write_text(patch)
    run(out, 'patch', ['patch', '--batch', '--fuzz=0', '-p1', '-i', patch_file], cwd=overlay)
    keys = source_keys(overlay)
    cmds = commands()
    net_orig, net = compile_object(out, cmds[NET], overlay / NET, overlay)
    fused_orig, fused = compile_object(out, cmds[FUSED], overlay / FUSED, overlay, ('RIFE', keys['RIFE']))
    trial_orig, trial = compile_object(out, cmds[TRIAL], BASE / TRIAL, fingerprint=('GMFSS', keys['GMFSS']))
    gmfss_orig, gmfss = compile_object(out, cmds[GMFSS], BASE / GMFSS)

    cuobjdump = '/opt/cuda/bin/cuobjdump'
    stock_device = capture(cuobjdump, '--dump-sass', BUILD / net_orig, text=True)
    probe_device = capture(cuobjdump, '--dump-sass', net, text=True)
    require('Function :' not in stock_device + probe_device and 'arch = sm_89' in stock_device
            and 'arch = sm_89' in probe_device, 'nouveau noyau émis par la TU hôte')
    run(out, 'stock.resource', [cuobjdump, '--dump-resource-usage', BUILD / net_orig])
    run(out, 'probe.resource', [cuobjdump, '--dump-resource-usage', net])

    stock_archive = BUILD / ARCHIVE
    require(sha(stock_archive) == 'bda4963fda65783399aee3ad4194920439874358ee741420dc5fb3978d32b16a',
            'archive témoin différente')
    members = capture('ar', 't', stock_archive, text=True).splitlines()
    require(len(members) == len(set(members)) == 38 and net.name in members, 'membres inattendus')
    objects = []
    for name in members:
        original = (BUILD / net_orig).with_name(name)
        require(hashlib.sha256(capture('ar', 'p', stock_archive, name)).hexdigest() == sha(original),
                f'objet de base divergent : {name}')
        objects.append(net if name == net.name else original)
    thin = out / ARCHIVE.name
    run(out, 'archive', ['ar', 'qcsT', thin, *objects])
    require(capture('ar', 't', thin, text=True).splitlines() == list(map(str, objects)), 'archive mince invalide')

    line = capture('ninja', '-t', 'commands', '-s', str(MODULE), text=True).strip()
    args = shlex.split(line)
    require(args[:2] == [':', '&&'] and args[-2:] == ['&&', ':'] and '\n' not in line, 'commande lien inattendue')
    stage = out / 'stage'
    stage.mkdir()
    module = stage / MODULE.name
    sub = {str(MODULE): module, str(ARCHIVE): thin, fused_orig: fused, trial_orig: trial, gmfss_orig: gmfss}
    require(all(args.count(name) == 1 for name in sub), 'remplacement ELF ambigu')
    args = [sub.get(arg, arg) for arg in args[2:-2] if not arg.startswith('-Wl,--dependency-file=')]
    run(out, 'link', args)
    proof = json.loads((STOCK.parent / 'stage-proof.json').read_text())
    for name, metadata in proof['binaries'].items():
        require(sha(STOCK / name) == metadata['sha256'], f'binaire témoin divergent : {name}')
    exports = lambda path: capture('nm', '-D', '--defined-only', '-P', path, text=True)
    interface = lambda path: [line.split()[:2] for line in exports(path).splitlines()]
    require(interface(module) == interface(STOCK / MODULE.name) and sha(module) != sha(STOCK / MODULE.name),
            'interface ELF modifiée ou sonde absente')
    for item in STOCK.iterdir():
        if item.name == 'kirari':
            os.link(item, stage / item.name)
        elif item.name != MODULE.name:
            (stage / item.name).symlink_to(item)
    env = {**os.environ, 'LD_LIBRARY_PATH': str(stage)}
    env.pop('LD_PRELOAD', None)
    run(out, 'loader', ['ldd', '-r', module], env=env)
    require(not re.search(r'not found|undefined symbol', (out / 'loader.log').read_text()), 'module incomplet')
    run(out, 'version', [stage / 'kirari', '--version'], env=env)
    receipt = {'commit': RC11, 'gpu': False, 'fingerprints': keys, 'sha256': {
        str(path.relative_to(out)): sha(path) for path in (module, net, fused, gmfss, trial, patch_file)}}
    if selection is not None:
        table = overlay / BACKEND / 'rife_tile_shortlist_data.h'
        require(sha(table) == selection['header_sha256'], 'table générée différente de la surcouche')
        receipt['shortlist'] = selection
        receipt['sha256'][str(table.relative_to(out))] = sha(table)
        helper = table.with_name('rife_tile_shortlist.h')
        receipt['sha256'][str(helper.relative_to(out))] = sha(helper)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--shortlist', action='store_true', help='compile aussi la présélection privée')
    args = parser.parse_args()
    main(args.out.resolve(), shortlist=args.shortlist)
