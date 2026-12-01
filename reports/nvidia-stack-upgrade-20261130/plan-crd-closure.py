"""Plan par défaut, relink expérimental sur demande ; ni test matériel ni staging."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import stat
import subprocess


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
UPGRADE = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
STOCK = UPGRADE / 'build'
SOURCE = UPGRADE / 'src'
CRD = UPGRADE / 'crd-src'
TARGETED = UPGRADE / 'crd-targeted-build'
PROOF = UPGRADE / 'crd-stock-thin-link-proof'
CPU_TEST = UPGRADE / 'crd-targeted-tests'
OUT = UPGRADE / 'crd-closure-build'
BACKEND = 'src/gpu/cuda/backend'
ARCHIVE = f'{BACKEND}/libkirari_backend_tensorrt_kernels.a'
MODULE = f'{BACKEND}/kirari_backend_tensorrt.so'
GMFSS_OBJ = f'{BACKEND}/CMakeFiles/kirari_backend_tensorrt.dir/gmfss_trial.cpp.o'
HEADERS = {SOURCE / BACKEND / f'rife_{stem}.h' for stem in
           ('fused_engine', 'native_layer', 'native_net', 'native_plan')}
PINNED_MODULE = 'bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4'
MIB = 1024 ** 2
BUDGET = 100 * MIB


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def command(*args, cwd=STOCK):
    return subprocess.check_output(args, cwd=cwd, text=True)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def size():
    amount = 0
    for root in (TARGETED, PROOF, CPU_TEST, OUT):
        for path in root.rglob('*'):
            try:
                entry = path.stat(follow_symlinks=False)
            except FileNotFoundError:  # Les temporaires nvcc sont supprimés pendant l'observation.
                continue
            if stat.S_ISREG(entry.st_mode):
                amount += entry.st_size
    return amount


def verify_manifest(path):
    subprocess.run(['sha256sum', '-c', '--status', str(path)], check=True)


def checked_run(args, log):
    left = BUDGET - size()
    require(left > 0, 'budget disque apparent de 100 Mio atteint')

    def limit_file():
        resource.setrlimit(resource.RLIMIT_FSIZE, (left, left))

    with log.open('x') as stream:
        print(shlex.join(args), file=stream, flush=True)
        with subprocess.Popen(args, cwd=STOCK, env={**os.environ, 'TMPDIR': str(OUT / 'tmp'),
                                                  'KIRARI_AB_RIFE_D1_CRD': '0'},
                              stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                              preexec_fn=limit_file) as child:
            try:
                while True:
                    require(size() < BUDGET, 'budget disque apparent de 100 Mio atteint')
                    try:
                        rc = child.wait(timeout=.2)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                raise
    require(rc == 0, f'échec {rc} ; consulter {log}')
    require(size() < BUDGET, 'budget disque apparent de 100 Mio atteint')


def fingerprints(cache, source):
    directory = source / BACKEND
    versions = []
    for lang in ('CXX', 'CUDA'):
        [file] = (STOCK / 'CMakeFiles').glob(f'*/CMake{lang}Compiler.cmake')
        versions.append(re.search(rf'set\(CMAKE_{lang}_COMPILER_VERSION "([^"]+)"\)', file.read_text())[1])
    rife = sorted(set(directory.glob('rife_*')) | set(directory.glob('warp_lib*')))
    names = ('gmfss_*', 'gmflow_*', 'native_mix*', 'native_sums*', 'rife_native*', 'conv_stream*', 'tensorrt_gmfss_*')
    gmfss = set().union(*(set(directory.glob(name)) for name in names),
                        set((source / 'src/prepare').glob('gmfss_*')))
    flags = [cache[f'CMAKE_{lang}_FLAGS{suffix}'] for suffix in ('', '_DEBUG', '_RELEASE', '_RELWITHDEBINFO',
                                                                 '_MINSIZEREL') for lang in ('CXX', 'CUDA')]
    seed = '|'.join([*versions, cache['CMAKE_CUDA_ARCHITECTURES'], sha(directory / 'CMakeLists.txt'), *flags])
    def digest(paths, prefix=''):
        return hashlib.sha256((prefix + ''.join(sha(path) for path in sorted(paths))).encode()).hexdigest()
    return digest(rife)[:16], digest(gmfss, seed)


def deps(ninja):
    result = {}
    for line in command(ninja, '-t', 'deps').splitlines():
        if line.startswith('    '):
            result[obj][1].append(Path(line.strip()))
        elif line:
            obj = line.split(': #deps ', 1)[0]
            result[obj] = (line.endswith('(VALID)'), [])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Compiler et relier la fermeture, avec créneau CPU autorisé.')
    run = parser.parse_args().run
    command('bash', str(REPORT / 'config-build-crd.sh'), '--plan')
    patch_file = ROOT / 'reports/rife-d1-crd-fp16-20261129/promotion/rife-d1-crd16-after-route-combined.patch'
    changed = {Path(p) for p in re.findall(r'^diff --git a/[^ ]+ b/([^\n]+)$', patch_file.read_text(), re.M)}
    expected_diff = {f'Files {SOURCE / p} and {CRD / p} differ' if (SOURCE / p).is_file()
                     else f'Only in {(CRD / p).parent}: {p.name}' for p in changed}
    diff = subprocess.run(['diff', '-qr', str(SOURCE), str(CRD)], env={**os.environ, 'LC_ALL': 'C'},
                          text=True, capture_output=True)
    require(diff.returncode == 1 and not diff.stderr and set(diff.stdout.splitlines()) == expected_diff,
            'inventaire des changements hors patch')
    require((PROOF / 'result.log').is_file(), 'absence de preuve de lien stock bit-identique')
    verify_manifest(PROOF / 'frozen.sha256')
    verify_manifest(TARGETED / 'objects.sha256')
    require(sha(STOCK / MODULE) == PINNED_MODULE, 'module stock différent')
    cache = dict(re.findall(r'^([A-Za-z0-9_]+):[A-Z]+=(.*)$', (STOCK / 'CMakeCache.txt').read_text(), re.M))
    ninja = cache['CMAKE_MAKE_PROGRAM']
    require(cache['CMAKE_BUILD_TYPE'] == 'Release' and cache['CMAKE_CUDA_ARCHITECTURES'] == '89-real', 'pas Release/SM89')
    base, crd = (fingerprints(cache, source) for source in (SOURCE, CRD))
    require(base[0] == 'bab2b88710f654e7' and crd[0] == 'd1c25c92430faf67', 'empreinte RIFE inexacte')

    def ninja_command(target):
        raw = command(ninja, '-t', 'commands', '-s', target).strip()
        require('\n' not in raw, f'commande multiple inattendue : {target}')
        return shlex.split(raw)

    dep = deps(ninja)
    asm = ninja_command(ARCHIVE)
    i = asm.index('/usr/bin/ar')
    j = asm.index('/usr/bin/ranlib')
    require(asm[i + 1:i + 3] == ['qc', ARCHIVE] and asm[j - 1] == '&&', 'syntaxe ar Ninja différente')
    members = asm[i + 3:j - 1]
    ld = ninja_command(MODULE)
    require(ld[:3] == [':', '&&', '/usr/bin/c++'] and ld[-2:] == ['&&', ':'], 'syntaxe lien Ninja différente')
    ld = ld[2:-2]
    require('-Wl,--no-undefined' in ld and ARCHIVE in ld and ld[ld.index('-o') + 1] == MODULE, 'lien inattendu')
    module_objects = {arg for arg in ld if arg.endswith('.o')}
    objects = sorted(set(members) | module_objects)
    require(len(members) == 38 and all(dep.get(p, (False,))[0] for p in objects), 'dépendances Ninja non valides')
    require(all(set(p for p in dep[obj][1] if p.is_relative_to(SOURCE)) for obj in objects), 'objet sans source prouvée')
    selected = sorted({p for p in objects if HEADERS.intersection(dep[p][1])} | {GMFSS_OBJ})
    require(len(selected) == 34 and sum(p.endswith('.cu.o') for p in selected) == 17, 'fermeture différente de 34/17')
    affected_other = set(command(ninja, '-t', 'inputs', '-E', 'src/gpu/vulkan/backend/kirari_backend_vulkan.so').splitlines())
    require(not any(HEADERS.intersection(dep[p][1]) for p in affected_other.intersection(dep) if p.endswith('.o')),
            'objet Vulkan à reconstruire')
    require(ninja_command(GMFSS_OBJ).count(f'-DKIRARI_GMFSS_NATIVE_SOURCES="{base[1]}"') == 1,
            'empreinte GMFSS calculée différente du Ninja stock')
    for obj in objects:
        mtime = (STOCK / obj).stat().st_mtime_ns
        require(all(p.stat().st_mtime_ns <= mtime for p in dep[obj][1] if p.is_relative_to(SOURCE)),
                f'dépendance de source périmée dans le stock : {obj}')

    reuse = {}
    for obj in selected:
        name = Path(obj).name
        if name in ('rife_native_glue.cu.o', 'rife_native_net.cu.o'):
            reuse[obj] = TARGETED / f'crd-{name}'
    require(all(p.is_file() for p in reuse.values()), 'unités CRD ciblées manquantes')
    pending = [obj for obj in selected if obj not in reuse]
    commands = {}
    for obj in pending:
        path = OUT / 'objects' / Path(obj).name
        args = ninja_command(obj)
        require(args[0] in ('/usr/bin/c++', '/opt/cuda/bin/nvcc') and '-O3' in args and '-DNDEBUG' in args,
                f'compilation non conforme : {obj}')
        require(args[args.index('-o') + 1] == obj and args[args.index('-MT') + 1] == obj
                and args[args.index('-MF') + 1] == obj + '.d', f'sorties non conformes : {obj}')
        if obj.endswith('.cu.o'):
            require('--generate-code=arch=compute_89,code=[sm_89]' in args
                    and '--ptxas-options=--verbose,--warn-on-spills' in args
                    and '-Werror=all-warnings' in args, f'options CUDA différentes : {obj}')
        for name, before, after in zip(('RIFE', 'GMFSS'), base, crd):
            flag = f'-DKIRARI_{name}_NATIVE_SOURCES="{before}"'
            if ((obj == GMFSS_OBJ and name == 'GMFSS')
                    or (obj.endswith('/tensorrt_rife_fused.cpp.o') and name == 'RIFE')):
                require(args.count(flag) == 1, f'empreinte absente : {obj}')
            if flag in args:
                args[args.index(flag)] = f'-DKIRARI_{name}_NATIVE_SOURCES="{after}"'
        args = [a.replace(str(SOURCE), str(CRD)) for a in args]
        args = [a.replace(str(STOCK), str(OUT)) if a.startswith('-ffile-prefix-map=') else a for a in args]
        for key, output in (('-o', path), ('-MT', path), ('-MF', path.with_suffix('.o.d'))):
            args[args.index(key) + 1] = str(output)
        commands[obj] = (path, args)
    pending_bytes = sum((STOCK / p).stat().st_size for p in pending)
    pending_ms = {parts[3]: int(parts[1]) - int(parts[0])
                  for row in (STOCK / '.ninja_log').read_text().splitlines() if not row.startswith('#')
                  if len(parts := row.split('\t')) == 5}
    print(f'Fermeture : {len(selected)} objets ; à reconstruire : {len(pending)}, '
          f'{pending_bytes / MIB:.2f} Mio stock, {sum(pending_ms[p] for p in pending) / 1000:.2f} s cumulés stock.')
    projected = size() + pending_bytes + (STOCK / MODULE).stat().st_size
    print(f'Budget permanent estimé {projected / MIB:.2f} Mio ; cap transitoire {BUDGET / MIB:.0f} Mio, sans stage.')
    print('Candidat : RIFE', crd[0], 'GMFSS', crd[1])
    for obj in selected:
        print(('déjà compilé' if obj in reuse else 'recompiler'), obj)
    if not run:
        return

    space = os.statvfs(UPGRADE)
    require(projected + 2 * MIB < BUDGET and space.f_bavail * space.f_frsize >= BUDGET and not OUT.exists(),
            'budget initial ou dossier privé non conforme')
    OUT.mkdir()
    (OUT / 'objects').mkdir()
    (OUT / 'tmp').mkdir()
    link_inputs = {STOCK / token for token in ld if token.endswith(('.a', '.o', '.so')) and (STOCK / token).is_file()}
    frozen_link = {p: sha(p) for p in sorted(link_inputs | {STOCK / p for p in members})}
    replaced = dict(reuse)
    for obj in pending:
        path, args = commands[obj]
        checked_run(args, path.with_suffix('.log'))
        require(path.is_file(), f'objet absent : {path}')
        replaced[obj] = path
    require(not any((OUT / 'tmp').iterdir()), 'temporaires résiduels avant le lien')
    thin = OUT / Path(ARCHIVE).name
    checked_run(['/usr/bin/ar', 'qcsT', str(thin), *(str(replaced.get(p, STOCK / p)) for p in members)],
                OUT / 'archive.log')
    ordered = command('/usr/bin/ar', 't', str(thin)).splitlines()
    require(ordered == [str(replaced.get(p, STOCK / p)) for p in members], 'ordre/identité des membres changé')
    binary = OUT / Path(MODULE).name
    ld[ld.index('-o') + 1] = str(binary)
    ld = [f'-Wl,--dependency-file={OUT}/link.d' if a.startswith('-Wl,--dependency-file=') else
          str(thin) if a == ARCHIVE else str(replaced.get(a, a)) for a in ld]
    require(size() + (STOCK / MODULE).stat().st_size + 2 * MIB < BUDGET, 'marge pour le module trop faible')
    checked_run(ld, OUT / 'link.log')
    require(sha(binary) != PINNED_MODULE, 'le relink n’a pas produit un nouveau module')
    def interface(path):
        dynamic = re.findall(r'\((?:NEEDED|RPATH|RUNPATH|SONAME)\).*', command('readelf', '-d', str(path)))
        symbols = [line.split()[:2] for line in command('nm', '-D', '--defined-only', '-P', str(path)).splitlines()]
        return dynamic, symbols
    require(interface(binary) == interface(STOCK / MODULE), 'export public ou dépendances ELF différents du stock')
    with (OUT / 'interface.log').open('x') as output:
        for entry in interface(binary):
            print(*entry, sep='\n', file=output)
    require('d1_crd16_one' in command('nm', '--defined-only', str(binary)), 'spécialisation de colle CRD absente du lien')
    verify_manifest(PROOF / 'frozen.sha256')
    verify_manifest(TARGETED / 'objects.sha256')
    require(all(sha(p) == digest for p, digest in frozen_link.items()), 'entrée stock modifiée durant le lien')
    with (OUT / 'frozen-link.sha256').open('x') as output:
        for path, digest in frozen_link.items():
            print(digest, path, file=output)
    with (OUT / 'closure.sha256').open('x') as output:
        for path in (binary, thin, *(replaced[p] for p in selected)):
            print(sha(path), path, file=output)
    print(f'Module privé, non qualifié : {binary}, {sha(binary)}, budget actuel {size() / MIB:.2f} Mio.')


if __name__ == '__main__':
    main()
