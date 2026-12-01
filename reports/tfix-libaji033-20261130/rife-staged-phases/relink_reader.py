"""Relie le candidat D1 étroit sur le témoin A0 authentifié, sans exécuter le lecteur."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess
import tempfile


def run(out):
    helper = Path(__file__).resolve().parents[2] / 'nvidia-stack-upgrade-20261130/plan-crd-closure.py'
    spec = importlib.util.spec_from_file_location('crd_closure', helper)
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    build = c.OUT
    stage = c.UPGRADE / 'crd-closure-exact-stage/stage'
    pair = c.UPGRADE / 'rife-staged-pair-20261130'
    overlay = json.loads((pair / 'manifest.json').read_text())
    source = pair / 'B/rife_native_glue.cu'
    base = Path(overlay['base'])
    reference = stage / Path(c.MODULE).name
    require = c.require
    require(out.parent == c.UPGRADE and not out.exists(), 'sortie privée neuve obligatoire')
    require(base == c.CRD / c.BACKEND / source.name and c.sha(base) == overlay['A_sha256']
            and c.sha(source) == overlay['B_sha256'], 'surcouche différente')
    require(c.sha(reference) == c.sha(build / reference.name) ==
            '1ebed6bac186306d5f9bc6d1b029bf6d2a71628781fa14ed46c6d822d43ba38a', 'témoin A0 différent')
    for name in ('closure.sha256', 'frozen-link.sha256'):
        c.verify_manifest(build / name)
    cache = dict(re.findall(r'^([A-Za-z0-9_]+):[A-Z]+=(.*)$', (c.STOCK / 'CMakeCache.txt').read_text(), re.M))
    def ninja(target):
        value = c.command(cache['CMAKE_MAKE_PROGRAM'], '-t', 'commands', '-s', target).strip()
        require('\n' not in value, 'plusieurs commandes ninja')
        return shlex.split(value)

    backend = c.CRD / c.BACKEND
    variants = sorted(set(backend.glob('rife_*')) | set(backend.glob('warp_lib*')))
    other_names = ('gmfss_*', 'gmflow_*', 'native_mix*', 'native_sums*', 'rife_native*', 'conv_stream*', 'tensorrt_gmfss_*')
    gmfss = set().union(*(set(backend.glob(name)) for name in other_names),
                        set((c.CRD / 'src/prepare').glob('gmfss_*')))
    # Même concaténation que CMake et plan-crd-closure.py, avec substitution de la TU seule.
    def digest(paths, substitution=False, prefix=''):
        import hashlib
        text = prefix + ''.join(c.sha(source if substitution and p == base else p) for p in sorted(paths))
        return hashlib.sha256(text.encode()).hexdigest()

    versions = [re.search(rf'set\(CMAKE_{lang}_COMPILER_VERSION "([^"]+)"\)',
                          next((c.STOCK / 'CMakeFiles').glob(f'*/CMake{lang}Compiler.cmake')).read_text())[1]
                for lang in ('CXX', 'CUDA')]
    flags = [cache[f'CMAKE_{lang}_FLAGS{suffix}'] for suffix in ('', '_DEBUG', '_RELEASE', '_RELWITHDEBINFO',
                                                                 '_MINSIZEREL') for lang in ('CXX', 'CUDA')]
    prefix = '|'.join([*versions, cache['CMAKE_CUDA_ARCHITECTURES'], c.sha(backend / 'CMakeLists.txt'), *flags])
    a0 = c.fingerprints(cache, c.CRD)
    require(a0 == (digest(variants)[:16], digest(gmfss, prefix=prefix)), 'empreintes A0 non reproduites')
    before = c.fingerprints(cache, c.SOURCE)
    after = digest(variants, True)[:16], digest(gmfss, True, prefix)
    require(base in variants and base in gmfss and all(a != b for a, b in zip(a0, after)),
            'empreinte de la surcouche non isolée')

    require(shutil.disk_usage(out.parent).free > 2_800 * 2**20 and
            shutil.disk_usage('/dev/shm').free > 1024 * 2**20, 'réserves disque/RAM insuffisantes')
    out.mkdir()
    def call(name, args, ram, timeout, size=32 * 2**20):
        with (out / f'{name}.json').open('x') as file:
            json.dump(list(map(str, args)), file, indent=2)
        def limit():
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))
        env = {**os.environ, 'TMPDIR': str(ram), 'TMP': str(ram), 'TEMP': str(ram)}
        with (out / f'{name}.log').open('xb') as file:
            result = subprocess.run(args, cwd=c.STOCK, env=env, stdout=file, stderr=subprocess.STDOUT,
                                    preexec_fn=limit, timeout=timeout)
        (out / f'{name}.exit').write_text(f'{result.returncode}\n')
        result.check_returncode()

    with tempfile.TemporaryDirectory(prefix='kirari-rife-d1-relink-', dir='/dev/shm') as tmp:
        ram = Path(tmp)
        obj = ram / 'rife_native_glue.cu.o'
        args = json.loads((c.UPGRADE / 'rife-staged-pair-ptxas-20261130/B.compile.argv.json').read_text())
        require(Path(args[args.index('-c') + 1]) == source, 'commande CUDA non liée au candidat')
        args[args.index('-o') + 1] = str(obj)
        call('nvcc', args, ram, 45)
        require(obj.stat().st_size < 4 * 2**20, 'objet de colle hors budget')
        original = build / Path(c.ARCHIVE).name
        members = [Path(line) for line in c.command('/usr/bin/ar', 't', original).splitlines()]
        expected = c.TARGETED / 'crd-rife_native_glue.cu.o'
        require(len(members) == 38 and members.count(expected) == 1, 'archive du témoin différente')
        thin = ram / original.name
        contents = [obj if member == expected else member for member in members]
        call('archive', ['/usr/bin/ar', 'qcsT', thin, *contents], ram, 10)
        require(c.command('/usr/bin/ar', 't', thin).splitlines() == list(map(str, contents)), 'membres altérés')
        ld = ninja(c.MODULE)
        require(ld[:3] == [':', '&&', '/usr/bin/c++'] and ld[-2:] == ['&&', ':'], 'lien ninja inattendu')
        ld = ld[2:-2]
        replacements = {p.name: p for p in (build / 'objects').glob('*.cpp.o')}
        for key, stem, old, new in zip(('RIFE', 'GMFSS'), ('tensorrt_rife_fused', 'gmfss_trial'), before, after):
            target, = [a for a in ld if a.endswith(f'/{stem}.cpp.o')]
            args = ninja(target)
            flag = f'-DKIRARI_{key}_NATIVE_SOURCES="{old}"'
            require(args.count(flag) == 1 and '-O3' in args and '-DNDEBUG' in args, f'commande {stem} non conforme')
            args[args.index(flag)] = f'-DKIRARI_{key}_NATIVE_SOURCES="{new}"'
            args = [a.replace(str(c.SOURCE), str(c.CRD)) for a in args]
            host = ram / Path(target).name
            for option, value in (('-MT', host), ('-MF', host.with_suffix('.d')), ('-o', host)):
                args[args.index(option) + 1] = str(value)
            call(stem, args, ram, 35)
            replacements[host.name] = host
        binary = ram / reference.name
        require(ld[ld.index('-o') + 1] == c.MODULE and ld.count(c.ARCHIVE) == 1, 'sortie ninja inattendue')
        ld[ld.index('-o') + 1] = str(binary)
        ld = [str(thin) if a == c.ARCHIVE else f'-Wl,--dependency-file={ram}/link.d'
              if a.startswith('-Wl,--dependency-file=') else str(replacements.get(Path(a).name, a)) for a in ld]
        call('link', ld, ram, 40, 96 * 2**20)
        def interface(path):
            dynamic = re.findall(r'\((?:NEEDED|RPATH|RUNPATH|SONAME)\).*', c.command('readelf', '-d', path))
            symbols = [line.split()[:2] for line in c.command('nm', '-D', '--defined-only', '-P', path).splitlines()]
            return dynamic, symbols
        require(interface(binary) == interface(reference) and c.sha(binary) != c.sha(reference), 'interface ou binaire invalide')
        for name in ('closure.sha256', 'frozen-link.sha256'):
            c.verify_manifest(build / name)
        with (out / obj.name).open('xb') as dst, obj.open('rb') as src:
            shutil.copyfileobj(src, dst)
        with (out / binary.name).open('xb') as dst, binary.open('rb') as src:
            shutil.copyfileobj(src, dst)
        (out / binary.name).chmod(0o755)
        print(json.dumps({'A': c.sha(reference), 'B': c.sha(out / binary.name), 'source_B': c.sha(source),
                          'rife_B': after[0], 'gmfss_B': after[1], 'objet_B': c.sha(obj),
                          'interface_elf_identique': True}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    run(cli.parse_args().out.resolve())
