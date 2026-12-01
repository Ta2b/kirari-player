#!/usr/bin/env python3
"""Isoler les 17 groupes historiques 11.5 sans modifier le build d'origine ni exécuter le GPU."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import tomllib

ROOT = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
CAMPAIGN = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
BUILD = CAMPAIGN / 'build'
SOURCE = CAMPAIGN / 'src'
STAGE = CAMPAIGN / 'cert-exact-stage/stage'
MODULE = 'kirari_backend_tensorrt.so'
MODULE_SHA = 'bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4'
BUILDER_SHA = 'af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85'
PIN_SHA = 'ba55be0fefb0ed27eb4268f5b75a80e0bd4c7401edd481f6db115d276c2dd95e'
GROUPS = {
    'rife_fused', 'drba_fused', 'tfix_fused', 'span_derive', 'span_derive_reject', 'span_fp8',
}
SOURCES = {
    'backend_fixture.cpp', 'rife_fused_test.cpp', 'rife_fused_encode_test.cpp', 'drba_fused_test.cpp',
    'tfix_fused_test.cpp', 'span_derive_test.cpp', 'span_fp8_test.cpp',
}
HISTORICAL = ROOT / 'build/chantier-nvidia/builder-production-final-20261130/hardware-v6.xml'


def require(value, detail):
    if not value:
        raise RuntimeError(detail)


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def verify_stage():
    lock = SOURCE / 'tools/release/nvidia-vendor/tensorrt-linux-x64.lock'
    require(sha(lock) == PIN_SHA, 'verrou vendor inattendu')
    pins = {e['name']: e for e in tomllib.loads(lock.read_text())['vendor_file']
            if e.get('arch', '') in ('', 'sm89')}
    require(len(pins) == 8, 'inventaire vendor inattendu')
    proof = json.loads((STAGE.parent / 'stage-proof.json').read_text())
    require(proof['stage'] == str(STAGE) and proof['lock_sha256'] == PIN_SHA, 'autre stage')
    require(set(proof['vendor']) == set(pins), 'inventaire du stage différent')
    require(proof['binaries'][MODULE]['sha256'] == MODULE_SHA, 'module de preuve inattendu')
    for name, entry in proof['binaries'].items():
        require(sha(STAGE / name) == entry['sha256'], f'binaire stage différent : {name}')
        # Les 11 autres groupes conservent leurs binaires et chemins compilés originaux ; leurs modules
        # sont les mêmes octets que le stage, même raw trtexec adjacent, chargement avec LD_LIBRARY_PATH stage.
        require(sha(Path(entry['source'])) == entry['sha256'], f'binaire build différent : {name}')
    for name, entry in pins.items():
        dst = STAGE / name
        require(dst.stat().st_size == entry['size'] and sha(dst) == entry['sha256'], f'vendor différent : {name}')
        require(dst.resolve() == Path(proof['vendor'][name]['source']).resolve(), f'lien vendor différent : {name}')
    require(sha(BUILD / 'src/gpu/cuda/backend/trtexec') == BUILDER_SHA, 'trtexec build différent')
    print('Stage bf9eff : 8 membres vendor, 3 binaires et constructeur build réauthentifiés.', flush=True)


def ctest_catalog():
    return json.loads(subprocess.check_output([
        'ctest', '--test-dir', str(BUILD), '-N', '--show-only=json-v1', '-L', 'nvidia|gpu|models',
    ], text=True))['tests']


def check_catalog(tests):
    import xml.etree.ElementTree as ET
    expected = [x.attrib['name'] for x in ET.parse(HISTORICAL).getroot().findall('testcase')]
    require(len(expected) == len(tests) == 17, 'nombre de groupes historiques différent')
    require([x['name'] for x in tests] == expected, 'ordre/noms de groupes historiques différents')
    trt = {t['name'].split()[-1] for t in tests if 'kirari_backend_tensorrt_tests' in t['name']}
    require(trt == GROUPS, 'groupes TRT inattendus')
    directory = SOURCE / 'tests/unit/backend_tensorrt'
    tagged = {p.name for p in directory.glob('*.cpp')
              if any(f'[.{g}]' in p.read_text() for g in GROUPS)}
    require(tagged | {'backend_fixture.cpp'} == SOURCES, 'sources des groupes historiques différentes')
    require(not any('[.gmfss' in (directory / name).read_text() for name in tagged),
            'une nouvelle forme GMFSS matérielle exige son propre certificat et examen')
    return expected


def compile_commands(out):
    directory = SOURCE / 'tests/unit/backend_tensorrt'
    records = json.loads((BUILD / 'compile_commands.json').read_text())
    selected = {Path(rec['file']).name: rec for rec in records if Path(rec['file']).parent == directory
                and Path(rec['file']).name in SOURCES}
    require(set(selected) == SOURCES, 'commandes de compilation manquantes')
    commands = []
    for name in sorted(SOURCES):
        rec = selected[name]
        argv = shlex.split(rec['command'])
        require(sum(a.startswith('-DKIRARI_TEST_CACHE_DIR=') for a in argv) == 1 and
                sum(a.startswith('-DKIRARI_BACKEND_TENSORRT=') for a in argv) == 1 and argv.count('-o') == 1,
                f'définitions de compilation inattendues : {name}')
        argv = [f'-DKIRARI_TEST_CACHE_DIR="{out / "engines"}"' if a.startswith('-DKIRARI_TEST_CACHE_DIR=') else
                f'-DKIRARI_BACKEND_TENSORRT="{STAGE / MODULE}"' if a.startswith('-DKIRARI_BACKEND_TENSORRT=') else a
                for a in argv]
        argv[argv.index('-o') + 1] = str(out / (name + '.o'))
        commands.append((str(BUILD), argv, name + '.compile.log'))
    return commands


def linker_command(out):
    lines = subprocess.check_output(['ninja', '-C', str(BUILD), '-t', 'commands', 'kirari_backend_tensorrt_tests'],
                                    text=True).splitlines()
    line = lines[-1]
    require(line.startswith(': && ') and line.endswith(' && :'), 'commande de lien ninja inattendue')
    argv = shlex.split(line[len(': && '):-len(' && :')])
    objects = [x for x in argv if x.endswith('.o')]
    require(all('kirari_backend_tensorrt_tests.dir/' in o for o in objects), 'objets de lien inattendus')
    # Ne garder aucun objet de test ancien : le cache et le module du Loaded inline doivent être les mêmes
    # dans toutes les unités. Les trois aides compilées depuis src/ restent identiques et sans Loaded.
    helpers = [o for o in objects if '.dir/__/__/__/src/' in o]
    require({Path(o).name for o in helpers} == {'gpu_timing.cpp.o', 'host_upload.cpp.o', 'shared_activations.cpp.o'},
            'aides de lien inattendues')
    replacement = [str(out / (name + '.o')) for name in sorted(SOURCES)] + helpers
    first = argv.index(objects[0])
    argv = argv[:first] + replacement + [x for x in argv[first:] if x not in objects]
    argv = [x for x in argv if not x.startswith('-Wl,--dependency-file=')]
    require(argv.count('-o') == 1, 'sortie du lieur ambiguë')
    argv[argv.index('-o') + 1] = str(out / 'kirari_backend_tensorrt_tests')
    return str(BUILD), argv, 'link.log'


def quote_cmake(s):
    require(re.fullmatch(r'[^\r\n;"\\]*', s) is not None, f'argument CTest inattendu : {s}')
    return f'"{s}"'


def make_ctest(out, tests):
    lines = []
    for index, test in enumerate(tests):
        props = {x['name']: x['value'] for x in test['properties']}
        require(set(props) == {'LABELS', 'RUN_SERIAL', 'SKIP_RETURN_CODE', 'TIMEOUT', 'WORKING_DIRECTORY'},
                f'propriétés historiques différentes : {test["name"]}')
        command = list(test['command'])
        if Path(command[0]).name == 'kirari_backend_tensorrt_tests':
            command[0] = str(out / 'kirari_backend_tensorrt_tests')
        cwd = out / 'work' / f'{index + 1:02d}'
        cwd.mkdir(parents=True)
        lines.append('add_test(' + ' '.join(map(quote_cmake, [test['name'], *command])) + ')')
        require(props['RUN_SERIAL'] is True and props['SKIP_RETURN_CODE'] == 4 and len(props['LABELS']) == 1,
                'contrat historique changé')
        lines.append(f'set_tests_properties({quote_cmake(test["name"])} PROPERTIES '
                     f'LABELS {quote_cmake(props["LABELS"][0])} RUN_SERIAL TRUE SKIP_RETURN_CODE 4 '
                     f'TIMEOUT {int(props["TIMEOUT"])} WORKING_DIRECTORY {quote_cmake(str(cwd))})')
    (out / 'CTestTestfile.cmake').write_text('\n'.join(lines) + '\n')


def run_command(out, command):
    cwd, argv, log = command
    with (out / log).open('w') as file:
        file.write(shlex.join(argv) + '\n')
        file.flush()
        subprocess.run(argv, cwd=cwd, stdout=file, stderr=subprocess.STDOUT, check=True)


def list_test_names(exe, selector):
    # Catch2 v3 --list-tests --verbosity quiet n'exécute aucun test ni initialisation GPU explicite.
    output = subprocess.check_output([str(exe), selector, '--list-tests', '--verbosity', 'quiet'],
                                     text=True, cwd=BUILD)
    return sorted(x for x in output.splitlines() if x.strip())


def verify_prepared(out, tests):
    found = json.loads(subprocess.check_output(['ctest', '--test-dir', str(out), '-N', '--show-only=json-v1'],
                                               text=True))['tests']
    require([x['name'] for x in found] == [x['name'] for x in tests], 'catalogue isolé différent')
    binary = out / 'kirari_backend_tensorrt_tests'
    old = BUILD / 'tests/unit/backend_tensorrt/kirari_backend_tensorrt_tests'
    counts = {}
    for group in sorted(GROUPS):
        selector = f'[.{group}]'
        names = list_test_names(old, selector)
        require(names and names == list_test_names(binary, selector), f'cas Catch2 différents : {group}')
        counts[group] = names
    (out / 'catch-groups.json').write_text(json.dumps(counts, indent=2, ensure_ascii=False) + '\n')
    print('17 groupes CTest conservés ; tous les cas Catch2 des 6 groupes TRT sont identiques.', flush=True)


def compiled_paths(out):
    return [out / (name + '.o') for name in sorted(SOURCES)] + [out / 'kirari_backend_tensorrt_tests', out / 'import-drba']


def record_compiled(out):
    paths = compiled_paths(out)
    record = ''.join(f'{sha(p)}  {p}\n' for p in paths)
    manifest = out / 'compiled.sha256'
    if manifest.exists():
        require(manifest.read_text() == record, 'un artefact compilé privé a changé')
    else:
        manifest.write_text(record)
    return sum(p.stat().st_size for p in paths)


def main():
    require(len(sys.argv) in (2, 3), 'usage: prepare-hardware-exact.py [--verify-stage|--verify] OUT')
    if sys.argv[1] == '--verify-stage':
        require(len(sys.argv) == 2, 'pas de dossier pour --verify-stage')
        verify_stage()
        return
    mode = 'verify' if sys.argv[1] == '--verify' else 'prepare'
    require((mode == 'verify') == (len(sys.argv) == 3), 'arguments invalides')
    out = Path(sys.argv[-1]).resolve()
    require(out.parent == CAMPAIGN, 'dossier privé sous campagne obligatoire')
    verify_stage()
    tests = ctest_catalog()
    check_catalog(tests)
    if mode == 'verify':
        verify_prepared(out, tests)
        print(f'Artefacts compilés vérifiés : {record_compiled(out)} octets.')
        return
    require(not out.exists(), 'dossier neuf obligatoire')
    start = time.monotonic()
    out.mkdir(mode=0o700)
    commands = compile_commands(out)
    link = linker_command(out)
    abi = (str(BUILD), ['c++', '-std=c++23', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
                       '-Wno-missing-field-initializers', '-DKIRARI_BOUNDARY_HASH=0xf0c8ed2b280f0543ULL',
                       '-I' + str(SOURCE / 'src'), str(Path(__file__).parent / 'drba4k/abi/import.cpp'), '-ldl',
                       '-o', str(out / 'import-drba')], 'import-drba.compile.log')
    (out / 'original-catalog.json').write_text(json.dumps(tests, indent=2, ensure_ascii=False) + '\n')
    (out / 'commands.json').write_text(json.dumps([*commands, link, abi], indent=2) + '\n')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda cmd: run_command(out, cmd), [*commands, abi]))
    run_command(out, link)
    make_ctest(out, tests)
    verify_prepared(out, tests)
    print(f'Compilé en {time.monotonic() - start:.1f} s, artefacts {record_compiled(out)} octets.')


if __name__ == '__main__':
    main()
