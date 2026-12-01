"""Prépare stage et UNIQUE groupe TFix historique du module expérimental, sans GPU."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
LAB = Path(__file__).resolve().parent / 'conf-product-candidate'
STOCK = UP / 'cert-exact-stage/stage'
MODULE = 'kirari_backend_tensorrt.so'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    linked = json.loads((LAB / 'link/proof.json').read_text())
    assert linked['distributable'] is False
    stage = LAB / 'stage'
    out = LAB / 'test'
    assert not stage.exists() and not out.exists()
    stock = json.loads((STOCK.parent / 'stage-proof.json').read_text())
    assert sha(STOCK / MODULE) == linked['stock_module_sha256']
    assert sha(LAB / 'link' / MODULE) == linked['candidate_module_sha256']
    subprocess.run(['cp', '-a', '--reflink=always', str(STOCK), str(stage)], check=True)
    subprocess.run(['cp', '--reflink=always', str(LAB / 'link' / MODULE), str(stage / MODULE)], check=True)
    for name, entry in stock['binaries'].items():
        expected = linked['candidate_module_sha256'] if name == MODULE else entry['sha256']
        assert sha(stage / name) == expected and sha(STOCK / name) == entry['sha256']
    for name, entry in stock['vendor'].items():
        assert (stage / name).resolve() == (STOCK / name).resolve()
        assert sha(stage / name) == entry['sha256']
    for name, digest in stock['models'].items():
        assert (stage / 'models' / name).resolve() == (STOCK / 'models' / name).resolve()
        assert sha(stage / 'models' / name) == digest
    out.mkdir()
    # Réutilise les commandes exactes du groupe historique ; seul son chemin module/cache change.
    helper = ROOT / 'reports/nvidia-stack-upgrade-20261130/prepare-hardware-exact.py'
    spec = importlib.util.spec_from_file_location('prepare_hw', helper)
    hw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hw)
    hw.STAGE = stage
    hw.SOURCES = {'backend_fixture.cpp', 'tfix_fused_test.cpp'}
    commands = hw.compile_commands(out) + [hw.linker_command(out)]
    for cwd, argv, log in commands:
        (out / (log + '.command.json')).write_text(json.dumps(argv, indent=2) + '\n')
        with (out / log).open('w') as stream:
            subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)
    exe = out / 'kirari_backend_tensorrt_tests'
    def catalog(path):
        return subprocess.check_output([str(path), '[.tfix_fused]', '--list-tests'], text=True, cwd=out)
    original = UP / 'hardware-certified-isolated/kirari_backend_tensorrt_tests'
    assert catalog(exe) == catalog(original), 'liste des tests TFix différente'
    (out / 'catalog.txt').write_text(catalog(exe))
    (out / 'proof.json').write_text(json.dumps({'module_sha256': sha(stage / MODULE),
                                                  'test_sha256': sha(exe), 'stock_test_catalog_identical': True,
                                                  'gpu_run': False}, indent=2) + '\n')
    print('Stage candidat et groupe historique TFix seuls, mêmes tests, prêts sans GPU.')


if __name__ == '__main__':
    main()
