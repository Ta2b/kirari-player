"""Stage privé du binaire CRD séparé; l'identité est figée à la création."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


spec = importlib.util.spec_from_file_location('stage_local_exact', Path(__file__).with_name('stage-local-exact.py'))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
stage.TREE = stage.UPGRADE / 'crd-src'
stage.BUILD = stage.UPGRADE / 'crd-build/src'
stage.PIN = stage.TREE / 'tools/release/nvidia-vendor/tensorrt-linux-x64.lock'
paths = {
    'kirari': stage.BUILD / 'app/kirari',
    'kirari_backend_tensorrt.so': stage.BUILD / 'gpu/cuda/backend/kirari_backend_tensorrt.so',
    'kirari_backend_vulkan.so': stage.BUILD / 'gpu/vulkan/backend/kirari_backend_vulkan.so',
}
lut_hashes = {
    'HDR grading base ver.9.0 33 point.cube': '0e6f3649bc5b903f9520a80e91371617837f68ae7f0fd45b8f18c826ad76e3d7',
    'HDR-contrast-Enhancement-L.cube': '3dbf6b217638156278b77d091b530312530c062015b9419ee3e4777432b4b204',
    'Highlight-Enhancement-L.cube': 'a30ac77bb4aaee6fe3a38d78e1ab43daa6f55f5e319628b125ac6e9ff598f1ac',
    'skin fix.cube': '625a57848139880b168ef67aa44dd4fd9c014d0f6304235349868374834bec08',
}


def main():
    selected = paths
    closure_digest = None
    closure = len(sys.argv) > 1 and sys.argv[1] == '--closure'
    if closure:
        sys.argv.pop(1)
        out_build = stage.UPGRADE / 'crd-closure-build'
        manifest = out_build / 'closure.sha256'
        stage.require(manifest.is_file(), 'fermeture CRD non compilée et liée')
        subprocess.run(['sha256sum', '-c', '--status', str(manifest)], check=True)
        closure_digest = stage.sha(manifest)
        stock_build = stage.UPGRADE / 'build/src'
        selected = {
            'kirari': stock_build / 'app/kirari',
            'kirari_backend_tensorrt.so': out_build / 'kirari_backend_tensorrt.so',
            'kirari_backend_vulkan.so': stock_build / 'gpu/vulkan/backend/kirari_backend_vulkan.so',
        }
        stage.verify(selected['kirari'], 'd4945a8f8da6c82cfa146fd9d7fac7a56208e58910d48d2c41f86dc308659443')
        stage.verify(selected['kirari_backend_vulkan.so'], '47829cb4b2f991ae95f63b2d4daa238ca777bf4cbe7c855d2e9896c5da71336a')
        module = selected['kirari_backend_tensorrt.so']
        stage.require(f'{stage.sha(module)} {module}' in manifest.read_text().splitlines(), 'module hors manifeste CRD')
    verify = len(sys.argv) == 3 and sys.argv[1] == '--verify'
    if verify:
        out = Path(sys.argv[2]).resolve()
        stage.require(out.parent == stage.UPGRADE, 'mauvais dossier CRD')
        proof = json.loads((out / 'stage-proof.json').read_text())
        stage.require(set(proof['binaries']) == set(selected), 'inventaire binaire CRD inattendu')
        stage.require(proof.get('closure_manifest_sha256') == closure_digest, 'autre manifeste de fermeture CRD')
        for name, path in selected.items():
            entry = proof['binaries'][name]
            stage.require(entry['source'] == str(path), 'autre source binaire CRD')
            stage.verify(path, entry['sha256'])
            stage.require(not (out / 'stage' / name).is_symlink(), 'binaire CRD non local')
            stage.BINARIES[name] = (path, entry['sha256'])
    else:
        stage.require(len(sys.argv) == 2, 'stage-crd-exact.py [--closure] <dossier neuf> ou --verify <dossier>')
        for name, path in selected.items():
            stage.require(path.is_file(), f'binaire CRD manquant : {path}')
            stage.BINARIES[name] = (path, stage.sha(path))
    for name, digest in lut_hashes.items():
        stage.verify(stage.TREE / 'data/luts' / name, digest)
    stage.main(reflink='always' if closure else 'auto')
    if closure and not verify:
        proof_path = Path(sys.argv[1]).resolve() / 'stage-proof.json'
        proof = json.loads(proof_path.read_text())
        proof['closure_manifest_sha256'] = closure_digest
        proof_path.write_text(json.dumps(proof, indent=2) + '\n')
    lut_dir = Path(sys.argv[2] if verify else sys.argv[1]).resolve() / 'stage/luts'
    stage.require(lut_dir.is_symlink() and lut_dir.resolve() == (stage.TREE / 'data/luts').resolve(),
                  'lien LUT CRD modifié')
    stage.require(set(p.name for p in lut_dir.glob('*.cube')) == lut_hashes.keys(), 'inventaire LUT inattendu')
    for name, digest in lut_hashes.items():
        stage.verify(lut_dir / name, digest)
    print('staging CRD : 4 LUT et localisation des binaires vérifiées')


if __name__ == '__main__':
    main()
