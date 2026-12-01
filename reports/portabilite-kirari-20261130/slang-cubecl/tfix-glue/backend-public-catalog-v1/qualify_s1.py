"""Prévol CPU et qualification S1 privée4 fixe, GPU exclusivement sur réservation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

job = Path(__file__).resolve().parent
root = job.parents[4]
up = root / 'build/chantier-nvidia/upgrade-11.5-20261130'
sys.path.insert(0, str(job.parent / 'backend-private-corrected-v1'))
from qualify_private import full_stat, models, oracle, fixture_root, graphics_preflight, snapshot


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2)
        f.write('\n')


def preflight():
    receipt = json.loads((job / 'relink-receipt.json').read_text())
    check(not receipt['gpu'] and receipt['embedded_byte_exact'] == 104 and receipt['abi']['abi'] == 66 and
          receipt['cache_namespace'] == 'private4-public-stock-{fixed,tuned}' and
          sha(job / 'catalog-audit-receipt.json') == receipt['catalog_receipt_sha256'], 'catalogue/relink')
    for rec in receipt['outputs'].values():
        check(sha(rec['path']) == rec['sha256'], 'sortie relink modifiée')
    cpu = receipt['stock_artifact_cpu_check']
    check(sha(cpu['path']) == cpu['sha256'] and 'CPU PASS stock SPAN/RIFE both check_artifact and verify_artifact' in Path(cpu['path']).read_text(), 'cache stock non attesté')
    audit = json.loads((job.parent / 'backend-private-levels-v1/level-audit.json').read_text())['levels']['s1']
    check(sha(audit['source']) == audit['sha256'], 'source S1 modifiée')
    pieces = models()
    check(all(p['sha256'] == audit['pieces'][p['role']]['sha256'] and p['path'] == audit['pieces'][p['role']]['path'] for p in pieces), 'pièces S1 différentes')
    paths = []
    for role, p, suffix in (('encoder', pieces[0], '-encode.onnx'), ('window', pieces[1], '-bloc0.onnx')):
        path = Path(p['path']); path = path.with_name(path.name.removesuffix(suffix) + '.tfixfused')
        paths.append({'role': role, 'path': str(path), 'sha256': sha(path)})
    windows = {str(first): oracle(fixture_root, first) for first in (13, 2)}
    exe = receipt['outputs']['private_window']['path']
    subprocess.run([exe, '--help'], check=True, capture_output=True, timeout=20)
    return {'gpu': False, 'receipt_sha256': sha(job / 'relink-receipt.json'), 'exe': exe,
            'exe_sha256': sha(exe), 'source_sha256': audit['sha256'], 'pieces': pieces,
            'manifests': paths, 'oracles': windows, 'fixture_root': str(fixture_root), 'floor_db': 52,
            'cache_namespace': 'private4-public-stock-fixed', 'scratch_budget_bytes': 150*1024**2,
            'phases': ['cold-first013', 'warm-first013', 'warm-first002']}


def artifacts(cache, contract):
    items = {str(p.relative_to(cache)): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in cache.rglob('*.ajpvk')}
    check(len(items) == 5 and all(contract['cache_namespace'] in n and contract['source_sha256'][:16] in n for n in items), 'cinq plans private4 S1 exacts attendus')
    return items


def run(out, contract):
    check(out.parent == job and not out.exists() and shutil.disk_usage(up).free > 1024**3, 'sortie ou espace privé')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a, (root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(); dump(out/'contract.json', contract); graphics_preflight(out); snapshot(out/'gpu-before.csv')
        t = Path(tempfile.mkdtemp(dir=up, prefix='kirari-tfix-public-catalog-s1.')); cache = t/'cache'
        dump(out/'scratch.json', {'path': str(t)})
        env = {k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
        env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json', VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                   XDG_CACHE_HOME=str(t/'xdg-cache'), __GL_SHADER_DISK_CACHE_PATH=str(t/'nv-cache'))
        args = [v for m in contract['manifests'] for v in (m['path'], m['sha256'])]; rows = {}
        try:
            for label, first in (('cold-first013',13),('warm-first013',13),('warm-first002',2)):
                prefix = f'first{first:03}'; result = t/(label+'.f16')
                argv = [contract['exe'],'run',str(cache),str(fixture_root/(prefix+'.rgb.f16')),str(result),*args]
                dump(out/(label+'.command.json'),argv)
                path = out/(label+'.log')
                with path.open('xb') as f:
                    try: rc = subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180).returncode
                    except subprocess.TimeoutExpired: rc=124; f.write(b'\nTIMEOUT 180s\n')
                log = path.read_text(errors='replace'); row = {'returncode':rc,'outputs':{}}
                for name,p in [('rgb',result),('rgb_repeat_failure',Path(str(result)+'.repeat.f16'))]:
                    if p.exists():
                        row['outputs'][name] = {'sha256':sha(p),**full_stat(p,fixture_root/(prefix+'.output.ref.f32'))}
                dump(out/(label+'.raw-result.json'),row)
                check(rc==0 and 'rgb' in row['outputs'] and row['outputs']['rgb']['pass'] and all(s in log for s in ('PASS refus avant GPU','PASS opt-in disabled','bord répété exact')), f'{label}: garde 52 dB ou exécution refusée')
                row['artifacts'] = artifacts(cache,contract); row['constructed'] = 'construit en ' in log
                if label=='cold-first013':
                    check(row['constructed'],'froid non attesté')
                else:
                    cold=rows['cold-first013'];check(not row['constructed'] and row['artifacts']==cold['artifacts'],'warm reconstruit/modifié')
                    if label=='warm-first013':
                        check(row['outputs']['rgb']['sha256']==cold['outputs']['rgb']['sha256'],'warm sortie différente')
                row['scratch_bytes']=sum(p.stat().st_size for p in t.rglob('*') if p.is_file())
                check(row['scratch_bytes']<=contract['scratch_budget_bytes'],'scratch hors budget')
                dump(out/(label+'.result.json'),row); rows[label]=row
                print(label,row['outputs']['rgb']['psnr_db'],'dB',flush=True)
            dump(out/'summary.json',{'complete':True,'phases':rows,'scratch':str(t),'timing':False})
        finally:
            snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    c=preflight()
    if a.local_authorized: run(a.out.resolve(),c)
    else: dump(a.out.resolve(),c);print('CPU PASS private4 S1 oracles/5 pieces/ABI/catalog; aucun GPU')
