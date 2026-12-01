#!/usr/bin/env python3
"""Relink CPU privé, sha patch explicite ; ne lance pas de GPU ni le vrai trtexec."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import plan


def check(ok, why):
    plan.checked(ok, why)


def boundary(paths):
    result = {}
    for path in paths:
        dll = ctypes.CDLL(path, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        abi = dll.kirari_backend_abi; abi.restype = ctypes.c_int
        layout = dll.kirari_backend_layout; layout.restype = ctypes.c_uint64
        result[path] = {'abi': abi(), 'layout': f'{layout():016x}'}
    print(json.dumps(result))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--patch', required=True, type=Path); ap.add_argument('--sha256', required=True)
    ap.add_argument('--attempt', default=1, type=int)
    ap.add_argument('--disk-scratch', action='store_true', help='fallback si tmpfs EDQUOT; <=500 Mio dans dossier preuve')
    args = ap.parse_args(); patch = args.patch.resolve()
    check(args.attempt > 0, 'numéro tentative invalide')
    check(plan.sha(patch) == args.sha256, 'SHA patch non autorisé')
    changed = sorted(line.removeprefix('+++ b/') for line in patch.read_text().splitlines() if line.startswith('+++ b/'))
    check(changed and len(changed) == len(set(changed)), 'patch vide/doublon')
    logdir = plan.JOB / ('relink-' + args.sha256[:12] + ('' if args.attempt==1 else ('-attempt'+str(args.attempt)))); logdir.mkdir()
    scratch = (logdir/'artifacts') if args.disk_scratch else Path(tempfile.mkdtemp(prefix='kirari-raw-vendor.', dir='/dev/shm'))
    if args.disk_scratch: scratch.mkdir()
    # Les quotas d'inodes du tmpfs hôte sont indépendants de df: conserver un
    # miroir creux de sources dans le dossier preuve, et les objets seulement en RAM.
    mirror = logdir / 'source'; mirror.mkdir()
    source = scratch / 'source'; source.symlink_to(mirror)
    stage = scratch / 'stage'; stage.mkdir(); tmp = scratch / 'tmp'; tmp.mkdir()
    receipt = {'patch': str(patch), 'patch_sha256': args.sha256, 'scratch': str(scratch), 'stage': str(stage),
               'gpu': False, 'compiled': [], 'archives': [], 'links': [], 'status': 'running', 'disk_scratch':args.disk_scratch}
    def save():
        receipt['scratch_bytes'] = sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file() and not p.is_symlink())
        (logdir/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        check(receipt['scratch_bytes'] <= 500*1024*1024, 'scratch >500 Mio')
    def run(argv, name, cwd=plan.BUILD, env=None, timeout=240):
        argv = list(map(str, argv)); log = logdir / name
        with log.open('x') as f:
            print(shlex.join(argv), file=f, flush=True)
            subprocess.run(argv, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, check=True)
        return log
    def subst(s):
        return s.replace(plan.P, str(scratch))
    def output_record(path):
        f = Path(path); return {'path': str(f), 'sha256': plan.sha(f), 'bytes': f.stat().st_size}
    try:
        save(); print('Scratch',scratch,flush=True)
        run([sys.executable, plan.JOB/'plan.py', *changed, '--output', logdir/'plan.json'], 'plan.log')
        spec = json.loads((logdir/'plan.json').read_text())
        receipt['plan_sha256'] = plan.sha(logdir/'plan.json')
        real_dirs = {p for rel in changed + [r['source'] for r in spec['compile']] for p in Path(rel).parents}
        def mirror_dir(rel):
            for src in (plan.BASE/rel).iterdir():
                r=src.relative_to(plan.BASE); dst=source/r
                if src.is_dir() and r in real_dirs:
                    dst.mkdir(); mirror_dir(r)
                elif str(r) in changed: shutil.copy2(src,dst)
                else: dst.symlink_to(src, target_is_directory=src.is_dir())
        mirror_dir(Path('.'))
        git_env={**os.environ, 'GIT_CEILING_DIRECTORIES':str(logdir)}
        run(['git','apply','--check',patch], 'patch-check.log', cwd=source, env=git_env)
        run(['git','apply',patch], 'patch-apply.log', cwd=source, env=git_env)
        receipt['patch_files'] = []
        for rel in changed:
            f=source/rel; overlay=patch.parent/'overlay'/rel
            check(f.is_file() and not f.is_symlink() and plan.sha(f)==plan.sha(overlay), 'overlay différent '+rel)
            receipt['patch_files'].append({'source':rel,'sha256':plan.sha(f)})
        check(plan.sha(source/'src/gpu/backend.h') == spec['source_audit']['boundary_header_sha256'], 'ABI header modifié')
        receipt['stock_gmfss_source_sha256'] = plan.sha(source/plan.STOCK_DIVERGENCE)
        save()
        env = {**os.environ, 'TMPDIR': str(tmp)}
        def compile_row(row):
            out = Path(subst(plan.private_obj(row['object']))); out.parent.mkdir(parents=True, exist_ok=True)
            log = row['object'].replace('/','__') + '.compile.log'; dep = out.with_suffix('.d')
            command = [subst(a) for a in row['args']] + ['-Werror','-MMD','-MF',str(dep)]
            check(plan.sha(plan.BUILD/row['object']) == row['stock_sha256'], 'objet stock modifié')
            run(command,log,env=env)
            content = dep.read_text(); check(str(plan.OLD) + '/' not in content, 'inclusion historique '+row['source'])
            check(str(source/row['source']) in content, 'source non miroir '+row['source'])
            for rel in changed:
                check(str(plan.BASE/rel) not in content, 'header/source patch contourné '+rel)
            result = output_record(out); result.update({'source':row['source'],'source_sha256':plan.sha(source/row['source']),
                                                         'dep_sha256':plan.sha(dep), 'log':log})
            return result
        with ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(compile_row, spec['compile']):
                receipt['compiled'].append(result); save(); print('Compiled',result['source'],flush=True)
        for row in spec['archives']:
            stock = plan.BUILD/row['stock']; dest = Path(subst(row['copy_to'])); dest.parent.mkdir(parents=True, exist_ok=True)
            check(plan.sha(stock)==row['stock_sha256'], 'archive stock modifiée')
            shutil.copy2(stock,dest); old = subprocess.check_output(['ar','t',stock],text=True).splitlines()
            run([subst(a) for a in row['update']], dest.name+'.archive.log', env=env)
            new = subprocess.check_output(['ar','t',dest],text=True).splitlines()
            check(len(new)==len(set(new)) and set(old)==set(new), 'membres archive différents')
            receipt['archives'].append(output_record(dest));save()
        for row in spec['links']:
            out=Path(subst(row['output']));out.parent.mkdir(parents=True,exist_ok=True)
            check(plan.sha(plan.BUILD/row['target'])==row['stock_sha256'],'sortie stock modifiée')
            run([subst(a) for a in row['args']],out.name+'.link.log',env=env)
            receipt['links'].append(output_record(out));save();print('Linked',row['target'],flush=True)
        for item in plan.STAGE.iterdir():
            target = next((Path(r['path']) for r in receipt['links'] if Path(r['path']).name==item.name), item)
            (stage/item.name).symlink_to(target)
        source_proof=json.loads((plan.STAGE.parent/'stage-proof.json').read_text())
        receipt['vendor']={}
        for name,row in source_proof['vendor'].items():
            check(plan.sha(stage/name)==row['sha256'],'runtime vendor différent '+name)
            receipt['vendor'][name]=row['sha256']
        env['LD_LIBRARY_PATH']=str(stage)
        for name in ('kirari_backend_tensorrt.so','kirari_backend_vulkan.so'):
            run(['readelf','-d',stage/name],name+'.readelf.log',env=env)
            log=run(['ldd',stage/name],name+'.loader.log',env=env)
            check('not found' not in log.read_text(),'lib introuvable '+name)
        boundaries = [str(d/n) for n in ('kirari_backend_tensorrt.so','kirari_backend_vulkan.so') for d in (plan.STAGE,stage)]
        log=run([sys.executable,Path(__file__),'--boundary',*boundaries],'abi.log',env=env)
        records=json.loads(log.read_text().splitlines()[-1]); values=list(records.values())
        check(len(values)==4 and all(v==values[0] and v['abi']==66 for v in values),'ABI/layout différent')
        receipt['boundary']=records
        log=run([stage/'kirari','--version'],'version.log',env=env,timeout=20)
        receipt['version']=log.read_text().splitlines()[-1];save()
        test=Path(subst(plan.private_out(plan.PREPARE_TESTS))); helper=Path(subst(plan.private_out(plan.PREPARE_HELPER)))
        check(test.is_file() and helper.is_file(),'test/helper privé absent')
        # Le même ensemble CPU déjà qualifié par l'agent du patch : helper simulé, pas trtexec réel.
        log=run([test,'[prepare]'],'prepare-tests.log',env=env,timeout=300)
        receipt['prepare_tests']=log.read_text().splitlines()[-4:]; receipt['status']='pass';save()
        print('CPU relink PASS',scratch,flush=True)
    except BaseException as exc:
        receipt['status']='failed';receipt['exception']=str(exc);save();raise


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--boundary': boundary(sys.argv[2:])
    else: main()
