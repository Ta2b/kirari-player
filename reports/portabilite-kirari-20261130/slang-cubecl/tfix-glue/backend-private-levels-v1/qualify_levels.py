"""Prévol par défaut CPU, qualification isolée S2/S3 après réservation seulement."""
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


job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
old=job.parent/'backend-private-corrected-v1'
sys.path.insert(0,str(old))
from qualify_private import full_stat,artifact_identity  # mêmes métriques/garde S1 52dB
from qualify_reader import graphics_preflight,snapshot


def check(ok,why):
    if not ok:raise RuntimeError(why)


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2);f.write('\n')


def verify_file(info):
    p=Path(info['path']);check(p.is_file() and p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],'artefact/fixture modifié')
    return p


def preflight(level):
    receipt=json.loads((job/'relink-receipt.json').read_text())
    patch=json.loads((job/'patch-receipt.json').read_text())
    check(not receipt['gpu'] and receipt['patch_sha256']==patch['patch_sha256']==sha(job/'tfix-private-levels-delta.patch'),
          'identité relink/patch')
    check(receipt['boundary']['stock']==receipt['boundary']['private'] and receipt['boundary']['stock']['abi']==66 and
          len(receipt['shaders_reused_exact'])==9 and all(a['untouched_byte_exact'] for a in receipt['archive_proofs'].values()),
          'ABI, shaders ou archives non attestés')
    for p in receipt['outputs'].values():verify_file(p)
    for p in receipt['objects']:
        check(sha(p['object'])==p['object_sha256'] and sha(p['source'])==p['source_sha256'],'objet/source relink modifié')
    audit=json.loads((job/'level-audit.json').read_text())['levels'][level]
    check(sha(audit['source'])==audit['sha256'],'modèle stock différent')
    for p in audit['pieces'].values():verify_file(p)
    oracle=json.loads((job/f'oracle-{level}.json').read_text())
    check(not oracle['gpu'] and oracle['level']==level and oracle['providers']==['CPUExecutionProvider'] and
          oracle['source_model_sha256']==audit['sha256'] and len(oracle['windows'])==2,'oracle autre modèle')
    windows={}
    for w in oracle['windows']:
        check(w['model_sha256']==audit['sha256'],'poids oracle autre niveau')
        rgb=verify_file(w['source_rgb']);first=w['first'];prefix=f'first{first:03}'
        outputs={k:str(verify_file(v)) for k,v in w['files'].items()}
        windows[str(first)]={'first':first,'rgb':str(rgb),'rgb_sha256':w['source_rgb']['sha256'],
            'output_ref':outputs[prefix+'.output.ref.f32'],'output_sha256':w['files'][prefix+'.output.ref.f32']['sha256'],
            'net_ref':outputs[prefix+'.net.ref.f32'],'net_sha256':w['files'][prefix+'.net.ref.f32']['sha256'],
            'pool_sha256':w['pool_sha256']}
    check(set(windows)=={'13','2'},'fenêtres attendues manquantes')
    paths=[]
    for role,piece in (('encoder','encode'),('window','bloc0')):
        path=Path(audit['pieces'][piece]['path'])
        m=path.with_name(path.name.removesuffix(f'-{piece}.onnx')+'.tfixfused')
        check(m.is_file() and f'-fusion1-{role}-half-540x960-{audit["sha256"][:16]}' in m.name,'manifest inattendu')
        paths.append({'role':role,'path':str(m),'sha256':sha(m)})
    exe=verify_file(receipt['outputs']['private_window'])
    subprocess.run([str(exe),'--help'],capture_output=True,check=True,timeout=20)
    return {'level':level,'patch_sha256':receipt['patch_sha256'],'model_sha256':audit['sha256'],'exe':str(exe),
        'exe_sha256':sha(exe),'manifest_roles':paths,'windows':windows,'oracle_receipt_sha256':sha(job/f'oracle-{level}.json'),
        'floor_db':52,'cache_namespace':'private3-fixed','repeat_exact':True,
        'phases':['cold-first013','warm-first013','warm-first002'],'scope':'qualité seule, fenêtres isolées, pas de débit',
        'scratch_budget_bytes':150*1024**2}


def run(out,contract):
    check(out.parent==job and not out.exists() and shutil.disk_usage(up).free>1024**3,'sortie/espace privé')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();dump(out/'contract.json',contract);graphics_preflight(out);snapshot(out/'gpu-before.csv')
        t=Path(tempfile.mkdtemp(dir=up,prefix=f'kirari-tfix-{contract["level"]}-window.'));cache=t/'cache'
        dump(out/'scratch.json',{'path':str(t)})
        env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
        env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                   XDG_CACHE_HOME=str(t/'xdg-cache'),__GL_SHADER_DISK_CACHE_PATH=str(t/'nv-cache'))
        manifest_args=[v for m in contract['manifest_roles'] for v in (m['path'],m['sha256'])]
        result={};cold=None
        try:
            for label,first in (('cold-first013','13'),('warm-first013','13'),('warm-first002','2')):
                w=contract['windows'][first];r=t/(label+'.f16')
                argv=[contract['exe'],'run',str(cache),w['rgb'],str(r),*manifest_args]
                dump(out/(label+'.command.json'),argv)
                log_path=out/(label+'.log')
                with log_path.open('xb') as f:
                    try:rc=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180).returncode
                    except subprocess.TimeoutExpired:rc=124;f.write(b'\nTIMEOUT 180s\n')
                log=log_path.read_text(errors='replace');row={'returncode':rc,'outputs':{}}
                for name,path in [('rgb',r),('rgb_repeat_failure',Path(str(r)+'.repeat.f16'))]:
                    if path.exists():row['outputs'][name]={'sha256':sha(path),**full_stat(path,Path(w['output_ref']))}
                dump(out/(label+'.raw-result.json'),row)  # conserver preuve rouge avant décision
                check(rc==0 and 'rgb' in row['outputs'] and row['outputs']['rgb']['pass'] and
                      'PASS refus avant GPU' in log and 'PASS opt-in disabled' in log and 'bord répété exact' in log,
                      f'{label}: porte privée/52dB refusée')
                row['artifacts']=artifact_identity(cache)
                check(all(f'temporalfix_{contract["level"]}_' in n and contract['model_sha256'][:16] in n
                          for n in row['artifacts']),'cache mauvais niveau')
                row['constructed']='construit en ' in log
                if label=='cold-first013':check(row['constructed'],'froid réel non attesté');cold=row
                else:
                    check(not row['constructed'] and row['artifacts']==cold['artifacts'],'cache chaud modifié')
                    if label=='warm-first013':
                        check(row['outputs']['rgb']['sha256']==cold['outputs']['rgb']['sha256'],'sortie warm même fenêtre différente')
                used=sum(p.stat().st_size for p in t.rglob('*') if p.is_file())
                check(used<=contract['scratch_budget_bytes'],'scratch privé hors borne')
                row['scratch_bytes']=used
                result[label]=row;dump(out/(label+'.result.json'),row)
                print(contract['level'],label,row['outputs']['rgb']['psnr_db'],'dB',flush=True)
            dump(out/'summary.json',{'complete':True,'phases':result,'scope':contract['scope'],'scratch':str(t)})
        finally:snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--level',choices=('s2','s3'),required=True)
    p.add_argument('--local-authorized',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();contract=preflight(a.level)
    if a.local_authorized:run(a.out.resolve(),contract)
    else:
        dump(a.out.resolve(),contract)
        print('CPU PASS',a.level,'binaires relink, deux oracles exacts, cinq morceaux, aucun GPU')
