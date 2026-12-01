"""Fenêtre TemporalFix S1 stock demi-1080p, import CPU par défaut, RTX seulement sur créneau."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

job=Path(__file__).resolve().parent
root=job.parents[4]
glue=job.parent
portable=job.parents[2]
sys.path.insert(0,str(portable))
from tfix_portable_import import manifests

fixture_root=Path('/tmp/kirari-tfix-window-n2.lA0mNq/fixtures')
oracle_manifest=root/'reports/tfix-window-n2-20261130/fixture-manifest.json'
uuid='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
model_sha='90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f'
order=['encode','bloc0','bloc1','bloc2','conf']
window_sha='b58eb21d5800647a8213efbec12e7bc99aea55863ccdd0611df11141fff55df0'
shader_hashes={
    'tfix_pool.spv':'feb07341d3569b2a6d3e6d5c3465f4ed7d79433440a58dd050b5f17864eefe89',
    'tfix_pyramid.spv':'ff0cff423cf90e63eb3fbae27468ac14e326e19327568a824506e0b99e4249bf',
    'tfix_first.spv':'892a3e9c226f1d3f2fab9c75abcf12bac02189a04e2e5247d40e0b1afaecc635',
    'tfix_glue.spv':'956b762f736862168e0f940ae4dcb14793b37f5a252cca9aa938b0cb2b053c19',
    'tfix_conf_full.spv':'29b491750941487a8e2d38679bf3d1e0a62c35fc59f4fc45938e9a1c8c3810cf',
    'tfix_conf.spv':'4aa56638a3feb4d10ac797988cf8397e22d6351cd679e11508303b3f5cc24f7e',
    'tfix_blend.spv':'e5a58f209a9cc8bf2e731210517a8d83f9d6b3847e8e671b12461816568148c8',
    'tfix_half_out.spv':'90da2decf4fb0d322ce53bc386ba5a50d26cb391c2b260ad834c2a6d8418f323'}


def check(ok,why):
    if not ok:raise RuntimeError(why)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')


def models():
    expected=json.loads((portable/'tfix-stock-import-20261130/summary.json').read_text())
    check(expected['passed']==expected['total']==30,'preuve import stock incomplète')
    result=[]
    for (source,p,digest),piece in zip(manifests(1),order,strict=True):
        label=f's1-{piece}-cooperative';entry=next(c for c in expected['cells'] if c['label']==label)
        check(source==model_sha and entry['source_sha256']==source and entry['piece_sha256']==digest and entry['import_pass'] and str(p)==entry['command'][1],f'manifeste stock différent ({piece})')
        check(sha(p)==digest and p.stem.endswith(f'-{piece}'),f'SHA/role {piece}')
        result.append({'role':piece,'path':str(p),'sha256':digest,'source_sha256':source})
    return result


def oracle(folder,first):
    proof=next(w for w in json.loads(oracle_manifest.read_text())['windows'] if w['first']==first)
    check(proof['model_sha256']==model_sha,'oracle autre poids')
    for file,q in proof['files'].items():
        p=folder/file;check(p.stat().st_size==q['bytes'] and sha(p)==q['sha256'],f'oracle modifié: {file}')
    return proof


def snapshot(path):
    s=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,clocks.sm,memory.used','--format=csv'],text=True)
    check(uuid in s and '620.70.06' in s,'RTX/pilote');path.write_text(s)
    return next(csv.DictReader(s.splitlines(),skipinitialspace=True))


def stat(out,reference):
    a=np.fromfile(out,dtype='<f2').astype(np.float32);b=np.fromfile(reference,dtype='<f4')
    check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'taille/non-fini')
    d=(a-b).astype(np.float64);rms=float(np.sqrt(np.mean(d*d)));absd=np.abs(d);psnr=-20*np.log10(max(rms,1e-150))
    return {'count':int(a.size),'max_abs':float(absd.max()),'p99_abs':float(np.quantile(absd,.99)),'rms':rms,'psnr_db':float(psnr),'pass':bool(psnr>=52)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--fixtures',type=Path,default=fixture_root);p.add_argument('--first',type=int,choices=(2,13),default=13);p.add_argument('--cpu-record',action='store_true');a=p.parse_args()
    model=models();args=[v for m in model for v in (m['path'],m['sha256'])]
    for shader,digest in shader_hashes.items():check(sha(glue/shader)==digest,'SPIR-V différent')
    # Revalider l'identité de l'entrée réelle et les deux oracles avant toute GPU.
    proof=oracle(a.fixtures,a.first);exe=job/'window';check(sha(exe)==window_sha,'binaire fenêtre modifié');argv=[str(exe),'plan',*args]
    if not a.local_authorized:
        process=subprocess.run(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
        if a.cpu_record:
            (job/'cpu-plan.log').write_text(process.stdout)
            dump(job/'cpu-plan.json',{'returncode':process.returncode,'command':argv,'models':model,'shader_hashes':shader_hashes,'oracle_fixture':proof,'binary_sha256':window_sha,'gpu':False})
        print(process.stdout,end='');check(process.returncode==0,'abaissement CPU refusé')
        print('CPU PASS : cinq pièces stock, 8 modules GLSL, fixture et oracles SHA, binaire',sha(exe));raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sortie neuve locale')
    out=a.out.resolve();prefix=f'first{a.first:03}'
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();snapshot(out/'gpu-before.csv');dump(out/'contract.json',{'models':model,'shader_hashes':shader_hashes,'oracle_fixture':proof,'binary_sha256':sha(exe),'psnr_min_db':52})
        try:
            # Conserver seulement les sorties brutes de la fenêtre en RAM pour diagnostic ; cache éphémère séparé.
            raw_dir=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='kirari-tfix-vkwindow-output.'));n=raw_dir/'net.f16';r=raw_dir/'rgb.f16'
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-tfix-vkwindow-cache.') as t:
                t=Path(t)
                argv=[str(exe),'run',str(glue),str(t/'cache'),str(a.fixtures/f'{prefix}.rgb.f16'),str(n),str(r),*args];dump(out/'command.json',argv)
                env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                     'XDG_CACHE_HOME':str(t/'xdg-cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                with (out/'run.log').open('w') as f:
                    try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180).returncode
                    except subprocess.TimeoutExpired:code=124;f.write('\nTIMEOUT 180s\n')
                result={'returncode':code,'complete':False,'timing':False,'output_ram':str(raw_dir),'outputs':{}}
                for name,path,ref in [('net',n,a.fixtures/f'{prefix}.net.ref.f32'),('rgb',r,a.fixtures/f'{prefix}.output.ref.f32')]:
                    if path.exists():result['outputs'][name]={'sha256':sha(path),**stat(path,ref)}
                result['complete']=bool(code==0 and len(result['outputs'])==2 and all(v['pass'] for v in result['outputs'].values()))
                dump(out/'summary.json',result);print(result,flush=True);check(result['complete'],'fenêtre refusée ou porte oracle 52 dB non passée')
        finally:snapshot(out/'gpu-after.csv')
