"""Fenêtre TemporalFix S1 stock demi-1080p, import CPU par défaut, RTX seulement sur créneau."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

job=Path(__file__).resolve().parent
root=job.parents[4]
glue=job
portable=job.parents[2]
sys.path.insert(0,str(portable))
from tfix_portable_import import manifests

fixture_root=Path('/tmp/kirari-tfix-window-n2.lA0mNq/fixtures')
oracle_manifest=root/'reports/tfix-window-n2-20261130/fixture-manifest.json'
uuid='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
model_sha='90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f'
order=['encode','bloc0','bloc1','bloc2','conf']
window_sha='7a5ba3b1ab7097db2f83facef5230a961141ea17ceaebb70c9ccc2c1b95c318f'
shader_hashes={
    'tfix_pool.spv':'feb07341d3569b2a6d3e6d5c3465f4ed7d79433440a58dd050b5f17864eefe89',
    'tfix_pyramid.spv':'6c5db9645f59a10b24ae30c93ccc4f2de51cf047e0da8f32712c773827ace25d',
    'tfix_first.spv':'892a3e9c226f1d3f2fab9c75abcf12bac02189a04e2e5247d40e0b1afaecc635',
    'tfix_flow.spv':'4b836ed6c36e7c0beb81f29304e33eb1d29fa42e30ee3902a2f543e484808ebb',
    'tfix_glue.spv':'7900e6f14409d6906e7c32816e3530772b7ce5aecfdd83c2c031d3d8f4d3bd6b',
    'tfix_conf_full.spv':'cc43263c60ae641f3b1c89c79af496872a9061e1879f4d6ed5562de98f9759da',
    'tfix_conf.spv':'5f6c5f8dde1aa96697024ea6762ed7595067083526d44e7f97638d1823dad9df',
    'tfix_blend.spv':'64c04be147b89ca26e972188dbfa3d4de8567d9c4f9ee87f8a7e72faa8d45088',
    'tfix_half_out.spv':'90da2decf4fb0d322ce53bc386ba5a50d26cb391c2b260ad834c2a6d8418f323'}


def check(ok,why):
    if not ok:raise RuntimeError(why)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')


def glue_contract():
    reports={}
    for name,count in [('host-ratio-prototype',8),('materialized-flow-prototype',36),('rne-final-prototype',48)]:
        p=job.parent/name/'gpu-quality-v1/summary.json';r=json.loads(p.read_text())
        check(r['complete'] and len(r['records'])==count and all(row['exact'] for row in r['records']),'porte de colle non admise')
        reports[name]={'sha256':sha(p),'cases_exact':count}
    mapping={'tfix_pool.spv':'host-ratio-prototype','tfix_first.spv':'materialized-flow-prototype',
             'tfix_flow.spv':'materialized-flow-prototype','tfix_glue.spv':'materialized-flow-prototype',
             'tfix_conf_full.spv':'rne-final-prototype','tfix_conf.spv':'rne-final-prototype',
             'tfix_blend.spv':'rne-final-prototype','tfix_half_out.spv':'rne-final-prototype'}
    for name,directory in mapping.items():check(sha(job.parent/directory/name)==shader_hashes[name],'shader qualifié non identique')
    shader=subprocess.check_output(['spirv-dis',str(job/'tfix_pyramid.spv')],text=True)
    ops=set(re.findall(r'(%\d+) = OpF(?:Add|Mul|Sub) ',shader));precise=set(re.findall(r'OpDecorate (%\d+) NoContraction',shader))
    check('OpFDiv' not in shader and len(ops)==21 and ops<=precise and 'OpMemberDecorate %Shape 8 Offset 32' in shader and
          'ArrayStride 4' in shader and re.findall(r'OpCapability (\w+)',shader)==['Shader'],'contrat shape/ratios SPIR-V différent')
    subprocess.run(['spirv-val','--target-env','vulkan1.2',str(job/'tfix_pyramid.spv')],check=True)
    bits=[int((np.float32(n)/np.float32((n+s-1)//s)).view(np.uint32)) for s in (8,4,2) for n in (960,540)]
    return {'micro_receipts':reports,'pyramid_shape_words':14,'ratio_tail_offset_bytes':32,'ratio_u32':bits,'flow_barrier_required':True}


def check_ratio_log(text,contract):
    rows=re.findall(r'^host_ratio_bits ((?:\d+ ?)+)$',text,re.MULTILINE)
    check(len(rows)==1 and list(map(int,rows[0].split()))==contract['ratio_u32'],'ratios CPU shape non attestés')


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
    model=models();args=[v for m in model for v in (m['path'],m['sha256'])];glue_proof=glue_contract()
    for shader,digest in shader_hashes.items():check(sha(glue/shader)==digest,'SPIR-V différent')
    # Revalider l'identité de l'entrée réelle et les deux oracles avant toute GPU.
    proof=oracle(a.fixtures,a.first);exe=job/'window';check(sha(exe)==window_sha,'binaire fenêtre modifié');argv=[str(exe),'plan',*args]
    if not a.local_authorized:
        process=subprocess.run(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
        if a.cpu_record:
            (job/f'cpu-plan-{a.first:03}.log').write_text(process.stdout)
            dump(job/f'cpu-plan-{a.first:03}.json',{'returncode':process.returncode,'command':argv,'models':model,'shader_hashes':shader_hashes,'oracle_fixture':proof,'binary_sha256':window_sha,'glue_contract':glue_proof,'gpu':False})
        print(process.stdout,end='');check(process.returncode==0,'abaissement CPU refusé');check_ratio_log(process.stdout,glue_proof)
        print('CPU PASS : cinq pièces stock, 9 modules GLSL, trois portes exactes, fixture et oracles SHA, binaire',sha(exe));raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sortie neuve locale')
    out=a.out.resolve();prefix=f'first{a.first:03}'
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();snapshot(out/'gpu-before.csv');dump(out/'contract.json',{'models':model,'shader_hashes':shader_hashes,'oracle_fixture':proof,'binary_sha256':sha(exe),'psnr_min_db':52,'glue_contract':glue_proof})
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
                log=(out/'run.log').read_text(errors='replace');observed=re.findall(r'^PASS flow materialized level=(\d+) barrier=(\d+)$',log,re.MULTILINE)
                barrier_ok=([int(l) for l,_ in observed]==[1,2] and all(int(b)>0 for _,b in observed))
                result={'returncode':code,'complete':False,'timing':False,'output_ram':str(raw_dir),'outputs':{},'flow_barriers':observed,'flow_barrier_pass':barrier_ok}
                if code==0:check_ratio_log(log,glue_proof)
                for name,path,ref in [('net',n,a.fixtures/f'{prefix}.net.ref.f32'),('rgb',r,a.fixtures/f'{prefix}.output.ref.f32')]:
                    if path.exists():result['outputs'][name]={'sha256':sha(path),**stat(path,ref)}
                result['complete']=bool(code==0 and barrier_ok and len(result['outputs'])==2 and all(v['pass'] for v in result['outputs'].values()))
                dump(out/'summary.json',result);print(result,flush=True);check(result['complete'],'fenêtre refusée ou porte oracle 52 dB non passée')
        finally:snapshot(out/'gpu-after.csv')
