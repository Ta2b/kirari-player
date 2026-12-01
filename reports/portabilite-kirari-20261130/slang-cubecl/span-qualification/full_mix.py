#!/usr/bin/env python3
"""Preflight CPU par défaut, une cellule qualité SPAN sous réservation seulement."""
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

HERE=Path(__file__).resolve().parent
PORTABLE=HERE.parents[1]
ROOT=PORTABLE.parents[1]
FULL=PORTABLE/'span-full-vulkan'
ORACLE=Path('/dev/shm/kirari-portable-span-ncnn-v1')
STOCK=ROOT/'build/chantier-nvidia/lot0-span-release-abba/native.f32'
STOCK_SHA='cc34d3da068775f7afe4f9c6fc097a2d2d8902d163fb39b80e442de6a6a2c942'
PY=Path('/home/ta2b/.local/share/kirari-modelopt/venv/bin/python')
UUID='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
DRIVER='620.70.06'
SIZE=3*2160*3840*2


def need(ok,why):
    if not ok: raise RuntimeError(why)


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def preflight(quota=0, small=True):
    full=json.loads((FULL/'plan-v1.json').read_text());mix=json.loads((FULL/'mix-prepare-v3.json').read_text())
    fs=Path(full['scratch']);ms=Path(mix['scratch']);q=full['future_quality_command']
    rows=[(fs/'vkgraph-full',full['binary_sha256']),(fs/'vkgraph-full.cpp',full['derived_source_sha256']),
          (ms/'mix-vkgraph',mix['binary_sha256']),(ms/'vkgraph-full.cpp',mix['base_source_sha256']),
          (FULL/'mix_run.inc',mix['mix_source_sha256']),(Path(mix['artifact']),mix['artifact_sha256']),
          (Path(q[3]),full['source_sha256']),(Path(q[6]),full['image_sha256']),
          (ORACLE/'oracle.f32',full['oracle_sha256']),(STOCK,STOCK_SHA)]
    need(full['cpu_plan_exit']==0 and mix['strict_product_gate'] is True,'reçu préparé invalide')
    need(full['source_sha256']==mix['source_sha256'] and full['image_sha256']==mix['input_sha256'] and
         full['oracle_sha256']==mix['oracle_sha256'],'entrées différentes full/mix')
    files=[]
    for p,want in rows:
        got=sha(p);need(got==want,f'SHA différent: {p}')
        files.append({'file':str(p),'bytes':p.stat().st_size,'sha256':got})
    if small:
        for name in ('vertical-wino','gate-cat'):
            subprocess.run([PY,'-B',HERE.parent/'fp16'/name/'run_quality.py'],check=True)
    if quota:
        need(1<=quota<=768,'préflight RAM borné à 768 Mio')
        with tempfile.TemporaryFile(prefix='kirari-span-quota.',dir='/dev/shm') as f:
            os.posix_fallocate(f.fileno(),0,quota*1024*1024)
    record={'files':files,'small_preflight':small,'shm_free_bytes':shutil.disk_usage('/dev/shm').free,
            'shm_fallocate_verified_mib':quota,'gpu':False,'full_output_f16_bytes':SIZE,
            'remaining_output_bytes':sum(SIZE for p in [fs/'quality.f16',*(ms/c/'quality.f16' for c in ('base','mix4','mix8'))] if not p.exists())}
    return full,mix,record


def snapshot(out):
    cmd=['nvidia-smi','-i',UUID,'--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,clocks.sm,memory.used','--format=csv']
    text=subprocess.check_output(cmd,text=True);need(UUID in text and DRIVER in text,'RTX/pilote divergents');out.write_text(text)


def result_path(cell,public=False):return FULL/f'qualified-{"public-" if public and cell!="full" else ""}{cell}-quality-20261130.json'


def admitted(cell,public=False):
    d=json.loads(result_path(cell,public).read_text())
    return d['exploratory_guard']['passed'] if cell=='full' else d['external_guard_passed'] and d['strict_gate']['against_float'] and not d['strict_gate']['fallback']


def run_cell(cell,full,mix,pre,public=False,prep_path=None):
    out=HERE/f'{"public-" if public else ""}{cell}-quality-20261130';res=result_path(cell,public)
    need(not out.exists() and not res.exists(),'preuve déjà existe, aucun reroll')
    if cell!='full':need(admitted('full'),'témoin entier non admis')
    if cell in ('mix4','mix8'):need(admitted('base',public),'témoin cache strict non admis')
    fs=Path(full['scratch']);ms=Path(mix['scratch']);d=fs if cell=='full' else ms/cell
    raw=d/'quality.f16';cache=d/('fixed-cache' if cell=='full' else 'cache')
    need(not raw.exists() and not cache.exists(),'scratch/cache non neuf')
    argv=full['future_quality_command'] if cell=='full' else mix['future_commands_require_owner_gpu_authorization'][cell]['quality']
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for lock in (l1,l2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();d.mkdir(exist_ok=True);dump(out/'preflight.json',pre);dump(out/'command.json',argv)
        snapshot(out/'gpu-before.csv')
        env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
             'VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json','XDG_CACHE_HOME':str(d/'xdg-cache'),
             '__GL_SHADER_DISK_CACHE_PATH':str(d/'nv-cache'),'OPENBLAS_NUM_THREADS':'1'}
        log=d/'quality.log';need(not log.exists(),'journal déjà présent')
        report={'cell':cell,'quality_only':True,'complete':False,'exitcode':None}
        try:
            with log.open('x') as f:
                try:run=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180);report['exitcode']=run.returncode
                except subprocess.TimeoutExpired:report['exitcode']=124;f.write('\nTIMEOUT 180s\n')
            shutil.copy2(log,out/'quality.log');
            need(report['exitcode']==0,'cellule refusée / timeout: journal et scratch conservés')
            need(raw.exists() and raw.stat().st_size==SIZE,'sortie incomplète')
            report['output_sha256']=sha(raw)
            if cell=='full':
                need('PASS finite exact replay; resident shader program, 1 recording, reps=0' in log.read_text(),'rejeu/recording non attestés')
                analysis=[PY,'-B',FULL/'analyze.py','--scratch',fs,'--oracle-scratch',ORACLE,'--out',res]
            else:
                analysis=[PY,'-B',FULL/'mix_validate.py','--cell',cell,'--oracle-scratch',ORACLE,'--out',res]
                if public:analysis+=['--prepare-receipt',prep_path]
            with (out/'analysis.log').open('x') as f:subprocess.run(analysis,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
            report['analysis_sha256']=sha(res);report['complete']=bool(admitted(cell,public))
            need(report['complete'],'oracle refuse: aucun chrono')
            print(f'{cell} QUALITE PASS',flush=True)
        finally:
            dump(out/'summary.json',report);snapshot(out/'gpu-after.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--quota-mib',type=int,default=0)
    p.add_argument('--local-authorized',action='store_true');p.add_argument('--cell',choices=('full','base','mix4','mix8'))
    p.add_argument('--public-mix',action='store_true',help='relink CPU du vrai catalogue public attesté, jamais pour full')
    p.add_argument('--preflight-receipt',type=Path);a=p.parse_args()
    need(bool(a.cell)==a.local_authorized,'cellule exige réservation explicite')
    need(not a.public_mix or a.cell!='full','full témoin existant ne change pas de provenance')
    full,mix,record=preflight(max(a.quota_mib,128) if a.local_authorized else a.quota_mib,small=not a.local_authorized)
    prep_path=None
    if a.public_mix:
        prep_path=HERE/'mix-public-cpu-v3/mix-public-prepare-v1.json';public=json.loads(prep_path.read_text())
        need(public['artifact_sha256']==mix['artifact_sha256'] and public['source_sha256']==mix['source_sha256'] and public['strict_product_gate'], 'public mix entrée/garde différente')
        need(sha(Path(public['scratch'])/'mix-vkgraph')==public['binary_sha256'] and public['cpu_route_no_gpu'] and
             len(public['cpu_artifact_shader_check'])==2 and all(l.endswith('\tMATCH') for l in public['cpu_artifact_shader_check']), 'relink public non attesté')
        required=set(public['required_span_gate_shaders']);failed=set(public['unused_public_shaders_rejected_by_installed_validator'])
        need(len(required)==6 and not required&failed and len(public['public_shader_table'])==35,'fermeture validation publique')
        for r in public['public_shader_table']:
            need(sha(prep_path.parent/'spv'/(r['name']+'.spv'))==r['public_sha256'] and (not r['required_span_gate'] or r['spirv_val_exit']==0),'module public changé')
        record['public_mix_receipt_sha256']=sha(prep_path);record['public_mix_binary_sha256']=public['binary_sha256'];mix=public
    if a.preflight_receipt:
        need(a.preflight_receipt.resolve().parent==HERE and not a.preflight_receipt.exists(),'reçu CPU neuf local');dump(a.preflight_receipt,record)
    print('CPU preflight SHA PASS; quota Mio',record['shm_fallocate_verified_mib'],flush=True)
    if a.local_authorized:run_cell(a.cell,full,mix,record,a.public_mix,prep_path)


if __name__=='__main__':main()
