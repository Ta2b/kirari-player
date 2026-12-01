"""OFF→S1 chaud : app diagnostic levels identique, libs RC11 publiques, no-shot-cuts deux bras."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
old=job.parent/'backend-private-corrected-v1'
sys.path.insert(0,str(old))
import qualify_combined_reader as c
import qualify_reader as q


def preflight():
    rec=json.loads((job/'public-libs-stage-receipt.json').read_text())
    q.check(not rec['gpu'] and not rec['stages']['public-off']['can_enable_tfix'] and
            rec['stages']['levels-diagnostic']['can_enable_tfix'],'route publique/diagnostic incohérente')
    stage=rec['stages']['levels-diagnostic'];program=Path(stage['bin']['path']);module=Path(stage['module']['path'])
    executable_source=json.loads((job/'relink-receipt.json').read_text())['outputs']
    q.check(q.sha(program)==stage['bin']['sha256']==executable_source['kirari-tfix-vk-diagnostic']['sha256'] and
            q.sha(module)==stage['module']['sha256']==executable_source['kirari_backend_vulkan.so']['sha256'],
            'binaires privés stages modifiés')
    for k,v in rec['public_assets'].items():
        q.check(q.sha(v['path'])==v['sha256'],'actif public modifié')
        if k in ('kirari','kirari_backend_vulkan.so','BUILD_INFO.txt','LICENSE','LISEZMOI.txt','THIRD_PARTY_NOTICES.md'):continue
        q.check((program.parent/k).is_file() and q.sha(program.parent/k)==v['sha256'],'actif public privé différent')
    _,contract=c.preflight(seed_compilation=True)
    q.check(contract['guards']==c.GUARDS and len(contract['seed_plans'])==7,'garde/7 plans')
    # S1 uniquement, cache tuned issu no-SPAN corrigé exact. Le patch levels garde les clés S1 ;
    # aucune importation des plans fixed S2/S3 dans le namespace tuned du lecteur.
    q.check(all('private3-tuned' in n and 'temporalfix_s1_' in n for n in contract['seed_plans'] if 'temporalfix' in n),
            'plans TFix mauvais namespace/niveau')
    contract.update(module=q.sha(module),reader=q.sha(program),program=str(program),stage=str(program.parent),
                    public_lib_dir=str(Path(stage['assets'])/'lib'),public_stage_receipt_sha256=q.sha(job/'public-libs-stage-receipt.json'),
                    no_shot_cuts=True,phases=['off','on-s1'],seconds=6,cap_per_phase_s=90,
                    scope='fonctionnel uniquement, mêmes libs et binaire diagnostic, 6s PTS220, deux bras --no-shot-cuts')
    return contract


def gpu(out,contract):
    q.check(out.parent==job and not out.exists() and shutil.disk_usage(up).free>1024**3,'sortie/espace privé')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();q.dump(out/'contract.json',contract);q.graphics_preflight(out);q.snapshot(out/'gpu-before.csv')
        scratch=Path(tempfile.mkdtemp(dir=up,prefix='kirari-tfix-publiclibs.'))
        q.dump(out/'scratch.json',{'path':str(scratch),'budget_bytes':c.SCRATCH_BUDGET})
        env=q.player_environment(scratch);cache=Path(env['XDG_CACHE_HOME'])/'kirari/engines'
        program=Path(contract['program']);assets=program.parent
        for name,info in contract['seed_plans'].items():
            dest=cache/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(info['path'],dest)
        plans={name:{k:i[k] for k in ('sha256','bytes')} for name,i in contract['seed_plans'].items()}
        q.check(q.plans(cache)==plans,'copie SHA plans')
        for name,info in contract['compilation_cache'].items():
            dest=Path(env['XDG_CACHE_HOME'])/name;dest.parent.mkdir(parents=True,exist_ok=True)
            q.check(not dest.exists(),'cache compilation existe');shutil.copyfile(info['path'],dest)
            q.check(q.sha(dest)==info['sha256'] and dest.stat().st_size==info['bytes'],'copie SHA compilation')
        q.dump(out/'identity.json',{'plans_before':plans,'program_sha256':q.sha(program),'scratch_bytes':c.scratch_bound(scratch)})
        result={}
        try:
            for label,enabled in (('off',False),('on-s1',True)):
                folder=scratch/f'settings-{label}';c.settings(folder,enabled)
                runenv={k:v for k,v in env.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')}
                if enabled:runenv['KIRARI_AB_TFIX_VK_PRIVATE']='1'
                runenv.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                              LD_LIBRARY_PATH=contract['public_lib_dir'],SDL_VIDEODRIVER='wayland')
                argv=[str(program),'play',str(q.SOURCE),'--debug','--mute','--no-resume','--present=wayland','--window=1280x720',
                      '--seconds=6','--start=220','--work-height=1080','--sdr','--motion=rife','--no-span-native','--no-scene-map',
                      '--no-shot-cuts','--rife=2',*[flag+str(assets/i['relative']) for flag,i in contract['models'].items()],
                      f'--data-dir={folder}',f'--stats={out/label}.tsv']
                q.dump(out/f'{label}.command.json',{'argv':argv,'private_opt_in':enabled,'ld_library_path':runenv['LD_LIBRARY_PATH'],
                                                  'plans_before':q.plans(cache)})
                (out/f'{label}.play.toml').write_text((folder/'play.toml').read_text())
                c.play_disk_bounded(argv,out/f'{label}.log',runenv,scratch)
                log=(out/f'{label}.log').read_text(errors='strict')
                q.check('pré-analyse des plans :' not in log,'pré-analyse indépendante encore active')
                row=c.validate(out,label,enabled)
                q.check(q.plans(cache)==plans,'cache chaud modifié/reconstruit')
                row['plans_unchanged']=True;row['scratch_bytes']=c.scratch_bound(scratch)
                q.dump(out/f'{label}.result.json',row);result[label]=row
                print(label,row['presentation']['fresh'],'images neuves, feedback',row['presentation']['coverage'],flush=True)
            q.dump(out/'result.json',{'complete':True,'results':result,'scope':contract['scope']})
        finally:q.snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();contract=preflight()
    if a.local_authorized:gpu(a.out.resolve(),contract)
    else:q.dump(a.out.resolve(),contract);print('CPU PASS: libs publiques exactes, diagnostic levels, OFF→S1 tuned chaud seulement; aucun GPU')
