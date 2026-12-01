"""Essaie les refus ou l'annulation du vrai backend GMFSS, sans ouvrir le lecteur."""
import sys

if sys.argv[1:] not in (["--local-authorized"], ["--local-authorized", "--cancel-only"],
                       ["--local-authorized", "--inspector-only"]):
    raise SystemExit("Exécution privée non autorisée")
cancel = '--cancel-only' in sys.argv
inspector = '--inspector-only' in sys.argv

import fcntl,json,os,shutil,signal,subprocess,tempfile,time
from pathlib import Path
sys.path.insert(0,'reports/nvidia-stack-upgrade-20261130')
import run_gmfss_canaries as v
p=v.UP/'gmfss-seeded-builder-probe'
stage=p/'stage'
out=p/('cancel-suite-exact-v2' if cancel else 'inspector-suite-exact' if inspector else 'refusal-suite-exact')
challenger=v.UP/'gmfss-wheel-cold-avg32-b/final.engine'
challenger_sha='865019ff380766541fd06e51b1f62df190dc173a4285e67d669ca9da1cf91065'
key='aji-v3-a3f258d9b22face054bb4eb412404414d967c6d1a160e101b08c97517cab5c72.engine'
candidate=json.loads((p/'build-proof.json').read_text())
seed=v.PRIOR/'trt115/warm.cache'
seed_sha='847dfd767c9dcb097cd8162a18c7c5bf7057c82bbce9f5ef93dc483495df30b4'
for f,expected in ((stage/'kirari_backend_tensorrt.so',candidate['module_sha256']),
                   (stage/'libnvinfer.so.11','cb9bfff609c289d349c4782dedd16d38f4bb5417c444c62acba45ba80fb99268'),
                   (stage/'trtexec','af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85'),
                   (seed,seed_sha),(v.MODEL,v.FIXED[v.MODEL])):
    v.require(v.sha(f)==expected,f'Empreinte modifiée : {f}')
v.require(not (stage/'prebuilt').exists(),'Présence d’un bundle')
if inspector:
    v.require(v.sha(challenger)==challenger_sha,'Plan de contraste changé')
with open('/run/user/1000/kirari-banc-zml-1000.lock','rb') as l1,(v.CAMPAIGN/'rtx.lock').open('rb') as l2:
 with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-gmfss-refus-') as ram:
    for lk in (l1,l2): fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for proc in ('kirari','trtexec','nvcc','nsys','ncu'):
        v.require(subprocess.run(['pgrep','-x',proc],stdout=subprocess.DEVNULL).returncode==1,f'Charge active : {proc}')
    out.mkdir()
    v.dump(out/'identity.json',{'module':candidate['module_sha256'],'timing_seed':seed_sha,
                               'model':v.FIXED[v.MODEL]})
    ram=Path(ram)
    exe=ram/'refuse'
    src=v.HERE/'gmfss-seeded-builder/test_backend_refusal.cpp'
    comp=['/usr/bin/c++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',
          '-DKIRARI_BOUNDARY_HASH=0xf0c8ed2b280f0543ULL','-I',str(v.UP/'src/src'),str(src),'-ldl','-o',str(exe)]
    v.run(out,'compile',comp,deadline=30)
    ans={}
    cases=('cancel-during-build',) if cancel else ('wrong-inspector',) if inspector else ('cache-only','missing-seed','bad-seed')
    for name in cases:
        cache=ram/name
        cache.mkdir()
        staged_seed=cache/'gmfss-fusion115-qualified.timing-seed'
        if name=='cache-only' or cancel:
            shutil.copyfile(seed,staged_seed)
        if name=='bad-seed':
            raw=bytearray(seed.read_bytes())
            raw[0]^=1
            staged_seed.write_bytes(raw)
        if inspector:
            # Cache d'essai seul : digest valide, mais tactiques d'une autre construction réelle.
            shutil.copyfile(challenger,cache/key)
            (cache/(key+'.sha256')).write_text(challenger_sha+'\n')
        env=dict(os.environ,LD_LIBRARY_PATH=str(stage),LD_DEBUG='libs',LD_DEBUG_OUTPUT=str(out/f'{name}.loader'))
        env.pop('LD_PRELOAD',None)
        argv=[exe,stage/'kirari_backend_tensorrt.so',cache,v.MODEL,name]
        v.dump(out/f'{name}.argv.json',[str(x) for x in argv])
        began=time.monotonic()
        with (out/f'{name}.log').open('wb') as f:
            with subprocess.Popen(argv,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True) as res:
                try:
                    res.wait(timeout=45 if cancel else 12)
                except subprocess.TimeoutExpired:
                    os.killpg(res.pid,signal.SIGKILL)
                    res.wait(timeout=3)
                    raise
        v.dump(out/f'{name}.exit.json',{'status':res.returncode,'seconds':time.monotonic()-began})
        v.require(res.returncode==0,f'{name} en échec : {out}/{name}.log')
        children='\n'.join(p.read_text(errors='replace') for p in out.glob(f'{name}.loader.*'))
        launched='initialize program: '+str(stage/'trtexec')
        v.require(children.count(launched)==int(cancel),'Nombre de chargements constructeur inattendu')
        if cancel:
            build_log,=cache.glob('*.build.log')
            log=build_log.read_text()
            v.require(log.count('&&&& RUNNING TensorRT.trtexec [TensorRT v110500] [b63]')==1
                      and '--errorOnTimingCacheMiss' in log and 'Finished parsing network model' in log
                      and 'construction annulée' in log and '&&&& PASSED' not in log,
                      'Annulation du vrai constructeur non prouvée')
            v.require(v.sha(staged_seed)==seed_sha,'Semence privée modifiée')
            v.require(subprocess.run(['pgrep','-x','trtexec'],stdout=subprocess.DEVNULL).returncode==1,
                      'Constructeur encore actif après le retour')
            shutil.copyfile(build_log,out/'cancelled-builder.log')
        if inspector:
            v.require(v.sha(cache/key)==challenger_sha and v.sha(challenger)==challenger_sha,
                      'Le plan de contraste a été remplacé')
            v.dump(out/'wrong-inspector-fixture.json',{'cache_key':key,'engine_sha256':challenger_sha})
        ans[name]={'refused':True,'builder_launches':int(cancel),'build_logs':int(cancel),
                   'plans_published':0,'seconds':time.monotonic()-began}
    v.dump(out/'result.json',ans)
    print(json.dumps(ans,indent=2))
