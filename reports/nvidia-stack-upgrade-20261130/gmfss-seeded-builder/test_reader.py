"""Ouvre trois secondes de GMFSS avec le prototype et vérifie le plan publié.

Lancer depuis la racine du dépôt, pour un essai local autorisé seulement.
"""
import sys

if sys.argv[1:] not in (["--local-authorized"], ["--local-authorized", "--cold"]):
    raise SystemExit("Exécution privée non autorisée")

from contextlib import ExitStack
from pathlib import Path
import fcntl,json,re,shutil,subprocess,tempfile,tomllib
sys.path.insert(0,"reports/nvidia-stack-upgrade-20261130")
import run_gmfss_canaries as v
sys.path.insert(0,str(v.ROOT/'tools/bench'))
from nvidia_prebuilt_e2e import player_environment,player_run
from nvidia_prebuilt_reuse import cache_identity
probe=v.UP/'gmfss-seeded-builder-probe'
source_run=v.UP/'gmfss-signed-reader'
stage=probe/'stage'
cold='--cold' in sys.argv
deadline=355 if cold else 85
out=probe/('gmfss-cold' if cold else 'gmfss-run')
real=v.UP/'cert-exact-stage/stage'
gold=json.loads((probe/'build-proof.json').read_text())
seed=v.PRIOR/'trt115/warm.cache'
seed_hash='847dfd767c9dcb097cd8162a18c7c5bf7057c82bbce9f5ef93dc483495df30b4'
local='aji-v3-a3f258d9b22face054bb4eb412404414d967c6d1a160e101b08c97517cab5c72.engine'
saved=json.loads((source_run/'warm.result.json').read_text())['cache_after']
stock=source_run/'profil/.cache/kirari'
v.require(shutil.disk_usage(v.UP).free>=int(2.5*1024**3)+48*1024**2,'Réserve disque insuffisante')
if cold:
    ram_kib=int(re.search(r'^MemAvailable:\s+(\d+) kB$',Path('/proc/meminfo').read_text(),re.M)[1])
    v.require(shutil.disk_usage('/dev/shm').free>=8*1024**3 and ram_kib>=10*1024**2,'Réserve RAM insuffisante')
v.require(len(saved)==4 and local in saved and v.sha(seed)==seed_hash and v.sha(stage/'kirari_backend_tensorrt.so')==gold['module_sha256'] and not (stage/'prebuilt').exists(),'Entrées du test différentes')
for a in ('kirari','kirari_backend_vulkan.so','trtexec','libnvinfer.so.11'):
    v.require(v.sha(stage/a)==v.sha(real/a),f'Stage {a} différent')
with ExitStack() as work, open('/run/user/1000/kirari-banc-zml-1000.lock','rb') as l1,(v.CAMPAIGN/'rtx.lock').open('rb') as l2:
    for lock in (l1,l2): fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for x in ('kirari','trtexec','nsys','ncu','nvcc'):
        v.require(subprocess.run(['pgrep','-x',x],stdout=subprocess.DEVNULL).returncode==1,f'Processus GPU actif : {x}')
    out.mkdir()
    profile=Path(work.enter_context(tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-gmfss-cold-'))) if cold else out
    env=player_environment(profile)
    env.pop('LD_PRELOAD',None)
    env.update(LD_LIBRARY_PATH=str(stage),LD_DEBUG='libs',LD_DEBUG_OUTPUT=str(out/'loader'))
    cache=Path(env['XDG_CACHE_HOME'])/'kirari'
    engines=cache/'engines'
    engines.mkdir(parents=True)
    if not cold:
        for name in ('modeles','shaders.cache'):
            subprocess.run(['cp','-a','--reflink=always',stock/name,cache/name],check=True,timeout=15)
        for name in saved:
            if name==local: continue
            for filename in (name,name+'.sha256'):
                subprocess.run(['cp','-a','--reflink=always',stock/'engines'/filename,engines/filename],check=True,timeout=10)
    before=cache_identity(engines)
    v.require(before==({} if cold else {k:tuple(x) for k,x in saved.items() if k!=local}),'Plans initiaux différents')
    aux_seed=engines/'gmfss-fusion115-qualified.timing-seed'
    shutil.copyfile(seed,aux_seed)
    v.require(v.sha(aux_seed)==seed_hash and not (engines/local).exists(),'Plan fusion déjà présent ou semence différente')
    settings=out/'settings'
    shutil.copytree(source_run/'settings-warm',settings)
    conf=tomllib.loads((settings/'play.toml').read_text())
    v.require(conf['grade']['enabled'] is False,'Le grade est actif')
    argv=json.loads((source_run/'warm.command.json').read_text())
    argv.remove('--trt-cache-only')
    argv[0]=str(stage/'kirari')
    for prefix,p in {'--rife-model=':stage/'models/rife/rife_v4.22_lite.onnx','--gmfss-dir=':stage/'models/rife','--data-dir=':settings,
                     '--stats=':out/'player.tsv','--bench-out=':out/'player.toml'}.items():
        [idx]=[i for i,z in enumerate(argv) if z.startswith(prefix)]
        argv[idx]=f'{prefix}{p}'
    v.require('--seconds=3' in argv and not (stage/'prebuilt').exists(),'Recette différente')
    v.dump(out/'command.json',{'argv':argv,'input_plans':before,'seed_sha256':seed_hash,
                               'timeout_s':deadline,'cold':cold,'profile_root':str(profile)})
    try:
        player_run(argv,out/'player.log',deadline,env)
    finally:
        if cold:
            for name in saved:
                for suffix in ('.build.log','.layers.json','.sha256'):
                    path=engines/(name+suffix)
                    if path.is_file() and path.stat().st_size<=4*1024**2:
                        shutil.copyfile(path,out/path.name)
    log=(out/'player.log').read_text()
    after=cache_identity(engines)
    v.require(set(after)==set(saved) and (cold or {k:x for k,x in after.items() if k!=local}==before),
              'Plans produits ou auxiliaires différents')
    v.require(v.sha(aux_seed)==seed_hash and v.sha(stage/'kirari_backend_tensorrt.so')==gold['module_sha256'],'Entrées modifiées par le lancement')
    made=re.findall(r'construction de (aji-v3-[0-9a-f]{64}\.engine)',log)
    v.require(len(made)==(4 if cold else 1) and set(made)==(set(saved) if cold else {local}) and
              'GMFSS union : à chaque instant en 1920x1080' in log and all(s not in log for s in
              ('nouvel essai sans lui','RIFE à la place','lecture sans elle','plan préconstruit','tactiques du plan certifié différentes')),
              'Construction ou lecture inattendue')
    build_log=(engines/(local+'.build.log')).read_text()
    v.require('errorOnTimingCacheMiss' in build_log and build_log.count('Engine built in')==1,'Le constructeur n’a pas attesté une unique sérialisation stricte')
    summary=tomllib.loads((out/'player.toml').read_text())
    v.require(summary['engine'].lower()=='tensorrt' and summary['work_height']==1080 and summary['new_frames']>=60,'Pas de lecture GMFSS stable')
    mods=[ln.split('calling init:',1)[1].strip() for p in out.glob('loader.*') for ln in p.read_text(errors='replace').splitlines()
          if 'calling init:' in ln and ln.rstrip().endswith('/kirari_backend_tensorrt.so')]
    v.require(mods and all(s==str(stage/'kirari_backend_tensorrt.so') for s in mods),'Module prototype non attesté')
    oracle=v.PRIOR/'oracle'
    v.require(v.sha(oracle/'out.f32')=='69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca' and
              v.sha(oracle/'out-trt113.f16')==v.BASE_OUTPUT,'Oracles modifiés')
    pin=json.loads((oracle/'oracle.json').read_text())['inputs']
    v.require(len(pin)==9 and all(v.sha(v.PRIOR/'fusion-inputs'/f'{n}.f16')==x['sha256'] for n,x in pin.items()),'Entrées de fusion différentes')
    for p in (v.PRIOR/'trt_fusion_run-115',v.COMPARE): v.require(v.sha(p)==v.FIXED[p],'Outil de parité modifié')
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-gmfss-interne-oracle-') as tmp:
        actual=Path(tmp)/'out.f16'
        v.infer(out,'oracle-inference',engines/local,v.PRIOR/'fusion-inputs',actual,'115')
        v.run(out,'oracle-compare',[sys.executable,'-B',v.COMPARE,'--oracle',oracle/'out.f32','--baseline',oracle/'out-trt113.f16',
                                  '--candidate',actual,'--out',out/'compare.json'],deadline=15)
        comparison=json.loads((out/'compare.json').read_text())
        v.require(comparison['valid'],'Parité numérique hors garde')
        out_sha=v.sha(actual)
    v.dump(out/'result.json',{'requested_fusion_absent_before_open':True,'qualified_seed_sha256':seed_hash,
                            'single_strict_build':True,'product_prototype_module_sha256':gold['module_sha256'],
                            'plan':after[local],'numerical_output_sha256':out_sha,'scores':comparison['candidate'],
                            'gmfss_pure':True,'new_frames':summary['new_frames'],'presents':summary['presents'],
                            'dropped':summary['dropped'],'unmodified_auxiliary_plans':0 if cold else 3,
                            'cold':cold,'published_plans':after,'private_prototype':True})
    print((out/'result.json').read_text())
