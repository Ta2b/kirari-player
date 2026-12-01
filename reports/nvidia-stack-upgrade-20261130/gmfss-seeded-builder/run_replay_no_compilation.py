"""Rejoue un cache privé déjà connu, avec le cache de compilation désactivé.

Ne produit pas une semence publiable et ne remplace aucune installation.
"""
import sys

if sys.argv[1:] != ["--local-authorized"]:
    raise SystemExit("Exécution privée non autorisée")

from pathlib import Path
import fcntl, json, shutil, subprocess, tempfile
sys.path.insert(0,"reports/nvidia-stack-upgrade-20261130")
import run_gmfss_canaries as v
v.require(shutil.disk_usage('/dev/shm').free >= 512*1024**2,'Réserve temporaire RAM insuffisante')
exact = v.UP / 'gmfss-wheel-seeded-strict'
inspect_at = v.UP / 'gmfss-avg32-context-inspector'
cli = v.RUNTIME['115'] / 'trtexec'
seed = v.PRIOR / 'trt115/warm.cache'
outputs = v.read_shas(exact / 'output.sha256')
tests = dict(v.FIXED)
tests.update(v.read_shas(exact / 'runtime.sha256'))
tests.update(v.read_shas(inspect_at / 'compile.sha256'))
tests.update(outputs)
tests.update({seed:'847dfd767c9dcb097cd8162a18c7c5bf7057c82bbce9f5ef93dc483495df30b4',
              cli:'af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85',
              v.PRIOR / 'oracle/out.f32':'69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca',
              v.PRIOR / 'oracle/out-trt113.f16':v.BASE_OUTPUT})
oracle = json.loads((v.PRIOR / 'oracle/oracle.json').read_text())
v.require(len(oracle['inputs'])==9,'Contrat des entrées différent')
tests.update({v.PRIOR/'fusion-inputs'/f'{k}.f16':item['sha256'] for k,item in oracle['inputs'].items()})
for path, sha in tests.items():
    v.require(v.sha(path)==sha, f'Empreinte incorrecte : {path}')
out = v.UP / 'gmfss-seed-no-compilation-replay-20261130'
with open('/run/user/1000/kirari-banc-zml-1000.lock','rb') as lk1, (v.CAMPAIGN/'rtx.lock').open('rb') as lk2:
    for lk in (lk1, lk2):
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for proc in ('kirari','trtexec','nsys','ncu','nvcc'):
        v.require(subprocess.run(['pgrep','-x',proc],stdout=subprocess.DEVNULL).returncode==1,f'Processus en cours : {proc}')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,compute_cap,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
    v.require(gpu.startswith('NVIDIA GeForce RTX 4070 Ti, 8.9,'),'Autre carte')
    out.mkdir()
    v.dump(out/'proof.json',{'gpu':gpu,'inputs':{str(p):h for p,h in tests.items()},'diagnostic_seed_not_distributable':True,
                             'initial_plan_absent':True,'build_count':1,'disable_compilation_cache':True,
                             'trusted_legacy_seed_input_not_sanitized':True})
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-gmfss-seed-one-') as ram:
        ram=Path(ram)
        plan, timing, layers, y = [ram/n for n in ('new.engine','timing.cache','new.layers.json','new.f16')]
        shutil.copyfile(seed,timing)
        v.require(v.sha(timing)==tests[seed] and not plan.exists(),'Départ non reproductible')
        v.run(out,'build',[cli,f'--onnx={v.MODEL}','--device=0','--stronglyTyped','--skipInference',
                           '--tilingOptimizationLevel=0','--profilingVerbosity=detailed','--errorOnTimingCacheMiss','--noCompilationCache',
                           f'--timingCacheFile={timing}',f'--saveEngine={plan}',f'--exportLayerInfo={layers}'],'115',deadline=35)
        v.require(0<plan.stat().st_size<=64*1024**2,'Taille du plan non qualifiée')
        v.require(v.sha(seed)==tests[seed],'Semence originale modifiée')
        v.require(json.loads(layers.read_text())==json.loads((exact/'final.layers.json').read_text()),'Inspector de construction différent')
        v.run(out,'context',[inspect_at/'inspect',plan],'115',deadline=12)
        v.require(v.sha(out/'context.log')=='8220f07aeca185dd1d2d36c348d9b7c911c38e7e36d4f9e281937ae9461993b9','Inspector de session différent')
        v.infer(out,'infer',plan,v.PRIOR/'fusion-inputs',y,'115')
        v.run(out,'compare',[sys.executable,'-B',v.COMPARE,'--oracle',v.PRIOR/'oracle/out.f32',
                            '--baseline',v.PRIOR/'oracle/out-trt113.f16','--candidate',y,'--out',out/'compare.json'],deadline=15)
        r=json.loads((out/'compare.json').read_text())
        v.require(r['valid'],'Garde numérique indépendante rouge')
        ref_actual=next(h for p,h in outputs.items() if p.suffix=='.raw')
        build_text=(out/'build.log').read_text()
        v.require('Enable Compilation Cache: Disabled' in build_text,'Cache de compilation pas désactivé dans le journal officiel')
        d={'valid':True,'cache_sha256_after':v.sha(timing),'cache_bytes_after':timing.stat().st_size,
           'cache_unchanged':v.sha(timing)==tests[seed],'not_a_distribution_proof':True,'inspector_sha256':v.sha(out/'context.log'),'plan_sha256':v.sha(plan),
           'plan_bit_exact':v.sha(plan)==outputs[exact/'final.engine'],'output_sha256':v.sha(y),
           'output_bit_exact':v.sha(y)==ref_actual,'scores':r['candidate'],'temporary_plan_retained':False}
        v.dump(out/'result.json',d)
        print(json.dumps(d,indent=2))
