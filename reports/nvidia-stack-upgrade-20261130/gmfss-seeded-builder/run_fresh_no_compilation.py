"""Une génération GMFSS privée, cache initial absent et compilation désactivée.

S'arrête sur un Inspector différent : ne retente pas de construire.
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
outputs = v.read_shas(exact / 'output.sha256')
tests = dict(v.FIXED)
tests.update(v.read_shas(exact / 'runtime.sha256'))
tests.update(v.read_shas(inspect_at / 'compile.sha256'))
tests.update(outputs)
tests.update({cli:'af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85',
              v.PRIOR / 'oracle/out.f32':'69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca',
              v.PRIOR / 'oracle/out-trt113.f16':v.BASE_OUTPUT})
oracle = json.loads((v.PRIOR / 'oracle/oracle.json').read_text())
v.require(len(oracle['inputs'])==9,'Contrat des entrées différent')
tests.update({v.PRIOR/'fusion-inputs'/f'{k}.f16':item['sha256'] for k,item in oracle['inputs'].items()})
for path, sha in tests.items():
    v.require(v.sha(path)==sha, f'Empreinte incorrecte : {path}')
out = v.UP / 'gmfss-fresh-no-compilation-20261130'
with open('/run/user/1000/kirari-banc-zml-1000.lock','rb') as lk1, (v.CAMPAIGN/'rtx.lock').open('rb') as lk2:
    for lk in (lk1, lk2):
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for proc in ('kirari','trtexec','nsys','ncu','nvcc'):
        v.require(subprocess.run(['pgrep','-x',proc],stdout=subprocess.DEVNULL).returncode==1,f'Processus en cours : {proc}')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,compute_cap,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
    v.require(gpu.startswith('NVIDIA GeForce RTX 4070 Ti, 8.9,'),'Autre carte')
    out.mkdir()
    v.dump(out/'proof.json',{'gpu':gpu,'inputs':{str(p):h for p,h in tests.items()},'diagnostic_seed_not_distributable':True,
                             'initial_plan_absent':True,'initial_timing_cache_absent':True,'fresh_trials':1})
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-gmfss-seed-one-') as ram:
        ram=Path(ram)
        plan, timing, layers, y = [ram/n for n in ('new.engine','timing.cache','new.layers.json','new.f16')]
        v.require(not timing.exists() and not plan.exists(),'Candidat pas réellement à froid')
        base=[cli,f'--onnx={v.MODEL}','--device=0','--stronglyTyped','--skipInference',
              '--tilingOptimizationLevel=0','--profilingVerbosity=detailed','--noCompilationCache',
              f'--timingCacheFile={timing}']
        v.run(out,'fresh',[*base,f'--exportLayerInfo={layers}'],'115',deadline=260)
        v.require('Enable Compilation Cache: Disabled' in (out/'fresh.log').read_text(),'Compilation pas désactivée')
        v.require(0<timing.stat().st_size<=4*1024**2 and not plan.exists(),'Cache absent/hors borne ou plan froid inattendu')
        a=json.loads((exact/'final.layers.json').read_text())
        b=json.loads(layers.read_text())
        def routes(d):
            return {x['Name']:(x.get('LayerType'),x.get('TacticName'),x.get('TacticValue')) for x in d['Layers']}
        ra,rb=routes(a),routes(b)
        match=a==b
        timing_hash=v.sha(timing)
        shutil.copyfile(layers,out/'fresh.layers.json')
        summary={'fresh_engine_inspector_identical':match,'fresh_layer_count':len(b['Layers']),
                 'qualified_layer_count':len(a['Layers']),'common_names':len(ra.keys()&rb.keys()),
                 'changed_common_tactics':sum(ra[n]!=rb[n] for n in ra.keys()&rb.keys()),
                 'timing_sha256':timing_hash,'timing_bytes':timing.stat().st_size,
                 'compilation_cache_disabled':True,'no_retry':True,'initial_timing_cache_absent':True}
        v.dump(out/'fresh-result.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
        if not match:
            raise SystemExit(10)
        v.run(out,'build',[*base,'--errorOnTimingCacheMiss',f'--saveEngine={plan}',
                          f'--exportLayerInfo={layers}'],'115',deadline=35)
        v.require(0<plan.stat().st_size<=64*1024**2,'Taille du plan non qualifiée')
        v.require(json.loads(layers.read_text())==a,'Le rejeu ne conserve pas les tactiques')
        v.run(out,'context',[inspect_at/'inspect',plan],'115',deadline=12)
        v.require(v.sha(out/'context.log')=='8220f07aeca185dd1d2d36c348d9b7c911c38e7e36d4f9e281937ae9461993b9','Inspector de session différent')
        v.infer(out,'infer',plan,v.PRIOR/'fusion-inputs',y,'115')
        v.run(out,'compare',[sys.executable,'-B',v.COMPARE,'--oracle',v.PRIOR/'oracle/out.f32',
                            '--baseline',v.PRIOR/'oracle/out-trt113.f16','--candidate',y,'--out',out/'compare.json'],deadline=15)
        r=json.loads((out/'compare.json').read_text())
        v.require(r['valid'],'Garde numérique indépendante rouge')
        ref_actual=next(h for p,h in outputs.items() if p.suffix=='.raw')
        d={'valid':True,'inspector_sha256':v.sha(out/'context.log'),'plan_sha256':v.sha(plan),
           'plan_bit_exact':v.sha(plan)==outputs[exact/'final.engine'],'output_sha256':v.sha(y),
           'output_bit_exact':v.sha(y)==ref_actual,'scores':r['candidate'],'temporary_plan_retained':False}
        d['fresh_timing_seed_sha256']=timing_hash
        v.dump(out/'result.json',d)
        print(json.dumps(d,indent=2))
