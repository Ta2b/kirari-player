"""Résumé CPU des passages ABBA/BAAB, pas de qualification de cadence lecteur."""
import csv
import json
import math
from pathlib import Path
import sys

root=Path(sys.argv[1])
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f,skipinitialspace=True))
def quantile(data,p):
    data=sorted(data);i=(len(data)-1)*p;lo=math.floor(i);hi=math.ceil(i)
    return data[lo]+(data[hi]-data[lo])*(i-lo)
def metrics(data):return {'n':len(data),'p50_ms':quantile(data,.5),'p95_ms':quantile(data,.95),'p99_ms':quantile(data,.99)}
def require(ok,what):
    if not ok:raise ValueError(what)
raw=read('raw/timing.csv');require(len(raw)==480,'480 échantillons préenregistrés')
oracle=json.loads((root/'oracle.json').read_text());require(len(oracle)==4 and all(r['pass'] for r in oracle),'oracle rouge')
passes=[]
for p,order in enumerate((('N6','N2','N2','N6'),('N2','N6','N6','N2'))):
    runs=[];group={'N6':[],'N2':[]}
    for r,arm in enumerate(order):
        block=[x for x in raw if int(x['pass'])==p and int(x['run'])==r]
        require(len(block)==60 and [int(x['sample']) for x in block]==list(range(60)) and all(x['arm']==arm for x in block),'ordre/volume')
        v=[float(x['gpu_ms']) for x in block];require(all(math.isfinite(m) and m>0 for m in v),'chrono non fini')
        group[arm].extend(v);runs.append({'run':r,'arm':arm,**metrics(v)})
    a,b=(metrics(group[arm]) for arm in ('N6','N2'))
    gains={k[:-3]+'_gain_pct':100*(1-b[k]/a[k]) for k in ('p50_ms','p95_ms','p99_ms')}
    gate=gains['p50_gain_pct']>=5 and gains['p95_gain_pct']>=5 and gains['p99_gain_pct']>=0
    passes.append({'pass':p,'order':order,'N6':a,'N2':b,'gain':gains,'diagnostic_gate':gate,'runs':runs})
before=read('gpu-before.csv');after=read('gpu-after.csv');samples=read('gpu-during.csv')
require(len(samples)>=4,'télémétrie insuffisante')
def process_keys(name):
    rows=read(name)
    return sorted((r.get('gpu_uuid'),r.get('pid'),r.get('process_name')) for r in rows)
same_procs=process_keys('compute-before.csv')==process_keys('compute-after.csv')
util=[float(x['utilization.gpu [%]'].split()[0]) for x in samples]
inputs=[line.split(maxsplit=1) for line in (root/'inputs.sha256').read_text().splitlines()]
require(len(inputs)==7,'empreintes 1 binaire + 6 plans attendues')
print(json.dumps({'scope':'diagnostic GPU, bureau actif, graph replay fenêtre first013, cache source/encodeur résident; table CPU hors chrono; pas de lecteur',
                  'complete':True,'quality_pass':True,'passes':passes,'head_plans':{'N6_sha256':inputs[-2][0],'N2_sha256':inputs[-1][0]},
                  'desk_telemetry':{'before':before,'after':after,'sample_count':len(samples),'during_global_gpu_util_min_pct':min(util),'during_global_gpu_util_max_pct':max(util),'same_compute_processes_pre_post':same_procs},
                  'desktop_timing_candidate':same_procs and all(p['diagnostic_gate'] for p in passes),
                  'qualified_for_production':False,
                  'warning':'Télémétrie globale pendant mesure inclut notre calcul ; pas de soustraction du bureau. 120 échantillons par bras/passage, corrélés dans les runs.'},indent=2))
