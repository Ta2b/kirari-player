"""Recouper télémétrie globale des bras lecteurs avec le segment d'exécution (CPU, sans GPU)."""
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import statistics
import tomllib

root=Path(__file__).resolve().parent/'gpu-warm-abba-20261130'
entries=[]
for arm in sorted(root.glob('[0-9][0-9]-*')):
    log=(arm/'player.log').read_text()
    ready=re.search(r'\[([^\]]+)\].*RIFE natif repris du verdict gardé',log)
    finish=re.search(r'\[([^\]]+)\].*\[app\].*fin :',log)
    assert ready and finish
    lo,hi=(datetime.fromisoformat(x[1]) for x in (ready,finish))
    with (arm/'gpu-during.csv').open() as f:
        data=[r for r in csv.DictReader(f,skipinitialspace=True)
              if lo<=datetime.strptime(r['timestamp'],'%Y/%m/%d %H:%M:%S.%f')<=hi]
    def stats(field):
        v=[float(r[field].split()[0]) for r in data]
        return {'median':statistics.median(v),'min':min(v),'max':max(v)}
    stages=tomllib.loads((arm/'player.toml').read_text())['gpu_stage']
    entries.append({'arm':arm.name,'interval':[lo.isoformat(),hi.isoformat()],'samples':len(data),
                    'util_pct':stats('utilization.gpu [%]'),'sm_mhz':stats('clocks.current.sm [MHz]'),
                    'power_w':stats('power.draw [W]'),'temp_c':stats('temperature.gpu'),
                    'stage_med_ms':{s['name']:s['median_ms'] for s in stages},
                    'stage_counts':{s['name']:s['count'] for s in stages}})
print(json.dumps({'scope':'relevés globaux entre RIFE chargé et fin lecture, incluent calcul du lecteur ; aucune attribution causale',
                  'entries':entries},indent=2))
