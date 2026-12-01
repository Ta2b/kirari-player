#!/usr/bin/env python3
"""CPU-only archive of the real initial reader's functional facts; original red result retained."""
import csv
import json
from pathlib import Path
import re
import sys

import mixed_engine_build as b
from mixed_reader_prepare import REC,sha
from banc_resume import visible_stats

REPORT=b.REPORT;PHASE=REPORT/'reader-initial-v2';OUT=REPORT/'reader-initial-v2-functional-audit.json'


def main():
    assert not OUT.exists()
    red=json.loads((PHASE/'result.json').read_text());assert red['completed'] is False and red['reason']=='cache warm a modifié des artefacts'
    pre=json.loads(REC.read_text());cache=json.loads((REPORT/'reader-adopted-cache-audit-v1.json').read_text())
    log=PHASE/'reader.log';text=log.read_text();command=json.loads((PHASE/'command.json').read_text())
    assert 'RIFE_VK_MIXED_PRIVATE_V1' in text and 'RIFE fusionné : six moteurs et noyaux de colle, image' in text
    assert 'RIFE fusionné indisponible' not in text and 'RIFE entier' not in text and 'profil GPU · grade HDR' not in text
    assert not any(x.startswith(('--seconds','--bench-out','--keys')) for x in command['argv'])
    rows=re.findall(r'RIFE[^\n]*?: (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',text);assert len(rows)==1
    pairs,interp,cuts,held=map(int,rows[0]);assert pairs>0 and interp>0 and cuts>0
    with (PHASE/'frames.tsv').open(newline='') as f:frames=list(csv.DictReader(f,delimiter='\t'))
    fresh=[r for r in frames if r['fresh']=='1'];last=max(int(r['pts_us']) for r in fresh);assert last>=int((pre['clip']['duration']-.5)*1e6)
    visible=visible_stats(PHASE/'frames.tsv',frames);assert visible and visible['images_neuves']>0
    builds=re.findall(r'\[backend\] \[info\] ([^ ]+) construit en ([0-9.]+) s : [^\n]+? (\d+) couches mesurées',text)
    assert len(builds)==6 and all(int(x[2])==0 for x in builds)
    enc=re.search(r'RIFE : encodage repris sur (\d+) passes, B seule sur (\d+), A et B sur (\d+) après une paire sans passe et (\d+) à froid',text);assert enc
    result={'status':'functional-pass-cache-class-mismatch','original_completed':False,'scope':'actual reader initial 640x360/EOF; not quality qualification of the new strict plans; no new GPU',
            'red_receipt_sha256':sha(PHASE/'result.json'),'cache_audit_sha256':sha(REPORT/'reader-adopted-cache-audit-v1.json'),
            'log_sha256':sha(log),'stats_sha256':sha(PHASE/'frames.tsv'),'screen_stats_sha256':sha(PHASE/'frames.screen.tsv'),
            'pairs':pairs,'interpolated':interp,'cuts':cuts,'held':held,'fresh':len(fresh),'confirmed_fresh':visible['images_neuves'],'eof_last_fresh_pts_us':last,
            'encoding_counters':dict(zip(('reused','new_B_only','both_after_pair_without_pass','both_cold'),map(int,enc.groups()))),
            'constructed':[{ 'role':x[0],'reported_seconds':float(x[1]),'layers_measured':int(x[2])} for x in builds],
            'strict_cache_sha256':{v['reader_name']:v['reader_sha256'] for v in cache['pairs'].values()},
            'original_cache_sha256':pre['cache_sha256'],'autotune_sha256':pre['autotune_sha256']}
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','pairs','interpolated','cuts','fresh','confirmed_fresh','eof_last_fresh_pts_us','encoding_counters')}))


if __name__=='__main__':main()
