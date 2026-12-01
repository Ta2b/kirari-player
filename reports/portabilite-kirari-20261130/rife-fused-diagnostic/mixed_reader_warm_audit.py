#!/usr/bin/env python3
"""CPU evidence for the completed reader warm run; no replay of the mechanically failed validator."""
import csv
import json
from pathlib import Path
import re

import mixed_reader_qualify as q
import mixed_reader_prepare as p

REPORT=q.REPORT;PHASE=REPORT/'reader-warm-v1';OUT=REPORT/'reader-warm-v1-functional-audit.json'


def main():
    assert not OUT.exists()
    red=json.loads((PHASE/'result.json').read_text());assert red['completed'] is False and red['reason']=='seek warm absent'
    receipt=json.loads(q.RECEIPT.read_text());initial=json.loads((REPORT/'reader-initial-v2-functional-audit.json').read_text())
    for name in ('stress','anime','calibration'):
        proof=json.loads((REPORT/f'strict-stage-{name}-v1.json').read_text());assert proof['status']=='completed' and proof['admitted_55db'] and proof['cache_and_inode_mtime_unchanged']
    expected=initial['original_cache_sha256']|initial['strict_cache_sha256']|{'autotune.tsv':initial['autotune_sha256']}
    before=json.loads((PHASE/'cache-before.json').read_text());after=q.inventory(Path(receipt['cache_root'])/'engines/vulkan')
    assert before==after and {n:v['sha256'] for n,v in after.items()}==expected and len(after)==13
    text=(PHASE/'reader.log').read_text();cmd=json.loads((PHASE/'command.json').read_text());argv=cmd['argv']
    assert '--keys=1.0:Right' in argv and not any(s.startswith(('--seconds','--bench-out')) for s in argv)
    assert '--keys : Right' in text and 'action : seek' not in text and 'RIFE_VK_MIXED_PRIVATE_V1' in text
    assert 'RIFE fusionné : six moteurs et noyaux de colle, image' in text and 'RIFE fusionné indisponible' not in text and 'RIFE entier' not in text
    assert 'construit en ' not in text and 'profil GPU · grade HDR' not in text
    cuts=re.findall(r'RIFE[^\n]*?: (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',text);assert len(cuts)==1
    pairs,interp,scene_cuts,held=map(int,cuts[0]);assert pairs>0 and interp>0
    seek=re.search(r'(\d+) jetées au seek',text);assert seek and int(seek[1])>0
    with (PHASE/'frames.tsv').open(newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    fresh=[r for r in rows if r['fresh']=='1'];assert fresh
    pts=[int(r['pts_us']) for r in fresh];jump=max(zip(pts,pts[1:]),key=lambda z:z[1]-z[0]);delta=jump[1]-jump[0]
    assert abs(delta-5_000_000)<=2*1_000_000*1001/24000 and max(pts)>=int((receipt['clip']['duration']-.5)*1e6)
    visible=q.visible_stats(PHASE/'frames.tsv',rows);assert visible and visible['images_neuves']>0
    result={'status':'completed-with-mechanical-journal-marker-reserve','completed':True,'original_completed':False,'scope':'actual reader warm strict, scripted right seek and real EOF, no new GPU',
            'original_result_sha256':p.sha(PHASE/'result.json'),'command_sha256':p.sha(PHASE/'command.json'),'reader_log_sha256':p.sha(PHASE/'reader.log'),
            'stats_sha256':p.sha(PHASE/'frames.tsv'),'screen_stats_sha256':p.sha(PHASE/'frames.screen.tsv'),'cache_before_sha256':p.sha(PHASE/'cache-before.json'),
            'cache_post_inventory':after,'all_12_artifacts_plus_autotune_sha_inode_mtime_identical':True,'strict_oracles_3_of_3':True,'new_builder':False,
            'seek':{'requested_seconds':5.,'before_pts_us':jump[0],'after_pts_us':jump[1],'delta_us':delta,'dropped_at_seek':int(seek[1]),'actual_key_marker':'--keys : Right',
                    'reason_old_validator_failed':'expected interactive action : seek marker; actual scripted key and confirmed PTS jump prove seek'},
            'pairs':pairs,'interpolated':interp,'cuts':scene_cuts,'held':held,'fresh':len(fresh),'confirmed_fresh':visible['images_neuves'],'eof_last_fresh_pts_us':max(pts)}
    q.dump(OUT,result);print(json.dumps({k:result[k] for k in ('status','pairs','interpolated','cuts','fresh','confirmed_fresh','eof_last_fresh_pts_us','seek')}))


if __name__=='__main__':main()
