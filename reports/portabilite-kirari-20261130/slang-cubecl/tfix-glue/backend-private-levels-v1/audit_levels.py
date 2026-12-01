"""CPU-only exact topology and stock weights proof for S1/S2/S3 (no inference)."""
import hashlib
import json
from pathlib import Path
import re

import onnx


job=Path(__file__).resolve().parent
root=job.parents[4]
prior=root/'reports/portabilite-kirari-20261130/tfix-stock-import-20261130'
stage=root/'build/chantier-nvidia/upgrade-11.5-20261130/cert-exact-stage/stage/models/temporalfix'
SHAPES={'encode': ([1,3,540,960],[1,4,540,960]), 'bloc0': ([6,15,68,120],[6,11,17,30]),
        'bloc1': ([6,26,135,240],[6,11,34,60]), 'bloc2': ([6,26,270,480],[6,11,68,120]),
        'conf': ([6,25,270,480],[6,1,270,480])}


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def serial(items):return [item.SerializeToString() for item in items]


def topology(g):return (serial(g.node),serial(g.input),serial(g.output),serial(g.value_info),
                        [(t.name,t.data_type,tuple(t.dims)) for t in g.initializer])


def tensor_map(g):return {t.name:t.SerializeToString() for t in g.initializer}


def main():
    archive=json.loads((prior/'summary.json').read_text())
    assert archive['passed']==archive['total']==30
    cells={r['label']:r for r in archive['cells']}
    whole={};parts={};report={}
    for level in ('s1','s2','s3'):
        source=next(stage.glob(f'temporalfix_{level}_*.onnx'))
        model=onnx.load(source);whole[level]=model
        g=model.graph;assert len(g.node)==1761 and len(g.initializer)==84
        weights=tensor_map(g);consumed={};parts[level]={}
        row={'source':str(source),'sha256':sha(source),'nodes':len(g.node),'weight_count':len(weights),'pieces':{}}
        for piece,(want_in,want_out) in SHAPES.items():
            cell=cells[f'{level}-{piece}-cooperative'];direct=cells[f'{level}-{piece}-direct']
            p=Path(cell['command'][1]);assert cell['source_sha256']==row['sha256']==direct['source_sha256']
            assert sha(p)==cell['piece_sha256']==direct['piece_sha256'] and p==Path(direct['command'][1])
            assert cell['import_pass'] and direct['import_pass']
            network=onnx.load(p);parts[level][piece]=network
            pg=network.graph
            piece_weights=tensor_map(pg)
            assert not (set(consumed)&set(piece_weights));consumed.update(piece_weights)
            # Encoder Resize has symbolic output in ONNX; the actual stock importer recovers it.
            for variant in ('cooperative','direct'):
                log=(prior/f'{level}-{piece}-{variant}.log').read_text()
                inferred=log.split('Après l\'inférence des formes\n',1)[1].split('Après la préparation Vulkan',1)[0]
                shapes=[list(map(int,v.split(','))) for v in re.findall(r' F16 \[([\d,]+)\]',inferred)]
                assert shapes==[want_in,want_out],(level,piece,variant,shapes)
            row['pieces'][piece]={'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'input':want_in,
                                   'output':want_out,'weight_count':len(piece_weights),'importers_passed_both':True}
        assert consumed==weights,(level,'learned weight changed or not in a piece')
        row['all_84_exact_weights_partitioned']=True
        report[level]=row
    for level in ('s2','s3'):
        assert topology(whole[level].graph)==topology(whole['s1'].graph)
        assert serial(whole[level].opset_import)==serial(whole['s1'].opset_import)
        for name in SHAPES:
            assert topology(parts[level][name].graph)==topology(parts['s1'][name].graph)
            assert serial(parts[level][name].opset_import)==serial(parts['s1'][name].opset_import)
        row=report[level]
        own=tensor_map(whole[level].graph);base=tensor_map(whole['s1'].graph)
        row['learned_weights_changed_vs_s1']=sum(own[n]!=base[n] for n in own)
        assert row['learned_weights_changed_vs_s1']==84
    result={'scope':'CPU only, no numerical inference; exact source/pieces and unchanged topology/glue',
            'onnx_version':onnx.__version__,'archive_sha256':sha(prior/'summary.json'),
            'whole_and_split_topology_bit_identical':True,'levels':report,'gpu':False}
    with (job/'level-audit.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU PASS: 3×1761 nodes, 3×84 exact weights, 15 pieces shapes and topology, 30 imports')


if __name__=='__main__':main()
