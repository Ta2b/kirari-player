#!/usr/bin/env python3
"""Read-only CPU audit of the 12 artifacts after the real reader, not a new qualification."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent;REPORT=HERE/'mixed-engine-private'
INSPECT=Path('/tmp/kirari-mixed-artifact-compare-v1');OUT=REPORT/'reader-adopted-cache-audit-v1.json'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fnv(text):
    value=0xCBF29CE484222325
    for b in text.encode():value=((value^b)*0x100000001B3)&((1<<64)-1)
    return f'{value:016x}'


def main():
    assert not OUT.exists() and INSPECT.is_file()
    pre=json.loads((REPORT/'reader-preflight-v1.json').read_text());result=json.loads((REPORT/'reader-initial-v2/result.json').read_text());assert result['reason']=='cache warm a modifié des artefacts'
    cache=Path(pre['cache_root'])/'engines/vulkan';files={p.name:sha(p) for p in cache.glob('*.ajpvk')}
    old=pre['cache_sha256'];new={n:h for n,h in files.items() if n not in old};assert len(old)==len(new)==6 and all(files.get(n)==v for n,v in old.items())
    assert sha(cache/'autotune.tsv')==pre['autotune_sha256']
    pairs={}
    for n,v in old.items():
        stem=n.rsplit('-',1)[0];other=next(k for k in new if k.rsplit('-',1)[0]==stem)
        inspect=subprocess.check_output([str(INSPECT),str(cache/n),str(cache/other)],text=True,timeout=15).splitlines()
        field=inspect[0].split('\t');assert field[0]=='identity' and field[1]==stem
        _,model,digest,device,half,lowering,version,shape=field
        base='|'.join((model,digest,shape,half,device,lowering,version))
        keys={(strict,m8):fnv(base+('|strict' if strict else '')+('|m8' if m8 else '')) for strict in (False,True) for m8 in (False,True)}
        key_old=n.rsplit('-',1)[1].removesuffix('.ajpvk');key_new=other.rsplit('-',1)[1].removesuffix('.ajpvk')
        old_flags=[flags for flags,k in keys.items() if k==key_old];new_flags=[flags for flags,k in keys.items() if k==key_new]
        assert len(old_flags)==len(new_flags)==1 and not old_flags[0][0] and new_flags[0][0] and old_flags[0][1]==new_flags[0][1],(old_flags,new_flags)
        rows=[line.split('\t') for line in inspect[1:]]
        pairs[stem]={'old_name':n,'old_sha256':v,'reader_name':other,'reader_sha256':new[other],'bytes_same':v==new[other],
                     'model_sha256':digest,'device_key':device,'shape':shape,'fp16':half=='true','old_flags':{'strict':old_flags[0][0],'m8':old_flags[0][1]},
                     'reader_flags':{'strict':new_flags[0][0],'m8':new_flags[0][1]},'comparison_rows':rows}
    result={'scope':'CPU read-only audit; six original artifacts intact, six separate strict reader keys; no GPU',
            'source_result_sha256':sha(REPORT/'reader-initial-v2/result.json'),'inspector_sha256':sha(INSPECT),
            'autotune_sha256':pre['autotune_sha256'],'original_count':6,'reader_count':6,'pairs':pairs}
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    for k,v in pairs.items():
        print(k.split('-')[-1],v['bytes_same'],v['old_flags'],v['reader_flags'],[x for x in v['comparison_rows'] if x[0] in ('graph_same','choices_same','dispatches_same','shaders_same')])


if __name__=='__main__':main()
