#!/usr/bin/env python3
"""CPU key and two-fixture contract for the new private4 conf candidate; no GPU."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import prepare as p

OUT=p.HERE/'preflight-v1.json'
SHADERS=('tfix_vk_pool','tfix_vk_pyramid','tfix_vk_first','tfix_vk_glue','tfix_vk_conf_full','tfix_vk_conf','tfix_vk_blend','tfix_vk_half_out','tfix_vk_flow')
PREFIX='tfix-fused-vk-private4-public-stock:'


def text(h,x):b=x.encode();h.update(len(b).to_bytes(8,'big'));h.update(b)
def shader_hash(name,blob):h=hashlib.sha256();text(h,name);h.update(blob);return h.hexdigest()
def make_key(manifest,profile,identities,shaders):
    h=hashlib.sha256();text(h,PREFIX);text(h,manifest);text(h,profile);h.update(len(identities).to_bytes(8,'big'))
    for x in identities:text(h,x)
    h.update(len(shaders).to_bytes(8,'big'))
    for x in shaders:text(h,x)
    return PREFIX+h.hexdigest()


def inventory(cache):return {str(x.relative_to(cache)):{'sha256':p.sha(x),'bytes':x.stat().st_size,'inode':x.stat().st_ino,'mtime_ns':x.stat().st_mtime_ns} for x in sorted(cache.glob('vulkan/*.ajpvk'))}


def main():
    assert not OUT.exists();b=json.loads(p.REC.read_text());a=json.loads((p.HERE/'arithmetic-v1.json').read_text());assert all(v['bit_exact'] for v in a['modes_simulated'].values())
    cache=Path(b['cache']);assert inventory(cache)==b['cached_graphs'];old=p.PUB/'gpu-loadonly-v2';pre=json.loads((p.PUB/'preflight-loadonly-v3.json').read_text());assert {n:v['sha256'] for n,v in pre['variants']['tuned'].items()}=={n:v['sha256'] for n,v in b['cached_graphs'].items()}
    baseline=json.loads((p.PUB/'loadonly-build-receipt-v3.json').read_text());assert p.sha(baseline['exe']['path'])==baseline['exe']['sha256'] and p.sha(b['runner']['path'])==b['runner']['sha256']
    fixtures={}
    for first,label in ((13,'013'),(2,'002')):
        proof=old/f'quality-tuned-{label}.result.json';r=json.loads(proof.read_text());assert r['returncode']==0 and r['output']['pass'] and r['cache_before_after_exact']
        cmd=json.loads((old/f'quality-tuned-{label}.command.json').read_text());input=Path(cmd[3]);output=Path(cmd[4]);digest=pre['s1']['oracles'][str(first)]['files'][input.name]['sha256'];assert p.sha(input)==digest and p.sha(output)==r['output']['sha256']
        fixtures[label]={'input':str(input),'input_sha256':digest,'old_output':str(output),'expected_sha256':r['output']['sha256'],'bytes':output.stat().st_size,'proof_sha256':p.sha(proof),'manifests':cmd[5:9]}
    assert fixtures['013']['expected_sha256']==b['expected_original_output_sha256']
    # Actual plan metadata proves same fixed device and shape, no synthetic key guessing.
    parser=Path('/tmp/kirari-mixed-artifact-compare-v1');profiles=set();identities={};metadata=[]
    for name,val in sorted(b['cached_graphs'].items()):
        file=cache/name;data=subprocess.check_output([str(parser),str(file),str(file)],text=True,timeout=10).splitlines()[0].split('\t');profiles.add(data[3]);metadata.append(data)
        role='encode' if '-encode-' in name else 'conf' if '-conf-' in name else next(k for k in ('bloc0','bloc1','bloc2') if '-'+k+'-' in name)
        identities[role]=val['sha256']
    assert len(profiles)==1 and len(identities)==5;profile=profiles.pop();old_shaders=[];new_shaders=[]
    for n in SHADERS:
        raw=(p.OLD_G/(n+'.spv')).read_bytes();old_shaders.append(shader_hash(n,raw));new=p.DEST/'spirv/tfix_vk_conf.spv';new_shaders.append(shader_hash(n,new.read_bytes() if n=='tfix_vk_conf' else raw))
    assert [i for i in range(len(SHADERS)) if old_shaders[i]!=new_shaders[i]]==[5]
    keys={}
    for role,manifest_idx,ids in (('encoder',1,['encode']),('window',3,['bloc0','bloc1','bloc2','conf'])):
        manifest=fixtures['013']['manifests'][manifest_idx];plan=[identities[x] for x in ids];before=make_key(manifest,profile,plan,old_shaders);after=make_key(manifest,profile,plan,new_shaders);assert before!=after;keys[role]={'old':before,'new':after,'manifest_sha256':manifest,'artifact_sha256_in_exact_order':plan}
    base_cache=p.DEST/'base-cache';assert not base_cache.exists();(base_cache/'vulkan').mkdir(parents=True)
    for name,v in b['cached_graphs'].items():shutil.copy2(cache/name,base_cache/name);assert p.sha(base_cache/name)==v['sha256']
    result={'scope':'CPU-only key reconstruction from exact SHA256 text/integer contract, two previous private4 fixtures bit-exact reference; 5 individual plan names/bytes unchanged, new fused key in each role','prepare_sha256':p.sha(p.REC),'arithmetic_sha256':p.sha(p.HERE/'arithmetic-v1.json'),'gpu_accessed':False,'fixtures':fixtures,'device_key':profile,'key_parser_sha256':p.sha(parser),'artifact_metadata':metadata,'composite_keys':keys,'shader_order':SHADERS,
            'old_shader_identity':old_shaders,'new_shader_identity':new_shaders,'candidate_runner':b['runner'],'candidate_cache':str(cache),'candidate_cache_initial':inventory(cache),'base_runner':baseline['exe'],'base_cache':str(base_cache),'base_cache_initial':inventory(base_cache),'bench_schedule':[('base','a1'),('candidate','b1'),('candidate','b2'),('base','a2')],'scratch_cap_bytes':p.CAP}
    OUT.write_text(json.dumps(result,indent=2)+'\n');print('CPU TFix conf two fixture preflight PASS',keys['window']['new'])


if __name__=='__main__':main()
