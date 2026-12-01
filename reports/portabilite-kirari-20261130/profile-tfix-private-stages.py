#!/usr/bin/env python3
"""Private diagnostic StageClock breakdown of TFix S1, not a promotion benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130'
CAT=HERE/'slang-cubecl/tfix-glue/backend-public-catalog-v1'
ORIG=CAT.parent/'backend-private-corrected-v1/overlay/src/gpu/vulkan/backend/tfix_fused_engine.cpp'
HARNESS=CAT/'private_window_loadonly_v3.cpp'
WORK=UP/'tfix-private-stage-diagnostic-v1'
REPORT=HERE/'tfix-private-stage-diagnostic-v1'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def need(ok,why):
    if not ok:raise RuntimeError(why)


def change(s,a,b):
    need(s.count(a)==1,'source anchor non unique: '+a[:70]);return s.replace(a,b)


def command(p):return shlex.split(Path(p).read_text().splitlines()[0])


def run(cmd,log,timeout=120):
    with log.open('x') as f:
        f.write(shlex.join(cmd)+'\n');f.flush();subprocess.run(cmd,cwd=UP/'build',stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)


def build():
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    work_receipt=json.loads((CAT/'relink-receipt.json').read_text());h_receipt=json.loads((CAT/'loadonly-build-receipt-v3.json').read_text())
    parent=Path(work_receipt['outputs']['libkirari_vk_backend.a']['path']);need(sha(parent)==work_receipt['outputs'][parent.name]['sha256'],'parent archive changed')
    need(sha(HARNESS)==h_receipt['generated_source']['sha256'],'harness changed')
    pm=json.loads((CAT.parent/'backend-private-corrected-v1/patch-manifest.json').read_text())
    row=next(x for x in pm['combined']['files'] if x['file']=='src/gpu/vulkan/backend/tfix_fused_engine.cpp');need(sha(ORIG)==row['overlay_sha256'],'engine source changed')
    WORK.mkdir();REPORT.mkdir()
    s=ORIG.read_text();s=change(s,'#include "gpu/vulkan/backend/kernel_ops_detail.h"','#include "gpu/vulkan/backend/kernel_ops_detail.h"\n#include "gpu/vulkan/backend/stage_clock.h"')
    s=change(s,'namespace kirari::gpu::vk {\nnamespace {','namespace kirari::gpu::vk {\nthread_local StageClock* tfix_diagnostic_clock = nullptr;\nvoid tfix_diagnostic_set(StageClock* clock) { tfix_diagnostic_clock = clock; }\nnamespace {')
    s=change(s,'  retired_.collect();\n  if (enc) {','''  retired_.collect();
  const auto trace_submit = [&](std::string_view label, std::unique_ptr<Recording> r) {
    const StageClock::Scope timed(tfix_diagnostic_clock, label);
    return submit(q, std::move(r));
  };
  const auto trace_piece = [&](std::string_view label, std::size_t i, BufferView in_view, BufferView out_view) {
    const StageClock::Scope timed(tfix_diagnostic_clock, label);
    return piece(q, i, in_view, out_view);
  };
  if (enc) {''')
    changes=[('submit(q, std::move(*a))','trace_submit("enc_pool", std::move(*a))'),
             ('piece(q, 0, slice(dest, packed.image, s.in), slice(dest, packed.traits, s.out))','trace_piece("enc_model", 0, slice(dest, packed.image, s.in), slice(dest, packed.traits, s.out))'),
             ('submit(q, std::move(*b))','trace_submit("enc_pyramid", std::move(*b))'),
             ('submit(q, std::move(r[l]))','trace_submit(glue_labels[l], std::move(r[l]))'),
             ('piece(q, l, slice(z, layout.x[l], p.in), slice(z, layout.y[l], p.out))','trace_piece(block_labels[l], l, slice(z, layout.x[l], p.in), slice(z, layout.y[l], p.out))'),
             ('submit(q, std::move(r[3]))','trace_submit("conf_full", std::move(r[3]))'),
             ('submit(q, std::move(r[4]))','trace_submit("conf_pack", std::move(r[4]))'),
             ('piece(q, 3, slice(z, layout.conf_in, p.in), slice(z, layout.conf_out, p.out))','trace_piece("conf_model", 3, slice(z, layout.conf_in, p.in), slice(z, layout.conf_out, p.out))'),
             ('submit(q, std::move(r[5]))','trace_submit("blend", std::move(r[5]))'),
             ('submit(q, std::move(r[6]))','trace_submit("half_out", std::move(r[6]))')]
    for a,b in changes:s=change(s,a,b)
    s=change(s,'  const auto z = zone_->view();\n  for (std::size_t l = 0; l < 3; ++l) {','''  const auto z = zone_->view();
  constexpr std::array<std::string_view,3> glue_labels{"glue0_first", "glue1_flow", "glue2_flow"};
  constexpr std::array<std::string_view,3> block_labels{"bloc0", "bloc1", "bloc2"};
  for (std::size_t l = 0; l < 3; ++l) {''')
    source=WORK/'tfix_fused_engine.cpp';source.write_text(s)
    h=HARNESS.read_text();h=change(h,'using Bytes = std::vector<std::byte>;','using Bytes = std::vector<std::byte>;\nnamespace kirari::gpu::vk { void tfix_diagnostic_set(StageClock*); }')
    h=change(h,'        operation();\n        timer->close(pair);','        tfix_diagnostic_set(timer.get());\n        operation();\n        tfix_diagnostic_set(nullptr);\n        timer->close(pair);')
    harness=WORK/'profile_window.cpp';harness.write_text(h)
    obj=WORK/'tfix_fused_engine.cpp.o';ho=WORK/'profile_window.cpp.o'
    def compile_from(log,orig,new,dest):
        c=command(log);need(str(orig) in c and c.count('-o')==1,'compile command differs');c[c.index(str(orig))]=str(new);c[c.index('-o')+1]=str(dest);run(c,REPORT/(dest.name+'.log'))
    compile_from(CAT/'relink-logs/tfix_fused_engine.cpp.compile.log',ORIG,source,obj)
    compile_from(CAT/'relink-logs/loadonly-v3.compile.log',HARNESS,harness,ho)
    archive=WORK/parent.name;shutil.copyfile(parent,archive);run(['ar','rcs',str(archive),str(obj)],REPORT/'archive.log')
    names=subprocess.check_output(['ar','t',str(parent)],text=True).splitlines();need(names==subprocess.check_output(['ar','t',str(archive)],text=True).splitlines(),'archive members changed')
    for name in names:
        actual=hashlib.sha256(subprocess.check_output(['ar','p',str(archive),name])).hexdigest()
        expect=sha(obj) if name==obj.name else hashlib.sha256(subprocess.check_output(['ar','p',str(parent),name])).hexdigest()
        need(actual==expect,'unexpected object '+name)
    c=command(CAT/'relink-logs/loadonly-v3.link.log');old=[x for x in c if x.endswith('/private_window_loadonly_v3.cpp.o')];need(len(old)==1 and str(parent) in c,'link command differs')
    c=[str(ho) if t==old[0] else str(archive) if t==str(parent) else t for t in c];exe=WORK/'profile_window';c[c.index('-o')+1]=str(exe);run(c,REPORT/'link.log')
    # Anchors preserve exact code and change submission-side diagnostics only.
    receipt={'gpu':False,'scope':'extra StageClock pairs within existing enqueue, diagnostic only','parent_archive_sha256':sha(parent),'archive_sha256':sha(archive),'exe':str(exe),'exe_sha256':sha(exe),'original_source_sha256':sha(ORIG),'source_sha256':sha(source),'original_harness_sha256':sha(HARNESS),'harness_sha256':sha(harness),'original_harness_receipt_sha256':sha(CAT/'loadonly-build-receipt-v3.json'),'unchanged_objects_byte_exact':True}
    (REPORT/'build.json').write_text(json.dumps(receipt,indent=2)+'\n');print('PASS CPU stage diagnostic')


def execute(authorized):
    r=json.loads((REPORT/'build.json').read_text());exe=Path(r['exe']);need(sha(exe)==r['exe_sha256'],'diagnostic binary changed')
    old=json.loads((CAT/'gpu-loadonly-v2/bench-2-tuned.command.json').read_text());prior=json.loads((CAT/'gpu-loadonly-v2/summary.json').read_text())['results']['bench-2-tuned'];cache=Path(old[2]);reference=Path(old[4])
    need(prior['returncode']==0 and prior['cache_before_after_exact'] and reference.is_file(),'previous exact result absent')
    expected=sha(reference);need(expected==prior['output']['sha256'] and prior['output']['pass'],'reference output differs or red');files=sorted((cache/'vulkan').glob('*.ajpvk'));need(len(files)==5,'five tuned plans expected')
    pins={str(p.relative_to(cache)):sha(p) for p in files};inputs={str(Path(old[i])):sha(old[i]) for i in (3,5,7)}
    prior_preflight=json.loads((CAT/'preflight-loadonly-v3.json').read_text());need(pins=={k:v['sha256'] for k,v in prior_preflight['variants']['tuned'].items()},'tuned plan identity changed')
    need(inputs[old[3]]==prior_preflight['s1']['oracles']['13']['files']['first013.rgb.f16']['sha256'] and inputs[old[5]]==old[6] and inputs[old[7]]==old[8],'fixture/manifest SHA changed')
    if not authorized:print('PASS CPU diagnostic fixture preflight');return
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','GPU0 required')
    out=WORK/'run';out.mkdir();dst=out/'cache';(dst/'vulkan').mkdir(parents=True)
    for p in files:shutil.copy2(p,dst/p.relative_to(cache))
    cmd=[str(exe),*old[1:]];cmd[2]=str(dst);cmd[4]=str(out/'output.f16')
    result={'scope':'diagnostic StageClock extra timestamp submissions, not comparable performance','cmd':cmd,'inputs':inputs,'artifacts_before':pins,'reference_sha256':expected,'complete':False}
    try:
        log=out/'run.log';run(cmd,log,120)
        text=log.read_text();times={m[0]:{'count':int(m[1]),'p50_ms':float(m[2]),'p95_ms':float(m[3]),'total_ms':float(m[4])} for m in re.findall(r'^GPU_TIME (\w+) (\d+) (\S+) (\S+) (\S+)$',text,re.M)}
        labels={'encode','window_reuse','enc_pool','enc_model','enc_pyramid','glue0_first','glue1_flow','glue2_flow','bloc0','bloc1','bloc2','conf_full','conf_pack','conf_model','blend','half_out'}
        need(set(times)==labels and all(x['count']==32 for x in times.values()),'missing timestamps')
        need(sha(cmd[4])==expected,'diagnostic output differs')
        need({str(p.relative_to(dst)):sha(p) for p in (dst/'vulkan').glob('*.ajpvk')}==pins,'plans changed')
        result.update(complete=True,times=times,output_exact=True)
    finally:(REPORT/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--build',action='store_true');mode.add_argument('--preflight',action='store_true');mode.add_argument('--local-authorized',action='store_true');a=parser.parse_args()
    if a.build:build()
    else:execute(a.local_authorized)
