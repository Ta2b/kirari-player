#!/usr/bin/env python3
"""CPU-only exact 24-choice full-accumulation tile experiment, isolated candidate and ABBA contracts."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import grid_variant_build as g
import mixed_motion_b2_span_prepare as span
import mixed_motion_b2_reader_prepare as reader
from mixed_wide_compare import inventory

REPORT=span.REPORT/'retune4x8-private';ROOT=g.UP/'span-full-acc32-retune4x8-local-v1';REC=REPORT/'prepare-v1.json';PLAN=ROOT/'candidate-full-acc32-tile4x8-local.ajpvk';BIN=ROOT/'retune-probe';CAP=768*1024**2
BASE_QUALITY=span.REPORT/'cold-quality/result-precision-correction-v2.json';SCHEDULE=(('base','a1'),('candidate','b1'),('candidate','b2'),('base','a2'))


def main():
    assert not REC.exists() and not ROOT.exists() and shutil.disk_usage(g.UP).free>CAP+512*1024**2
    b=json.loads(span.REC.read_text());q=json.loads(BASE_QUALITY.read_text());assert q['completed'] and q['fixed_span_gate'] and q['combined_rgb_gate55']
    red=json.loads((span.REPORT/'reader-2x/result-diagnostic-v2.json').read_text());assert red['status']=='real-reader-cadence-and-coverage-red'
    cache=Path(b['cache']);local=cache/b['expected_new_span_key'];public=Path(b['public_artifact']['path']);assert g.sha(local)==q['cache_after'][local.name]['sha256'] and g.sha(public)==b['public_artifact']['sha256']
    assert inventory(cache)==q['cache_after'] and all(g.sha(span.ROOT/'captures'/n)==h for n,h in q['raw_sha256'].items())
    REPORT.mkdir();ROOT.mkdir();d=ROOT/'derive';d.mkdir();source=g.HERE/'span_full_tile_retune.cpp'
    sys.path.insert(0,str(g.HERE.parent/'span-full-vulkan'));from prepare import compile_link
    converter=d/'derive-candidate';compile_link(source,d/'derive.o',converter,d)
    argv=[str(converter),str(local),str(public),str(PLAN)];converted=subprocess.check_output(argv,text=True,timeout=60).splitlines();assert converted[-1]=='CPU_CANDIDATE\t24\t36'
    inspector=Path('/tmp/kirari-mixed-artifact-compare-v1');compare=subprocess.check_output([str(inspector),str(local),str(PLAN)],text=True,timeout=15).splitlines();assert compare[1]=='graph_same\ttrue' and sum(s.startswith('choice\t') for s in compare)==24 and compare[-1]=='shaders_same\ttrue'
    auditor=reader.ab.ROOT/'catalog-audit';audit=subprocess.check_output([str(auditor),str(PLAN)],text=True,timeout=15).splitlines();assert audit[-1].startswith('catalogue_exact\ttrue\t')
    assert g.sha(local)==q['cache_after'][local.name]['sha256'] and g.sha(public)==b['public_artifact']['sha256']
    (ROOT/'captures').mkdir();(ROOT/'service').mkdir();[ (ROOT/'service'/n).mkdir() for _,n in SCHEDULE ]
    old=(span.REPORT/'probe-v1.inc').read_text();old=g.replace(old,f'#define KIRARI_PRIVATE_SPAN_MOTION "{span.ROOT}"',f'#define KIRARI_PRIVATE_SPAN_MOTION "{ROOT}"')
    old='#include <chrono>\n#include <fstream>\n#include "gpu/vulkan/backend/net_build.h"\n#include "gpu/vulkan/backend/net_gate.h"\n'+f'#define KIRARI_SPAN_RETUNE_LOCAL "{local}"\n#define KIRARI_SPAN_RETUNE_CANDIDATE "{PLAN}"\n#define KIRARI_SPAN_BASE_QUALITY "{span.ROOT/"captures/span-fixed.f16"}"\n'+old
    old=g.replace(old,'root/"profile/profil/.cache/kirari/engines"','root/"quality-cache"');old=g.replace(old,'BackendOptions{.strict_precision=true}','BackendOptions{.autotune=false,.strict_precision=true}')
    start=old.index('  const Shape shape{.dims={1,3,msh,mw}};Progress progress;');end=old.index('  auto input=rgb_tensor',start)
    old=old[:start]+'''  const fs::path plan=KIRARI_SPAN_RETUNE_CANDIDATE;
  auto data=require_value(net::deserialize(require_value(net::read_file(plan))));
  REQUIRE(net::verify_artifact(data,backend->profile()));
  auto pipes=require_value(PipelineCache::create(backend->context()));
  auto gate=require_value(net::gate_network(backend->context(),backend->memory(),*pipes,data.graph,data.choices,backend->profile().target,{},true));
  std::cout<<"strict gate floor="<<gate.floor_db<<" candidate="<<gate.db<<" fallback="<<gate.fallback<<" against_float="<<gate.against_float<<'\\n';
  REQUIRE(gate.against_float);REQUIRE(gate.fallback.empty());REQUIRE(gate.choices==data.choices);
  Artifact artifact{.cache_key="private-full-coopmat-tile-retune-v1",.path=plan};
  auto loaded=backend->load(artifact);if(!loaded)FAIL(loaded.error().detail);
'''+old[end:]
    old=old.replace('  const fs::path source=KIRARI_PRIVATE_SPAN_MODEL;\n','');old=old[:old.index('} // namespace\nTEST_CASE("SPAN stock local cold')]+(g.HERE/'span_full_tile_retune_service.inc').read_text()
    # Keep one candidate quality testcase; the service include closes the namespace.
    old=old.replace('} // namespace\nTEST_CASE("SPAN full tile retune service A1"','} // namespace\nTEST_CASE("SPAN full tile retune quality", "[.span_retune_quality]"){span_motion_case();}\nTEST_CASE("SPAN full tile retune service A1"',1)
    probe=REPORT/'probe-v1.inc';probe.write_text(old)
    db=json.loads((g.BUILD/'compile_commands.json').read_text())
    with tempfile.TemporaryDirectory(prefix='span-retune-compile-',dir=ROOT) as temp:
        t=Path(temp);original=(g.HERE/'stage_probe.inc').read_text();helpers=original[original.index('namespace kirari::gpu::vk::test {'):original.index('TEST_CASE("Diagnostic étage')];inc=t/'helpers.inc';inc.write_text(original[:original.index('namespace kirari::gpu::vk {')]+helpers+'} // namespace kirari::gpu::vk::test\n')
        wrapper=t/'retune.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{inc}"\n#include "{probe}"\n')
        obj=t/'rife_fused_chain_test.cpp.o';compile_cmd=reader.compile_obj(db,'tests/unit/vk_backend/rife_fused_chain_test.cpp',wrapper,obj,('-I'+str(g.BASE/'tests/unit/vk_backend'),'-I'+str(t)))
        link_cmd=reader.link('kirari_vk_backend_tests',{'tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/rife_fused_chain_test.cpp.o':obj},BIN)
    profiles={}
    for variant,plan in (('base',local),('candidate',PLAN)):
        folder=ROOT/'reader'/variant;cache_root=folder/'profil/.cache/kirari';target=cache_root/'engines/vulkan';target.mkdir(parents=True);derived=cache_root/'modeles';derived.mkdir()
        for n,v in q['cache_after'].items():
            from_path=plan if n==local.name else cache/n;shutil.copy2(from_path,target/n);assert g.sha(target/n)==g.sha(from_path)
        for p in cache.glob('pipelines-*.bin'):shutil.copy2(p,target/p.name)
        for n,h in b['models_sha256'].items():shutil.copy2(Path(b['models'])/n,derived/n);assert g.sha(derived/n)==h
        settings={};template=(Path(b['settings'])/'play.toml').read_text()
        for v,name in SCHEDULE:
            if v!=variant:continue
            cfg=folder/('settings-'+name);cfg.mkdir();line=next(x for x in template.splitlines() if x.startswith('install_dir = '));text=g.replace(template,line,f'install_dir = "{cfg/"moteurs"}"');(cfg/'play.toml').write_text(text);settings[name]={'path':str(cfg),'sha256':g.sha(cfg/'play.toml')}
        profiles[variant]={'folder':str(folder),'cache':str(target),'cache_initial':inventory(target),'models':str(derived),'settings':settings}
    rec={'scope':'CPU-only 24 exact full coopmat geometry choices (local 4,4 to public observed 4,8 tiles, same local shaders and graph; other 13 choices unchanged). Not a public cache import, private distinct namespaces. GPU strict gate required before any timing.',
         'gpu_accessed':False,'local_plan':str(local),'local_plan_sha256':g.sha(local),'public_plan':str(public),'public_plan_sha256':g.sha(public),'candidate_plan':str(PLAN),'candidate_plan_sha256':g.sha(PLAN),
         'derive_binary_sha256':g.sha(converter),'derive_source_sha256':g.sha(source),'derive_argv':argv,'derive_stdout':converted,'local_to_candidate_comparison':compare,'candidate_catalogue':audit,
         'base_quality_sha256':g.sha(BASE_QUALITY),'prev_reader_red_sha256':g.sha(span.REPORT/'reader-2x/result-diagnostic-v2.json'),'span_prepare_sha256':g.sha(span.REC),'binary':str(BIN),'binary_sha256':g.sha(BIN),'probe_sha256':g.sha(probe),'compile':compile_cmd,'link':link_cmd,
         'profiles':profiles,'schedule':SCHEDULE,'cap_bytes':CAP,'capture_bytes_expected':b['capture_bytes_expected'],'quality_scope':'strict internal gate then fixed historical+real Nia; exact previous independent-qualified bytes expected, else ORT independent same guards. No chrono if red.'}
    rec['scratch_initial_bytes']=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());assert rec['scratch_initial_bytes']+b['capture_bytes_expected']+128*1024**2<CAP
    REC.write_text(json.dumps(rec,indent=2)+'\n');print('CPU full-acc32 tile retune PASS',rec['candidate_plan_sha256'],rec['binary_sha256'])


if __name__=='__main__':main()
