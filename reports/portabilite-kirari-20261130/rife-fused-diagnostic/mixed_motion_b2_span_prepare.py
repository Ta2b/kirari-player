#!/usr/bin/env python3
"""CPU-only distinct local cold SPAN+RIFE B2 motion 1080->2160 geometry and quality contract."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import grid_variant_build as g
import mixed_motion_b2_reader_prepare as reader
import mixed_motion_b2_stage as stage
from mixed_reader_cache_audit import fnv
from mixed_wide_compare import inventory

REPORT=reader.eng.REPORT/'span-private';ROOT=g.UP/'rife-motion-b2-span-v1';REC=REPORT/'prepare-v1.json';BIN=ROOT/'span-probe';CAP=512*1024**2
PUBLIC=g.HERE.parent/'slang-cubecl/tfix-glue/backend-public-catalog-v1/preflight-reader.json'
BASE_QUALITY=g.HERE.parent/'span-full-vulkan/qualified-public-base-quality-20261130.json'
SPAN=g.UP/'cert-exact-stage/stage/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
FRAME=g.ROOT/'build/chantier-nvidia/lot0-span-release-abba/input.f16'
ORACLE=Path('/dev/shm/kirari-portable-span-ncnn-v1/oracle.f32');LIFT=ORACLE.parent/'span.f32.onnx'
SPAN_KEY=SPAN.stem+'-b29b2451673ccf33.ajpvk'
BYTES_CAPTURE=4*3*2160*3840*2+2160*3840*8


def main():
    assert not REC.exists() and not BIN.exists() and shutil.disk_usage(g.UP).free>CAP+512*1024**2
    resume=ROOT.exists();assert resume==REPORT.exists()
    b=json.loads(reader.REC.read_text());prior=json.loads((reader.REPORT/'reader-1x/result.json').read_text());q=json.loads(BASE_QUALITY.read_text());p=json.loads(PUBLIC.read_text());assert prior['completed'] and q['external_guard_passed']
    assert g.sha(SPAN)==q['source_sha256'] and g.sha(FRAME)==q['input_sha256'] and g.sha(ORACLE)==q['oracle_sha256']
    lift_meta=json.loads((ORACLE.parent/'prepare.json').read_text());assert lift_meta['source_sha256']==g.sha(SPAN) and lift_meta['lifted_sha256']==g.sha(LIFT)
    public=p['seed_plans']['vulkan/'+SPAN_KEY];old=Path(public['path']);assert g.sha(old)==public['sha256']
    audit=reader.ab.ROOT/'catalog-audit';a=subprocess.run([str(audit),str(old)],text=True,capture_output=True,timeout=10);assert a.returncode==3 and a.stdout.splitlines()[-1]=='catalogue_exact\tfalse\t0\t2'
    identity=subprocess.check_output(['/tmp/kirari-mixed-artifact-compare-v1',str(old),str(old)],text=True,timeout=10).splitlines()[0].split('\t');_,name,digest,device,half,lowering,ver,shape=identity
    assert name==SPAN.stem and digest==g.sha(SPAN) and shape=='[1,3,1080,1920]' and half=='true' and SPAN_KEY==name+'-'+fnv('|'.join((name,digest,shape,half,device,lowering,ver))+'|strict')+'.ajpvk'
    folder=ROOT/'profile';cache_root=folder/'profil/.cache/kirari';cache=cache_root/'engines/vulkan';derived=cache_root/'modeles'
    if not resume:REPORT.mkdir();ROOT.mkdir();(ROOT/'captures').mkdir();cache.mkdir(parents=True);derived.mkdir()
    else:assert not list((ROOT/'captures').iterdir()) and cache.is_dir() and derived.is_dir()
    assert inventory(Path(b['cache']))==b['cache_initial']
    for n,v in b['cache_initial'].items():
        if not resume:shutil.copy2(Path(b['cache'])/n,cache/n)
        assert g.sha(cache/n)==v['sha256']
    for p in Path(b['cache']).glob('pipelines-*.bin'):
        if not resume:shutil.copy2(p,cache/p.name)
    for n,h in b['models_sha256'].items():
        if not resume:shutil.copy2(Path(b['models'])/n,derived/n)
        assert g.sha(derived/n)==h
    settings=folder/'settings';text=(Path(b['settings'])/'play.toml').read_text();assert g.sha(Path(b['settings'])/'play.toml')==b['settings_sha256']
    text=g.replace(text,'upscale = false','upscale = true');old_install=next(x for x in text.splitlines() if x.startswith('install_dir = '));text=g.replace(text,old_install,f'install_dir = "{settings/"moteurs"}"');assert 'span_order = "after"' in text
    if not resume:settings.mkdir();(settings/'play.toml').write_text(text)
    else:assert (settings/'play.toml').read_text()==text
    code=(g.HERE/'mixed_motion_probe.inc').read_text();prefix=code[:code.index('std::vector<std::byte> nearest2(')];probe=REPORT/'probe-v1.inc'
    if resume:
        failed=REPORT/'failed-probe-const-v1.inc';assert probe.is_file() and not failed.exists();probe.rename(failed)
    probe.write_text(f'#include <iostream>\n#define KIRARI_PRIVATE_B2_STAGE "{stage.DEST}"\n#define KIRARI_PRIVATE_SPAN_MOTION "{ROOT}"\n#define KIRARI_PRIVATE_SPAN_MODEL "{SPAN}"\n#define KIRARI_PRIVATE_SPAN_FIXTURE "{FRAME}"\n'+prefix+(g.HERE/'mixed_motion_b2_span_probe.inc').read_text())
    db=json.loads((g.BUILD/'compile_commands.json').read_text())
    with tempfile.TemporaryDirectory(prefix='span-motion-compile-',dir=ROOT) as temp:
        d=Path(temp);original=(g.HERE/'stage_probe.inc').read_text();helpers=original[original.index('namespace kirari::gpu::vk::test {'):original.index('TEST_CASE("Diagnostic étage')];inc=d/'helpers.inc';inc.write_text(original[:original.index('namespace kirari::gpu::vk {')]+helpers+'} // namespace kirari::gpu::vk::test\n')
        wrapper=d/'span.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{inc}"\n#include "{probe}"\n')
        obj=d/'rife_fused_chain_test.cpp.o';compile_cmd=reader.compile_obj(db,'tests/unit/vk_backend/rife_fused_chain_test.cpp',wrapper,obj,('-I'+str(g.BASE/'tests/unit/vk_backend'),'-I'+str(d)))
        link_cmd=reader.link('kirari_vk_backend_tests',{'tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/rife_fused_chain_test.cpp.o':obj},BIN)
    data={'scope':'separate local cold SPAN native1080 strict full Balanced; fixed independent old oracle and real Nia A,C SPAN then actual frozen B2 fields 2x; reader warm only after separate CPU chain oracle',
        'gpu_accessed':False,'parent_reader_sha256':g.sha(reader.REC),'parent_reader_result_sha256':g.sha(reader.REPORT/'reader-1x/result.json'),'clip':b['clip'],'model':b['model'],'quality':b['quality'],
        'app':b['app'],'app_sha256':b['app_sha256'],'module':b['module'],'module_sha256':b['module_sha256'],'models':str(derived),'models_sha256':b['models_sha256'],'profile':str(folder),'settings':str(settings),'settings_sha256':g.sha(settings/'play.toml'),
        'cache':str(cache),'cache_initial':inventory(cache),'expected_new_span_key':SPAN_KEY,'public_artifact':public,'public_identity':identity,'public_shader_mismatch':a.stdout.splitlines(),'source_span':str(SPAN),'source_span_sha256':g.sha(SPAN),
        'fixed_span_input':str(FRAME),'fixed_span_input_sha256':g.sha(FRAME),'fixed_span_oracle':str(ORACLE),'fixed_span_oracle_sha256':g.sha(ORACLE),'lifted_span_oracle':str(LIFT),'lifted_span_oracle_sha256':g.sha(LIFT),'baseline_quality_sha256':g.sha(BASE_QUALITY),
        'binary':str(BIN),'binary_sha256':g.sha(BIN),'probe_sha256':g.sha(probe),'compile':compile_cmd,'link':link_cmd,'capture_bytes_expected':BYTES_CAPTURE,'cap_bytes':CAP,'timeout_s':360}
    data['scratch_initial_bytes']=sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file());assert data['scratch_initial_bytes']+BYTES_CAPTURE+48*1024**2<CAP
    REC.write_text(json.dumps(data,indent=2)+'\n');print('CPU SPAN motion 2x cold contract PASS',data['binary_sha256'],data['scratch_initial_bytes'])


if __name__=='__main__':main()
