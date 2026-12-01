#!/usr/bin/env python3
"""CPU preparation: direct-ring consumer probe + separate opt-in real reader for exact B2 motion."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

import grid_variant_build as g
import mixed_motion_b2_engine as eng
import mixed_motion_b2_stage as stage
import mixed_wide_reader_prepare as ab
from mixed_wide_compare import inventory

REPORT=eng.REPORT/'reader-private';ROOT=g.UP/'rife-motion-b2-reader-v1';RING=g.UP/'rife-motion-b2-ring-v1';REC=REPORT/'prepare-v2.json';FIRST=REPORT/'prepare-v1.json'
RING_BIN=RING/'direct-ring-probe';RING_CAP=256*1024**2;READER_CAP=256*1024**2


def compile_obj(db,name,src,obj,extra=()):
    spec=next(x for x in db if x['file'].endswith('/'+name));raw=shlex.split(spec['command']);args=[raw[0],*extra];i=1
    while i<len(raw):
        a=raw[i];i+=1
        if a=='-o':i+=1;continue
        if a=='-c' or a==spec['file']:continue
        args.append(a.replace(str(g.UP/'src/src'),str(g.BASE/'src')).replace(str(g.UP/'src/tests/support'),str(g.BASE/'tests/support')))
    args+=['-Werror','-c',str(src),'-o',str(obj)];subprocess.run(args,check=True,cwd=spec['directory'],timeout=180);return args


def link(target,replacements,output):
    line=subprocess.check_output(['ninja','-C',str(g.BUILD),'-t','commands',target],text=True).splitlines()[-1];args=shlex.split(line);assert args[:2]==[':','&&'] and args[-2:]==['&&',':'];args=args[2:-2]
    for old,new in replacements.items():assert args.count(old)==1;args=[str(new) if x==old else x for x in args]
    args=[x for x in args if not x.startswith('-Wl,--dependency-file=')];args[args.index('-o')+1]=str(output);subprocess.run(args,check=True,cwd=g.BUILD,timeout=120);return args


def ring_build(db,refined=False):
    if not refined:RING.mkdir();[ (RING/n).mkdir() for n in stage.SCENES ];(RING/'cache').mkdir()
    else:assert all(not list((RING/n).iterdir()) for n in (*stage.SCENES,'cache'))
    code=(g.HERE/'mixed_motion_probe.inc').read_text();prefix=code[:code.index('void motion_case(')]
    probe=REPORT/f'direct-ring-probe-v{2 if refined else 1}.inc';probe.write_text(f'#define KIRARI_PRIVATE_B2_STAGE "{stage.DEST}"\n#define KIRARI_PRIVATE_B2_RING "{RING}"\n'+prefix+(g.HERE/'mixed_motion_b2_ring_probe.inc').read_text())
    binary=RING/'direct-ring-probe-v2' if refined else RING_BIN;assert not binary.exists()
    with tempfile.TemporaryDirectory(prefix='ring-compile-',dir=RING) as temp:
        d=Path(temp);original=(g.HERE/'stage_probe.inc').read_text();helpers=original[original.index('namespace kirari::gpu::vk::test {'):original.index('TEST_CASE("Diagnostic étage')];inc=d/'helpers.inc';inc.write_text(original[:original.index('namespace kirari::gpu::vk {')]+helpers+'} // namespace kirari::gpu::vk::test\n')
        wrapper=d/'ring.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{inc}"\n#include "{probe}"\n')
        obj=d/'rife_fused_chain_test.cpp.o';compile_cmd=compile_obj(db,'tests/unit/vk_backend/rife_fused_chain_test.cpp',wrapper,obj,('-I'+str(g.BASE/'tests/unit/vk_backend'),'-I'+str(d)))
        link_cmd=link('kirari_vk_backend_tests',{'tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/rife_fused_chain_test.cpp.o':obj},binary)
    return {'binary':str(binary),'sha256':g.sha(binary),'source_sha256':g.sha(probe),'compile':compile_cmd,'link':link_cmd,'cap_bytes':RING_CAP}


def app_source():
    base=g.BASE/'src/app/play/chain_rife.cpp';assert g.sha(base)==g.sha(g.UP/'src/src/app/play/chain_rife.cpp')
    src=base.read_text();r=g.replace;src=r(src,'#include <cstdint>','#include <cstdint>\n#include <cstdlib>\n#include <string_view>')
    src=r(src,'  bool fused_wanted = false;','  bool fused_wanted = false;\n  bool private_b2_motion = false;')
    src=r(src,'  auto derived = motion_model(rife_model, models_dir);','''  if (private_b2_motion) {
    const Fused tried = try_fused(c.geometry, true, c.rife_motion);
    if (tried == Fused::Closed) return false;
    if (tried == Fused::Stopped) return stage_refused(std::move(*stopped), ChainStage::Motion);
    if (tried == Fused::Loaded) return true;
    // Le prototype ne rend pas soudain qualifié le graphe entier mouvement Vulkan.
    log->warn("RIFE motion B2 privé refusé : repli image entière, pas de motion entière Vulkan");
    return true;
  }
  auto derived = motion_model(rife_model, models_dir);''')
    src=r(src,'  const bool image_only = rife_image_required(p.options.rife_image, c.backend->capabilities().name);','''  const char* opt = std::getenv("KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE");  // env: banc privé
  private_b2_motion = use_rife && !p.options.rife_image && opt != nullptr && std::string_view(opt) == "1" &&
      c.backend->capabilities().name == "vulkan" && fused_wanted && !settings.cubic_warp &&
      c.geometry.padded_width == 1920 && c.geometry.padded_height == 1088 &&
      core::to_utf8(rife_model.filename()) == "rife_v4.25.onnx";
  if (private_b2_motion) log->info("RIFE motion B2 privé demandé (lecteur opt-in, forme exacte)");
  const bool image_only = rife_image_required(p.options.rife_image, c.backend->capabilities().name) && !private_b2_motion;''')
    return base,src


def main():
    assert not FIRST.exists() and not REC.exists() and not ROOT.exists() and not RING.exists() and shutil.disk_usage(g.UP).free>RING_CAP+READER_CAP+512*1024**2
    report=eng.REPORT;stage_rec=json.loads(stage.RESULT.read_text());engine=json.loads(eng.RESULT.read_text());ab_rec=json.loads(ab.REC.read_text());quality={}
    for scene in stage.SCENES:
        path=report/f'gpu-425-1080-{scene}-v1.json';q=json.loads(path.read_text());assert q['status']=='completed' and q['admitted_55db']
        assert all(g.sha(stage.DEST/'425-1080'/scene/n)==h for n,h in q['raw_sha256'].items());quality[scene]={'receipt_sha256':g.sha(path),'raw_sha256':q['raw_sha256']}
    assert g.sha(ab_rec['clip']['file'])==ab_rec['clip']['sha256']
    REPORT.mkdir();ROOT.mkdir();db=json.loads((g.BUILD/'compile_commands.json').read_text());ring=ring_build(db)
    base,src=app_source();overlay=REPORT/'chain_rife.cpp';overlay.write_text(src)
    bin_dir=ROOT/'bin';bin_dir.mkdir();module=bin_dir/'kirari_backend_vulkan.so';shutil.copy2(engine['module']['file'],module);assert g.sha(module)==engine['module']['sha256']
    stock=g.BUILD/'src/app/libkirari_app.a';app=bin_dir/'kirari'
    with tempfile.TemporaryDirectory(prefix='reader-compile-',dir=ROOT) as temp:
        d=Path(temp);obj=d/'chain_rife.cpp.o';compile_cmd=compile_obj(db,'src/app/play/chain_rife.cpp',overlay,obj)
        archive=d/'libkirari_app.a';shutil.copy2(stock,archive);members=subprocess.check_output(['ar','t',str(archive)],text=True).splitlines();assert members.count(obj.name)==1
        subprocess.run(['ar','rcs',str(archive),str(obj)],check=True);assert subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()==members
        archive_hash=g.sha(archive);link_cmd=link('kirari',{'src/app/libkirari_app.a':archive},app);object_hash=g.sha(obj)
    assert 'kirari' in subprocess.check_output([str(app),'--version'],text=True,timeout=15).lower()
    for n in ('models','luts'):(bin_dir/n).symlink_to(g.UP/'cert-exact-stage/stage'/n,target_is_directory=True)
    folder=ROOT/'profile';cache_root=folder/'profil/.cache/kirari';cache=cache_root/'engines/vulkan';cache.mkdir(parents=True);derived=cache_root/'modeles';derived.mkdir()
    stress=json.loads((report/'gpu-425-1080-stress1080-v1.json').read_text());nia=json.loads((report/'gpu-425-1080-nia1080-v1.json').read_text());assert stress['cache_after']==nia['cache_after'] and nia['cache_sha_inode_mtime_unchanged']
    src_cache=stage.DEST/'425-1080/cache/vulkan';assert inventory(src_cache)==nia['cache_after']
    for n,v in nia['cache_after'].items():shutil.copy2(src_cache/n,cache/n);assert g.sha(cache/n)==v['sha256']
    for p in src_cache.glob('pipelines-*.bin'):shutil.copy2(p,cache/p.name)
    for n,h in stage_rec['models_sha256'].items():shutil.copy2(stage.DEST/'models'/n,derived/n);assert g.sha(derived/n)==h
    settings=folder/'settings';settings.mkdir();template=ab.REPORT/'abba-425-1080-v2/b1/play.toml';text=template.read_text()
    text=g.replace(text,'rife_fused = true','rife_fused = true\nkeep_poses = false\npan_lock = false\nmotion_720p = false\npair_scale = false\nstrong_middle = false')
    old=[line for line in text.splitlines() if line.startswith('install_dir = ')];assert len(old)==1;text=g.replace(text,old[0],f'install_dir = "{settings/"moteurs"}"');(settings/'play.toml').write_text(text)
    # Actual shader byte identity in ring probe, stock app companion backend and B2 backend.
    binary=RING_BIN.read_bytes();module_bytes=module.read_bytes();gl=g.BUILD/'src/gpu/vulkan/compute/kirari_vk_compute_spirv';shaders={}
    for n in ('warp_blend_ring_f16','warp_blend_ring'):
        p=gl/(n+'.spv');blob=p.read_bytes();assert blob in binary and blob in module_bytes;shaders[n]=g.sha(p)
    data={'scope':'CPU-only, same actual RIFE B2 motion quality fixtures, direct ring consumer stage before true reader native1×, no SPAN first; private app opt-in, stock fallbacks preserved',
          'gpu_accessed':False,'clip':ab_rec['clip'],'model':ab_rec['contracts']['425-1080']['whole'],'quality':quality,'ring_probe':ring,'ring_shader_exact_both':shaders,
          'app':str(app),'app_sha256':g.sha(app),'stock_app_sha256':g.sha(g.BUILD/'src/app/kirari'),'module':str(module),'module_sha256':g.sha(module),'original_tu_sha256':g.sha(base),'private_tu_sha256':g.sha(overlay),
          'object_sha256':object_hash,'archive_sha256':archive_hash,'compile':compile_cmd,'link':link_cmd,
          'cache':str(cache),'cache_initial':inventory(cache),'models':str(derived),'models_sha256':stage_rec['models_sha256'],'settings':str(settings),'settings_sha256':g.sha(settings/'play.toml'),'profile':str(folder),'reader_cap_bytes':READER_CAP}
    data['scratch_initial_bytes']=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file() and not p.is_symlink());assert data['scratch_initial_bytes']<READER_CAP-32*1024**2
    FIRST.write_text(json.dumps(data,indent=2)+'\n');print('CPU direct ring and private reader ready',data['app_sha256'],ring['sha256'])


def refine():
    assert FIRST.is_file() and not REC.exists();data=json.loads(FIRST.read_text());assert g.sha(data['app'])==data['app_sha256'] and g.sha(data['module'])==data['module_sha256'] and g.sha(data['ring_probe']['binary'])==data['ring_probe']['sha256']
    old=data['ring_probe'];new=ring_build(json.loads((g.BUILD/'compile_commands.json').read_text()),True);blob=Path(new['binary']).read_bytes()
    gl=g.BUILD/'src/gpu/vulkan/compute/kirari_vk_compute_spirv'
    assert all(g.sha(gl/(n+'.spv'))==h and (gl/(n+'.spv')).read_bytes() in blob for n,h in data['ring_shader_exact_both'].items())
    data.update(ring_probe=new,first_prepare_sha256=g.sha(FIRST),first_ring_probe=old,refinement='CPU-only: retain both images/semaphores and distinct slot indices to avoid handle reuse between 1x and 2x; no GPU or data changes')
    REC.write_text(json.dumps(data,indent=2)+'\n');print('CPU direct ring v2 PASS',new['sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--refine-ring-only',action='store_true');a=p.parse_args();refine() if a.refine_ring_only else main()
