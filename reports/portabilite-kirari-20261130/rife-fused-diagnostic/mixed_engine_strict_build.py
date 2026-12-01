#!/usr/bin/env python3
"""CPU only: actual private reader-engine archive, exact strict cache, three independent fixture tests."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

import grid_variant_build as g
import mixed_engine_build as eb
from mixed_reader_cache_audit import OUT as AUDIT

HERE=g.HERE;REPORT=eb.REPORT;DEST=Path('/dev/shm/kirari-rife-engine-strict-v1');RESULT=REPORT/'strict-stage-build-v1.json';BIN=DEST/'strict-stage-probe'


def probe_source(*,fix_calibration=False):
    probe=g.make_next_probe((HERE/'stage_probe.inc').read_text())
    start=probe.index('namespace kirari::gpu::vk {');end=probe.index('namespace kirari::gpu::vk::test {');probe=probe[:start]+probe[end:]
    probe=g.replace(probe,'const fs::path dest = fs::path("/dev/shm/kirari-rife-stage-grid-next-v1") / scene;',
                    'const fs::path root="/dev/shm/kirari-rife-engine-strict-v1";\n  const fs::path dest=root/scene;')
    probe=g.replace(probe,'make_backend(dest / "cache", {.rife_fused_for_tests = true})','make_backend(root / "cache", {.strict_precision=true,.rife_fused_for_tests=true})')
    probe=g.replace(probe,'onnx, dest, h, w, prepare::RifeFusedOutput::Image','onnx, root / "models", h, w, prepare::RifeFusedOutput::Image')
    probe=g.replace(probe,'StorageImage::create(backend->context(),backend->memory(),w,source_h)','StorageImage::create(backend->context(),backend->memory(),w,static_cast<std::uint32_t>(source_h))')
    probe=g.replace(probe,'  for (const auto& [name, tensor] : fused->diagnostic_stages()) {\n    stage_save(dest / (name + ".f16"), stage_readback(*backend, tensor));\n  }','  CHECK(fused->encodes()==2);')
    probe=probe.replace('[.rife_stage_grid_next_anime]','[.rife_engine_strict_anime]').replace('[.rife_stage_grid_next_stress]','[.rife_engine_strict_stress]')
    probe=g.replace(probe,'}  // namespace kirari::gpu::vk::test','TEST_CASE("RIFE moteur prive strict calibration", "[.rife_engine_strict_calibration]"){grid_scene("calibration");}\n}  // namespace kirari::gpu::vk::test')
    if fix_calibration:
        # Future only: exact matching archive for calibration; no change to the engine/inputs/outputs.
        probe=g.replace(probe,'dumps / (scene == "stress" ? "rife_v4.25-stress-public-input.f32" : "rife_v4.25-anime-input.f32")',
                        'dumps / (scene == "stress" ? "rife_v4.25-stress-public-input.f32" : "rife_v4.25-" + scene + "-input.f32")')
        # Catch vector expansion produced a 45 Mio log for one failed predicate; retain exact comparison but
        # use scalar bool, so future logs do not print 5.4 million bytes per operand.
        probe=g.replace(probe,'CHECK(exact_input == expected);','REQUIRE(static_cast<bool>(exact_input == expected));')
    return probe


def main():
    assert not DEST.exists() and not RESULT.exists() and shutil.disk_usage('/dev/shm').free>300*1024**2
    audit=json.loads(AUDIT.read_text());pre=json.loads((REPORT/'reader-preflight-v1.json').read_text());engine=json.loads(eb.RESULT.read_text());mixed=json.loads((HERE/'mixed-build-v1.json').read_text())
    private_archive=eb.DEST/'compile/libkirari_vk_backend.a';assert g.sha(private_archive)==engine['archive']['private_sha256']
    cache=Path(pre['cache_root'])/'engines/vulkan';models_src=Path(pre['cache_root'])/'modeles'
    DEST.mkdir();target=DEST/'cache/vulkan';target.mkdir(parents=True);models=DEST/'models';models.mkdir()
    pairs=audit['pairs'];strict={v['reader_name']:v['reader_sha256'] for v in pairs.values()};assert len(strict)==6
    for n,h in strict.items():shutil.copy2(cache/n,target/n);assert g.sha(target/n)==h
    shutil.copy2(cache/'autotune.tsv',target/'autotune.tsv');assert g.sha(target/'autotune.tsv')==audit['autotune_sha256']
    for n,h in pre['derived_model_sha256'].items():shutil.copy2(models_src/n,models/n);assert g.sha(models/n)==h
    for n in ('stress','anime','calibration'):(DEST/n).mkdir()
    assert all(g.sha(v['path'])==v['sha256'] for v in mixed['inputs'].values())
    overlay=REPORT/'overlay/src';header=overlay/'gpu/vulkan/backend/rife_fused_engine.h';assert g.sha(header)==engine['sources']['rife_fused_engine.h']['overlay_sha256']
    db=json.loads((g.BUILD/'compile_commands.json').read_text())
    commands={}
    with tempfile.TemporaryDirectory(prefix='kirari-rife-strict-stage-',dir='/dev/shm') as tmp:
        d=Path(tmp);probe=probe_source(fix_calibration=True)
        inc=d/'strict_probe.inc';inc.write_text(probe)
        wrapper=d/'strict.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{inc}"\n')
        objects={}
        for name,source in [('rife_fused_chain_test.cpp',wrapper),('rife_fused_test.cpp',g.BASE/'tests/unit/vk_backend/rife_fused_test.cpp')]:
            row=next(e for e in db if e['file'].endswith('/'+name) and '/vk_backend/' in e['file']);obj=d/(name+'.o')
            raw=shlex.split(row['command']);args=[raw[0],'-I'+str(overlay),'-I'+str(d),'-I'+str(g.BASE/'tests/unit/vk_backend')];i=1
            while i<len(raw):
                a=raw[i];i+=1
                if a=='-o':i+=1;continue
                if a=='-c' or a==row['file']:continue
                args.append(a.replace(str(g.UP/'src/src'),str(g.BASE/'src')).replace(str(g.UP/'src/tests/support'),str(g.BASE/'tests/support')))
            args+=['-O1','-Werror','-c',str(source),'-o',str(obj)];subprocess.run(args,check=True,cwd=row['directory'],timeout=120);commands[name]=args;objects[name]=obj
        line=subprocess.check_output(['ninja','-C',str(g.BUILD),'-t','commands','kirari_vk_backend_tests'],text=True).splitlines()[-1];link=shlex.split(line);assert link[:2]==[':','&&'] and link[-2:]==['&&',':'];link=link[2:-2]
        for name,obj in objects.items():
            old='tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/'+name+'.o';assert link.count(old)==1;link=[str(obj) if a==old else a for a in link]
        stock='src/gpu/vulkan/backend/libkirari_vk_backend.a';assert link.count(stock)==1;link=[str(private_archive) if a==stock else a for a in link if not a.startswith('-Wl,--dependency-file=')];link[link.index('-o')+1]=str(BIN)
        subprocess.run(link,check=True,cwd=g.BUILD,timeout=120);commands['link']=link
        probe_sha=g.sha(inc)
    rec={'scope':'actual private RifeFusedEngine linked from exact reader archive; strict=true, six real reader keys, no GPU',
         'binary':str(BIN),'binary_sha256':g.sha(BIN),'reader_archive_sha256':g.sha(private_archive),'reader_module_sha256':engine['module']['sha256'],
         'strict_cache_sha256':strict,'autotune_sha256':audit['autotune_sha256'],'derived_model_sha256':pre['derived_model_sha256'],'inputs':mixed['inputs'],
         'probe_source_sha256':probe_sha,'commands':commands,'gpu_accessed':False}
    RESULT.write_text(json.dumps(rec,indent=2)+'\n');print('CPU strict actual engine PASS',rec['binary_sha256'])


if __name__=='__main__':main()
