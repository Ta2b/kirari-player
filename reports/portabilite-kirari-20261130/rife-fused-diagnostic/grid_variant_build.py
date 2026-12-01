#!/usr/bin/env python3
"""Private shader-only RIFE v1 grid variant; compile/link on CPU and stage unchanged piece caches."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BASE=UP/'rc115-stack-only-candidate';BUILD=UP/'build'
OLD=Path('/dev/shm/kirari-rife-stage');NEW=Path('/dev/shm/kirari-rife-stage-grid-v1')
BINARY=Path('/dev/shm/kirari-rife-stage-probe-grid-v1');RECEIPT=HERE/'grid-variant-build-v1.json'
GLSL=BASE/'src/kernels/glsl'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace(text,old,new):assert text.count(old)==1,old;return text.replace(old,new)


FORMULA='''// Diagnostic, original ONNX v1 normalized grid. Its four planes are FP16 storage promoted to FP32.
// The two multiply/add steps follow the independent whole-grid oracle; no contraction, no extra rounding.
FusedTap onnx_grid_tap(float bx, float by, float sx, float sy, float fx, float fy, uint w, uint h) {
  precise float gx = bx + fx * sx;
  precise float gy = by + fy * sy;
  precise float ix = (gx + 1.0) * (float(w - 1u) * 0.5);
  precise float iy = (gy + 1.0) * (float(h - 1u) * 0.5);
  ix = min(max(ix, 0.0), float(w - 1u));
  iy = min(max(iy, 0.0), float(h - 1u));
  FusedTap t;
  t.x0=uint(ix); t.y0=uint(iy);
  t.x1=min(t.x0+1u,w-1u); t.y1=min(t.y0+1u,h-1u);
  t.wx=ix-float(t.x0); t.wy=iy-float(t.y0);
  return t;
}

'''
GLUE_CALL='FusedTap tap = onnx_grid_tap(float(input_planes.v[7u * plane + i]), float(input_planes.v[8u * plane + i]), float(input_planes.v[9u * plane + i]), float(input_planes.v[10u * plane + i]), fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);'
PRIVATE_RUN='''// Private shader override only; no ABI, piece graph, cache layout, push or descriptor changes.
Done grid_private_run(PipelineCache& pipelines, Recorder& recorder, std::string_view shader,
                      std::span<const std::uint32_t> words, std::span<const std::uint32_t> constants,
                      std::span<const BufferView> buffers, std::span<const std::byte> push,
                      std::array<std::uint32_t,3> groups) {
  auto pipeline = pipelines.get({.shader=shader, .constants=constants,
                                 .buffers=static_cast<std::uint32_t>(buffers.size()),
                                 .push_bytes=static_cast<std::uint32_t>(push.size()), .spirv=words});
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch(**pipeline, buffers, {}, push, groups, DispatchOrder::AfterPrevious);
}

'''


def main():
    global NEW,BINARY,RECEIPT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compile-stage-cpu',action='store_true',required=True);p.add_argument('--next-scenes',action='store_true');args_cli=p.parse_args()
    if args_cli.next_scenes:
        NEW=Path('/dev/shm/kirari-rife-stage-grid-next-v1');BINARY=Path('/dev/shm/kirari-rife-stage-probe-grid-next-v1');RECEIPT=HERE/'grid-next-build-v1.json'
    assert not any(x.exists() for x in (NEW,BINARY,RECEIPT)) and shutil.disk_usage('/dev/shm').free>180*1024**2
    comparison=json.loads((HERE/'grid-teacher-v1.json').read_text());assert comparison['finish_only_normalized_actual_gpu_X4Y4']['db_unit']>=55
    stage=json.loads((HERE/'rife425-calibration-stage-gpu.json').read_text());cache=OLD/'cache/vulkan';pieces=sorted(cache.glob('*.ajpvk'));assert len(pieces)==6
    prior=json.loads((HERE/'stage-gpu-v1-cache-cpu.json').read_text());assert all(sha(cache/n)==r['sha256'] for n,r in prior['artifacts'].items())
    assert all(sha(OLD/n)==digest for n,digest in stage['gpu_stages']['sha256'].items())
    db=json.loads((BUILD/'compile_commands.json').read_text())
    def entry(suffix):return next(x for x in db if x['file'].endswith(suffix))
    records={'scope':'CPU-only shader prototype, 384x640 RIFE4.25 image bilinear; no GPU or production','piece_artifact_sha256':{p.name:sha(p) for p in pieces},'commands':{},'shader':{}}
    with tempfile.TemporaryDirectory(prefix='kirari-rife-grid-compile-',dir='/dev/shm') as tmp:
        d=Path(tmp);gl=d/'glsl';gl.mkdir();header=d/'gpu/vulkan/backend/rife_fused_engine.h';header.parent.mkdir(parents=True)
        h=(BASE/'src/gpu/vulkan/backend/rife_fused_engine.h').read_text();header.write_text(replace(h,'  std::uint64_t encodes() const { return encodes_; }','  std::uint64_t encodes() const { return encodes_; }\n  std::vector<std::pair<std::string, Tensor>> diagnostic_stages() const;'))
        common=(GLSL/'rife_fused.glsl').read_text();(gl/'rife_fused.glsl').write_text(replace(common,'float mix4(',FORMULA+'float mix4('))
        words=[]
        for name,old in [('glue','FusedTap tap = pixel_tap(px, py, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);'),('finish','FusedTap tap = pixel_tap(x, y, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);')]:
            src=gl/f'rife_fused_{name}.comp';src.write_text(replace((GLSL/src.name).read_text(),old,GLUE_CALL));spv=d/(name+'.spv')
            cmd=['/usr/bin/glslc','--target-env=vulkan1.2','-Werror','-O','-I',str(gl),'-I',str(GLSL),'-I',str(BUILD/'src/kernels/glsl'),'-DKIRARI_TENSOR_F16','-o',str(spv),str(src)]
            subprocess.run(cmd,check=True);subprocess.run(['/usr/bin/spirv-val','--target-env','vulkan1.2',str(spv)],check=True)
            dis=subprocess.check_output(['/usr/bin/spirv-dis',str(spv)],text=True);assert 'NoContraction' in dis
            data=spv.read_bytes();assert len(data)%4==0;values=struct.unpack('<'+'I'*(len(data)//4),data)
            words.append('inline constexpr std::uint32_t grid_'+name+'[]={'+','.join(hex(v)+'u' for v in values)+'};')
            records['shader'][name]={'source_sha256':sha(src),'shared_glsl_sha256':sha(gl/'rife_fused.glsl'),'spirv_sha256':sha(spv),'words':len(values),'no_contraction_decorations':dis.count('NoContraction')}
            records['commands'][name]=cmd
        (d/'private_grid_spirv.h').write_text('#pragma once\n#include <cstdint>\nnamespace kirari::gpu::vk {\n'+'\n'.join(words)+'\n}\n')
        engine=BASE/'src/gpu/vulkan/backend/rife_fused_engine.cpp';text=engine.read_text()
        text=replace(text,'#include "gpu/vulkan/backend/rife_fused_engine.h"','#include "gpu/vulkan/backend/rife_fused_engine.h"\n#include "private_grid_spirv.h"')
        text=replace(text,'Done record_rife_fused_glue(',PRIVATE_RUN+'Done record_rife_fused_glue(')
        text=replace(text,'return detail::run(pipelines, recorder, "rife_fused_glue", Precision::F16, {}, buffers, {},','if (height!=384 || width!=640 || plan.blocks!=5) return refuse(RefusalCode::FeatureUnavailable,"private grid fixture only");\n  return grid_private_run(pipelines, recorder, "rife_fused_grid_glue_v1_f16", grid_glue, {}, buffers,')
        text=replace(text,'return detail::run(pipelines, recorder, "rife_fused_finish", Precision::F16, constants, buffers, {},','if (height!=384 || width!=640 || plan.blocks!=5 || motion || warp!=kernels::RifeWarp::Bilinear) return refuse(RefusalCode::FeatureUnavailable,"private grid image fixture only");\n  return grid_private_run(pipelines, recorder, "rife_fused_grid_finish_v1_f16", grid_finish, constants, buffers,')
        private_engine=d/'rife_fused_engine.cpp';private_engine.write_text(text)
        probe=(HERE/'stage_probe.inc').read_text()
        if args_cli.next_scenes:
            # Deux nouveaux cas, aucun reroll de calibration : mêmes buffers/encodes, consommateur crop/ring avant readback.
            probe=make_next_probe(probe)
            prior_grid=json.loads((HERE/'grid-variant-build-v1.json').read_text())
            assert all(records['shader'][name]['spirv_sha256']==prior_grid['shader'][name]['spirv_sha256'] for name in ('glue','finish'))
        else:
            probe=replace(probe,'/dev/shm/kirari-rife-stage','/dev/shm/kirari-rife-stage-grid-v1');probe=replace(probe,'[.rife_stage_diag]','[.rife_stage_grid_v1]')
        inc=d/'grid_probe.inc';inc.write_text(probe)
        stock_test=BASE/'tests/unit/vk_backend/rife_fused_chain_test.cpp';wrapper=d/'probe.cpp';wrapper.write_text(f'#include "{stock_test}"\n#include "{inc}"\n')
        def compile_(spec,src,obj):
            raw=shlex.split(spec['command']);args=[raw[0],'-I'+str(d),'-I'+str(BASE/'tests/unit/vk_backend')];i=1
            while i<len(raw):
                a=raw[i];i+=1
                if a=='-o':i+=1;continue
                if a=='-c' or a==spec['file']:continue
                args.append(a.replace(str(UP/'src/src'),str(BASE/'src')).replace(str(UP/'src/tests/support'),str(BASE/'tests/support')))
            args+=['-O1','-c',str(src),'-o',str(obj)];subprocess.run(args,check=True,cwd=spec['directory']);records['commands'][obj.name]=args
        for rel in ('src/gpu/vulkan/backend/rife_fused_engine.cpp','src/gpu/vulkan/backend/net_build.cpp','src/gpu/vulkan/compute/queue.cpp','src/gpu/vulkan/compute/memory.cpp','tests/unit/vk_backend/backend_rig.cpp','tests/unit/vk_backend/rife_fused_chain_test.cpp'):
            assert (UP/'src'/rel).read_bytes()==(BASE/rel).read_bytes(),rel
        obj=d/'probe.o';engobj=d/'engine-grid.o';compile_(entry('/gpu/vulkan/backend/rife_fused_engine.cpp'),private_engine,engobj);compile_(entry('/rife_fused_chain_test.cpp'),wrapper,obj)
        lines=subprocess.check_output(['ninja','-t','commands','kirari_vk_backend_tests'],text=True,cwd=BUILD).splitlines();link=shlex.split(lines[-1]);assert link[:2]==[':','&&'] and link[-2:]==['&&',':'];link=link[2:-2]
        original='tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/rife_fused_chain_test.cpp.o';assert link.count(original)==1
        link=[str(obj) if a==original else a for a in link if not a.startswith('-Wl,--dependency-file=')];link.insert(link.index(str(obj))+1,str(engobj));link[link.index('-o')+1]=str(BINARY)
        subprocess.run(link,check=True,cwd=BUILD);records['commands']['link']=link;records['private_engine_sha256']=sha(private_engine);records['binary_sha256']=sha(BINARY)
    # Keep a distinct stage path, only reuse six exact piece artifacts/tuning, never the source's GPU dumps.
    NEW.mkdir(mode=0o700)
    if args_cli.next_scenes:
        records['scenes']={}
        for scene in ('anime','stress'):
            target=NEW/scene/'cache/vulkan';target.mkdir(parents=True)
            for path in pieces+[cache/'autotune.tsv']:shutil.copy2(path,target/path.name);assert sha(target/path.name)==sha(path)
            sources=['anime-a.f32','anime-b.f32','rife_v4.25-anime-input.f32','rife_v4.25-anime-fused.f32'] if scene=='anime' else ['rife_v4.25-stress-public-input.f32','rife_v4.25-stress-input.f32','rife_v4.25-stress-fused.f32']
            records['scenes'][scene]={'sources':{n:sha(Path('/tmp/kirari-vk-real-diagnosis')/n) for n in sources},'cache':str(target),'autotune_sha256':sha(target/'autotune.tsv')}
    else:
        target=NEW/'cache/vulkan';target.mkdir(parents=True)
        for path in pieces+[cache/'autotune.tsv']:shutil.copy2(path,target/path.name);assert sha(target/path.name)==sha(path)
    records['cache_dir']=str(NEW);records['binary']=str(BINARY);records['autotune_sha256']=sha(target/'autotune.tsv')
    RECEIPT.write_text(json.dumps(records,indent=2)+'\n');print('CPU build/stage PASS',records['binary_sha256'])


def make_next_probe(probe):
    probe=replace(probe,'#include "net_rig.h"','#include "net_rig.h"\n#include "gpu/vulkan/compute/image.h"\n#include "gpu/vulkan/compute/sync.h"\n#include "kernels/ref/color.h"\n#include "kernels/ref/rife.h"')
    probe=replace(probe,'TEST_CASE("Diagnostic étage : RIFE4.25 Vulkan lecture double et scratch", "[.rife_stage_diag]") {\n  constexpr int h = 384, w = 640, source_h = 360;',
                  'void grid_scene(std::string scene) {\n  constexpr int h = 384, w = 640;\n  const int source_h = scene == "stress" ? h : 360;')
    probe=replace(probe,'const fs::path dest = "/dev/shm/kirari-rife-stage";', 'const fs::path dest = fs::path("/dev/shm/kirari-rife-stage-grid-next-v1") / scene;')
    probe=replace(probe,'constexpr auto image_bytes = 3U * w * source_h * sizeof(float);\n  const auto ia = rgb_from(stage_file(dumps / "calibration-a.f32", image_bytes), w, source_h, TensorType::F32);\n  const auto ib = rgb_from(stage_file(dumps / "calibration-b.f32", image_bytes), w, source_h, TensorType::F32);',
                  '''const auto image_bytes = static_cast<std::size_t>(3 * w * source_h) * sizeof(float);
  const fs::path expected_file = dumps / (scene == "stress" ? "rife_v4.25-stress-public-input.f32" : "rife_v4.25-anime-input.f32");
  const auto expected_raw = stage_file(expected_file, static_cast<std::size_t>(11 * h * w) * sizeof(float));
  auto scene_image = [&](bool second) {
    if (scene == "stress") {
      const auto bytes = std::span<const std::byte>(expected_raw).subspan(second ? image_bytes : 0, image_bytes);
      return rgb_from(bytes, w, source_h, TensorType::F32);
    }
    return rgb_from(stage_file(dumps / (scene + (second ? "-b.f32" : "-a.f32")), image_bytes), w, source_h, TensorType::F32);
  };
  const auto ia=scene_image(false), ib=scene_image(true);''')
    probe=replace(probe,'stage_file(dumps / "rife_v4.25-calibration-input.f32",\n                                                           input_bytes * 2U)', 'expected_raw')
    # Reader's GPU consumers submitted immediately after enqueue, no host readback between them.
    probe=replace(probe,'REQUIRE(backend->enqueue(*fused, ins, outs));', '''auto middle=rgb_tensor(*backend,w,source_h,TensorType::F16);
  auto image=require_value(StorageImage::create(backend->context(),backend->memory(),w,source_h));
  auto sem=require_value(TimelineSemaphore::create(backend->context(),0));
  const RingSlotDesc slot{.index=0,.generation=1,.width=w,.height=source_h,
                          .image=detail::to_bits(image.image()),.semaphore=detail::to_bits(sem.handle())};
  REQUIRE(backend->enqueue(*fused, ins, outs));
  REQUIRE(backend->kernels()->rife_crop(out->tensor(),middle->tensor()));
  REQUIRE(backend->kernels()->write_ring(middle->tensor(),slot,{.wait_value=0,.signal_value=1}));
  REQUIRE(backend->context().wait_on_host(sem.at(1)));
  const auto ring=require_value(read_rgba16(backend->context(),backend->memory(),image));''')
    probe=replace(probe,'REQUIRE(exact != output_sentinel);','''REQUIRE(exact != output_sentinel);
  const auto crop=stage_readback(*backend,middle->tensor());
  const auto expected_crop=kernels::ref::rife_crop(rgb_from(exact,w,h,TensorType::F16),kernels::rife_window(w,source_h,w,h));
  REQUIRE(expected_crop);
  CHECK(crop==rgb_bytes(*expected_crop,TensorType::F16));
  const auto expected_ring=kernels::ref::to_rgba16(*expected_crop);
  REQUIRE(expected_ring);
  CHECK(ring==*expected_ring);
  stage_save(dest/"crop.f16",crop);
  stage_save(dest/"ring.rgba16",std::as_bytes(std::span(ring)));''')
    probe=replace(probe,'}\n}  // namespace kirari::gpu::vk::test','''}
TEST_CASE("Diagnostic grille normalisée : anime et consommateur lecteur", "[.rife_stage_grid_next_anime]") { grid_scene("anime"); }
TEST_CASE("Diagnostic grille normalisée : stress historique et consommateur lecteur", "[.rife_stage_grid_next_stress]") { grid_scene("stress"); }
}  // namespace kirari::gpu::vk::test''')
    return probe


if __name__=='__main__':main()
