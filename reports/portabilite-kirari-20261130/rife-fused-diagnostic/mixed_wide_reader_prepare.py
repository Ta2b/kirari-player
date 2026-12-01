#!/usr/bin/env python3
"""CPU-only native 1080 reader A/B prep, exact old stock whole and qualified mixed caches."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import grid_variant_build as g
import mixed_wide_cpu as wide
import mixed_wide_engine as eng
import mixed_wide_stage_build as stage
import mixed_reader_prepare as small
from mixed_reader_cache_audit import fnv,INSPECT

HERE=g.HERE;REPORT=wide.REPORT/'reader-ab';ROOT=g.UP/'rife-wide-reader-ab-v1';REC=REPORT/'prepare-v1.json';BIN=ROOT/'stock-stage-probe'
STOCK_CACHE={
    '425-1080':Path('/dev/shm/kirari-rc11-published.mxqODU/profile-portable-witness-v1/cache/kirari/engines/vulkan/rife_v4.25-2f211e4460a13e57.ajpvk'),
    '422lite-1080':Path('/dev/shm/kirari-rc11-published.mxqODU/profile-portable-rife-lite-witness-v1/cache/kirari/engines/vulkan/rife_v4.22_lite-58d9e0b2a0afd62d.ajpvk'),
}
STOCK_SHA={'425-1080':'afbb1d3eacac909a509c7042fd1fb3f718a273fba8ff0b7d6e56ad8f9d45af02',
           '422lite-1080':'b231e6178f6fc6b120c8cc63bfb72e4992110ed7f9b8cc171c6d5487465b35e5'}
CAP=768*1024**2


def main():
    assert not ROOT.exists() and not REC.exists() and shutil.disk_usage(ROOT.parent).free>CAP+512*1024**2
    REPORT.mkdir(exist_ok=True);ROOT.mkdir();pre=json.loads(wide.RECEIPT.read_text());mod=json.loads(eng.RESULT.read_text());small_source=json.loads(small.REC.read_text())
    assert wide.sha(small.SOURCE)==small_source['source']['sha256']
    stock_app=g.BUILD/'src/app/kirari';stock_module=g.BUILD/'src/gpu/vulkan/backend/kirari_backend_vulkan.so';mixed_module=Path(mod['module']['file']);stage_dir=g.UP/'cert-exact-stage/stage'
    assert wide.sha(stock_app)==mod['reader']['stock_sha256'] and wide.sha(mixed_module)==mod['module']['sha256']
    programs={}
    for v,m in [('stock',stock_module),('mixed',mixed_module)]:
        directory=ROOT/'bin'/v;directory.mkdir(parents=True);app=directory/'kirari';module=directory/'kirari_backend_vulkan.so'
        shutil.copy2(stock_app,app);shutil.copy2(m,module);assert wide.sha(app)==wide.sha(stock_app) and wide.sha(module)==wide.sha(m)
        for n in ('models','luts'):(directory/n).symlink_to(stage_dir/n,target_is_directory=True)
        programs[v]={'app':str(app),'app_sha256':wide.sha(app),'module':str(module),'module_sha256':wide.sha(module)}
    contracts={}
    for case,artifact in STOCK_CACHE.items():
        c=pre['contracts'][case];assert wide.sha(artifact)==STOCK_SHA[case] and wide.sha(c['whole']['file'])==c['whole']['sha256']
        row=subprocess.check_output([str(INSPECT),str(artifact),str(artifact)],text=True,timeout=15).splitlines()[0].split('\t')
        _,model,digest,device,half,lowering,version,shape=row;assert model==c['model'] and digest==c['whole']['sha256'] and shape=='[1,11,1088,1920]' and half=='true'
        assert artifact.stem==model+'-'+fnv('|'.join((model,digest,shape,half,device,lowering,version))+'|strict')
        q=json.loads((wide.REPORT/f'gpu-{case}-nia1080-v1.json').read_text());stress=json.loads((wide.REPORT/f'gpu-{case}-stress1080-v1.json').read_text());assert q['status']==stress['status']=='completed' and q['cache_warm_unchanged']
        contract={'model':model,'whole':c['whole'],'stock_artifact_identity':row,'variants':{},'mixed_quality_receipts':{n:wide.sha(wide.REPORT/f'gpu-{case}-{n}-v1.json') for n in ('stress1080','nia1080')}}
        for v in ('stock','mixed'):
            folder=ROOT/case/v;cache_root=folder/'profil/.cache/kirari';cache=cache_root/'engines/vulkan';cache.mkdir(parents=True);derived=cache_root/'modeles';derived.mkdir()
            src=artifact.parent if v=='stock' else stage.DEST/case/'cache/vulkan'
            keys={artifact.name:STOCK_SHA[case],'autotune.tsv':wide.sha(src/'autotune.tsv')} if v=='stock' else {n:x['sha256'] for n,x in q['cache_after'].items()}
            for n,d in keys.items():shutil.copy2(src/n,cache/n);assert wide.sha(cache/n)==d
            for p in src.glob('pipelines-*.bin'):shutil.copy2(p,cache/p.name)
            if v=='mixed':
                for row in c['pieces']:
                    for n,h in ((row['source_name'],row['source_sha256']),(row['run_name'],row['run_sha256'])):
                        if not (derived/n).exists():shutil.copy2(wide.DEST/'models'/n,derived/n)
                        assert wide.sha(derived/n)==h
                stem=c['pieces'][0]['source_name'].removesuffix('-encode.onnx');manifest=wide.DEST/'models'/(stem+'-image.rifefused');assert manifest.is_file()
                shutil.copy2(manifest,derived/manifest.name)
            settings={}
            for n in ('qualify','a1','a2','b1','b2'):
                d=folder/('settings-'+n);small.config(d,False);p=d/'play.toml';p.write_text(p.read_text().replace('model = "rife_v4.25"',f'model = "{model}"'));settings[n]={'path':str(d),'sha256':wide.sha(p)}
            contract['variants'][v]={'folder':str(folder),'cache':str(cache),'cache_sha256':keys,'derived_sha256':{f.name:wide.sha(f) for f in derived.iterdir() if f.is_file()},'settings':settings}
        for n in ('stress1080','nia1080'):(ROOT/'stock-stage'/case/n).mkdir(parents=True)
        contracts[case]=contract
    clip=ROOT/'scene-cut-native1920x1080.mkv'
    fil='[0:v:0]scale=1920:1080:flags=bicubic,setsar=1,fps=24000/1001,trim=end_frame=96,setpts=PTS-STARTPTS[a];[1:v:0]scale=1920:1080:flags=bicubic,setsar=1,fps=24000/1001,trim=end_frame=96,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]'
    cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-hwaccel','none','-threads','2','-ss','220','-t','4.3','-i',str(small.SOURCE),'-hwaccel','none','-threads','2','-ss','480','-t','4.3','-i',str(small.SOURCE),
         '-filter_complex_threads','2','-filter_complex',fil,'-map','[v]','-an','-sn','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-g','96','-sc_threshold','0','-pix_fmt','yuv420p','-n',str(clip)]
    subprocess.run(cmd,check=True,timeout=90)
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_streams','-show_format','-of','json',str(clip)],timeout=30));st=info['streams'][0];assert (st['width'],st['height'],int(st['nb_read_frames']))==(1920,1080,192)
    raw=subprocess.check_output(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-hwaccel','none','-threads','2','-i',str(clip),'-vf','scale=64:36:flags=area','-pix_fmt','gray','-f','rawvideo','pipe:1'],timeout=30)
    fr=np.frombuffer(raw,np.uint8).reshape(192,36,64).astype(np.float32)/255.;cut=float(np.abs(fr[95]-fr[96]).mean());assert cut>=.08
    # True stock whole-engine quality probe; only one test TU relink, stock archive and no private engine code.
    db=json.loads((g.BUILD/'compile_commands.json').read_text());spec=next(e for e in db if e['file'].endswith('/rife_fused_chain_test.cpp'))
    with tempfile.TemporaryDirectory(prefix='stock-stage-compile-',dir=ROOT) as tmp:
        d=Path(tmp);src=(HERE/'mixed_wide_probe.inc').read_text();r=g.replace
        src=r(src,'const fs::path root="/dev/shm/kirari-rife-wide-stage-v1";',f'const fs::path root="{ROOT}";')
        src=r(src,'  const fs::path models="/dev/shm/kirari-rife-wide-cpu-v1/models";\n','')
        src=r(src,'const fs::path dest=root/contract/scene;','const fs::path dest=root/"stock-stage"/contract/scene;')
        src=r(src,'make_backend(root/contract/"cache",{.strict_precision=true,.rife_fused_for_tests=true})','make_backend(root/contract/"stock/profil/.cache/kirari/engines",{.strict_precision=true})')
        src=r(src,'REQUIRE(backend->capabilities().rife_fused);','REQUIRE_FALSE(backend->capabilities().rife_fused);')
        a=src.index('  const auto manifest=prepare::derive_rife_fused');z=src.index('  auto a=rgb_tensor',a)
        src=src[:a]+'''  auto artifact=backend->build(spec_of(whole),fixed(shape),progress);if(!artifact)FAIL(artifact.error().detail);
  REQUIRE(artifact->cache_key==(contract=="425-1080"?"2f211e4460a13e57":"58d9e0b2a0afd62d"));
  auto loaded=backend->load(*artifact);if(!loaded)FAIL(loaded.error().detail);
  auto* fused=dynamic_cast<VulkanEngine*>(loaded->get());REQUIRE(fused);
'''+src[z:]
        src=r(src,'  CHECK(fused->encodes()==2);\n','')
        src=src.replace('rife_wide_425_','rife_stock_425_').replace('rife_wide_lite_','rife_stock_lite_')
        src='\n'.join(line for line in src.splitlines() if 'rife_wide_lite360_stress' not in line)+'\n'
        inc=d/'stock_probe.inc';inc.write_text(src)
        old=(HERE/'stage_probe.inc').read_text();helper=d/'helpers.inc';helper.write_text(old[:old.index('namespace kirari::gpu::vk {')]+old[old.index('namespace kirari::gpu::vk::test {'):old.index('TEST_CASE("Diagnostic étage')]+'} // namespace kirari::gpu::vk::test\n')
        wrapper=d/'stock.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{helper}"\n#include "{inc}"\n')
        obj=d/'stock.o';raw=shlex.split(spec['command']);args=[raw[0],'-I'+str(d),'-I'+str(g.BASE/'tests/unit/vk_backend')];i=1
        while i<len(raw):
            x=raw[i];i+=1
            if x=='-o':i+=1;continue
            if x=='-c' or x==spec['file']:continue
            args.append(x.replace(str(g.UP/'src/src'),str(g.BASE/'src')).replace(str(g.UP/'src/tests/support'),str(g.BASE/'tests/support')))
        args+=['-O1','-Werror','-c',str(wrapper),'-o',str(obj)];subprocess.run(args,check=True,cwd=spec['directory'],timeout=120)
        line=subprocess.check_output(['ninja','-C',str(g.BUILD),'-t','commands','kirari_vk_backend_tests'],text=True).splitlines()[-1];link=shlex.split(line);assert link[:2]==[':','&&'] and link[-2:]==['&&',':'];link=link[2:-2]
        oldobj='tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/rife_fused_chain_test.cpp.o';assert link.count(oldobj)==1
        link=[str(obj) if x==oldobj else x for x in link if not x.startswith('-Wl,--dependency-file=')];link[link.index('-o')+1]=str(BIN);subprocess.run(link,check=True,cwd=g.BUILD,timeout=120)
        probe_sha=wide.sha(inc)
    rec={'scope':'CPU prep only, 1080 native source both players identical except module, image-only RIFE strict, no SPAN/TFix/grade; old stock cache exact, not rerolled',
         'root':str(ROOT),'cap_bytes':CAP,'clip':{'file':str(clip),'sha256':wide.sha(clip),'frames':192,'duration':float(info['format']['duration']),'cut_mean_luma':cut,'source_sha256':small_source['source']['sha256'],'ffmpeg_argv':cmd},
         'programs':programs,'contracts':contracts,'stock_stage_binary':str(BIN),'stock_stage_binary_sha256':wide.sha(BIN),'stock_stage_probe_source_sha256':probe_sha,'gpu_accessed':False}
    rec['scratch_initial_bytes']=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file() and not p.is_symlink());assert rec['scratch_initial_bytes']<CAP
    REC.write_text(json.dumps(rec,indent=2)+'\n');print('CPU 1080 A/B preparation PASS',rec['stock_stage_binary_sha256'],rec['scratch_initial_bytes'])


if __name__=='__main__':main()
