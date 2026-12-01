#!/usr/bin/env python3
"""CPU private offline full-chain export profile, public SPAN exact, stock vs dual+conf."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BUILD=UP/'build';BASE=UP/'rc115-stack-only-candidate';REPORT=HERE.parent;TF=REPORT/'slang-cubecl/tfix-glue';COR=TF/'backend-private-corrected-v1';LEVELS=TF/'backend-private-levels-v1';PUB=TF/'backend-public-catalog-v1';CONF=REPORT/'tfix-conf-pack-reuse-v1';DUAL=UP/'portable-combined-dual-conf-v1';DEST=UP/'portable-full-export-v1';CAP=300*1024**2
REC=HERE/'prepare.json';SOURCE=ROOT/'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv';HIST=SOURCE.parent/'rife425/rapport.json';STOCK=UP/'tfix-vulkan-public-catalog-v1';PREV=REPORT/'combined-private-qualification/strict-v2';OLD=PREV/'reader-425-1080-bilinear-v2'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def r(txt,old,new):assert txt.count(old)==1,old;return txt.replace(old,new)


def run(argv,name,timeout=180):
    args=list(map(str,argv));log=HERE/(name+'.log')
    with log.open('x') as out:out.write(shlex.join(args)+'\n');out.flush();subprocess.run(args,cwd=BUILD,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=timeout)
    return args


def cmd(path):return shlex.split(Path(path).read_text().splitlines()[0])


def output(argv,out):a=list(argv);a[a.index('-o')+1]=str(out);return a


def copy_reflink(src,dst):
    subprocess.run(['cp','--reflink=always','--preserve=mode,timestamps',str(src),str(dst)],check=True,timeout=30);assert sha(src)==sha(dst)


def inventory(cache):return {x.name:{'sha256':sha(x),'bytes':x.stat().st_size,'inode':x.stat().st_ino,'mtime_ns':x.stat().st_mtime_ns} for x in sorted([*cache.glob('*.ajpvk'),*cache.glob('autotune.tsv')])}


def abi(path):
    import ctypes
    lib=ctypes.CDLL(str(path));lib.kirari_backend_abi.restype=ctypes.c_int;lib.kirari_backend_layout.restype=ctypes.c_uint64
    return [lib.kirari_backend_abi(),f'{lib.kirari_backend_layout():016x}',sorted(x.split()[-1] for x in subprocess.check_output(['nm','-D','--defined-only',str(path)],text=True).splitlines())]


def member_hash(path,member):return hashlib.sha256(subprocess.check_output(['ar','p',str(path),member])).hexdigest()


def override_link(argv,arc,obj,destination,name):
    old=[x for x in argv if x==str(arc)];assert len(old)==1;args=output(argv,destination);args.insert(args.index(old[0]),str(obj));mapfile=DEST/(name+'.map');args.insert(1,'-Wl,-Map,'+str(mapfile));run(args,name+'.link');m=mapfile.read_text();assert str(obj) in m and str(arc)+'('+obj.name+')' not in m;return {'argv':args,'archive_sha256':sha(arc),'map_sha256':sha(mapfile),'old_member_not_extracted':True}


def main():
    assert not REC.exists() and not DEST.exists() and shutil.disk_usage(UP).free>CAP+128*1024**2
    hist=json.loads(HIST.read_text());assert sha(SOURCE)==hist['source_sha256'] and hist['same_format_and_pts'] and hist['valid_cadence'];srs=SOURCE.stat()
    combined=json.loads((CONF/'combined-dual/build.json').read_text());public=json.loads((PUB/'preflight-reader.json').read_text());baseapp=Path(public['reader']);assert sha(baseapp)==public['reader_sha256']==combined['reader_sha256'];assets=baseapp.parent;assert sha(assets/'kirari_backend_vulkan.so')==public['module_sha256'] and sha(combined['module'])==combined['module_sha256']
    DEST.mkdir();obj=DEST/'objects';obj.mkdir();src=DEST/'src';src.mkdir()
    # App export profile after exact queue drain, before backend destruction. Does not instrument normal playback.
    appsrc=src/'export_run.cpp';orig=BASE/'src/app/play/export_run.cpp';old=orig.read_text();new=r(old,'  prepared->reset();\n\n  if (interrupted == ExportEnd::Quit)', '''  c.backend->drain();
  if (auto* ops = c.backend->kernels()) {
    for (const auto& s : ops->gpu_profile())
      log->info("EXPORT_GPU_STAGE {} | {} | {:.6f} | {:.6f} | {:.6f}",
                s.name, s.count, s.total_ms, s.median_ms, s.p95_ms);
  }
  prepared->reset();

  if (interrupted == ExportEnd::Quit)''');appsrc.write_text(new)
    db=json.loads((BUILD/'compile_commands.json').read_text());row,=[x for x in db if x['file'].endswith('/app/play/export_run.cpp')];argv=shlex.split(row['command']);argv=[argv[0],'-I'+str(PUB/'overlay/src'),'-I'+str(LEVELS/'overlay/src'),'-I'+str(COR/'overlay/src'),*[x.replace(str(UP/'src'),str(BASE)) if x!=row['file'] else str(appsrc) for x in argv[1:]],'-Werror'];appobj=obj/'export_run.cpp.o';run(output(argv,appobj),'export.compile')
    app=DEST/'kirari';app_arc=UP/'tfix-vulkan-private-levels-v1/libkirari_app_diagnostic.a';app_link=override_link(cmd(LEVELS/'relink-logs/diagnostic.link.log'),app_arc,appobj,app,'app')
    # Identical added two stage scopes for the real TemporalFix encoder/window on each module.
    backsrc=src/'vulkan_backend.cpp';b0=COR/'overlay/src/gpu/vulkan/backend/vulkan_backend.cpp';b1=r(b0.read_text(),'    return tfix->enqueue(*queue_, inputs, outputs);','''    const StageClock::Scope timed(clock, inputs.size() == 1 ? "TFix export encode" : "TFix export fenêtre");
    return tfix->enqueue(*queue_, inputs, outputs);''');backsrc.write_text(b1)
    variants={};orig_mod={'stock':assets/'kirari_backend_vulkan.so','dual_conf':Path(combined['module'])}
    for v in ('stock','dual_conf'):
        stage=DEST/v/'bin';stage.mkdir(parents=True);stage_app=stage/'kirari';copy_reflink(app,stage_app)
        for name in ('models','fonts','lib','luts','engines.lock','kirari.png'):
            f=assets/name;assert f.exists();(stage/name).symlink_to(f.resolve(),target_is_directory=f.is_dir())
        comp=cmd(PUB/'relink-logs/vulkan_backend.cpp.compile.log') if v=='stock' else combined['commands']['vulkan_backend.cpp'];assert str(b0) in comp;comp=[str(backsrc) if x==str(b0) else x for x in comp];bo=obj/v/'vulkan_backend.cpp.o';bo.parent.mkdir();run(output(comp,bo),v+'.backend.compile')
        arc=(STOCK if v=='stock' else DUAL)/'libkirari_vk_backend.a';link=cmd(PUB/'relink-logs/module.link.log') if v=='stock' else combined['commands']['link'];module=stage/'kirari_backend_vulkan.so';linkproof=override_link(link,arc,bo,module,v+'.module');assert abi(module)==abi(orig_mod[v])
        variants[v]={'app':str(stage_app),'app_sha256':sha(stage_app),'module':str(module),'module_sha256':sha(module),'prior_module_sha256':sha(orig_mod[v]),'backend_object_sha256':sha(bo),'link':linkproof}
    # Source cache clones with exact public plans, no local catalogue import, Btrfs reflinks only.
    oldstock=json.loads((CONF/'reader-qualification/prepare-v1.json').read_text());stockprof=Path(oldstock['profiles']['base']['folder']);stockcache=Path(oldstock['profiles']['base']['cache']);assert inventory(stockcache)==oldstock['profiles']['base']['cache_initial']
    oldcommand=json.loads((OLD/'mixed-on.command.json').read_text());oldcfg=Path(next(x.split('=',1)[1] for x in oldcommand['argv'] if x.startswith('--data-dir=')));dualprof=oldcfg.parent;dualcache=dualprof/'profil/.cache/kirari/engines/vulkan';assert inventory(dualcache)==oldcommand['inventory_before']
    settings=(OLD/'mixed-on.play.toml').read_text();assert 'temporal_fix = "light"' in settings and 'upscale = true' in settings and 'cubic_warp = false' in settings and 'fast_precision = false' in settings
    # The common settings must deliberately request fused RIFE; stock backend capabilities refuse it and use the exact whole plan.
    assert 'rife_fused = true' in settings
    for v,oldprofile,oldcache in (('stock',stockprof,stockcache),('dual_conf',dualprof,dualcache)):
        profile=DEST/v;root=profile/'profil/.cache/kirari';cache=root/'engines/vulkan';cache.mkdir(parents=True);models=root/'modeles';models.mkdir();oldmodels=oldprofile/'profil/.cache/kirari/modeles'
        for f in oldcache.iterdir():
            if f.is_file() and (f.suffix in ('.ajpvk','.bin') or f.name=='autotune.tsv'):copy_reflink(f,cache/f.name)
        derived={}
        for f in oldmodels.iterdir():
            if f.is_file():copy_reflink(f,models/f.name);derived[f.name]=sha(f)
        cfg=profile/'settings';cfg.mkdir();line=next(x for x in settings.splitlines() if x.startswith('install_dir = '));text=r(settings,line,f'install_dir = "{cfg/"moteurs"}"');(cfg/'play.toml').write_text(text)
        variants[v].update(profile=str(profile),cache=str(cache),cache_initial=inventory(cache),settings=str(cfg),settings_sha256=sha(cfg/'play.toml'),models=str(models),derived_sha256=derived)
    splan=lambda z:next((n,i['sha256']) for n,i in z['cache_initial'].items() if n.startswith('2x_Anime'))
    assert splan(variants['stock'])==splan(variants['dual_conf']) and splan(variants['stock'])[1]=='9964f00d2d35acd6284e26fde171280d9b036911597754f3628ad3dbd6718574'
    tplan=lambda z:{n:i['sha256'] for n,i in z['cache_initial'].items() if 'tfix-vk-private4' in n};assert len(tplan(variants['stock']))==5 and tplan(variants['stock'])==tplan(variants['dual_conf'])
    span=assets/'models/onnx'/Path(public['models']['--model=']['relative']).name;rife=assets/'models/rife/rife_v4.25.onnx';assert sha(span)==hist['model_sha256'] and sha(rife)==hist['motion_sha256']
    # Exact original reference format and PTS used as mechanical guard (not an equivalence oracle across temporal pipelines).
    ref=hist['variants']['hybride'];assert ref['decoded_frames']==47
    rec={'scope':'real 1-s 4K FFV1 offline source-cut, public-stock whole RIFE+TFix private4 vs dual image+two-phase TFix conf, common SPAN C64, explicit bilinear and image mode, grade OFF; StageClock export only; no GPU yet','gpu_accessed':False,'source':{'path':str(SOURCE),'sha256':hist['source_sha256'],'bytes':srs.st_size,'inode':srs.st_ino,'mtime_ns':srs.st_mtime_ns},'historical_sha256':sha(HIST),'reference':{'format':ref['format'],'pts':ref['pts'],'frames':47},'span':{'path':str(span),'sha256':sha(span)},'rife':{'path':str(rife),'sha256':sha(rife)},'app_link':app_link,'app_source_sha256':sha(appsrc),'backend_source_sha256':sha(backsrc),'variants':variants,'cap_exclusive_bytes':CAP,'public_lib':str(assets/'lib'),'max_process_s':180,'same_inputs':'47 expected exact PTS, count equality stage inputs and RIFE/SPAN/TFix; no extrapolation if different','profile_mode':'reflink-only'};REC.write_text(json.dumps(rec,indent=2)+'\n');print('CPU offline full export ready',sha(REC))


if __name__=='__main__':main()
