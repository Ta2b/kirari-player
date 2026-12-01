#!/usr/bin/env python3
"""CPU-only prepare 640x360 cut/EOF fixture, private reader profiles and already qualified cache."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

import numpy as np

import mixed_engine_build as b
import mixed_build as probe

HERE=b.HERE;REPORT=b.REPORT;DEST=b.DEST
PRIVATE=DEST/'qualification';REC=REPORT/'reader-preflight-v1.json'
SOURCE=Path('/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv')
SPAN='2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
sys.path.insert(0,str(b.g.ROOT/'tools/bench/zml'))
from lecture import configuration


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def config(folder,span):
    configuration(folder,'vulkan');p=folder/'play.toml';text=p.read_text()
    text=text.replace('upscale = true',f'upscale = {str(span).lower()}').replace('restore_lines = true','restore_lines = false')
    text=text.replace('span_precision = "balanced"','span_precision = "balanced"\ntemporal_fix = "off"\ntemporal_fix_full = false')
    text=text.replace('factor = 0','factor = 2\nengine = "rife"\nmodel = "rife_v4.25"\nrife_fused = true\ncubic_warp = false\nmotion_precision = "balanced"\nspan_order = "after"')
    text+='\n[updates]\nmode = "never"\n';p.write_text(text);v=tomllib.loads(text)
    assert v['image']['upscale']==span and v['image']['temporal_fix']=='off' and not v['grade']['enabled']
    assert v['interpolation']['factor']==2 and v['interpolation']['rife_fused'] and not v['interpolation']['cubic_warp']
    return sha(p)


def main():
    assert not PRIVATE.exists() and not REC.exists() and SOURCE.is_file()
    build=json.loads(b.RESULT.read_text());stress=json.loads((HERE/'mixed-stress-v1.json').read_text());models=json.loads((HERE/'mixed-build-v1.json').read_text())
    assert build['module']['sha256']==sha(build['module']['file']) and build['reader']['private_sha256']==sha(build['reader']['file'])
    assert stress['status']=='completed' and all(json.loads((HERE/f'mixed-{scene}-v1.json').read_text())['status']=='completed' for scene in ('anime','calibration'))
    PRIVATE.mkdir();clip=PRIVATE/'scene-cut-640x360.mkv';profile=PRIVATE/'profil';xdg=profile/'.cache';cache=xdg/'kirari';eng=cache/'engines/vulkan';derived=cache/'modeles';eng.mkdir(parents=True);derived.mkdir()
    orig_cache=probe.DEST/'cache/vulkan';cache_sha=stress['cache_after']
    for n,d in cache_sha.items():shutil.copy2(orig_cache/n,eng/n);assert sha(eng/n)==d
    shutil.copy2(orig_cache/'autotune.tsv',eng/'autotune.tsv');assert sha(eng/'autotune.tsv')==stress['autotune_after_sha256']
    model_sha={}
    for i,name in enumerate(('encode','bloc0','bloc1','bloc2','bloc3','bloc4')):
        row=models['models'][name];source=probe.s.PARTS/(probe.STEM+name+'.onnx');target=derived/source.name
        shutil.copy2(source,target);assert sha(target)==row['source_sha256'];model_sha[target.name]=sha(target)
        if i<3:
            lifted=Path(row['file']);p=derived/lifted.name;shutil.copy2(lifted,p);assert sha(p)==row['sha256'];model_sha[p.name]=sha(p)
    # Exact two excerpts selected before run, separated by a hard concat, 96 frames each at 23.976 fps.
    # No GPU decode/encode; source is not copied or edited.
    filtergraph='[0:v:0]scale=640:360:flags=bicubic,setsar=1,fps=24000/1001,trim=end_frame=96,setpts=PTS-STARTPTS[a];[1:v:0]scale=640:360:flags=bicubic,setsar=1,fps=24000/1001,trim=end_frame=96,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]'
    argv=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-hwaccel','none','-threads','2','-ss','220','-t','4.3','-i',str(SOURCE),
          '-hwaccel','none','-threads','2','-ss','480','-t','4.3','-i',str(SOURCE),'-filter_complex_threads','2','-filter_complex',filtergraph,
          '-map','[v]','-an','-sn','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-g','96','-sc_threshold','0','-pix_fmt','yuv420p','-n',str(clip)]
    subprocess.run(argv,check=True,timeout=90)
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_streams','-show_format','-of','json',str(clip)],timeout=30));stream=info['streams'][0]
    assert (stream['width'],stream['height'],int(stream['nb_read_frames']))==(640,360,192),(stream['width'],stream['height'],stream.get('nb_read_frames'))
    raw=subprocess.check_output(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-hwaccel','none','-threads','2','-i',str(clip),'-vf','scale=64:36:flags=area','-pix_fmt','gray','-f','rawvideo','pipe:1'],timeout=30)
    frames=np.frombuffer(raw,np.uint8).reshape(192,36,64).astype(np.float32)/255
    delta=np.abs(frames[95]-frames[96]);cut_mean=float(delta.mean());assert cut_mean>=.08,cut_mean
    rms=float(np.sqrt(np.mean(delta**2)));adj=np.abs(frames[1:]-frames[:-1]).mean(axis=(1,2));within=np.delete(adj,95)
    cfg={n:config(PRIVATE/('settings-'+n),n=='span') for n in ('initial','warm','span')}
    rife=DEST/'models/rife/rife_v4.25.onnx';span=DEST/'models/onnx'/SPAN
    assert rife.is_file() and span.is_file()
    receipt={'scope':'CPU only; 640x360 true reader cut/EOF fixture separate from archived stage pairs, no GPU',
             'module_sha256':build['module']['sha256'],'reader_sha256':build['reader']['private_sha256'],
             'source':{'file':str(SOURCE),'bytes':SOURCE.stat().st_size,'sha256':sha(SOURCE),'segments_seconds':[220,480]},
             'clip':{'file':str(clip),'sha256':sha(clip),'bytes':clip.stat().st_size,'frames':192,'size':[640,360],
                     'duration':float(info['format']['duration']),'cut_frame':96,'cut_mean_abs_luma_preview':cut_mean,'cut_rms_luma_preview':rms,
                     'within_segment_median_abs_luma_delta':float(np.median(within)),'ffmpeg_argv':argv},
             'profile':str(profile),'cache_root':str(cache),'cache_sha256':cache_sha,'autotune_sha256':stress['autotune_after_sha256'],
             'derived_model_sha256':model_sha,'settings_sha256':cfg,'rife_model':{'path':str(rife),'sha256':sha(rife)},
             'span_model_optional':{'path':str(span),'sha256':sha(span)},'gpu_accessed':False}
    assert receipt['rife_model']['sha256'].startswith('de0fb71ae50fe082')
    REC.write_text(json.dumps(receipt,indent=2)+'\n');print('CPU fixture PASS',receipt['clip']['sha256'],'cut mean',cut_mean, 'duration',receipt['clip']['duration'])


if __name__=='__main__':main()
