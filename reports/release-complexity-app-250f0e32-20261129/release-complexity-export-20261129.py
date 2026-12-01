"""Même export HEVC court avant/après extraction du choix du puits CUDA."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
root=Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0,str(root/'tools/bench'))
from nvidia_prebuilt_e2e import essai_exclusif, player_environment, player_run, write_json
base=Path('/tmp/kirari-static-contract-20261129/runs/drba-fixture-signed')
new=Path('/tmp/kirari-complexity-app-contract-20261129/runs/drba-fixture-signed')
work=Path('/tmp/kirari-complexity-export-20261129'); work.mkdir(exist_ok=True)
source=root/'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv'
mode=sys.argv[1]; case=work/mode
analyse_only=len(sys.argv)>2 and sys.argv[2]=='--analyse-only'
def copy_immutable(src,dst):
    if Path(src).suffix in ('.engine','.onnx','.span8'):
        os.link(src,dst); return dst
    return shutil.copy2(src,dst)
out=case/'export.mkv'
if not analyse_only:
    case.mkdir()
    shutil.copytree(base/'profil/.cache/kirari',case/'profil/.cache/kirari',copy_function=copy_immutable)
    shutil.copytree(base/'reglages',case/'reglages')
    cmd=json.loads((base/'command.json').read_text()); cmd[0]=str((base if mode=='baseline' else new)/'bin/kirari'); cmd[2]=str(source)
    for prefix,value in (('--start=',0),('--seconds=',1),('--data-dir=',case/'reglages'),('--stats=',case/'lecture.tsv'),('--bench-out=',case/'lecture.toml')):
        cmd=[prefix+str(value) if arg.startswith(prefix) else arg for arg in cmd]
    cmd.append(f'--keys=0.4:export={out}')
    env=player_environment(case); env.pop('LD_LIBRARY_PATH',None); env.pop('LD_PRELOAD',None)
    write_json(case/'command.json',cmd)
    with essai_exclusif():
        player_run(cmd,case/'lecture.log',240,env)
text=(case/'lecture.log').read_text(errors='replace')
assert out.exists() and out.stat().st_size>0, 'export absent'
routes=[line.split('export : ',1)[1] for line in text.splitlines() if 'export : images écrites en YUV' in line or 'export : rendu par libplacebo' in line or 'export : puits CUDA refusé' in line]
assert len(routes)==1, 'trajet de sortie non attesté'
write_json(case/'route.json',routes[0])
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_frames','-show_entries','stream=codec_name,width,height,pix_fmt:frame=best_effort_timestamp_time','-of','json',str(out)]))
write_json(case/'probe.json',probe)
assert probe['streams'][0]['codec_name']=='hevc' and len(probe['frames'])>20
with (case/'decoded.framemd5').open('wb') as f:
    subprocess.run(['ffmpeg','-v','error','-i',str(out),'-map','0:v:0','-f','framemd5','-'],stdout=f,check=True,timeout=180)
print(mode, out.stat().st_size, len(probe['frames']), probe['streams'][0], routes[0], flush=True)
