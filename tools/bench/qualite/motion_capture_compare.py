#!/usr/bin/env python3
"""Comparer deux séries vidéo seule à PTS exacts ; aucune intersection trouée ni cadence inventée.

Le clip FFV1 juxtapose A/B sans resize à FPS nominal : les vrais PTS restent dans report.json.
Les captures sont une composition hors écran, pas un retour de présentation Wayland.
"""
import argparse
from dataclasses import dataclass,field
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

PTS=re.compile(r'instantané (?P<file>.+?\.ppm) : pts (?P<pts>-?\d+) us, paire (?P<left>\d+)→(?P<right>\d+), instant (?P<num>-?\d+)/(?P<den>-?\d+)\s*$')
WRITTEN=re.compile(r'instantané écrit : (?P<file>.+?\.ppm)\s*$')
VIDEO_ONLY='instantané vidéo seule : sans interface ni incrustations'
OUTPUT_HDR=('HDR10 output (PQ BT.2020)','sortie HDR10 (PQ BT.2020)')
OUTPUT_SDR=('SDR output','sortie SDR')
COLORS={
    'sdr-srgb': {'mode':'sdr','depth':8,'input_fmt':'rgb24','codec_fmt':'bgr0','primaries':'bt709','transfer':'iec61966-2-1'},
    'sdr-bt709': {'mode':'sdr','depth':8,'input_fmt':'rgb24','codec_fmt':'bgr0','primaries':'bt709','transfer':'bt709'},
    'pq-bt2020': {'mode':'hdr','depth':16,'input_fmt':'rgb48le','codec_fmt':'gbrp16le','primaries':'bt2020','transfer':'smpte2084'},
    'hdr-preview-srgb': {'mode':'hdr','depth':8,'input_fmt':'rgb24','codec_fmt':'bgr0','primaries':'bt709','transfer':'iec61966-2-1'},
}
WS=b' \t\n\r\v\f'


def fraction_text(value):
    return f'{value.numerator}/{value.denominator}'


def error(code,**fields):
    return {'code':code,**fields}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


@dataclass(frozen=True)
class Grid:
    start_us:Fraction
    end_us:Fraction
    fps:Fraction
    anchor_us:Fraction
    tolerance_us:int

    def __post_init__(self):
        if self.start_us<0 or self.end_us<=self.start_us or self.fps<=0 or not 0<=self.tolerance_us<self.step/2:
            raise ValueError('fenêtre/cadence/tolérance invalide (tolérance strictement < demi-pas)')
        if not 2<=len(self.ticks)<=10000:
            raise ValueError('2 à 10000 instants attendus')

    @property
    def step(self):return Fraction(1000000)/self.fps

    @property
    def ticks(self):
        return range(math.ceil((self.start_us-self.anchor_us)/self.step),math.floor((self.end_us-self.anchor_us)/self.step)+1)

    def target(self,tick):return self.anchor_us+tick*self.step

    def nearest(self,pts):
        tick=math.floor((Fraction(pts)-self.anchor_us)/self.step+Fraction(1,2))
        return tick,abs(Fraction(pts)-self.target(tick))

    def describes(self):
        return {'start_us':fraction_text(self.start_us),'end_us':fraction_text(self.end_us),
                'anchor_us':fraction_text(self.anchor_us),'fps_nominal':fraction_text(self.fps),
                'step_us':fraction_text(self.step),'tolerance_us':self.tolerance_us,'expected_ticks':len(self.ticks),
                'first_tick':self.ticks.start,'last_tick':self.ticks.stop-1,
                'first_expected_pts_us':fraction_text(self.target(self.ticks.start)),
                'last_expected_pts_us':fraction_text(self.target(self.ticks.stop-1))}


@dataclass(frozen=True)
class Ppm:
    width:int
    height:int
    depth:int
    offset:int

    @property
    def shape(self):return (self.height,self.width,self.depth)


def token(stream):
    # PPM : commentaires avant les tokens, un séparateur après chacun. Ne jamais avaler un octet du raster.
    while True:
        char=stream.read(1)
        if not char:raise ValueError('en-tête PPM incomplet')
        if char==b'#':
            stream.readline();continue
        if char not in WS:break
    result=bytearray(char)
    while True:
        char=stream.read(1)
        if not char:raise ValueError('séparateur PPM manquant')
        if char in WS:
            if char==b'\r':
                following=stream.read(1)
                if following and following!=b'\n':stream.seek(-1,1)
            return bytes(result)
        if char==b'#' or len(result)>32:raise ValueError('token PPM invalide')
        result.extend(char)


def ppm_info(path,color):
    if path.is_symlink() or not path.is_file():raise ValueError('fichier PPM régulier manquant')
    with path.open('rb') as stream:
        if token(stream)!=b'P6':raise ValueError('PPM P6 RGB requis')
        w,h,maximum=(int(token(stream)) for _ in range(3))
        offset=stream.tell()
    depth={255:8,65535:16}.get(maximum)
    if depth!=COLORS[color]['depth'] or path.name.endswith('.pq.ppm')!=(depth==16):
        raise ValueError('suffixe/profondeur/colorimétrie incohérents : .pq.ppm doit être P6 16 bits')
    if not 0<w<=16384 or not 0<h<=16384 or path.stat().st_size-offset!=w*h*3*(depth//8):
        raise ValueError('dimensions ou longueur PPM différentes')
    return Ppm(w,h,depth,offset)


@dataclass(frozen=True)
class Capture:
    filename:str
    pts:int
    identity:tuple
    video_only:bool
    output_mode:str|None


@dataclass
class Frame:
    record:Capture
    path:Path
    info:Ppm
    sha256:str
    tick:int
    jitter:Fraction
    duplicate_files:list[str]=field(default_factory=list)


@dataclass
class Arm:
    log:Path
    directory:Path
    errors:list=field(default_factory=list)
    frames:dict[int,Frame]=field(default_factory=dict)
    missing_ticks:list[int]=field(default_factory=list)
    duplicate_count:int=0
    captured_count:int=0
    selected_count:int=0
    shape:tuple|None=None
    fractions_proved:int=0
    fractions_without_endpoints:int=0

    def report(self,grid):
        pts=sorted(self.frames)
        return {'log':str(self.log),'directory':str(self.directory),'log_sha256':digest(self.log) if self.log.is_file() else None,
                'captured_count':self.captured_count,'selected_count':self.selected_count,'unique_pts':len(pts),
                'duplicate_count':self.duplicate_count,'coverage':len(set(f.tick for f in self.frames.values()))/len(grid.ticks),
                'missing_ticks':self.missing_ticks,'missing_expected_pts_us':[fraction_text(grid.target(k)) for k in self.missing_ticks],
                'first_pts_us':pts[0] if pts else None,'last_pts_us':pts[-1] if pts else None,
                'max_gap_us':max((b-a for a,b in zip(pts,pts[1:])),default=None),'shape':self.shape,
                'fractions_proved_from_endpoints':self.fractions_proved,'fractions_without_both_endpoints':self.fractions_without_endpoints,
                'observed':[{'pts_us':p,'tick':self.frames[p].tick,'identity':self.frames[p].record.identity,
                             'file':self.frames[p].record.filename,'sha256':self.frames[p].sha256,
                             'duplicates':self.frames[p].duplicate_files} for p in pts], 'errors':self.errors}


def parse_log(path,arm):
    marker_count=0;mode=None;records=[];pending={};seen_files=set()
    for number,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        tail=line.split('[info] ',1)[-1]
        # Ne pas confondre « HDR offert » ni le texte d'avertissement d'une capture avec la sortie effective.
        if any(tail==token or tail.startswith(token+' ·') for token in OUTPUT_HDR):mode='hdr'
        elif any(tail==token or tail.startswith(token+' ·') for token in OUTPUT_SDR):mode='sdr'
        if VIDEO_ONLY in line:marker_count+=1
        if match:=WRITTEN.search(line):
            name=match['file']
            if name in seen_files or name in pending:arm.errors.append(error('filename_collision',filename=name,line=number))
            pending[name]=number
            continue
        match=PTS.search(line)
        if not match:
            if 'instantané ' in line and ' : pts ' in line:arm.errors.append(error('malformed_pts_log',line=number))
            continue
        name=match['file']
        if name in seen_files:arm.errors.append(error('filename_collision',filename=name,line=number))
        if name not in pending:arm.errors.append(error('write_not_attested',filename=name,line=number))
        else:pending.pop(name)
        seen_files.add(name)
        values=tuple(int(match[key]) for key in ('left','right','num','den'))
        records.append(Capture(name,int(match['pts']),values,marker_count==1,mode))
    if pending:arm.errors.append(error('written_without_pts',files=sorted(pending)))
    if marker_count!=1:arm.errors.append(error('video_only_not_attested',marker_count=marker_count))
    return records


def valid_identity(identity):
    left,right,num,den=identity
    return (left==right and (num,den)==(0,1)) or (left<right and den>0 and 0<num<den)


def source_position(identity):
    left,right,num,den=identity
    return Fraction(left)+Fraction((right-left)*num,den)


def load_arm(log,directory,grid,color):
    arm=Arm(log,directory)
    try:records=parse_log(log,arm)
    except (OSError,UnicodeError,ValueError) as exc:
        arm.errors.append(error('log_unreadable',detail=str(exc)));records=[]
    arm.captured_count=len(records)
    if not records:arm.errors.append(error('no_captures'))
    last=None;tick_pts={};sources={}
    for r in records:
        if r.pts<0 or (last is not None and r.pts<last):arm.errors.append(error('nonmonotonic_pts',pts_us=r.pts,previous=last))
        last=r.pts
        if not valid_identity(r.identity):arm.errors.append(error('invalid_identity',pts_us=r.pts,identity=r.identity))
        left,right,num,den=r.identity
        if left==right and (num,den)==(0,1):
            if left in sources and sources[left]!=r.pts:arm.errors.append(error('source_pts_collision',source_id=left,pts_us=[sources[left],r.pts]))
            sources[left]=r.pts
        if not grid.start_us-grid.tolerance_us<=r.pts<=grid.end_us+grid.tolerance_us:continue
        tick,jitter=grid.nearest(r.pts)
        if tick not in grid.ticks:
            if grid.start_us<=r.pts<=grid.end_us:arm.errors.append(error('outside_grid',pts_us=r.pts,tick=tick))
            continue
        arm.selected_count+=1
        if jitter>grid.tolerance_us:arm.errors.append(error('pts_out_of_tolerance',pts_us=r.pts,tick=tick,jitter_us=fraction_text(jitter)))
        if not r.video_only:arm.errors.append(error('video_only_not_attested',filename=r.filename))
        if r.output_mode!=COLORS[color]['mode']:arm.errors.append(error('color_not_attested',filename=r.filename,mode=r.output_mode))
        if not r.filename or Path(r.filename).name!=r.filename or any(c in r.filename for c in ('/','\\','\0')):
            arm.errors.append(error('unsafe_filename',filename=r.filename));continue
        path=directory/r.filename
        try:info=ppm_info(path,color);sha=digest(path)
        except (OSError,ValueError) as exc:
            arm.errors.append(error('invalid_ppm',filename=r.filename,detail=str(exc)));continue
        if arm.shape is None:arm.shape=info.shape
        if arm.shape!=info.shape:arm.errors.append(error('shape_changed',filename=r.filename,shape=info.shape))
        previous=arm.frames.get(r.pts)
        if previous:
            arm.duplicate_count+=1
            if previous.record.identity!=r.identity:arm.errors.append(error('duplicate_identity',pts_us=r.pts))
            if previous.sha256!=sha or previous.info.shape!=info.shape:
                arm.errors.append(error('duplicate_pixels',pts_us=r.pts,first=previous.record.filename,second=r.filename))
            previous.duplicate_files.append(r.filename)
            continue
        if tick in tick_pts and tick_pts[tick]!=r.pts:
            arm.errors.append(error('tick_collision',tick=tick,pts_us=[tick_pts[tick],r.pts]))
        tick_pts[tick]=r.pts
        arm.frames[r.pts]=Frame(r,path,info,sha,tick,jitter)
    pts=sorted(arm.frames)
    for pt in pts:
        l,r,num,den=arm.frames[pt].record.identity
        if not valid_identity((l,r,num,den)) or l==r:continue
        if l in sources and r in sources:
            # L'interpolation de Kirari utilise les PTS entiers de ses deux sources, à 1 µs d'arrondi près.
            expected=Fraction(sources[l])+Fraction(num,den)*(sources[r]-sources[l])
            if abs(Fraction(pt)-expected)>1:arm.errors.append(error('fraction_pts_mismatch',pts_us=pt,expected_us=fraction_text(expected),identity=(l,r,num,den)))
            else:arm.fractions_proved+=1
        else:
            arm.fractions_without_endpoints+=1
            if sources and any(min(sources)<source<max(sources) and source not in sources for source in (l,r)):
                arm.errors.append(error('missing_source_endpoint',pts_us=pt,identity=(l,r,num,den)))
    arm.missing_ticks=sorted(set(grid.ticks)-set(tick_pts))
    if arm.missing_ticks:arm.errors.append(error('missing_ticks',ticks=arm.missing_ticks))
    for a,b in zip(pts,pts[1:]):
        if b-a>grid.step+grid.tolerance_us:arm.errors.append(error('gap',from_pts_us=a,to_pts_us=b,gap_us=b-a))
        left,right=arm.frames[a].record.identity,arm.frames[b].record.identity
        if valid_identity(left) and valid_identity(right) and source_position(left)>=source_position(right):
            arm.errors.append(error('source_order',from_pts_us=a,to_pts_us=b))
    if pts and (abs(Fraction(pts[0])-grid.target(grid.ticks.start))>grid.tolerance_us or
                abs(Fraction(pts[-1])-grid.target(grid.ticks.stop-1))>grid.tolerance_us):
        arm.errors.append(error('endpoint_coverage',first_pts_us=pts[0],last_pts_us=pts[-1]))
    return arm


def compare_timelines(a,b,grid):
    only_a=sorted(set(a.frames)-set(b.frames));only_b=sorted(set(b.frames)-set(a.frames))
    errors=[{'arm':'A',**e} for e in a.errors]+[{'arm':'B',**e} for e in b.errors]
    if only_a or only_b:errors.append(error('different_pts_sets',only_a=only_a,only_b=only_b))
    if a.shape is None or b.shape is None or a.shape!=b.shape:errors.append(error('different_shapes',a=a.shape,b=b.shape))
    # L'intersection sert seulement à diagnostiquer les divergences, JAMAIS à donner droit à un clip.
    for pt in sorted(set(a.frames)&set(b.frames)):
        x,y=a.frames[pt],b.frames[pt]
        if x.record.identity!=y.record.identity:errors.append(error('different_source_identity',pts_us=pt,a=x.record.identity,b=y.record.identity))
        if x.tick!=y.tick:errors.append(error('different_ticks',pts_us=pt,a=x.tick,b=y.tick))
    if len(a.frames)!=len(grid.ticks) or len(b.frames)!=len(grid.ticks):errors.append(error('different_expected_count'))
    return {'timeline_qualified':not errors,'errors':errors,'only_a_pts_us':only_a,'only_b_pts_us':only_b,
            'expected_count':len(grid.ticks),'matched_count':len(set(a.frames)&set(b.frames))}


def playback_evidence(base,expected_pts):
    from nvidia_ablation_e2e import presentation_evidence
    try:
        proof=presentation_evidence(base)
    except (OSError,ValueError,KeyError,ZeroDivisionError) as exc:
        return {'qualified':False,'missing_pts_us':list(expected_pts),'error':str(exc),'base':str(base)}
    missing=sorted(set(expected_pts)-set(proof['confirmed_pts']))
    return {'qualified':not proof['validation'] and not missing,'missing_pts_us':missing,
            'base':str(base),'evidence':proof,
            'stats_sha256':digest(Path(f'{base}.tsv')),'screen_sha256':digest(Path(f'{base}.screen.tsv'))}


def pixels(frame):
    info=frame.info
    raw=np.fromfile(frame.path,dtype=np.uint8 if info.depth==8 else '>u2',offset=info.offset)
    if raw.size!=info.width*info.height*3 or digest(frame.path)!=frame.sha256:raise ValueError(f'fichier modifié pendant comparaison : {frame.path}')
    return raw.reshape(info.height,info.width,3)


def rgb_metrics(a,b):
    absolute=np.abs(a.astype(np.int32)-b.astype(np.int32))
    return {'mean_abs_code':float(absolute.mean()),'max_abs_code':int(absolute.max()),
            'p95_abs_code':float(np.quantile(absolute,.95)),'changed_pixel_fraction':float(np.mean(np.any(absolute!=0,axis=2)))}


def verify_file(path,color,grid,w,h,frames,output):
    cfg=COLORS[color]
    probe_cmd=['ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_format','-show_packets',
               '-show_entries','stream=codec_name,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries,avg_frame_rate,r_frame_rate,time_base:packet=pts:format_tags=comment,title',
               '-of','json',str(path)]
    probe=json.loads(subprocess.check_output(probe_cmd));stream,=probe['streams']
    expected={'codec_name':'ffv1','width':w,'height':h,'pix_fmt':cfg['codec_fmt'],'color_range':'pc',
              'color_space':'gbr','color_transfer':cfg['transfer'],'color_primaries':cfg['primaries']}
    if any(stream.get(k)!=v for k,v in expected.items()):
        raise ValueError(f'FFV1/tags/cadence différents : { {k:stream.get(k) for k in expected} }')
    # Matroska encode DefaultDuration en ns, ffprobe peut en réduire la fraction (7001/146 au lieu de
    # 48000/1001). Ne pas confondre cette approximation avec un vrai arrondi à 48 ou un changement de PTS.
    reported=Fraction(stream['avg_frame_rate'])
    if reported<=0 or abs(reported-grid.fps)/grid.fps>Fraction(1,100000):
        raise ValueError(f'cadence FFV1 différente : {reported} vs {grid.fps}')
    tags={k.lower():v for k,v in probe.get('format',{}).get('tags',{}).items()}
    if f'FPS nominal {fraction_text(grid.fps)}' not in tags.get('comment',''):
        raise ValueError('cadence nominale exacte non annotée dans le clip')
    unit=Fraction(stream['time_base'])*1000000
    packet_pts=[int(row['pts']) for row in probe['packets']]
    if len(packet_pts)!=len(frames) or not packet_pts or packet_pts[0]!=0 or any(a>=b for a,b in zip(packet_pts,packet_pts[1:])):
        raise ValueError('PTS de conteneur non exhaustifs/croissants')
    max_error=max(abs(Fraction(p)*unit-i*grid.step) for i,p in enumerate(packet_pts))
    if max_error>unit:
        raise ValueError(f'PTS de conteneur hors d’un tick de la cadence nominale : {max_error} us')
    cmd=['ffmpeg','-v','error','-nostdin','-threads','2','-i',str(path),'-map','0:v:0','-an','-sn','-dn',
         '-fps_mode','passthrough','-f','rawvideo','-pix_fmt',cfg['input_fmt'],'pipe:1']
    size=w*h*3*(cfg['depth']//8)
    with (output/'decode.log').open('wb') as log:
        process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log)
        try:
            for frame in frames:
                raw=process.stdout.read(size)
                if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=frame['joined_rgb_sha256']:
                    raise ValueError(f'décodage FFV1 non identique, PTS {frame["pts_us"]}')
            if process.stdout.read(1):raise ValueError('image supplémentaire après décodage FFV1')
            if process.wait()!=0:raise ValueError('décodage FFV1 en échec')
        finally:
            if process.poll() is None:process.kill();process.wait()
            process.stdout.close()
    return {'probe_command':probe_cmd,'decode_command':cmd,'stream':stream,'lossless_verified':True,
            'nominal_fps':fraction_text(grid.fps),'observed_fps':fraction_text(reported),'packet_pts_verified':True,
            'container_max_pts_error_us':fraction_text(max_error),'container_tags':tags}


def encode_clip(a,b,grid,color,output,playback_confirmed):
    proof=compare_timelines(a,b,grid)
    if not proof['timeline_qualified']:raise ValueError('chronologie non qualifiée, aucun clip')
    cfg=COLORS[color];h,w,depth=a.shape
    partial=output/'comparison.partial.mkv';final=output/'comparison.mkv'
    if partial.exists() or final.exists():raise ValueError('clip déjà présent')
    label='captures composition, feedback Wayland apparié' if playback_confirmed else 'captures composition uniquement, présentation écran non confirmée'
    if color=='hdr-preview-srgb':label+=' ; aperçu SDR d’une sortie HDR, pas oracle HDR'
    command=['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pixel_format',cfg['input_fmt'],'-video_size',f'{2*w}x{h}',
             '-framerate',fraction_text(grid.fps),'-i','pipe:0','-an',
             # FFV1 seul peut perdre primaries/TRC du contexte encodeur pour une entrée raw RGB ;
             # setparams les attache aux images sans transformation de pixels (vérifiée au décodage).
             '-vf',f'setparams=range=full:color_primaries={cfg["primaries"]}:color_trc={cfg["transfer"]}:colorspace=gbr',
             '-c:v','ffv1','-level','3','-g','1','-threads','2',
             '-pix_fmt',cfg['codec_fmt'],'-color_range','pc','-colorspace','rgb','-color_primaries',cfg['primaries'],
             '-color_trc',cfg['transfer'],'-fps_mode','passthrough','-metadata',f'title=Kirari A gauche / B droite — {label}',
             '-metadata',f'comment=FPS nominal {fraction_text(grid.fps)} ; PTS média exacts dans report.json ; sans redimensionnement',str(partial)]
    rows=[]
    try:
        with (output/'encode.log').open('wb') as log:
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
            try:
                for index,pt in enumerate(sorted(a.frames)):
                    x,y=a.frames[pt],b.frames[pt];pa,pb=pixels(x),pixels(y)
                    joined=np.concatenate((pa,pb),axis=1).astype(np.uint8 if depth==8 else '<u2',copy=False).tobytes()
                    if process.stdin.write(joined)!=len(joined):raise ValueError('trame RGB incomplète au pipe FFmpeg')
                    rows.append({'index':index,'pts_us':pt,'tick':x.tick,'nominal_pts_us':fraction_text(grid.target(x.tick)),
                                 'jitter_us':fraction_text(x.jitter),'source_identity':x.record.identity,
                                 'a':{'file':x.record.filename,'sha256':x.sha256,'duplicates':x.duplicate_files},
                                 'b':{'file':y.record.filename,'sha256':y.sha256,'duplicates':y.duplicate_files},
                                 'rgb_diff':rgb_metrics(pa,pb),'joined_rgb_sha256':hashlib.sha256(joined).hexdigest()})
                process.stdin.close()
                if process.wait()!=0:raise ValueError('encodage FFV1 en échec')
            finally:
                if process.poll() is None:process.kill();process.wait()
                if not process.stdin.closed:process.stdin.close()
        verified=verify_file(partial,color,grid,2*w,h,rows,output)
        # L'ordre des images et les PTS source sont archivés AVANT la publication du clip final.
        frames_manifest=output/'frames.json'
        frames_manifest.write_text(json.dumps({'grid':grid.describes(),'color':color,'scope':label,'frames':rows},
                                              ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        partial.rename(final)
    finally:
        if partial.exists():partial.unlink()  # fichier de travail neuf uniquement, jamais de clip trompeur
    return {'path':str(final),'sha256':digest(final),'frame_count':len(rows),'color':color,'scope':label,
            'frames_manifest':str(frames_manifest),'frames_manifest_sha256':digest(frames_manifest),
            'encoder_command':command,'frames':rows,**verified}


def seconds(value):
    try:return Fraction(value)*1000000
    except (ValueError,ZeroDivisionError) as exc:raise argparse.ArgumentTypeError('secondes décimales ou rationnelles attendues') from exc


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('log-a','log-b','capture-a','capture-b','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--start',type=seconds,required=True);p.add_argument('--end',type=seconds,required=True)
    p.add_argument('--anchor',type=seconds,help='PTS média connu d’un tick, défaut start')
    p.add_argument('--fps',type=Fraction,required=True,help='cadence nominale explicite, ex. 48000/1001')
    p.add_argument('--tol-us',type=int,required=True,help='tolérance arrondi sur grille, pas entre A/B')
    p.add_argument('--color',required=True,choices=COLORS)
    p.add_argument('--stats-a',type=Path);p.add_argument('--stats-b',type=Path)
    args=p.parse_args(argv)
    if (args.stats_a is None)!=(args.stats_b is None):p.error('les deux bases stats ou aucune')
    try:grid=Grid(args.start,args.end,args.fps,args.anchor if args.anchor is not None else args.start,args.tol_us)
    except ValueError as exc:p.error(str(exc))
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    a=load_arm(args.log_a.resolve(),args.capture_a.resolve(),grid,args.color)
    b=load_arm(args.log_b.resolve(),args.capture_b.resolve(),grid,args.color)
    proof=compare_timelines(a,b,grid)
    report={'grid':grid.describes(),'color':args.color,'color_tags':COLORS[args.color],
            'color_note':'SDR : espace déclaré ; preview HDR SDR non fidèle au grade HDR ; PQ 16 bits = codes PQ, pas luminance linéaire',
            'a':a.report(grid),'b':b.report(grid),**proof,'playback_qualified':False,'clip':None}
    playback=None
    if args.stats_a is not None:
        playback={'a':playback_evidence(args.stats_a.resolve(),sorted(a.frames)),
                  'b':playback_evidence(args.stats_b.resolve(),sorted(b.frames))}
        report['playback_qualified']=proof['timeline_qualified'] and all(v['qualified'] for v in playback.values())
    report['playback']=playback
    report['scope']='capture composition ≠ présentation' if not report['playback_qualified'] else 'captures composition dont chaque PTS est confirmé par Wayland'
    allowed=proof['timeline_qualified'] and (playback is None or report['playback_qualified'])
    if allowed:
        try:report['clip']=encode_clip(a,b,grid,args.color,args.out,report['playback_qualified'])
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            report['errors'].append(error('clip_failed',detail=str(exc)))
    elif proof['timeline_qualified']:
        report['errors'].append(error('playback_not_confirmed',detail='au moins un PTS capturé sans preuve de retour'))
    report['qualified']=bool(allowed and report['clip'] is not None)
    report['qualification_scope']='composition et chronologie uniquement' if playback is None else 'composition, chronologie et PTS confirmés'
    (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(f"chronologie={proof['timeline_qualified']} playback={report['playback_qualified']} clip={report['clip'] is not None}")
    return 0 if report['qualified'] else 1


if __name__=='__main__':raise SystemExit(main())
