#!/usr/bin/env python3
"""Deux lectures Nia à ×2, 60 Hz physique, parallax seule variable. Aucun clip partiel.

À lancer seul sur le GPU, après le rebuild Release. Le dry-run ne change pas le mode écran.
Les PPM bruts, journaux et sidecars sont conservés, y compris en cas de refus.
"""
import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib

import motion_capture_compare as compare

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT/'build/chantier-nvidia'
PROFILE = BUILD/'nvof-nia7-1265-20261128'
REF = BUILD/'nvof-nia7-grillage-lateral-20261128/fraction-1266-20261128/reglages-off'
VIDEO = Path('/tmp/nia-clean-20261128/nia7-video-only.mkv')
SPAN = '2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
RIFE = 'rife_v4.25.onnx'
CACHE_MARKER = 'TensorRT : plans en cache uniquement, constructeur désactivé'
SCREEN_GRADE = 'grade diagnostic : écran final (grade source avant le warp non installé)'
FPS = Fraction(48000, 1001)
GIB = 1024**3
RESERVE = GIB//2
COUNT = 240


def seconds_us(text):
    value = Fraction(text)*1000000
    if value.denominator != 1:
        raise ValueError('PTS non entier en microsecondes')
    return int(value)


def seconds_arg(us):
    return f'{us//1000000}.{us%1000000:06d}'


def command(a, arm, parallax):
    begin = seconds_us(a.start)-seconds_us(a.preroll)
    duration = seconds_us(a.end)-begin+1_500_000
    argv = [str(a.binary), 'play', str(a.video), '--debug', '--mute', '--no-resume', '--sdr',
            f'--window={a.window}', '--present=wayland', f'--start={seconds_arg(begin)}',
            f'--seconds={seconds_arg(duration)}', '--work-height=1080', f'--model={a.models/"onnx"/SPAN}',
            '--rife=2', '--motion=rife', f'--rife-model={a.models/"rife"/RIFE}', '--scene-map',
            '--trt-cache-only', f'--data-dir={arm/"reglages"}', f'--bench-out={arm/"bench.toml"}',
            f'--stats={arm/"stats.tsv"}', f'--snapshot={arm/"frames/frame.ppm"}',
            f'--snapshot-media-at={a.start}', f'--snapshot-frames={COUNT}', '--snapshot-video-only']
    if a.grade_order == 'screen':
        argv.append('--grade-at-screen')
    if a.trace:
        argv.append('--trace-scene-layers')
    if parallax:
        argv.append('--scene-parallax')
    return argv


def common_command(argv, arm):
    return [value.replace(str(arm), '<bras>') for value in argv if value != '--scene-parallax']


def with_display(change_mode, output, body):
    # Même si la demande 60 Hz lève une exception APRÈS avoir changé le mode.
    try:
        change_mode(60, output)
        return body()
    finally:
        change_mode(165, output)


def sizes(text):
    match = re.fullmatch(r'([1-9][0-9]*)x([1-9][0-9]*)', text)
    if not match:
        raise argparse.ArgumentTypeError('taille WxH requise')
    return tuple(map(int, match.groups()))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(path):
    st = path.stat()
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'inode': st.st_ino, 'device': st.st_dev}


def plans(profile):
    cache = profile/'profil/.cache/kirari'
    result = {}
    for sub in ('plans', 'engines'):
        for path in sorted((cache/sub).rglob('*')):
            if path.is_file() and path.suffix in ('.engine', '.plan', '.sha256'):
                record = fingerprint(path)
                if path.suffix == '.sha256':
                    record['content_sha256'] = digest(path)
                result[str(path.relative_to(cache))] = record
    if not any(name.endswith(('.engine', '.plan')) for name in result):
        raise RuntimeError('aucun plan TensorRT dans le profil chaud généré')
    return result


def plan_changes(before, after):
    changed, touches = {}, {}
    for name in sorted(set(before)&set(after)):
        old, new = before[name], after[name]
        if old == new:
            continue
        # prepare/cache.cpp::mark_used() met à jour uniquement la mtime du sidecar pour la purge LRU.
        # Autoriser ce signal, jamais une nouvelle empreinte ni l'édition/remplacement du moteur.
        content_proved = name.endswith('.sha256') and 'content_sha256' in old and 'content_sha256' in new
        if content_proved and ({k:v for k,v in old.items() if k!='mtime_ns'} ==
                               {k:v for k,v in new.items() if k!='mtime_ns'}):
            touches[name] = {'before':old['mtime_ns'],'after':new['mtime_ns']}
        else:
            changed[name] = {'before':old,'after':new}
    return {'added':sorted(set(after)-set(before)), 'removed':sorted(set(before)-set(after)),
            'changed':changed, 'lru_touches':touches}


def check_storage(root, budget, shape, checked, *, min_free=RESERVE):
    total = 0
    for path in root.rglob('*'):
        if not path.is_file():
            continue
        total += path.stat().st_size
        if path.suffix != '.ppm' or path in checked:
            continue
        # Lire seulement l'en-tête dès qu'il est disponible, même si le raster est encore en cours d'écriture.
        try:
            with path.open('rb') as stream:
                magic = compare.token(stream)
                w, h, maximum = (int(compare.token(stream)) for _ in range(3))
        except (OSError, ValueError):
            continue  # le comparateur refusera tout fichier finalement incomplet
        if magic != b'P6' or (w, h) != shape or maximum != 255:
            raise RuntimeError(f'dimensions/profondeur PPM non prévues {w}x{h}/{maximum}, attendu {shape}: {path}')
        checked.add(path)
    if total > budget:
        raise RuntimeError(f'budget disque dépassé ({total}/{budget} octets), bruts conservés')
    if shutil.disk_usage(root).free < min_free:
        raise RuntimeError('réserve disque atteinte, bruts conservés')
    return total


def run_watched(argv, log, env, timeout, root, budget, shape, watch=None):
    """Interrompt seulement le processus de ce banc si délai, blocage ou budget. Aucun effacement."""
    original = fingerprint(watch) if watch and watch.exists() else None
    checked = set()
    deaddate = time.monotonic()+timeout
    with log.open('wb') as stream, subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                                 env=env, start_new_session=True) as child:
        try:
            while True:
                check_storage(root, budget, shape, checked)
                if watch and watch.exists() and fingerprint(watch) != original:
                    raise RuntimeError('blocage de présentation signalé par le lecteur')
                if (status := child.poll()) is not None:
                    return status
                if time.monotonic() >= deaddate:
                    raise RuntimeError(f'délai dépassé ({timeout}s), voir {log}')
                time.sleep(.25)
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()


def scene_points(log, offset):
    return [offset+seconds_us(pts) for pts in re.findall(r'\bpts_time:([0-9.]+)', log)]


def cuts_inside(cuts, start, end):
    return [p for p in cuts if start < p <= end]


def verify_source(a, output):
    result = subprocess.run(['ffprobe','-v','error','-show_entries',
                             'stream=codec_type,width,height,r_frame_rate,avg_frame_rate,time_base,color_space,color_transfer,color_primaries',
                             '-of','json',str(a.video)], check=True, capture_output=True, text=True, timeout=20)
    streams = json.loads(result.stdout)['streams']
    if len(streams) != 1 or streams[0].get('codec_type') != 'video':
        raise RuntimeError('la source doit être le remux vidéo seule, sans audio ni sous-titres')
    stream = streams[0]
    if Fraction(stream['r_frame_rate']) != FPS/2 or Fraction(stream['avg_frame_rate']) != FPS/2:
        raise RuntimeError('la source ne confirme pas 24000/1001')
    start, end = seconds_us(a.start), seconds_us(a.end)
    before = max(0, start-1_250_000)
    after = end+500_000
    command_packets = ['ffprobe','-v','error','-select_streams','v:0','-read_intervals',
                       f'{seconds_arg(before)}%{seconds_arg(after)}','-show_entries','packet=pts_time',
                       '-of','csv=p=0',str(a.video)]
    packet_log = subprocess.run(command_packets, check=True, capture_output=True, text=True, timeout=20).stdout
    (output/'source-packets.csv').write_text(packet_log)
    pts = {seconds_us(value) for value in packet_log.splitlines() if re.fullmatch(r'[0-9.]+', value)}
    if start not in pts or end not in pts:
        raise RuntimeError('bornes de source non attestées par les PTS de paquets')
    # Contrôle de coupe léger, non un détecteur parfait. Entrée bornée avant -i, une seule thread CPU.
    scene_command = ['ffmpeg','-hide_banner','-nostdin','-threads','1','-ss',seconds_arg(before),
                     '-t',seconds_arg(after-before),'-i',str(a.video),'-filter_threads','1','-vf',
                     "scale=160:90,select='gt(scene,0.10)',showinfo",'-an','-f','null','-']
    scene_log = subprocess.run(scene_command, check=True, capture_output=True, text=True, timeout=30).stderr
    (output/'source-scene.log').write_text(scene_log)
    cuts = scene_points(scene_log, before)
    inside = cuts_inside(cuts, start, end)
    if inside:
        raise RuntimeError(f'coupe détectée dans la fenêtre qualifiante : {inside}')
    return {'stream': stream, 'packet_start_pts_us': start, 'packet_end_pts_us': end,
            'cuts_us': cuts, 'scene_probe': scene_command, 'scope': 'détection de coupes 160x90, pas oracle de mouvement'}


def validate_settings(play, settings):
    p = tomllib.loads(play.read_text())
    s = tomllib.loads(settings.read_text())
    if (p['image']['temporal_fix'] != 'off' or p['image']['span_precision'] != 'balanced'
        or not p['image']['upscale'] or p['grade']['enabled'] or not p['interpolation']['layers']
        or p['interpolation']['background_plate'] or not p['interpolation']['rife_fused']
        or p['interpolation']['smooth_drawings'] or p['interpolation']['motion_precision'] != 'balanced'
        or any(s['engines']['preferred'][key] != 'cuda' for key in ('upscale','interpolate'))):
        raise RuntimeError('recette isolée différente du témoin Nia SDR/TFix off/calques seuls')


def validate_arm(arm, parallax, grade_order):
    log = (arm/'reglages/kirari.log').read_text()
    bench = tomllib.loads((arm/'bench.toml').read_text())
    if (bench.get('engine') != 'cuda' or bench.get('span_variant') != 'FP16 native'
        or bench.get('work_height') != 1080 or bench.get('rife_model') != RIFE
        or '4070 Ti' not in bench.get('gpu','') or not bench.get('driver')):
        raise RuntimeError(f'{arm.name}: recette GPU réelle inattendue')
    checks = (CACHE_MARKER, 'SPAN FP16 natif chargé : 1920×1080', 'RIFE fusionné chargé',
              'RIFE mouvement :', compare.VIDEO_ONLY)
    if not all(marker in log for marker in checks) or not re.search(r'RIFE ×2 : \d+ paires, [1-9]\d* interpolées',log):
        raise RuntimeError(f'{arm.name}: cache/recette/facteur/capture non attesté')
    if not re.search(r'carte de la scène : [1-9]\d* paires lancées', log):
        raise RuntimeError(f'{arm.name}: NVOF inactif')
    if not re.search(r'calques : [1-9]\d* paires avec calques[^\n]*?, [1-9]\d* images composées', log):
        raise RuntimeError(f'{arm.name}: aucune composition de calques attestée')
    secondary = re.search(r'calques : ([1-9]\d*) paires avec un second plan rigide',log)
    if bool(secondary) != parallax:
        raise RuntimeError(f'{arm.name}: parallax réellement exploitée non conforme')
    if not any(marker in log for marker in compare.OUTPUT_SDR) or any(marker in log for marker in compare.OUTPUT_HDR):
        raise RuntimeError(f'{arm.name}: sortie SDR réelle non attestée')
    if (SCREEN_GRADE in log) != (grade_order == 'screen'):
        raise RuntimeError(f'{arm.name}: ordre grade demandé non attesté')
    bad = ('repli Vulkan','lecture sans lui','lecture sans elle','RIFE à la place','SPAN refusé :',
           'interpolation refusé','cran refusé','calques refusés','carte de la scène éteinte',
           'affinage de la caméra de la carte éteint')
    if any(marker in log for marker in bad) or '[error]' in log:
        raise RuntimeError(f'{arm.name}: refus/repli de recette dans le journal')
    stages = [s['name'] for s in bench.get('gpu_stage',[]) if s.get('count',0)>0]
    if not stages or any('TemporalFix' in stage for stage in stages):
        raise RuntimeError(f'{arm.name}: profil GPU absent ou TemporalFix actif')
    cache = sorted(set(re.findall(r'\[prepare\] (.+?) : moteur en cache (\S+\.engine)',log)))
    if len(cache)<6:
        raise RuntimeError(f'{arm.name}: six blocs RIFE en cache non attestés')
    from nvidia_ablation_e2e import presentation_evidence
    evidence = presentation_evidence(arm/'stats')
    if evidence['screen_hz'] is None or abs(evidence['screen_hz']-60)>.5:
        raise RuntimeError(f'{arm.name}: fréquence physique 60 Hz non confirmée')
    native = re.findall(r'RIFE natif (?:repris du verdict gardé|retenu)[^\n]*?\(([^;]+);',log)
    if not native:
        raise RuntimeError(f'{arm.name}: trajet hybride RIFE natif de la recette témoin non attesté')
    signature = {k:bench[k] for k in ('gpu','driver','engine','span_variant','work_height','rife_model')}
    signature.update(cache=cache, native=native,
                     span_winograd=re.findall(r'SPAN FP16 : Winograd vertical (retenu|écarté)',log),
                     span_recipe=re.findall(r'SPAN FP16 natif chargé : ([^\n]+)',log),
                     rife_recipe=re.findall(r'RIFE fusionné chargé : ([^\n]+)',log))
    return {'signature':signature, 'secondary_pairs':int(secondary[1]) if secondary else 0,
            'snapshots':len(list((arm/'frames').glob('*.ppm'))), 'presentation':evidence}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--binary',type=Path,default=BUILD/'release-nvidia/src/app/kirari')
    p.add_argument('--binary-sha256',help='SHA du Release annoncé par le propriétaire du banc')
    p.add_argument('--video',type=Path,default=VIDEO)
    p.add_argument('--models',type=Path,default=ROOT/'build/lecteur-zml/src/app/models')
    p.add_argument('--profile-from',type=Path,default=PROFILE)
    p.add_argument('--play-toml',type=Path,default=REF/'play.toml')
    p.add_argument('--settings-toml',type=Path,default=PROFILE/'reglages-before/settings.toml')
    p.add_argument('--start',default='1266.557')
    p.add_argument('--end',default='1270.019',help='dernière source avant la coupe Nia 1270.060')
    p.add_argument('--preroll',default='2.057')
    p.add_argument('--window',default='640x360',help='taille logique SDL ; ancien 1280x720 rendait 2560x1440 physique')
    p.add_argument('--physical',type=sizes,default=(1280,720),help='taille PPM physique exigée, jamais de resize')
    p.add_argument('--grade-order',choices=['prewarp','screen'],default='prewarp',help='commun aux deux bras ; grade SDR off')
    p.add_argument('--trace',action='store_true',help='trace calques par paire dans les deux bras')
    p.add_argument('--budget-gib',type=float,default=2.8)
    p.add_argument('--timeout',type=int,default=120)
    p.add_argument('--dry-run',action='store_true',help='préflight et commandes uniquement, jamais de changement écran')
    a = p.parse_args(argv)
    for attr in ('out','binary','video','models','profile_from','play_toml','settings_toml'):
        setattr(a,attr,getattr(a,attr).resolve())
    try:
        start,end,preroll = (seconds_us(v) for v in (a.start,a.end,a.preroll))
        grid = compare.Grid(Fraction(start),Fraction(end),FPS,Fraction(start),1000)
        sizes(a.window)
        if not 0 < preroll <= start or end-start > 4_000_000 or not 2.5 <= a.budget_gib <= 3 or a.timeout<=0:
            raise ValueError('fenêtre ≤4s, pré-roll positif, budget 2,5–3 Gio et délai positif')
        if not a.out.is_relative_to(Path('/tmp')) or not a.profile_from.is_relative_to(BUILD.resolve()):
            raise ValueError('sortie /tmp et profil généré dans build/chantier-nvidia requis')
        profile = (a.profile_from/'profil').resolve()
        if not profile.is_dir() or not profile.is_relative_to(a.profile_from):
            raise ValueError('profil chaud généré existant requis')
        cache = (profile/'.cache/kirari').resolve()
        if not cache.is_relative_to(profile):
            raise ValueError('cache extérieur au profil interdit')
        budget = int(a.budget_gib*GIB)
        pixels = a.physical[0]*a.physical[1]*3
        if (COUNT+len(grid.ticks))*2*(pixels+64)+GIB//8 > budget:
            raise ValueError('budget insuffisant pour bruts + montage non comprimés')
        a.out.parent.mkdir(parents=True,exist_ok=True)
        if not a.dry_run and shutil.disk_usage(a.out.parent).free < budget+RESERVE:
            raise ValueError('espace libre insuffisant (budget + 512 Mio de réserve)')
        a.out.mkdir(exist_ok=False)
    except (ValueError,OSError) as exc:
        p.error(str(exc))
    manifest = {'dry_run':a.dry_run,'grid':grid.describes(),'scope':'Nia SDR, parallax seule variable',
                'grade_order':a.grade_order,'profile':str(profile),'budget_bytes':budget,'physical':a.physical,
                'display_requested_hz':60,'display_restore_hz':165,'commands':{},'arms':{},'status':'preflight'}
    write = lambda: (a.out/'campaign.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    try:
        manifest['source'] = verify_source(a,a.out)
        manifest['source']['fingerprint'] = fingerprint(a.video)
        manifest['source']['sha256'] = None if a.dry_run else digest(a.video)
        artifacts = [a.binary,a.binary.parent/'kirari_backend_tensorrt.so',a.models/'onnx'/SPAN,a.models/'rife'/RIFE]
        hashes = {str(path):digest(path) for path in artifacts}
        manifest['sha256'] = hashes
        if a.binary_sha256 and hashes[str(a.binary)] != a.binary_sha256:
            raise RuntimeError('SHA binaire différent de celui annoncé')
        cache_initial = plans(a.profile_from)
        manifest['plan_cache_initial'] = cache_initial
        validate_settings(a.play_toml,a.settings_toml)
        manifest['settings_sha256'] = {name:digest(path) for name,path in
                                       (('play.toml',a.play_toml),('settings.toml',a.settings_toml))}
        for tag,on in (('A',False),('B',True)):
            arm = a.out/tag
            (arm/'frames').mkdir(parents=True); (arm/'reglages').mkdir()
            for name,path in (('play.toml',a.play_toml),('settings.toml',a.settings_toml)):
                shutil.copy2(path,arm/'reglages'/name)
            manifest['commands'][tag] = command(a,arm,on)
            (arm/'command.json').write_text(json.dumps(manifest['commands'][tag],ensure_ascii=False,indent=2)+'\n')
        if common_command(manifest['commands']['A'],a.out/'A') != common_command(manifest['commands']['B'],a.out/'B'):
            raise RuntimeError('plusieurs facteurs changent entre les commandes')
        comparison = [sys.executable,str(Path(compare.__file__).resolve()),'--log-a',str(a.out/'A/reglages/kirari.log'),
                      '--log-b',str(a.out/'B/reglages/kirari.log'),'--capture-a',str(a.out/'A/frames'),
                      '--capture-b',str(a.out/'B/frames'),'--stats-a',str(a.out/'A/stats'),'--stats-b',str(a.out/'B/stats'),
                      '--start',a.start,'--end',a.end,'--anchor',a.start,'--fps','48000/1001','--tol-us','1000',
                      '--color','sdr-srgb','--out',str(a.out/'comparaison')]
        manifest['comparison_command'] = comparison
        write()
        if a.dry_run:
            manifest['status'] = 'dry-run'; write(); print(a.out/'campaign.json'); return 0
        sys.path.insert(0,str(ROOT/'tools/bench/zml'))
        from lecture import player_environment
        spec = importlib.util.spec_from_file_location('combined_mode',BUILD/'lecture-combinee.py')
        combined = importlib.util.module_from_spec(spec); spec.loader.exec_module(combined)
        env = player_environment(a.profile_from)
        for key in ('HOME','TMPDIR','TEMP','TMP','XDG_CONFIG_HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_STATE_HOME'):
            if not Path(env[key]).resolve().is_relative_to(profile):
                raise RuntimeError(f'{key} hors du profil généré')
        env['SDL_VIDEODRIVER'] = 'wayland'
        watch = Path(env['XDG_CACHE_HOME'])/'kirari/present-stall.txt'
        def attest_identity():
            if hashes != {str(path):digest(path) for path in artifacts} or fingerprint(a.video)!=manifest['source']['fingerprint']:
                raise RuntimeError('binaire/backend/modèle/source modifié pendant le banc')
            diff = plan_changes(cache_initial,plans(a.profile_from))
            manifest.setdefault('plan_cache_checks',[]).append(diff)
            if diff['added'] or diff['removed'] or diff['changed']:
                raise RuntimeError('inventaire des plans TensorRT modifié malgré cache-only')
        def capture():
            for tag,on in (('A',False),('B',True)):
                arm = a.out/tag
                attest_identity()
                print(f'{tag}: parallax {on}',flush=True)
                if run_watched(manifest['commands'][tag],arm/'stdout.log',env,a.timeout,a.out,budget,a.physical,watch):
                    raise RuntimeError(f'{tag}: lecteur refusé, voir stdout.log')
                attest_identity()
                manifest['arms'][tag] = validate_arm(arm,on,a.grade_order)
                validate_settings(arm/'reglages/play.toml',arm/'reglages/settings.toml')
                manifest['arms'][tag]['settings_after_sha256'] = {name:digest(arm/'reglages'/name) for name in
                                                                 ('play.toml','settings.toml')}
                write()
            if manifest['arms']['A']['signature'] != manifest['arms']['B']['signature']:
                raise RuntimeError('recette GPU effective différente entre les bras')
            if manifest['arms']['A']['settings_after_sha256'] != manifest['arms']['B']['settings_after_sha256']:
                raise RuntimeError('réglages isolés divergents après lecture')
        manifest['status'] = 'capture'; write()
        def interrupted(*_):
            raise KeyboardInterrupt()
        old_handler = signal.signal(signal.SIGTERM,interrupted)
        try:
            with_display(combined.change_mode,a.out,capture)
        finally:
            signal.signal(signal.SIGTERM,old_handler)
        manifest['status'] = 'comparaison'; write()
        # La fréquence 165 est déjà restaurée ; la comparaison ne consomme pas le GPU.
        compare_env = os.environ.copy()
        compare_env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        status = run_watched(comparison,a.out/'comparison.log',compare_env,600,a.out,budget,a.physical)
        manifest['comparison_status'] = status
        report = a.out/'comparaison/report.json'
        proof = json.loads(report.read_text()) if report.is_file() else {}
        if (status or not proof.get('qualified') or not proof.get('playback_qualified') or
            not proof.get('timeline_qualified') or not (a.out/'comparaison/comparison.mkv').is_file()):
            manifest['status'] = 'refus timeline/playback/clip'
        else:
            manifest['status'] = 'chronologie qualifiée, verdict visuel restant'
        write()
        return 0 if manifest['status'].startswith('chronologie qualifiée') else 1
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError,KeyboardInterrupt) as exc:
        manifest['status'] = 'refus'; manifest['error'] = repr(exc); write()
        print(f'{manifest["status"]}: {manifest["error"]} — preuves : {a.out}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
