"""Export réel 11.5 : même recette 4K/FFV1, PTS/coupe/EOF et témoin 11.3 conservé."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'build/chantier-nvidia/lot2-combine-export-20261128'
SOURCE = BASE / 'source-cut.mkv'
REF = BASE / 'rife425/hybride.mkv'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', action='store_true', required=True)
    args = p.parse_args()
    assert args.local_authorized
    c = load('combined', Path(__file__).with_name('run-combined-11.5.py'))
    e = load('export_tools', ROOT / 'build/chantier-nvidia/qualifier-export-combine.py')
    profile_root = c.UP / 'combined-11.5'
    assert (profile_root / 'warm.result.json').is_file()
    out = c.UP / 'export-combined-11.5'
    assert not out.exists() and shutil.disk_usage(out.parent).free >= 3 * 1024**3
    previous = json.loads((BASE / 'rife425/rapport.json').read_text())
    assert c.sha(SOURCE) == previous['source_sha256'] and c.sha(REF) == previous['variants']['hybride']['sha256']
    assert previous['valid_cadence'] and previous['same_format_and_pts']
    assert c.sha(c.STAGE / 'models/onnx' / c.SPAN) == previous['model_sha256']
    assert c.sha(c.STAGE / 'models/rife' / c.RIFE) == previous['motion_sha256']
    min_psnr = float(previous['relative_min_psnr_db'])  # borne déjà observée du témoin, aucun seuil relâché
    assert min_psnr >= 79.26
    with open('/run/user/1000/kirari-banc-zml-1000.lock', 'rb') as one, (ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as two:
        fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(two, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c.guard()
        c.verify_stage()
        out.mkdir()
        settings = out / 'settings'
        e.combine.configure(settings, 'cuda-natif', grade=False)
        with (settings / 'play.toml').open('a') as f:
            f.write('\n[updates]\nmode = "never"\n')
        env = e.player_environment(profile_root)
        env.pop('LD_PRELOAD', None)
        env.update(LD_LIBRARY_PATH=str(c.STAGE), SDL_VIDEODRIVER='wayland', KIRARI_AB_RIFE_D1_CRD='0')
        output = out / 'combined.mkv'
        before = c.plans(profile_root / 'profil')
        assert before and before == json.loads((profile_root / 'warm.result.json').read_text())['cache_after']
        argv = [str(c.STAGE / 'kirari'), 'play', str(SOURCE), '--debug', '--mute', '--no-resume', '--window=1280x720',
                '--present=open', '--seconds=1', '--sdr', '--work-height=1080', f'--model={c.STAGE / "models/onnx" / c.SPAN}',
                '--rife=2', '--motion=rife', f'--rife-model={c.STAGE / "models/rife" / c.RIFE}', f'--data-dir={settings}',
                f'--stats={out / "reader.tsv"}', f'--bench-out={out / "reader.toml"}', '--span-native', '--trt-cache-only',
                '--no-scene-map', f'--keys=0.5:export-lossless={output}']
        (out / 'command.json').write_text(json.dumps({'argv': argv, 'cache_before': before, 'source_sha256': previous['source_sha256'],
                                                       'reference_sha256': previous['variants']['hybride']['sha256'],
                                                       'min_psnr_db': min_psnr}, indent=2))
        with (out / 'reader.log').open('w') as f:
            process = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=600)
        (out / 'reader.exit').write_text(f'{process.returncode}\n')
        c.guard()
        assert process.returncode == 0 and output.is_file()
        assert c.plans(profile_root / 'profil') == before
        log = (out / 'reader.log').read_text(errors='replace')
        assert 'TensorRT 110500 sur NVIDIA GeForce RTX 4070 Ti' in log
        assert 'stabilisation temporelle light fusionnée' in log and 'réseau à demi-taille' in log
        assert re.search(r'export : [^\n]*RIFE ×2[^\n]*FP16 native', log)
        assert re.search(r'export terminé : 47 images', log) and 'FFV1' in log
        assert not re.search(r'DeviceLost|lecture sans elle|RIFE à la place|construction de aji-v3-', log, re.I)
        c.verify_stage()
    # Les vérifications de fichier ne tiennent plus le verrou GPU. Décodage FFV1 réel, pas hash conteneur.
    params = SimpleNamespace(ffmpeg=shutil.which('ffmpeg'), ffprobe=shutil.which('ffprobe'), out=out, timeout=240)
    src = e.frames(params, SOURCE)
    fmt, pts = e.frames(params, output)
    ref_fmt, ref_pts = e.frames(params, REF)
    cadence = e.cadence(src, (fmt, pts))
    assert cadence['valid'] and len(pts) == 47 and pts == ref_pts
    for field in ('codec_name', 'width', 'height', 'pix_fmt', 'time_base'):
        assert fmt[field] == ref_fmt[field], field
    assert (fmt['codec_name'], fmt['width'], fmt['height'], fmt['pix_fmt']) == ('ffv1', 3840, 2160, 'yuv420p10le')
    md5 = e.hashes(params, output, 'combined')
    ref_md5 = e.hashes(params, REF, 'reference')
    assert len(md5) == 47 and len(ref_md5) == 47
    # Le test historique vérifie la coupe sur le PTS connu (le milieu n'interpole pas la coupe).
    source_cut = max(i for i, v in enumerate(src[1]) if v < 501)
    cut = 2 * source_cut + 1
    assert md5[cut] in (md5[cut - 1], md5[cut + 1])
    psnr = e.compare_frames(params, output, REF, len(md5), '11.5-vs-11.3')
    report = {'format': fmt, 'cadence': cadence, 'cut_repeat_exact': True, 'matching_decoded_frame_hashes': sum(a == b for a, b in zip(md5, ref_md5)),
              'psnr_min_db': psnr if psnr != float('inf') else 'inf', 'psnr_gate_db': min_psnr,
              'cache_unchanged': True, 'module_sha256': c.sha(c.STAGE / 'kirari_backend_tensorrt.so'),
              'export_sha256': c.sha(output), 'quality_ok': psnr >= min_psnr}
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print('47 images 4K FFV1, même cadence et coupe, PSNR min', psnr, 'dB', flush=True)
    assert report['quality_ok']


if __name__ == '__main__':
    main()
