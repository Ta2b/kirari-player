#!/usr/bin/env python3
"""Compare SPAN dense et SPAN sur le cœur demandé par une image réelle du lecteur.

Le capture.json natif, avec Entree.rgb.f16, Precedente-sortie.rgb.f16, coeur.u8 et region.u8,
sert directement d'entrée. Avec --historique, le banc vérifie les entrées et les décisions F/R/T,
calcule l'ancre F avec le même exécutable dense et la conserve en VRAM jusqu'à T.
--fenetre-fixe emploie la forme unique de six lignes sur quatre colonnes de tuiles utilisée en lecture.

Une fixture JSON peut également décrire l'image NCHW RGB FP16 LE après prétraitement, la sortie résidente
antérieure effective (même pour une écriture en place) et le core u8 par tuile, ligne par ligne.
Exemple de métadonnées (les chemins sont relatifs au JSON) :
  {"frame": 43, "width": 1920, "height": 1080, "tile_w": 64, "tile_h": 16,
   "shift_step": 2, "shift_step_y": 4, "shift_x": 0, "shift_y": 0, "scale": 2,
   "image": "input.f16", "previous": "previous.f16", "core": "core.u8"}
Le champ facultatif `native_output` ajoute une comparaison avec la sortie native capturée.
Le banc chronomètre la réutilisation d'une décision CPU fournie, une fois les données sur GPU.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

if __package__:
    from . import couche_span
    from .graphe_region_span import choose_plan, fixed_plan, wrap
    from .serie import essai_exclusif
else:
    import couche_span
    from graphe_region_span import choose_plan, fixed_plan, wrap
    from serie import essai_exclusif


NAMES = ['dense', 'region']


def native_capture(file, meta):
    image = 'Entree.rgb.f16'
    previous = 'Precedente-sortie.rgb.f16'
    batch, channels, height, width = meta['tampons'][image]['forme_nchw']
    if (batch, channels) != (1, 3) or meta['tampons'][previous]['forme_nchw'] != [1, 3, 2*height, 2*width]:
        raise ValueError('formes NCHW de la capture incohérentes')
    for name in (image, previous):
        desc = meta['tampons'][name]
        if desc['encodage'] != 'IEEE 754 binary16, little endian' or couche_span.digest(file.parent / name) != desc['sha256']:
            raise ValueError(f'encodage ou SHA-256 incorrect pour {name}')
    cols, rows = meta['grille_colonnes_lignes']
    tw, th = meta['tuile_largeur_hauteur']
    dx, dy = meta['decalage_entree_xy']
    return {**meta, 'frame': meta['courante']['id'], 'height': height, 'width': width,
            'rows': rows, 'cols': cols, 'tile_h': th, 'tile_w': tw, 'shift_y': dy, 'shift_x': dx,
            'shift_step': 2, 'shift_step_y': 4, 'scale': meta['echelle'], 'previous_in_place': meta['en_place'],
            'image': image, 'previous': previous, 'core': 'coeur.u8', 'region_native': 'region.u8'}


def verify_native_mask(files, meta, core):
    rx, ry = meta['halo_colonnes_lignes']
    rows, cols = core.shape
    wide = np.zeros_like(core)
    for y, x in zip(*core.nonzero()):
        wide[max(0, y-ry):min(rows, y+ry+1), max(0, x-rx):min(cols, x+rx+1)] = True
    if (meta['coeur_octets'] != core.size or meta['coeur_tuiles'] != int(core.sum()) or
            meta['region_tuiles'] != int(wide.sum()) or
            not np.array_equal(np.fromfile(files['region_native'], np.uint8), wide.ravel())):
        raise ValueError('les masques natifs divergent du cœur et de son halo capturés')
    value = 1469598103934665603  # empreinte du cœur écrite par le banc de capture CUDA
    for byte in files['core'].read_bytes():
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    if f'hash {value}' not in files['core'].with_name('modele.txt').read_text().splitlines():
        raise ValueError('le cœur ne correspond pas à son empreinte dans modele.txt')


def load_capture(file, blocks, fixed):
    meta = json.loads(file.read_text())
    if 'tampons' in meta:
        meta = native_capture(file, meta)
    if not any(meta.get(k) is not None for k in ('frame', 'pts', 'pts_ns')):
        raise ValueError("la capture doit identifier l'image planifiée par son index ou son PTS")
    h, w, th, tw, dy, dx = [meta[k] for k in ('height','width','tile_h','tile_w','shift_y','shift_x')]
    sy = meta.get('shift_step_y') or meta['shift_step']
    if (any(type(v) is not int or v <= 0 or v > 16384 or v % 2 for v in (h,w,th,tw)) or
            type(dx) is not int or type(dy) is not int or
            meta['scale'] != 2 or not (sy > 0 and meta['shift_step'] > 0) or
            dx % meta['shift_step'] or dy % sy or abs(dx) >= w or abs(dy) >= h or
            ((dy or dx) and meta.get('previous_in_place', False))):
        raise ValueError('géométrie ou décalage étranger au contrat next_span_tiles')
    rows, cols = -(-h//th), -(-w//tw)
    if rows*cols > 4096 or (rows, cols) != (meta.get('rows',rows),meta.get('cols',cols)):
        raise ValueError('grille du lecteur incohérente')
    sizes = dict(image=6*w*h, previous=24*w*h, core=rows*cols)
    if 'region_native' in meta:
        sizes['region_native'] = rows*cols
    if 'native_output' in meta:
        sizes['native_output'] = 24*w*h
    files = {k: (file.parent / meta[k]).resolve(strict=True) for k in sizes}
    for key, path in files.items():
        if path.stat().st_size != sizes[key]:
            raise ValueError(f'{key} {path} : taille attendue {sizes[key]} octets')
    core = np.fromfile(files['core'], np.uint8).reshape(rows,cols) != 0
    if 'region_native' in files:
        verify_native_mask(files, meta, core)
    active = core.repeat(th,0).repeat(tw,1)[:h,:w]
    if ((dy > 0 and not active[:dy].all()) or (dy < 0 and not active[h+dy:].all()) or
            (dx > 0 and not active[:,:dx].all()) or (dx < 0 and not active[:,w+dx:].all())):
        raise ValueError('le core capturé omet une bande sans antécédent après décalage')
    plan = fixed_plan(core, h, w, th, tw, blocks, dy, dx) if fixed else choose_plan(active, th, tw, blocks, dy, dx)
    return meta, files, core, active, plan


def anchor_history(history, meta, files, plan):
    description = json.loads(history.read_text())
    frames = description['frames']
    if (len(frames)<2 or description['shape'] != plan.shapes[0] or description['format'] != 'NCHW float16 little endian' or
            [f['decision'] for f in frames] != ['F', *['R']*(len(frames)-2), 'T']):
        raise ValueError('l’historique doit rejouer une ancre F, les reprises R puis le cœur T de la fixture')
    ids = [int(f['id']) for f in frames]
    if ids != list(range(ids[0], ids[0]+len(ids))) or (ids[-2], ids[-1]) != (meta['avant']['id'], meta['courante']['id']):
        raise ValueError('images de l’historique désalignées avec la capture du lecteur')
    if [int(f['pts_us']) for f in frames[-2:]] != [meta['avant']['pts_us'],meta['courante']['pts_us']]:
        raise ValueError('PTS de l’historique différents de la capture')
    for frame in frames:
        path = history.parent / frame['fichier']
        if path.stat().st_size != files['image'].stat().st_size or couche_span.digest(path) != frame['sha256']:
            raise ValueError(f'entrée historique incomplète ou modifiée : {path}')
    if (frames[-1]['sha256'] != couche_span.digest(files['image']) or
            (history.parent / (frames[-1]['id']+'.coeur.u8')).read_bytes() != files['core'].read_bytes()):
        raise ValueError('l’image T ou son cœur diffère de la première capture')
    return history.parent / frames[0]['fichier'], description


def emit(args, plan, core, files):
    folder = args.sortie
    raws = ['image.f16', 'precedente.f16', 'core.f16', 'origines.u16']
    (folder/raws[0]).symlink_to(files['image'])
    (folder/raws[1]).symlink_to(files['previous'])
    if plan.capacity:
        raws[2:] = ['masque-et-fenetres.f16']
        positions = np.zeros((plan.capacity, 2), dtype='<u2')
        positions[:len(plan.starts)] = plan.starts
        with (folder/raws[2]).open('wb') as stream:
            core.astype('<f2').tofile(stream)
            positions.tofile(stream)
            np.asarray([len(plan.starts)], dtype='<u2').tofile(stream)
    else:
        core.astype('<f2').tofile(folder/raws[2])
        np.asarray(plan.starts, dtype='<u2').tofile(folder/raws[3])
    inputs = [{'shape':s, 'file':f} for s, f in zip(plan.bindings, raws, strict=True)]
    case = {'variants': NAMES, 'inputs': inputs, 'output': plan.shapes[1]}
    if 'anchor' in files:
        (folder/'ancre-entree.f16').symlink_to(files['anchor'].resolve())
        case['previous_from_image'] = 'ancre-entree.f16'
    (folder/'case.json').write_text(json.dumps(case))
    for name in NAMES:
        dense = name == 'dense'
        size = (plan.height, plan.width) if dense else plan.window
        target = folder/(name+'.mlir')
        # Même recette du lecteur sur les deux formes. Le frontal vérifie localement si les bandes conv_cat s'appliquent.
        options = ['--projection-strips'] if args.projection_par_bandes else []
        subprocess.run([args.frontal, args.poids, *map(str,size), target, *options], check=True)
        target.write_text(wrap(target.read_text(), plan, dense))


class Difference:
    def __init__(self):
        self.count = self.unequal = 0
        self.square = self.absolute = self.maximum = 0.

    def compare(self, a, b, where=None):
        if where is not None:
            a, b = a[:,where], b[:,where]
        if not a.size:
            return
        self.count += int(a.size)
        self.unequal += int(np.count_nonzero(a.view('<u2') != b.view('<u2')))
        err = np.abs(a.astype(np.float32) - b.astype(np.float32))
        self.square += float(np.sum(err*err, dtype=np.float64))
        self.absolute += float(np.sum(err, dtype=np.float64))
        self.maximum = max(self.maximum, float(err.max()))

    def result(self):
        rmse = np.sqrt(self.square/self.count) if self.count else 0.
        return {'elements':self.count, 'different_fp16_words':self.unequal, 'max_abs':self.maximum,
                'mean_abs_8bit_levels':255*self.absolute/self.count if self.count else None,
                'psnr_peak_1_db':float(-20*np.log10(rmse)) if rmse else None}


def quality(folder, plan, active, files):
    h, w = plan.height*2, plan.width*2
    def output(path):
        if path.stat().st_size != 6*h*w:
            raise ValueError(f'sortie incomplète {path}')
        return np.memmap(path, '<f2', 'r', shape=(3,h,w))
    a, b, old = map(output, [folder/'dense.fp16', folder/'region.fp16', files['previous']])
    native = output(files['native_output']) if 'native_output' in files else None
    active = active.repeat(2,0).repeat(2,1)
    seams = np.zeros_like(active)
    for sy, sx in plan.starts:
        y0,y1,x0,x1 = 2*sy,2*(sy+plan.core_h),2*sx,2*(sx+plan.core_w)
        for y in (y0,y1):
            seams[max(0,y-2):min(h,y+2),x0:x1] = True
        for x in (x0,x1):
            seams[y0:y1,max(0,x-2):min(w,x+2)] = True
    seams[2:] |= active[2:] != active[:-2]
    seams[:-2] |= active[:-2] != active[2:]
    seams[:,2:] |= active[:,2:] != active[:,:-2]
    seams[:,:-2] |= active[:,:-2] != active[:,2:]
    seams[:2] = seams[-2:] = True
    seams[:,:2] = seams[:,-2:] = True
    stats = {k:Difference() for k in ('dense_entier','dense_coeur','dense_coutures_et_bords_du_coeur',
                                       'dense_zones_reprises','precedente_zones_reprises')}
    if native is not None:
        stats['native_entier'] = Difference()
    dy, dx = plan.dy*2, plan.dx*2
    worst_block = worst_luma = 0.
    for y in range(0,h,16):
        s = slice(y,min(y+16,h))
        aa, bb, mask = a[:,s], b[:,s], active[s]
        if not np.isfinite(aa).all() or not np.isfinite(bb).all():
            raise ValueError('sortie non finie')
        stats['dense_entier'].compare(aa,bb)
        stats['dense_coeur'].compare(aa,bb,mask)
        stats['dense_coutures_et_bords_du_coeur'].compare(aa,bb,mask & seams[s])
        stats['dense_zones_reprises'].compare(aa,bb,~mask)
        if native is not None:
            if not np.isfinite(native[:,s]).all():
                raise ValueError('sortie CUDA native non finie')
            stats['native_entier'].compare(native[:,s],bb)
        # La bande sans antécédent a déjà été validée entièrement active dans load_capture.
        iy0, iy1 = max(y,dy), min(s.stop,h+dy)
        ix0, ix1 = max(0,dx), min(w,w+dx)
        if iy1 > iy0:
            prev = old[:,iy0-dy:iy1-dy,ix0-dx:ix1-dx]
            stats['precedente_zones_reprises'].compare(prev,b[:,iy0:iy1,ix0:ix1],~active[iy0:iy1,ix0:ix1])
        err = np.abs(aa.astype(np.float32)-bb.astype(np.float32)).mean(axis=0).sum(axis=0, dtype=np.float64)
        starts = np.arange(0,w,16)
        blocks = np.add.reduceat(err,starts) / ((s.stop-y)*np.minimum(16,w-starts))
        worst_block = max(worst_block, 255*float(blocks.max()))
        # rgb_pair_diff.comp utilise la luma BT.709 en FP32, puis tronque le pire bloc en 1/256 de niveau.
        luma = lambda x: (x[0].astype('f4')*0.2126 + x[1].astype('f4')*0.7152 + x[2].astype('f4')*0.0722)
        err_y = np.abs(luma(aa)-luma(bb)).sum(axis=0,dtype=np.float64)
        blocks_y = np.add.reduceat(err_y,starts) / ((s.stop-y)*np.minimum(16,w-starts))
        worst_luma = max(worst_luma, float(blocks_y.max()))
    if stats['precedente_zones_reprises'].count != stats['dense_zones_reprises'].count:
        raise ValueError('reprise incomplète')
    return {**{k:s.result() for k,s in stats.items()}, 'worst_16x16_mean_8bit_levels':worst_block,
            'worst_luma_bt709_16x16_limited':int(worst_luma*219*256)/256,
            'worst_luma_bt709_16x16_full':int(worst_luma*255*256)/256}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ('capture', 'frontal', 'poids', 'sortie'):
        parser.add_argument('--' + key, type=Path, required=True)
    for key in ('plugin', 'banc'):
        parser.add_argument('--' + key, type=Path)
    parser.add_argument('--chemin-bibliotheques', type=Path,
                        help='fichier zml-ld-library-path du greffon PJRT CUDA dépaqueté')
    parser.add_argument('--preparer-seulement', action='store_true')
    parser.add_argument('--fenetre-fixe', action='store_true', help='une taille 6×4 tuiles, compte et masque dynamiques')
    parser.add_argument('--historique', type=Path, help='les décisions F,R…,T et leurs entrées RGB après prétraitement')
    parser.add_argument('--projection-par-bandes', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--exiger-coeur-exact', action='store_true',
                        help='échoue si un mot FP16 actif diffère du calcul dense')
    parser.add_argument('--passes', type=int, default=30)
    parser.add_argument('--chauffe', type=int, default=5)
    args = parser.parse_args()
    if not args.preparer_seulement and (not args.plugin or not args.banc or args.passes < 2 or args.chauffe < 1):
        parser.error('la mesure requiert --plugin, --banc, au moins 2 passes et une chauffe')
    return args


def measure(args, report):
    report['sha256'].update(banc=couche_span.digest(args.banc), plugin=couche_span.digest(args.plugin))
    env = couche_span.cuda_environment(args.plugin.resolve())
    if args.chemin_bibliotheques:
        paths = args.chemin_bibliotheques.read_text().strip().split(os.pathsep)
        if not paths or any(not p or not Path(p).is_absolute() or not Path(p).is_dir() for p in paths):
            raise ValueError('liste de répertoires CUDA introuvable ou incomplète')
        env['LD_LIBRARY_PATH'] = os.pathsep.join(paths + ([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
        report['zml_library_dirs'] = paths
    report['XLA_FLAGS'] = env.get('XLA_FLAGS', '')
    log = args.sortie / 'pjrt.tsv'
    command = [args.banc, 'measure-fragment', args.plugin.resolve(), args.sortie, str(args.passes), str(args.chauffe)]
    with log.open('w') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    couche_span.records(args, log.read_text(), report, NAMES)
    report['executables'] = {}
    for name in NAMES:
        [cache] = args.sortie.glob(f'{name}.mlir.*.0.pjrt')
        audit = couche_span.origine.audit(args.sortie / (name + '.mlir'), cache)
        report['executables'][name] = audit
        if audit['stablehlo_custom_calls']:
            raise ValueError(f'{name} contient un appel externe avant compilation par PJRT')


def main():
    args = arguments()
    with args.poids.open('rb') as f:
        header = f.read(40)
    if len(header) != 40 or header[:8] != b'AJPSPAN8':
        raise ValueError('paquet de poids SPAN attendu')
    blocks = struct.unpack_from('<I', header, 12)[0]
    if blocks not in (5, 8):
        raise ValueError('le champ réceptif est validé pour SPAN-F3 b5 et b8')
    meta, files, core, active, plan = load_capture(args.capture, blocks, args.fenetre_fixe)
    if args.historique:
        files['anchor'], meta['historique'] = anchor_history(args.historique, meta, files, plan)
    if meta.get('blocks', blocks) != blocks:
        raise ValueError('la profondeur du modèle capturé diffère du paquet de poids')
    if 'weights_sha256' in meta and meta['weights_sha256'] != couche_span.digest(args.poids):
        raise ValueError("l'empreinte du paquet de poids capturé diffère")
    args.sortie = args.sortie.resolve()
    args.sortie.mkdir(parents=True, exist_ok=False)
    emit(args, plan, core, files)
    paths = {**files, 'capture': args.capture, 'frontal': args.frontal, 'poids': args.poids}
    paths.update({name: args.sortie / (name + '.mlir') for name in NAMES})
    report = {
        'capture': meta,
        'sha256': {name: couche_span.digest(path) for name, path in paths.items()},
        'plan': {**asdict(plan), 'window': plan.window, 'core_tiles': int(core.sum()), 'grid_tiles': core.size,
                 'active_pixels': int(active.sum()), 'computed_input_pixels_with_halos': plan.cost,
                 'full_input_pixels': active.size, 'window_fraction': plan.cost / active.size},
        'projection_par_bandes': args.projection_par_bandes, 'rounds': [], 'memory_bytes': {},
    }
    destination = args.sortie / 'rapport.json'
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if args.preparer_seulement:
        return
    measure(args, report)
    if args.historique:
        files['previous'] = args.sortie / 'ancre-pjrt.fp16'
        report['sha256']['previous_pjrt'] = couche_span.digest(files['previous'])
    report['qualite'] = quality(args.sortie, plan, active, files)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if report['qualite']['precedente_zones_reprises']['different_fp16_words']:
        raise SystemExit('la sortie hors cœur ne reprend pas exactement la précédente')
    if args.exiger_coeur_exact and report['qualite']['dense_coeur']['different_fp16_words']:
        raise SystemExit('le calcul régional diffère du dense au bit dans le cœur')
    print(destination)


if __name__ == '__main__':
    with essai_exclusif():
        main()
