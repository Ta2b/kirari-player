#!/usr/bin/env python3
"""Prépare une revue en aveugle ; ne juge pas la qualité des vidéos."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

import numpy as np

# Protocole/export vidéo exact de motion_capture_compare, luminance du banc de scintillement.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools' / 'bench' / 'qualite'))
from motion_capture_compare import fraction_text  # noqa: E402
from recalage import luma  # noqa: E402

COULEUR = ('color_range', 'color_space', 'color_transfer', 'color_primaries', 'chroma_location')
IMAGE = ('width', 'height', 'pix_fmt', 'sample_aspect_ratio')
CADRAGE = ('crop_top', 'crop_bottom', 'crop_left', 'crop_right')
FLUX = ('coded_width', 'coded_height', 'display_aspect_ratio', 'field_order')
TRAME = ('interlaced_frame', 'top_field_first', 'repeat_pict')
SIDES = ('mastering', 'content light', 'hdr', 'dolby', 'dovi', 'display matrix', 'ambient viewing',
         'stereo', 'spherical', 'film grain', 'icc profile', 'frame cropping', 'pan scan', 'dynamically')
CAS = ('traits fins et aplats', 'panoramique lent ou mouvement sous-pixel', 'occlusion et bords',
       'pose tenue', 'coupe ou fondu', 'début et fin', 'vraies images et synthétiques', 'couleurs et dégradés')
MAX_IMAGES = 600
TAILLE = (160, 90)


def champs(objet, noms):
    return {nom: objet.get(nom) for nom in noms}


def annexes(objet):
    return sorted((x for x in objet.get('side_data_list', [])
                   if any(m in x.get('side_data_type', '').lower() for m in SIDES)),
                  key=lambda x: json.dumps(x, sort_keys=True))


@dataclass(frozen=True)
class Video:
    path: Path
    pts: tuple
    durees: tuple
    flux: dict
    images: tuple


def sonder(path):
    champs_flux = ','.join((*IMAGE, *FLUX, *COULEUR, 'time_base'))
    champs_image = ','.join((*IMAGE, *CADRAGE, *COULEUR, *TRAME, 'pts', 'duration', 'pkt_duration'))
    cmd = ['ffprobe', '-v', 'error', '-threads', '2', '-select_streams', 'v',
           '-show_streams', '-show_frames', '-show_entries',
           f'stream={champs_flux}:stream_tags=rotate:stream_side_data:frame={champs_image}:frame_side_data',
           '-of', 'json', str(path)]
    run = subprocess.run(cmd, text=True, capture_output=True, timeout=45, check=True)
    if run.stderr.strip():
        raise ValueError(f'FFprobe signale un décodage incomplet : {run.stderr.strip()}')
    data = json.loads(run.stdout)
    streams = data.get('streams', [])
    if len(streams) != 1:
        raise ValueError(f'{path.name} : une seule piste vidéo est nécessaire')
    stream = streams[0]
    rows = data.get('frames', [])
    if not 2 <= len(rows) <= MAX_IMAGES:
        raise ValueError(f'{path.name} : utiliser un extrait de 2 à {MAX_IMAGES} images décodées')
    if not stream['width'] or not stream['height']:
        raise ValueError(f'{path.name} : dimensions non déclarées')
    scale = Fraction(stream['time_base'])
    if scale <= 0 or any('pts' not in r or r['pts'] == 'N/A' for r in rows):
        raise ValueError(f'{path.name} : PTS d’image manquant ou illisible')
    pts = tuple(int(r['pts']) * scale for r in rows)
    if any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError(f'{path.name} : PTS dupliqué ou non croissant')
    if any((r['width'], r['height']) != (stream['width'], stream['height']) for r in rows):
        raise ValueError(f'{path.name} : dimensions d’image variables/non alignées sur la piste')
    duration = (r.get('duration', r.get('pkt_duration')) for r in rows)
    durees = tuple(int(d) * scale if d not in (None, 'N/A') else None for d in duration)
    flux = champs(stream, (*IMAGE, *FLUX, *COULEUR))
    flux.update(annexes=annexes(stream), rotate=stream.get('tags', {}).get('rotate'))
    images = tuple({**champs(r, (*IMAGE, *CADRAGE, *COULEUR, *TRAME)), 'annexes': annexes(r)} for r in rows)
    return Video(path, pts, durees, flux, images)


def champs_differents(a, b, lieu):
    differents = ', '.join(k for k in a if a[k] != b[k])
    if differents:
        raise ValueError(f'métadonnées A/B non comparables ({lieu}) : {differents}')


def verifier_sorties(a, b):
    if len(a.pts) != len(b.pts):
        raise ValueError(f'nombre d’images différent : {len(a.pts)} / {len(b.pts)}')
    for x, y in zip(a.pts, b.pts):
        if x != y:
            raise ValueError(f'PTS non identiques : {fraction_text(x)} / {fraction_text(y)} s')
    champs_differents(a.flux, b.flux, 'piste')
    for pts, x, y, dx, dy in zip(a.pts, a.images, b.images, a.durees, b.durees):
        champs_differents(x, y, f'PTS {fraction_text(pts)} s')
        if dx != dy:
            raise ValueError(f'durée d’image différente au PTS {fraction_text(pts)} s')


def verifier_source(a, source):
    if source is None:
        return {'etat': 'non fournie'}
    index = {p: k for k, p in enumerate(a.pts)}
    if any(p not in index for p in source.pts):
        raise ValueError('source : un PTS source n’existe pas exactement dans les sorties')
    positions = [index[p] for p in source.pts]
    facteur = positions[1] - positions[0]
    if positions != list(range(0, len(a.pts), facteur)) or positions[-1] != len(a.pts) - 1:
        raise ValueError('source : sous-grille non régulière ou bornes différentes des sorties')
    dar = a.flux['display_aspect_ratio']
    source_dar = source.flux['display_aspect_ratio']
    if dar and source_dar and dar != source_dar:
        raise ValueError('source : rapport d’affichage différent des sorties')
    return {'etat': 'correspondance temporelle vérifiée, contenu à confirmer à l’œil',
            'positions': positions, 'facteur_pts': facteur,
            'rapport_affichage_commun_signale': bool(dar and source_dar),
            'couleur_signalee': champs(source.flux, COULEUR)}


def images_cpu(video):
    # Comme le banc motion : une image par PTS, sans interpolation ni conversion de cadence.
    # Le format 16 bits du banc scintillement évite de rabattre d'abord les codes 10 bits sur 8 bits.
    w, h = TAILLE
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-xerror', '-threads', '2', '-i', str(video.path),
           '-map', '0:v:0', '-an', '-sn', '-dn', '-filter_threads', '1', '-vf', f'scale={w}:{h}:flags=area',
           '-fps_mode', 'passthrough', '-pix_fmt', 'rgb48le', '-threads', '1', '-f', 'rawvideo', 'pipe:1']
    run = subprocess.run(cmd, capture_output=True, timeout=45, check=True)
    if len(run.stdout) != len(video.pts) * w * h * 6:
        raise ValueError('décodage des repères : le compte d’images ne confirme pas le sondage PTS')
    rgb = np.frombuffer(run.stdout, dtype='<u2').reshape(-1, h, w, 3)
    return [luma(frame) for frame in rgb]


def reperer(a, b, source):
    x, y = images_cpu(a), images_cpu(b)
    ref = images_cpu(source) if source else None

    def delta(m, n):
        return float(np.abs(m - n).mean())

    def meilleurs(values, inverse=False):
        ordre = sorted(values, key=lambda item: ((item[0] if inverse else -item[0]), item[-1]))
        # Éviter de saturer la feuille avec plusieurs images adjacentes du même événement.
        choix = []
        for valeur, premier, dernier in ordre:
            if (inverse or valeur > 0) and all(abs(dernier - p) > Fraction(1, 8) for p in choix):
                choix.append(dernier)
                yield {'debut_pts': fraction_text(premier), 'pts': fraction_text(dernier)}
                if len(choix) == 4:
                    break

    spatial = [(delta(m, n), p, p) for m, n, p in zip(x, y, a.pts)]
    if ref is not None:
        variation = [(delta(m, n), p, q) for m, n, p, q in zip(ref, ref[1:], source.pts, source.pts[1:])]
        faibles = variation
    else:
        bras = [(delta(m, n), delta(o, s), p, q)
                for m, n, o, s, p, q in zip(x, x[1:], y, y[1:], a.pts, a.pts[1:])]
        variation = [(min(u, v), p, q) for u, v, p, q in bras]
        faibles = [(max(u, v), p, q) for u, v, p, q in bras]
    return {'ecart_ab': list(meilleurs(spatial)), 'changements_a_verifier': list(meilleurs(variation)),
            'poses_tenues_a_verifier': list(meilleurs(faibles, inverse=True)),
            'bords_de_sequence': [fraction_text(a.pts[0]), fraction_text(a.pts[-1])]}


def lire_reperes(reperes, pts):
    out = []
    for valeur in reperes:
        stamp, sep, note = valeur.partition('=')
        try:
            p = Fraction(stamp)
        except (ValueError, ZeroDivisionError):
            p = None
        if not sep or not note.strip() or p not in pts:
            raise ValueError(f'repère invalide : {valeur!r} ; fournir PTS exact en secondes=note')
        out.append({'pts': fraction_text(p), 'note': note.strip()})
    return out


def ecrire(out, manifest, roles, source):
    # Répertoire inédit, clé privée séparée ; les liens n'ajoutent aucun octet de média.
    out.mkdir(mode=0o700)
    revue = out / 'revue'
    revue.mkdir()
    cle = {'roles': {}, 'source': str(source.path) if source else None}
    for alias, (role, video) in zip(('A', 'B'), roles):
        (revue / manifest['videos'][alias]).symlink_to(video.path)
        cle['roles'][alias] = {'role': role, 'fichier': str(video.path)}
    with os.fdopen(os.open(out / 'cle-privee.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                   'w', encoding='utf-8') as fichier:
        json.dump(cle, fichier, indent=2, ensure_ascii=False)
        fichier.write('\n')
    (revue / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def local(path):
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'fichier local nécessaire : {path}')
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('temoin', type=Path)
    p.add_argument('candidat', type=Path)
    p.add_argument('--source', type=Path, help='extrait source correspondant exactement, facultatif')
    p.add_argument('--sortie', type=Path, required=True, help='nouveau répertoire, parent déjà présent')
    p.add_argument('--repere', action='append', default=[], metavar='PTS=NOTE', help='repère en secondes, sans nom ni rôle')
    args = p.parse_args(argv)
    try:
        a, b = (sonder(local(path)) for path in (args.temoin, args.candidat))
        verifier_sorties(a, b)
        source = sonder(local(args.source)) if args.source else None
        surface = verifier_source(a, source)
        manuels = lire_reperes(args.repere, a.pts)
        reperes = reperer(a, b, source)
        reperes['manuels'] = manuels
        manifest = {'schema': 1, 'videos': {'A': 'A.video', 'B': 'B.video'},
                    'pts': list(map(fraction_text, a.pts)), 'unite_pts': 'seconde', 'nombre_images': len(a.pts),
                    'metadonnees_communes': a.flux, 'source': surface, 'reperes': reperes,
                    'cas_a_couvrir': CAS,
                    'limites': ['métadonnées absentes ou inconnues non certifiées ; vérifier le cadrage à l’œil',
                                'repères 160×90 sans recalage, ni note ni décision de qualité',
                                'revoir à cadence réelle, mêmes écran et réglages, sans incrustation'],
                    'fiche': {'cas': None, 'pts': None, 'observation': None,
                              'preference': 'A / B / aucune différence / différent sans préférence / non couvert'}}
        roles = [('témoin', a), ('candidat', b)]
        if secrets.randbelow(2):
            roles.reverse()
        ecrire(args.sortie, manifest, roles, source)
    except subprocess.CalledProcessError as err:
        stderr = err.stderr.decode(errors='replace') if isinstance(err.stderr, bytes) else err.stderr
        p.exit(1, f'Garde refusée : {Path(err.cmd[0]).name} : {stderr or err.returncode}\n')
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as err:
        p.exit(1, f'Garde refusée : {err}\n')
    print('Garde A/B satisfaite ; ouvrir la revue sans montrer la clé avant le dépouillement.')


if __name__ == '__main__':
    main()
