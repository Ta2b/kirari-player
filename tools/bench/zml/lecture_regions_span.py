#!/usr/bin/env python3
"""Mesure les tuiles mobiles en lecture ZML sur le même binaire avec son cache réchauffé.

A désactive les tuiles, B les autorise. La reprise d'une image entière reste disponible des deux côtés.
La passe de contrôle recalcule périodiquement une sortie dense et relève l'écart de luma dans le lecteur.
Les quatre séries chronométrées s'exécutent ensuite sans ce calcul supplémentaire.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import tomllib

from couche_span import digest
from lecture import configuration, player_environment, presentation, run
from serie import essai_exclusif


def play(args, tag, mode, seconds, timed):
    binary = args.kirari_off if mode == 'off' else args.kirari
    directory = args.sortie / ('off' if mode == 'off' else 'on')
    directory.mkdir(exist_ok=True)
    settings = directory / 'reglages'
    if not settings.exists():
        configuration(settings, 'zml')
    stem = args.sortie / tag
    log = stem.with_suffix('.log')
    command = [binary, 'play', args.video, '--debug', '--mute', '--sdr', '--no-resume', '--rife=0',
               '--no-span-native', '--no-scene-map', '--no-restore-lines', '--present=auto',
               f'--start={getattr(args,"debut",0)}', f'--window={args.fenetre}', f'--work-height={args.hauteur}', f'--model={args.modele}',
               f'--data-dir={settings}', f'--seconds={seconds}', f'--stats={stem}.tsv', f'--bench-out={stem}.toml']
    if mode == 'dense':
        command.append('--no-span-tiles')
    elif mode == 'controle':
        command.append('--span-tiles-check')
    run(command, log, args.timeout, player_environment(directory))
    text = log.read_text()
    measurement = tomllib.loads(stem.with_suffix('.toml').read_text())
    if measurement['engine'] != 'zml' or not re.search(r'interop · zml [^\n]*[1-9]\d*/[1-9]\d* passes', text):
        raise ValueError(f'le journal ne confirme pas ZML et le partage GPU pour {tag}')
    tiles = [line.split('SPAN par tuiles :', 1)[1].strip() for line in text.splitlines() if 'SPAN par tuiles :' in line]
    submitted = sum(map(int,re.findall(r'SPAN régional · [^\n]*? : (\d+) soumissions GPU',text)))
    planned = sum(int(m[1]) for line in tiles if (m:=re.match(r'(\d+) images sur',line)))
    gate = None
    if mode == 'controle':
        match = re.search(r'contrôle sur (\d+) images contre un calcul complet : pire bloc ([\d.]+) niveau', text)
        if match:
            worst = float(match[2])
            gate = {'images':int(match[1]), 'pire_bloc_luma_niveaux':worst, 'sous_un_niveau':worst < 1}
    role = next(stage for stage in measurement['gpu_stage'] if stage['name'] == 'rôle agrandissement')
    fresh, missed = measurement['new_frames'], measurement['missing']
    return {'tag':tag, 'mode':mode, 'chronometre':timed, 'tiles':tiles, 'regional_observe':submitted>0,
            'regional_soumis':submitted, 'regional_planifie':planned, 'controle':gate, 'role':role,
            'source_manquees':missed, 'source_manquees_pct':100*missed/(fresh+missed), 'images_neuves':fresh,
            'dropped':measurement['dropped'], 'presentation':presentation(stem)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ('kirari','kirari-off','video','modele','sortie'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--hauteur',type=int,default=1080)
    parser.add_argument('--fenetre',default='1600x900')
    parser.add_argument('--secondes',type=int,default=4)
    parser.add_argument('--debut',type=float,default=0,help='premier PTS du passage, en secondes')
    parser.add_argument('--controle-secondes',type=int,default=5)
    parser.add_argument('--timeout',type=int,default=180)
    parser.add_argument('--cache-de', type=Path, help='Reprendre les mêmes exécutables PJRT ON/OFF d’un rapport antérieur')
    args = parser.parse_args()
    for key in ('kirari','kirari_off','video','modele','sortie'):
        setattr(args,key,getattr(args,key).resolve())
    args.sortie.mkdir(parents=True,exist_ok=False)
    report = {'sha256':{k:digest(getattr(args,k)) for k in ('video','modele','kirari','kirari_off')}, 'passages':[]}
    cache = Path('profil/.cache/kirari/engines/zml')
    for label, binary in [('on',args.kirari),('off',args.kirari_off)]:
        module = binary.parent / 'kirari_backend_zml.so'
        if module.is_file():
            report['sha256']['module_'+label] = digest(module)
    if args.cache_de:
        seed = json.loads((args.cache_de / 'rapport.json').read_text())
        for field in ('modele','module_on','module_off'):
            if seed['sha256'].get(field) != report['sha256'][field]:
                raise ValueError(f'le cache fourni ne correspond pas au binaire ou au modèle ({field})')
        for label in ('on','off'):
            shutil.copytree(args.cache_de / label / cache, args.sortie / label / cache)
        report['cache_de'] = str(args.cache_de.resolve())
    series = [('temoin-compile','off',2), ('chauffe','region',2), ('controle','controle',args.controle_secondes),
              ('A1','dense',args.secondes), ('B1','region',args.secondes), ('B2','region',args.secondes), ('A2','dense',args.secondes)]
    path = args.sortie / 'rapport.json'
    for i, (tag, mode, seconds) in enumerate(series):
        result = play(args,tag,mode,seconds,i>=3)
        report['passages'].append(result)
        if tag in ('temoin-compile','chauffe'):
            label = 'on' if tag == 'chauffe' else 'off'
            report.setdefault('executables',{})[label] = {p.name:digest(p) for p in sorted((args.sortie / label / cache).glob('*.pjrt'))}
            if args.cache_de and report['executables'][label] != seed['executables'][label]:
                raise ValueError(f'les exécutables {label} du cache fourni ont changé')
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False))
        print(tag, result['tiles'], result['role'], flush=True)
    print(path)
    if not any(r['mode']=='controle' and r['controle'] for r in report['passages']):
        raise SystemExit('Aucun contrôle de luma régional lors de la passe dédiée. Voir la géométrie et les motifs des images entières.')
    if not all(r['regional_observe'] for r in report['passages'] if r['chronometre'] and r['mode']=='region'):
        raise SystemExit('Aucune région sur au moins un passage régional chronométré. Les refus figurent au rapport.')
    if not all(r['controle']['sous_un_niveau'] for r in report['passages'] if r['controle']):
        raise SystemExit('Le pire bloc de luma publié par le lecteur atteint un niveau sur le passage de contrôle.')


if __name__ == '__main__':
    with essai_exclusif():
        main()
