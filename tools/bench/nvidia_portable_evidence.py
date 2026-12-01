"""Inventaire et index local des preuves NVIDIA par machine (Python 3.11+, sans dépendance).

N'ouvre aucune lecture et ne lance ni moteur ni compilation. `inventory` interroge le poste réel;
`seal` indexe des preuves déjà produites; `check` vérifie leur intégrité et leur présence.
Ce n'est ni un oracle de qualité ni une autorisation de publication.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET


MODELS = ('span-balanced', 'temporalfix', 'rife425', 'rife422', 'distildrba', 'gmfss')
ARTIFACTS = ('reader', 'backend', 'trtexec', 'cmake-cache', 'nvinfer', 'cuda-runtime', 'clip')
CACHE_CASES = ('local-build', 'signed-cold', 'warm', 'absent', 'altered-plan', 'bad-signature',
               'revoked', 'wrong-class', 'wrong-os', 'vulkan-recovery', 'seek-profile')
NEGATIVE_CACHE = ('absent', 'altered-plan', 'bad-signature', 'revoked', 'wrong-class', 'wrong-os')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')


def run(argv):
    try:
        p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                           encoding='utf-8', errors='replace', check=False)
        return {'argv': argv, 'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'argv': argv, 'returncode': None, 'stdout': '', 'stderr': str(exc)}


def file_record(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'fichier absent/vide : {path}')
    return {'size': path.stat().st_size, 'sha256': digest(path)}


def pair(value):
    name, sep, raw = value.partition('=')
    if not sep or not name or not raw:
        raise ValueError('format rôle=chemin obligatoire')
    return name, raw


def gpu_identity_valid(gpu, sm):
    if not isinstance(gpu, dict) or type(sm) is not int or sm not in (86, 89, 120):
        return False
    if not all(isinstance(gpu.get(key), str) for key in ('name', 'compute_cap', 'uuid', 'driver')):
        return False
    return bool(gpu.get('name') and gpu.get('compute_cap') == f'{sm//10}.{sm%10}' and
                re.fullmatch(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}', gpu.get('uuid', '')) and
                re.fullmatch(r'\d+(?:\.\d+)+', gpu.get('driver', '')) and
                str(gpu.get('vram_mib', '')).isdigit() and int(gpu['vram_mib']) > 0)


def inventory(args):
    facts = {'system': platform.system().lower(), 'release': platform.release(), 'version': platform.version(),
             'machine': platform.machine(), 'python': platform.python_version()}
    problems = []
    if facts['system'] != args.os or 'microsoft' in facts['release'].lower():
        problems.append('OS natif demandé non attesté (WSL ne qualifie pas Windows/Linux natif)')
    queries = {
        'gpus': ['nvidia-smi', '--query-gpu=index,name,uuid,pci.bus_id,compute_cap,driver_version,memory.total',
                 '--format=csv,noheader,nounits'],
        'driver': ['nvidia-smi', '-q'], 'toolkit': ['nvcc', '--version'],
        'commit': ['git', 'rev-parse', 'HEAD'], 'dirty': ['git', 'status', '--porcelain'],
    }
    commands = {k: run(v) for k, v in queries.items()}
    fields = ('index', 'name', 'uuid', 'pci_bus', 'compute_cap', 'driver', 'vram_mib')
    gpu_rows = [dict(zip(fields, map(str.strip, row))) for row in csv.reader(commands['gpus']['stdout'].splitlines())
                if len(row) == len(fields)]
    matches = [row for row in gpu_rows if row['index'] == str(args.gpu_index)]
    gpu = matches[0] if len(matches) == 1 else None
    if commands['gpus']['returncode'] != 0 or not gpu_identity_valid(gpu, args.sm):
        problems.append('GPU NVIDIA cible / SM / UUID / pilote / VRAM non attestés')
    if commands['driver']['returncode'] != 0:
        problems.append('inventaire complet nvidia-smi indisponible')
    if commands['toolkit']['returncode'] != 0 or 'release ' not in commands['toolkit']['stdout']:
        problems.append('version du toolkit CUDA de construction non attestée')
    commit = commands['commit']['stdout'].strip()
    if commands['commit']['returncode'] != 0 or not re.fullmatch(r'[0-9a-f]{40}', commit):
        problems.append('commit inconnu')
    if commands['dirty']['returncode'] != 0:
        problems.append('état du code inconnu')
    dirty = bool(commands['dirty']['stdout'].strip())
    artifacts = {}
    for spec in args.file:
        name, raw = pair(spec)
        if name in artifacts:
            raise ValueError(f'rôle dupliqué : {name}')
        path = Path(raw).resolve()
        try:
            artifacts[name] = {'source': str(path), **file_record(path)}
        except ValueError as exc:
            problems.append(str(exc))
    for req in (*ARTIFACTS, *('model.' + m for m in args.scope)):
        if req not in artifacts:
            problems.append(f'artefact requis absent : {req}')
    if 'cmake-cache' in artifacts:
        body = Path(artifacts['cmake-cache']['source']).read_text(encoding='utf-8', errors='replace')
        for key, value in [('CMAKE_BUILD_TYPE', 'Release'), ('KIRARI_WITH_CUDA', 'ON'), ('KIRARI_DEV_BACKEND_PATHS', 'OFF')]:
            if not re.search(rf'(?m)^{key}:[^=]+={value}$', body):
                problems.append(f'cache de compilation : {key}={value} non prouvé')
        arch = re.search(r'(?m)^KIRARI_CUDA_ARCHITECTURES:[^=]+=(.+)$', body)
        if not arch or not re.search(rf'(?:^|;){args.sm}(?:-real)?(?:;|$)', arch[1]):
            problems.append('architecture CUDA réelle non prouvée dans le cache de compilation')
        runtime = re.search(r'(?m)^CUDA_cudart_static_LIBRARY:[^=]+=(.+)$', body)
        if (not runtime or 'cuda-runtime' not in artifacts or
                Path(runtime[1]).resolve() != Path(artifacts['cuda-runtime']['source'])):
            problems.append('archive cudart statique de la compilation non attestée')
    if 'trtexec' in artifacts:
        commands['trtexec_help'] = run([artifacts['trtexec']['source'], '--help'])
        trt = commands['trtexec_help']
        if trt['returncode'] != 0 or not re.search(r'TensorRT v\d+.*\[b\d+\]', trt['stdout'] + trt['stderr']):
            problems.append('version/build trtexec non attestés')
    reader_tag = None
    if 'reader' in artifacts:
        commands['reader_version'] = run([artifacts['reader']['source'], '--version'])
        reader = commands['reader_version']
        match = re.search(r'(?m)^kirari (\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?)$', reader['stdout'])
        if reader['returncode'] == 0 and match:
            reader_tag = 'v' + match[1]
        else:
            problems.append('version du lecteur Release non attestée')
    data = {'schema': 1, 'target': {'os': args.os, 'sm': args.sm}, 'facts': facts, 'gpu': gpu, 'gpus': gpu_rows,
            'commit': commit, 'dirty': dirty, 'reader_tag': reader_tag, 'scope': args.scope, 'artifacts': artifacts,
            'commands': commands, 'problems': problems,
            'note': 'CUDA affiché par nvidia-smi = capacité du pilote, pas version runtime chargée.'}
    write(args.out, data)
    print(json.dumps({'inventory': str(args.out), 'problems': problems, 'dirty': dirty}, ensure_ascii=False))
    return int(bool(problems))


def relative_file(bundle, raw):
    path = Path(raw)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('preuve obligatoirement relative au dossier de campagne')
    full = (bundle / path).resolve()
    if not full.is_relative_to(bundle):
        raise ValueError('preuve hors dossier')
    return full


def seal(args):
    bundle = args.bundle.resolve()
    data = {'schema': 1, 'inventory_sha256': digest(bundle / 'inventory.json'), 'roles': {}}
    for spec in args.proof:
        role, raw = pair(spec)
        path = relative_file(bundle, raw)
        record = {'path': Path(raw).as_posix(), **file_record(path)}
        data['roles'].setdefault(role, []).append(record)
    write(bundle / 'evidence.json', data)
    return 0


def presentation(stats, screen=None):
    with stats.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    if not rows:
        raise ValueError('aucune ligne de présentation')
    fresh = [r for r in rows if r['fresh'] == '1']
    pts = [int(r['pts_us']) for r in fresh]
    if len(pts) < 2 or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError('PTS neuves non croissants ou insuffisants')
    ids = [int(r['present_id']) for r in fresh]
    positive = [i for i in ids if i > 0]
    if len(set(positive)) != len(positive):
        raise ValueError('identifiants de présentation des images neuves non uniques')
    levels = set(r['level'] for r in rows)
    if len(levels) != 1:
        raise ValueError('niveau de présentation change en cours de passage')
    level = next(iter(levels))
    feedback = {}
    if level == 'wayland':
        if screen is None:
            raise ValueError('sidecar Wayland requis')
        with screen.open(encoding='utf-8', newline='') as f:
            stamps = list(csv.DictReader(f, delimiter='\t'))
        source = [(int(r['seq']), int(r['presented_us'])) for r in stamps]
    elif level in ('timing', 'timing-absolute', 'wait'):
        source = [(int(r['feedback_id']), int(r['visible_us'])) for r in rows]
    elif level == 'open':
        source = []
    else:
        raise ValueError(f'niveau inconnu : {level}')
    known = set(positive)
    for pid, date in source:
        if pid in known and date > 0:
            if pid in feedback and feedback[pid] != date:
                raise ValueError('horodatages contradictoires pour un même retour')
            feedback[pid] = date
    dated = level in ('wayland', 'timing', 'timing-absolute')
    by_id = {pid: pts[i] for i, pid in enumerate(ids) if pid > 0}
    # Deux retours portant la même date ne sont pas deux instants visibles distincts.
    # Garde conservatrice utilisée par le banc Wayland : seule la plus récente soumission.
    if dated:
        by_date = {}
        for pid, date in feedback.items():
            by_date[date] = max(pid, by_date.get(date, 0))
        ordered = [(pid, date) for date, pid in sorted(by_date.items())]
    else:
        ordered = sorted(feedback.items())
    confirmed_pts = [by_id[pid] for pid, _ in ordered]
    if any(b <= a for a, b in zip(confirmed_pts, confirmed_pts[1:])):
        raise ValueError('retours dans un ordre PTS incompatible')
    timestamps = [date for _, date in ordered]
    intervals = sorted(b-a for a, b in zip(timestamps, timestamps[1:])) if dated else []
    def percentile(q):
        if not intervals:
            return None
        k = (len(intervals)-1)*q
        lo = int(k)
        return (intervals[lo] + (k-lo)*(intervals[min(lo+1, len(intervals)-1)]-intervals[lo]))/1000
    hz = ((len(timestamps)-1)*1e6/(timestamps[-1]-timestamps[0])
          if dated and len(timestamps) > 1 else None)
    return {'level': level, 'fresh_submitted': len(fresh), 'confirmed_ids': len(feedback),
            'confirmed_distinct': len(ordered), 'coverage': len(ordered)/len(fresh),
            'first_submitted_pts_us': pts[0], 'last_submitted_pts_us': pts[-1], 'confirmed_pts_us': confirmed_pts,
            'dated': dated, 'dated_image_rate': hz, 'dated_interval_p50_ms': percentile(.50),
            'dated_interval_p95_ms': percentile(.95), 'dated_interval_p99_ms': percentile(.99),
            'note': 'wait = date de sondage, pas premier pixel ; open = soumission seulement.'}


def cache_has_playback(paths):
    for path in paths:
        if path.suffix.lower() != '.tsv':
            continue
        with path.open(encoding='utf-8', newline='') as f:
            rows = csv.DictReader(f, delimiter='\t')
            if not {'fresh', 'pts_us'} <= set(rows.fieldnames or []):
                continue
            pts = [int(row['pts_us']) for row in rows if row['fresh'] == '1']
            if len(set(pts)) >= 2:
                return True
    return False


def cache_receipt(paths, case, target, gpu):
    matches = []
    for path in paths:
        if path.suffix.lower() != '.json':
            continue
        obj = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(obj, dict) and obj.get('case') == case:
            matches.append(obj)
    if len(matches) != 1:
        raise ValueError('reçu cache unique absent')
    obj = matches[0]
    builds = obj.get('builder_invocations')
    if obj.get('completed') is not True or type(builds) is not int or builds < 0:
        raise ValueError('fin de lecture et nombre de constructeurs non prouvés')
    before, after = obj.get('before'), obj.get('after')
    for listing in (before, after):
        if not isinstance(listing, dict) or not all(
            re.fullmatch(r'aji-v3-[0-9a-f]{64}\.engine', name) and isinstance(sha, str) and
            re.fullmatch(r'[0-9a-f]{64}', sha) for name, sha in listing.items()
        ):
            raise ValueError('inventaire cache avant/après incomplet ou invalide')
    if case == 'local-build':
        if before or not after or builds < 1:
            raise ValueError('construction de référence neuve non prouvée')
    elif builds:
        raise ValueError('constructeur TensorRT lancé hors cas de construction')
    if case == 'signed-cold' and (before or not after):
        raise ValueError('publication signée à froid non prouvée')
    if case == 'warm' and (not before or after != before):
        raise ValueError('reprise cache chaud sans changement non prouvée')
    if case in NEGATIVE_CACHE and (before or after):
        raise ValueError('cache TensorRT non vierge ou plan non autorisé adopté')
    if case in ('wrong-class', 'wrong-os'):
        other = obj.get('plan_class')
        if (not isinstance(other, dict) or other.get('os') not in ('windows', 'linux') or
                type(other.get('sm')) is not int or other['sm'] <= 0 or not other.get('name')):
            raise ValueError('classe du plan négatif inconnue')
        if case == 'wrong-class' and (other['os'] != target['os'] or
               (other['name'], other['sm']) == (gpu.get('name'), target['sm'])):
            raise ValueError('le contrôle de classe ne porte pas sur une autre classe GPU du même OS')
        if case == 'wrong-os' and other['os'] == target['os']:
            raise ValueError('le contrôle OS ne porte pas sur un autre OS')
    return obj


def cache_manifest(paths, reader_tag):
    manifests = [p for p in paths if p.name == 'plans.toml']
    signatures = [p for p in paths if p.name == 'plans.toml.sig']
    if len(manifests) != 1 or len(signatures) != 1 or manifests[0].parent != signatures[0].parent:
        raise ValueError('plans.toml et plans.toml.sig du cas signé requis')
    if manifests[0].stat().st_size > 1024**2 or signatures[0].stat().st_size > 512:
        raise ValueError('taille du manifeste/signature hors limite')
    signature = signatures[0].read_text(encoding='ascii').strip()
    if not re.fullmatch(r'[0-9a-fA-F]{128}', signature):
        raise ValueError('signature Ed25519 hex de forme invalide')
    with manifests[0].open('rb') as f:
        manifest = tomllib.load(f)
    if (set(manifest) != {'version', 'tag', 'plan'} or type(manifest['version']) is not int or
            manifest['version'] != 1 or not isinstance(reader_tag, str) or manifest['tag'] != reader_tag or
            not isinstance(manifest['plan'], list) or not manifest['plan']):
        raise ValueError('manifeste de plans non conforme')
    names, hashes = set(), []
    for entry in manifest['plan']:
        if (not isinstance(entry, dict) or set(entry) != {'name', 'size', 'sha256'} or
                not isinstance(entry['name'], str) or not re.fullmatch(r'kirari-prebuilt-v1-[0-9a-f]{64}\.engine', entry['name']) or
                entry['name'] in names or type(entry['size']) is not int or not 0 < entry['size'] <= 8*1024**3 or
                not isinstance(entry['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256'])):
            raise ValueError('entrée manifeste invalide')
        names.add(entry['name'])
        hashes.append(entry['sha256'])
    # Structure et empreintes seulement : l'authentification de la vraie signature appartient au lecteur.
    return sorted(hashes)


def check(args):
    bundle = args.bundle.resolve()
    inv_path = bundle / 'inventory.json'
    inv = json.loads(inv_path.read_text(encoding='utf-8'))
    evidence = json.loads((bundle / 'evidence.json').read_text(encoding='utf-8'))
    if not isinstance(inv, dict) or not isinstance(evidence, dict):
        raise ValueError('inventaire/index non objets JSON')
    problems = list(inv.get('problems', ['inventaire incomplet']))
    if inv.get('schema') != 1 or evidence.get('schema') != 1 or evidence.get('inventory_sha256') != digest(inv_path):
        problems.append('index/inventaire non liés ou schéma inconnu')
    if inv.get('dirty'):
        problems.append('arbre source modifié : expérience locale, pas une preuve de release')
    roles = evidence.get('roles', {})
    scope = inv.get('scope', [])
    if not isinstance(roles, dict) or not isinstance(scope, list):
        raise ValueError('index/périmètre non structurés')
    if not scope or any(m not in MODELS for m in scope):
        problems.append('périmètre modèles absent ou inconnu')
    target, gpu = inv.get('target') or {}, inv.get('gpu') or {}
    if not isinstance(target, dict) or not isinstance(gpu, dict):
        raise ValueError('identité GPU/OS non structurée')
    if not gpu_identity_valid(gpu, target.get('sm')):
        problems.append('identité GPU et SM du poste non concordants')
    facts = inv.get('facts') or {}
    if (not isinstance(facts, dict) or not isinstance(facts.get('release'), str) or
            target.get('os') not in ('linux', 'windows') or facts.get('system') != target.get('os') or
            'microsoft' in facts['release'].lower()):
        problems.append('OS natif de la classe non concordant')
    required = {'hardware.junit', 'runtime.loaded', 'runtime.versions', 'display.mode', 'presentation.stats',
                'presentation.log', 'chain.abba',
                'chain.lossless-export', 'chain.telemetry', 'interop.sanitizer', 'cache.manifest',
                *('cache.' + r for r in CACHE_CASES),
                *(f'quality.{m}.{kind}' for m in scope for kind in ('oracle', 'inspector', 'abba'))}
    paths = {}
    seen = set()
    for role, records in roles.items():
        paths[role] = []
        if not isinstance(records, list):
            problems.append(f'{role}: liste de preuves invalide')
            continue
        for r in records:
            try:
                if not isinstance(r, dict):
                    raise ValueError('entrée de preuve non objet')
                path = relative_file(bundle, r['path'])
                now = file_record(path)
                if now != {'size': r['size'], 'sha256': r['sha256']}:
                    raise ValueError('empreinte/taille différente')
                if path in seen:
                    raise ValueError('même fichier réutilisé dans plusieurs preuves')
                seen.add(path)
                paths[role].append(path)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                problems.append(f'{role}: {exc}')
    for role in sorted(required):
        if not paths.get(role):
            problems.append(f'preuve absente : {role}')
    # Marqueurs issus des véritables journaux du lecteur, en complément des reçus du banc.
    def body(role):
        return '\n'.join(p.read_text(encoding='utf-8', errors='replace') for p in paths.get(role, [])
                         if p.suffix.lower() in ('.log', '.txt'))

    runtime_log = body('runtime.loaded')
    toolkit = inv.get('commands', {}).get('trtexec_help', {})
    trt_version = re.search(r'TensorRT v(\d+)\]?\s+\[b(\d+)\]', toolkit.get('stdout', '') + toolkit.get('stderr', ''))
    def matches_runtime(text):
        return bool(trt_version and gpu.get('name') and gpu.get('compute_cap') and
                    re.search(rf'TensorRT {trt_version[1]} sur {re.escape(gpu["name"])} \(sm {re.escape(gpu["compute_cap"])}\)', text))
    if not matches_runtime(runtime_log):
        problems.append('version TensorRT chargée / nom GPU / SM non concordants avec le vrai journal')
    for path in paths.get('runtime.versions', []):
        try:
            receipt = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(receipt, dict):
                raise ValueError('reçu non objet')
            for key in ('cuda_runtime', 'cuda_driver', 'trt_version', 'trt_build', 'headers_build'):
                if type(receipt.get(key)) is not int or receipt[key] <= 0:
                    raise ValueError(f'{key} inconnu')
            if not trt_version or (receipt['trt_version'], receipt['trt_build']) != (int(trt_version[1]), int(trt_version[2])):
                raise ValueError('versions constructeur/runtime divergent')
            if receipt['headers_build'] != receipt['trt_build']:
                raise ValueError('build des en-têtes diffère du runtime')
            for role, key in (('nvinfer', 'library_sha256'), ('cuda-runtime', 'cudart_sha256')):
                if receipt.get(key) != inv['artifacts'][role]['sha256']:
                    raise ValueError(f'empreinte {role} différente')
            if not receipt.get('provenance'):
                raise ValueError('provenance du relevé inconnue')
        except (ValueError, KeyError, OSError, TypeError) as exc:
            problems.append(f'runtime.versions {path.name}: {exc}')
    required_markers = {
        'local-build': ('plan portable :', 'construction de aji-v3-'),
        'signed-cold': (), 'warm': ('moteur en cache aji-v3-',),
        'absent': ('plan TensorRT absent ou invalide',), 'altered-plan': ('SHA-256 du plan préconstruit faux',),
        'bad-signature': ('signature du manifeste des plans absente ou fausse',),
        'revoked': ('signature du manifeste des plans absente ou fausse',),
        'wrong-class': ('plan TensorRT absent ou invalide',), 'wrong-os': ('plan TensorRT absent ou invalide',),
        'vulkan-recovery': ('backend vulkan',),
    }
    receipts = {}
    for case in CACHE_CASES:
        role = 'cache.' + case
        text = body(role)
        if not all(marker in text for marker in required_markers.get(case, ())):
            problems.append(f'cache.{case} : marqueur réel manquant')
        if case != 'vulkan-recovery' and not matches_runtime(text):
            problems.append(f'cache.{case} : runtime/GPU/SM non concordants')
        if case == 'signed-cold' and not re.search(r'plan préconstruit kirari-prebuilt-v1-[0-9a-f]{64}\.engine validé\b', text):
            problems.append('cache.signed-cold : validation effective du plan signé absente')
        if case in NEGATIVE_CACHE and 'SPAN : refusé, lecture sans lui' not in text and 'backend vulkan' not in text:
            problems.append(f'cache.{case} : repli de lecture effectif non attesté')
        if case not in ('local-build', 'vulkan-recovery'):
            if 'constructeur désactivé' not in text or 'construction de aji-v3-' in text:
                problems.append(f'cache.{case} : mode sans constructeur non prouvé')
        if case == 'warm' and 'plan préconstruit' in text:
            problems.append('cache.warm : import répété')
        try:
            if not cache_has_playback(paths.get(role, [])):
                raise ValueError('aucune lecture effective dans les PTS soumis')
            receipts[case] = cache_receipt(paths.get(role, []), case, target, gpu)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            problems.append(f'{role}: {exc}')
    if all(k in receipts for k in ('local-build', 'signed-cold', 'warm')):
        if not (receipts['local-build']['after'] == receipts['signed-cold']['after'] == receipts['warm']['after']):
            problems.append('cache.signed-cold/warm : octets ou identités locales différents du producteur')
    try:
        manifest_hashes = cache_manifest(paths.get('cache.manifest', []), inv.get('reader_tag'))
        for case in ('local-build', 'signed-cold'):
            if case in receipts and manifest_hashes != sorted(receipts[case]['after'].values()):
                problems.append(f'cache.manifest : plans différents des octets de {case}')
    except (ValueError, OSError, TypeError) as exc:
        problems.append(f'cache.manifest : {exc}')
    for path in paths.get('hardware.junit', []):
        try:
            cases = ET.parse(path).getroot().findall('.//testcase')
            if not cases or any(x.find('failure') is not None or x.find('error') is not None for x in cases):
                raise ValueError('aucun cas ou échec JUnit')
            if not any(x.find('skipped') is None and x.get('status') != 'notrun' for x in cases):
                raise ValueError('tous les tests sautés')
        except (ValueError, ET.ParseError) as exc:
            problems.append(f'JUnit {path.name}: {exc}')
    observations = []
    screens = paths.get('presentation.screen', [])
    stat_paths = paths.get('presentation.stats', [])
    logs = paths.get('presentation.log', [])
    # Les sidecars portent le même préfixe que le TSV du lecteur.
    for stats in stat_paths:
        try:
            matching = [p for p in screens if p.name == stats.stem + '.screen.tsv' and p.parent == stats.parent]
            if len(matching) > 1:
                raise ValueError('sidecar ambigu')
            obs = presentation(stats, matching[0] if matching else None)
            obs['file'] = stats.relative_to(bundle).as_posix()
            observations.append(obs)
            if obs['level'] == 'wayland' and target.get('os') != 'linux':
                problems.append(f'{stats.name}: niveau Wayland impossible pour la cible Windows native')
            run_logs = [p for p in logs if p.name == stats.stem + '.log' and p.parent == stats.parent]
            if len(run_logs) != 1:
                problems.append(f'{stats.name}: journal de passage réel absent ou ambigu')
            else:
                text = run_logs[0].read_text(encoding='utf-8', errors='replace')
                if not matches_runtime(text) or not re.search(rf'présentation : niveau {re.escape(obs["level"])}(?:[, (]|$)', text):
                    problems.append(f'{stats.name}: journal du passage GPU/réception non concordant')
            if not obs['dated'] or obs['coverage'] < .9:
                problems.append(f'{stats.name}: pas de datation/90 % de retours indépendants')
        except (ValueError, KeyError, OSError, TypeError) as exc:
            problems.append(f'{stats.name}: {exc}')
    # Dans un même répertoire, une recette/clip/Hz fixes. Ne pas comparer artificiellement
    # les PTS de séquences différentes. Un répertoire n'est pas une preuve ABBA à lui seul.
    groups = {}
    for obs in observations:
        groups.setdefault(Path(obs['file']).parent, []).append(obs)
    for directory, group in groups.items():
        if len(group) < 12:
            problems.append(f'{directory}: moins de 12 passages datés pour trois ABBA formels')
        if len({obs['level'] for obs in group}) != 1:
            problems.append(f'{directory}: niveau de présentation différent entre passages')
    for i, a in enumerate(observations):
        for b in observations[i+1:]:
            if Path(a['file']).parent != Path(b['file']).parent or not a['dated'] or not b['dated']:
                continue
            aa, bb = a['confirmed_pts_us'], b['confirmed_pts_us']
            if (not aa or not bb or abs(aa[0]-bb[0]) > 100000 or abs(aa[-1]-bb[-1]) > 100000 or
                    len(set(aa) & set(bb)) < .9*min(len(aa), len(bb))):
                problems.append(f'PTS confirmés non comparables : {a["file"]} / {b["file"]}')
    result = {'status': 'preuves-indexees-a-relire' if not problems else 'preuves-incompletes',
              'qualified': False, 'target': inv.get('target'), 'scope': scope,
              'unqualified_models': sorted(set(MODELS)-set(scope)), 'presentation': observations,
              'problems': problems, 'note': 'présence/intégrité ≠ validité de la recette, oracle ou performance'}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out:
        write(args.out, result)
    return int(bool(problems))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest='action', required=True)
    i = actions.add_parser('inventory')
    i.add_argument('--os', choices=('windows', 'linux'), required=True)
    i.add_argument('--sm', type=int, choices=(86, 89, 120), required=True)
    i.add_argument('--gpu-index', type=int, required=True)
    i.add_argument('--out', type=Path, required=True)
    i.add_argument('--scope', nargs='+', choices=MODELS, default=list(MODELS))
    i.add_argument('--file', action='append', default=[])
    i.set_defaults(action_fn=inventory)
    s = actions.add_parser('seal')
    s.add_argument('--bundle', type=Path, required=True)
    s.add_argument('--proof', action='append', default=[])
    s.set_defaults(action_fn=seal)
    c = actions.add_parser('check')
    c.add_argument('--bundle', type=Path, required=True)
    c.add_argument('--out', type=Path)
    c.set_defaults(action_fn=check)
    args = p.parse_args()
    try:
        return args.action_fn(args)
    except (ValueError, KeyError, OSError, TypeError, json.JSONDecodeError) as exc:
        print(f'preuve incomplète : {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
