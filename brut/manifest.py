#!/usr/bin/env python3
"""MANIFEST.tsv des captures : une ligne par run, d'après son journal, ses options et sa copie de play.toml."""
import re, sys
from pathlib import Path
E = Path(sys.argv[1])
base = {l.split('=')[0].strip(): l.split('=',1)[1].strip() for l in (Path.home()/'kirari-reports/oped/d-komi10/play.toml').read_text().splitlines() if '=' in l and not l.startswith('#')}
opts = {}
for script in ('run.sh', 'run2.sh'):
    for line in (E/script).read_text().splitlines():
        m = re.match(r'\s*(?:TMO=\d+ ; )?prep (\w+)(.*?); run \1 "\$(\w+)" (\d+)(.*)$', line)
        if m: opts[m.group(1)] = (m.group(2).strip(), m.group(3), m.group(4), m.group(5).strip())
def pct(tag):
    f = E/f'{tag}.stats'
    if not f.exists(): return ''
    lines = f.read_text().splitlines()
    if not lines: return ''
    head = lines[0].split('\t'); out = []
    for col in ('render_us', 'queue_wait_us'):
        if col not in head: continue
        i = head.index(col); v = sorted(float(l.split('\t')[i]) for l in lines[1:] if len(l.split('\t')) > i and l.split('\t')[i] not in ('', '-'))
        if v: out.append(f'{col} {v[len(v)//2]:.0f}/{v[min(len(v)-1, int(len(v)*0.99))]:.0f}')
    return '; '.join(out)

rows = ['run\tfichier\tdebut_s\toptions\tcles_play_toml\timages_neuves\tpresentations\tsautees\tmanquees\tpertes_affichage\tpertes_gpu\tips_mouvement\tetages_gpu_p50_p95\tstats_p50_p99']
for log in sorted(E.glob('*.log'), key=lambda p: p.stat().st_mtime):
    tag = log.stem; t = log.read_text(errors='replace')
    fin = re.search(r'fin : (\d+) images neuves, (\d+) présentations, (\d+) sautées, (\d+) manquées', t)
    cad = re.search(r"pertes de l'affichage (\d+).*?pertes du GPU (\d+)", t)
    mv = re.search(r'en mouvement \(hors coupes et dessins tenus\) ([\d.]+) i/s', t)
    roles = re.findall(r'profil GPU : rôle ([^·]+?) · \d+ mesures, total [\d.]+ ms, médiane ([\d.]+) ms, p95 ([\d.]+) ms', t)
    keys = ''
    p = E/f'd-{tag}'/'play.toml'
    if p.exists():
        cur = {l.split('=')[0].strip(): l.split('=',1)[1].strip() for l in p.read_text().splitlines() if '=' in l and not l.startswith('#')}
        keys = ' '.join(f'{k}={v}' for k, v in cur.items() if base.get(k) != v)
    o = opts.get(tag, ('', '', '', ''))
    rows.append('\t'.join([tag, o[1], o[2], o[3], keys,
        *(fin.groups() if fin else ('',)*4), *(cad.groups() if cad else ('','')), mv.group(1) if mv else '',
        '; '.join(f'{r.strip()} {a}/{b}' for r, a, b in roles), pct(tag)]))
(E/'MANIFEST.tsv').write_text('\n'.join(rows)+'\n')
print('\n'.join(rows[:3]))
