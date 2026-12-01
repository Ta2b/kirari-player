"""Sélection exploratoire causale, sur les sorties de rejeu (aucune mutation lecteur)."""
from pathlib import Path
import numpy as np

q = Path('/tmp/nia-decor/qualification-etendue')
c = Path('/tmp/nia-decor/deux-locaux/corpus')
clips = [('nia', Path('/tmp/nia-decor/masque-fin/baseline'), Path('/tmp/nia-decor/deux-locaux/nia7-local-gap'))]
for p in sorted(c.iterdir()):
    base = q/'apres-overlap'/p.name
    if not (base/'ref.tsv').exists():
        base = q/p.name
    clips.append((p.name, base, p))

print('clip\tpaires\tdeux_valides\tmode_local\tcoupe_fondu_mode_local\ttuiles_temoins\ttuiles_deux_locaux')
for name, base, new in clips:
    b = np.genfromtxt(base/'ref.tsv', names=True, delimiter='\t')
    r = np.genfromtxt(new/'ref.tsv', names=True, delimiter='\t')
    valid = (r['second'] > 0) & (r['first'] > 0)
    active = False
    chosen = []
    for i in range(len(r)):
        if not valid[i] or r['cut'][i] or r['fade'][i]:
            active = False
        elif b['primary_skip'][i] != 0:
            active = True
        chosen.append(active)
    chosen = np.array(chosen)
    print(name, len(r), int(valid.sum()), int(chosen.sum()),
          np.sum(chosen & ((r['cut'] > 0) | (r['fade'] > 0))),
          int(np.sum((b['primary_after'] + b['secondary_tiles'])[valid])),
          int(np.sum((r['first'] + r['second'])[valid])), sep='\t')
