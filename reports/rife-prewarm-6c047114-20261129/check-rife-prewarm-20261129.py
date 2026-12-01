"""Gate for real, freshly produced RIFE encoder plans on qualified target."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument('--encode', type=Path, required=True)
p.add_argument('--body', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
rows = []
for name, path, expected in [('encode640', a.encode, 104444), ('body1080', a.body, 79052)]:
    # Leave some serialization-version headroom while still rejecting the reproduced pathological plans.
    size = path.stat().st_size
    inspector = Path(str(path) + '.layers.json')
    assert inspector.is_file()
    rows.append({'recipe': name, 'bytes': size, 'warm_reference_bytes': expected,
                 'accepted': 0 < size <= 2 * expected,
                 'inspector_sha256': hashlib.sha256(inspector.read_bytes()).hexdigest()})
a.out.write_text(json.dumps(rows, indent=2) + '\n')
for row in rows:
    print(row['recipe'], row['bytes'], 'PASS' if row['accepted'] else 'FAIL')
sys.exit(0 if all(row['accepted'] for row in rows) else 1)
