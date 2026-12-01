"""Guard independently indexed TensorRT debug callback dumps."""
import hashlib
import json
import math
import string
from pathlib import Path


def verify_callbacks(directory, rows, taps, expected_count=3):
    def require(ok, reason):
        if not ok:
            raise RuntimeError(reason)

    def raw_hash(name, size):
        p = directory / name
        require(Path(name).name == name and p.is_file() and not p.is_symlink()
                and p.stat().st_size == size, f'fichier raw invalide: {name}')
        with p.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    require(len(rows) == len(taps) * expected_count, 'nombre de callbacks inattendu')
    result = {name: {'callbacks': []} for name in taps}
    for index, row in enumerate(rows):
        name = row['name']
        require(name in taps, f'tap inattendu: {name}')
        assigned, shape = taps[name]
        size = math.prod(shape) * 2
        require(tuple(row['shape']) == shape and row['type'] == 'HALF', f'format inattendu: {name}')
        files = row.get('files', {})
        raw = files.get('raw', '')
        filename = f'{index:04d}_{name}.raw'
        allowed = string.ascii_letters + string.digits + '._-,'
        expected = ''.join(c if c in allowed else '_' for c in filename)
        require(len(filename)<=150 and files.get('assigned') == assigned and raw == expected,
                f'index de callback manquant/incorrect: {name}')
        result[name]['callbacks'].append({'file': raw, 'bytes': size, 'sha256': raw_hash(raw, size)})
    for name, record in result.items():
        assigned, shape = taps[name]
        rows = record['callbacks']
        require(len(rows) == expected_count, f'nombre de callbacks inattendu: {name}')
        hashes = {row['sha256'] for row in rows}
        require(len(hashes) == 1, f'callbacks divergents: {name}')
        digest = hashes.pop()
        require(raw_hash(assigned, math.prod(shape) * 2) == digest, f'raw final assigné divergent: {name}')
        record['shared_sha256'] = digest
    return result


def verify_case_receipt(directory, case, taps, receipt, expected_plan_sha):
    if receipt.get('status') != 'completed' or receipt.get('plan_sha256') != expected_plan_sha:
        raise RuntimeError('reçu global incomplet ou plan différent')
    entry = receipt.get('cases', {}).get(case, {})
    if not entry.get('bindings_bit_identical'):
        raise RuntimeError('bindings du cas absents du reçu global')
    rows = json.loads((directory/'tensor_summary.json').read_text())['tensors']
    actual = verify_callbacks(directory, rows, taps)
    local = json.loads((directory/'callback-receipt.json').read_text())
    if actual != local or actual != entry.get('callbacks'):
        raise RuntimeError('reçu de callbacks différent des fichiers')
    return actual
