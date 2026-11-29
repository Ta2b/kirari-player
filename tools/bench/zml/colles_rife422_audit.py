#!/usr/bin/env python3
"""Compare les instructions machine des trois colles dans les deux programmes produits par colles_rife422.py."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from pjrt_hlo import cuda_cubins, executable_fields, fields
from warp_final_rife import one, sizes

STAGES = {(1, 28, 272, 480): 'D4', (1, 28, 544, 960): 'D2', (1, 28, 1088, 1920): 'D1'}


def text_section(cubin, name):
    """ELF64 little endian. Seulement les instructions du symbole, sans ses métadonnées ni les autres noyaux."""
    if len(cubin) < 64 or bytes(cubin[:6]) != b'\x7fELF\x02\x01':
        raise ValueError('ELF64 little endian requis')
    start = struct.unpack_from('<Q', cubin, 40)[0]
    step, count, string_index = struct.unpack_from('<HHH', cubin, 58)
    if step < 64 or start + step * count > len(cubin) or string_index >= count:
        raise ValueError('table de sections invalide')
    sections = [struct.unpack_from('<IIQQQQIIQQ', cubin, start + step*i) for i in range(count)]
    strings = sections[string_index]
    names = bytes(cubin[strings[4]:strings[4]+strings[5]])
    target = b'.text.' + name.encode()
    for section in sections:
        if names[section[0]:].split(b'\0', 1)[0] == target:
            offset, length = section[4:6]
            if not length or offset + length > len(cubin):
                raise ValueError(f'noyau vide ou tronqué : {name}')
            return cubin[offset:offset+length]
    raise ValueError(f'section de code absente : {name}')


def arguments(thunk):
    values = []
    for key, raw in fields(thunk):
        if key == 1:
            arg = dict(fields(raw))
            region = dict(fields(arg[1]))
            values.append({'shape': sizes(arg[2]), 'length': region.get(2, 0), 'allocation': region.get(3, 0),
                           'offset': region.get(1, 0)})
    return values


def program(path):
    names = {}
    neighborhoods = {}
    for key, raw in executable_fields(path):
        if key != 13:
            continue
        thunk = dict(fields(raw))
        if 36 not in thunk:
            continue
        annotation = bytes(dict(fields(thunk[1]))[1]).decode()
        args = arguments(thunk[36])
        if not args:
            continue
        out = args[-1]
        stage = STAGES.get(tuple(sorted(out['shape'])))
        if stage:
            if stage in names.values():
                raise ValueError(f'plusieurs colles produisent la sortie de {stage}')
            names[annotation] = stage
        if 'gather' in annotation and len(out['shape']) == 5 and out['shape'][0] in (1044480, 4177920):
            neighborhoods[annotation] = out
    code = {}
    for name, symbol, cubin in cuda_cubins(path):
        if name in names:
            text = text_section(cubin, symbol)
            code[names[name]] = {'kernel': name, 'text_bytes': len(text), 'text_sha256': hashlib.sha256(text).hexdigest()}
    if set(code) != {'D4', 'D2', 'D1'}:
        raise ValueError('les trois noyaux du 4.22 lite 1088p sont requis')
    return {'kernels': code, 'separate_neighborhoods': neighborhoods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dossier', type=Path)
    folder = parser.parse_args().dossier
    result = {name: program(one(folder.glob(name + '.mlir.*.pjrt'), name)) for name in ('direct', 'pixels')}
    result['equal_machine_code'] = {stage: result['direct']['kernels'][stage]['text_sha256']
                                    == result['pixels']['kernels'][stage]['text_sha256'] for stage in STAGES.values()}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
