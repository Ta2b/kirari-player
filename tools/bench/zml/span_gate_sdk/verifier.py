"""Contrôle sous verrou l'export des régions des portes SPAN avec le dialecte enregistré de XLA."""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pjrt_hlo import fields, varint
from serie import essai_exclusif
from span_layer.porte_region import BALANCED, PERFORMANCE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ids(raw):
    if isinstance(raw, int):
        return [raw]
    offset = 0
    values = []
    while offset < len(raw):
        number, offset = varint(raw, offset)
        values.append(number)
    return values


def check_body(computation, name, channels):
    shapes = ([518400, channels], [channels, channels], [channels], [518400, channels])
    arguments = ('résidu', 'poids', 'biais', 'skip')
    expression = {}
    for tag, row in fields(computation):
        if tag != 2:
            continue
        data = dict(fields(row))
        opcode = bytes(data[2]).decode()
        shape = dict(fields(data[3]))
        param = data.get(9, 0)
        expected = shapes[param] if opcode == 'parameter' else shapes[0]
        require(shape[2] == 10 and ids(shape[3]) == expected, f'{name} : forme ou type de {opcode}')
        if opcode == 'dot':
            dims = {field: ids(v) for field, v in fields(data[30])}
            require(dims == {1: [1], 2: [1]}, f'{name} : axes contractés')
            require(ids(dict(fields(data[51]))[1]) == [0, 0], f'{name} : précision du produit')
        elif opcode == 'broadcast':
            require(ids(data[14]) == [1], f'{name} : axe du biais')
        operands = tuple(expression[i] for i in ids(data.get(36, b'')))
        expression[data.get(35, 0)] = arguments[param] if opcode == 'parameter' else (opcode, *operands)
    logits = ('add', ('dot', 'résidu', 'poids'), ('broadcast', 'biais'))
    result = ('multiply', ('add', 'skip', 'résidu'), ('tanh', logits))
    require(len(expression) == 10 and expression[dict(fields(computation))[6]] == result,
            f'{name} : corps de la porte différent')


def inspect(path, mode, geometry=BALANCED):
    from jaxlib import _jax

    # L'importeur XLA a le dialecte MHLO enregistré et vérifie aussi le corps.
    module = _jax.mlir.mlir_module_to_xla_computation(path.read_text(), False, False)
    raw = module.as_serialized_hlo_module_proto()
    root = dict(fields(raw))
    computations = {dict(fields(c)).get(5, 0): c for key, c in fields(raw) if key == 3}
    names = []
    main = bytes(root[1]).decode()
    expected = f'kirari_span_{geometry.family.lower()}_gate{geometry.blocks}' + ('_portable' if mode == 'portable' else '')
    require(main == expected, f'nom du module obtenu : {main}')
    for computation in computations.values():
        for key, ins in fields(computation):
            if key != 2:
                continue
            data = dict(fields(ins))
            opcode = bytes(data[2]).decode()
            require(opcode != 'custom-call', 'appel personnalisé inattendu dans le réseau')
            if opcode != 'fusion':
                continue
            name = bytes(data[1]).decode()
            match = re.fullmatch(rf'(Kirari_SPAN_{geometry.family}_porte_[1-{geometry.blocks}])\.\d+', name)
            require(match and mode == 'region' and data[11] == b'kCustom' and 43 not in data, f'fusion inattendue : {name}')
            operands = ids(data[36])
            callees = ids(data[38])
            require(len(operands) == 4 and len(callees) == 1, f'arité incorrecte : {name}')
            check_body(computations[callees[0]], name, geometry.channels)
            names.append(match[1])
    expected_names = [geometry.name(k) for k in range(1, geometry.blocks + 1)] if mode == 'region' else []
    require(sorted(names) == expected_names,
            f'provenance des huit portes : {names}')
    return {'module': main, 'portes': sorted(names), 'custom_calls': 0, 'octets_proto': len(raw)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('regions', type=Path)
    parser.add_argument('portable', type=Path)
    parser.add_argument('--famille', choices=['Balanced', 'Performance'], default='Balanced')
    args = parser.parse_args()
    geometry = BALANCED if args.famille == 'Balanced' else PERFORMANCE
    with essai_exclusif():
        regions = inspect(args.regions, 'region', geometry)
        portable = inspect(args.portable, 'portable', geometry)
    print(json.dumps({'regions': regions, 'temoin': portable}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
