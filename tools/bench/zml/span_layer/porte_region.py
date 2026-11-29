"""Prépare un témoin StableHLO et une sonde HLO des portes de SPAN Balanced ou Performance.

La sonde conserve le tracé Zig et ses poids. Elle décrit le corps entier de la porte
et autorise XLA à choisir ses tuiles. Destiné au banc du greffon CUDA sur Ada.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pjrt_hlo import fields, varint
from plans_cudnn import write_field

@dataclass(frozen=True)
class Geometry:
    family: str
    channels: int
    blocks: int

    def types(self):
        c = self.channels
        return (f'tensor<1x540x960x{c}xf16>', f'tensor<518400x{c}xf16>',
                f'tensor<{c}x1x1x{c}xf16>', f'tensor<{c}x{c}xf16>', f'tensor<{c}xf16>')

    def name(self, index):
        return f'Kirari_SPAN_{self.family}_porte_{index}'


BALANCED = Geometry('Balanced', 64, 8)
PERFORMANCE = Geometry('Performance', 48, 5)
SSA = r'%\w+'
INSTRUCTION = re.compile(rf'    ({SSA}) = stablehlo\.(\w+)(.*?) loc\((#loc\d+)\)')
CONV = (' dim_numbers = [b, 0, 1, f]x[o, 0, 1, i]->[b, 0, 1, f], window = '
        '{stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], '
        'reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, '
        'precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Op:
    name: str
    opcode: str
    signature: str
    loc: str

    @classmethod
    def parse(cls, line):
        match = INSTRUCTION.fullmatch(line)
        require(match, 'instruction MLIR de la porte illisible')
        return cls(*match.groups())

    def operands(self):
        return re.findall(SSA, self.signature.partition(' : ')[0])


@dataclass(frozen=True)
class Gate:
    residual: str
    weight: str
    bias: str
    skip: str
    output: Op

    @classmethod
    def parse(cls, rows, locations, index, geometry=BALANCED):
        image, _, filter_type, _, bias_type = geometry.types()
        conv, broad, logits, fourth, fifth, output = [Op.parse(row) for row in rows]
        # Le frontal a émis la somme avant ou après tanh selon la version. Vérifier les arêtes.
        side, tanh = (fourth, fifth) if fourth.opcode == 'add' else (fifth, fourth)
        tag = f'bloc {index}'
        require(locations[output.loc].startswith(f'loc("block_{index}"('), f'{tag} : provenance du produit')
        call = re.fullmatch(r'loc\(callsite\((#loc\d+) at (#loc\d+)\)\)', locations[conv.loc])
        require(call and locations[call[1]].startswith('loc("att_conv"(') and call[2] == output.loc,
                f'{tag} : provenance att_conv')
        match = re.fullmatch(rf'\(({SSA}), ({SSA})\)' + re.escape(CONV + f' : ({image}, {filter_type}) -> {image}'),
                             conv.signature)
        require(conv.opcode == 'convolution' and match, f'{tag} : géométrie de convolution incompatible')
        residual, weight = match.groups()
        bias = re.fullmatch(rf' ({SSA}), dims = \[3\] : ' + re.escape(f'({bias_type}) -> {image}'), broad.signature)
        require(broad.opcode == 'broadcast_in_dim' and bias, f'{tag} : biais incompatible')
        require(logits.opcode == 'add' and logits.operands() == [conv.name, broad.name], f'{tag} : somme du biais')
        require(tanh.opcode == 'tanh' and tanh.operands() == [logits.name], f'{tag} : attention')
        terms = side.operands()
        require(side.opcode == 'add' and len(terms) == 2 and terms[1] == residual and terms[0] != residual,
                f'{tag} : résidu incompatible')
        require(output.opcode == 'multiply' and output.operands() == [side.name, tanh.name], f'{tag} : produit')
        require(all(op.signature.endswith(' : ' + image) for op in (logits, side, tanh, output)), f'{tag} : type')
        return cls(residual, weight, bias[1], terms[0], output)

    def emit(self, index, mode, geometry=BALANCED):
        image, flat, filter_type, matrix, bias_type = geometry.types()
        prefix = f'%porte{index}_'
        location = f'loc("{geometry.name(index)}")'
        prefix_ops = [
            f'{prefix}r = stablehlo.reshape {self.residual} : ({image}) -> {flat}',
            f'{prefix}w = stablehlo.reshape {self.weight} : ({filter_type}) -> {matrix}',
            f'{prefix}x = stablehlo.reshape {self.skip} : ({image}) -> {flat}',
        ]
        args = [prefix + 'r', prefix + 'w', self.bias, prefix + 'x']
        types = [flat, matrix, bias_type, flat]
        params = args if mode == 'dense' else [prefix + s for s in ('r_in', 'w_in', 'b_in', 'x_in')]
        residual, weight, bias, skip = params
        body = [
            f'{prefix}dot = stablehlo.dot_general {residual}, {weight}, contracting_dims = [1] x [1], '
            f'precision = [DEFAULT, DEFAULT] : ({flat}, {matrix}) -> {flat}',
            f'{prefix}bias = stablehlo.broadcast_in_dim {bias}, dims = [1] : ({bias_type}) -> {flat}',
            f'{prefix}logits = stablehlo.add {prefix}dot, {prefix}bias : {flat}',
            f'{prefix}tanh = stablehlo.tanh {prefix}logits : {flat}',
            f'{prefix}sum = stablehlo.add {skip}, {residual} : {flat}',
            f'{prefix}rgb = stablehlo.multiply {prefix}sum, {prefix}tanh : {flat}',
        ]
        if mode == 'dense':
            result = prefix_ops + [op + ' ' + location for op in body]
            out = prefix + 'rgb'
        else:
            out = prefix + 'result'
            sig = ', '.join(f'{v}: {t}' for v, t in zip(params, types, strict=True))
            result = [*prefix_ops, f'{out} = "mhlo.fusion"({", ".join(args)}) ({{', f'^bb0({sig}):',
                      *['  ' + op for op in body], f'  "mhlo.return"({prefix}rgb) : ({flat}) -> ()',
                      f'}}) {{fusion_kind = #mhlo<fusion_kind kCustom>}} : ({", ".join(types)}) -> {flat} {location}']
        result.append(f'{self.output.name} = stablehlo.reshape {out} : ({flat}) -> {image} loc({self.output.loc})')
        return ['    ' + line for line in result]


def regions(text, mode, geometry=BALANCED):
    require('module @kirari_span' in text and 'func.func @main' in text, 'tracé du frontal SPAN Zig requis')
    require('tensor<1x3x1080x1920xf16>' in text and 'tensor<1x3x2160x3840xf16>' in text,
            'géométrie de lecture incompatible')
    require('custom_call' not in text and 'mhlo.fusion' not in text, 'module de départ déjà spécialisé')
    # Les numéros SSA anonymes doivent se succéder. Les noms explicites restent stables aux remplacements.
    text = re.sub(r'%(\d+)', r'%v\1', text)
    lines = text.splitlines()
    locations = dict(re.findall(r'^(#loc\d+) = (loc\(.*\))$', text, re.MULTILINE))
    indices = [i for i, line in enumerate(lines) if ' = stablehlo.tanh ' in line]
    require(len(indices) == geometry.blocks, f'{geometry.blocks} portes {geometry.family} requises')
    replacements = []
    internal = set()
    for block, index in enumerate(indices, 1):
        starts = [i for i in range(index - 5, index) if ' = stablehlo.convolution(' in lines[i]]
        require(len(starts) == 1, f'bloc {block} : projection introuvable')
        start = starts[0]
        boundary = lines[start:start + 6]
        gate = Gate.parse(boundary, locations, block, geometry)
        internal.update(Op.parse(line).name for line in boundary[:-1])
        replacements.append((start, gate.emit(block, mode, geometry)))
    for start, replacement in reversed(replacements):
        lines[start:start + 6] = replacement
    result = '\n'.join(lines) + '\n'
    require(not internal.intersection(re.findall(SSA, result)), 'valeur intermédiaire consommée hors de la porte')
    return result


def map_messages(data, field, rewrite):
    """Conserver les champs inconnus et les octets exacts de tous les littéraux."""
    result = bytearray()
    pos = 0
    while pos < len(data):
        start = pos
        tag, pos = varint(data, pos)
        wire = tag & 7
        if wire == 0:
            _, pos = varint(data, pos)
        elif wire in (1, 5):
            pos += 8 if wire == 1 else 4
        elif wire == 2:
            size, pos = varint(data, pos)
            payload = bytes(data[pos:pos + size])
            pos += size
            if tag >> 3 == field:
                new = rewrite(payload)
                if new != payload:
                    result.extend(write_field(field, new))
                    continue
        else:
            raise ValueError(f'type protobuf inconnu {wire}')
        result.extend(data[start:pos])
    return bytes(result)


def annotated(module, expected=None):
    if expected is None:
        expected = [BALANCED.name(n) for n in range(1, 9)]
    marked = []

    def instruction(raw):
        ins = dict(fields(raw))
        require(ins[2] != b'custom-call', 'appel personnalisé inattendu dans le programme')
        if ins[2] != b'fusion':
            return raw
        name = bytes(ins[1]).decode()
        anchor, _, number = name.rpartition('.')
        require(number.isdecimal() and anchor in expected and ins[11] == b'kCustom' and 43 not in ins, f'provenance ou mode HLO de la fusion {name}')
        marked.append(anchor)
        return raw + write_field(43, b'{"fusion_backend_config":{"kind":"__triton_gemm"}}')

    output = map_messages(module, 3, lambda comp: map_messages(comp, 2, instruction))
    require(sorted(marked) == sorted(expected), 'provenance des régions incomplète ou dupliquée')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['dense', 'fusion'])
    parser.add_argument('sdk_mlir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--famille', choices=['Balanced', 'Performance'], default='Balanced')
    parser.add_argument('--region-mlir', type=Path, help='archiver aussi la représentation intermédiaire du frontal')
    args = parser.parse_args()
    geometry = BALANCED if args.famille == 'Balanced' else PERFORMANCE
    text = regions(args.sdk_mlir.read_text(), args.mode, geometry)
    if args.mode == 'dense':
        output = text.encode()
    else:
        from jaxlib import _jax
        computation = _jax.mlir.mlir_module_to_xla_computation(text, False, False)
        output = annotated(computation.as_serialized_hlo_module_proto(), [geometry.name(i + 1) for i in range(geometry.blocks)])
    if args.region_mlir:
        args.region_mlir.write_text(text)
    args.output.write_bytes(output)


if __name__ == '__main__':
    main()
