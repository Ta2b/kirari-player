"""Chronomètre le premier bloc réel de SPAN Performance et la porte K48/N48 en région XLA."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couche_span import cuda_environment, digest, quality, records
from origine import audit_cuda_cubins
from plans_cudnn import convolution_plans
from serie import essai_exclusif
from span_layer.porte_region import Gate, PERFORMANCE, SSA, annotated, require
from warp_final_rife import one

RGB = 'tensor<1x3x1080x1920xf16>'
CHANNELS = [1, 540, 960, 48]
FEATURES = PERFORMANCE.types()[0]


def closure(definitions, outputs, argument):
    live = set()
    todo = list(outputs)
    while todo:
        key = todo.pop()
        if key == argument or key in live:
            continue
        row = definitions[key]
        live.add(key)
        todo.extend(re.findall(SSA, row.partition(' = ')[2]))
    return [row for key, row in definitions.items() if key in live]


def fragment(name, rows, argument, input_type, result, locations):
    def rename(match):
        return '%arg0' if match[0] == argument else match[0]

    body = [re.sub(SSA, rename, line) for line in rows]
    return '\n'.join([f'module @{name} {{', f'  func.func @main(%arg0: {input_type}) -> {FEATURES} {{',
                      *body, f'    return {result} : {FEATURES}', '  }', '}', *locations, ''])


def programs(source):
    text = re.sub(r'%(\d+)', r'%v\1', source.read_text())
    lines = text.splitlines()
    require('module @kirari_span' in text and RGB in text and len(re.findall(' = stablehlo.tanh ', text)) == 5,
            'tracé officiel Performance b5f48 1080p requis')
    locations = [l for l in lines if l.startswith('#loc')]
    labels = dict(line.split(' = ', 1) for line in locations)
    first = next(i for i, l in enumerate(lines) if ' = stablehlo.tanh ' in l)
    start = one((i for i in range(first - 5, first) if ' = stablehlo.convolution(' in lines[i]), 'att_conv du bloc 1')
    gate = Gate.parse(lines[start:start + 6], labels, 1, PERFORMANCE)
    definitions = {m[1]: l for l in lines[:start] if (m := re.match(r'^    (' + SSA + r') = ', l))}
    stem = closure(definitions, [gate.skip], '%arg0')
    prefix = closure(definitions, [gate.residual, gate.weight, gate.bias], gate.skip)
    require(sum('stablehlo.convolution(' in x for x in stem) == 1, 'stem à une convolution attendu')
    require(sum('stablehlo.convolution(' in x for x in prefix) == 3 and
            sum('stablehlo.maximum' in x for x in prefix) == 2, 'corps SPAN à trois filtres et deux ReLU attendu')
    result = {'stem': fragment('stem_performance', stem, '%arg0', RGB, gate.skip, locations)}
    for mode in ('stock', 'dense', 'fusion'):
        tail = lines[start:start + 6] if mode == 'stock' else gate.emit(1, mode, PERFORMANCE)
        result[mode] = fragment('bloc_performance_' + mode, prefix + tail, gate.skip, FEATURES, gate.output.name, locations)
    return result


def cache(source):
    value = 14695981039346656037
    for byte in source.read_bytes():
        value = (value ^ byte) * 1099511628211 & 0xffffffffffffffff
    return source.with_name(f'{source.name}.{value:016x}.0.pjrt')


def run(cmd, log, env):
    with log.open('w') as stream:
        status = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if status.returncode:
        raise RuntimeError(f'{log} : échec {status.returncode}\n' + '\n'.join(log.read_text().splitlines()[-12:]))


def prepare(args, env):
    from jaxlib import _jax

    out = args.sortie
    for name, text in programs(args.source).items():
        source = out / (name + '.mlir')
        source.write_text(text)
        program_format, program = 'mlir', source
        if name == 'fusion':
            proto = _jax.mlir.mlir_module_to_xla_computation(text, False, False).as_serialized_hlo_module_proto()
            program = out / 'fusion.hlo.pb'
            program.write_bytes(annotated(proto, [PERFORMANCE.name(1)]))
            program_format = 'hlo'
        run([args.compiler, args.plugin, program_format, program, cache(source)], out / ('compiler-' + name + '.log'), env)


def measure(args, env, names, source, input_shape, runs, warmup, directory):
    for name in set(names):
        module = args.sortie / (name + '.mlir')
        for actual in [module, cache(module)]:
            (directory / actual.name).symlink_to(actual)
    (directory / 'entree.f16').symlink_to(source)
    case = {'variants': names, 'inputs': [{'file': 'entree.f16', 'shape': input_shape}],
            'output': CHANNELS, 'reuse_executables': True}
    (directory / 'case.json').write_text(json.dumps(case))
    log = args.sortie / ('mesure-' + names[0] + '.tsv')
    run([args.banc, 'measure-fragment', args.plugin, directory, str(runs), str(warmup)], log, env)
    return log


def qualify(args):
    env = cuda_environment(args.plugin)
    if any(c in str(args.graine) for c in '"\\\n\r'):
        raise ValueError('chemin de graine incompatible avec XLA_FLAGS')
    env['XLA_FLAGS'] += f' --xla_gpu_load_autotune_results_from="{args.graine}"'
    args.sortie.mkdir(parents=True, exist_ok=False)
    variants = ['stock', 'dense', 'fusion']
    with essai_exclusif():
        prepare(args, env)
        with tempfile.TemporaryDirectory(dir=args.sortie) as temp:
            path = Path(temp)
            # L'activation est l'image de lecture réelle passée dans le stem du même modèle.
            measure(args, env, ['stem', 'stem'], args.image, [1, 3, 1080, 1920], 2, 1, path)
            stem = path / 'stem.fp16'
            report = {'source': str(args.source), 'sha256_mlir_source': digest(args.source),
                      'sha256_image': digest(args.image), 'sha256_stem': digest(stem),
                      'sha256_graine': digest(args.graine), 'sha256_greffon': digest(args.plugin),
                      'comparaisons': []}
            for reference in ('stock', 'dense'):
                pair = [reference, 'fusion']
                with tempfile.TemporaryDirectory(dir=path) as block:
                    log = measure(args, env, pair, stem, CHANNELS, args.passes, 15, Path(block))
                    entry = {'référence': reference, 'memory_bytes': {}, 'rounds': []}
                    records(args, log.read_text(), entry, pair)
                    entry['écart_des_sorties_FP16'] = quality(Path(block), source=reference, candidate='fusion', channels=48)
                    report['comparaisons'].append(entry)
    compiled = {v: cache(args.sortie / (v + '.mlir')) for v in variants}
    plans = {name: Counter(convolution_plans(exe).values()) for name, exe in compiled.items()}
    common = plans['stock'] & plans['dense'] & plans['fusion']
    report['plans_cudnn'] = {**{k: v.total() for k, v in plans.items()}, 'communs_identiques': common.total()}
    with essai_exclusif():
        report['sass'] = {name: audit_cuda_cubins(exe, args.cuobjdump) for name, exe in compiled.items()}
    (args.sortie / 'rapport.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: report[k] for k in ('comparaisons', 'plans_cudnn')}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'image', 'banc', 'plugin', 'compiler', 'graine', 'sortie'):
        parser.add_argument('--' + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument('--cuobjdump', default='cuobjdump')
    parser.add_argument('--passes', type=int, default=80)
    args = parser.parse_args()
    require(args.image.stat().st_size == 3 * 1080 * 1920 * 2 and args.passes >= 2, 'capture RGB FP16 et durée requises')
    qualify(args)


if __name__ == '__main__':
    main()
