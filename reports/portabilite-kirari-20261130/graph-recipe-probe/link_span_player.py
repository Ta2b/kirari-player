#!/usr/bin/env python3
"""Relie le SPAN intégral à une copie du backend Vulkan de lecture."""

import argparse
import json
from pathlib import Path
import struct
import subprocess

from build_span_replay_mlir import ROOT, sha
from span_vertical_recipe import require


HERE = Path(__file__).resolve().parent
UPGRADE = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
REPLAY = HERE / 'rife-replay/build-private/overlay/src/gpu/vulkan/backend/net_engine.cpp'
CATALOG = HERE.parent / 'port-chaine-nvidia/span/span-convolutions.json'


def array(name, path):
    words = [f'0x{value:08x}U' for value, in struct.iter_unpack('<I', path.read_bytes())]
    lines = ['  ' + ', '.join(words[i:i + 8]) for i in range(0, len(words), 8)]
    return f'inline constexpr std::array<std::uint32_t, {len(words)}> {name}{{\n' + ',\n'.join(lines) + '\n};\n'


def assets(folder, body, program, model, output):
    fixture = json.loads((folder / 'fixture.json').read_text())
    require(program['fixture_sha256'] == sha(folder / 'fixture.json') and
            fixture['model_sha256'] == program['model_sha256'] == model['sha256'], 'Preuve source SPAN modifiée')
    tensors = {f'{prefix}_{row["role"]}_{row["block"]}': row[key]['name'] for row in model['convolutions']
               for prefix, key in [('W', 'weights'), ('B', 'bias')]}
    require(len(tensors) == 70 and set(tensors) <= set(program['blobs']), 'Constantes SPAN incomplètes')
    matrices = [('kBodyWords', body), ('kWidenWords', output.parent / 'span_io_widen.spv'),
                ('kRoundWords', output.parent / 'span_io_round.spv')]
    text = ['namespace kirari::gpu::vk::net::private_span_replay {',
            'struct Asset { std::string_view file, onnx_tensor; std::size_t bytes; };',
            'struct Range { std::uint64_t offset, bytes; };',
            'struct DispatchRow { std::string_view shader; std::array<std::uint32_t, 3> groups;',
            '  std::array<Binding, 8> bindings; std::array<std::uint32_t, 2> push;',
            '  std::size_t binding_count, push_words; };',
            'inline constexpr std::string_view kFixture = ' + json.dumps(str(folder)) + ';',
            f'inline constexpr auto kArenaBytes = std::uint64_t{{{program["arena_bytes"]}}};',
            'inline constexpr std::string_view kBody = ' + json.dumps(program['dispatches'][1]['pipeline']) + ';',
            f'inline constexpr std::array<Range, {len(program["scratch"])}> kRanges{{{{']
    indices = {'external-in': ('Tensor', 0), 'external-out': ('Tensor', 1)}
    for index, (name, row) in enumerate(program['scratch'].items(), 1):
        require(row['offset'] % 256 == 0 and row['offset'] + row['bytes'] <= program['arena_bytes'], 'Plage SPAN')
        text.append(f'  {{{row["offset"]}, {row["bytes"]}}},')
        indices[name] = ('Scratch', index)
    text.extend(('}};', f'inline constexpr std::array<Asset, {len(program["blobs"])}> kAssets{{{{'))
    for index, (name, row) in enumerate(program['blobs'].items()):
        require(sha(folder / row['file']) == row['sha256'], f'Blob {name} différent')
        text.append(f'  {{{json.dumps(row["file"])}, {json.dumps(tensors.get(name, ""))}, {row["bytes"]}}},')
        indices[name] = ('Blob', index)
    text.extend(('}};', f'inline constexpr std::array<DispatchRow, {len(program["dispatches"])}> kPlan{{{{'))
    for row in program['dispatches']:
        bindings = ', '.join(f'Binding{{BindingKind::{kind}, {index}}}' for kind, index in
                             (indices[binding] for binding in row['bindings']))
        groups = ', '.join(map(str, row['groups']))
        push = ', '.join(map(str, row['push']))
        text.append(f'  {{{json.dumps(row["pipeline"])}, {{{groups}}}, {{{bindings}}}, {{{push}}}, '
                    f'{len(row["bindings"])}, {len(row["push"])}}},')
    text.append('}};')
    text.extend(array(name, path) for name, path in matrices)
    text.append('}  // namespace kirari::gpu::vk::net::private_span_replay')
    output.write_text('\n'.join(text) + '\n')


def substitute(source, old, new):
    require(source.count(old) == 1, f'Ancre NetEngine inconnue : {old}')
    return source.replace(old, new, 1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fixture', type=Path)
    cli.add_argument('program', type=Path)
    cli.add_argument('body', type=Path)
    cli.add_argument('rife_stage', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir()
    program = json.loads(args.program.read_text())
    capture = (args.rife_stage / 'generation.json').is_file()
    backend_receipt = args.rife_stage / ('generation.json' if capture else 'receipt.json')
    backend = json.loads(backend_receipt.read_text())
    commands = backend['build']['commands'] if capture else backend['commands']
    compile = commands['compile' if capture else 'net_engine.cpp'].copy()
    engine_source = REPLAY if capture else Path(compile[compile.index('-c') + 1])
    model, = (m for m in json.loads(CATALOG.read_text())['models'].values() if m['sha256'] == program['model_sha256'])
    for name in ('widen', 'round'):
        source = args.program.parent / f'span_io_{name}.spv'
        require(sha(source) == program[f'{name}_sha256'], f'Pont {name} différent')
        (out / source.name).write_bytes(source.read_bytes())
    assets(args.fixture.resolve(), args.body, program, model, out / 'span_player_assets.inc')
    source = engine_source.read_text()
    tag = '#include "gpu/vulkan/backend/net_engine.h"\n'
    source = substitute(source, tag, tag + '#include "span_player_replay.h"\n#include <iostream>\n')
    tag = '  if (program.dispatches.empty()) return mismatch("programme sans dispatch");\n'
    source = substitute(source, tag, tag + '''  auto injected = private_span_replay::inject(graph, program);
  if (!injected) return mismatch(injected.error());
  if (*injected) std::clog << "SPAN rejeu intégral actif : 179 dispatchs\\n";
''')
    source = substitute(source, '  if (plan_.arena_bytes > 0) {',
                        '  if (plan_.arena_bytes > 0 && program_.scratch_bytes != private_span_replay::kArenaBytes) {')
    tag = '    const std::span<const std::uint32_t> words = spirv::words(d.shader);'
    source = substitute(source, tag, '''    auto words = private_span_replay::words(d.shader);
    if (words.empty()) words = spirv::words(d.shader);''')
    tag = '      return scratch_->view();'
    source = substitute(source, tag, '''      if (program_.scratch_bytes == private_span_replay::kArenaBytes && binding.index != 0) {
        const auto index = binding.index - 1;
        if (index >= private_span_replay::kRanges.size()) return mismatch("plage SPAN absente");
        const auto range = private_span_replay::kRanges[index];
        return scratch_->view(range.offset, range.bytes);
      }
      return scratch_->view();''')
    overlay = out / 'net_engine.cpp'
    overlay.write_text(source)
    compile[1:1] = ['-I' + str(out), '-I' + str(HERE), '-I' + str(engine_source.parent)]
    compile[compile.index('-c') + 1] = str(overlay)
    obj = out / 'net_engine.cpp.o'
    compile[compile.index('-o') + 1] = str(obj)
    link = commands['link'].copy()
    module = out / 'kirari_backend_vulkan.so'
    link[link.index('-o') + 1] = str(module)
    archive = next(i for i, flag in enumerate(link) if flag.endswith('/libkirari_vk_backend.a'))
    link.insert(archive, str(obj))
    build = UPGRADE / 'build'
    for command, name in [(compile, 'compile'), (link, 'link')]:
        with (out / f'{name}.log').open('w') as log:
            subprocess.run(command, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    require(args.body.read_bytes() in module.read_bytes(), 'SPIR-V du corps non lié')
    (out / 'receipt.json').write_text(json.dumps({
        'module': str(module), 'module_sha256': sha(module), 'span_dispatches': len(program['dispatches']),
        'body_sha256': sha(args.body), 'rife_generation_sha256': sha(backend_receipt),
        'program_sha256': sha(args.program), 'compile': compile, 'link': link,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
