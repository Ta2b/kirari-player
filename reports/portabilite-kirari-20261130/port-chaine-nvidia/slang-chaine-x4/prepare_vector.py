#!/usr/bin/env python3
"""Construit un seul changement de staging SPAN depuis le bras Slang v5 attesté."""

import argparse
import json
import re
import shlex
from collections import Counter
from pathlib import Path

import prepare as prep

HERE = Path(__file__).resolve().parent
V5_SOURCE = '884a1bfdc2f79781f06910f442e05441480d085b4452a03ef0e534deda5e926b'
V5_MODULE = 'a6c9b8977d16aedb42b58eba269dde69c22bfe756ceae33ea47a7a0f43c5ce2e'
MATRICES = {'projection': ('matrix_16',), 'halo': ('matrix_12', 'matrix_13')}


def load(path):
    return json.loads(path.read_text())


def shader_source(out):
    original = HERE / 'matrix.slang'
    prep.player.need(prep.sha(original) == V5_SOURCE, 'source matricielle v5 différente')
    replace = prep.player.substitute
    source = replace(original.read_text(), 'StructuredBuffer<half> src;', 'StructuredBuffer<uint4> src;')
    source = replace(source, '[[vk::binding(1, 0)]] StructuredBuffer<half> weights;', '''#if PACKED_B
[[vk::binding(1, 0)]] StructuredBuffer<uint4> weights;
#else
[[vk::binding(1, 0)]] StructuredBuffer<half> weights;
#endif''')
    source = replace(source, 'static const uint AP = (HALO ? HPIX : BM) * KC;\n', '')
    begin = source.index('static const uint BP = SHARED_B ? KC * NP : 1;')
    end = source.index('uint offset(', begin)
    source = source[:begin] + '#include "vector-stage.slangh"\ngroupshared float tile_c[SG * 256];\n\n' + source[end:]
    begin = source.index('void stage(')
    end = source.index('[shader("compute")]', begin)
    source = source[:begin] + source[end:]
    source = replace(source, 'tile_a, buf * AP + p * KC + k, KC', 'tile_a, buf * AP + p * AS + k / 8, AS')
    source = replace(source,
        '''                    B b;
                    if (SHARED_B) b = B.Load<CoopMatMatrixLayout.RowMajor>(tile_b, buf * BP + k * NP + j * 16, NP);
                    else b = B.Load<CoopMatMatrixLayout.RowMajor>(weights, (k0 + k) * NP + j * 16, NP);''',
        '''#if PACKED_B
                    B b = B.Load<CoopMatMatrixLayout.RowMajor>(tile_b, buf * BP + (k * NP + j * 16) / 8, NP / 8);
#else
                    B b = B.Load<CoopMatMatrixLayout.RowMajor>(weights, (k0 + k) * NP + j * 16, NP);
#endif''')
    # Les trois variantes authentifiées n'ont aucun résiduel, y compris la porte lisant X.
    begin = source.index('                if (RESIDUAL == 2) {')
    end = source.index('                uint scale', begin)
    source = source[:begin] + source[end:]
    file = out / 'matrix-vector.slang'
    file.write_text(source)
    return file


def staging_contract(cfg):
    qa = cfg['KC'] // 8
    row_stride = qa + (qa // 4 + 1) // 2
    rows = cfg['WG'] // cfg['SGS'] * cfg['TM']
    halo_width = 16 + (cfg['KW'] - 1) * cfg['DW']
    a_rows = (rows + (cfg['KH'] - 1) * cfg['DH']) * halo_width if cfg['HALO'] else rows * 16
    packed_b = cfg['SHARED_B'] == 1
    prep.player.need(cfg['CIN'] % cfg['KC'] == 0 and cfg['KC'] in (16, 32) and cfg['CXP'] % 8 == 0 and
        cfg['COUT'] == 64 and cfg['N'] == cfg['LX'] == cfg['LY'] == 1 and
        cfg['DIRECT'] == cfg['RESIDUAL'] == cfg['SPACE'] == cfg['NTG'] == 0 and
        cfg['HALO'] in (0, 1) and (cfg['HALO'] == 1) != packed_b, 'disposition hors contrat vectoriel')
    # Chaque intervalle de huit canaux du chargement scalar occupe exactement un paquet vectoriel.
    for pixel in range(a_rows):
        for chunk in range(cfg['CIN'] // cfg['KC']):
            for k in range(0, cfg['KC'], 8):
                index = pixel * cfg['CXP'] + chunk * cfg['KC'] + k
                packed = index // 8
                prep.player.need([packed * 8 + lane for lane in range(8)] == list(range(index, index + 8)),
                                 'contenu de la tuile vectorielle différent')
    if packed_b:
        for chunk in range(cfg['CIN'] // cfg['KC']):
            start = chunk * cfg['KC'] * cfg['COUT']
            for k in range(cfg['KC']):
                for out in range(0, cfg['COUT'], 8):
                    vector_base = (start + k * cfg['COUT'] + out) // 8
                    scalar_base = start + k * cfg['COUT'] + out
                    prep.player.need(vector_base * 8 == scalar_base, 'pack de poids B différent')
    return dict(a_rows=a_rows, a_vector_row_stride=row_stride, a_staging_bytes=2*a_rows*row_stride*16,
                b_vector_row_stride=cfg['COUT']//8 if packed_b else None,
                b_staging_bytes=2*cfg['KC']*cfg['COUT']*2 if packed_b else 0,
                c_staging_bytes=cfg['WG']//cfg['SGS']*256*4)


def compile_shader(out, source, name, reference):
    old = Path(reference['file'])
    prep.player.need(prep.sha(old) == reference['sha256'], f'SPIR-V v5 différent : {name}')
    cfg = dict(zip(prep.MATRIX_KEYS, reference['specialization'], strict=True))
    contract = staging_contract(cfg)
    shared = sum(value for key, value in contract.items() if key.endswith('_bytes'))
    prep.player.need(shared <= 49152, 'budget de mémoire partagée dépassé')
    flags = {'HALO', 'DIRECT', 'SHARED_B', 'SPACE_CRD'}
    defines = [f"-D{key}={str(bool(value)).lower() if key in flags else str(value) + 'u'}" for key,value in cfg.items()]
    candidate = out / (name + '.spv')
    prep.player.call([prep.SLANGC, source, '-I', HERE, '-entry', 'main', '-target', 'spirv', '-O3',
                      *defines, f'-DPACKED_B={cfg["SHARED_B"]}', '-o', candidate], out / (name + '.compile.log'))
    prep.player.call(['spirv-val', '--target-env', 'vulkan1.2', candidate], out / (name + '.validate.log'))
    asm_old, asm_new = prep.assembly(old), prep.assembly(candidate)
    (out / (name + '.old.spvasm')).write_text(asm_old)
    (out / (name + '.new.spvasm')).write_text(asm_new)
    abi_old, abi_new = prep.reflect(asm_old), prep.reflect(asm_new)
    packed_slots = {0, 1} if cfg['SHARED_B'] else {0}
    slot_abi = {slot: layout for ds, slot, layout in abi_old['storage'] if ds == 0}
    packed = ('StorageBuffer', ('TypeStruct', ((0, ('TypeRuntimeArray', 16,
               ('TypeVector', ('TypeInt', ('32','0')), 4))),)))
    expected = {**abi_old, 'storage': [(0, slot, packed if slot in packed_slots else layout)
                    for slot, layout in slot_abi.items()]}
    prep.player.need(expected == abi_new, f'ABI vectorielle différente : {name}')
    def op_counts(code):
        return Counter(re.findall(r'\bOp(CooperativeMatrixLoadKHR|CooperativeMatrixMulAddKHR|CooperativeMatrixStoreKHR|ControlBarrier)\b', code))
    old_ops, new_ops = op_counts(asm_old), op_counts(asm_new)
    prep.player.need(old_ops == new_ops and new_ops['CooperativeMatrixMulAddKHR'] > 0 and
        'OpLoad %v4uint' in asm_new and 'OpLoad %v4uint' not in asm_old and 'Aligned 16' in asm_new,
        f'contrat matriciel ou charge vectorielle différente : {name}')
    return dict(file=str(candidate), sha256=prep.sha(candidate), old_sha256=reference['sha256'],
        specialization=reference['specialization'], staging=contract, shared_bytes=shared, vector_slots=sorted(packed_slots),
        entry_local_size=abi_new['local'], matrix_and_barrier_instruction_counts=dict(new_ops),
        compiler='Slang direct SPIR-V', target_env='vulkan1.2')


def relink(out, v5, base, shaders):
    binary = Path(base['module'])
    prep.player.need(prep.sha(binary) == base['module_sha256'] == V5_MODULE, 'module lecteur v5 différent')
    raw = binary.read_bytes()
    generated = v5 / 'net_engine.cpp'
    source = generated.read_text()
    point = '    const std::span<const std::uint32_t> words = d.shader.starts_with("diag_slang_x4_")\n'
    prep.player.need(source.count(point) == 1, 'sélection du shader v5 différente')
    declarations, checks = [], []
    for name, shader in shaders.items():
        declarations.append(prep.words(f'{name}_vector', shader['file']))
        checks.append(f'd.shader == "diag_slang_x4_{name}" ? std::span<const std::uint32_t>({name}_vector) :\n        ')
    (out / 'vector_words.inc').write_text(''.join(declarations))
    source = prep.player.substitute(source, '#include "route.h"\n', '#include "route.h"\n#include "vector_words.inc"\n')
    source = prep.player.substitute(source, point, '    const std::span<const std::uint32_t> words =\n        ' +
        ''.join(checks) + 'd.shader.starts_with("diag_slang_x4_")\n')
    local = out / 'net_engine.cpp'
    local.write_text(source)
    command = shlex.split((v5 / 'net_engine.cpp.compile.log').read_text().splitlines()[0])
    obj = out / 'net_engine.o'
    cmd = prep.player.definitions(command, source=str(generated), obj=local)
    prep.player.call([*cmd, '-o', obj], out / 'net_engine.compile.log', 120)
    for unit in ('pipeline', 'vulkan_backend', 'rife_fused_engine'):
        (out / (unit + '.o')).symlink_to(v5 / (unit + '.o'))
    cmd = shlex.split((v5 / 'module.link.log').read_text().splitlines()[0])
    module = out / 'kirari_backend_vulkan.so'
    args = [str(obj) if a == str(v5 / 'net_engine.o') else a for a in prep.player.definitions(cmd)
            if not a.startswith('-Wl,-Map,')]
    prep.player.call([*args, '-o', module], out / 'module.link.log', 120)
    candidate = module.read_bytes()
    control_shaders = load(v5 / 'compile.json')
    for family in ('matrix', 'generic', 'glue'):
        for name, row in control_shaders[family].items():
            payload = Path(row['file']).read_bytes()
            prep.player.need(payload in raw and payload in candidate, f'le shader v5 {name} manque au module')
    prep.player.need(all(Path(row['file']).read_bytes() in candidate for row in shaders.values()) and
        prep.player.read_abi(binary) == prep.player.read_abi(module), 'module vectoriel divergent')
    (out / 'catalog.json').symlink_to(v5 / 'catalog.json')
    return dict(base, module=str(module), module_sha256=prep.sha(module),
                slang_v5_module_sha256=base['module_sha256'], vector_stage=shaders, gpu_accessed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=MATRICES, required=True)
    parser.add_argument('--v5', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out, v5 = args.out.resolve(), args.v5.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = shader_source(out)
    base, control = load(v5 / 'arm.json'), load(v5 / 'compile.json')
    shaders = {name: compile_shader(out, source, name, control['matrix'][name]) for name in MATRICES[args.variant]}
    arm = relink(out, v5, base, shaders)
    (out / 'arm.json').write_text(json.dumps(arm, indent=2) + '\n')
    print(json.dumps({key: arm[key] for key in ('module', 'module_sha256', 'slang_v5_module_sha256', 'vector_stage')}))


if __name__ == '__main__':
    main()
