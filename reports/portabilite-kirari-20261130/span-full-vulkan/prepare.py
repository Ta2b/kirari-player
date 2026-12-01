#!/usr/bin/env python3
"""Build a CPU-only plan/runner derived mechanically from the certified vkgraph witness.

This script never invokes its GPU run subcommand or opens Vulkan. It authenticates the
same complete model and actual image/oracle used by the complete NCNN-CPU witness.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
common = here.parent
root = common.parents[1]
sys.path.insert(0, str(common))
from span_full_ncnn_prepare import SOURCE, SOURCE_SHA, FRAME, FRAME_SHA

ORACLE_SHA = '197807bc4fa64a0900bba1cbdd53e3a888368ff6ea961fac3a27957a897333c9'
VKGRAPH = common / 'slang-cubecl/graph-vulkan/vkgraph.cpp'
UP = root / 'build/chantier-nvidia/upgrade-11.5-20261130'
BUILD = UP / 'build'
ORIGINAL = UP / 'src/src'
CANDIDATE = UP / 'rc115-stack-only-candidate/src'
CASE = 'span-full-balanced-1080p'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def substitute(source, old, new):
    need(source.count(old) == 1, f'base vkgraph différente: {old[:70]}')
    return source.replace(old, new)


def derive():
    source = VKGRAPH.read_text()
    source = substitute(source, 'constexpr std::array<Spec, 3> specs', 'constexpr std::array<Spec, 4> specs')
    source = substitute(source,
                        'Spec{"rife425-b4", {{1, 28, 384, 640}}, {{1, 52, 192, 320}}}};',
                        'Spec{"rife425-b4", {{1, 28, 384, 640}}, {{1, 52, 192, 320}}},\n'
                        '                                    Spec{"span-full-balanced-1080p", {{1, 3, 1080, 1920}}, {{1, 3, 2160, 3840}}}};')
    source = substitute(source,
                        'need(t.type == ir::DataType::F16 && std::ranges::equal(t.dims, shape.dims),',
                        'need(t.type == ir::DataType::F16 && t.layout == ir::Layout::Nchw && std::ranges::equal(t.dims, shape.dims),')
    # Identified during RIFE stage audit: raw copy helper had no explicit transfer→host barrier.
    source = substitute(source, '''    const VkBufferCopy region{.srcOffset = so, .dstOffset = d, .size = n};
    c.fn().vkCmdCopyBuffer(cb, src, dst, 1, &region);''', '''    const VkMemoryBarrier before{.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
       .srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
       .dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    c.fn().vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
       VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&before,0,nullptr,0,nullptr);
    const VkBufferCopy region{.srcOffset = so, .dstOffset = d, .size = n};
    c.fn().vkCmdCopyBuffer(cb, src, dst, 1, &region);
    const VkMemoryBarrier after{.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
       .srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,
       .dstAccessMask=VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT};
    c.fn().vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,
       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,nullptr,0,nullptr);''')
    source = substitute(source, '''  auto stage = take(Buffer::create(b.context(), b.memory(), n, MemoryUse::Readback));
  copy(b, detail::to_buffer(t.handle), t.offset, stage.handle(), 0, n);
  Payload v(n);
  std::memcpy(v.data(), stage.mapped(), n);''', '''  // Readback memory requires HOST_VISIBLE|HOST_COHERENT (exact memory.cpp).
  auto stage = take(Buffer::create(b.context(), b.memory(), n, MemoryUse::Readback));
  auto second = take(Buffer::create(b.context(), b.memory(), n, MemoryUse::Readback));
  need(stage.handle() != second.handle(), "readback distinct");
  std::memset(stage.mapped(), 0xa5, n);
  std::memset(second.mapped(), 0x5a, n);
  copy(b, detail::to_buffer(t.handle), t.offset, stage.handle(), 0, n);
  copy(b, detail::to_buffer(t.handle), t.offset, second.handle(), 0, n);
  need(std::memcmp(stage.mapped(), second.mapped(), n) == 0, "double readback différent");
  Payload v(n);
  std::memcpy(v.data(), stage.mapped(), n);''')
    return source


def compile_link(src, obj, binary, scratch):
    row = next(x for x in json.loads((BUILD / 'compile_commands.json').read_text())
               if Path(x['file']).name == 'onnx_info_main.cpp')
    args = []; skip = False
    for x in shlex.split(row['command']):
        if skip:
            skip = False; continue
        if x == '-o':
            skip = True; continue
        if x == row['file']:
            args.append(str(src)); continue
        args.append(x.replace(str(ORIGINAL), str(CANDIDATE)))
    args += ['-Werror', '-o', str(obj)]
    with (scratch / 'compile.log').open('x') as f:
        f.write(shlex.join(args)+'\n'); f.flush()
        subprocess.run(args, cwd=BUILD, stdout=f, stderr=subprocess.STDOUT, timeout=120, check=True)
    line = subprocess.check_output(['ninja', '-C', str(BUILD), '-t', 'commands', 'kirari_onnx_info'],
                                   text=True).splitlines()[-1]
    cmd = shlex.split(line); need(cmd[:2] == [':','&&'] and cmd[-2:] == ['&&',':'], 'link CMake')
    args = []; skip = False
    for x in cmd[2:-2]:
        if skip:
            skip = False; continue
        if x == '-o':
            args += ['-o', str(binary)]; skip = True; continue
        if x.startswith('-Wl,--dependency-file='):
            continue
        if x.endswith('onnx_info_main.cpp.o'):
            args.append(str(obj)); continue
        args.append(x)
    with (scratch / 'link.log').open('x') as f:
        f.write(shlex.join(args)+'\n'); f.flush()
        subprocess.run(args, cwd=BUILD, stdout=f, stderr=subprocess.STDOUT, timeout=60, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--oracle-scratch', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    a = parser.parse_args()
    scratch = a.scratch.resolve(); oracle_scratch = a.oracle_scratch.resolve()
    need(scratch.parent == Path('/dev/shm') and scratch.name.startswith('kirari-portable-span-vulkan-')
         and not scratch.exists(), 'scratch neuf RAM')
    need(oracle_scratch.parent == Path('/dev/shm') and oracle_scratch.name.startswith('kirari-portable-span-ncnn-'),
         'oracle scratch RAM existant')
    oracle = oracle_scratch / 'oracle.f32'
    need(sha(SOURCE) == SOURCE_SHA and sha(FRAME) == FRAME_SHA and sha(oracle) == ORACLE_SHA, 'fixture SHA')
    need(FRAME.stat().st_size == 1*3*1080*1920*2 and oracle.stat().st_size == 1*3*2160*3840*4, 'fixture taille')
    need(not a.receipt.exists() and a.receipt.resolve().parent == here, 'reçu neuf local')
    scratch.mkdir()
    src = scratch / 'vkgraph-full.cpp'; obj = scratch / 'vkgraph-full.o'; binary = scratch / 'vkgraph-full'
    src.write_text(derive())
    compile_link(src, obj, binary, scratch)
    plan_args = [str(binary), 'plan', CASE, str(SOURCE), SOURCE_SHA]
    # Exactly one CPU synthetic plan command; no run here even if import fails.
    result = subprocess.run(plan_args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
    (scratch / 'plan.log').write_text(result.stdout)
    report = {'scope': 'CPU import, lowering, aucune commande Vulkan run ni GPU', 'case': CASE,
              'source_sha256': SOURCE_SHA, 'image_sha256': FRAME_SHA, 'oracle_sha256': ORACLE_SHA,
              'shape': [1,3,1080,1920], 'output_shape': [1,3,2160,3840],
              'base_vkgraph_sha256': sha(VKGRAPH), 'derived_source_sha256': sha(src), 'binary_sha256': sha(binary),
              'cpu_plan_exit': result.returncode, 'cpu_plan_command': plan_args, 'cpu_plan_log': result.stdout,
              'scratch': str(scratch), 'future_quality_command': [str(binary), 'run', CASE, str(SOURCE), SOURCE_SHA,
                    str(scratch / 'fixed-cache'), str(FRAME), str(scratch / 'quality.f16'), 'fixed', '0'],
              'future_execution_requires_specific_owner_authorization': True}
    a.receipt.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'cpu_plan_log'}, indent=2))
    if result.returncode:
        print(result.stdout[-1000:], file=sys.stderr)
        sys.exit(result.returncode)
    print(result.stdout.splitlines()[0:2])


if __name__ == '__main__':
    main()
