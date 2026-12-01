#!/usr/bin/env python3
"""CPU source-only preparation. No build, GPU, cache write, or product edits."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[2]
base = root / 'build/chantier-nvidia/upgrade-11.5-20261130'
dest = base / 'portable-pool-variants-v1'
conf = here.parent / 'tfix-conf-pack-reuse-v1'
engine = conf / 'overlay/src/gpu/vulkan/backend/tfix_fused_engine.cpp'
source = engine.read_text()
table = base / 'tfix-conf-pack-reuse-v1/spirv/kirari_vk_compute_spirv.cpp'
orig_backend = base / 'portable-combined-dual-conf-v1/libkirari_vk_backend.a'
orig_compute = base / 'tfix-conf-pack-reuse-v1/libkirari_vk_compute.a'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


assert sha(engine) == 'aaf4a8c0acf879f20ba08a9538a2b528206c1f86f1fe7044097156c149977d70'
assert sha(orig_backend) == '2433871694c10258c50d9ada54cc76ea76516a7c5d766d095c2f17c450da7d76'
assert sha(orig_compute) == 'bd8085bc17c0cfe699402c2afd38cf7729f6af572abb42dbd2c5c5a1eef4a681'

variants = {
    'slang': (root / 'build/chantier-nvidia/portable-slang-rhi-20261130/pool-cpu-v3.spv',
              'ccafc1fc16e0d4bc1c4cd8a17fe83135beaa3b40fc35ca10a13dda38aaab3119', 3, 0),
    'sycl': (root / 'build/chantier-nvidia/portable-syclomatic-pool-20261130/adaptive-vulkan-ce-v1/logical-descriptor-v1/logical-main-reflected.spv',
             'b57c6dcd7b3d7f0134e4277de3e743e387c4077126755dc92b5654915f51603f', 2, 8),
    'mlir': (here.parent / 'polygeist-probe/large-cpu-v1/binaries/pool_serializer_pool_ex_pool.spv',
             '07f7a2eb5c07b90845c77f9c2a6b85c2bfa44cd162b561dfd6cd3db4dc31a4cf', 2, 0),
}


def main_name(raw):
    words = list(struct.unpack(f'<{len(raw)//4}I', raw))
    out = words[:5]
    i = 5
    found = False
    while i < len(words):
        n, op = words[i] >> 16, words[i] & 0xffff
        assert n and i+n <= len(words)
        ins = words[i:i+n]
        if op == 15:
            assert not found and ins[1] == 5
            data = struct.pack(f'<{n-3}I', *ins[3:])
            z = data.index(b'\0')
            assert data[:z] == b'pool'
            k = (z+4)//4
            assert k == 2
            new = [*ins[:3], *struct.unpack('<II', b'main\0\0\0\0'), *ins[3+k:]]
            assert len(new) == n
            j = len(out)
            out.extend(new)
            old = ins
            found = True
        else:
            out.extend(ins)
        i += n
    assert found and out[:j] + old + out[j+len(old):] == words
    return struct.pack(f'<{len(out)}I', *out)


def patch_engine(push):
    a = '                                    .buffers = i < 2             ? 3u\n                                               : i < 4 || i == 8 ? 9u\n                                                                 : 12u});'
    b = f'                                    .buffers = i == 0 ? 2u : i < 2 ? 3u\n                                               : i < 4 || i == 8 ? 9u\n                                                                 : 12u,\n                                    .push_bytes = i == 0 ? {push}u : 0u}});'
    assert source.count(a) == 1
    text = source.replace(a, b)
    a = '  auto c = r->constants(std::as_bytes(shape));\n  if (!c) return std::unexpected(c.error());\n  views[shader < 2 ? 2 : 8] = *c;'
    assert text.count(a) == 1
    b = '''  if (shader == 0) {
    static_assert(packed.image == 0 && width == 960 && height == 540);
    constexpr auto image_bytes = 6ULL * pixels;
    if (views.size() != 3 || shape.size() != 14 || shape[0] != width || shape[1] != height ||
        shape[2] != 0 || shape[7] != 1 || words != 3 * pixels / 2 || linear2d ||
        views[0].size < 4 * image_bytes || views[1].size < image_bytes)
      return refuse(RefusalCode::InputMismatch, "TemporalFix Vulkan : contrat pool converti différent");
    views.resize(2);
    views[1].size = image_bytes;
'''
    if push:
        b += '    const std::array<U, 2> params{height, width};\n    const auto push = std::as_bytes(std::span{params});\n'
    else:
        b += '    const std::span<const std::byte> push{};\n'
    b += '''    if (auto ok = r->dispatch(*pipelines_[0], views, {}, push, {(width + 15u) / 16u, (height + 15u) / 16u, 1}); !ok)
      return std::unexpected(ok.error());
    return r->finish();
  }
'''+a
    return text.replace(a, b)


assert not dest.exists()
dest.mkdir()
receipt = {'scope': 'CPU source-only pool variants, no compile/link/GPU; packed image=0',
           'parent_backend_sha256': sha(orig_backend), 'parent_compute_sha256': sha(orig_compute),
           'source_sha256': sha(engine), 'table_sha256': sha(table), 'variants': {}}
for name, (path, expected, buffers, push) in variants.items():
    assert sha(path) == expected
    out = dest / name
    out.mkdir()
    raw = path.read_bytes()
    if name == 'mlir':
        raw = main_name(raw)
    shader = out / 'tfix_vk_pool.spv'
    shader.write_bytes(raw)
    # Slang is Vulkan1.3 in its already-qualified direct baseline; others target 1.2.
    subprocess.run(['spirv-val', '--target-env', 'vulkan1.3' if name == 'slang' else 'vulkan1.2', str(shader)], check=True)
    inc = out / 'tfix_vk_pool.spv.inc'
    inc.write_text(''.join(f'0x{w:08x}u,\n' for w in struct.unpack(f'<{len(raw)//4}I', raw)))
    (out / table.name).write_bytes(table.read_bytes())
    e = out / 'tfix_fused_engine.cpp'
    e.write_text(source if buffers == 3 else patch_engine(push))
    receipt['variants'][name] = {'input_sha256': expected, 'shader_sha256': sha(shader), 'inc_sha256': sha(inc),
                                  'source_sha256': sha(e), 'buffers': buffers, 'push_bytes': push,
                                  'entry': 'main', 'compiled': False, 'gpu_accessed': False}
(dest / 'source-only-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print('CPU source-only', dest)
