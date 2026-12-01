#!/usr/bin/env python3
"""Porte deux corps CUDA du RIFE natif en conservant géométrie et parcours."""
import hashlib
import json
from pathlib import Path
import subprocess

out = Path(__file__).resolve().parent
repo = out.parents[4]
header = repo / 'src/gpu/cuda/backend/rife_native_kernels.cuh'
text = header.read_text()
ranges = {
    'geometry': ('inline constexpr int kWarps', '// Entrée : NHWC'),
    'geometry_and_column': ('template <int KH, int S, int Rows>\nstruct Geometry', 'constexpr int smem_bytes'),
    'load_nhwc': ('template <int Kc, int S, int IR, int IC, bool Blocked8', '// PReLU de pente'),
    'accumulate': ('template <int Kc, int CT, int KH, int S, int Rows, Acc A, bool Ahead', '// Biais de acc'),
}
parts = {}
evidence = {'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
            'file': str(header.relative_to(repo)), 'source_sha256': hashlib.sha256(header.read_bytes()).hexdigest(),
            'ranges': {}}
for name, (begin, end) in ranges.items():
    first = text.index(begin)
    last = text.index(end, first)
    parts[name] = text[first:last]
    evidence['ranges'][name] = {
        'begin_line': text.count('\n', 0, first) + 1,
        'end_line': text.count('\n', 0, last),
        'sha256': hashlib.sha256(parts[name].encode()).hexdigest(),
    }
(out / 'original-fragments.cuh').write_text(''.join(parts.values()))
changes = [
    ('__device__ __forceinline__ ', 'inline ', 3),
    ('void load_nhwc(__half* s, const Params& p, int c0, int y0, int x0)', 
     'void load_nhwc(HalfBits* s, const Params& p, int c0, int y0, int x0, const Collectives& ctx)', 1),
    ('  const std::uint32_t base = smem_u32(s);\n', '', 1),
    ('static_cast<int>(threadIdx.x)', 'ctx.local_id()', 1),
    ('const __half* from', 'const HalfBits* from', 1),
    ('cp_async16(base + static_cast<std::uint32_t>((at * kLds + c * 8) * 2), from, ok);',
     'copy16(s + at * kLds + c * 8, from, ok);', 1),
    ('const __half* s, const uint4* w', 'const HalfBits* s, const UInt4* w', 1),
    ('int t0, int t1, int warp, int lane)', 'int t0, int t1, int warp, int lane, const Collectives& ctx)', 1),
    ('  const std::uint32_t base =\n'
     '      smem_u32(s) + static_cast<std::uint32_t>(((lane & 15) * kLds + (lane >> 4) * 8) * 2);\n',
     '', 1),
    ('uint4', 'UInt4', 7),
    ('__ldg(wl + (ks * kNP + np) * 32)', 'wl[(ks * kNP + np) * 32]', 1),
    ('ldmatrix4(a[f], base + static_cast<std::uint32_t>(((row * G::kIC + col) * kLds + sub * 16) * 2));',
     'ldmatrix4(a[f], s + (row * G::kIC + col) * kLds + sub * 16, kLds, lane);', 1),
    ('.mma(a[f],', '.mma(ctx, a[f],', 2),
]
adapted = ''.join(parts.values())
for old, new, count in changes:
    actual = adapted.count(old)
    if actual != count:
        raise ValueError(f'Substitution {old!r} : {actual}, attendu {count}')
    adapted = adapted.replace(old, new)
(out / 'portable-fragments.hpp').write_text(adapted)
evidence['derived_sha256'] = hashlib.sha256(adapted.encode()).hexdigest()
(out / 'provenance.json').write_text(json.dumps(evidence, indent=2) + '\n')
