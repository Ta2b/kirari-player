"""Construit un micro-noyau avec le bloc asm exact du Frag FP16 fourni par Kirari."""
import argparse
import hashlib
from pathlib import Path


p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path, help='span_native16_kernels.cuh du worktree CUDA')
p.add_argument('sortie', type=Path)
a = p.parse_args()
text = a.source.read_text()
start = text.index('    asm(', text.index('struct Frag<Acc::kF16>'))
end = text.index('\n  }', start)
operation = text[start:end]
if 'mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16' not in operation or operation.count('asm(') != 1:
    raise ValueError('fragment FP16 Kirari inattendu')
a.sortie.write_text('''#include <cuda_runtime.h>

extern "C" __global__ void kirari_frag16(const unsigned* data, unsigned* result) {
  unsigned i = threadIdx.x;
  unsigned a[4] = {data[i], data[32+i], data[64+i], data[96+i]};
  unsigned b0 = data[128+i], b1 = data[160+i];
  unsigned r[2] = {data[192+i], data[224+i]};
''' + operation + '''
  result[i] = r[0];
  result[32+i] = r[1];
}
''')
print(f'asm sha256 {hashlib.sha256(operation.encode()).hexdigest()}')
