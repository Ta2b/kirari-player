"""Produit un lanceur de diagnostic à partir du banc de paire existant, sans toucher aux sources."""

import argparse
from pathlib import Path


def replace_once(source, anchor, new):
    if source.count(anchor) != 1:
        raise ValueError(f'ancre du banc introuvable ou ambiguë : {anchor[:88]!r}')
    return source.replace(anchor, new, 1)


def instrument(source):
    source = replace_once(source, '#include "gpu/kernel_ops.h"',
                          '#include "gpu/kernel_ops.h"\n#include "capture_job.h"')
    source = replace_once(source, '''  if (argc != 8)
    throw std::runtime_error("usage : gmfss_same_route MODULE CACHE MANIFEST SHA256 A.f16 B.f16 C.f16");''',
                          '''  if (argc != 12)
    throw std::runtime_error("usage : gmfss_capture MODULE CACHE MANIFEST SHA256 A.f16 B.f16 X Y W H PACKET");''')
    source = replace_once(source, 'std::array<std::unique_ptr<TensorBuffer>, 3>',
                          'std::array<std::unique_ptr<TensorBuffer>, 2>')
    source = replace_once(source, 'std::array<Tensor, 3> images;', 'std::array<Tensor, 2> images;')
    source = replace_once(source, '  const Buffers ab = allocate_outputs(*backend, order), bc = allocate_outputs(*backend, order);',
                          '  const Buffers buffers = allocate_outputs(*backend, order);')
    begin = '  Host witness;'
    end = '  return identity && routes ? 0 : 1;'
    if source.count(begin) != 1 or source.count(end) != 1 or source.index(begin) >= source.index(end):
        raise ValueError('ancre de remplacement du corps du banc introuvable')
    before, tail = source.split(begin, 1)
    _, after = tail.split(end, 1)
    return before + '''  Views bc = views(buffers);
  poison(bc);
  submit(*backend, ops, *engine, images[0], images[1], padded->tensor(), bc, false);
  const Tensor& source = bc[order[kFirstFeature + 1]];  // source0_2, travail isolé 1/4
  const Tensor& motion = bc[order[kFirstMotion + 1]];   // motion0_2, même grille rembourrée
  const auto& dims = source.shape.dims;
  const auto& mdims = motion.shape.dims;
  need(dims[0] == 1 && mdims[0] == 1 && mdims[1] == 3 && dims[2] == mdims[2] && dims[3] == mdims[3],
       "grilles des deux entrées différentes");
  const auto integer = [&](int at) {
    std::size_t end = 0;
    const int value = std::stoi(argv[at], &end);
    need(argv[at][end] == '\\0', "ROI non entière");
    return value;
  };
  const int channels = static_cast<int>(dims[1]);
  const cuda::SoftSplatParams p{.source = address(source), .motion = address(motion),
                                .width = static_cast<int>(dims[3]), .height = static_cast<int>(dims[2]),
                                .channels = channels, .s = 0.5F, .out_pitch = -2 * channels};
  cuda::splat_probe::capture_job(p, {integer(7), integer(8), integer(9), integer(10)}, argv[11]);
  backend->drain();
  return 0;''' + after


if __name__ == '__main__':
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument('bench', type=Path)
    command.add_argument('output', type=Path)
    args = command.parse_args()
    try:
        prepared = instrument(args.bench.read_text(encoding='utf-8'))
        with args.output.open('x', encoding='utf-8') as fp:
            fp.write(prepared)
    except (OSError, ValueError) as exc:
        command.exit(2, f'préparation refusée : {exc}\n')
