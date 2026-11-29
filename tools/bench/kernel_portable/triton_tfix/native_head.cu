// Adaptateur du banc seulement : compile la tête CUDA du dépôt sans la modifier.
#include <cstdio>
#include <memory>
#include <string>

#include "gpu/cuda/backend/tfix_head.h"

namespace kg = kirari::gpu::cuda;

extern "C" void* head_create(const float* w1, const float* w2, const float* w3,
                             const float* b1, const float* b2, const float* b3, float alpha, int mode) {
  const float* weights[] = {w1, w2, w3};
  const float* biases[] = {b1, b2, b3};
  kg::RifeNativePiece piece(3);
  for (int i = 0; i < 3; ++i) {
    auto& conv = piece[static_cast<std::size_t>(i)];
    conv.cin = i == 0 ? 25 : 32;
    conv.cout = i == 2 ? 1 : 32;
    const std::size_t cin = static_cast<std::size_t>(conv.cin), cout = static_cast<std::size_t>(conv.cout);
    conv.weights.resize(cout * 9 * cin);
    for (std::size_t o = 0; o < cout; ++o)
      for (std::size_t c = 0; c < cin; ++c)
        for (std::size_t tap = 0; tap < 9; ++tap)
          conv.weights[(o * 9 + tap) * cin + c] = weights[i][(o * cin + c) * 9 + tap];
    conv.bias.assign(biases[i], biases[i] + cout);
    if (i != 2) conv.slope.assign(cout, alpha);
  }
  if (mode < 0 || mode > 2) return nullptr;
  std::string error;
  auto head = kg::TfixHead::create(piece, static_cast<kg::RifeNativeSums>(mode), error);
  if (!head) std::fprintf(stderr, "TfixHead::create: %s\n", error.c_str());
  return head.release();
}

extern "C" int head_run(void* handle, const void* x, void* y, int h, int w, cudaStream_t stream) {
  return static_cast<kg::TfixHead*>(handle)->run(stream, x, y, h, w, 6);
}

extern "C" void head_destroy(void* handle) { delete static_cast<kg::TfixHead*>(handle); }
