// The weights of the native convolutions (kernels/conv/plan.h): read by onnx::RifeNativeLayer as floats, a
// ResConv's beta folded in, rounded to FP16 then packed in the order of the mma's B fragments for a tile of
// outputs.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/kernels/conv/plan.h"

namespace kirari::gpu::cuda::conv_native {
namespace {

constexpr int kTaps = 9;  // of a 3 × 3

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}

// The weights and bias of a layer, the residual's factor folded in: w[o] · s, b[o] · s; zeros in the channel
// padding.
struct Folded {
  const RifeNativeConv& conv;
  float factor(int o) const { return conv.scale.empty() ? 1.F : conv.scale[static_cast<std::size_t>(o)]; }
  float weight(int o, int tap, int c) const {
    if (o >= conv.cout || c >= conv.cin) return 0.F;
    return conv.weights[(static_cast<std::size_t>(o) * kTaps + tap) * conv.cin + c] * factor(o);
  }
  float bias(int o) const {
    return o >= conv.cout ? 0.F : conv.bias[static_cast<std::size_t>(o)] * factor(o);
  }
};

}  // namespace

Dense dense_weights(const RifeNativeConv& conv, int cin) {
  const Folded f{conv};
  Dense d;
  d.cin = cin;
  d.taps = kTaps;
  d.cout = pad16(conv.cout);
  d.w.reserve(static_cast<std::size_t>(d.cout) * static_cast<std::size_t>(kTaps) *
              static_cast<std::size_t>(cin));
  for (int o = 0; o < d.cout; ++o) {
    for (int tap = 0; tap < kTaps; ++tap)
      for (int c = 0; c < cin; ++c) d.w.push_back(__float2half_rn(f.weight(o, tap, c)));
    d.bias.push_back(f.bias(o));
  }
  return d;
}

// Packed in the order of the B fragments of mma m16n8k16: k step (tap, slice of 16 inputs), pair of n8 tiles,
// lane (g = lane / 4, t = lane % 4); 4 words per lane: b0 and b1 of tile 2·np, then of tile 2·np + 1. b0 =
// inputs 2t and 2t + 1 of output 8·tile + g, b1 = inputs 2t + 8 and 2t + 9; the smallest input in the low
// half of the word.
std::vector<std::uint32_t> packed_weights(const Dense& dense, int ct) {
  const int kcs = dense.cin / 16, nps = ct / 16;
  std::vector<std::uint32_t> out;
  out.reserve(dense.w.size() / 2);
  for (int tile = 0; tile < dense.cout / ct; ++tile)
    for (int ks = 0; ks < dense.taps * kcs; ++ks) {
      const int tap = ks / kcs, kc = ks % kcs;
      for (int np = 0; np < nps; ++np)
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane >> 2, t = lane & 3, k0 = kc * 16 + 2 * t;
          for (int j = 0; j < 2; ++j) {
            const int n = tile * ct + (2 * np + j) * 8 + g;
            out.push_back(dense.bits(n, tap, k0) | (dense.bits(n, tap, k0 + 1) << 16U));
            out.push_back(dense.bits(n, tap, k0 + 8) | (dense.bits(n, tap, k0 + 9) << 16U));
          }
        }
    }
  return out;
}

}  // namespace kirari::gpu::cuda::conv_native
