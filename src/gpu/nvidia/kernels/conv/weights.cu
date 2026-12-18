// The weights of the native convolutions (kernels/conv/plan.h): read by onnx::RifeNativeLayer as floats, a
// ResConv's beta folded in, rounded to FP16 then packed in the order of the mma's B fragments for a tile of
// outputs.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/nets/rife/plan.h"

namespace kirari::gpu::cuda::conv_native {
namespace {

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
    const int taps = conv.transposed ? 16 : 9;
    return conv.weights[(static_cast<std::size_t>(o) * taps + tap) * conv.cin + c] * factor(o);
  }
  float bias(int o) const {
    return o >= conv.cout ? 0.F : conv.bias[static_cast<std::size_t>(o)] * factor(o);
  }
};

}  // namespace

Dense dense_weights(const RifeNativeConv& conv, Kind kind, int cin) {
  const Folded f{conv};
  Dense d;
  d.cin = cin;
  if (kind == Kind::kPlanes4) {
    // The encoder's transpose: 16 outputs j = phase · 4 + c over a 3 × 3 window of the input. Tap (dy, dx)
    // serves phase (py, px) if dy ∈ {py - 1, py}, at weight (3 - py - 2 ty, 3 - px - 2 tx), ty = dy - py + 1.
    d.cout = 16;
    d.w.resize(static_cast<std::size_t>(16) * 9 * static_cast<std::size_t>(cin));
    for (int j = 0; j < 16; ++j) {
      for (int tap = 0; tap < 9; ++tap) {
        const int py = j >> 3, px = (j >> 2) & 1;
        const int ty = tap / 3 - py, tx = tap % 3 - px;
        const bool used = ty >= 0 && ty <= 1 && tx >= 0 && tx <= 1;
        for (int c = 0; c < cin; ++c) {
          const float v = used ? f.weight(j & 3, (3 - py - 2 * ty) * 4 + (3 - px - 2 * tx), c) : 0.F;
          d.w[(static_cast<std::size_t>(j) * 9 + static_cast<std::size_t>(tap)) *
                  static_cast<std::size_t>(cin) +
              static_cast<std::size_t>(c)] = __float2half_rn(v);
        }
      }
      d.bias.push_back(f.bias(j & 3));
    }
    return d;
  }
  // A 3 × 3 convolution, or a block transpose in four 2 × 2 phases (taps (ty, tx) at offsets py - 1 + ty,
  // weights (3 - py - 2 ty, 3 - px - 2 tx)).
  const bool phase = kind == Kind::kPhase;
  d.phases = phase ? 4 : 1;
  d.taps = phase ? 4 : 9;
  d.cout = pad16(conv.cout);
  const auto per_phase =
      static_cast<std::size_t>(d.cout) * static_cast<std::size_t>(d.taps) * static_cast<std::size_t>(cin);
  d.w.resize(per_phase * static_cast<std::size_t>(d.phases));
  for (int ph = 0; ph < d.phases; ++ph) {
    const int py = ph >> 1, px = ph & 1;
    __half* to = d.w.data() + per_phase * static_cast<std::size_t>(ph);
    for (int n = 0; n < d.cout; ++n)
      for (int tap = 0; tap < d.taps; ++tap) {
        const int from = phase ? (3 - py - 2 * (tap >> 1)) * 4 + (3 - px - 2 * (tap & 1)) : tap;
        for (int c = 0; c < cin; ++c)
          to[(static_cast<std::size_t>(n) * static_cast<std::size_t>(d.taps) +
              static_cast<std::size_t>(tap)) *
                 static_cast<std::size_t>(cin) +
             static_cast<std::size_t>(c)] = __float2half_rn(f.weight(n, from, c));
      }
    for (int o = 0; o < d.cout; ++o) d.bias.push_back(f.bias(o));
  }
  return d;
}

// Packed in the order of the B fragments of mma m16n8k16: k step (tap, slice of 16 inputs), pair of n8 tiles,
// lane (g = lane / 4, t = lane % 4); 4 words per lane: b0 and b1 of tile 2·np, then of tile 2·np + 1. b0 =
// inputs 2t and 2t + 1 of output 8·tile + g, b1 = inputs 2t + 8 and 2t + 9; the smallest input in the low
// half of the word.
std::vector<std::uint32_t> packed_weights(const Dense& dense, int ct) {
  const int kcs = dense.cin / 16, nps = ct / 16, taps = dense.taps, cin = dense.cin;
  const auto per_phase =
      static_cast<std::size_t>(dense.cout) * static_cast<std::size_t>(taps) * static_cast<std::size_t>(cin);
  std::vector<std::uint32_t> out;
  out.reserve(dense.w.size() / 2);
  for (int ph = 0; ph < dense.phases; ++ph)
    for (int tile = 0; tile < dense.cout / ct; ++tile) {
      const __half* w = dense.w.data() + per_phase * static_cast<std::size_t>(ph);
      const auto bits = [&](int n, int tap, int c) -> std::uint32_t {
        const std::size_t at = (static_cast<std::size_t>(tile * ct + n) * static_cast<std::size_t>(taps) +
                                static_cast<std::size_t>(tap)) *
                                   static_cast<std::size_t>(cin) +
                               static_cast<std::size_t>(c);
        return __half_as_ushort(w[at]);
      };
      for (int ks = 0; ks < taps * kcs; ++ks) {
        const int tap = ks / kcs, kc = ks % kcs;
        for (int np = 0; np < nps; ++np)
          for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2, t = lane & 3, k0 = kc * 16 + 2 * t;
            for (int j = 0; j < 2; ++j) {
              const int n = (2 * np + j) * 8 + g;
              out.push_back(bits(n, tap, k0) | (bits(n, tap, k0 + 1) << 16U));
              out.push_back(bits(n, tap, k0 + 8) | (bits(n, tap, k0 + 9) << 16U));
            }
          }
      }
    }
  return out;
}

}  // namespace kirari::gpu::cuda::conv_native
