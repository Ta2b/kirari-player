// The layers of the resident networks (kernels/conv/net.h): for each convolution, the kernel that does it,
// its weights packed for it, its launches. A 3×3 of 64·n inputs and outputs goes to the Winograd
// (kernels/conv/winograd_layer.cuh), or, on an RTX 20, to the one that goes across only
// (kernels/conv/across_layer.cuh); the others to the strips (kernels/conv/strip.cuh), an image to its own
// kernel (kernels/conv/image.cuh). The costs, in cycles of an SM, were measured on an L4 at 900 MHz.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/across_layer.cuh"
#include "gpu/nvidia/kernels/conv/image.cuh"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/kernels/conv/quant_i8.h"
#include "gpu/nvidia/kernels/conv/strip.cuh"
#include "gpu/nvidia/kernels/conv/winograd_double.cuh"
#include "gpu/nvidia/kernels/conv/winograd_layer.cuh"

namespace kirari::gpu::cuda::resident {
namespace {

using bands::Reach;

// The weight (output, tap, input) of a convolution; zero in the padding of the channels.
float value(const Conv& c, int o, int tap, int i) {
  if (o >= c.cout || i >= c.cin) return 0.F;
  const auto taps = static_cast<std::size_t>(c.kind == Kind::kDouble ? 16 : 9);
  const std::size_t at =
      (static_cast<std::size_t>(o) * taps + static_cast<std::size_t>(tap)) * static_cast<std::size_t>(c.cin) +
      static_cast<std::size_t>(i);
  return (*c.weights)[at];
}
std::uint32_t weight(const Conv& c, int o, int tap, int i) {
  return __half_as_ushort(__float2half_rn(value(c, o, tap, i)));
}

// What the units share: their buffers, uploaded on a stream, and the shared memory of their kernels.
class Loaded : public Unit {
 protected:
  // The biases of the outputs; none (zeros) for the launches that only add to them.
  bool load_bias(const Conv& c, int outputs, cudaStream_t stream, std::string& error) {
    std::vector<float> bias(static_cast<std::size_t>(outputs), 0.F);
    std::ranges::copy(*c.bias, bias.begin());
    return load(bias_, bias, stream, error);
  }
  template <class T>
  static bool load(DeviceBuffer& to, const std::vector<T>& from, cudaStream_t stream, std::string& error) {
    return done(to.upload(from.data(), from.size() * sizeof(T), stream), error);
  }
  template <class P>
  static bool allow(void (*kernel)(P), int shared, std::string& error) {
    return done(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared), error);
  }
  static bool done(cudaError_t result, std::string& error) {
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("weights of a resident layer: ") + cudaGetErrorString(result);
    return false;
  }
  // The blocks of a launch for each of its pieces, side by side on the SMs.
  static int share_of(int sms, int pieces) { return std::max(sms / pieces, 1); }

  DeviceBuffer bias_;
};

// --- Winograd ---

// K: kSame, or kDouble, whose outputs go by phases (kernels/conv/winograd_double.cuh). C: the inputs and the
// outputs of a block.
template <Kind K, int C = 64>
class Winograd final : public Loaded {
 public:
  static constexpr bool kDoubles = K == Kind::kDouble;
  static constexpr int kC = C, kTaps = kDoubles ? 2 : 3, kPhases = kDoubles ? winograd::kPhases : 1;
  static constexpr int kStep = kDoubles ? 2 : 1;  // the rows of the output that one of the input makes
  using S = winograd::Shape<kC, kTaps>;
  using Cell = winograd::Cell<kTaps>;
  static constexpr double kShare =
      kC * kC / (64. * 64.);  // of the products and of the weights of 64 channels
  static bool takes(const Conv& c) {
    if (c.split != 0 && (kDoubles || c.in_slope != 1.F || c.split % Cell::kHigh != 0)) return false;
    return c.kind == K && c.cin > 16 && c.cout > 8 && !(kDoubles && c.more);
  }

  Winograd(const Conv& c, int sms)
      : groups_((c.cin + kC - 1) / kC),
        pieces_(kPhases * ((c.cout + kC - 1) / kC)),
        height_(c.ih),
        width_(c.iw),
        split_(c.split),
        sms_(share_of(sms, pieces_)),
        more_(c.more),
        in_slope_(c.in_slope),
        out_slope_(c.out_slope) {}

  bool load(const Conv& c, cudaStream_t stream, std::string& error) {
    weights_ = std::vector<DeviceBuffer>(static_cast<std::size_t>(groups_));
    for (int g = 0; g < groups_; ++g) {
      std::vector<std::uint32_t> packed;
      for (int piece = 0; piece < pieces_; ++piece) {
        const auto of = [&](int tap) {
          return kDoubles ? winograd::phase_tap(piece % kPhases, tap / kTaps, tap % kTaps) : tap;
        };
        const std::vector<std::uint32_t> part = winograd::pack<kC, kTaps>(
            [&](int o, int tap, int i) { return weight(c, piece / kPhases * kC + o, of(tap), g * kC + i); },
            [](int place) { return place; });
        packed.insert(packed.end(), part.begin(), part.end());
      }
      if (!Loaded::load(weights_[static_cast<std::size_t>(g)], packed, stream, error)) return false;
    }
    const std::vector<float> zeros(static_cast<std::size_t>(pieces_ / kPhases * kC), 0.F);
    if (!Loaded::load(zeros_, zeros, stream, error) || !load_bias(c, pieces_ / kPhases * kC, stream, error))
      return false;
    for (int g = 0; g < groups_; ++g)
      if (!allow(kernel(g), S::kShared, error)) return false;
    return true;
  }

  Reach reach() const override { return kDoubles ? Reach::kDouble : Reach::kSame; }
  bands::Cost cost() const override {
    const double activations = (in_slope_ != 1.F ? 180. : 0.) + (more_ || groups_ > 1 ? 256. : 0.);
    return {.launches = groups_,
            .pieces = pieces_,
            .high = kStep * Cell::kHigh,
            .across = (width_ + Cell::kAcross - 1) / Cell::kAcross,
            .tile = (4770. + activations) * kShare,
            .start = 12800. * kShare};
  }
  void launch(cudaStream_t stream, const Place& from, const Place* more, const Place& to,
              bands::Rows rows) const override {
    winograd::LayerParams p;
    p.in_ring = from.ring;
    p.in_at = from.at;
    p.out = to.data;
    p.out_ring = to.ring;
    p.out_at = to.at;
    p.in_slope = __float2half2_rn(in_slope_);
    p.out_slope = __float2half2_rn(out_slope_);
    p.fh = height_;
    p.fw = width_;
    p.split = split_;
    p.y0 = p.top = rows.from / kStep;
    p.y1 = (rows.to + kStep - 1) / kStep;
    const dim3 grid(winograd::share_tiles<kTaps>(p, sms_), static_cast<unsigned>(pieces_));
    for (int g = 0; g < groups_; ++g) {
      const Place* const before = g > 0 ? &to : more;
      p.in = from.data + std::int64_t{g} * (kC / 8) * from.at.piece;
      p.more = before != nullptr ? before->data : nullptr;
      p.more_ring = before != nullptr ? before->ring : Ring{};
      p.w = weights_[static_cast<std::size_t>(g)].as<const uint4>();
      p.bias = (g == 0 ? bias_ : zeros_).as<const float>();
      kernel(g)<<<grid, winograd::kThreads, S::kShared, stream>>>(p);
    }
  }

 private:
  // The first launch adds the bias and the residual, the next ones what the one before has left; the last one
  // ends with the activation.
  winograd::LayerKernel kernel(int g) const {
    const bool in = in_slope_ != 1.F, more = more_ || g > 0, out = g + 1 == groups_ && out_slope_ != 1.F;
    if constexpr (kDoubles) return winograd::transposed_kernel(in, more, out);
    if (split_ != 0) return winograd::layer_kernel_of_two<kC>(more, out);
    if constexpr (kC == 64) return winograd::layer_kernel<kC>(in, more, out);
    return nullptr;
  }

  int groups_, pieces_, height_, width_, split_, sms_;
  bool more_;
  float in_slope_, out_slope_;
  std::vector<DeviceBuffer> weights_;
  DeviceBuffer zeros_;
};

// --- Across ---

// The same layers on an RTX 20, over the whole image at once: its networks are not cut into bands
// (read_card).
template <Kind K>
class Across final : public Loaded {
 public:
  static constexpr bool kDoubles = K == Kind::kDouble;
  static constexpr int kC = conv_across::kChannels, kTaps = kDoubles ? 2 : 3;
  using Form = conv_across::Form<kTaps>;
  static bool takes(const Conv& c) {
    return c.kind == K && c.cin > 16 && c.cout > 8 && c.split == 0 && !(kDoubles && c.more);
  }

  Across(const Conv& c, int sms)
      : groups_((c.cin + kC - 1) / kC),
        pieces_(Form::kPhases * ((c.cout + kC - 1) / kC)),
        sms_(share_of(sms, pieces_)),
        more_(c.more),
        in_slope_(c.in_slope),
        out_slope_(c.out_slope) {
    p_.height = c.ih;
    p_.width = c.iw;
    p_.in_slope = __float2half2_rn(c.in_slope);
    p_.out_slope = __float2half2_rn(c.out_slope);
    p_.shares = strips::share_out((c.iw + Form::kSpan - 1) / Form::kSpan, c.ih, sms_, conv_across::kRows,
                                  Form::kAround);
  }

  bool load(const Conv& c, cudaStream_t stream, std::string& error) {
    std::vector<std::uint32_t> packed;
    for (int g = 0; g < groups_; ++g)
      for (int piece = 0; piece < pieces_; ++piece)
        conv_across::pack_across<kTaps>(packed, [&](int o, int y, int x, int i) {
          const int tap = kDoubles ? winograd::phase_tap(piece % Form::kPhases, y, x) : y * kTaps + x;
          return value(c, piece / Form::kPhases * kC + o, tap, g * kC + i);
        });
    // Then none, for the launches after the first one.
    const auto outputs = static_cast<std::size_t>(pieces_ / Form::kPhases * kC);
    std::vector<__half> bias(2 * outputs, __float2half_rn(0.F));
    std::ranges::transform(*c.bias, bias.begin(), [](float v) { return __float2half_rn(v); });
    if (!Loaded::load(weights_, packed, stream, error) || !Loaded::load(bias_, bias, stream, error))
      return false;
    for (int g = 0; g < groups_; ++g)
      if (!allow(kernel(g), conv_across::kLayerBytes, error)) return false;
    return true;
  }

  Reach reach() const override { return kDoubles ? Reach::kDouble : Reach::kSame; }
  bands::Cost cost() const override { return {.launches = groups_, .pieces = pieces_}; }
  void launch(cudaStream_t stream, const Place& from, const Place* more, const Place& to,
              bands::Rows /*rows*/) const override {
    conv_across::LayerParams p = p_;
    p.out = lattice<char>(to);
    for (int g = 0; g < groups_; ++g) {
      p.in = lattice<const char>(from);
      p.in.at += std::int64_t{g} * (kC / 8) * from.at.piece;
      if (const Place* const before = g > 0 ? &to : more; before != nullptr)
        p.more = lattice<const char>(*before);
      p.w = weights_.as<const uint4>() + static_cast<std::size_t>(g * pieces_) * (Form::kWords / 4);
      p.bias = bias_.as<const uint4>() + (g == 0 ? 0 : pieces_ / Form::kPhases * (kC / 8));
      kernel(g)<<<dim3(static_cast<unsigned>(sms_), static_cast<unsigned>(pieces_)),
                  conv_across::kLayerThreads, conv_across::kLayerBytes, stream>>>(p);
    }
  }

 private:
  using Kernel = void (*)(conv_across::LayerParams);
  // As for the Winograd: the bias first, the activation last, the sums of the launch before in between.
  Kernel kernel(int g) const {
    using conv_across::across_layer;
    static constexpr Kernel kernels[2][2][2]{
        {{across_layer<kTaps, false, false, false>, across_layer<kTaps, false, false, true>},
         {across_layer<kTaps, false, true, false>, across_layer<kTaps, false, true, true>}},
        {{across_layer<kTaps, true, false, false>, across_layer<kTaps, true, false, true>},
         {across_layer<kTaps, true, true, false>, across_layer<kTaps, true, true, true>}}};
    return kernels[in_slope_ != 1.F][more_ || g > 0][g + 1 == groups_ && out_slope_ != 1.F];
  }
  template <typename Byte>
  static conv_across::Lattice<Byte> lattice(const Place& place) {
    return {place.data, static_cast<unsigned>(place.at.row), static_cast<unsigned>(place.at.pixel),
            static_cast<unsigned>(place.at.piece)};
  }

  int groups_, pieces_, sms_;
  bool more_;
  float in_slope_, out_slope_;
  conv_across::LayerParams p_{};
  DeviceBuffer weights_;
};

// --- Strips ---

template <Reach R, int Cin, int Cout, bool Int8 = false>
class Strip final : public Loaded {
 public:
  using S = strip::Shape<R, Cin, Cout, Int8>;

  Strip(const Conv& c, int sms)
      : pieces_(padded(c.cout) / Cout),
        ih_(c.ih),
        iw_(c.iw),
        ow_(c.ow),
        sms_(share_of(sms, pieces_)),
        in_slope_(c.in_slope),
        out_slope_(c.out_slope),
        kernel_(strip::kernel<R, Cin, Cout, Int8>(in_slope_ != 1.F, out_slope_ != 1.F)) {}

  bool load(const Conv& c, cudaStream_t stream, std::string& error) {
    if constexpr (Int8) {
      std::vector<float> w_scales;
      const std::vector<std::uint32_t> packed = strip::pack_int8<R, Cin, Cout>(
          [&](int o, int tap, int i) { return value(c, o, tap, i); }, pieces_, w_scales);
      return Loaded::load(weights_, packed, stream, error) &&
             Loaded::load(w_scale_, w_scales, stream, error) &&
             load_bias(c, pieces_ * Cout, stream, error) && allow(kernel_, S::kShared, error);
    } else {
      const std::vector<std::uint32_t> packed =
          strip::pack<R, Cin, Cout>([&](int o, int tap, int i) { return weight(c, o, tap, i); }, pieces_);
      return Loaded::load(weights_, packed, stream, error) && load_bias(c, pieces_ * Cout, stream, error) &&
             allow(kernel_, S::kShared, error);
    }
  }

  Reach reach() const override { return R; }
  bands::Cost cost() const override {
    // The products at seven tenths of the peak; the weights at 18 bytes per cycle.
    const double products = double{S::kSpan} * Cin * Cout * 9;
    return {.launches = 1,
            .pieces = pieces_,
            .high = 1,
            .across = (ow_ + S::kSpan - 1) / S::kSpan,
            .tile = products / ((Int8 ? 1.3 : .7) * 512.),
            .start = 2500. + S::kWords * strip::kThreads * 4 / 18.};
  }
  void launch(cudaStream_t stream, const Place& from, const Place* /*more*/, const Place& to,
              bands::Rows rows) const override {
    strip::Params p;
    p.in = from.data;
    p.in_ring = from.ring;
    p.in_at = from.at;
    p.out = to.data;
    p.out_ring = to.ring;
    p.out_at = to.at;
    p.w = weights_.as<const uint4>();
    p.bias = bias_.as<const float>();
    p.w_scale = Int8 ? w_scale_.as<const float>() : nullptr;
    p.ih = ih_;
    p.iw = iw_;
    p.ow = ow_;
    p.y0 = rows.from;
    p.y1 = rows.to;
    p.in_slope = in_slope_;
    p.out_slope = out_slope_;
    const dim3 grid(S::Way::blocks(ow_, rows.count(), sms_), static_cast<unsigned>(pieces_));
    kernel_<<<grid, strip::kThreads, S::kShared, stream>>>(p);
  }

 private:
  int pieces_, ih_, iw_, ow_, sms_;
  float in_slope_, out_slope_;
  strip::Kernel kernel_;
  DeviceBuffer weights_, w_scale_;
};

// --- Image ---

template <int Cout>
class Image final : public Loaded {
 public:
  Image(const Conv& c, int sms)
      : ih_(c.ih),
        iw_(c.iw),
        ow_(c.ow),
        sms_(sms),
        in_slope_(c.in_slope),
        out_slope_(c.out_slope),
        kernel_(image::kernel<Cout>(c.in_slope != 1.F, c.out_slope != 1.F)) {}

  bool load(const Conv& c, cudaStream_t stream, std::string& error) {
    const std::vector<std::uint32_t> packed = image::pack<Cout>(
        [&](int o, int tap, int plane) { return static_cast<std::uint16_t>(weight(c, o, tap, plane)); });
    return Loaded::load(weights_, packed, stream, error) && load_bias(c, Cout, stream, error);
  }

  Reach reach() const override { return Reach::kHalf; }
  bands::Cost cost() const override {
    // As long as the writes, at eleven bytes per cycle.
    return {.launches = 1,
            .pieces = 1,
            .high = 1,
            .across = (ow_ + image::kPixels - 1) / image::kPixels,
            .tile = image::kPixels * Cout * 2 / 11.,
            .start = 2500.};
  }
  void launch(cudaStream_t stream, const Place& from, const Place* /*more*/, const Place& to,
              bands::Rows rows) const override {
    image::Params p;
    p.in = from.data;
    p.out = to.data;
    p.out_ring = to.ring;
    p.out_at = to.at;
    p.w = weights_.as<const uint2>();
    p.bias = bias_.as<const float>();
    p.ih = ih_;
    p.iw = iw_;
    p.ow = ow_;
    p.y0 = rows.from;
    p.y1 = rows.to;
    p.in_slope = in_slope_;
    p.out_slope = out_slope_;
    // Two blocks per SM: a warp mostly waits for what it reads.
    kernel_<<<static_cast<unsigned>(2 * sms_), image::kThreads, image::kShared, stream>>>(p);
  }

 private:
  int ih_, iw_, ow_, sms_;
  float in_slope_, out_slope_;
  image::Kernel kernel_;
  DeviceBuffer weights_;
};

// Two blocks of 48 rather than two of 64 on each side.
bool of_48(const Conv& c) {
  const auto between = [](int channels) { return channels > 64 && channels <= 96; };
  return between(c.cin) && between(c.cout);
}

template <class U>
std::unique_ptr<Unit> made(const Conv& c, int sms, cudaStream_t stream, std::string& error) {
  auto unit = std::make_unique<U>(c, sms);
  if (!unit->load(c, stream, error)) return nullptr;
  return unit;
}

// By a Winograd, that of the card, or null for the layers that none takes; error is filled if the load fails.
std::unique_ptr<Unit> by_winograd(const Conv& c, int sms, cudaStream_t stream, std::string& error) {
  if (!supported()) {
    if (Across<Kind::kSame>::takes(c)) return made<Across<Kind::kSame>>(c, sms, stream, error);
    if (Across<Kind::kDouble>::takes(c)) return made<Across<Kind::kDouble>>(c, sms, stream, error);
    return nullptr;
  }
  if (c.split != 0 && of_48(c) && Winograd<Kind::kSame, 48>::takes(c))
    return made<Winograd<Kind::kSame, 48>>(c, sms, stream, error);
  if (Winograd<Kind::kSame>::takes(c)) return made<Winograd<Kind::kSame>>(c, sms, stream, error);
  if (Winograd<Kind::kDouble>::takes(c)) return made<Winograd<Kind::kDouble>>(c, sms, stream, error);
  return nullptr;
}

bool strip_int8_supported() {
  int device = 0, major = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return major >= 8;
}

bool fp8_supported() {
  int device = 0, major = 0, minor = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return major > 8 || (major == 8 && minor >= 9);
}

// IEEE-754 float32 to finite FP8 E4M3 (max 448.0, round-to-nearest-even) for host weight packing.
std::uint8_t float_to_e4m3(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const auto sign = static_cast<std::uint8_t>((bits >> 24U) & 0x80U);
  const float ax = std::fabs(x);
  if (!(ax > 0.0F)) return sign;
  if (ax >= 448.0F) return static_cast<std::uint8_t>(sign | 0x7EU);
  const int exp = static_cast<int>((bits >> 23U) & 0xFFU) - 127;
  const std::uint32_t mant = bits & 0x7FFFFFU;
  if (exp < -6) {
    // Subnormal E4M3: value = (m / 8) * 2^-6 = m * 2^-9.
    const int m = std::clamp(static_cast<int>(std::nearbyint(ax * 512.0F)), 0, 7);
    return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(m));
  }
  const int e = exp + 7;
  const std::uint32_t top = mant >> 20U;
  const std::uint32_t rem = mant & 0xFFFFFU;
  const bool round_up = rem > 0x80000U || (rem == 0x80000U && (top & 1U) != 0U);
  std::uint32_t m = top + (round_up ? 1U : 0U);
  int ef = e;
  if (m == 8U) {
    m = 0U;
    ++ef;
  }
  if (ef > 15 || (ef == 15 && m > 6U)) return static_cast<std::uint8_t>(sign | 0x7EU);
  return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>((ef << 3) | static_cast<int>(m)));
}

// Fallback Unit routed through conv_nhwc16_fp8_f16 (sm_89+) or conv_nhwc16_i8_f16 (sm_80+).
class DirectQuant final : public Loaded {
 public:
  DirectQuant(const Conv& c, bool use_fp8)
      : kind_(c.kind),
        cin_(c.cin),
        cout_(c.cout),
        ih_(c.ih),
        iw_(c.iw),
        ow_(c.ow),
        use_fp8_(use_fp8) {}

  bool load(const Conv& c, cudaStream_t stream, std::string& error) {
    const int tiles_o = cout_ / 16;
    const int tiles_c = cin_ / 16;
    std::vector<float> scales(static_cast<std::size_t>(cout_), 1.0F);
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(tiles_o * tiles_c * 9 * 256), 0U);
    for (int oc = 0; oc < cout_; ++oc) {
      float max_abs = 1.0F / 256.0F;
      for (int t = 0; t < 9; ++t)
        for (int ic = 0; ic < cin_; ++ic) max_abs = std::max(max_abs, std::fabs(value(c, oc, t, ic)));
      scales[static_cast<std::size_t>(oc)] = use_fp8_ ? (max_abs / 448.0F) : (max_abs / 127.0F);
    }
    for (int ot = 0; ot < tiles_o; ++ot) {
      for (int ic = 0; ic < tiles_c; ++ic) {
        for (int t = 0; t < 9; ++t) {
          const auto dst_tile = static_cast<std::size_t>(((ot * tiles_c + ic) * 9 + t) * 256);
          for (int r = 0; r < 16; ++r) {
            const int oc = ot * 16 + r;
            const float inv = 1.0F / scales[static_cast<std::size_t>(oc)];
            for (int col = 0; col < 16; ++col) {
              const float v = value(c, oc, t, ic * 16 + col) * inv;
              packed[dst_tile + static_cast<std::size_t>(r * 16 + col)] =
                  use_fp8_ ? float_to_e4m3(v)
                           : static_cast<std::uint8_t>(static_cast<std::int8_t>(
                                 std::clamp<int>(static_cast<int>(std::lround(v)), -127, 127)));
            }
          }
        }
      }
    }
    if (!Loaded::load(weights_, packed, stream, error) || !Loaded::load(scales_, scales, stream, error) ||
        !load_bias(c, cout_, stream, error))
      return false;
    return true;
  }

  Reach reach() const override { return kind_ == Kind::kHalf ? Reach::kHalf : Reach::kSame; }
  bands::Cost cost() const override {
    const int oh = kind_ == Kind::kHalf ? ih_ / 2 : ih_;
    return {.launches = 1,
            .pieces = 1,
            .high = 1,
            .across = (ow_ + 15) / 16,
            .tile = static_cast<double>(oh) * (cin_ / 16.0) * (cout_ / 16.0),
            .start = 2500.0};
  }
  void launch(cudaStream_t stream, const Place& from, const Place* /*more*/, const Place& to,
              bands::Rows rows) const override {
    const int stride = kind_ == Kind::kHalf ? 2 : 1;
    ConvI8Params p;
    p.n = 1;
    p.h_in = ih_;
    p.w_in = iw_;
    p.h_out = rows.count();
    p.w_out = ow_;
    p.c_in = cin_;
    p.c_out = cout_;
    p.kh = 3;
    p.kw = 3;
    p.sh = stride;
    p.sw = stride;
    p.pt = 1;
    p.pl = 1;
    void* y = to.data + static_cast<std::size_t>(rows.from) * static_cast<std::size_t>(to.at.row);
    if (use_fp8_) {
      static_cast<void>(conv_nhwc16_fp8_f16(from.data, weights_.as<const std::uint8_t>(),
                                            scales_.as<const float>(), bias_.as<const float>(), nullptr,
                                            nullptr, y, p, stream));
    } else {
      static_cast<void>(conv_nhwc16_i8_f16(from.data, weights_.as<const std::int8_t>(),
                                           scales_.as<const float>(), bias_.as<const float>(), nullptr,
                                           nullptr, y, p, stream));
    }
  }

 private:
  Kind kind_;
  int cin_, cout_, ih_, iw_, ow_;
  bool use_fp8_;
  DeviceBuffer weights_;
  DeviceBuffer scales_;
};

}  // namespace

std::unique_ptr<Unit> make_unit(const Conv& c, const bands::Card& card, cudaStream_t stream,
                                std::string& error) {
  const int cin = padded(c.cin), cout = padded(c.cout), sms = card.sms;
  const auto is = [&](Kind kind, int inputs) { return c.kind == kind && cin == inputs; };
  // max(x, slope · x) is a PReLU up to a slope of 1.
  if (c.in_slope > 1.F || c.out_slope > 1.F) {
    error = "PReLU of a slope above 1";
    return nullptr;
  }
  error.clear();
  if (auto unit = by_winograd(c, sms, stream, error); unit != nullptr || !error.empty()) return unit;
  if (!c.more && c.split == 0) {
    const bool int8 = strip_int8_supported();
    if (c.kind == Kind::kImage && c.cin == 3 && cout == 64 && c.iw % 2 == 0)
      return made<Image<64>>(c, sms, stream, error);
    if (is(Kind::kSame, 16) && cout == 64) return made<Strip<Reach::kSame, 16, 64>>(c, sms, stream, error);
    if (is(Kind::kSame, 64) && cout == 8)
      return int8 ? made<Strip<Reach::kSame, 64, 8, true>>(c, sms, stream, error)
                  : made<Strip<Reach::kSame, 64, 8, false>>(c, sms, stream, error);
    if (is(Kind::kHalf, 64) && cout % 128 == 0)
      return int8 ? made<Strip<Reach::kHalf, 64, 128, true>>(c, sms, stream, error)
                  : made<Strip<Reach::kHalf, 64, 128, false>>(c, sms, stream, error);
    if (is(Kind::kHalf, 128) && cout % 64 == 0)
      return int8 ? made<Strip<Reach::kHalf, 128, 64, true>>(c, sms, stream, error)
                  : made<Strip<Reach::kHalf, 128, 64, false>>(c, sms, stream, error);
    if ((c.kind == Kind::kSame || c.kind == Kind::kHalf) && c.cin >= 64 && c.cout >= 64 &&
        (c.cin & 15) == 0 && (c.cout & 15) == 0 && c.in_slope == 1.F && c.out_slope == 1.F && int8) {
      const bool use_fp8 = fp8_supported() && (c.cin & 31) == 0;
      auto unit = std::make_unique<DirectQuant>(c, use_fp8);
      if (!unit->load(c, stream, error)) return nullptr;
      return unit;
    }
  }
  error = "no resident kernel for " + std::to_string(c.cin) + " inputs and " + std::to_string(c.cout) +
          " outputs";
  return nullptr;
}

}  // namespace kirari::gpu::cuda::resident
