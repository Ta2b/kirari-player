// "Fused" TemporalFix (docs/temporalfix.md): pifroggi's network cut into five small engines (the encoder, one
// image; blocks 0 to 2; the confidence head), the six support images in a batch of six, and everything else
// in CUDA kernels (tfix_fused_kernels.cu): 5 × 5 blur and pyramids, Resize, grids and GridSample (the warp
// library), Concat, confidence and final blend. This file gives the sizes of the split and the layout of the
// buffers; the kernels and the engine read it.
//
// The graph, read on s1, s2 and s3 (reference: tools/temporalfix/fused_reference.py, 78 dB from the whole
// graph):
// - P_s(x): x blurred (binomial 1 4 6 4 1 / 16, zero edges) then reduced by half-pixel bilinear to ceil(H /
//     s) × ceil(W / s), for s = 8, 4, 2, on the image (3 channels) and its features (4 channels);
//   - block 0: X0 = [P8(c), P8(k), features P8(c), features P8(k), t_k] (15 channels);
// - blocks 1 and 2: the previous level's flow upscaled ×2 (doubled values), P(k) displaced by it, X = [P(c),
//     displaced P(k), features, displaced features, t_k, mask, 8 attributes, flow] (26 channels); each block
//     returns 11 channels (flow 2, mask 1, attributes 8) at 1/4 of its input resolution, upscaled to that
//     one; its flow is added to the input flow;
// - block 2's flow upscaled ×2 to the image, the support displaced by it (FP32 GridSample, zeros outside),
//     the confidence head at half resolution (25 channels), then the cautious temporal blend.
// The graph's corner term (2^-11 · tanh(mean |support|) added to pixel (0, 0) alone, less than an eighth of
// an 8-bit level) is not reproduced.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace kirari::kernels {

inline constexpr int kTfixFrames = 7;
inline constexpr int kTfixSupports = 6;
inline constexpr int kTfixCenter = 3;
inline constexpr int kTfixImage = 3;    // channels of the image
inline constexpr int kTfixTraits = 4;   // channels of the encoder's features
inline constexpr int kTfixPyramid = 7;  // image and features, at each level
inline constexpr int kTfixX0 = 15;
inline constexpr int kTfixX = 26;
inline constexpr int kTfixY = 11;
inline constexpr int kTfixConf = 25;
inline constexpr int kTfixLevels = 3;  // levels 8, 4, 2
// The stride of the head's input when the native head is fused with f16 sums: its first 24 channels, the
// time (channel 24) and the padding redone by the head.
inline constexpr int kTfixHeadCompactLd = 24;

// The image of each support in the window, and its time (FP16 values of the graph, onnx::Expand_182).
inline constexpr std::array<int, kTfixSupports> kTfixSupportFrame{0, 1, 2, 4, 5, 6};
inline constexpr std::array<float, kTfixSupports> kTfixTime{
    -1.0F, -0.66650390625F, -0.333251953125F, 0.333251953125F, 0.66650390625F, 1.0F};

constexpr int tfix_ceil_div(int a, int b) {
  return (a + b - 1) / b;
}

// The factor of level l (0, 1, 2): 8, 4, 2.
constexpr int tfix_level_scale(int level) {
  return 8 >> level;
}

struct TfixDims {
  int channels = 0;
  int height = 0;
  int width = 0;
  constexpr std::int64_t plane() const { return static_cast<std::int64_t>(height) * width; }
  constexpr std::int64_t elements() const { return channels * plane(); }
};

// Level l of a height × width network image: ceil(H / s) × ceil(W / s).
constexpr TfixDims tfix_level(int level, int height, int width, int channels = kTfixPyramid) {
  const int s = tfix_level_scale(level);
  return {channels, tfix_ceil_div(height, s), tfix_ceil_div(width, s)};
}

// The input of block b (at level b) and its output before its Resize: two stride-2 convolutions.
constexpr TfixDims tfix_block_x(int block, int height, int width) {
  return tfix_level(block, height, width, block == 0 ? kTfixX0 : kTfixX);
}
constexpr TfixDims tfix_block_y(int block, int height, int width) {
  const TfixDims x = tfix_block_x(block, height, width);
  return {kTfixY, tfix_ceil_div(tfix_ceil_div(x.height, 2), 2), tfix_ceil_div(tfix_ceil_div(x.width, 2), 2)};
}

// The network size the kernels accept: even (level 2 is then exactly half), at least 16 pixels per side.
constexpr bool tfix_size_valid(int height, int width) {
  return height >= 16 && width >= 16 && height % 2 == 0 && width % 2 == 0;
}

constexpr std::size_t tfix_align(std::size_t elements) {
  return (elements + 127U) / 128U * 128U;  // 256 bytes in FP16
}

// What the fused encoder writes for each image in its kept buffer (temporal_window, "features"): at half
// size, the 2 × 2 averaged image (the network reads it); its features; its three pyramid levels (7 channels
// each). Offsets in FP16 elements from the start of the buffer.
struct TfixPacked {
  std::size_t image = 0;  // half size only
  std::size_t traits = 0;
  std::array<std::size_t, kTfixLevels> pyramid{};
  std::size_t elements = 0;
};

constexpr TfixPacked tfix_packed(int height, int width, bool half) {
  TfixPacked p;
  std::size_t at = 0;
  const auto take = [&at](std::int64_t n) {
    const std::size_t begin = at;
    at += tfix_align(static_cast<std::size_t>(n));
    return begin;
  };
  const TfixDims image{kTfixImage, height, width};
  if (half) p.image = take(image.elements());
  p.traits = take(TfixDims{kTfixTraits, height, width}.elements());
  for (int l = 0; l < kTfixLevels; ++l)
    p.pyramid[static_cast<std::size_t>(l)] = take(tfix_level(l, height, width).elements());
  p.elements = at;
  return p;
}

// The kept buffer's planes at the working size (the network at half size: half of each side).
constexpr int tfix_packed_planes(int net_height, int net_width, bool half) {
  const std::int64_t work = static_cast<std::int64_t>(net_height) * net_width * (half ? 4 : 1);
  return static_cast<int>(
      (static_cast<std::int64_t>(tfix_packed(net_height, net_width, half).elements) + work - 1) / work);
}

// The stride of the blocks' and head's buffers (TfixLayout): in planes (Vulkan), the number of channels; per
// pixel (native CUDA kernels, docs/temporalfix.md), an input padded to 16 channels (15 → 16, 26 and 25 → 32,
// extra channels zero) and an output to 8 (11 → 16, 1 → 8), which the native convolutions read and write.
constexpr int tfix_in_ld(int channels, bool native) {
  return native ? (channels + 15) / 16 * 16 : channels;
}
constexpr int tfix_out_ld(int channels, bool native) {
  return native ? (channels + 7) / 8 * 8 : channels;
}

// The buffers of a window, in the engine's zone (FP16 elements, aligned starts): the address table
// (TfixTable, 256 bytes), X_b and Y_b of the three blocks, the head's input, the averaged mask, its output,
// and at half size the network's output before it is carried over to the whole image.
struct TfixLayout {
  std::size_t table = 0;
  std::array<std::size_t, kTfixLevels> x{};
  std::array<std::size_t, kTfixLevels> y{};
  std::size_t conf_in = 0;
  std::size_t mask_half = 0;
  std::size_t conf_out = 0;
  std::size_t net_out = 0;
  std::size_t elements = 0;
  constexpr std::size_t bytes() const { return elements * 2U; }
};

// Outside native kernels, the inputs stored per pixel with stride tfix_in_ld (Vulkan: those a piece's Conv
// reads in Nhwc16, net/build.h, BuildRequest::nhwc_input): X_b at bit b, the head's input at bit
// kTfixHwcConf.
inline constexpr unsigned kTfixHwcConf = 1U << kTfixLevels;
constexpr bool tfix_hwc(unsigned hwc, unsigned bit) {
  return (hwc & bit) != 0U;
}

// The compact native window (TfixWindowEngine), which the plan of the native kernels decides: flow1, the
// level-1 glue fused into block 1 (X1 then only holds its flow, two channels per point); flow2, the level-2
// glue and the head fused (X2 only holds its flow, the head's input has stride kTfixHeadCompactLd). The
// interleaved path reserves the whole stride, which nothing reads on the compact path.
struct TfixCompact {
  bool flow1 = false;
  bool flow2 = false;
};

constexpr TfixLayout tfix_layout(int height, int width, bool half, bool native, unsigned hwc = 0,
                                 TfixCompact compact = {}) {
  TfixLayout layout;
  std::size_t at = 0;
  const auto take = [&at](std::int64_t n) {
    const std::size_t begin = at;
    at += tfix_align(static_cast<std::size_t>(n));
    return begin;
  };
  layout.table = take(128);
  for (int b = 0; b < kTfixLevels; ++b) {
    const auto i = static_cast<std::size_t>(b);
    const TfixDims x = tfix_block_x(b, height, width);
    const TfixDims y = tfix_block_y(b, height, width);
    const bool flow_only = native && ((b == 1 && compact.flow1) || (b == 2 && compact.flow2));
    const int x_ld = flow_only ? 2 : tfix_in_ld(x.channels, native || tfix_hwc(hwc, 1U << b));
    layout.x[i] = take(std::int64_t{kTfixSupports} * x_ld * x.plane());
    layout.y[i] = take(std::int64_t{kTfixSupports} * tfix_out_ld(y.channels, native) * y.plane());
  }
  const TfixDims half_level = tfix_level(2, height, width, 1);
  const int conf_ld = native && compact.flow2 ? kTfixHeadCompactLd
                                              : tfix_in_ld(kTfixConf, native || tfix_hwc(hwc, kTfixHwcConf));
  layout.conf_in = take(static_cast<std::int64_t>(kTfixSupports) * conf_ld * half_level.plane());
  layout.mask_half = take(kTfixSupports * half_level.plane());
  layout.conf_out = take(std::int64_t{kTfixSupports} * tfix_out_ld(1, native) * half_level.plane());
  if (half) layout.net_out = take(TfixDims{kTfixImage, height, width}.elements());
  layout.elements = at;
  return layout;
}

// The role of a native TemporalFix from its filled pieces (encoder, three blocks, head): the encoder alone
// (true), or the three blocks and the head alone (false); any other mix is refused.
inline std::optional<bool> tfix_native_encoder(std::span<const bool> filled) {
  if (filled.size() != 2 + static_cast<std::size_t>(kTfixLevels)) return std::nullopt;
  const bool encoder = filled[0];
  for (std::size_t i = 1; i < filled.size(); ++i) {
    if (filled[i] == encoder) return std::nullopt;
  }
  return encoder;
}

}  // namespace kirari::kernels
