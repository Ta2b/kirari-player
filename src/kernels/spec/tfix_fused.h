// "Fused" TemporalFix (docs/temporalfix.md): pifroggi's network cut into five small engines (the encoder, one
// image; blocks 0 to 2; the confidence head), the six support images in a batch of six, and everything else
// in kernels of ours (gpu/nvidia/nets/tfix, glsl/tfix_fused_*.comp): 5 × 5 blur and pyramids, Resize, grids
// and GridSample, Concat, confidence and final blend. This file gives the sizes of the split and the layout
// of the buffers; the kernels and the engines read it.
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

// What the fused encoder writes under Vulkan for each image in its kept buffer (temporal_window, "features"):
// at half size, the 2 × 2 averaged image (the network reads it); its features; its three pyramid levels (7
// channels each). Offsets in FP16 elements from the start of the buffer.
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

// What the CUDA encoder keeps instead (gpu/nvidia/nets/tfix/frame.h), all that the window samples in texels
// of four bytes, three colours of ten bits or two halves: the network's image; its levels 4 and 2, the image
// then the features by twos, one after the other; level 8 by points of kTfixCoarse halves. Offsets in bytes
// from the first multiple of kTfixTexelBase in the buffer.
inline constexpr std::size_t kTfixTexelBase = 512;  // where a texture may start
inline constexpr int kTfixTexelRow = 8;             // its rows: a multiple of these texels
inline constexpr int kTfixCoarse = 8;               // three colours, zero, four features

struct TfixTexels {
  std::size_t image = 0;
  std::array<std::size_t, 2> colours{};
  std::array<std::size_t, 2> traits{};
  std::size_t coarse = 0;
  std::size_t bytes = 0;
};

constexpr std::size_t tfix_texel_bytes(int height, int width) {
  const int row = (width + kTfixTexelRow - 1) / kTfixTexelRow * kTfixTexelRow;
  const std::size_t bytes = static_cast<std::size_t>(height) * static_cast<std::size_t>(row) * 4U;
  return (bytes + kTfixTexelBase - 1) / kTfixTexelBase * kTfixTexelBase;
}

constexpr TfixTexels tfix_texels(int height, int width) {
  TfixTexels t;
  std::size_t at = tfix_texel_bytes(height, width);
  for (std::size_t i = 0; i < t.colours.size(); ++i) {
    const TfixDims level = tfix_level(static_cast<int>(i) + 1, height, width);
    const std::size_t bytes = tfix_texel_bytes(level.height, level.width);
    t.colours[i] = at;
    t.traits[i] = at + bytes;
    at += 3 * bytes;
  }
  t.coarse = at;
  t.bytes =
      at + 2U * tfix_align(static_cast<std::size_t>(tfix_level(0, height, width, kTfixCoarse).elements()));
  return t;
}

// The kept buffer's planes at the working size (the network at half size: half of each side), for the engines
// of CUDA (texels) or of Vulkan.
constexpr int tfix_packed_planes(int net_height, int net_width, bool half, bool texels) {
  const std::size_t work =
      static_cast<std::size_t>(net_height) * static_cast<std::size_t>(net_width) * (half ? 4U : 1U) * 2U;
  const std::size_t bytes = texels ? tfix_texels(net_height, net_width).bytes + kTfixTexelBase
                                   : 2U * tfix_packed(net_height, net_width, half).elements;
  return static_cast<int>((bytes + work - 1) / work);
}

// The stride of the inputs of the blocks and of the head (TfixLayout): in planes, the number of channels; per
// pixel, padded to 16 channels (15 → 16, 26 and 25 → 32, extra channels zero).
constexpr int tfix_in_ld(int channels, bool pixels) {
  return pixels ? (channels + 15) / 16 * 16 : channels;
}

// The buffers of a window under Vulkan, in the engine's zone (FP16 elements, aligned starts): X_b and Y_b of
// the three blocks, the head's input, the averaged mask, its output, and at half size the network's output
// before it is carried over to the whole image. CUDA has its own (gpu/nvidia/nets/tfix/window.h).
struct TfixLayout {
  std::array<std::size_t, kTfixLevels> x{};
  std::array<std::size_t, kTfixLevels> y{};
  std::size_t conf_in = 0;
  std::size_t mask_half = 0;
  std::size_t conf_out = 0;
  std::size_t net_out = 0;
  std::size_t elements = 0;
  constexpr std::size_t bytes() const { return elements * 2U; }
};

// The inputs stored per pixel with stride tfix_in_ld (those a piece's Conv reads in Nhwc16, net/build.h,
// BuildRequest::nhwc_input): X_b at bit b, the head's input at bit kTfixHwcConf.
inline constexpr unsigned kTfixHwcConf = 1U << kTfixLevels;
constexpr bool tfix_hwc(unsigned hwc, unsigned bit) {
  return (hwc & bit) != 0U;
}

constexpr TfixLayout tfix_layout(int height, int width, bool half, unsigned hwc = 0) {
  TfixLayout layout;
  std::size_t at = 0;
  const auto take = [&at](std::int64_t n) {
    const std::size_t begin = at;
    at += tfix_align(static_cast<std::size_t>(n));
    return begin;
  };
  for (int b = 0; b < kTfixLevels; ++b) {
    const auto i = static_cast<std::size_t>(b);
    const TfixDims x = tfix_block_x(b, height, width);
    layout.x[i] =
        take(std::int64_t{kTfixSupports} * tfix_in_ld(x.channels, tfix_hwc(hwc, 1U << b)) * x.plane());
    layout.y[i] = take(kTfixSupports * tfix_block_y(b, height, width).elements());
  }
  const TfixDims half_level = tfix_level(2, height, width, 1);
  layout.conf_in = take(std::int64_t{kTfixSupports} * tfix_in_ld(kTfixConf, tfix_hwc(hwc, kTfixHwcConf)) *
                        half_level.plane());
  layout.mask_half = take(kTfixSupports * half_level.plane());
  layout.conf_out = take(kTfixSupports * half_level.plane());
  if (half) layout.net_out = take(TfixDims{kTfixImage, height, width}.elements());
  layout.elements = at;
  return layout;
}

}  // namespace kirari::kernels
