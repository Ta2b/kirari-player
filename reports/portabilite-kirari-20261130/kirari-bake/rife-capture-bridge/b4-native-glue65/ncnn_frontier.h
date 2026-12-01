#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/pipeline.h>

#include "capture_layout.h"

namespace glue65 {

using FormatWords = std::array<std::uint32_t, 12>;

struct Shape {
  int w, h, c;
};
inline constexpr std::array<Shape, 6> kFrontierShapes{{
    {kW, kH, 4}, {kW, kH, 4}, {120, 68, 52}, {120, 68, 52}, {240, 136, 52}, {480, 272, 52},
}};

inline std::optional<FormatWords> frontier_words(const std::array<ncnn::VkMat, 6>& sources) {
  FormatWords result{};
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const auto& src = sources[i];
    const auto [width, height, channels] = kFrontierShapes[i];
    const int pack = src.elempack;
    if (src.empty() || src.n != 1 || src.dims != 3 || src.w != width || src.h != height || (pack != 1 && pack != 4) ||
        src.c != channels / pack || src.elemsize != 4U * static_cast<unsigned>(pack) ||
        src.cstep < static_cast<unsigned>(width * height) ||
        src.cstep > std::numeric_limits<std::uint32_t>::max() / static_cast<unsigned>(channels))
      return std::nullopt;
    result[2 * i] = static_cast<std::uint32_t>(pack);
    result[2 * i + 1] = static_cast<std::uint32_t>(src.cstep);
  }
  return result;
}

struct Parameters {
  ncnn::VkMat weights, bias, slope;
};

struct B4 {
  const ncnn::Pipeline& glue;
  const ncnn::Pipeline& stride;
  const ncnn::Pipeline& residual;
  const ncnn::Pipeline& head;
  const Parameters& glue_parameters;
  const Parameters& stride_parameters;
  const std::array<Parameters, 8>& residual_parameters;
  const ncnn::VkMat& head_weights;
  const ncnn::VkMat& head_bias;
};

// Le propriétaire garde ces références jusqu’à la fence du même VkCompute.
struct Scratch {
  ncnn::VkMat next, compact;
  std::array<ncnn::VkMat, 2> hwc32;
};

inline bool accepts(const ncnn::Pipeline& pipeline, int bindings, int push_words) {
  const auto& info = pipeline.shader_info();
  return pipeline.local_size_x() == 128 && pipeline.local_size_y() == 1 && pipeline.local_size_z() == 1 &&
         info.binding_count == bindings && info.push_constant_count == push_words;
}

inline bool planar_half(const ncnn::VkMat& view, int channels) {
  return !view.empty() && view.dims == 3 && view.n == 1 && view.w == kW && view.h == kH &&
         view.c == channels && view.cstep == kPlane && view.elempack == 1 && view.elemsize == 2;
}

inline bool dispatch(ncnn::VkCompute& cmd, const ncnn::Pipeline& pipeline,
                     const std::vector<ncnn::VkMat>& bindings,
                     const std::vector<ncnn::vk_constant_type>& push, int x, int y, int z = 1) {
  ncnn::VkMat launch;
  launch.w = 128 * x;
  launch.h = y;
  launch.c = z;
  const auto before = cmd.pending_dispatch_total();
  cmd.record_pipeline(&pipeline, bindings, push, launch);
  return cmd.pending_dispatch_total() - before == static_cast<std::uint64_t>(x * y * z);
}

// pair/flow/mask sont les vues denses FP16 de MotionDevice. Les pipelines et
// poids sont construits au chargement, avec local_size 128×1×1 et sous-groupe 32.
// Un échec invalide cet enregistrement entier. Aucun appel de soumission ici.
inline bool record_b4(ncnn::VkCompute& cmd, ncnn::VkAllocator& alloc, const B4& b4,
                      const ncnn::VkMat& pair, const std::array<ncnn::VkMat, 6>& sources,
                      const ncnn::VkMat& flow, const ncnn::VkMat& mask, Scratch& scratch) {
  const auto words = frontier_words(sources);
  if (!words || !planar_half(pair, 11) || !planar_half(flow, 4) || !planar_half(mask, 1) ||
      !accepts(b4.glue, 12, 12) || !accepts(b4.stride, 5, 0) || !accepts(b4.residual, 5, 0) ||
      !accepts(b4.head, 6, 0))
    return false;
  scratch.next = ncnn::VkMat(kNext, 2U, &alloc);
  scratch.compact = ncnn::VkMat(kCompact, 2U, &alloc);
  for (auto& plane : scratch.hwc32) plane = ncnn::VkMat((kW / 4) * (kH / 4) * 32, 2U, &alloc);
  if (scratch.next.empty() || scratch.compact.empty() || scratch.hwc32[0].empty() || scratch.hwc32[1].empty())
    return false;

  std::vector<ncnn::vk_constant_type> constants(words->size());
  for (std::size_t i = 0; i < words->size(); ++i) constants[i].u32 = (*words)[i];
  const auto& g = b4.glue_parameters;
  if (!dispatch(cmd, b4.glue, {pair, sources[0], sources[1], sources[2], sources[3], sources[4], sources[5],
                                 g.weights, g.bias, g.slope, scratch.next, scratch.compact}, constants, 60, 136))
    return false;
  const auto& s = b4.stride_parameters;
  if (!dispatch(cmd, b4.stride, {scratch.next, s.weights, s.bias, s.slope, scratch.hwc32[0]}, {}, 15, 68))
    return false;
  for (std::size_t i = 0; i < b4.residual_parameters.size(); ++i) {
    const auto& r = b4.residual_parameters[i];
    if (!dispatch(cmd, b4.residual, {scratch.hwc32[i % 2], r.weights, r.bias, r.slope, scratch.hwc32[(i + 1) % 2]},
                  {}, 15, 68))
      return false;
  }
  return dispatch(cmd, b4.head, {scratch.hwc32[0], b4.head_weights, b4.head_bias, scratch.compact, flow, mask},
                  {}, 15, 34, 4);
}

}  // namespace glue65
