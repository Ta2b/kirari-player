// Splitting the input of an ONNX graph into several images, at the protobuf format level, without an onnx
// dependency: TemporalFix (chain/plan/temporal_fix.h) reads 7 RGB images stacked into one input 1 × 21 × H ×
// W; the player keeps its images apart, in 7 tensors 1 × 3 × H × W that rotate from one image to the next.
// The derived model takes these 7 tensors, and a Concat added at the head of the graph rebuilds the original
// input: no copy on the player's side, and no extra kernel in the backends. The weights are copied byte for
// byte.
//
// The H and W dimensions stay free: fixed (with_fixed_dims), the grids TemporalFix computes from the shape
// (ConstantOfShape, CumSum, Expand) became constants that TensorRT stored as weights, 6.5 GB at 1080p, and
// the engine went from 28 ms to 295 ms per image (RTX 4070 Ti).
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

// The name of input k (0 ≤ k < frames) of the split model: "<input>_<k>".
std::string frame_input_name(std::string_view input, int k);

// The split: input input (N × frames·C × H × W; H and W fixed or free) replaced by frames inputs N × C × H ×
// W of the same type and dimensions, named frame_input_name(input, k) and concatenated on axis 1, in order,
// by a Concat added at the head of the nodes.
//
// half: the network runs at half size, on the images averaged 2 × 2 (AveragePool); its output, minus the
// center image averaged the same way, is upscaled (bilinear Resize) and added to the full-size center image:
// the network's low-frequency correction, with the image's detail kept. Cost of the network: a quarter. The
// graph must then return output, N × C × H × W; its value_info, with the former shapes, are removed.
struct FrameSplit {
  std::string_view input = "input";
  int frames = 7;
  bool half = false;
  int center = 3;
  std::string_view output = "output";
};

// Refused: ModelUnreadable (malformed protobuf, no graph), FieldMissing (no input input, no output output at
// half size), FormatUnsupported (input of rank other than 4, with free channels or channels that do not
// divide into frames, name already taken), FieldOutOfRange (frames < 2, center outside the images).
std::expected<std::vector<std::byte>, Refusal> with_frame_inputs(std::span<const std::byte> model,
                                                                 const FrameSplit& split);
inline std::expected<std::vector<std::byte>, Refusal> with_frame_inputs(std::span<const std::byte> model,
                                                                        std::string_view input, int frames) {
  return with_frame_inputs(model, FrameSplit{.input = input, .frames = frames});
}

}  // namespace kirari::onnx
