// Independent reference of the fused engine tests: the whole model played by lower's interpreter, in float,
// without any Vulkan kernel. The whole network under Vulkan shares its kernels and its precision choices with
// the fused engine: an error common to both would not show against it.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/image.h"
#include "kernels/ref/half.h"
#include "kernels/ref/warp.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "lower/shape.h"

namespace kirari::gpu::vk::test {

// The first planes of the output of the onnx model (one input per element of inputs, in the model's order,
// each of h × w), computed by the interpreter. The float16 inputs are rounded like a backend tensor.
inline std::vector<kernels::PlaneF> interpreter_planes(
    const std::filesystem::path& onnx, const std::vector<std::vector<kernels::PlaneF>>& inputs, int h, int w,
    std::size_t planes) {
  auto graph = kirari::lower::load_onnx_file(onnx);
  REQUIRE(graph);
  REQUIRE(graph->inputs.size() == inputs.size());
  std::vector<kirari::lower::InputShape> shapes;
  std::vector<kirari::lower::NamedValue> values;
  for (std::size_t k = 0; k < inputs.size(); ++k) {
    const kirari::lower::Tensor& tensor = graph->tensors[graph->inputs[k]];
    const kirari::lower::Dims dims{1, static_cast<std::int64_t>(inputs[k].size()), h, w};
    shapes.push_back({.name = tensor.name, .dims = dims});
    kirari::lower::Value value = kirari::lower::make_value(tensor.type, dims);
    std::size_t at = 0;
    for (const kernels::PlaneF& plane : inputs[k]) {
      for (const float v : plane.data)
        value.f[at++] = tensor.type == kirari::lower::DataType::F16 ? kernels::ref::round_to_half(v) : v;
    }
    values.push_back({.name = tensor.name, .value = std::move(value)});
  }
  REQUIRE(kirari::lower::infer_shapes(*graph, shapes));
  auto outputs = kirari::lower::run(*graph, values);
  REQUIRE(outputs);
  const std::vector<float>& f = outputs->front().value.f;
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  REQUIRE(f.size() >= planes * area);
  std::vector<kernels::PlaneF> out;
  for (std::size_t c = 0; c < planes; ++c) {
    kernels::PlaneF plane(w, h, 0.0F);
    for (std::size_t i = 0; i < area; ++i) plane.data[i] = f[(c * area) + i];
    out.push_back(std::move(plane));
  }
  return out;
}

// PSNR, in dB, of got against want on values in [0, 1]; 200 for identical planes.
inline double planes_psnr(const std::vector<kernels::PlaneF>& got, const std::vector<kernels::PlaneF>& want) {
  double square = 0.0;
  std::size_t count = 0;
  for (std::size_t c = 0; c < want.size(); ++c) {
    for (std::size_t i = 0; i < want[c].data.size(); ++i) {
      const double d = static_cast<double>(got[c].data[i]) - static_cast<double>(want[c].data[i]);
      square += d * d;
      ++count;
    }
  }
  if (square == 0.0) return 200.0;
  return 10.0 * std::log10(static_cast<double>(count) / square);
}

// The image that a motion gives: a warped by flow 0-1 and weighted by the mask, b by flow 2-3 (the final warp
// that the chain redoes after SPAN, kernels/ref/warp.h). Judges a motion variant against the whole network's
// image: a zero flow, one with the opposite sign, with permuted channels, or a wrong mask show there, which
// the bound |flow| < 64 did not see. at_instant: the motion is the instant's.
inline std::vector<kernels::PlaneF> motion_image(const std::vector<kernels::PlaneF>& a,
                                                 const std::vector<kernels::PlaneF>& b,
                                                 const std::vector<kernels::PlaneF>& flow,
                                                 const kernels::PlaneF& mask, bool at_instant) {
  REQUIRE(a.size() == 3);
  REQUIRE(b.size() == 3);
  REQUIRE(flow.size() == 4);
  kernels::RgbImage first;
  kernels::RgbImage second;
  for (std::size_t c = 0; c < 3; ++c) {
    first.planes[c] = a[c];
    second.planes[c] = b[c];
  }
  const kernels::ref::Motion motion{
      .flow = {flow[0], flow[1], flow[2], flow[3]},
      .mask = mask,
      .area = kernels::Window{.x = 0, .y = 0, .width = mask.width, .height = mask.height},
      .at_instant = at_instant};
  const auto out = kernels::ref::warp_blend(first, second, motion);
  REQUIRE(out);
  return {out->planes.begin(), out->planes.end()};
}

}  // namespace kirari::gpu::vk::test
