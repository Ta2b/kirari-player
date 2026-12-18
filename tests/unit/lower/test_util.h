// Shared tools of the lower tests: loading a built model, deterministic data, execution and comparison.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lower/graph.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "lower/shape.h"
#include "onnx_builder.h"

namespace kirari::lower::test {

// Loads the model and infers its shapes; the test fails on a refusal.
inline Graph build(const ModelBuilder& model, const std::vector<InputShape>& shapes = {}) {
  auto graph = load_onnx(model.bytes());
  if (graph) {
    if (auto ok = infer_shapes(*graph, shapes); !ok) graph = std::unexpected(ok.error());
  }
  if (!graph) FAIL("refusal " << kirari::name(graph.error().code) << ": " << graph.error().detail);
  return std::move(*graph);
}

// Refusal expected at load or at shape inference.
inline Refusal refusal(const ModelBuilder& model, const std::vector<InputShape>& shapes = {}) {
  auto graph = load_onnx(model.bytes());
  if (!graph) return graph.error();
  auto ok = infer_shapes(*graph, shapes);
  if (ok) FAIL("refusal expected");
  return ok.error();
}

// Deterministic sequence in [lo, hi[: fractional part of (k + seed) φ.
inline std::vector<float> sequence(std::size_t count, float lo = -1.0F, float hi = 1.0F,
                                   std::size_t seed = 0) {
  std::vector<float> out(count);
  for (std::size_t k = 0; k < count; ++k) {
    double whole = 0.0;
    const double frac = std::modf(static_cast<double>(k + seed) * 0.6180339887498949, &whole);
    out[k] = lo + ((hi - lo) * static_cast<float>(frac));
  }
  return out;
}

inline std::size_t count_of(const Dims& dims) {
  std::size_t n = 1;
  for (const std::int64_t d : dims) n *= static_cast<std::size_t>(d);
  return n;
}

inline Value floats(Dims dims, std::vector<float> values, DataType type = DataType::F32) {
  return Value{.type = type, .dims = std::move(dims), .f = std::move(values)};
}

inline Value random_floats(const Dims& dims, std::size_t seed = 0, float lo = -1.0F, float hi = 1.0F) {
  return floats(dims, sequence(count_of(dims), lo, hi, seed));
}

// Executes the graph and returns its outputs; the test fails on a refusal.
inline std::vector<NamedValue> execute(const Graph& graph, const std::vector<NamedValue>& inputs) {
  auto outputs = run(graph, inputs);
  if (!outputs) FAIL("refusal " << kirari::name(outputs.error().code) << ": " << outputs.error().detail);
  return std::move(*outputs);
}

inline Value execute1(const Graph& graph, const std::vector<NamedValue>& inputs) {
  std::vector<NamedValue> outputs = execute(graph, inputs);
  REQUIRE(outputs.size() == 1);
  return std::move(outputs[0].value);
}

inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  REQUIRE(a.size() == b.size());
  // A NaN on one side only is an infinite gap; std::max would ignore it otherwise.
  float worst = 0.0F;
  for (std::size_t k = 0; k < a.size(); ++k) {
    if (std::isnan(a[k]) && std::isnan(b[k])) continue;
    const float diff = std::abs(a[k] - b[k]);
    worst = std::isnan(diff) ? std::numeric_limits<float>::infinity() : std::max(worst, diff);
  }
  return worst;
}

inline std::size_t count_ops(const Graph& graph, OpKind op) {
  return static_cast<std::size_t>(
      std::ranges::count_if(graph.nodes, [&](const Node& n) { return n.op == op; }));
}

}  // namespace kirari::lower::test
