// kirari_onnx_info: loads an ONNX model into the IR and prints operators, shapes and memory, before and after
// the passes. --run runs the interpreter on a deterministic input (and --dump writes the first output as raw
// float32), to compare with another implementation. --vulkan describes the graph that the Vulkan engine
// lowers: the same prepare_graph, passes specific to the engine included. With --run, the folding of Casts
// between floats is left out: the interpreter does not run the folded graph.
#include <charconv>
#include <cmath>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/program.h"
#include "kernels/ref/half.h"
#include "lower/describe.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "lower/memory_plan.h"
#include "lower/passes.h"
#include "lower/shape.h"

namespace {

using namespace kirari::lower;

constexpr std::string_view kUsage =
    "usage: kirari_onnx_info <model.onnx> [--input name=1x3x720x1280]... [--nodes] [--no-passes]\n"
    "                      [--vulkan] [--matrices] [--fp32] [--run] [--dump output.f32]\n"
    "  --vulkan   : the Vulkan engine's graph (prepare_graph), in float16 where the model is\n"
    "  --matrices : with --vulkan, as a device with cooperative matrices (ConvTranspose rewritten)\n"
    "  --fp32     : with --vulkan, every tensor in float\n";

struct Options {
  std::string model;
  std::vector<InputShape> shapes;
  bool nodes = false;
  bool passes = true;
  bool run = false;
  bool vulkan = false;
  bool matrices = false;
  bool fp32 = false;
  std::string dump;
};

bool parse_dims(std::string_view text, Dims& dims) {
  while (!text.empty()) {
    const std::size_t cut = text.find('x');
    const std::string_view part = text.substr(0, cut);
    std::int64_t value = 0;
    const auto [end, error] = std::from_chars(part.data(), part.data() + part.size(), value);
    if (error != std::errc{} || end != part.data() + part.size()) return false;
    dims.push_back(value);
    text = cut == std::string_view::npos ? std::string_view{} : text.substr(cut + 1);
  }
  return !dims.empty();
}

bool parse_args(std::span<char*> args, Options& options) {
  for (std::size_t k = 1; k < args.size(); ++k) {
    const std::string_view arg = args[k];
    if (arg == "--nodes") {
      options.nodes = true;
    } else if (arg == "--no-passes") {
      options.passes = false;
    } else if (arg == "--run") {
      options.run = true;
    } else if (arg == "--vulkan") {
      options.vulkan = true;
    } else if (arg == "--matrices") {
      options.matrices = true;
    } else if (arg == "--fp32") {
      options.fp32 = true;
    } else if ((arg == "--input" || arg == "--dump") && k + 1 < args.size()) {
      const std::string_view value = args[++k];
      if (arg == "--dump") {
        options.dump = value;
        options.run = true;
        continue;
      }
      const std::size_t eq = value.find('=');
      InputShape shape{.name = std::string(value.substr(0, eq))};
      if (eq == std::string_view::npos || !parse_dims(value.substr(eq + 1), shape.dims)) return false;
      options.shapes.push_back(std::move(shape));
    } else if (options.model.empty() && !arg.starts_with("--")) {
      options.model = arg;
    } else {
      return false;
    }
  }
  if ((options.matrices || options.fp32) && !options.vulkan) return false;
  return !options.model.empty() && (options.passes || !options.vulkan);
}

// Input reproducible elsewhere: value k = fractional part of k φ, in double.
Value deterministic_input(const Tensor& tensor) {
  Value value = make_value(tensor.type, tensor.dims);
  for (std::size_t k = 0; k < value.f.size(); ++k) {
    double whole = 0.0;
    const auto f = static_cast<float>(std::modf(static_cast<double>(k) * 0.6180339887498949, &whole));
    value.f[k] = tensor.type == DataType::F16 ? kirari::kernels::ref::round_to_half(f) : f;
  }
  return value;
}

int refused(const kirari::Refusal& refusal) {
  std::cerr << std::format("refusal {}: {}\n", kirari::name(refusal.code), refusal.detail);
  return 1;
}

int run_graph(const Graph& graph, const Options& options) {
  std::vector<NamedValue> inputs;
  for (const TensorId id : graph.inputs) {
    const Tensor& tensor = graph.tensors[id];
    if (tensor.type == DataType::I64) {
      std::cerr << std::format("--run: integer input {} not supported\n", tensor.name);
      return 1;
    }
    inputs.push_back({.name = tensor.name, .value = deterministic_input(tensor)});
  }
  auto outputs = run(graph, inputs);
  if (!outputs) return refused(outputs.error());
  std::cout << "Run (FP32 interpreter)\n";
  for (const NamedValue& out : *outputs) {
    const std::vector<float>& f = out.value.f;
    double sum = 0.0;
    float lo = f.empty() ? 0.0F : f[0];
    float hi = lo;
    for (const float v : f) {
      sum += v;
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
    std::cout << std::format("  {} {}: min {:.6f}, max {:.6f}, mean {:.6f}\n", out.name,
                             format_dims(out.value.dims), lo, hi,
                             f.empty() ? 0.0 : sum / static_cast<double>(f.size()));
  }
  if (!options.dump.empty() && !outputs->empty()) {
    const Value& first = outputs->front().value;
    if (first.type == DataType::I64) {
      std::cerr << std::format("--dump: integer output {} not supported\n", outputs->front().name);
      return 1;
    }
    std::ofstream file(kirari::core::path_from_utf8(options.dump), std::ios::binary);
    const std::vector<float>& f = first.f;
    file.write(reinterpret_cast<const char*>(f.data()),
               static_cast<std::streamsize>(f.size() * sizeof(float)));
    if (!file) {
      std::cerr << std::format("cannot write: {}\n", options.dump);
      return 1;
    }
  }
  return 0;
}

// The passes common to all engines, those of the interpreter.
std::expected<void, kirari::Refusal> generic_passes(Graph& graph) {
  // Like the Vulkan engine (net/build.cpp): the grid of the GridSamples and GMFlow's sums of positions in
  // float before the passes.
  if (const int grid = promote_grid_chains(graph); grid > 0)
    std::cout << std::format("GridSample grids: {} tensors moved to float\n", grid);
  if (const int sums = promote_position_sums(graph); sums > 0)
    std::cout << std::format("Sums of positions: {} tensors moved to float\n", sums);
  auto stats = optimize(graph);
  if (!stats) return std::unexpected(stats.error());
  std::cout << "Passes\n" << describe_stats(*stats);
  std::cout << std::format("After the passes: {} nodes\n  {}\n", graph.nodes.size(), describe_ops(graph));
  return {};
}

// The Vulkan engine's passes, the same as prepare_graph after shape inference.
std::expected<void, kirari::Refusal> vulkan_passes(Graph& graph, const Options& options) {
  namespace net = kirari::gpu::vk::net;
  const net::Target target{.f16_storage = true, .matrix_units = options.matrices};
  // The interpreter requires equal types in binary operators, which the folding of Casts between floats
  // (typed kernels of the engine) no longer respects. With --run, the graph therefore keeps its Casts: it
  // runs as the engine would read it, except for the Cast folding.
  const bool fold_casts = !options.run;
  if (auto done = net::engine_passes(graph, options.model, !options.fp32, target, fold_casts); !done)
    return done;
  if (!fold_casts)
    std::cout << "Casts between floats kept (--run: the interpreter does not read the folded graph)\n";
  std::cout << std::format("After the Vulkan preparation ({}, {}): {} nodes\n  {}\n",
                           options.matrices ? "cooperative matrices" : "without matrices",
                           options.fp32 ? "float" : "the model's float16", graph.nodes.size(),
                           describe_ops(graph));
  return {};
}

int report(const Options& options) {
  auto graph = load_onnx_file(kirari::core::path_from_utf8(options.model));
  if (!graph) return refused(graph.error());
  std::cout << std::format("Model {} — opset {}, {} tensors\n", options.model, graph->opset,
                           graph->tensors.size());
  std::cout << describe_interface(*graph);
  std::cout << std::format("Before the passes: {} nodes\n  {}\n", graph->nodes.size(), describe_ops(*graph));
  // The shapes come after the interface: a dynamic input is read there before the refusal.
  if (auto shapes = infer_shapes(*graph, options.shapes); !shapes) return refused(shapes.error());
  std::cout << "After shape inference\n" << describe_interface(*graph);

  if (options.vulkan) {
    if (auto done = vulkan_passes(*graph, options); !done) return refused(done.error());
  } else if (options.passes) {
    if (auto done = generic_passes(*graph); !done) return refused(done.error());
  }
  if (options.nodes) std::cout << "Nodes\n" << describe_nodes(*graph);
  auto plan = plan_memory(*graph);
  if (!plan) return refused(plan.error());
  std::cout << "Memory\n" << describe_memory(*plan);
  return options.run ? run_graph(*graph, options) : 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_args(std::span(argv, static_cast<std::size_t>(argc)), options)) {
    std::cerr << kUsage;
    return 2;
  }
  // Nothing in the IR throws; only a lack of memory can still happen here.
  try {
    return report(options);
  } catch (const std::exception& error) {
    std::cerr << std::format("error: {}\n", error.what());
    return 1;
  }
}
