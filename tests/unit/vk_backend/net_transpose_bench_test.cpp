// Hidden bench of the 4 × 4 ConvTransposes with stride 2 (last layer of an IFBlock of RIFE or DistilDRBA: C →
// 52 channels, then PixelShuffle 2) on a target without cooperative matrices: the generic gather
// (net_conv_transpose), the rewrite as one Conv per phase (lower/pass_transpose.cpp) and the single 3 × 3
// Conv with 4 × 52 channels (fused DepthToSpace). Each Conv takes the autotuner's best candidate, the whole
// program is timed by its timestamps and its output compared with the interpreter. On request only:
// "kirari_vk_backend_tests "[.transposed_bench]"".
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

namespace kirari::gpu::vk::test {
namespace {

namespace lw = kirari::lower;
using lw::test::attr_ints;
using lw::test::ModelBuilder;

constexpr std::int64_t kOut = 52;  // 4 × 13: flow, mask and channels of the next block
constexpr std::uint32_t kWarmup = 3;
constexpr std::uint32_t kTimedRuns = 9;

// 3 × 3 Conv C → C and Relu (the transposed conv's input is an activation in Nhwc16, as in the block), 4 × 4
// ConvTranspose with stride 2, PixelShuffle 2.
ModelBuilder ifblock_tail(std::int64_t c, std::int64_t h, std::int64_t w, bool half) {
  ModelBuilder m;
  const std::int32_t type = half ? lw::onnx::kFloat16 : lw::onnx::kFloat;
  m.input("x", {1, c, h, w}, type);
  add_weight(m, "w0", {c, c, 3, 3}, half, 71, 0.05F);
  add_weight(m, "b0", {c}, half, 72);
  add_weight(m, "wt", {c, kOut, 4, 4}, half, 73, 0.05F);
  add_weight(m, "bt", {kOut}, half, 74);
  m.node("Conv", {"x", "w0", "b0"}, {"c0"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c0"}, {"r0"});
  m.node("ConvTranspose", {"r0", "wt", "bt"}, {"t"},
         {attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})});
  m.node("DepthToSpace", {"t"}, {"y"}, {lw::test::attr_int("blocksize", 2)}).output("y", type);
  return m;
}

struct Way {
  std::string name;
  lw::OptimizeOptions options;
};

// The program with the autotuner's best choices, its output checked, then the median of the sum of its
// dispatches; the per-node detail is written.
double timed(NetRig& rig, const DeviceProfile& profile, lw::Graph graph, const std::string& scope) {
  // Full: without a table or mode, the autotuner returns the default candidate without measuring anything
  // (TuneMode::Tables). 24 warm-up passes, like TunerOptions: fewer let the card measure at low frequency.
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 5, .repeats = 1, .mode = net::TuneMode::Full}, {});
  std::vector<net::KernelChoice> choices;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(net::candidates(graph, k, rig.target));
    choices.push_back(options.size() > 1 ? require_value(tuner.choose(graph, k, options, scope))
                                         : options[0]);
  }
  for (const std::string& line : tuner.decisions()) std::cout << "  " << line << '\n';
  const lw::Tensor& x = graph.tensors[graph.inputs[0]];
  const std::vector<lw::NamedValue> inputs{{"x", test_values(x.type, x.dims, 75)}};
  check_graph(rig, graph, inputs, {.rtol = 2e-2F, .atol = 1e-2F}, choices);

  net::Program program = require_value(net::lower(graph, choices, rig.target));
  auto engine = require_value(net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph,
                                                     std::move(program), {.profile_dispatches = true}));
  if (!engine->profiling()) SKIP("no timestamps on " << rig.context->caps().device_name);
  Buffer input =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->input_bytes(0), MemoryUse::Device));
  Buffer output =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), MemoryUse::Device));
  const BufferView in_view = input.view();
  const BufferView out_view = output.view();
  Recording* recording = require_value(engine->recording({&in_view, 1}, {&out_view, 1}));
  const auto run = [&] {
    require_ok(rig.context->submit(*recording));
    require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(60)));
    require_ok(engine->collect_profile(*recording));
  };
  for (std::uint32_t k = 0; k < kWarmup; ++k) run();
  engine->clear_profile();
  for (std::uint32_t k = 0; k < kTimedRuns; ++k) run();
  std::cout << net::format_node_profile(engine->node_profile()) << '\n';
  return engine->profile_report().total_ms;
}

}  // namespace

TEST_CASE("Bench: IFBlock ConvTranspose without cooperative matrices", "[.transposed_bench]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  rig.target.matrix_first = false;
  DeviceProfile profile = profile_device(*rig.context);
  profile.target = rig.target;
  const std::vector<Way> ways{
      {"gather", {}},
      {"phases", {.transpose_conv_channels = 256, .transpose_phases = true}},
      {"conv unique", {.transpose_conv_channels = 1024}},
  };
  // The last one in float: RIFE's blocks kept in FP32 (net/build.cpp), where Winograd is not offered.
  struct Shape {
    std::int64_t c, h, w;
    bool half = true;
  };
  for (const Shape s : {Shape{96, 34, 60}, Shape{128, 34, 60}, Shape{192, 34, 60}, Shape{128, 68, 120},
                        Shape{128, 34, 60, false}}) {
    std::cout << std::format("\n== C {} → {}, {} × {}, {}, {} ==\n", s.c, kOut, s.h, s.w,
                             s.half ? "float16" : "float", rig.context->caps().device_name);
    for (const Way& way : ways) {
      lw::Graph graph = require_value(lw::load_onnx(ifblock_tail(s.c, s.h, s.w, s.half).bytes()));
      require_ok(lw::infer_shapes(graph));
      (void)require_value(lw::optimize(graph, way.options));
      std::cout << std::format("-- {}: {} nodes\n", way.name, graph.nodes.size());
      const double ms = timed(rig, profile, std::move(graph),
                              std::format("bench|{}|{}x{}x{}|{}", way.name, s.c, s.h, s.w, s.half));
      std::cout << std::format("-- {}: {:.3f} ms (sum of the dispatches, median of {})\n", way.name, ms,
                               kTimedRuns);
    }
  }
}

// Each candidate (direct, Winograd, in float and in packed fp16) of a C → C 3 × 3 after a 1 × 1, from the
// large grids of SPAN and TemporalFix to the small ones of RIFE, then of the single Conv of a transposed conv
// C → 4 × 52: the autotuner's medians, node alone (the deduced rule without matrices, tune/deduced.cpp).
TEST_CASE("Bench: candidates of a 3 × 3 without cooperative matrices", "[.wino_tiles_bench]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  rig.target.matrix_first = false;
  DeviceProfile profile = profile_device(*rig.context);
  profile.target = rig.target;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 7, .repeats = 1}, {});
  const auto bench = [&](const lw::Graph& graph, std::size_t node, const std::string& title) {
    std::cout << "\n== " << title << ", " << rig.context->caps().device_name << " ==\n";
    for (const net::KernelChoice& c : require_value(net::candidates(graph, node, rig.target))) {
      const net::Measured m = require_value(tuner.measure(graph, node, c));
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      std::cout << std::format("{:<22} {:<10} {:>10.1f} ± {:.1f} µs  {:016x}\n", c.variant, tuning,
                               m.median_us, m.spread_us, fingerprint(measured_output(graph, node, m)));
    }
  };
  struct Square {
    std::int64_t c, h, w;
  };
  for (const Square s :
       {Square{64, 540, 960}, Square{32, 540, 960}, Square{64, 136, 240}, Square{128, 68, 120}}) {
    ModelBuilder m;
    m.input("x", {1, 3, s.h, s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.c, 3, 1, 1}, true, 91);
    add_weight(m, "w1", {s.c, s.c, 3, 3}, true, 92, 0.05F);
    add_weight(m, "w2", {3, s.c, 1, 1}, true, 93);
    // A 1 × 1 behind: the 3 × 3 writes an internal activation in Nhwc16, as in a network.
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c1"}, {"r1"});
    m.node("Conv", {"r1", "w2"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    bench(graph, 1, std::format("3 × 3 {} → {}, {} × {}", s.c, s.c, s.h, s.w));
  }
  // SPAN's 1 × 1: the end-of-block Conv on the concatenation (256 → 64) and a gate (64 → 64).
  struct Pointwise {
    std::int64_t cin, cout, h, w;
  };
  for (const Pointwise s : {Pointwise{256, 64, 540, 960}, Pointwise{64, 64, 540, 960}}) {
    ModelBuilder m;
    m.input("x", {1, 3, s.h, s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.cin, 3, 1, 1}, true, 94);
    add_weight(m, "w1", {s.cout, s.cin, 1, 1}, true, 95, 0.05F);
    add_weight(m, "w2", {3, s.cout, 1, 1}, true, 96);
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w1"}, {"c1"}).node("Relu", {"c1"}, {"r1"});
    m.node("Conv", {"r1", "w2"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    bench(graph, 1, std::format("1 × 1 {} → {}, {} × {}", s.cin, s.cout, s.h, s.w));
  }
  lw::Graph graph = require_value(lw::load_onnx(ifblock_tail(128, 34, 60, true).bytes()));
  require_ok(lw::infer_shapes(graph));
  (void)require_value(lw::optimize(graph, {.transpose_conv_channels = 256}));
  bench(graph, 1, "transposed 128 → 4 × 52 as a single Conv, 34 × 60");
}

}  // namespace kirari::gpu::vk::test

namespace kirari::gpu::vk::test {

// Each candidate of a C → C 3 × 3 on cooperative matrices, from the small grids of DistilDRBA (17 × 30, 192
// channels, in its coarsest block) to the large ones of SPAN, with the bodies of RIFE 4.25's blocks at 1080p
// (192 and 128 channels at 60 × 34, 96 at 120 × 68, 64 at 240 × 136, 32 at 480 × 272): the autotuner's
// medians, node alone, the player's default recipes (twins with weights by tiles included). "lecteur" marks
// what the player takes without a table or cache (deduced choice, then the lowering trial) under the checked
// strict gate (RIFE, DistilDRBA, TemporalFix: float sums, without cN_wino first), "span" outside it.
TEST_CASE("Bench: candidates of a 3 × 3 on cooperative matrices", "[.coopmat_grids_bench]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.matrix_units) SKIP("no cooperative matrices");
  DeviceProfile profile = profile_device(*rig.context);
  take_lowering_recipes(profile);
  (void)take_f16_dot2(profile, rig.context->caps().enabled.mixed_float_dot);
  (void)take_resident(profile, rig.context->caps().subgroup_shuffle);
  (void)take_lane_wino(profile);
  (void)take_matrix_wino(profile);
  rig.target = profile.target;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 7, .repeats = 1}, {});
  // Like Autotuner::default_choice, the check assumed to pass.
  const auto played = [&](std::span<const net::KernelChoice> all, std::uint64_t pixels, std::uint32_t c,
                          bool strict) {
    std::vector<net::KernelChoice> kept;
    for (const net::KernelChoice& k : all)
      if (!strict || !net::low_precision(k) || k.variant == "coopmat_acc16") kept.push_back(k);
    const net::Target tried = net::lowering_recipe_target(rig.target, {.strict = strict, .verify = true});
    return net::recipe_choice(tried, net::deduced_choice(rig.target, kept, pixels, c, c), kept, pixels);
  };
  struct Square {
    std::int64_t c, h, w;
  };
  for (const Square s : {Square{192, 17, 30}, Square{192, 34, 60}, Square{128, 34, 60}, Square{96, 68, 120},
                         Square{64, 136, 240}, Square{32, 272, 480}, Square{64, 540, 960}}) {
    ModelBuilder m;
    m.input("x", {1, 3, s.h, s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.c, 3, 1, 1}, true, 91);
    add_weight(m, "w1", {s.c, s.c, 3, 3}, true, 92, 0.05F);
    add_weight(m, "w2", {3, s.c, 1, 1}, true, 93);
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c1"}, {"r1"});
    m.node("Conv", {"r1", "w2"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    std::cout << std::format("\n== 3 × 3 {} → {}, {} × {}, {} ==\n", s.c, s.c, s.h, s.w,
                             rig.context->caps().device_name);
    const std::vector<net::KernelChoice> all = require_value(net::candidates(graph, 1, rig.target));
    const auto pixels = static_cast<std::uint64_t>(s.h * s.w);
    const auto channels = static_cast<std::uint32_t>(s.c);
    const net::KernelChoice strict = played(all, pixels, channels, true);
    const net::KernelChoice loose = played(all, pixels, channels, false);
    // The difference to the direct kernel, relative to its largest output: a time is only worth something for
    // a correct output.
    const auto direct = std::ranges::find(all, std::string("direct"), &net::KernelChoice::variant);
    REQUIRE(direct != all.end());
    const std::vector<float> truth =
        measured_output(graph, 1, require_value(tuner.measure(graph, 1, *direct)));
    float peak = 0.0F;
    for (const float v : truth) peak = std::max(peak, std::abs(v));
    for (const net::KernelChoice& c : all) {
      const net::Measured r = require_value(tuner.measure(graph, 1, c));
      const std::vector<float> got = measured_output(graph, 1, r);
      float worst = got.size() == truth.size() ? 0.0F : std::numeric_limits<float>::infinity();
      for (std::size_t i = 0; i < truth.size() && i < got.size(); ++i)
        worst = std::max(worst, std::abs(got[i] - truth[i]));
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      std::cout << std::format("{:<26} {:<22} {:>9.1f} ± {:.1f} µs  deviation {:.2e}{}{}\n", c.variant,
                               tuning, r.median_us, r.spread_us, peak > 0.0F ? worst / peak : worst,
                               c == strict ? "  player" : "", c == loose ? "  span" : "");
    }
  }
}

}  // namespace kirari::gpu::vk::test

namespace kirari::gpu::vk::test {

// Each candidate of DistilDRBA's block heads at 1080p: a 3 × 3 with stride 2 that reads the graph's input
// (NCHW, written by the glues): 109 → 48 at 272 × 480 (block 2), 109 → 64 at 136 × 240 (block 1).
TEST_CASE("Bench: DistilDRBA block heads", "[.drba_heads_bench]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = profile_device(*rig.context);
  profile.target = rig.target;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 7, .repeats = 1}, {});
  struct Head {
    std::int64_t cout, h, w;
  };
  for (const Head s : {Head{48, 272, 480}, Head{64, 136, 240}}) {
    ModelBuilder m;
    m.input("x", {1, 109, s.h, s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.cout, 109, 3, 3}, true, 97, 0.05F);
    add_weight(m, "w1", {3, s.cout, 1, 1}, true, 98);
    m.node("Conv", {"x", "w0"}, {"c0"}, {attr_ints("pads", {1, 1, 1, 1}), attr_ints("strides", {2, 2})})
        .node("Relu", {"c0"}, {"r0"});
    m.node("Conv", {"r0", "w1"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    std::cout << std::format("\n== 3 × 3 stride 2, 109 → {}, output {} × {} ==\n", s.cout, s.h / 2, s.w / 2);
    for (const net::KernelChoice& c : require_value(net::candidates(graph, 0, rig.target))) {
      const net::Measured r = require_value(tuner.measure(graph, 0, c));
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      std::cout << std::format("{:<26} {:<22} {:>9.1f} ± {:.1f} µs\n", c.variant, tuning, r.median_us,
                               r.spread_us);
    }
  }
}

}  // namespace kirari::gpu::vk::test
