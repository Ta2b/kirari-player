// End-to-end test of the native INT8-in-VRAM Vulkan path:
// net_quantize_i8 -> net_conv_window_i8_emulated (I8->I8 and I8->F16) -> net_dequantize_i8 vs lower::run().
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_window_i8.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "kirari_vk_backend_tests_spirv.h"
#include "lower/graph.h"
#include "lower/interpreter.h"
#include "lower/ir.h"
#include "lower/passes.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::ConvAttrs;
using kirari::lower::DataType;
using kirari::lower::Dims;
using kirari::lower::Graph;
using kirari::lower::Layout;
using kirari::lower::Node;
using kirari::lower::OpKind;
using kirari::lower::Tensor;
using kirari::lower::TensorId;
using kirari::lower::TensorKind;
using kirari::lower::Value;

namespace {

TensorId const_f32(Graph& g, std::string name, Dims dims, std::vector<float> vals) {
  Value val{.type = DataType::F32, .dims = dims, .f = std::move(vals)};
  return kirari::lower::add_tensor(g, Tensor{.name = std::move(name),
                                             .kind = TensorKind::Constant,
                                             .type = DataType::F32,
                                             .dims = std::move(dims),
                                             .known = true,
                                             .value = std::move(val)});
}

TensorId const_i8(Graph& g, std::string name, Dims dims, std::vector<std::int64_t> vals) {
  Value val{.type = DataType::I8, .dims = dims, .i = std::move(vals)};
  return kirari::lower::add_tensor(g, Tensor{.name = std::move(name),
                                             .kind = TensorKind::Constant,
                                             .type = DataType::I8,
                                             .dims = std::move(dims),
                                             .known = true,
                                             .value = std::move(val)});
}

TensorId act(Graph& g, std::string name, DataType type, Dims dims) {
  return kirari::lower::add_tensor(g, Tensor{.name = std::move(name),
                                             .kind = TensorKind::Activation,
                                             .type = type,
                                             .dims = std::move(dims),
                                             .known = true,
                                             .layout = Layout::Nhwc16});
}

void run_int8_conv_case(bool out_i8, bool emulated) {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (emulated) {
    rig.target.matrix_i8_columns = true;
  } else if (!rig.target.matrix_i8_columns) {
    SKIP("Device does not advertise hardware s8->s32 cooperative matrices");
  }

  constexpr std::int64_t kC = 16, kH = 4, kW = 18;
  constexpr float kInScale = 0.02F;
  constexpr float kOutScale = 0.05F;
  const Dims img{1, kC, kH, kW};

  Graph g;
  const TensorId x = kirari::lower::add_tensor(g, Tensor{.name = "x",
                                                         .kind = TensorKind::Input,
                                                         .type = DataType::F32,
                                                         .dims = img,
                                                         .known = true,
                                                         .layout = Layout::Nhwc16});
  g.inputs.push_back(x);

  const TensorId sx = const_f32(g, "sx", {1}, {kInScale});
  const TensorId zx = const_i8(g, "zx", {1}, {0});
  const TensorId qx = act(g, "qx", DataType::I8, img);
  const TensorId dqx = act(g, "dqx", DataType::F32, img);
  g.nodes.push_back(Node{.name = "q_in", .op = OpKind::QuantizeLinear, .attrs = kirari::lower::NoAttrs{},
                         .inputs = {x, sx, zx}, .outputs = {qx}});
  g.nodes.push_back(Node{.name = "dq_in", .op = OpKind::DequantizeLinear, .attrs = kirari::lower::NoAttrs{},
                         .inputs = {qx, sx, zx}, .outputs = {dqx}});

  std::vector<float> w_vals(static_cast<std::size_t>(kC * kC * 3 * 3), 0.0F);
  for (std::size_t i = 0; i < w_vals.size(); ++i)
    w_vals[i] = static_cast<float>(static_cast<int>((i * 7 + 3) % 19) - 9) * 0.01F;
  const TensorId w = const_f32(g, "w", {kC, kC, 3, 3}, std::move(w_vals));
  std::vector<float> b_vals(static_cast<std::size_t>(kC), 0.0F);
  for (std::size_t c = 0; c < kC; ++c) b_vals[c] = (static_cast<float>(c) - 7.5F) * 0.02F;
  const TensorId b = const_f32(g, "b", {kC}, std::move(b_vals));

  const TensorId y_raw = act(g, "y_raw", DataType::F32, img);
  g.nodes.push_back(Node{.name = "conv0",
                         .op = OpKind::Conv,
                         .attrs = ConvAttrs{.kernel = {3, 3}, .strides = {1, 1}, .dilations = {1, 1},
                                            .pads = {1, 1, 1, 1}, .group = 1,
                                            .epilogue = {.act = kirari::lower::Activation::Relu}},
                         .inputs = {dqx, w, b},
                         .outputs = {y_raw}});

  if (out_i8) {
    const TensorId sy = const_f32(g, "sy", {1}, {kOutScale});
    const TensorId zy = const_i8(g, "zy", {1}, {0});
    const TensorId qy = act(g, "qy", DataType::I8, img);
    const TensorId dqy = act(g, "dqy", DataType::F32, img);
    g.nodes.push_back(Node{.name = "q_out", .op = OpKind::QuantizeLinear, .attrs = kirari::lower::NoAttrs{},
                           .inputs = {y_raw, sy, zy}, .outputs = {qy}});
    g.nodes.push_back(Node{.name = "dq_out", .op = OpKind::DequantizeLinear, .attrs = kirari::lower::NoAttrs{},
                           .inputs = {qy, sy, zy}, .outputs = {dqy}});
    g.outputs.push_back(dqy);
  } else {
    g.outputs.push_back(y_raw);
  }

  REQUIRE(kirari::lower::fuse_int8_convs(g) >= 1);
  if (!out_i8) {
    // Set output to F16 to exercise I8 -> F16 epilogue path.
    g.tensors[g.nodes[1].outputs[0]].type = DataType::F16;
  }
  require_ok(kirari::lower::validate(g));

  std::vector<float> in_vals(static_cast<std::size_t>(kC * kH * kW));
  for (std::size_t i = 0; i < in_vals.size(); ++i)
    in_vals[i] = static_cast<float>(static_cast<int>((i * 11 + 5) % 41) - 20) * 0.03F;
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", Value{.type = DataType::F32, .dims = img, .f = in_vals}}};

  const auto choices = require_value(vk::net::default_choices(g, rig.target));
  REQUIRE(choices[1].variant == vk::net::detail::kWindowI8);
  auto program = require_value(vk::net::lower(g, choices, rig.target));

  if (emulated) {
    for (vk::net::Dispatch& d : program.dispatches) {
      if (d.shader != "net_conv_window_i8") continue;
      d.subgroup = 0;
      (void)require_value(rig.pipelines->get({.shader = d.shader,
                                              .constants = d.constants,
                                              .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                              .push_bytes = static_cast<std::uint32_t>(4 * d.push.size()),
                                              .spirv = spirv::words("net_conv_window_i8_emulated")}));
    }
  }

  // The device reads the Nhwc16 input as stored (16 channels: plain NHWC); the reference reads NCHW.
  std::vector<float> in_nhwc(in_vals.size());
  for (std::int64_t c = 0; c < kC; ++c)
    for (std::int64_t yy = 0; yy < kH; ++yy)
      for (std::int64_t xx = 0; xx < kW; ++xx)
        in_nhwc[static_cast<std::size_t>((yy * kW + xx) * kC + c)] =
            in_vals[static_cast<std::size_t>((c * kH + yy) * kW + xx)];
  const std::vector<kirari::lower::NamedValue> device_inputs{
      {"x", Value{.type = DataType::F32, .dims = img, .f = in_nhwc}}};

  const auto got = run_program(rig, g, program, device_inputs);
  const auto ref = require_value(kirari::lower::run(g, inputs));
  const std::size_t n = ref[0].value.f.size();
  REQUIRE(got[0].f.size() == n);

  // The device writes the Nhwc16 output as stored (16 channels: plain NHWC); the reference is NCHW.
  std::vector<float> got_nchw(n);
  for (std::int64_t c = 0; c < kC; ++c)
    for (std::int64_t yy = 0; yy < kH; ++yy)
      for (std::int64_t xx = 0; xx < kW; ++xx)
        got_nchw[static_cast<std::size_t>((c * kH + yy) * kW + xx)] =
            got[0].f[static_cast<std::size_t>((yy * kW + xx) * kC + c)];

  float worst = 0.0F;
  for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(got_nchw[i] - ref[0].value.f[i]));
  // Tolerance accounts for per-channel INT8 weight quantization (~1/127 of weight range) + FP16 output.
  INFO("out_i8=" << out_i8 << " worst=" << worst);
  CHECK(worst <= (out_i8 ? kOutScale + 0.02F : 0.03F));
}

}  // namespace

TEST_CASE("Native INT8 Conv (I8 -> I8) matches reference interpreter", "[vk_backend][net][int8]") {
  run_int8_conv_case(true, /*emulated=*/true);
}

TEST_CASE("Native INT8 Conv (I8 -> F16) matches reference interpreter", "[vk_backend][net][int8]") {
  run_int8_conv_case(false, /*emulated=*/true);
}

TEST_CASE("Native INT8 Conv (hardware s8->s32 WMMA, I8 -> I8) matches reference interpreter",
          "[vk_backend][net][int8]") {
  run_int8_conv_case(true, /*emulated=*/false);
}

TEST_CASE("Native INT8 Conv (hardware s8->s32 WMMA, I8 -> F16) matches reference interpreter",
          "[vk_backend][net][int8]") {
  run_int8_conv_case(false, /*emulated=*/false);
}

TEST_CASE("Dynamic INT8 Conv on FP16 Nhwc16 (hardware s8->s32 WMMA) matches reference",
          "[vk_backend][net][int8]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const vk::DeviceProfile profile = vk::profile_device(*rig.context);
  if (profile.matrix_columns == vk::MatrixColumns::Held) rig.target.matrix_columns_held = true;
  if (!rig.target.matrix_i8_columns || !rig.target.matrix_columns_held)
    SKIP("Device does not advertise RDNA4 hardware s8->s32 cooperative matrices");

  constexpr std::int64_t kC = 64, kH = 4, kW = 18;
  const Dims img{1, kC, kH, kW};
  Graph g;
  const TensorId x = kirari::lower::add_tensor(g, Tensor{.name = "x",
                                                         .kind = TensorKind::Input,
                                                         .type = DataType::F16,
                                                         .dims = img,
                                                         .known = true,
                                                         .layout = Layout::Nhwc16});
  g.inputs.push_back(x);

  std::vector<float> w_vals(static_cast<std::size_t>(kC * kC * 3 * 3), 0.0F);
  for (std::size_t i = 0; i < w_vals.size(); ++i)
    w_vals[i] = static_cast<float>(static_cast<int>((i * 7 + 3) % 19) - 9) * 0.01F;
  const TensorId w = kirari::lower::add_tensor(
      g, Tensor{.name = "w",
                .kind = TensorKind::Constant,
                .type = DataType::F16,
                .dims = {kC, kC, 3, 3},
                .known = true,
                .value = Value{.type = DataType::F16, .dims = {kC, kC, 3, 3}, .f = std::move(w_vals)}});
  std::vector<float> b_vals(static_cast<std::size_t>(kC), 0.0F);
  for (std::size_t c = 0; c < kC; ++c) b_vals[c] = (static_cast<float>(c) - 31.5F) * 0.005F;
  const TensorId b = kirari::lower::add_tensor(
      g, Tensor{.name = "b",
                .kind = TensorKind::Constant,
                .type = DataType::F16,
                .dims = {kC},
                .known = true,
                .value = Value{.type = DataType::F16, .dims = {kC}, .f = std::move(b_vals)}});
  const TensorId y = act(g, "y", DataType::F16, img);
  g.nodes.push_back(Node{.name = "conv0",
                         .op = OpKind::Conv,
                         .attrs = ConvAttrs{.kernel = {3, 3}, .strides = {1, 1}, .dilations = {1, 1},
                                            .pads = {1, 1, 1, 1}, .group = 1,
                                            .epilogue = {.act = kirari::lower::Activation::Relu}},
                         .inputs = {x, w, b},
                         .outputs = {y}});
  g.outputs.push_back(y);
  require_ok(kirari::lower::validate(g));

  const auto cands = require_value(vk::net::candidates(g, 0, rig.target));
  REQUIRE(std::ranges::any_of(cands, [](const vk::net::KernelChoice& c) {
    return c.variant == vk::net::detail::kWindowI8F16;
  }));
  const std::vector<vk::net::KernelChoice> choice{{.variant = std::string(vk::net::detail::kWindowI8F16)}};
  auto program = require_value(vk::net::lower(g, choice, rig.target));

  std::vector<float> in_vals(static_cast<std::size_t>(kC * kH * kW));
  for (std::size_t i = 0; i < in_vals.size(); ++i)
    in_vals[i] = static_cast<float>(static_cast<int>((i * 11 + 5) % 41) - 20) * 0.03F;
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", Value{.type = DataType::F16, .dims = img, .f = in_vals}}};
  std::vector<float> in_nhwc(in_vals.size());
  for (std::int64_t c = 0; c < kC; ++c)
    for (std::int64_t yy = 0; yy < kH; ++yy)
      for (std::int64_t xx = 0; xx < kW; ++xx)
        in_nhwc[static_cast<std::size_t>((yy * kW + xx) * kC + c)] =
            in_vals[static_cast<std::size_t>((c * kH + yy) * kW + xx)];
  const std::vector<kirari::lower::NamedValue> device_inputs{
      {"x", Value{.type = DataType::F16, .dims = img, .f = in_nhwc}}};

  const auto got = run_program(rig, g, std::move(program), device_inputs);
  const auto ref = require_value(kirari::lower::run(g, inputs));
  const std::size_t n = ref[0].value.f.size();
  REQUIRE(got[0].f.size() == n);

  std::vector<float> got_nchw(n);
  for (std::int64_t c = 0; c < kC; ++c)
    for (std::int64_t yy = 0; yy < kH; ++yy)
      for (std::int64_t xx = 0; xx < kW; ++xx)
        got_nchw[static_cast<std::size_t>((c * kH + yy) * kW + xx)] =
            got[0].f[static_cast<std::size_t>((yy * kW + xx) * kC + c)];

  float worst = 0.0F;
  for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(got_nchw[i] - ref[0].value.f[i]));
  INFO("window_i8_f16 worst=" << worst);
  CHECK(worst <= 0.04F);
}

TEST_CASE("Portable non-matrix dynamic INT8 Conv (dotPacked4x8EXT) matches reference",
          "[vk_backend][net][int8]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.integer_dot_product)
    SKIP("Device does not advertise VK_KHR_shader_integer_dot_product");

  constexpr std::int64_t kC = 64, kH = 4, kW = 18;
  const Dims img{1, kC, kH, kW};
  Graph g;
  const TensorId x = kirari::lower::add_tensor(g, Tensor{.name = "x",
                                                         .kind = TensorKind::Input,
                                                         .type = DataType::F16,
                                                         .dims = img,
                                                         .known = true,
                                                         .layout = Layout::Nhwc16});
  g.inputs.push_back(x);

  std::vector<float> w_vals(static_cast<std::size_t>(kC * kC * 3 * 3), 0.0F);
  for (std::size_t i = 0; i < w_vals.size(); ++i)
    w_vals[i] = static_cast<float>(static_cast<int>((i * 7 + 3) % 19) - 9) * 0.01F;
  const TensorId w = kirari::lower::add_tensor(
      g, Tensor{.name = "w",
                .kind = TensorKind::Constant,
                .type = DataType::F16,
                .dims = {kC, kC, 3, 3},
                .known = true,
                .value = Value{.type = DataType::F16, .dims = {kC, kC, 3, 3}, .f = std::move(w_vals)}});
  std::vector<float> b_vals(static_cast<std::size_t>(kC), 0.0F);
  for (std::size_t c = 0; c < kC; ++c) b_vals[c] = (static_cast<float>(c) - 31.5F) * 0.005F;
  const TensorId b = kirari::lower::add_tensor(
      g, Tensor{.name = "b",
                .kind = TensorKind::Constant,
                .type = DataType::F16,
                .dims = {kC},
                .known = true,
                .value = Value{.type = DataType::F16, .dims = {kC}, .f = std::move(b_vals)}});
  const TensorId y = act(g, "y", DataType::F16, img);
  g.nodes.push_back(Node{.name = "conv0",
                         .op = OpKind::Conv,
                         .attrs = ConvAttrs{.kernel = {3, 3}, .strides = {1, 1}, .dilations = {1, 1},
                                            .pads = {1, 1, 1, 1}, .group = 1,
                                            .epilogue = {.act = kirari::lower::Activation::Relu}},
                         .inputs = {x, w, b},
                         .outputs = {y}});
  g.outputs.push_back(y);
  require_ok(kirari::lower::validate(g));

  const std::vector<vk::net::KernelChoice> choice{{.variant = std::string(vk::net::detail::kDot4I8F16)}};
  auto program = require_value(vk::net::lower(g, choice, rig.target));

  std::vector<float> in_vals(static_cast<std::size_t>(kC * kH * kW));
  for (std::size_t i = 0; i < in_vals.size(); ++i)
    in_vals[i] = static_cast<float>(static_cast<int>((i * 11 + 5) % 41) - 20) * 0.03F;
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", Value{.type = DataType::F16, .dims = img, .f = in_vals}}};
  std::vector<float> in_nhwc(in_vals.size());
  for (std::int64_t c = 0; c < kC; ++c)
    for (std::int64_t yy = 0; yy < kH; ++yy)
      for (std::int64_t xx = 0; xx < kW; ++xx)
        in_nhwc[static_cast<std::size_t>((yy * kW + xx) * kC + c)] =
            in_vals[static_cast<std::size_t>((c * kH + yy) * kW + xx)];
  const std::vector<kirari::lower::NamedValue> device_inputs{
      {"x", Value{.type = DataType::F16, .dims = img, .f = in_nhwc}}};

  const auto got = run_program(rig, g, std::move(program), device_inputs);
  const auto ref = require_value(kirari::lower::run(g, inputs));
  const std::size_t n = ref[0].value.f.size();
  REQUIRE(got[0].f.size() == n);

  std::vector<float> got_nchw(n);
  for (std::int64_t c = 0; c < kC; ++c)
    for (std::int64_t yy = 0; yy < kH; ++yy)
      for (std::int64_t xx = 0; xx < kW; ++xx)
        got_nchw[static_cast<std::size_t>((c * kH + yy) * kW + xx)] =
            got[0].f[static_cast<std::size_t>((yy * kW + xx) * kC + c)];

  float worst = 0.0F;
  for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(got_nchw[i] - ref[0].value.f[i]));
  INFO("dot4_i8_f16 worst=" << worst);
  CHECK(worst <= 0.04F);
}

TEST_CASE("Dynamic INT8 Convs (WMMA and dotPacked4x8EXT) with Residual and PReLU match reference",
          "[vk_backend][net][int8]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const vk::DeviceProfile profile = vk::profile_device(*rig.context);
  if (profile.matrix_columns == vk::MatrixColumns::Held) rig.target.matrix_columns_held = true;
  if (!rig.target.integer_dot_product) SKIP("Device does not advertise integer dot product");

  constexpr std::int64_t kC = 64, kH = 4, kW = 18;
  const Dims img{1, kC, kH, kW};
  Graph g;
  const TensorId x = kirari::lower::add_tensor(g, Tensor{.name = "x",
                                                         .kind = TensorKind::Input,
                                                         .type = DataType::F16,
                                                         .dims = img,
                                                         .known = true,
                                                         .layout = Layout::Nhwc16});
  const TensorId r = kirari::lower::add_tensor(g, Tensor{.name = "r",
                                                         .kind = TensorKind::Input,
                                                         .type = DataType::F16,
                                                         .dims = img,
                                                         .known = true,
                                                         .layout = Layout::Nhwc16});
  g.inputs.push_back(x);
  g.inputs.push_back(r);

  std::vector<float> w_vals(static_cast<std::size_t>(kC * kC * 3 * 3), 0.0F);
  for (std::size_t i = 0; i < w_vals.size(); ++i)
    w_vals[i] = static_cast<float>(static_cast<int>((i * 7 + 3) % 19) - 9) * 0.01F;
  const TensorId w = kirari::lower::add_tensor(
      g, Tensor{.name = "w",
                .kind = TensorKind::Constant,
                .type = DataType::F16,
                .dims = {kC, kC, 3, 3},
                .known = true,
                .value = Value{.type = DataType::F16, .dims = {kC, kC, 3, 3}, .f = std::move(w_vals)}});
  std::vector<float> b_vals(static_cast<std::size_t>(kC), 0.0F);
  for (std::size_t c = 0; c < kC; ++c) b_vals[c] = (static_cast<float>(c) - 31.5F) * 0.005F;
  const TensorId b = kirari::lower::add_tensor(
      g, Tensor{.name = "b",
                .kind = TensorKind::Constant,
                .type = DataType::F16,
                .dims = {kC},
                .known = true,
                .value = Value{.type = DataType::F16, .dims = {kC}, .f = std::move(b_vals)}});
  std::vector<float> s_vals(static_cast<std::size_t>(kC), 0.0F);
  for (std::size_t c = 0; c < kC; ++c) s_vals[c] = 0.05F + 0.002F * static_cast<float>(c);
  const TensorId s = kirari::lower::add_tensor(
      g, Tensor{.name = "s",
                .kind = TensorKind::Constant,
                .type = DataType::F16,
                .dims = {kC},
                .known = true,
                .value = Value{.type = DataType::F16, .dims = {kC}, .f = std::move(s_vals)}});
  const TensorId y = act(g, "y", DataType::F16, img);
  g.nodes.push_back(Node{.name = "conv0",
                         .op = OpKind::Conv,
                         .attrs = ConvAttrs{.kernel = {3, 3}, .strides = {1, 1}, .dilations = {1, 1},
                                            .pads = {1, 1, 1, 1}, .group = 1,
                                            .epilogue = {.residual = true,
                                                         .act = kirari::lower::Activation::PRelu}},
                         .inputs = {x, w, b, r, s},
                         .outputs = {y}});
  g.outputs.push_back(y);
  require_ok(kirari::lower::validate(g));

  std::vector<float> in_vals(static_cast<std::size_t>(kC * kH * kW));
  std::vector<float> res_vals(static_cast<std::size_t>(kC * kH * kW));
  for (std::size_t i = 0; i < in_vals.size(); ++i) {
    in_vals[i] = static_cast<float>(static_cast<int>((i * 11 + 5) % 41) - 20) * 0.03F;
    res_vals[i] = static_cast<float>(static_cast<int>((i * 13 + 7) % 31) - 15) * 0.02F;
  }
  const auto to_nhwc = [&](const std::vector<float>& nchw) {
    std::vector<float> nhwc(nchw.size());
    for (std::int64_t c = 0; c < kC; ++c)
      for (std::int64_t yy = 0; yy < kH; ++yy)
        for (std::int64_t xx = 0; xx < kW; ++xx)
          nhwc[static_cast<std::size_t>((yy * kW + xx) * kC + c)] =
              nchw[static_cast<std::size_t>((c * kH + yy) * kW + xx)];
    return nhwc;
  };
  const std::vector<kirari::lower::NamedValue> ref_inputs{
      {"x", Value{.type = DataType::F16, .dims = img, .f = in_vals}},
      {"r", Value{.type = DataType::F16, .dims = img, .f = res_vals}}};
  const std::vector<kirari::lower::NamedValue> dev_inputs{
      {"x", Value{.type = DataType::F16, .dims = img, .f = to_nhwc(in_vals)}},
      {"r", Value{.type = DataType::F16, .dims = img, .f = to_nhwc(res_vals)}}};
  const auto ref = require_value(kirari::lower::run(g, ref_inputs));
  const std::size_t n = ref[0].value.f.size();

  for (const std::string_view variant : {vk::net::detail::kWindowI8F16, vk::net::detail::kDot4I8F16}) {
    if (variant == vk::net::detail::kWindowI8F16 &&
        (!rig.target.matrix_i8_columns || !rig.target.matrix_columns_held))
      continue;
    const std::vector<vk::net::KernelChoice> choice{{.variant = std::string(variant)}};
    auto program = require_value(vk::net::lower(g, choice, rig.target));
    const auto got = run_program(rig, g, std::move(program), dev_inputs);
    REQUIRE(got[0].f.size() == n);
    float worst = 0.0F;
    for (std::int64_t c = 0; c < kC; ++c)
      for (std::int64_t yy = 0; yy < kH; ++yy)
        for (std::int64_t xx = 0; xx < kW; ++xx) {
          const auto src = static_cast<std::size_t>((yy * kW + xx) * kC + c);
          const auto dst = static_cast<std::size_t>((c * kH + yy) * kW + xx);
          worst = std::max(worst, std::fabs(got[0].f[src] - ref[0].value.f[dst]));
        }
    INFO(variant << " residual+PReLU worst=" << worst);
    CHECK(worst <= 0.04F);
  }
}
