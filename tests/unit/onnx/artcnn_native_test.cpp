// The two shipped ArtCNNs (tools/upscale/models) read for the native kernels of the CUDA backend
// (onnx/artcnn_native.h): the layers, their channels and the RGB wrapper, then the CPU computation, the
// reference for the load-time check, against the IR interpreter on the graph as is.
#include "onnx/artcnn_native.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/worse.h"
#include "kernels/ref/half.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "lower/shape.h"

namespace kirari::onnx {
namespace {

using kirari::test::worse;

std::vector<std::byte> read_model(const std::string& file) {
  const std::filesystem::path path = std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) / file;
  std::ifstream in(path, std::ios::binary);
  const std::vector<char> raw{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  std::vector<std::byte> bytes(raw.size());
  std::ranges::transform(raw, bytes.begin(), [](char c) { return static_cast<std::byte>(c); });
  return bytes;
}

struct Shipped {
  std::string file;
  int channels;
};

}  // namespace

TEST_CASE("native ArtCNN: the two shipped models are read layer by layer", "[onnx][artcnn]") {
  for (const Shipped& model :
       {Shipped{"2x_ArtCNN_C4F32_rgb_fp16.onnx", 32}, Shipped{"2x_ArtCNN_C4F16_rgb_fp16.onnx", 16}}) {
    INFO(model.file);
    const std::vector<std::byte> bytes = read_model(model.file);
    REQUIRE_FALSE(bytes.empty());
    const auto net = artcnn_native(bytes);
    REQUIRE(net);
    CHECK(net->channels == model.channels);
    CHECK(net->input == "input");
    CHECK(net->output == "output");
    CHECK(std::abs(net->luma[0] - 0.2126F) < 1e-6F);
    CHECK(std::abs(net->luma[1] - 0.7152F) < 1e-6F);
    CHECK(std::abs(net->luma[2] - 0.0722F) < 1e-6F);
    CHECK(net->low < net->high);
    REQUIRE(net->layers.size() == static_cast<std::size_t>(ArtcnnNative::kLayers));
    for (std::size_t i = 0; i < net->layers.size(); ++i) {
      const RifeNativeLayer& l = net->layers[i];
      INFO("layer " << i);
      CHECK(l.cin == (i == 0 ? 1 : model.channels));
      CHECK(l.cout == (i + 1 == net->layers.size() ? 4 : model.channels));
      CHECK(l.weights.size() == static_cast<std::size_t>(l.cout) * 9 * static_cast<std::size_t>(l.cin));
      CHECK(l.bias.size() == static_cast<std::size_t>(l.cout));
      CHECK(l.slope.empty() == (i == 0 || i >= 5));  // Relu of the four middle layers
      CHECK(l.scale.empty());
    }
  }
}

TEST_CASE("native ArtCNN: another graph or damaged bytes are refused", "[onnx][artcnn]") {
  std::vector<std::byte> bytes = read_model("2x_ArtCNN_C4F16_rgb_fp16.onnx");
  REQUIRE(bytes.size() > 64);
  bytes.resize(bytes.size() / 2);
  CHECK_FALSE(artcnn_native(bytes));
  CHECK_FALSE(artcnn_native(std::vector<std::byte>(16, std::byte{0x2a})));
}

TEST_CASE("native ArtCNN: the CPU computation renders what the interpreter renders from the shipped graph",
          "[onnx][artcnn][parity]") {
  // Neither the height nor the width is a multiple of 8: the edges count.
  constexpr int kH = 18, kW = 26;
  for (const char* file : {"2x_ArtCNN_C4F32_rgb_fp16.onnx", "2x_ArtCNN_C4F16_rgb_fp16.onnx"}) {
    INFO(file);
    const auto net = artcnn_native(read_model(file));
    REQUIRE(net);
    std::vector<float> rgb(static_cast<std::size_t>(3 * kH * kW));
    for (std::size_t i = 0; i < rgb.size(); ++i) {
      const float v =
          0.5F + 0.45F * std::sin(0.37F * static_cast<float>(i)) * std::cos(0.011F * static_cast<float>(i));
      rgb[i] = kernels::ref::round_to_half(v);
    }
    auto graph = lower::load_onnx_file(std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) / file);
    REQUIRE(graph);
    const std::vector<lower::InputShape> shapes{{.name = net->input, .dims = {1, 3, kH, kW}}};
    REQUIRE(lower::infer_shapes(*graph, shapes));
    const lower::Value input{.type = lower::DataType::F16, .dims = {1, 3, kH, kW}, .f = rgb, .i = {}};
    const auto ran = lower::run(*graph, std::vector<lower::NamedValue>{{.name = net->input, .value = input}});
    REQUIRE(ran);
    const std::vector<float>& theirs = (*ran)[0].value.f;
    const std::vector<float> mine = artcnn_forward(*net, rgb, kH, kW);
    REQUIRE(mine.size() == theirs.size());
    float worst = 0.F;
    for (std::size_t i = 0; i < mine.size(); ++i) worst = worse(worst, std::abs(mine[i] - theirs[i]));
    // The interpreter's output is rounded to FP16 (the final Cast), not that of the CPU computation.
    CHECK(worst < 2e-3F);
  }
}

}  // namespace kirari::onnx
