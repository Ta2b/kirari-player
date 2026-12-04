// Les deux ArtCNN livrés (tools/upscale/models) lus pour les noyaux natifs du backend TensorRT
// (prepare/artcnn_native.h) : les couches, leurs canaux et l'enveloppe RGB, puis le calcul du processeur,
// référence de l'essai au chargement, contre l'interpréteur de l'IR sur le graphe tel quel.
#include "prepare/artcnn_native.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "lower/shape.h"

namespace kirari::prepare {
namespace {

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

TEST_CASE("ArtCNN natif : les deux modèles livrés se lisent couche par couche", "[prepare][artcnn]") {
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
      INFO("couche " << i);
      CHECK(l.cin == (i == 0 ? 1 : model.channels));
      CHECK(l.cout == (i + 1 == net->layers.size() ? 4 : model.channels));
      CHECK(l.weights.size() == static_cast<std::size_t>(l.cout) * 9 * static_cast<std::size_t>(l.cin));
      CHECK(l.bias.size() == static_cast<std::size_t>(l.cout));
      CHECK(l.slope.empty() == (i == 0 || i >= 5));  // Relu des quatre couches du milieu
      CHECK(l.scale.empty());
    }
  }
}

TEST_CASE("ArtCNN natif : un autre graphe ou des octets abîmés sont refusés", "[prepare][artcnn]") {
  std::vector<std::byte> bytes = read_model("2x_ArtCNN_C4F16_rgb_fp16.onnx");
  REQUIRE(bytes.size() > 64);
  bytes.resize(bytes.size() / 2);
  CHECK_FALSE(artcnn_native(bytes));
  CHECK_FALSE(artcnn_native(std::vector<std::byte>(16, std::byte{0x2a})));
}

TEST_CASE("ArtCNN natif : le calcul du processeur rend ce que l'interpréteur rend du graphe livré",
          "[prepare][artcnn]") {
  // Ni la hauteur ni la largeur ne sont multiples de 8 : les bords comptent.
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
    for (std::size_t i = 0; i < mine.size(); ++i) worst = std::max(worst, std::abs(mine[i] - theirs[i]));
    // La sortie de l'interpréteur est arrondie en FP16 (le Cast final), pas celle du calcul du processeur.
    CHECK(worst < 2e-3F);
  }
}

}  // namespace kirari::prepare
