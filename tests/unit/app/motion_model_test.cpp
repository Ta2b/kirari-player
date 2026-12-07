// Ce que le lecteur lit d'un modèle RIFE : ses plans d'entrée, sur un graphe écrit à la main, et son
// multiple de remplissage.
#include "app/play/engines/motion_model.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

namespace kirari::app::play {
namespace {

using Bytes = std::vector<std::byte>;

void varint(Bytes& out, std::uint64_t v) {
  while (v >= 0x80U) {
    out.push_back(static_cast<std::byte>((v & 0x7fU) | 0x80U));
    v >>= 7U;
  }
  out.push_back(static_cast<std::byte>(v));
}
void delimited(Bytes& out, std::uint32_t number, const Bytes& payload) {
  varint(out, (std::uint64_t{number} << 3U) | 2U);
  varint(out, payload.size());
  out.insert(out.end(), payload.begin(), payload.end());
}
Bytes text(std::string_view s) {
  return {reinterpret_cast<const std::byte*>(s.data()),
          reinterpret_cast<const std::byte*>(s.data()) + s.size()};
}
Bytes node(std::initializer_list<std::string_view> inputs, std::string_view output, std::string_view op) {
  Bytes n;
  for (const std::string_view input : inputs) delimited(n, 1, text(input));
  delimited(n, 2, text(output));
  delimited(n, 4, text(op));
  return n;
}
// Entrée « input » FP16 1 × 7 × 64 × 64.
Bytes input_info() {
  Bytes shape;
  for (const std::uint64_t d : {1U, 7U, 64U, 64U}) {
    Bytes dim;
    varint(dim, (1U << 3U) | 0U);
    varint(dim, d);
    delimited(shape, 1, dim);
  }
  Bytes tensor;
  varint(tensor, (1U << 3U) | 0U);
  varint(tensor, 10);
  delimited(tensor, 2, shape);
  Bytes type;
  delimited(type, 1, tensor);
  Bytes info;
  delimited(info, 1, text("input"));
  delimited(info, 2, type);
  return info;
}

// Un graphe d'un seul nœud, avec l'entrée d'un RIFE v2.
std::filesystem::path write_rife(const std::filesystem::path& dir) {
  Bytes graph;
  delimited(graph, 1, node({"input", "input"}, "/Add_5_output_0", "Add"));
  delimited(graph, 11, input_info());
  Bytes model;
  varint(model, (1U << 3U) | 0U);
  varint(model, 9);
  delimited(model, 7, graph);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "rife_v4.18.onnx";
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
  return path;
}

}  // namespace

TEST_CASE("RIFE : les plans d'entrée lus dans le graphe", "[app][motion_model]") {
  const auto dir = kirari::test::scratch_root() / "kirari-motion-model";
  std::filesystem::remove_all(dir);
  CHECK(rife_input_planes(write_rife(dir)) == 7);
  std::filesystem::remove_all(dir);
}

TEST_CASE("RIFE : multiple de remplissage selon le modèle, 128 pour 4.25 lite v1 et v2",
          "[app][motion_model]") {
  CHECK(rife_padding_multiple("/m/rife_v4.25_lite.onnx") == 128);
  CHECK(rife_padding_multiple("/m/rife_v4.25_lite_v2.onnx") == 128);
  CHECK(rife_padding_multiple("/m/rife_v4.25.onnx") == 64);
  CHECK(rife_padding_multiple("/m/rife_v4.25_v2.onnx") == 64);
  CHECK(rife_padding_multiple("/m/rife_v4.22_lite.onnx") == 64);
  CHECK(rife_padding_multiple("/m/rife_v4.26_heavy.onnx") == 64);
}

}  // namespace kirari::app::play
