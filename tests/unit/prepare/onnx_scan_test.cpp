// Lecture d'ONNX synthétiques écrits au format protobuf par support.h.
#include "prepare/onnx_scan.h"

#include <catch2/catch_test_macros.hpp>

#include "support.h"

using namespace kirari::prepare;
using kirari::RefusalCode;

TEST_CASE("scan_onnx : entrées, types, dimensions et GridSample", "[prepare][onnx]") {
  const std::string model =
      test::onnx({.inputs = {{.name = "input", .elem_type = 10, .dims = {1, 11, -1, -1}}},
                  .ops = {"Conv", "GridSample", "Add", "GridSample"},
                  .initializers = {"weight"}});
  const auto summary = scan_onnx(test::as_bytes(model));
  REQUIRE(summary);
  REQUIRE(summary->inputs.size() == 1);  // l'initialiseur déclaré en entrée n'est pas une entrée
  CHECK(summary->inputs[0].name == "input");
  CHECK(summary->inputs[0].elem_type == static_cast<int>(OnnxType::Float16));
  CHECK(summary->inputs[0].dims == std::vector<std::int64_t>{1, 11, -1, -1});
  CHECK_FALSE(summary->inputs[0].is_static());
  CHECK(summary->grid_samples == 2);
  CHECK(summary->nodes == 4);
  CHECK(summary->external_locations.empty());
}

TEST_CASE("scan_onnx : une entrée entièrement fixée est statique", "[prepare][onnx]") {
  const std::string model = test::onnx({.inputs = {{.elem_type = 1, .dims = {1, 3, 720, 1280}}}});
  const auto summary = scan_onnx(test::as_bytes(model));
  REQUIRE(summary);
  CHECK(summary->inputs[0].is_static());
  CHECK(summary->inputs[0].elem_type == static_cast<int>(OnnxType::Float));
}

TEST_CASE("onnx_declared_outputs : sorties ordonnées et dimensions déclarées", "[prepare][onnx]") {
  const std::string graph =
      test::field(12, test::value_info({.name = "flow", .elem_type = 10, .dims = {1, 4, -1, -1}})) +
      test::field(12, test::value_info({.name = "mask", .elem_type = 10, .dims = {1, 1, 720, 1280}}));
  const auto outputs = onnx_declared_outputs(test::as_bytes(test::field(7, graph)));
  REQUIRE(outputs);
  REQUIRE(outputs->size() == 2);
  CHECK((*outputs)[0].name == "flow");
  CHECK((*outputs)[0].elem_type == static_cast<int>(OnnxType::Float16));
  CHECK((*outputs)[0].dims == std::vector<std::int64_t>{1, 4, -1, -1});
  CHECK((*outputs)[1].name == "mask");
  CHECK((*outputs)[1].is_static());
}

TEST_CASE("onnx_external_locations : triés, dédoublonnés", "[prepare][onnx]") {
  const std::string model = test::onnx({.external = {"poids/b.bin", "a.bin", "poids/b.bin"}});
  const auto locations = onnx_external_locations(test::as_bytes(model));
  REQUIRE(locations);
  CHECK(*locations == std::vector<std::string>{"a.bin", "poids/b.bin"});
}

TEST_CASE("onnx_external_locations : poids d'un sous-graphe d'attribut", "[prepare][onnx]") {
  // NodeProto.attribute (5) → AttributeProto.g (6) → GraphProto.initializer (5).
  const std::string subgraph = test::field(5, test::initializer("w", "branche.bin"));
  const std::string node = test::field(4, std::string_view("If")) + test::field(5, test::field(6, subgraph));
  const std::string model = test::field(7, test::field(1, node));
  const auto locations = onnx_external_locations(test::as_bytes(model));
  REQUIRE(locations);
  CHECK(*locations == std::vector<std::string>{"branche.bin"});
}

TEST_CASE("scan_onnx : refus d'un ONNX malformé", "[prepare][onnx]") {
  const std::string model = test::onnx({});
  CHECK(test::refusal(scan_onnx(test::as_bytes(std::string_view(model).substr(0, model.size() - 3)))) ==
        RefusalCode::ModelUnreadable);
  CHECK(test::refusal(scan_onnx(test::as_bytes(""))) == RefusalCode::ModelUnreadable);
  CHECK(test::refusal(scan_onnx(test::as_bytes(test::field(1, std::uint64_t{8})))) ==
        RefusalCode::ModelUnreadable);
  // data_location = EXTERNAL sans emplacement.
  const std::string no_location = test::field(
      7, test::field(5, test::field(8, std::string_view("w")) + test::field(14, std::uint64_t{1})));
  CHECK(test::refusal(scan_onnx(test::as_bytes(no_location))) == RefusalCode::ModelUnreadable);
}

// A04-01 : sous Windows, un emplacement qui n'est pas de l'UTF-8 levait une exception non rattrapée.
TEST_CASE("onnx_external_locations : un emplacement qui n'est pas de l'UTF-8 est refusé", "[prepare][onnx]") {
  const std::string model = test::onnx({.external = {"\xff"}});
  CHECK(test::refusal(onnx_external_locations(test::as_bytes(model))) == RefusalCode::ModelUnreadable);
  CHECK(test::refusal(scan_onnx(test::as_bytes(model))) == RefusalCode::ModelUnreadable);
}

TEST_CASE("is_safe_location : un poids reste sous le dossier du modèle", "[prepare][onnx]") {
  CHECK(is_safe_location("poids/a.bin"));
  CHECK(is_safe_location("a.bin"));
  CHECK_FALSE(is_safe_location(""));
  CHECK_FALSE(is_safe_location("/etc/passwd"));
  CHECK_FALSE(is_safe_location("../voisin.bin"));
  CHECK_FALSE(is_safe_location("poids/../../voisin.bin"));
  CHECK_FALSE(is_safe_location("C:poids.bin"));
  CHECK_FALSE(is_safe_location("poids\\a.bin"));
  CHECK_FALSE(is_safe_location("\xff.bin"));  // pas de l'UTF-8 : refusé, jamais une exception (A04-01)
  // Noms que Windows lit autrement : refusés partout, le même modèle doit l'être sur tous les systèmes
  // (B04-05).
  for (const char* hostile : {"CON", "con", "NUL.bin", "poids/aux.txt", "COM1", "lpt9.dat", "poids./a.bin",
                              "a.bin.", "a.bin ", "poids /a.bin"}) {
    CAPTURE(hostile);
    CHECK_FALSE(is_safe_location(hostile));
  }
  CHECK(is_safe_location("console.bin"));  // ni CON ni COM<chiffre> : le nom entier compte
  CHECK(is_safe_location("com10.bin"));
  CHECK(is_safe_location("com0.bin"));
}

TEST_CASE("C04-03 : un emplacement que Windows ne sait pas ouvrir est refusé partout", "[prepare][onnx]") {
  for (const char* hostile :
       {"poids?.bin", "a|b.bin", "a<b>.bin", "tab\t.bin", "a*.bin", "a\"b.bin", "CON .bin", "CONIN$",
        "conout$.bin", "COM\xC2\xB9.bin", "lpt\xC2\xB3", "x/COM\xC2\xB2"}) {
    CAPTURE(hostile);
    CHECK_FALSE(is_safe_location(hostile));
  }
  CHECK(
      is_safe_location("com\xC2\xB9"
                       "0.bin"));  // COM¹0 n'est pas un périphérique
  CHECK(is_safe_location("poids-1.bin"));
}
