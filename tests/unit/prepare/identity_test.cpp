// Parité des clés avec le fork : chaque valeur attendue a été calculée par les
// en-têtes de animejanai-inference-rtx@118c272 (content_identity.h,
// program_identity.h), compilés tels quels.
#include "prepare/identity.h"

#include <chrono>
#include <filesystem>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "prepare/sha256.h"
#include "support.h"

using namespace kirari::prepare;
using kirari::RefusalCode;

TEST_CASE("Sha256 : vecteurs FIPS 180-4", "[prepare][identity]") {
  CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  CHECK(sha256_hex(std::string(1000000, 'a')) ==
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST_CASE("Sha256 : par morceaux comme d'un bloc, hex() ne consomme pas l'état", "[prepare][identity]") {
  const std::string text(1000, 'x');
  Sha256 pieces;
  for (std::size_t i = 0; i < text.size(); i += 7) pieces.update(std::string_view(text).substr(i, 7));
  CHECK(pieces.hex() == sha256_hex(text));
  CHECK(pieces.hex() == sha256_hex(text));
}

TEST_CASE("Sha256 : encadrement text et integer du fork", "[prepare][identity]") {
  Sha256 hash;
  hash.text("onnx-source-v2");
  hash.integer(42);
  CHECK(hash.hex() == "8e80489266fcf148e064fc5af8cbde939a362595c1cffb5e0cc8dbf3c0e56f6f");
}

TEST_CASE("sha256_file et is_sha256_hex", "[prepare][identity]") {
  const test::TempDir dir;
  test::write_file(dir / "f.bin", "abc");
  CHECK(sha256_file(dir / "f.bin").value() == sha256_hex("abc"));
  CHECK(test::refusal(sha256_file(dir / "absent")) == RefusalCode::CacheIo);
  CHECK(is_sha256_hex(sha256_hex("abc")));
  CHECK_FALSE(is_sha256_hex("ABC"));
  CHECK_FALSE(is_sha256_hex(std::string(64, 'A')));
}

TEST_CASE("sha256_file_known : gardé tant que taille et date tiennent", "[prepare][identity]") {
  const test::TempDir dir;
  const std::filesystem::path file = dir / "m.onnx";
  test::write_file(file, "abc");
  CHECK(sha256_file_known(file).value() == sha256_hex("abc"));
  // Même taille, autre contenu, date reculée à l'identique : le hachage gardé sert (c'est le
  // contrat : reconnaître un modèle, pas vérifier un fichier).
  const auto modified = std::filesystem::last_write_time(file);
  test::write_file(file, "abd");
  std::filesystem::last_write_time(file, modified);
  CHECK(sha256_file_known(file).value() == sha256_hex("abc"));
  // Une autre date, ou une autre taille : rehaché.
  std::filesystem::last_write_time(file, modified + std::chrono::seconds(2));
  CHECK(sha256_file_known(file).value() == sha256_hex("abd"));
  test::write_file(file, "abcd");
  CHECK(sha256_file_known(file).value() == sha256_hex("abcd"));
  CHECK(test::refusal(sha256_file_known(dir / "absent")) == RefusalCode::CacheIo);
}

TEST_CASE("files_digest : noms logiques triés, contenu et taille encadrés", "[prepare][identity]") {
  const test::TempDir dir;
  test::write_file(dir / "weights/a.bin", "poids A");
  test::write_file(dir / "b.bin", "poids B, plus long");
  const auto digest = files_digest("domaine", {{"z", dir / "b.bin"}, {"a", dir / "weights/a.bin"}});
  CHECK(digest.value() == "1b3981abf8872d42f4798c4935a445ef524d2590cf18e8dd7c236024b65052e0");
  CHECK(test::refusal(files_digest("domaine", {{"a", dir / "b.bin"}, {"a", dir / "b.bin"}})) ==
        RefusalCode::FieldOutOfRange);
  CHECK(test::refusal(files_digest("domaine", {{"a", dir / "absent"}})) == RefusalCode::ModelUnreadable);
}

TEST_CASE("onnx_source_key : graphe et poids externes, comme model_identity.cpp:20-27",
          "[prepare][identity]") {
  const test::TempDir dir;
  test::write_file(dir / "weights/a.bin", "poids A");
  test::write_file(dir / "b.bin", "poids B, plus long");
  const auto graph = test::as_bytes("graphe ONNX factice");
  CHECK(onnx_source_key(graph, dir.path(), {}).value() ==
        "b26c0113f89bb0cad44f709bb3821c7fc7b25959f0c41be8e947cf9e54ebd34c");
  const std::vector<std::string> locations{"weights/a.bin", "b.bin"};
  CHECK(onnx_source_key(graph, dir.path(), locations).value() ==
        "28c16f64c24f15b28e4dd80b36a6540b803b81b9c2e91aeac4322b05752d4ab2");
}

TEST_CASE("program_key : liaisons spécialisées triées par nom", "[prepare][identity]") {
  Program p{.format = ProgramFormat::OnnxExport,
            .source_scheme = "s",
            .source_digest = std::string(64, 'b'),
            .converter = "c",
            .converter_version = 2,
            .options = "o",
            .io_policy = IoPolicy::Specialized,
            .bindings = {{"z", "f16", {1, -1, 3}}, {"a", "f32", {2}}}};
  CHECK(program_key(p).value() == "a36e8d5e7d4e9a9583a8dcfde9723dbffcff3fba89da503040b6b740b69f0df2");
}

TEST_CASE("program_key : refus des programmes incomplets", "[prepare][identity]") {
  const Program base{.format = ProgramFormat::TensorRt,
                     .source_scheme = "onnx-source-v2",
                     .source_digest = std::string(64, 'c'),
                     .converter = "onnx-to-tensorrt",
                     .converter_version = 1,
                     .compiler = "trtexec",
                     .runtime = "r",
                     .device = "d"};
  REQUIRE(program_key(base));
  auto retired = base;
  retired.format = static_cast<ProgramFormat>(2);  // ancien format Core ML
  CHECK(test::refusal(program_key(retired)) == RefusalCode::FieldOutOfRange);
  auto without_device = base;
  without_device.device.clear();
  CHECK(test::refusal(program_key(without_device)) == RefusalCode::FieldMissing);
  auto portable = base;
  portable.format = ProgramFormat::OnnxExport;
  CHECK(test::refusal(program_key(portable)) == RefusalCode::FieldOutOfRange);
  auto unversioned = base;
  unversioned.converter_version = 0;
  CHECK(test::refusal(program_key(unversioned)) == RefusalCode::FieldMissing);
  auto stray = base;
  stray.bindings = {{"x", "f16", {1}}};
  CHECK(test::refusal(program_key(stray)) == RefusalCode::FieldOutOfRange);
  auto twice = base;
  twice.io_policy = IoPolicy::Specialized;
  twice.bindings = {{"x", "f16", {1}}, {"x", "f16", {1}}};
  CHECK(test::refusal(program_key(twice)) == RefusalCode::FieldOutOfRange);
  auto zero = base;
  zero.io_policy = IoPolicy::Specialized;
  zero.bindings = {{"x", "f16", {0}}};
  CHECK(test::refusal(program_key(zero)) == RefusalCode::FieldOutOfRange);
}
