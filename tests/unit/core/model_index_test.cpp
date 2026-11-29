#include "core/model_index.h"

#include <filesystem>
#include <format>
#include <fstream>
#include <stop_token>
#include <string>

#include <catch2/catch_test_macros.hpp>

using kirari::RefusalCode;
using namespace kirari::core;
namespace fs = std::filesystem;

namespace {

// Dossier de travail propre, sous le dossier de build où CTest lance les tests.
fs::path scratch(const std::string& name) {
  const fs::path dir = fs::temp_directory_path() / "kirari-test-tmp" / name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

void write_file(const fs::path& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  out << bytes;
}

const std::string kSha = std::string(64, 'a');

// Le refus de la dernière entrée de l'index, écartée seule à la lecture.
RefusalCode index_refusal(const std::string& text) {
  auto index = read_engine_index(text);
  REQUIRE(index);
  REQUIRE_FALSE(index->skipped.empty());
  return index->skipped.back().code;
}

}  // namespace

TEST_CASE("SHA-256 : vecteurs officiels de FIPS 180-2 et du NIST", "[model_index]") {
  CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  CHECK(
      sha256_hex(
          "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmn"
          "opqrstnopqrstu") == "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
  CHECK(sha256_hex(std::string(1'000'000, 'a')) ==
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST_CASE("SHA-256 : le découpage des données ne change pas le hachage", "[model_index]") {
  std::string data;
  for (int i = 0; i < 200; ++i) data += static_cast<char>(i * 7);
  const std::string whole = sha256_hex(data);
  for (std::size_t cut = 0; cut <= data.size(); cut += 13) {
    Sha256 hash;
    hash.update(std::string_view(data).substr(0, cut));
    hash.update(std::string_view(data).substr(cut));
    CHECK(to_hex(hash.finish()) == whole);
  }
  // Autour des bornes de bourrage : 55, 56, 63 et 64 octets.
  for (const std::size_t size : {55U, 56U, 63U, 64U, 65U}) {
    Sha256 bytewise;
    for (std::size_t i = 0; i < size; ++i) bytewise.update(std::string_view(data).substr(i, 1));
    CHECK(to_hex(bytewise.finish()) == sha256_hex(std::string_view(data).substr(0, size)));
  }
  Sha256 reused;
  reused.update("x");
  (void)reused.finish();
  reused.update("abc");
  CHECK(to_hex(reused.finish()) == sha256_hex("abc"));
}

TEST_CASE("Téléchargement : un fichier se vérifie par sa taille et son SHA-256", "[model_index]") {
  const fs::path dir = scratch("verify");
  const std::string content(100'000, 'z');
  write_file(dir / "model.onnx", content);
  const std::string sha = sha256_hex(content);

  auto file_sha = sha256_file(dir / "model.onnx");
  REQUIRE(file_sha);
  CHECK(*file_sha == sha);
  CHECK(verify_file(dir / "model.onnx", content.size(), sha));

  auto wrong_size = verify_file(dir / "model.onnx", content.size() + 1, sha);
  REQUIRE_FALSE(wrong_size);
  CHECK(wrong_size.error().code == RefusalCode::HashMismatch);
  auto wrong_hash = verify_file(dir / "model.onnx", content.size(), sha256_hex("autre"));
  REQUIRE_FALSE(wrong_hash);
  CHECK(wrong_hash.error().code == RefusalCode::HashMismatch);
  auto missing = verify_file(dir / "absent.onnx", 1, sha);
  REQUIRE_FALSE(missing);
  CHECK(missing.error().code == RefusalCode::FileUnreadable);
}

TEST_CASE("Téléchargement : lecture annulée ou impossible, un refus nommé (A20-13)", "[model_index]") {
  const fs::path dir = scratch("verify-refused");
  write_file(dir / "model.onnx", std::string(100'000, 'z'));
  std::stop_source stop;
  stop.request_stop();
  const auto cancelled = sha256_file(dir / "model.onnx", stop.get_token());
  REQUIRE_FALSE(cancelled);
  CHECK(cancelled.error().code == RefusalCode::Cancelled);
  const auto absent = sha256_file(dir / "absent.onnx");
  REQUIRE_FALSE(absent);
  CHECK(absent.error().code == RefusalCode::FileUnreadable);
  CHECK(absent.error().detail.contains("absent.onnx"));
}

TEST_CASE("Index des moteurs : un paquet par moteur et par plateforme", "[model_index]") {
  const std::string package = "url = \"https://engines.example/trt.zip\"\nsha256 = \"" + kSha +
                              "\"\nsize = 2048\nversion = \"11.3.0\"\n";
  auto read = read_engine_index("version = 1\n[[engine]]\nid = \"tensorrt\"\nplatform = \"windows\"\n" +
                                package + "[[engine]]\nid = \"tensorrt\"\nplatform = \"linux\"\n" + package);
  REQUIRE(read);
  const std::vector<EnginePackage>* index = &read->packages;
  REQUIRE(index->size() == 2);
  CHECK((*index)[0].engine == EngineId::TensorRt);
  CHECK((*index)[0].version == "11.3.0");
  CHECK(find_package(*index, EngineId::TensorRt, Os::Linux) == &(*index)[1]);
  CHECK(find_package(*index, EngineId::TensorRt, Os::MacOs) == nullptr);

  CHECK(index_refusal("version = 1\n[[engine]]\nid = \"cuda\"\nplatform = \"linux\"\n" + package) ==
        RefusalCode::FieldOutOfRange);
  CHECK(index_refusal("version = 1\n[[engine]]\nid = \"tensorrt\"\nplatform = \"beos\"\n" + package) ==
        RefusalCode::FieldOutOfRange);
  CHECK(index_refusal("version = 1\n[[engine]]\nid = \"tensorrt\"\nplatform = \"linux\"\n" + package +
                      "[[engine]]\nid = \"tensorrt\"\nplatform = \"linux\"\n" + package) ==
        RefusalCode::FieldOutOfRange);
  CHECK(index_refusal("version = 1\n[[engine]]\nid = \"tensorrt\"\nplatform = \"linux\"\n" +
                      std::string(package).replace(package.find("11.3.0"), 6, "../11")) ==
        RefusalCode::FieldType);
  // Windows retire le point final d'un nom de dossier : « 11.3. » y deviendrait « 11.3 ».
  CHECK(index_refusal("version = 1\n[[engine]]\nid = \"tensorrt\"\nplatform = \"linux\"\n" +
                      std::string(package).replace(package.find("11.3.0"), 6, "11.3.")) ==
        RefusalCode::FieldType);
}

TEST_CASE("Index des moteurs : seuls les moteurs téléchargés y figurent", "[model_index]") {
  // Vulkan et Metal sont livrés ; MIGraphX, OpenVINO et DirectML sont retirés (A06-11).
  const std::string package = "platform = \"windows\"\nurl = \"https://engines.example/x.zip\"\nsha256 = \"" +
                              kSha + "\"\nsize = 1\nversion = \"1\"\n";
  for (const char* id : {"vulkan", "metal", "migraphx", "openvino", "directml"}) {
    INFO(id);
    CHECK(index_refusal(std::format("version = 1\n[[engine]]\nid = \"{}\"\n{}", id, package)) ==
          RefusalCode::FieldOutOfRange);
  }
  CHECK(read_engine_index(std::format("version = 1\n[[engine]]\nid = \"tensorrt\"\n{}", package))
            ->packages.size() == 1);
}

TEST_CASE("Index des moteurs : celui de la release Linux, tel que package-linux.sh l'écrit",
          "[model_index]") {
  // engines.lock de linux-v0.1.0-preview.2 (adresses raccourcies) : ses entrées MIGraphX, OpenVINO et RTX HDR
  // (retirés depuis) sont écartées seules, TensorRT reste.
  const std::string lock =
      "version = 1\n\n"
      "[[engine]]\nid = \"migraphx\"\nplatform = \"linux\"\n"
      "url = "
      "\"https://github.com/Ta2b/kirari-player/releases/download/v/"
      "kirari-engine-migraphx-linux-x64.tar.gz\"\n"
      "sha256 = \"7ba95f524f9741dc95e00a0a73027e6499f0408846a96312c620410d9be44c41\"\nsize = 1014591\n"
      "version = \"0.1.0\"\n\n"
      "[[engine]]\nid = \"openvino\"\nplatform = \"linux\"\n"
      "url = "
      "\"https://github.com/Ta2b/kirari-player/releases/download/v/"
      "kirari-engine-openvino-linux-x64.tar.gz\"\n"
      "sha256 = \"2c8409a51cf6fef5bcb3c52c93f1d7c2788c748b7703967728e2f4b5e189fbda\"\nsize = 31818790\n"
      "version = \"0.1.0\"\n\n"
      "[[engine]]\nid = \"tensorrt\"\nplatform = \"linux\"\n"
      "url = "
      "\"https://github.com/Ta2b/kirari-player/releases/download/v/"
      "kirari-engine-tensorrt-linux-x64.tar.gz\"\n"
      "sha256 = \"10310415f2767b2c42592c8c4aa4a0b69024bfa8da0225a0e4dc66632bcd7cb6\"\nsize = 1215541550\n"
      "version = \"11\"\n"
      "license = \"https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html\"\n\n"
      "[[engine]]\nid = \"maxine_vfx\"\nplatform = \"linux\"\n"
      "url = "
      "\"https://github.com/Ta2b/kirari-player/releases/download/v/"
      "kirari-engine-maxine_vfx-linux-x64.tar.gz\"\n"
      "sha256 = \"da929152f1df745f932f7602f2edb08c627d1c22f24e0798a85f6621d7cd157a\"\nsize = 75965628\n"
      "version = \"1.3.0.0\"\n"
      "license = \"https://www.nvidia.com/en-us/agreements/enterprise-software/"
      "nvidia-software-license-agreement/\"\n";
  auto index = read_engine_index(lock);
  REQUIRE(index);
  CHECK(index->skipped.size() == 3);
  CHECK(index->packages.size() == 1);
  const EnginePackage* trt = find_package(index->packages, EngineId::TensorRt, Os::Linux);
  REQUIRE(trt != nullptr);
  CHECK(trt->size == 1215541550U);
  CHECK(trt->license.starts_with("https://docs.nvidia.com/"));
}

TEST_CASE("Index des moteurs : une entrée inconnue est écartée seule à la lecture", "[model_index]") {
  const std::string package =
      "platform = \"linux\"\nurl = \"https://engines.example/x.tar.gz\"\nsha256 = \"" + kSha +
      "\"\nsize = 1\nversion = \"1\"\n";
  const std::string lock = "version = 1\n[[engine]]\nid = \"tensorrt\"\n" + package +
                           "[[engine]]\nid = \"moteur_futur\"\n" + package +
                           "[[engine]]\nid = \"openvino\"\n" + package;
  auto index = read_engine_index(lock);
  REQUIRE(index);
  REQUIRE(index->packages.size() == 1);
  CHECK(index->packages[0].engine == EngineId::TensorRt);
  REQUIRE(index->skipped.size() == 2);
  CHECK(index->skipped[0].detail.contains("moteur_futur"));
  CHECK(index->skipped[1].detail.contains("openvino"));
  // Le fichier lui-même reste refusé : TOML illisible, version inconnue.
  CHECK_FALSE(read_engine_index("version = 1\n[[engine]\n"));
  CHECK_FALSE(read_engine_index("version = 9\n"));
}

TEST_CASE("Fichiers tiers d'un moteur : lus avec leur architecture, choisis pour un GPU", "[model_index]") {
  const std::string head = "version = 1\n";
  const auto file = [&](const std::string& name, const std::string& extra) {
    return "[[vendor_file]]\nid = \"tensorrt\"\nplatform = \"linux\"\nurl = "
           "\"https://pypi.example/x.whl\"\nname = \"" +
           name + "\"\ndata_offset = 1000\npacked_size = 40\nsize = 100\nmethod = \"deflate\"\nsha256 = \"" +
           kSha + "\"\n" + extra;
  };
  const std::string lock = head + file("libnvinfer.so.11", "") +
                           file("libnvinfer_builder_resource_sm89_11.3.0.so", "arch = \"sm89\"\n") +
                           file("libnvinfer_builder_resource_sm120_11.3.0.so", "arch = \"sm120\"\n");
  auto index = read_engine_index(lock);
  REQUIRE(index);
  CHECK(index->skipped.empty());
  REQUIRE(index->vendor_files.size() == 3);
  CHECK(index->vendor_files[0].deflated);
  CHECK(index->vendor_files[0].data_offset == 1000);
  const auto ada = vendor_files_for(index->vendor_files, EngineId::TensorRt, Os::Linux, "sm89");
  REQUIRE(ada.size() == 2);
  CHECK(ada[0].name == "libnvinfer.so.11");
  CHECK(ada[1].arch == "sm89");
  CHECK(vendor_files_for(index->vendor_files, EngineId::TensorRt, Os::Linux, "").size() == 3);
  CHECK(vendor_files_for(index->vendor_files, EngineId::TensorRt, Os::Windows, "sm89").empty());
  // Un doublon de nom, un nom ou une méthode invalides sont écartés seuls.
  const std::string bad = head + file("libnvinfer.so.11", "") + file("libnvinfer.so.11", "") +
                          file("../evil", "") +
                          file("ok.so", "").replace(file("ok.so", "").find("deflate"), 7, "zip");
  auto partial = read_engine_index(bad);
  REQUIRE(partial);
  CHECK(partial->vendor_files.size() == 1);
  CHECK(partial->skipped.size() == 3);
  CHECK(read_engine_index(head)->vendor_files.empty());
}

TEST_CASE("Index des moteurs : un fichier tiers écarté se sait, pour son moteur et sa plateforme (B06-02)",
          "[model_index]") {
  const auto file = [&](const std::string& id, const std::string& platform, const std::string& method) {
    return "[[vendor_file]]\nid = \"" + id + "\"\nplatform = \"" + platform +
           "\"\nurl = \"https://pypi.example/x.whl\"\nname = \"lib" + id + platform +
           ".so\"\ndata_offset = 1000\npacked_size = 40\nsize = 100\nmethod = \"" + method +
           "\"\nsha256 = \"" + kSha + "\"\n";
  };
  // Une méthode inconnue d'une release plus récente sur un fichier de TensorRT pour Linux ; un moteur inconnu
  // n'est pas un des nôtres.
  const std::string lock = "version = 1\n" + file("tensorrt", "linux", "zstd") +
                           file("moteur_futur", "linux", "zstd") + file("tensorrt", "windows", "deflate");
  auto index = read_engine_index(lock);
  REQUIRE(index);
  CHECK(index->skipped.size() == 2);
  REQUIRE(index->skipped_vendor.size() == 1);
  CHECK(vendor_file_skipped(*index, EngineId::TensorRt, Os::Linux));
  CHECK_FALSE(vendor_file_skipped(*index, EngineId::TensorRt, Os::Windows));
  CHECK_FALSE(vendor_file_skipped(*index, EngineId::Vulkan, Os::Linux));
  CHECK_FALSE(vendor_file_skipped(*read_engine_index("version = 1\n"), EngineId::TensorRt, Os::Linux));
}

TEST_CASE("Index des moteurs : un nom de périphérique de Windows est écarté (A35-04)", "[model_index]") {
  const auto engine = [](const std::string& version) {
    return "[[engine]]\nid = \"tensorrt\"\nplatform = \"linux\"\nurl = "
           "\"https://e.example/x.tar.gz\"\nsha256 = \"" +
           kSha + "\"\nsize = 1\nversion = \"" + version + "\"\n";
  };
  for (const std::string bad : {"CON", "nul", "Aux.1", "COM3", "lpt9.txt"}) {
    auto index = read_engine_index("version = 1\n" + engine(bad));
    REQUIRE(index);
    INFO(bad);
    CHECK(index->packages.empty());
  }
  // Des noms voisins restent permis.
  for (const std::string good : {"11.3", "CONSOLE", "COM", "COM10", "nul2"}) {
    auto index = read_engine_index("version = 1\n" + engine(good));
    REQUIRE(index);
    INFO(good);
    CHECK(index->packages.size() == 1);
  }
}

TEST_CASE("Noms des moteurs et des OS : stables et réciproques", "[model_index]") {
  for (const EngineId id : {EngineId::Vulkan, EngineId::TensorRt}) {
    CHECK(parse_engine(engine_name(id)) == id);
    CHECK_FALSE(retired_engine(engine_name(id)));
  }
  for (const char* retired : {"migraphx", "openvino", "directml", "rtx_video_sdk", "maxine_vfx", "metal",
                              "coreml", "zml", "hip", "slang", "triton"}) {
    CHECK_FALSE(parse_engine(retired));
    CHECK(retired_engine(retired));
  }
  CHECK(engine_name(EngineId::TensorRt) == "tensorrt");
  CHECK_FALSE(parse_engine("TensorRT"));
  CHECK_FALSE(parse_engine("cuda"));  // alias des réglages, pas d'un manifeste
  for (const Os os : {Os::Windows, Os::Linux, Os::MacOs}) CHECK(parse_os(os_name(os)) == os);
}

TEST_CASE("Installation : chemins sous le dossier de données passé par app", "[model_index]") {
  const fs::path data = fs::path("donnees") / "kirari";
  const EnginePackage trt{.engine = EngineId::TensorRt, .version = "11.3.0"};

  const InstallLayout windows = install_layout(Os::Windows, data);
  CHECK(engine_dir(windows, trt) == data / "backends" / "tensorrt" / "11.3.0");
  CHECK(backend_library(windows, trt).filename() == "kirari_backend_tensorrt.dll");
  CHECK(backend_library(install_layout(Os::Linux, data), trt).filename() == "kirari_backend_tensorrt.so");
  CHECK(backend_library(install_layout(Os::MacOs, data), trt).filename() == "kirari_backend_tensorrt.so");
  CHECK(download_path(windows, kSha) == data / "downloads" / (kSha + ".part"));
}
