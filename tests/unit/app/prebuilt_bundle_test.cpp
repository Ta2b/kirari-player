#include "app/play/engines/prebuilt_bundle.h"

#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari;
using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

// Vecteurs signés hors du lecteur, avec la clé publique de l'exemple 1 de la RFC 8032 (clé de test).
constexpr std::string_view kKey = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
constexpr std::string_view kSignature =
    "73457a99bd9fc944e5ee86b0b62e36148bedf2f6c61218abd26bc1c83163ea49af61e8512c33f8de5a835574f63cb3890144"
    "ebac3c34c7875e70203c3e6d0d09";
constexpr std::string_view kTraverseSignature =
    "3330b04a246391817ba333762cc8006b828d423a2e9bf85c0509ceb4749b631eac291fc9f3fca788be203204662ebd3a07a"
    "8512a45e3470d664c48a5eb280f09";
constexpr std::string_view kDuplicateSignature =
    "4815be2163c1b180b0cb922577fee33046ad9fe50f6a009d5e823da7f611a656cb97c5ad9b0340889d56fe2145b1bcb4288"
    "72211772b9385349dd3d4d67c2506";
constexpr std::string_view kOversizeSignature =
    "349626cb0c587c4c6be61856dc92fb882198a738c36f193fbc0c5083b301400b50fb056875f89e89f61ea1f9d6457c6e86f"
    "0cb3da81a1bd34b72d0ecda7cc708";
constexpr std::string_view kBadDigestSignature =
    "d27bae3ed3aa7682452f2bea2706bab04f2d24c86e30cf360d2c9b8e67dc08c67946d641a1f3b82807726bc4e7a0a2ac087"
    "bd75cc7dbcaca72a2efcab2401a0f";
constexpr std::string_view kDigest = "ed9f6f25068608efd412958da4dfc19328ca3511251fa6d5f9c42baf230e32f8";
const std::string kName = "kirari-prebuilt-v1-" + std::string(64, 'a') + ".engine";

std::string entry(std::string_view name) {
  return "[[plan]]\nname = \"" + std::string(name) + "\"\nsize = 6\nsha256 = \"" + std::string(kDigest) +
         "\"\n";
}

void write(const fs::path& path, std::string_view text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

struct Bundle {
  fs::path parent = fs::temp_directory_path() / ("kirari-prebuilt-" + std::to_string(std::random_device{}()));
  fs::path dir = parent / "prebuilt";
  Bundle() {
    fs::create_directories(dir);
    record(entry(kName), kSignature);
    write(dir / kName, "engine");
  }
  ~Bundle() {
    std::error_code ignored;
    fs::remove_all(parent, ignored);
  }
  void record(std::string_view entries, std::string_view sig) {
    write(dir / "plans.toml", "version = 1\ntag = \"v1.2.3\"\n" + std::string(entries));
    write(dir / "plans.toml.sig", std::string(sig) + '\n');
  }
  auto read(std::string_view version = "1.2.3", std::vector<std::string> keys = {std::string(kKey)}) const {
    return read_verified_prebuilt_bundle(dir, version, keys);
  }
};

}  // namespace

TEST_CASE("Paquet préconstruit : manifeste signé pour cette version et ces clés", "[app][prebuilt]") {
  Bundle bundle;
  const auto verified = bundle.read();
  REQUIRE(verified);
  REQUIRE(verified->size() == 1);
  CHECK(verified->front().name == kName);
  CHECK(verified->front().path == bundle.dir / kName);
  CHECK(verified->front().size == 6);
  CHECK(verified->front().sha256 == kDigest);
  CHECK_FALSE(bundle.read("1.2.4"));
  CHECK_FALSE(bundle.read("1.2.3", {}));  // aucune clé encore autorisée (révocation)
  bundle.record(entry(kName), std::string(128, '0'));
  CHECK_FALSE(bundle.read());
}

TEST_CASE("Paquet préconstruit : même signé, un nom hors contrat ou en double est refusé",
          "[app][prebuilt]") {
  Bundle bundle;
  SECTION("traversée") {
    bundle.record(entry("../" + kName), kTraverseSignature);
  }
  SECTION("double") {
    bundle.record(entry(kName) + entry(kName), kDuplicateSignature);
  }
  CHECK_FALSE(bundle.read());
}

TEST_CASE("Paquet préconstruit : les tailles et empreintes gardent leur domaine, même signées",
          "[app][prebuilt]") {
  Bundle bundle;
  auto plan = entry(kName);
  SECTION("taille supérieure au runtime") {
    plan.replace(plan.find("size = 6"), 8, "size = 8589934593");
    bundle.record(plan, kOversizeSignature);
  }
  SECTION("empreinte hors domaine") {
    plan.replace(plan.find(kDigest), kDigest.size(), "bad");
    bundle.record(plan, kBadDigestSignature);
  }
  CHECK_FALSE(bundle.read());
}

TEST_CASE("Paquet préconstruit : absent ou lien symbolique", "[app][prebuilt]") {
  Bundle bundle;
  SECTION("pas de paquet") {
    fs::remove_all(bundle.dir);
    const auto absent = bundle.read();
    REQUIRE(absent);
    CHECK(absent->empty());
  }
  SECTION("manifeste absent") {
    fs::remove(bundle.dir / "plans.toml.sig");
    CHECK_FALSE(bundle.read());
  }
  SECTION("fichier lié") {
    const auto original = bundle.dir / "plans.toml";
    const auto outside = bundle.parent / "original.toml";
    fs::rename(original, outside);
    std::error_code ec;
    fs::create_symlink(outside, original, ec);
    if (ec) SKIP("liens symboliques indisponibles");
    CHECK_FALSE(bundle.read());
  }
  SECTION("dossier lié") {
    const auto outside = bundle.parent / "original";
    fs::rename(bundle.dir, outside);
    std::error_code ec;
    fs::create_directory_symlink(outside, bundle.dir, ec);
    if (ec) SKIP("liens symboliques indisponibles");
    CHECK_FALSE(bundle.read());
  }
}
