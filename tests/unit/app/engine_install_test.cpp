// Installation des moteurs et de RTX HDR depuis une archive locale (url file://, que curl sert
// comme un https) : le paquet complet, le SHA-256 faux, l'archive sans bibliothèque, la reprise
// d'un .part et le .part complet mais faux, puis le paquet RTX HDR importé dans le magasin des
// SDK. Sans curl ni tar sur le système, les cas sont sautés.
#include "app/play/engines/engine_install.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/engines/engine_tools.h"
#include "app/play/engines/engine_versions.h"
#include "core/model_index.h"
#include "french_ui.h"

using namespace kirari;
using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

// Une variable d'environnement, vide si absente (getenv est refusé par MSVC sous /WX).
std::string env_text(const char* name) {
#ifdef _WIN32
  char* value = nullptr;
  std::size_t length = 0;
  if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) return {};
  std::string text(value);
  std::free(value);
  return text;
#else
  const char* value = std::getenv(name);
  return value != nullptr ? std::string(value) : std::string();
#endif
}

std::string read_all(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_all(const fs::path& file, std::string_view bytes) {
  fs::create_directories(file.parent_path());
  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  out << bytes;
  REQUIRE(out.good());
}

// L'archive tar.gz du dossier source, par le tar du système ; sauté s'il manque.
fs::path pack(const fs::path& source, const fs::path& archive) {
  const auto tar = system_tool("tar");
  if (!tar) SKIP("tar absent du système");
  auto made = run_tool({.program = *tar,
                        .args = {"-czf", archive.string(), "-C", source.string(), "."},
                        .timeout = std::chrono::minutes(1)},
                       {}, {}, "tar");
  if (!made) FAIL(made.error().detail);
  return archive;
}

struct Fixture {
  explicit Fixture(std::string_view test)
      : root(fs::temp_directory_path() / std::format("kirari-engine-install-{}", test)) {
    std::error_code error;
    fs::remove_all(root, error);
    fs::create_directories(root / "data");
    catalog.layout = core::install_layout(host_os(), root / "data");
  }
  ~Fixture() {
    std::error_code error;
    fs::remove_all(root, error);
  }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;

  // Un paquet (TensorRT) dont l'archive tient la bibliothèque du backend et un fichier à côté.
  core::EnginePackage engine_package(bool with_library = true) {
    const fs::path source = root / "source";
    const fs::path library =
        core::backend_library(catalog.layout, core::EnginePackage{.engine = core::EngineId::TensorRt});
    if (with_library) write_all(source / library.filename(), "bibliothèque factice\n");
    write_all(source / "LICENCE.txt", "licence factice\n");
    return package_of(core::EngineId::TensorRt, pack(source, root / "tensorrt.tar.gz"));
  }

  core::EnginePackage package_of(core::EngineId engine, const fs::path& archive) {
    std::error_code error;
    return core::EnginePackage{.engine = engine,
                               .platform = catalog.layout.os,
                               .url = "file://" + archive.generic_string(),
                               .sha256 = core::sha256_file(archive).value(),
                               .size = fs::file_size(archive, error),
                               .version = "1.0"};
  }

  InstallProgress progress() {
    return InstallProgress{.report =
                               [this](float fraction, const std::string& stage) {
                                 fractions.push_back(fraction);
                                 stages.push_back(stage);
                               },
                           .allow_local_files = true};
  }

  fs::path root;
  EngineCatalog catalog;
  std::vector<float> fractions;
  std::vector<std::string> stages;
};

// Sauté quand le système n'a pas les outils ; échec sur tout autre refus.
template <class T>
const T& require_installed(const std::expected<T, Refusal>& result) {
  if (!result && result.error().code == RefusalCode::LibraryUnavailable) SKIP(result.error().detail);
  if (!result) FAIL(result.error().detail);
  return *result;
}

void require_done(const std::expected<void, Refusal>& result) {
  if (!result && result.error().code == RefusalCode::LibraryUnavailable) SKIP(result.error().detail);
  if (!result) FAIL(result.error().detail);
}

template <class T>
void require_refused(const std::expected<T, Refusal>& result, RefusalCode code) {
  if (!result && result.error().code == RefusalCode::LibraryUnavailable) SKIP(result.error().detail);
  REQUIRE_FALSE(result);
  INFO(result.error().detail);
  CHECK(result.error().code == code);
}

}  // namespace

namespace {

// Une « roue » factice : un préfixe de remplissage, puis les octets du membre ; curl en lit la plage.
struct Wheel {
  explicit Wheel(Fixture& f, std::string_view member, bool deflated) : fixture(f) {
    path = f.root / (deflated ? "roue-deflate.whl" : "roue-stockee.whl");
    constexpr std::string_view kPrefix = "PK-entete-";
    write_all(path, std::string(kPrefix) + std::string(member) + "-fin-de-la-roue");
    file.engine = core::EngineId::TensorRt;
    file.platform = f.catalog.layout.os;
    file.url = "file://" + path.generic_string();
    file.data_offset = kPrefix.size();
    file.packed_size = member.size();
    file.deflated = deflated;
  }
  Fixture& fixture;
  fs::path path;
  core::VendorFile file;
};

constexpr std::string_view kDeflated{"\x4b\x4c\x4a\x4e\x44\x45\x00", 7};  // « abcabcabcabcabcabc »
constexpr std::string_view kPlain = "abcabcabcabcabcabc";

}  // namespace

TEST_CASE("Fichier tiers : la plage d'une roue, décompressée et vérifiée", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("tiers");
  Wheel wheel(f, kDeflated, true);
  wheel.file.name = "libtiers.so.1";
  wheel.file.size = kPlain.size();
  wheel.file.sha256 = core::sha256_hex(kPlain);
  const fs::path dest = f.root / "sortie" / "libtiers.so.1";
  fs::create_directories(dest.parent_path());
  require_done(fetch_vendor_file(wheel.file, dest, f.root / "tmp", f.progress()));
  CHECK(read_all(dest) == kPlain);
  CHECK_FALSE(fs::exists(fs::path(dest.string() + ".partiel")));

  // Un membre stocké se recopie tel quel.
  Wheel stored(f, kPlain, false);
  stored.file.name = "stocke.so";
  stored.file.size = kPlain.size();
  stored.file.sha256 = core::sha256_hex(kPlain);
  require_done(fetch_vendor_file(stored.file, f.root / "sortie" / "stocke.so", f.root / "tmp", f.progress()));
  CHECK(read_all(f.root / "sortie" / "stocke.so") == kPlain);
  // P3.7 : un .part laissé par une coupure se reprend par plage, sans repartir de zéro.
  Wheel cut(f, kPlain, false);
  cut.file.name = "reprise.so";
  cut.file.size = kPlain.size();
  cut.file.sha256 = core::sha256_hex(kPlain);
  fs::create_directories(f.root / "tmp");
  std::ofstream(f.root / "tmp" / (cut.file.sha256 + ".part"), std::ios::binary) << kPlain.substr(0, 5);
  require_done(fetch_vendor_file(cut.file, f.root / "sortie" / "reprise.so", f.root / "tmp", f.progress()));
  CHECK(read_all(f.root / "sortie" / "reprise.so") == kPlain);

  // Un SHA-256 faux ne laisse rien à l'arrivée.
  core::VendorFile wrong = wheel.file;
  wrong.sha256 = core::sha256_hex("autre");
  const fs::path refused = f.root / "sortie" / "faux.so";
  require_refused(fetch_vendor_file(wrong, refused, f.root / "tmp", f.progress()), RefusalCode::HashMismatch);
  CHECK_FALSE(fs::exists(refused));
  CHECK_FALSE(fs::exists(fs::path(refused.string() + ".partiel")));

  // Une plage qui dépasse la roue est refusée, et rien n'arrive à destination.
  core::VendorFile beyond = wheel.file;
  beyond.data_offset = fs::file_size(wheel.path) + 10;
  const auto outside = fetch_vendor_file(beyond, f.root / "sortie" / "loin.so", f.root / "tmp", f.progress());
  if (!outside && outside.error().code == RefusalCode::LibraryUnavailable) SKIP(outside.error().detail);
  CHECK_FALSE(outside);
  CHECK_FALSE(fs::exists(f.root / "sortie" / "loin.so"));
}

TEST_CASE("Fichier tiers : un .part d'une autre version et un flux trop long sont refusés (A06-04, A06-05)",
          "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("tiers-garde");
  // Le .part d'un autre fichier au même nom (une autre version de TensorRT) ne se reprend pas : nommé par
  // l'empreinte, il n'est pas celui-ci.
  Wheel next(f, kPlain, false);
  next.file.name = "nvinfer.so";
  next.file.size = kPlain.size();
  next.file.sha256 = core::sha256_hex(kPlain);
  fs::create_directories(f.root / "tmp");
  fs::create_directories(f.root / "sortie");
  std::ofstream(f.root / "tmp" / "nvinfer.so.part", std::ios::binary) << "XXXXX";
  require_done(fetch_vendor_file(next.file, f.root / "sortie" / "nvinfer.so", f.root / "tmp", f.progress()));
  CHECK(read_all(f.root / "sortie" / "nvinfer.so") == kPlain);

  // Un flux qui décompresse plus que la taille de l'index s'arrête là, refusé.
  Wheel bomb(f, kDeflated, true);
  bomb.file.name = "bombe.so";
  bomb.file.size = 4;
  bomb.file.sha256 = core::sha256_hex(kPlain.substr(0, 4));
  require_refused(fetch_vendor_file(bomb.file, f.root / "sortie" / "bombe.so", f.root / "tmp", f.progress()),
                  RefusalCode::HashMismatch);
  CHECK_FALSE(fs::exists(f.root / "sortie" / "bombe.so"));
}

TEST_CASE("Téléchargements : ce que l'index ne nomme plus est retiré, le reste gardé (A06-04)",
          "[app][install]") {
  Fixture f("purge");
  const std::string kept(64, 'a');
  const std::string stale(64, 'b');
  f.catalog.packages.push_back(core::EnginePackage{.engine = core::EngineId::TensorRt, .sha256 = kept});
  fs::create_directories(f.catalog.layout.downloads);
  std::ofstream(f.catalog.layout.downloads / (kept + ".part")) << "x";
  std::ofstream(f.catalog.layout.downloads / (stale + ".part")) << "x";
  std::ofstream(f.catalog.layout.downloads / (stale + ".morceau")) << "x";
  std::ofstream(f.catalog.layout.downloads / "notes.txt") << "x";
  // C35-04 : un fichier ou un dossier de l'utilisateur nommé par une empreinte n'est pas à nous.
  std::ofstream(f.catalog.layout.downloads / (stale + ".iso")) << "x";
  std::ofstream(f.catalog.layout.downloads / stale) << "x";
  fs::create_directories(f.catalog.layout.downloads / (stale + ".part.d"));
  fs::create_directories(f.catalog.layout.downloads / (std::string(64, 'c') + ".part"));
  CHECK(purge_stale_downloads(f.catalog) == 2);
  CHECK(fs::exists(f.catalog.layout.downloads / (kept + ".part")));
  CHECK(fs::exists(f.catalog.layout.downloads / "notes.txt"));
  CHECK(fs::exists(f.catalog.layout.downloads / (stale + ".iso")));
  CHECK(fs::exists(f.catalog.layout.downloads / stale));
  CHECK(fs::exists(f.catalog.layout.downloads / (std::string(64, 'c') + ".part")));
  CHECK_FALSE(fs::exists(f.catalog.layout.downloads / (stale + ".part")));
}

TEST_CASE("Installation : les fichiers tiers de l'architecture du GPU rejoignent le module",
          "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("tiers-installation");
  const core::EnginePackage package = f.engine_package();
  Wheel wheel(f, kPlain, false);
  const auto vendor = [&](std::string name, std::string arch) {
    core::VendorFile file = wheel.file;
    file.name = std::move(name);
    file.arch = std::move(arch);
    file.size = kPlain.size();
    file.sha256 = core::sha256_hex(kPlain);
    return file;
  };
  f.catalog.vendor_files = {vendor("commun.so", ""), vendor("ada.so", "sm89"),
                            vendor("blackwell.so", "sm120")};
  InstallProgress progress = f.progress();
  progress.cuda_arch = "sm89";
  const fs::path library = require_installed(install_package(f.catalog, package, progress));
  const fs::path target = core::engine_dir(f.catalog.layout, package);
  CHECK(fs::exists(library));
  CHECK(read_all(target / "commun.so") == kPlain);
  CHECK(read_all(target / "ada.so") == kPlain);
  CHECK_FALSE(fs::exists(target / "blackwell.so"));

  // Un fichier tiers refusé fait échouer l'installation, sans dossier à moitié rempli.
  Fixture g("tiers-refuse");
  const core::EnginePackage other = g.engine_package();
  Wheel bad(g, kPlain, false);
  bad.file.name = "faux.so";
  bad.file.size = kPlain.size();
  bad.file.sha256 = core::sha256_hex("autre");
  g.catalog.vendor_files = {bad.file};
  require_refused(install_package(g.catalog, other, g.progress()), RefusalCode::HashMismatch);
  CHECK_FALSE(installed(g.catalog, other));
}

TEST_CASE("Installation : un paquet complet depuis une archive locale", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("complet");
  const core::EnginePackage package = f.engine_package();
  // Une version déjà extraite, à moitié, est remplacée entière.
  const fs::path target = core::engine_dir(f.catalog.layout, package);
  write_all(target / "reste.txt", "vieux\n");

  const fs::path library = require_installed(install_package(f.catalog, package, f.progress()));
  CHECK(library == core::backend_library(f.catalog.layout, package));
  CHECK(read_all(library) == "bibliothèque factice\n");
  CHECK(fs::exists(target / "LICENCE.txt"));
  CHECK_FALSE(fs::exists(target / "reste.txt"));
  CHECK(installed(f.catalog, package));
  CHECK_FALSE(fs::exists(core::download_path(f.catalog.layout, package.sha256)));
  CHECK_FALSE(fs::exists(fs::path(target.string() + ".partiel")));
  REQUIRE_FALSE(f.fractions.empty());
  CHECK(f.fractions.front() == 0.0F);
  CHECK(f.fractions.back() == 1.0F);
  CHECK(std::ranges::is_sorted(f.fractions));
  CHECK(f.stages.back() == "tensorrt installé");
}

TEST_CASE("Installation : archive TensorRT refusée avec un modèle ou un autre backend", "[app][install]") {
  for (const auto extra :
       {"rife_v4.26.onnx", "kirari_backend_zml.so", "kirari_backend_triton.dll", "trtexec"}) {
    Fixture f("archive-extra");
    f.engine_package();
    write_all(f.root / "source" / extra, "fichier hors production");
    const auto package =
        f.package_of(core::EngineId::TensorRt, pack(f.root / "source", f.root / "extra.tar.gz"));
    require_refused(install_package(f.catalog, package, f.progress()), RefusalCode::FieldOutOfRange);
    CHECK_FALSE(installed(f.catalog, package));
  }
}

TEST_CASE("Installation : le paquet installé et sa licence restent notés à côté du moteur",
          "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("note");
  core::EnginePackage package = f.engine_package();
  CHECK_FALSE(installed_package(f.catalog, package));
  package.license = "https://exemple.invalid/licence";
  require_installed(install_package(f.catalog, package, f.progress()));
  CHECK(installed_package(f.catalog, package) ==
        InstalledPackage{.sha256 = package.sha256, .license = "https://exemple.invalid/licence"});
}

TEST_CASE("Installation : un SHA-256 faux refuse le paquet et jette le fichier", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("sha");
  core::EnginePackage package = f.engine_package();
  package.sha256 = std::string(64, 'a');
  require_refused(install_package(f.catalog, package, f.progress()), RefusalCode::HashMismatch);
  // Un fichier faux ne se reprend pas : effacé, le prochain essai repart de zéro.
  CHECK_FALSE(fs::exists(core::download_path(f.catalog.layout, package.sha256)));
  CHECK_FALSE(fs::exists(core::engine_dir(f.catalog.layout, package)));
  CHECK_FALSE(installed(f.catalog, package));
}

TEST_CASE("Installation : une taille fausse refuse le paquet", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("taille");
  core::EnginePackage package = f.engine_package();
  package.size += 1;
  require_refused(install_package(f.catalog, package, f.progress()), RefusalCode::HashMismatch);
  CHECK_FALSE(fs::exists(core::download_path(f.catalog.layout, package.sha256)));
}

TEST_CASE("Installation : une archive sans la bibliothèque du backend est refusée", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("sans-bibliotheque");
  const core::EnginePackage package = f.engine_package(false);
  const auto result = install_package(f.catalog, package, f.progress());
  require_refused(result, RefusalCode::HashMismatch);
  CHECK(result.error().detail.contains("kirari_backend_tensorrt"));
  const fs::path target = core::engine_dir(f.catalog.layout, package);
  CHECK_FALSE(fs::exists(target));
  CHECK_FALSE(fs::exists(fs::path(target.string() + ".partiel")));
  CHECK_FALSE(installed(f.catalog, package));
}

TEST_CASE("Installation : un .part interrompu reprend où il en était", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("reprise");
  const core::EnginePackage package = f.engine_package();
  const std::string archive = read_all(f.root / "tensorrt.tar.gz");
  const std::size_t head = archive.size() * 2 / 5;
  // Le .part tient le début de l'archive ; le serveur en sert une copie dont ce début est faux :
  // seule une reprise à la bonne position rend un fichier dont le SHA-256 est le bon.
  write_all(core::download_path(f.catalog.layout, package.sha256), std::string_view(archive).substr(0, head));
  write_all(f.root / "serveur.bin", std::string(head, '\0') + archive.substr(head));
  core::EnginePackage served = package;
  served.url = "file://" + (f.root / "serveur.bin").generic_string();
  const fs::path library = require_installed(install_package(f.catalog, served, f.progress()));
  CHECK(read_all(library) == "bibliothèque factice\n");
  CHECK_FALSE(fs::exists(core::download_path(f.catalog.layout, package.sha256)));
}

TEST_CASE("Installation : un .part complet mais faux repart de zéro", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("part-faux");
  const core::EnginePackage package = f.engine_package();
  write_all(core::download_path(f.catalog.layout, package.sha256), std::string(package.size + 7, 'x'));
  const fs::path library = require_installed(install_package(f.catalog, package, f.progress()));
  CHECK(read_all(library) == "bibliothèque factice\n");
  CHECK_FALSE(fs::exists(core::download_path(f.catalog.layout, package.sha256)));
}

TEST_CASE("Installation : un .part déjà complet et juste s'installe sans transfert", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("part-juste");
  const core::EnginePackage package = f.engine_package();
  write_all(core::download_path(f.catalog.layout, package.sha256), read_all(f.root / "tensorrt.tar.gz"));
  core::EnginePackage unreachable = package;
  unreachable.url = "file://" + (f.root / "absent.bin").generic_string();
  const fs::path library = require_installed(install_package(f.catalog, unreachable, f.progress()));
  CHECK(read_all(library) == "bibliothèque factice\n");
  CHECK(std::ranges::none_of(f.stages, [](const std::string& s) { return s.starts_with("téléchargement"); }));
}

TEST_CASE("Installation : une archive inaccessible est un refus de transfert", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("inaccessible");
  core::EnginePackage package = f.engine_package();
  package.url = "file://" + (f.root / "absent.bin").generic_string();
  require_refused(install_package(f.catalog, package, f.progress()), RefusalCode::DecodeFailed);
  CHECK_FALSE(installed(f.catalog, package));
}

// Les index de tools/release/nvidia-vendor contre pypi.nvidia.com (réseau, ~0,8 Go pour une carte
// sm89) : caché, à lancer à la main (« [.vendor] »). Chaque fichier de la carte est tiré par sa
// plage, décompressé, et son SHA-256 est comparé à l'index.
TEST_CASE("Fichiers tiers : les index de NVIDIA se téléchargent et se vérifient", "[.vendor][app][install]") {
  kirari::app::play::FrenchUi french;
  // Lancé depuis le dossier de construction (build/<préréglage>) ; KIRARI_VENDOR_DIR en prend un autre.
  const std::string custom = env_text("KIRARI_VENDOR_DIR");
  const fs::path dir = !custom.empty() ? fs::path(custom) : fs::path("../../tools/release/nvidia-vendor");
  REQUIRE(fs::exists(dir / "tensorrt-linux-x64.lock"));
  Fixture f("vendor-reel");
  std::uint64_t downloaded = 0;
  for (const auto& [os, lock, arch] : {std::tuple{core::Os::Linux, "tensorrt-linux-x64.lock", "sm89"},
                                       std::tuple{core::Os::Windows, "tensorrt-windows-x64.lock", "sm89"}}) {
    const auto index = core::read_engine_index("version = 1\n" + read_all(dir / lock));
    REQUIRE(index);
    for (const auto& skipped : index->skipped) WARN("écartée : " << skipped.detail);
    const auto files = core::vendor_files_for(index->vendor_files, core::EngineId::TensorRt, os, arch);
    CAPTURE(lock);
    REQUIRE(files.size() ==
            8);  // constructeur, libnvinfer, plugin, onnxparser, ptx, sm89, nvrtc, nvrtc-builtins
    std::uint64_t packed = 0;
    for (const auto& file : files) packed += file.packed_size;
    INFO(std::format("{} : {} fichiers, {} Mo à télécharger", lock, files.size(), packed >> 20));
    if (os != host_os()) continue;  // le téléchargement réel : ceux de cet OS seulement
    // KIRARI_VENDOR_OUT : garder les fichiers tirés (pour essayer le moteur depuis un dossier composé ainsi).
    const std::string keep = env_text("KIRARI_VENDOR_OUT");
    const fs::path out = !keep.empty() ? fs::path(keep) : f.root / "tiers";
    fs::create_directories(out);
    for (const auto& file : files) {
      const auto start = std::chrono::steady_clock::now();
      require_done(fetch_vendor_file(file, out / file.name, f.root / "tmp", f.progress()));
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      WARN(std::format("{} : {} Mo (paquet {} Mo) en {:.0f} s", file.name, file.size >> 20,
                       file.packed_size >> 20, seconds));
      CHECK(fs::file_size(out / file.name) == file.size);
      CHECK(core::sha256_file(out / file.name).value() == file.sha256);
      downloaded += file.packed_size;
    }
  }
  WARN(std::format("total transféré : {} Mo", downloaded >> 20));
}

// Le paquet TensorRT construit par package-linux.sh, installé par install_package : l'archive locale
// (file://) pour notre module, les fichiers de NVIDIA tirés pour de bon de pypi.nvidia.com. Caché :
// KIRARI_PACKAGE_DIR = le dossier de sortie du script (engines.lock et archives).
TEST_CASE("Paquet TensorRT du script : installation réelle en lien direct", "[.package][app][install]") {
  kirari::app::play::FrenchUi french;
  const std::string given = env_text("KIRARI_PACKAGE_DIR");
  if (given.empty()) SKIP("KIRARI_PACKAGE_DIR non défini");
  const fs::path dir(given);
  Fixture f("paquet-reel");
  const auto index = core::read_engine_index(read_all(dir / "engines.lock"));
  REQUIRE(index);
  const core::EnginePackage* found =
      core::find_package(index->packages, core::EngineId::TensorRt, f.catalog.layout.os);
  REQUIRE(found != nullptr);
  core::EnginePackage package = *found;
  package.url = "file://" + (dir / "kirari-engine-tensorrt-linux-x64.tar.gz").generic_string();
  f.catalog.packages = {package};
  f.catalog.vendor_files = index->vendor_files;
  InstallProgress progress = f.progress();
  progress.cuda_arch = "sm89";
  WARN(std::format("à télécharger pour sm89 : {} Mo", download_bytes(f.catalog, package, "sm89") >> 20));
  const auto installed_library = install_package(f.catalog, package, progress);
  REQUIRE(installed_library);
  const fs::path target = core::engine_dir(f.catalog.layout, package);
  std::string listing;
  for (const auto& entry : fs::directory_iterator(target))
    listing += std::format("{} ({} Mo) ; ", entry.path().filename().string(), fs::file_size(entry) >> 20);
  WARN("dossier installé : " + target.string());
  WARN(listing);
  CHECK(fs::exists(target / "kirari_backend_tensorrt.so"));
  CHECK(fs::exists(target / "libnvinfer.so.11"));
  CHECK(fs::exists(target / "libnvinfer_plugin.so.11"));
  CHECK(fs::exists(target / "libnvonnxparser.so.11"));
  CHECK(fs::exists(target / "libnvinfer_builder_resource_sm89.so.11.5.0"));
  CHECK_FALSE(fs::exists(target / "libnvinfer_builder_resource_sm120.so.11.5.0"));
  CHECK(fs::exists(target / "libnvrtc.so.13"));
  CHECK(fs::exists(target / "trtexec"));
  if (const std::string keep = env_text("KIRARI_PACKAGE_KEEP"); !keep.empty())
    fs::copy(target, keep, fs::copy_options::recursive);
}

TEST_CASE("Espace : le pic compte le décompressé et l'ancienne version, pas seulement le téléchargement",
          "[app][install][space]") {
  kirari::app::play::FrenchUi french;
  EngineCatalog catalog;
  catalog.layout = core::install_layout(host_os(), "/d");
  const auto vendor = [&](std::string name, std::uint64_t packed, std::uint64_t size, std::string arch = "") {
    core::VendorFile file;
    file.engine = core::EngineId::TensorRt;
    file.platform = host_os();
    file.name = std::move(name);
    file.packed_size = packed;
    file.size = size;
    file.arch = std::move(arch);
    catalog.vendor_files.push_back(std::move(file));
  };
  constexpr std::uint64_t kMo = 1U << 20;
  // Les chiffres de TensorRT 11.3 pour une carte sm89 : 739 Mo tirés, 1250 Mo une fois décompressés.
  vendor("libnvinfer.so.11", 306 * kMo, 663 * kMo);
  vendor("builder_resource_ptx", 206 * kMo, 230 * kMo);
  vendor("builder_resource_sm89", 157 * kMo, 180 * kMo, "sm89");
  vendor("builder_resource_sm120", 230 * kMo, 257 * kMo, "sm120");  // pas pour cette carte
  core::EnginePackage package;
  package.engine = core::EngineId::TensorRt;
  package.size = 2 * kMo;

  const InstallSpace fresh = install_space(catalog, package, "sm89");
  CHECK(fresh.download == (2 + 306 + 206 + 157) * kMo);  // sm120 ignoré
  CHECK(fresh.installed >= (663 + 230 + 180) * kMo);     // le décompressé, pas le téléchargé
  CHECK(fresh.peak > fresh.installed);                   // le fichier en cours de copie s'ajoute
  CHECK(fresh.peak > fresh.download * 15 / 10);          // bien plus que ce que l'écran annonçait
  // Une version déjà installée est gardée jusqu'à la fin : elle compte.
  const InstallSpace again = install_space(catalog, package, "sm89", fresh.installed);
  CHECK(again.peak > 2 * fresh.installed);
}

TEST_CASE("Espace : un fichier tiers repris par lien dur ne compte ni au téléchargement ni au pic (A06-06)",
          "[app][install][space]") {
  EngineCatalog catalog;
  catalog.layout = core::install_layout(host_os(), "/d");
  constexpr std::uint64_t kMo = 1U << 20;
  core::VendorFile big;
  big.engine = core::EngineId::TensorRt;
  big.platform = host_os();
  big.name = "libnvinfer.so.11";
  big.packed_size = 306 * kMo;
  big.size = 663 * kMo;
  catalog.vendor_files.push_back(big);
  core::EnginePackage package;
  package.engine = core::EngineId::TensorRt;
  package.size = 2 * kMo;
  const std::filesystem::path root = std::filesystem::temp_directory_path() / "kirari-space-linked";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root / "11.2");
  {
    std::ofstream(root / "11.2" / big.name) << "";
  }
  std::filesystem::resize_file(root / "11.2" / big.name, big.size);  // creux : aucune place prise

  const InstallSpace fresh = install_space(catalog, package, "sm89");
  const InstallSpace linked = install_space(catalog, package, "sm89", big.size, root);
  CHECK(linked.download == package.size);
  CHECK(linked.installed == fresh.installed);  // le dossier final a la même taille apparente
  CHECK(linked.peak < fresh.peak);  // l'ancienne version compte, mais rien ne se tire ni ne se copie
  // Une autre taille : pas le même fichier, il se télécharge.
  std::filesystem::resize_file(root / "11.2" / big.name, big.size - 1);
  CHECK(install_space(catalog, package, "sm89", big.size, root).download == fresh.download);
  std::filesystem::remove_all(root);
}

TEST_CASE("Espace : refus net avec les chiffres, avant tout téléchargement", "[app][install][space]") {
  kirari::app::play::FrenchUi french;
  const InstallSpace space{.download = 742ULL << 20, .installed = 1250ULL << 20, .peak = 1400ULL << 20};
  CHECK(check_space(space, 2ULL << 30, "/d"));  // 2 Go : assez
  const auto refused = check_space(space, 300ULL << 20, "/d");
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::InsufficientSpace);
  CHECK(refused.error().detail.contains("1.4 Go"));
  CHECK(refused.error().detail.contains("300 Mo"));
  CHECK(refused.error().detail.contains("742 Mo"));
  CHECK(format_size(742ULL << 20) == "742 Mo");
  CHECK(format_size(1536ULL << 20) == "1.5 Go");
}

TEST_CASE("Installation : sans place, rien n'est tiré et le moteur reste absent", "[app][install][space]") {
  kirari::app::play::FrenchUi french;
  Fixture f("sans-place");
  core::EnginePackage package = f.engine_package();
  package.size = std::numeric_limits<std::uint64_t>::max() / 16;  // un paquet qu'aucun disque ne tient
  InstallProgress progress = f.progress();
  const auto installed = install_package(f.catalog, package, progress);
  REQUIRE_FALSE(installed);
  CHECK(installed.error().code == RefusalCode::InsufficientSpace);
  CHECK_FALSE(fs::exists(core::engine_dir(f.catalog.layout, package)));
}

TEST_CASE("Dossier d'installation des moteurs : le catalogue installe là", "[app][install][space]") {
  kirari::app::play::FrenchUi french;
  const fs::path data = fs::temp_directory_path() / "kirari-catalogue-data";
  const fs::path moved = fs::temp_directory_path() / "kirari-catalogue-moteurs";
  const EngineCatalog catalog = load_catalog(data / "absent.lock", data, moved);
  const EngineCatalog plain = load_catalog(data / "absent.lock", data);
  CHECK(catalog.layout.engines.string().starts_with(moved.string()));
  CHECK(catalog.layout.downloads.string().starts_with(moved.string()));
  CHECK(plain.layout.engines.string().starts_with(data.string()));
}

TEST_CASE("Architecture : lue, sinon déduite du nom, sinon ptx — jamais toutes", "[app][install]") {
  kirari::app::play::FrenchUi french;
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 4050 Laptop GPU") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 4070 Ti") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3060") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 2070") == "sm75");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 5080") == "sm120");
  // « a100 » est un mot entier : une RTX A1000 est une Ampere sm86, pas une A100 sm80 (B06-06, B37-04).
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A1000") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A1000 Laptop GPU") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A2000") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA A100-SXM4-80GB") == "sm80");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA A100") == "sm80");
  // Les exceptions à la règle par série (A37-03).
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 2050") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3050 A Laptop GPU") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3050 Laptop GPU") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("AMD Radeon RX 7900").empty());
  // Présomption du FP8 à l'accueil, même règle que le moteur (A37-02, A37-12).
  CHECK_FALSE(kirari::app::play::fp8_presumed("NVIDIA GeForce RTX 3080"));
  CHECK_FALSE(kirari::app::play::fp8_presumed("NVIDIA GeForce RTX 2050"));
  CHECK(kirari::app::play::fp8_presumed("NVIDIA GeForce RTX 3050 A Laptop GPU"));
  // RTX 50 : pas de FP8 tant qu'aucune mesure ne le justifie (B21-01), même règle que gpu::fp8_allowed.
  CHECK_FALSE(kirari::app::play::fp8_presumed("NVIDIA GeForce RTX 5080"));
  CHECK(kirari::app::play::fp8_presumed("NVIDIA GeForce RTX 4060"));
  CHECK(kirari::app::play::span_fp8_presumed("NVIDIA GeForce RTX 4070 Ti"));
  CHECK_FALSE(
      kirari::app::play::span_fp8_presumed("NVIDIA GeForce RTX 5080"));  // pas avant une mesure (A37-01)
  CHECK_FALSE(kirari::app::play::span_fp8_presumed("NVIDIA GeForce RTX 3060"));
  // Le b8f64 en FP8 par défaut : TensorRT en service, Ada, et un paquet Linux (sous Windows, aucun noyau).
#if defined(__linux__)
  CHECK(kirari::app::play::span_fp8_default("NVIDIA GeForce RTX 4070 Ti", true));
#else
  CHECK_FALSE(kirari::app::play::span_fp8_default("NVIDIA GeForce RTX 4070 Ti", true));
#endif
  CHECK_FALSE(kirari::app::play::span_fp8_default("NVIDIA GeForce RTX 4070 Ti", false));
  CHECK_FALSE(kirari::app::play::span_fp8_default("NVIDIA GeForce RTX 3060", true));
  CHECK(kirari::app::play::effective_cuda_arch("sm90", "RTX 4050") == "sm90");
  CHECK(kirari::app::play::effective_cuda_arch("", "NVIDIA GeForce RTX 4050 Laptop GPU") == "sm89");
  CHECK(kirari::app::play::effective_cuda_arch("", "inconnue") == "ptx");
}

TEST_CASE("Proxy manuel de Windows : celui de https, ou celui de tous (P3.7)", "[app][install]") {
  CHECK(kirari::app::play::proxy_from_setting("proxy.local:3128") == "proxy.local:3128");
  CHECK(kirari::app::play::proxy_from_setting("http=a:80;https=b:443") == "b:443");
  CHECK_FALSE(kirari::app::play::proxy_from_setting("http=a:80"));
  CHECK_FALSE(kirari::app::play::proxy_from_setting(""));
}

TEST_CASE("Proxy manuel de KDE : lu dans kioslaverc comme sous Windows (C34-12)", "[app][install]") {
  using kirari::app::play::kde_proxy;
  constexpr std::string_view kManual =
      "[General]\nhttpsProxy=autre\n\n[Proxy Settings]\nProxyType=1\nhttpProxy=http://a 80\n"
      "httpsProxy=http://proxy.corp 3128\r\nNoProxyFor=localhost\n";
  CHECK(kde_proxy(kManual) == "http://proxy.corp:3128");
  // Le même proxy pour tous : seul httpProxy est écrit.
  CHECK(kde_proxy("[Proxy Settings]\nProxyType=1\nhttpProxy=http://p.lan:8080\n") == "http://p.lan:8080");
  // Aucun, script PAC, détection, environnement : rien.
  for (const char* type : {"0", "2", "3", "4"})
    CHECK_FALSE(kde_proxy(std::string("[Proxy Settings]\nProxyType=") + type + "\nhttpsProxy=http://p 1\n"));
  CHECK_FALSE(kde_proxy("[Proxy Settings]\nProxyType=1\n"));
  CHECK_FALSE(kde_proxy(""));
}

TEST_CASE("Fichier tiers repris d'une version installée à SHA égal (P3.8)", "[app][install]") {
  Fixture f("reprise-sha");
  const fs::path root = f.root / "backends" / "tensorrt";
  fs::create_directories(root / "1.0");
  write_all(root / "1.0" / "libnvinfer.so", std::string(kPlain));
  core::VendorFile file{.name = "libnvinfer.so", .size = kPlain.size(), .sha256 = core::sha256_hex(kPlain)};
  const fs::path dest = root / "1.1.partiel" / "libnvinfer.so";
  CHECK(kirari::app::play::reuse_vendor_file(file, dest, root, {}));
  CHECK(read_all(dest) == kPlain);
  file.sha256 = core::sha256_hex("autre");
  CHECK_FALSE(kirari::app::play::reuse_vendor_file(file, root / "1.2.partiel" / "libnvinfer.so", root, {}));
}

TEST_CASE("curl du lecteur : https seulement, file:// réservé aux tests (B06-10)", "[app][install]") {
  const auto proto = [](const std::vector<std::string>& args) {
    const auto it = std::ranges::find(args, "--proto");
    return it == args.end() ? std::string() : *std::next(it);
  };
  CHECK(proto(curl_download_args()) == "=https");
  CHECK(proto(curl_download_args(true)) == "=https,file");
  const std::vector<std::string> args = curl_download_args();
  const auto redir = std::ranges::find(args, "--proto-redir");
  REQUIRE(redir != args.end());
  CHECK(*std::next(redir) == "=https");
}

// C06-05 : l'archive du moteur reste tant que l'échange n'a pas réussi ; un fichier tiers refusé ne la
// retélécharge pas à l'essai suivant.
TEST_CASE("Installation : l'archive reste si un fichier tiers échoue (C06-05)", "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("archive-gardee");
  const core::EnginePackage package = f.engine_package();
  Wheel bad(f, kPlain, false);
  bad.file.name = "faux.so";
  bad.file.size = kPlain.size();
  bad.file.sha256 = core::sha256_hex("autre");
  f.catalog.vendor_files = {bad.file};
  require_refused(install_package(f.catalog, package, f.progress()), RefusalCode::HashMismatch);
  CHECK(fs::exists(
      core::download_path(f.catalog.layout, package.sha256)));  // gardée, vérifiée au prochain essai
  CHECK_FALSE(installed(f.catalog, package));
  // Le fichier tiers corrigé : l'installation réussit depuis l'archive, qui part avec l'échange.
  f.catalog.vendor_files.clear();
  require_installed(install_package(f.catalog, package, f.progress()));
  CHECK_FALSE(fs::exists(core::download_path(f.catalog.layout, package.sha256)));
}

// C06-03 : la note garde l'architecture ; un GPU d'une autre architecture rend le paquet à compléter.
TEST_CASE("Installation : changer d'architecture de GPU rend le paquet à compléter (C06-03)",
          "[app][install]") {
  kirari::app::play::FrenchUi french;
  Fixture f("architecture-note");
  const core::EnginePackage package = f.engine_package();
  InstallProgress progress = f.progress();
  progress.cuda_arch = "sm86";
  require_installed(install_package(f.catalog, package, progress));
  CHECK(installed_package(f.catalog, package)->arch == "sm86");
  CHECK(installed_state(f.catalog, package, "sm86").state == PackageState::Current);
  CHECK(installed_state(f.catalog, package).state ==
        PackageState::Current);  // sans architecture : pas comparée
  const InstalledState moved = installed_state(f.catalog, package, "sm89");
  CHECK(moved.state == PackageState::Replaced);
  CHECK(moved.missing.find("sm86") != std::string::npos);
}

// C06-09 : un .part déjà sur le disque a déjà réduit la place libre ; il ne compte plus dans le pic.
TEST_CASE("Espace : un .part déjà tiré ne compte plus (C06-09)", "[app][install][space]") {
  const fs::path root = fs::temp_directory_path() / "kirari-space-part";
  fs::remove_all(root);
  EngineCatalog catalog;
  catalog.layout = core::install_layout(host_os(), root);
  constexpr std::uint64_t kMo = 1U << 20;
  core::EnginePackage package;
  package.engine = core::EngineId::TensorRt;
  package.size = 900 * kMo;
  package.sha256 = std::string(64, 'a');
  const InstallSpace fresh = install_space(catalog, package, "sm89");
  fs::create_directories(catalog.layout.downloads);
  {
    std::ofstream(core::download_path(catalog.layout, package.sha256)) << "";
  }
  fs::resize_file(core::download_path(catalog.layout, package.sha256), 800 * kMo);  // creux
  const InstallSpace resumed = install_space(catalog, package, "sm89");
  CHECK(resumed.download == 100 * kMo);
  CHECK(resumed.peak < fresh.peak);
  CHECK(fresh.peak - resumed.peak >= 800 * kMo);
  fs::remove_all(root);
}

TEST_CASE("curl : le proxy se demande pour l'hôte réellement tiré (C06-08)", "[app][install]") {
  CHECK(url_host("https://github.com/o/r/releases/download/v1/x.tar.gz") == "github.com");
  CHECK(url_host("https://pypi.nvidia.com/tensorrt/x.whl") == "pypi.nvidia.com");
  CHECK(url_host("https://user@objects.example.net:8443/a?b#c") == "objects.example.net");
  CHECK(url_host("file:///tmp/x").empty());
  CHECK(url_host("sans-schema").empty());
}
