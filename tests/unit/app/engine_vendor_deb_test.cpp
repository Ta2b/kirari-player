// Paquet Debian factice : aucun réseau externe, ni outil d'installation système.
#ifdef __linux__
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <stop_token>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "app/play/engines/engine_install.h"
#include "app/play/engines/engine_tools.h"
#include "app/play/engines/engine_versions.h"
#include "app/play/i18n/i18n.h"
#include "core/model_index.h"

using namespace kirari;
using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

constexpr std::string_view kMember = "./usr/bin/trtexec";
constexpr std::string_view kPayload = "abc";
constexpr std::string_view kMemberSha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
constexpr std::string_view kDebUrl =
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/"
    "libnvinfer-bin_11.5.0.63-1+cuda13.5_amd64.deb";

void write_all(const fs::path& path, std::string_view content) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
  REQUIRE(out.good());
}

std::string read_all(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  REQUIRE(in.good());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// En-tête ustar indépendant et contrôlé entièrement par les tests, y compris les cas invalides.
std::string tar_entry(std::string_view name, std::string_view body, char type = '0') {
  std::string header(512, '\0');
  header.replace(0, name.size(), name);
  header.replace(100, 7, "0000755");
  header.replace(108, 7, "0000000");
  header.replace(116, 7, "0000000");
  header.replace(124, 11, std::format("{:011o}", body.size()));
  header.replace(136, 11, "00000000000");
  header.replace(148, 8, "        ");
  header[156] = type;
  if (type == '2') header.replace(157, 5, "other");
  header.replace(257, 5, "ustar");
  header.replace(263, 2, "00");
  unsigned checksum = 0;
  for (char c : header) checksum += static_cast<unsigned char>(c);
  header.replace(148, 6, std::format("{:06o}", checksum));
  header[154] = '\0';
  header[155] = ' ';
  header += body;
  header.append((512 - body.size() % 512) % 512, '\0');
  return header;
}

std::string ar_member(std::string_view name, std::string_view body) {
  std::string archive =
      std::format("{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", name, 0, 0, 0, "100644", body.size());
  REQUIRE(archive.size() == 60);
  archive += body;
  if (body.size() % 2 != 0) archive += '\n';
  return archive;
}

struct Fixture {
  explicit Fixture(std::string_view name)
      : root(fs::temp_directory_path() / std::format("kirari-deb-test-{}", name)) {
    fs::remove_all(root);
    fs::create_directories(root);
    catalog.layout = core::install_layout(core::Os::Linux, root / "data");
  }
  ~Fixture() {
    std::error_code error;
    fs::remove_all(root, error);
  }

  // xz n'est employé que par le test pour écrire son entrée ; le lecteur ne doit pas en dépendre.
  std::string xz(std::string_view content) const {
    const auto tool = system_tool("xz");
    REQUIRE(tool);
    const fs::path source = root / "data.tar";
    write_all(source, content);
    const auto result = run_tool(
        {.program = *tool, .args = {"-f", "-k", source.string()}, .timeout = std::chrono::minutes(1)}, {}, {},
        "xz");
    REQUIRE(result);
    return read_all(root / "data.tar.xz");
  }

  std::string archive(std::string_view tar_bytes, bool duplicate_data = false) const {
    const std::string compressed = xz(tar_bytes);
    std::string deb = "!<arch>\n" + ar_member("debian-binary", "2.0\n") +
                      ar_member("control.tar.xz", xz(std::string(1024, '\0'))) +
                      ar_member("data.tar.xz", compressed);
    if (duplicate_data) deb += ar_member("data.tar.xz", compressed);
    return deb + ar_member("_gpgbuilder", "signature factice");
  }

  core::VendorFile index_file(std::string_view bytes, std::string_view member_sha = kMemberSha,
                              std::string_view archive_sha = {}) const {
    write_all(root / "source.deb", bytes);
    const std::string archive_digest =
        archive_sha.empty() ? core::sha256_hex(bytes) : std::string(archive_sha);
    const auto parsed = core::read_engine_index(std::format(
        "version = 1\n[[vendor_file]]\nid = \"tensorrt\"\nplatform = \"linux\"\nurl = \"{}\"\n"
        "name = \"trtexec\"\ndata_offset = 0\npacked_size = {}\nsize = 3\nmethod = \"deb-trtexec\"\n"
        "sha256 = \"{}\"\narchive_sha256 = \"{}\"\n",
        kDebUrl, bytes.size(), member_sha, archive_digest));
    REQUIRE(parsed);
    REQUIRE(parsed->vendor_files.size() == 1);
    auto file = parsed->vendor_files.front();
    file.url = "file://" + (root / "source.deb").generic_string();
    return file;
  }

  fs::path root;
  EngineCatalog catalog;
};

bool executable(const fs::path& path) {
  return (fs::status(path).permissions() & fs::perms::owner_exec) != fs::perms::none;
}

std::string regular_tar() {
  return tar_entry("./usr/bin/ignored", "autre") + tar_entry(kMember, kPayload) + std::string(1024, '\0');
}

}  // namespace

TEST_CASE("Fichier tiers : Debian installe uniquement le constructeur vérifié",
          "[app][install][builder_direct]") {
  Fixture f("install");
  const auto deb = f.archive(regular_tar());
  const auto file = f.index_file(deb);
  const fs::path dest = f.root / "out" / "trtexec";
  fs::create_directories(dest.parent_path());
  const auto done = fetch_vendor_file(file, dest, f.root / "scratch", {.allow_local_files = true});
  REQUIRE(done);
  CHECK(fs::is_regular_file(fs::symlink_status(dest)));
  CHECK(read_all(dest) == kPayload);
  CHECK(executable(dest));
  CHECK_FALSE(fs::exists(dest.parent_path() / "ignored"));
  CHECK(std::distance(fs::directory_iterator(dest.parent_path()), fs::directory_iterator()) == 1);
  CHECK_FALSE(fs::exists(f.root / "scratch" / (core::sha256_hex(deb) + ".part")));
}

TEST_CASE("Fichier tiers : archives Debian refusées sans publier de fichier",
          "[app][install][builder_direct]") {
  Fixture f("refus");
  std::string tar = regular_tar();
  bool duplicate_data = false;
  bool truncated_ar = false;
  std::string archive_sha;
  std::string member_sha(kMemberSha);
  SECTION("absence du membre exact") {
    tar = tar_entry("./usr/bin/other", kPayload) + std::string(1024, '\0');
  }
  SECTION("lien symbolique") {
    tar = tar_entry(kMember, "", '2') + std::string(1024, '\0');
  }
  SECTION("membre dupliqué") {
    tar = tar_entry(kMember, kPayload) + regular_tar();
  }
  SECTION("data.tar.xz dupliqué") {
    duplicate_data = true;
  }
  SECTION("checksum d'en-tête tar faux") {
    tar[0] = 'x';
  }
  SECTION("membre tronqué") {
    tar = tar_entry(kMember, kPayload).substr(0, 513);
  }
  SECTION("flux décompressé trop long") {
    tar = tar_entry("big", std::string(8U << 20, 'x')) + regular_tar();
  }
  SECTION("SHA archive faux") {
    archive_sha = std::string(64, 'd');
  }
  SECTION("SHA membre faux") {
    member_sha = std::string(64, 'd');
  }
  SECTION("archive ar tronquée") {
    truncated_ar = true;
  }
  std::string deb = f.archive(tar, duplicate_data);
  if (truncated_ar) deb.resize(deb.size() - 5);
  const auto file = f.index_file(deb, member_sha, archive_sha);
  const fs::path dest = f.root / "out" / "trtexec";
  const fs::path scratch = f.root / "scratch";
  write_all(dest, "ancienne version");
  const auto result = fetch_vendor_file(file, dest, scratch, {.allow_local_files = true});
  CHECK_FALSE(result);
  CHECK(read_all(dest) == "ancienne version");
  CHECK_FALSE(fs::exists(fs::path(dest.string() + ".partiel")));
}

TEST_CASE("Fichier tiers Debian : reprise et purge par SHA de l'archive", "[app][install][builder_direct]") {
  Fixture f("reprise");
  const auto deb = f.archive(regular_tar());
  auto file = f.index_file(deb);
  const std::string sha = core::sha256_hex(deb);
  const fs::path scratch = f.catalog.layout.downloads;
  const fs::path part = scratch / (sha + ".part");
  const fs::path member_part = scratch / (std::string(kMemberSha) + ".part");
  const fs::path dest = f.root / "out" / "trtexec";
  fs::create_directories(dest.parent_path());
  write_all(part, std::string_view(deb).substr(0, 12));
  write_all(member_part, "ancien morceau");
  f.catalog.vendor_files.push_back(file);
  core::EnginePackage package{.engine = core::EngineId::TensorRt,
                              .platform = core::Os::Linux,
                              .sha256 = std::string(64, 'a'),
                              .size = 17};
  CHECK(install_space(f.catalog, package, "sm89").download == 17 + deb.size() - 12);
  CHECK(purge_stale_downloads(f.catalog) == 1);
  CHECK(fs::exists(part));
  CHECK_FALSE(fs::exists(member_part));

  std::stop_source stopped;
  const auto cancelled = fetch_vendor_file(file, dest, scratch,
                                           {.report =
                                                [&](float fraction, const std::string&) {
                                                  if (fraction >= 0.9F) stopped.request_stop();
                                                },
                                            .stop = stopped.get_token(),
                                            .allow_local_files = true});
  REQUIRE_FALSE(cancelled);
  CHECK(cancelled.error().code == RefusalCode::Cancelled);
  CHECK_FALSE(fs::exists(dest));
  REQUIRE(read_all(part) == deb);
  fs::remove(f.root / "source.deb");  // le fichier repris suffit ; aucun autre téléchargement possible
  REQUIRE(fetch_vendor_file(file, dest, scratch, {.allow_local_files = true}));
  CHECK(read_all(dest) == kPayload);
  CHECK(executable(dest));
  CHECK_FALSE(fs::exists(part));
}

TEST_CASE("Fichier tiers Debian : un constructeur repris doit déjà être exécutable",
          "[app][install][builder_direct]") {
  Fixture f("droits");
  core::VendorFile file{.name = "trtexec", .size = kPayload.size(), .sha256 = std::string(kMemberSha)};
  const fs::path versions = f.root / "versions";
  const fs::path original = versions / "old" / "trtexec";
  const fs::path dest = versions / "new" / "trtexec";
  write_all(original, kPayload);
  fs::permissions(original, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
  CHECK_FALSE(reuse_vendor_file(file, dest, versions, {}));
  CHECK_FALSE(fs::exists(dest));
  CHECK_FALSE(executable(original));
  fs::permissions(original, fs::perms::owner_exec, fs::perm_options::add);
  REQUIRE(reuse_vendor_file(file, dest, versions, {}));
  CHECK(executable(dest));
  CHECK(read_all(dest) == kPayload);
}

TEST_CASE("Installation : annulation après scellement, avant remplacement de la version",
          "[app][install][builder_direct]") {
  Fixture f("annulation-apres-scellement");
  core::EnginePackage package{
      .engine = core::EngineId::TensorRt, .platform = core::Os::Linux, .version = "1.0"};
  const fs::path old_module = core::backend_library(f.catalog.layout, package);
  const fs::path target = old_module.parent_path();
  fs::path staging = target;
  staging += ".partiel";
  write_all(old_module, "ancienne version");
  const fs::path source = f.root / "package";
  write_all(source / old_module.filename(), "nouvelle version");
  const fs::path archive = f.root / "package.tar.gz";
  const auto tar = system_tool("tar");
  REQUIRE(tar);
  REQUIRE(run_tool({.program = *tar,
                    .args = {"-czf", archive.string(), "-C", source.string(), "."},
                    .timeout = std::chrono::minutes(1)},
                   {}, {}, "tar"));
  package.url = "file://" + archive.generic_string();
  package.size = fs::file_size(archive);
  package.sha256 = core::sha256_file(archive).value();
  f.catalog.packages = {package};
  std::stop_source stop;
  bool commit_gate = false;
  const auto result =
      install_package(f.catalog, package,
                      {.report =
                           [&](float, const std::string& stage) {
                             if (stage == i18n::tr("replacing the installed version")) {
                               commit_gate = true;
                               CHECK(read_all(staging / old_module.filename()) == "nouvelle version");
                               CHECK_FALSE(read_package_note(staging));
                               stop.request_stop();
                             }
                           },
                       .stop = stop.get_token(),
                       .allow_local_files = true});
  CHECK(commit_gate);
  REQUIRE_FALSE(result);
  CHECK(result.error().code == RefusalCode::Cancelled);
  CHECK(read_all(old_module) == "ancienne version");
  CHECK_FALSE(fs::exists(staging));  // un staging annulé n'est pas récupérable au prochain lancement
  CHECK_FALSE(read_package_note(staging));
  CHECK_FALSE(recover_interrupted_install(f.catalog, package));
  CHECK(read_all(old_module) == "ancienne version");
}
#endif
