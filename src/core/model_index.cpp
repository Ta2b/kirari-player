// Index haché des paquets de moteurs (model_index.h) : SHA-256, noms stables, lecture d'engines.lock et
// chemins d'installation.
#include "core/model_index.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <utility>

#include "core/sha256_blocks.h"
#include "core/text.h"
#include "core/toml_fields.h"
#include "core/utf8_path.h"

namespace kirari::core {
namespace {

// --- Tables de noms et noms de fichier sûrs ---

constexpr std::array<std::pair<std::string_view, EngineId>, 2> kEngineNames{{
    {"vulkan", EngineId::Vulkan},
    {"cuda", EngineId::Cuda},
}};
// Les moteurs retirés (engines.h), et les SDK de RTX HDR, retiré : un ancien fichier les nomme encore.
constexpr std::array<std::string_view, 11> kRetiredEngines{
    "migraphx", "openvino", "directml", "rtx_video_sdk", "maxine_vfx", "metal",
    "coreml",   "zml",      "hip",      "slang",         "triton"};
constexpr std::array<std::pair<std::string_view, Os>, 3> kOsNames{
    {{"windows", Os::Windows}, {"linux", Os::Linux}, {"macos", Os::MacOs}}};

// Les noms de périphérique de Windows (CON, NUL, COM1…), avec ou sans extension, sans égard à la casse :
// « backends/tensorrt/CON » y désigne la console (A35-04).
bool windows_device_name(std::string_view text) {
  std::string stem(text.substr(0, text.find('.')));
  std::ranges::transform(stem, stem.begin(), [](char c) { return c >= 'a' && c <= 'z' ? char(c - 32) : c; });
  for (const std::string_view name : {"CON", "PRN", "AUX", "NUL"})
    if (stem == name) return true;
  return stem.size() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem[3] >= '0' &&
         stem[3] <= '9';
}

// Un identifiant devient un nom de fichier ou de dossier : ni séparateur ni « .. », ni point
// final, que Windows retire en silence (« 11.3. » y deviendrait le dossier « 11.3 »), ni nom de
// périphérique de Windows.
bool safe_name(std::string_view text) {
  const auto allowed = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
           c == '_' || c == '-';
  };
  return !text.empty() && text.size() <= 128 && text.front() != '.' && text.back() != '.' &&
         std::ranges::all_of(text, allowed) && !windows_device_name(text);
}

bool hex_digest(std::string_view text) {
  const auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
  return text.size() == 64 && std::ranges::all_of(text, hex);
}

// --- Lecture des entrées de l'index ---

// Champs communs d'un fichier téléchargeable : url https, sha256, taille.
struct Download {
  std::string url;
  std::string sha256;
  std::uint64_t size = 0;
};

std::expected<Download, Refusal> parse_download(const toml::table& table, const std::string& where) {
  auto url = fields::required<std::string>(table, "url", where);
  if (!url) return std::unexpected(url.error());
  if (!url->starts_with("https://"))
    return refuse(RefusalCode::FieldOutOfRange, where + ".url (https seulement)");
  auto sha = fields::required<std::string>(table, "sha256", where);
  if (!sha) return std::unexpected(sha.error());
  if (!hex_digest(*sha)) return refuse(RefusalCode::FieldType, where + ".sha256");
  auto size = fields::required<std::int64_t>(table, "size", where);
  if (!size) return std::unexpected(size.error());
  if (auto r = fields::in_range(*size, limits::kDownloadSize, where + ".size"); !r)
    return std::unexpected(r.error());
  return Download{.url = *url, .sha256 = *sha, .size = static_cast<std::uint64_t>(*size)};
}

// Parcourt chaque table d'un tableau [[name]], avec son chemin pour les refus. skipped nul : la
// première entrée refusée refuse tout le fichier ; sinon elle y est rangée et les autres restent.
template <class Entry, class ParseOne>
std::expected<std::vector<Entry>, Refusal> parse_entries(std::string_view text, std::string_view file,
                                                         std::string_view name, ParseOne parse_one,
                                                         std::vector<Refusal>* skipped = nullptr,
                                                         std::vector<std::size_t>* skipped_at = nullptr) {
  auto root = fields::parse(text, RefusalCode::FileUnreadable, file);
  if (!root) return std::unexpected(root.error());
  if (auto version = fields::check_version(*root, kIndexVersion, file); !version) {
    return std::unexpected(version.error());
  }
  auto tables = fields::array(*root, name, file);
  if (!tables) return std::unexpected(tables.error());
  std::vector<Entry> entries;
  for (std::size_t i = 0; i < (*tables)->size(); ++i) {
    const std::string where = std::format("{}[{}]", name, i);
    const toml::table* table = (*tables)->get(i)->as_table();
    std::expected<Entry, Refusal> entry = std::unexpected(Refusal{RefusalCode::FieldType, where});
    if (table != nullptr) entry = parse_one(*table, where, entries);
    if (entry) {
      entries.push_back(std::move(*entry));
    } else if (skipped != nullptr) {
      skipped->push_back(std::move(entry.error()));
      if (skipped_at != nullptr) skipped_at->push_back(i);
    } else {
      return std::unexpected(std::move(entry.error()));
    }
  }
  return entries;
}

// Vulkan est livré avec le lecteur, jamais téléchargé.
bool downloadable(EngineId engine) {
  return engine == EngineId::Cuda;
}

std::expected<EnginePackage, Refusal> parse_package(const toml::table& table, const std::string& where,
                                                    const std::vector<EnginePackage>& previous) {
  auto id = fields::required<std::string>(table, "id", where);
  if (!id) return std::unexpected(id.error());
  const std::optional<EngineId> engine = parse_engine(*id);
  if (!engine) return refuse(RefusalCode::FieldOutOfRange, std::format("{}.id = « {} »", where, *id));
  if (!downloadable(*engine)) {
    return refuse(
        RefusalCode::FieldOutOfRange,
        std::format("{}.id = « {} » : livré avec le lecteur ou importé, jamais téléchargé", where, *id));
  }
  auto platform_name = fields::required<std::string>(table, "platform", where);
  if (!platform_name) return std::unexpected(platform_name.error());
  const std::optional<Os> platform = parse_os(*platform_name);
  if (!platform)
    return refuse(RefusalCode::FieldOutOfRange, std::format("{}.platform = « {} »", where, *platform_name));
  if (find_package(previous, *engine, *platform) != nullptr) {
    return refuse(RefusalCode::FieldOutOfRange, where + " (moteur et plateforme déjà définis)");
  }
  auto download = parse_download(table, where);
  if (!download) return std::unexpected(download.error());
  auto version = fields::required<std::string>(table, "version", where);
  if (!version) return std::unexpected(version.error());
  if (!safe_name(*version))
    return refuse(RefusalCode::FieldType, std::format("{}.version = « {} »", where, *version));
  auto license = fields::optional<std::string>(table, "license", where);
  if (!license) return std::unexpected(license.error());
  if (*license && !(*license)->starts_with("https://"))
    return refuse(RefusalCode::FieldOutOfRange, std::format("{}.license : https seulement", where));
  return EnginePackage{.engine = *engine,
                       .platform = *platform,
                       .url = download->url,
                       .sha256 = download->sha256,
                       .size = download->size,
                       .version = *version,
                       .license = license->value_or("")};
}

std::expected<void, Refusal> parse_vendor_identity(const toml::table& table, const std::string& where,
                                                   VendorFile& file) {
  auto id = fields::required<std::string>(table, "id", where);
  if (!id) return std::unexpected(id.error());
  const std::optional<EngineId> engine = parse_engine(*id);
  if (!engine) return refuse(RefusalCode::FieldOutOfRange, std::format("{}.id = « {} »", where, *id));
  file.engine = *engine;
  auto platform_name = fields::required<std::string>(table, "platform", where);
  if (!platform_name) return std::unexpected(platform_name.error());
  const std::optional<Os> platform = parse_os(*platform_name);
  if (!platform)
    return refuse(RefusalCode::FieldOutOfRange, std::format("{}.platform = « {} »", where, *platform_name));
  file.platform = *platform;
  auto url = fields::required<std::string>(table, "url", where);
  if (!url) return std::unexpected(url.error());
  if (!url->starts_with("https://"))
    return refuse(RefusalCode::FieldOutOfRange, where + ".url (https seulement)");
  file.url = std::move(*url);
  auto name = fields::required<std::string>(table, "name", where);
  if (!name) return std::unexpected(name.error());
  if (!safe_name(*name)) return refuse(RefusalCode::FieldType, std::format("{}.name = « {} »", where, *name));
  // Sous Windows ces variantes écraseraient le même fichier que le constructeur canonique (ou rendraient
  // son nom ambigu lors du lancement). Le constructeur Linux reste sensible à la casse de son membre.
  if (file.platform == Os::Windows && (iequal(*name, "trtexec") || iequal(*name, "trtexec.exe")) &&
      *name != "trtexec.exe")
    return refuse(RefusalCode::FieldType, where + ".name (constructeur Windows : trtexec.exe seulement)");
  file.name = std::move(*name);
  auto sha = fields::required<std::string>(table, "sha256", where);
  if (!sha) return std::unexpected(sha.error());
  if (!hex_digest(*sha)) return refuse(RefusalCode::FieldType, where + ".sha256");
  file.sha256 = std::move(*sha);
  return {};
}

// Inventaire du runtime TensorRT 11.5 / CUDA 13.5, celui de nos locks Linux et Windows.
// Une entrée supplémentaire d'un index signé ne peut pas faire télécharger un autre backend, un modèle
// ou une bibliothèque hors de ceux dont le module a besoin. Une ressource GPU doit nommer son arch.
bool production_vendor_file(const VendorFile& file) {
  if (file.engine != EngineId::Cuda) return false;
  constexpr std::array<std::string_view, 6> kLinux{
      "libnvinfer.so.11",      "libnvinfer_plugin.so.11",
      "libnvonnxparser.so.11", "libnvinfer_builder_resource_ptx.so.11.5.0",
      "libnvrtc.so.13",        "libnvrtc-builtins.so.13.5"};
  constexpr std::array<std::string_view, 6> kWindows{
      "nvinfer_11.dll",      "nvinfer_plugin_11.dll",
      "nvonnxparser_11.dll", "nvinfer_builder_resource_ptx_11.dll",
      "nvrtc64_130_0.dll",   "nvrtc-builtins64_135.dll"};
  constexpr std::array<std::string_view, 7> architectures{"sm75", "sm80",  "sm86", "sm89",
                                                          "sm90", "sm100", "sm120"};
  if (file.arch.empty()) {
    if (file.platform == Os::Linux)
      return file.name == "trtexec" ? file.deb_trtexec : std::ranges::contains(kLinux, file.name);
    if (file.platform == Os::Windows)
      return file.name == "trtexec.exe" ||
             std::ranges::any_of(kWindows, [&](std::string_view name) { return iequal(file.name, name); });
    return false;
  }
  if (!std::ranges::contains(architectures, file.arch)) return false;
  if (file.platform == Os::Linux)
    return file.name == std::format("libnvinfer_builder_resource_{}.so.11.5.0", file.arch);
  return file.platform == Os::Windows &&
         iequal(file.name, std::format("nvinfer_builder_resource_{}_11.dll", file.arch));
}

std::expected<VendorFile, Refusal> parse_vendor_file(const toml::table& table, const std::string& where,
                                                     const std::vector<VendorFile>& previous) {
  VendorFile file;
  if (auto identity = parse_vendor_identity(table, where, file); !identity)
    return std::unexpected(identity.error());
  const auto number = [&](std::string_view key, Range<std::int64_t> range,
                          std::uint64_t& out) -> std::expected<void, Refusal> {
    auto value = fields::required<std::int64_t>(table, key, where);
    if (!value) return std::unexpected(value.error());
    if (auto r = fields::in_range(*value, range, std::format("{}.{}", where, key)); !r)
      return std::unexpected(r.error());
    out = static_cast<std::uint64_t>(*value);
    return {};
  };
  constexpr Range<std::int64_t> kOffset{0, 1LL << 40};
  if (auto r = number("data_offset", kOffset, file.data_offset); !r) return std::unexpected(r.error());
  if (auto r = number("packed_size", limits::kDownloadSize, file.packed_size); !r)
    return std::unexpected(r.error());
  if (auto r = number("size", limits::kDownloadSize, file.size); !r) return std::unexpected(r.error());
  auto method = fields::required<std::string>(table, "method", where);
  if (!method) return std::unexpected(method.error());
  if (*method != "deflate" && *method != "stored" && *method != "deb-trtexec")
    return refuse(RefusalCode::FieldOutOfRange, std::format("{}.method = « {} »", where, *method));
  file.deflated = *method == "deflate";
  file.deb_trtexec = *method == "deb-trtexec";
  if (*method == "stored" && file.packed_size != file.size)
    return refuse(RefusalCode::FieldOutOfRange, where + " (stocké : packed_size et size diffèrent)");
  auto arch = fields::optional<std::string>(table, "arch", where);
  if (!arch) return std::unexpected(arch.error());
  file.arch = arch->value_or("");
  if (!file.arch.empty() && !safe_name(file.arch))
    return refuse(RefusalCode::FieldType, std::format("{}.arch = « {} »", where, file.arch));
  if (file.deb_trtexec) {
    auto archive_sha = fields::required<std::string>(table, "archive_sha256", where);
    if (!archive_sha) return std::unexpected(archive_sha.error());
    if (!hex_digest(*archive_sha)) return refuse(RefusalCode::FieldType, where + ".archive_sha256");
    file.archive_sha256 = std::move(*archive_sha);
    if (!valid_deb_trtexec(file))
      return refuse(RefusalCode::FieldOutOfRange, where + " (deb-trtexec : constructeur Linux seulement)");
  }
  if (!production_vendor_file(file))
    return refuse(RefusalCode::FieldOutOfRange,
                  where + " (fichier hors runtime TensorRT : " + file.name + ")");
  const auto twin = std::ranges::find_if(previous, [&](const VendorFile& other) {
    return other.engine == file.engine && other.platform == file.platform &&
           (file.platform == Os::Windows ? iequal(other.name, file.name) : other.name == file.name);
  });
  if (twin != previous.end()) return refuse(RefusalCode::FieldOutOfRange, where + " (nom déjà défini)");
  return file;
}

template <class E, std::size_t N>
std::optional<E> find_value(std::string_view text,
                            const std::array<std::pair<std::string_view, E>, N>& names) {
  for (const auto& [name, value] : names) {
    if (name == text) return value;
  }
  return std::nullopt;
}

template <class E, std::size_t N>
std::string_view find_name(E value, const std::array<std::pair<std::string_view, E>, N>& names) {
  for (const auto& [name, candidate] : names) {
    if (candidate == value) return name;
  }
  return "";
}

}  // namespace

bool valid_deb_trtexec(const VendorFile& file) {
  return file.deb_trtexec && !file.deflated && file.engine == EngineId::Cuda &&
         file.platform == Os::Linux && file.name == "trtexec" && file.arch.empty() && file.data_offset == 0 &&
         file.packed_size > 0 && file.packed_size <= kDebTrtexecMaxBytes && file.size > 0 &&
         file.size <= kDebTrtexecMaxBytes && hex_digest(file.archive_sha256) && hex_digest(file.sha256);
}

// --- SHA-256 ---

// Les blocs complets se lisent en place, sans copie octet par octet (P4.10).
void Sha256::update(std::span<const std::byte> data) {
  total_bytes_ += data.size();
  if (block_size_ > 0) {
    const std::size_t n = std::min(data.size(), block_.size() - block_size_);
    std::memcpy(block_.data() + block_size_, data.data(), n);
    block_size_ += n;
    data = data.subspan(n);
    if (block_size_ < block_.size()) return;
    sha256_blocks(state_, block_.data(), 1);
    block_size_ = 0;
  }
  const std::size_t whole = data.size() / block_.size();
  if (whole > 0) sha256_blocks(state_, reinterpret_cast<const std::uint8_t*>(data.data()), whole);
  data = data.subspan(whole * block_.size());
  std::memcpy(block_.data(), data.data(), data.size());
  block_size_ = data.size();
}

void Sha256::update(std::string_view text) {
  update(std::as_bytes(std::span(text.data(), text.size())));
}

Sha256::Digest Sha256::finish() {
  const std::uint64_t bits = total_bytes_ * 8;
  constexpr std::array<std::byte, 1> kOne{std::byte{0x80}};
  constexpr std::array<std::byte, 1> kZero{std::byte{0}};
  update(kOne);
  while (block_size_ != 56) update(kZero);
  std::array<std::byte, 8> length{};
  for (std::size_t i = 0; i < 8; ++i) length[i] = static_cast<std::byte>(bits >> (56 - 8 * i));
  update(length);

  Digest digest{};
  for (std::size_t i = 0; i < 32; ++i) {
    digest[i] = static_cast<std::uint8_t>(state_[i / 4] >> (24 - 8 * (i % 4)));
  }
  *this = Sha256{};
  return digest;
}

std::string to_hex(std::span<const std::uint8_t> bytes) {
  constexpr std::string_view kDigits = "0123456789abcdef";
  std::string text;
  text.reserve(bytes.size() * 2);
  for (const std::uint8_t byte : bytes) {
    text += kDigits[byte >> 4];
    text += kDigits[byte & 0x0F];
  }
  return text;
}

std::string sha256_hex(std::string_view data) {
  Sha256 hash;
  hash.update(data);
  return to_hex(hash.finish());
}

std::expected<std::string, Refusal> sha256_file(const std::filesystem::path& path,
                                                const std::stop_token& stop) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return refuse(RefusalCode::FileUnreadable, to_utf8(path));
  Sha256 hash;
  std::vector<char> buffer(std::size_t{1} << 16);
  while (in) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, to_utf8(path));
    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const auto count = static_cast<std::size_t>(in.gcount());
    hash.update(std::as_bytes(std::span(buffer.data(), count)));
  }
  if (in.bad()) return refuse(RefusalCode::FileUnreadable, to_utf8(path));
  return to_hex(hash.finish());
}

// --- Noms stables ---

std::string_view engine_name(EngineId engine) {
  return find_name(engine, kEngineNames);
}
std::optional<EngineId> parse_engine(std::string_view name) {
  // Le module CUDA s'appelait « tensorrt » (ADR 0018) : un ancien fichier le nomme encore ainsi.
  if (name == "tensorrt") return EngineId::Cuda;
  return find_value(name, kEngineNames);
}
bool retired_engine(std::string_view name) {
  return std::ranges::contains(kRetiredEngines, name);
}
std::string_view os_name(Os os) {
  return find_name(os, kOsNames);
}
std::optional<Os> parse_os(std::string_view name) {
  return find_value(name, kOsNames);
}

// --- Index et vérification des fichiers ---

std::expected<EngineIndex, Refusal> read_engine_index(std::string_view toml_text) {
  EngineIndex index;
  auto packages =
      parse_entries<EnginePackage>(toml_text, "engines.lock", "engine", parse_package, &index.skipped);
  if (!packages) return std::unexpected(std::move(packages.error()));
  index.packages = std::move(*packages);
  // Une table absente : pas de fichier tiers. Une entrée refusée l'est comme un paquet, seule.
  auto root = fields::parse(toml_text, RefusalCode::FileUnreadable, "engines.lock");
  if (root && (*root)["vendor_file"].is_array_of_tables()) {
    std::vector<std::size_t> skipped_at;
    auto files = parse_entries<VendorFile>(toml_text, "engines.lock", "vendor_file", parse_vendor_file,
                                           &index.skipped, &skipped_at);
    if (files) index.vendor_files = std::move(*files);
    // Un fichier tiers écarté d'un moteur qu'on connaît (un champ inconnu d'une release plus récente) : le
    // paquet de ce moteur n'est pas installable entier (B06-02). Un id inconnu n'est pas un de nos moteurs.
    const toml::array* tables = (*root)["vendor_file"].as_array();
    for (const std::size_t at : skipped_at) {
      const toml::table* table = tables != nullptr ? tables->get(at)->as_table() : nullptr;
      if (table == nullptr) continue;
      const auto id = (*table)["id"].value<std::string>();
      const std::optional<EngineId> engine = id ? parse_engine(*id) : std::nullopt;
      if (!engine) continue;
      const auto platform = (*table)["platform"].value<std::string>();
      index.skipped_vendor.push_back(
          {.engine = *engine, .platform = platform ? parse_os(*platform) : std::nullopt});
    }
  }
  return index;
}

bool vendor_file_skipped(const EngineIndex& index, EngineId engine, Os platform) {
  return std::ranges::any_of(index.skipped_vendor, [&](const SkippedVendorFile& skipped) {
    return skipped.engine == engine && (!skipped.platform || *skipped.platform == platform);
  });
}

std::vector<VendorFile> vendor_files_for(std::span<const VendorFile> files, EngineId engine, Os platform,
                                         std::string_view arch) {
  std::vector<VendorFile> out;
  for (const VendorFile& file : files) {
    if (file.engine != engine || file.platform != platform) continue;
    if (file.arch.empty() || arch.empty() || file.arch == arch) out.push_back(file);
  }
  return out;
}

const EnginePackage* find_package(std::span<const EnginePackage> index, EngineId engine, Os platform) {
  const auto found = std::ranges::find_if(
      index, [&](const EnginePackage& p) { return p.engine == engine && p.platform == platform; });
  return found == index.end() ? nullptr : &*found;
}

std::expected<void, Refusal> verify_file(const std::filesystem::path& path, std::uint64_t size,
                                         std::string_view sha256, const std::stop_token& stop) {
  std::error_code error;
  const std::uintmax_t actual_size = std::filesystem::file_size(path, error);
  if (error) return refuse(RefusalCode::FileUnreadable, to_utf8(path));
  if (actual_size != size) {
    return refuse(RefusalCode::HashMismatch,
                  std::format("{} : {} octets, {} attendus", to_utf8(path.filename()), actual_size, size));
  }
  auto actual = sha256_file(path, stop);
  if (!actual) return std::unexpected(actual.error());
  if (*actual != sha256) {
    return refuse(RefusalCode::HashMismatch,
                  std::format("{} : SHA-256 {}, {} attendu", to_utf8(path.filename()), *actual, sha256));
  }
  return {};
}

// --- Installation ---

InstallLayout install_layout(Os os, const std::filesystem::path& user_data_dir) {
  return InstallLayout{
      .os = os, .engines = user_data_dir / "backends", .downloads = user_data_dir / "downloads"};
}

std::filesystem::path engine_dir(const InstallLayout& layout, const EnginePackage& package) {
  return layout.engines / std::string(engine_name(package.engine)) / package.version;
}

std::filesystem::path backend_library(const InstallLayout& layout, const EnginePackage& package) {
  // Modules CMake : .so sous macOS aussi.
  const std::string_view suffix = layout.os == Os::Windows ? ".dll" : ".so";
  return engine_dir(layout, package) /
         std::format("kirari_backend_{}{}", engine_name(package.engine), suffix);
}

std::filesystem::path download_path(const InstallLayout& layout, std::string_view sha256) {
  return layout.downloads / std::format("{}.part", sha256);
}

}  // namespace kirari::core
