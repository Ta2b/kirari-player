// Index haché des paquets de moteurs (engines.lock).
//
// Les modèles sont livrés avec le lecteur (tools/release/fetch-models.sh les épingle) ; les paquets de
// moteurs (TensorRT) et les fichiers de NVIDIA se téléchargent depuis l'URL de leur index, puis se
// vérifient par leur taille et leur SHA-256 avant d'être installés sous le dossier de données de
// l'utilisateur (A20-14). Ce dossier est passé par app ; rien ici ne lit l'environnement.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "core/engines.h"
#include "core/profile.h"
#include "core/types.h"

namespace kirari::core {

// --- SHA-256 (FIPS 180-4) ---

class Sha256 {
 public:
  using Digest = std::array<std::uint8_t, 32>;

  void update(std::span<const std::byte> data);
  void update(std::string_view text);
  // Termine le calcul ; l'objet repart ensuite de zéro.
  Digest finish();

 private:
  std::array<std::uint32_t, 8> state_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::array<std::uint8_t, 64> block_{};
  std::size_t block_size_ = 0;
  std::uint64_t total_bytes_ = 0;
};

std::string to_hex(std::span<const std::uint8_t> bytes);  // minuscules
std::string sha256_hex(std::string_view data);
// Refus Cancelled si `stop` est demandé pendant la lecture (plusieurs Go).
std::expected<std::string, Refusal> sha256_file(const std::filesystem::path& path,
                                                const std::stop_token& stop = {});

// --- Noms stables ---

// Écrits dans les index, settings.toml et la ligne de commande.
std::string_view engine_name(EngineId engine);  // « vulkan », « tensorrt », « metal »
std::optional<EngineId> parse_engine(std::string_view name);
// Un moteur retiré (« migraphx », « openvino », « directml », « rtx_video_sdk »…) : son nom est reconnu
// dans un ancien fichier et écarté sans bruit (engines.h).
bool retired_engine(std::string_view name);
std::string_view os_name(Os os);  // « windows », « linux », « macos »
std::optional<Os> parse_os(std::string_view name);

// --- Index ---

struct EnginePackage {
  EngineId engine = EngineId::Vulkan;
  Os platform = Os::Windows;
  std::string url;
  std::string sha256;
  std::uint64_t size = 0;
  std::string version;  // « 11.3.0 » : lettres, chiffres, « . », « _ », « - »
  // Licence à accepter avant le téléchargement (https), vide si aucune : TensorRT (NVIDIA).
  std::string license;
  friend bool operator==(const EnginePackage&, const EnginePackage&) = default;
};

// Un fichier que le lecteur tire d'une archive NVIDIA : une plage ZIP (roue ou constructeur Windows),
// ou le petit .deb entier du constructeur Linux. Le lien est direct ; le SHA-256 du fichier posé fait
// foi, et dans le cas Debian l'archive est aussi vérifiée avant ouverture. Le paquet du même moteur et
// de la même plateforme (EnginePackage) apporte notre module ; ces fichiers se joignent à lui dans son
// dossier de version.
struct VendorFile {
  EngineId engine = EngineId::TensorRt;
  Os platform = Os::Linux;
  std::string url;                // https : l'archive
  std::string name;               // nom du fichier installé (lettres, chiffres, « . », « _ », « - »)
  std::uint64_t data_offset = 0;  // début des octets du membre dans la roue (après son en-tête local)
  std::uint64_t packed_size = 0;  // octets du membre dans la roue
  bool deflated = true;           // false : stocké tel quel
  std::uint64_t size = 0;         // octets du fichier décompressé
  std::string sha256;             // du fichier décompressé
  std::string arch;               // « sm89 » : seulement pour ce GPU ; vide : toujours
  bool deb_trtexec = false;       // seul le membre régulier ./usr/bin/trtexec du .deb entier
  std::string archive_sha256;     // requis pour deb_trtexec, vide pour les plages ZIP
  friend bool operator==(const VendorFile&, const VendorFile&) = default;
};

// Identité des octets téléchargés et donc de la reprise .part (pas celle du membre installé pour Debian).
inline const std::string& vendor_download_sha256(const VendorFile& file) {
  return file.deb_trtexec ? file.archive_sha256 : file.sha256;
}

inline constexpr std::uint64_t kDebTrtexecMaxBytes = 8ULL << 20;
bool valid_deb_trtexec(const VendorFile& file);

inline constexpr int kIndexVersion = 1;

namespace limits {
inline constexpr Range<std::int64_t> kDownloadSize{1, 64LL << 30};  // 64 Gio au plus
}  // namespace limits

// L'index tel que le lecteur le lit : une entrée refusée (un moteur qu'il ne connaît pas encore,
// publié par une release plus récente) est écartée seule, et les autres restent téléchargeables.
// Refus : TOML illisible, version d'index inconnue, [[engine]] qui n'est pas un tableau.
struct SkippedVendorFile {
  EngineId engine = EngineId::TensorRt;
  std::optional<Os> platform;  // rien : la plateforme de l'entrée ne se lit pas, elle compte pour toutes
};
struct EngineIndex {
  std::vector<EnginePackage> packages;
  std::vector<VendorFile> vendor_files;  // [[vendor_file]], facultatif
  std::vector<Refusal> skipped;          // une par entrée écartée
  // Les fichiers tiers écartés qui nomment un de nos moteurs : un paquet auquel il manque un fichier ne
  // s'installe pas (B06-02).
  std::vector<SkippedVendorFile> skipped_vendor;
};
// Vrai si un fichier tiers de ce moteur, pour cette plateforme, a été écarté de l'index.
bool vendor_file_skipped(const EngineIndex& index, EngineId engine, Os platform);
std::expected<EngineIndex, Refusal> read_engine_index(std::string_view toml_text);

// Les fichiers d'un moteur pour une plateforme : ceux sans architecture, et ceux de `arch` (vide :
// toutes les architectures, quand le GPU n'a pas pu se lire).
std::vector<VendorFile> vendor_files_for(std::span<const VendorFile> files, EngineId engine, Os platform,
                                         std::string_view arch);

const EnginePackage* find_package(std::span<const EnginePackage> index, EngineId engine, Os platform);
// Refus HashMismatch si la taille ou le SHA-256 du fichier diffèrent de l'attendu.
std::expected<void, Refusal> verify_file(const std::filesystem::path& path, std::uint64_t size,
                                         std::string_view sha256, const std::stop_token& stop = {});

// --- Installation ---

// Tout s'installe sous le dossier de données de l'utilisateur.
struct InstallLayout {
  Os os = Os::Windows;
  std::filesystem::path engines;    // <données>/backends/<moteur>/<version>/ (engines/ : le cache)
  std::filesystem::path downloads;  // <données>/downloads/<sha256>.part, jamais lu comme installé
};

InstallLayout install_layout(Os os, const std::filesystem::path& user_data_dir);
std::filesystem::path engine_dir(const InstallLayout& layout, const EnginePackage& package);
// Bibliothèque du backend dans engine_dir : kirari_backend_<nom>.dll sous Windows, .so ailleurs.
std::filesystem::path backend_library(const InstallLayout& layout, const EnginePackage& package);
std::filesystem::path download_path(const InstallLayout& layout, std::string_view sha256);

}  // namespace kirari::core
