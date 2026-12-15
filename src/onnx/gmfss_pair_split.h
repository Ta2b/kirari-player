// La paire de GMFSS Fortuna Union pour les noyaux natifs CUDA (docs/interpolation.md) : un manifeste
// (« .gmfsspair ») qui fixe la taille de la fusion et celle du mouvement, et nomme la paire FP16 dont les
// noyaux lisent les poids, avec sa taille et son SHA-256.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

// Les flots de GMFlow que lisent les noyaux : niveau 1/2/3, puis le sens inverse.
inline constexpr int kGmfssPairFlows = 6;

// Le manifeste (« .gmfsspair ») que le backend lit : la taille de la fusion et la paire FP16 dont on lit les
// poids, dans le dossier du manifeste, avec sa taille et son SHA-256.
inline constexpr std::string_view kGmfssPairExtension = ".gmfsspair";

struct GmfssPairManifest {
  int height = 0;
  int width = 0;
  // La taille où GMFlow estime le mouvement en CUDA direct (mouvement en 720p) ; 0 : celle de la fusion.
  int motion_height = 0;
  int motion_width = 0;
  std::vector<std::string> pieces;  // la paire des poids, seule
  std::vector<std::uint64_t> sizes;
  std::vector<std::string> digests;
};

std::string format_gmfss_pair_manifest(const GmfssPairManifest& manifest);
// Refus : FieldOutOfRange (champ absent ou inconnu, autre version, taille hors des multiples de 32, autre
// nombre de morceaux).
std::expected<GmfssPairManifest, Refusal> parse_gmfss_pair_manifest(std::string_view text);
// Le manifeste du fichier path, lu puis analysé. Refus : FileUnreadable, ceux de parse_gmfss_pair_manifest.
std::expected<GmfssPairManifest, Refusal> load_gmfss_pair_manifest(const std::filesystem::path& path);

bool is_gmfss_pair_manifest(const std::filesystem::path& path);

// Version de la dérivation : elle entre dans le nom des fichiers. « natif1 » ajoutait un « flot » que
// TensorRT construisait ; ses fichiers s'effacent à la dérivation suivante.
inline constexpr std::string_view kGmfssPairDerivation = "natif2";

// Le manifeste de la paire pair (FP16), écrit à côté d'elle : l'appelant passe la copie dérivée de son
// dossier de dérivés (static_gmfss), jamais la paire installée. Un manifeste déjà là et intact est gardé.
// Rend son chemin. motion_height × motion_width (0 : la fusion) entre dans le manifeste et dans son nom.
// Refus : ShapeInvalid (taille), ModelUnreadable, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_gmfss_pair(const std::filesystem::path& pair, int height,
                                                                int width, int motion_height = 0,
                                                                int motion_width = 0);

}  // namespace kirari::onnx
