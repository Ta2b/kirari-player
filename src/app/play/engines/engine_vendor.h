// Les fichiers tiers de NVIDIA d'une installation de moteur : la vérification d'un fichier déjà en place et,
// sous Linux, trtexec tiré d'un .deb. La reprise et le téléchargement sont déclarés dans engine_install.h.
#pragma once

#include <filesystem>
#include <stop_token>

#include "core/model_index.h"

namespace kirari::app::play {

// Vérification bon marché commune à l'estimation d'espace et à la reprise. L'empreinte du fichier
// est vérifiée séparément par la reprise avant de le lier ou copier.
bool vendor_file_usable(const core::VendorFile& file, const std::filesystem::path& candidate,
                        std::error_code& error);

#ifdef __linux__
// Le .deb est authentifié avant lecture ; seule l'entrée régulière ./usr/bin/trtexec est écrite.
std::expected<void, Refusal> unpack_deb_trtexec(const core::VendorFile& file,
                                                const std::filesystem::path& archive,
                                                const std::filesystem::path& partial,
                                                const std::stop_token& stop);
#endif

}  // namespace kirari::app::play
