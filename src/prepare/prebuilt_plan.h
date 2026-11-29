// Clé de classe et lecture des plans d'un paquet signé. La confiance du manifeste appartient au lecteur.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <stop_token>
#include <string>
#include <string_view>

#include "core/types.h"
#include "gpu/prebuilt_plan.h"
#include "prepare/identity.h"

namespace kirari::prepare {

// OS et architecture hôte du plan, sans dépendance au chemin de fabrication.
std::string_view prebuilt_platform();
// Nom distinct des clés locales, sans l'UUID, avec la classe GPU exacte et le constructeur du paquet.
std::expected<std::string, Refusal> prebuilt_engine_name(const EngineIdentity& identity,
                                                         const CudaDevice& device, std::string_view platform,
                                                         std::string_view trtexec_sha256, int runtime_build);
bool is_prebuilt_engine_name(std::string_view name);

// Lit un fichier régulier dans bundle (lui-même un dossier réel), sans suivre de liens dans celui-ci.
std::expected<std::string, Refusal> read_bundle_text(const std::filesystem::path& bundle,
                                                     std::string_view name, std::size_t max_bytes);
// Une entrée déjà autorisée par le lecteur. Copie dans le staging de la clé locale et vérifie les octets
// copiés contre le reçu du manifeste, jamais la date ou une empreinte du cache source.
std::expected<void, Refusal> copy_prebuilt_plan(const gpu::PrebuiltPlan& plan,
                                                const std::filesystem::path& staged,
                                                const std::stop_token& stop = {});

}  // namespace kirari::prepare
