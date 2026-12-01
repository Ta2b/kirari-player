// Le manifeste signé des plans préconstruits ; le contrat est dans prebuilt_bundle.h.
#include "app/play/engines/prebuilt_bundle.h"

#include <cstdint>
#include <format>
#include <set>
#include <system_error>

#include "app/play/engines/engine_online.h"
#include "core/toml_fields.h"
#include "core/utf8_path.h"
#include "prepare/prebuilt_plan.h"
#include "prepare/sha256.h"

namespace kirari::app::play {
namespace fs = std::filesystem;

std::expected<std::vector<gpu::PrebuiltPlan>, Refusal> read_verified_prebuilt_bundle(
    const fs::path& bundle, std::string_view version, const std::vector<std::string>& keys) {
  std::error_code error;
  const auto status = fs::symlink_status(bundle, error);
  if (status.type() == fs::file_type::not_found) return std::vector<gpu::PrebuiltPlan>{};
  if (error || !fs::is_directory(status))
    return refuse(RefusalCode::FileUnreadable,
                  "dossier de plans préconstruits lié ou illisible");  // i18n-ok : journal
  const fs::path directory = fs::absolute(bundle, error);
  if (error) return refuse(RefusalCode::FileUnreadable, "chemin du paquet de plans illisible");

  // Les octets de la signature portent sur le texte exactement tel qu'il est écrit, comme l'index des
  // moteurs de release. On ne parse ni n'interprète aucun nom avant cette vérification.
  auto text = prepare::read_bundle_text(directory, "plans.toml", 1 << 20);
  if (!text) return std::unexpected(text.error());
  auto signature = prepare::read_bundle_text(directory, "plans.toml.sig", 512);
  if (!signature) return std::unexpected(signature.error());
  if (!release_index_signed(*text, *signature, keys))
    return refuse(RefusalCode::HashMismatch, "signature du manifeste des plans absente ou fausse");

  auto root = core::fields::parse(*text, RefusalCode::FileUnreadable, "plans.toml");
  if (!root) return std::unexpected(root.error());
  if ((*root)["version"].value_or(std::int64_t{0}) != 1 || root->size() != 3)
    return refuse(RefusalCode::FormatVersion, "format du manifeste des plans inconnu");
  if ((*root)["tag"].value_or(std::string{}) != std::format("v{}", version))
    return refuse(RefusalCode::FieldOutOfRange,
                  "étiquette du manifeste des plans différente du lecteur");  // i18n-ok : journal
  const auto* plans = (*root)["plan"].as_array();
  if (plans == nullptr) return refuse(RefusalCode::FieldType, "plans.toml : plan invalide");
  std::set<std::string> names;
  std::vector<gpu::PrebuiltPlan> result;
  for (const auto& node : *plans) {
    const auto* plan = node.as_table();
    if (plan == nullptr || plan->size() != 3)
      return refuse(RefusalCode::FieldType, "plans.toml : entrée de plan invalide");  // i18n-ok : journal
    auto name = (*plan)["name"].value_exact<std::string>();
    auto digest = (*plan)["sha256"].value_exact<std::string>();
    auto size = (*plan)["size"].value_exact<std::int64_t>();
    if (!name || !prepare::is_prebuilt_engine_name(*name) || !names.insert(*name).second || !digest ||
        !prepare::is_sha256_hex(*digest) || !size || *size <= 0 ||
        static_cast<std::uint64_t>(*size) > gpu::kMaxPrebuiltPlanBytes)
      return refuse(RefusalCode::FieldOutOfRange, "nom, taille ou empreinte du plan invalide ou en double");
    // Seul le nom canonique (ASCII fixe + condensé) construit le chemin ; aucun chemin lu du manifeste.
    result.push_back({.name = *name,
                      .path = directory / core::path_from_utf8(*name),
                      .size = static_cast<std::uint64_t>(*size),
                      .sha256 = *digest});
  }
  return result;
}

}  // namespace kirari::app::play
