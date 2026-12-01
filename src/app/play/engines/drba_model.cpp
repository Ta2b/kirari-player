// Les graphes de DistilDRBA et leurs dérivés ; le contrat est dans drba_model.h.
#include "app/play/engines/drba_model.h"

#include <format>
#include <string_view>
#include <system_error>
#include <vector>

#include "app/play/engines/derived_model.h"
#include "core/utf8_path.h"
#include "prepare/drba_split.h"
#include "prepare/onnx_dims.h"

namespace kirari::app::play {

std::optional<DrbaModel> find_distil_drba(std::span<const std::filesystem::path> dirs, bool prefer_half) {
  std::error_code error;
  for (const bool half : {prefer_half, !prefer_half}) {
    for (const std::filesystem::path& dir : dirs) {
      std::filesystem::path found = dir / (half ? kDistilDrbaHalfFile : kDistilDrbaFile);
      if (std::filesystem::is_regular_file(found, error))
        return DrbaModel{.path = std::move(found),
                         .align = half ? kDistilDrbaHalfAlign : 64,
                         .fallback = half != prefer_half};
    }
  }
  return std::nullopt;
}

bool drba_half_flow(int work_height) {
  return work_height >= kDrbaHalfFlowHeight;
}

std::expected<std::filesystem::path, Refusal> drba_motion_model(const std::filesystem::path& model,
                                                                const std::filesystem::path& dir) {
  return derived_model(model, "mouvement", dir, prepare::with_drba_motion_outputs);
}

std::expected<std::filesystem::path, Refusal> static_distil_drba(const std::filesystem::path& model,
                                                                 int padded_width, int padded_height,
                                                                 const std::filesystem::path& dir) {
  const std::vector<prepare::NamedDim> dims{{"H", padded_height}, {"W", padded_width}};
  const auto fix = [&](std::span<const std::byte> bytes) { return prepare::with_fixed_dims(bytes, dims); };
  auto fixed = derived_model(model, std::format("{}x{}", padded_width, padded_height), dir, fix);
  // Une taille par définition de vidéo lue : les anciennes s'en vont (A09-11).
  if (fixed) purge_sized_derivatives(dir, core::to_utf8(model.stem()) + "-", *fixed);
  return fixed;
}

}  // namespace kirari::app::play
