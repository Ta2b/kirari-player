// La lecture de l'entrée d'un modèle RIFE ; le contrat est dans motion_model.h.
#include "app/play/engines/motion_model.h"

#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#include "core/utf8_path.h"
#include "kernels/spec/rife.h"
#include "onnx/model_source.h"
#include "onnx/onnx_scan.h"
#include "onnx/sha256.h"

namespace kirari::app::play {
namespace {

std::expected<int, Refusal> scan_input_planes(const std::filesystem::path& rife_onnx) {
  auto raw = onnx::read_onnx_bytes(rife_onnx);
  if (!raw) return std::unexpected(std::move(raw.error()));
  const auto summary = onnx::scan_onnx(*raw);
  if (!summary) return std::unexpected(summary.error());
  const auto& inputs = summary->inputs;
  const std::int64_t planes = inputs.size() == 1 && inputs[0].dims.size() == 4 ? inputs[0].dims[1] : 0;
  if (!kernels::is_rife_input_planes(planes)) {
    return std::unexpected(Refusal{RefusalCode::InputMismatch,
                                   std::format("{} : entrée RIFE de {} plans, 11 (v1) ou 7 (v2) attendus",
                                               core::to_utf8(rife_onnx.filename()), planes)});
  }
  return static_cast<int>(planes);
}

}  // namespace

std::expected<int, Refusal> rife_input_planes(const std::filesystem::path& rife_onnx) {
  // Les entrées du graphe viennent après ses nœuds et ses poids : tout le fichier est lu. Le
  // résultat est gardé pour le processus, par fichier et tant qu'il ne change pas (son SHA-256).
  static std::mutex mutex;
  static std::map<std::string, int, std::less<>> known;
  auto sha = onnx::sha256_file_known(rife_onnx);
  if (!sha) return std::unexpected(std::move(sha.error()));
  {
    const std::scoped_lock lock(mutex);
    if (const auto found = known.find(*sha); found != known.end()) return found->second;
  }
  auto planes = scan_input_planes(rife_onnx);
  if (!planes) return planes;
  const std::scoped_lock lock(mutex);
  known.insert_or_assign(*sha, *planes);
  return planes;
}

int rife_padding_multiple(const std::filesystem::path& rife_onnx) {
  return core::to_utf8(rife_onnx.stem()).starts_with("rife_v4.25_lite") ? kernels::kRifeAlignLite
                                                                        : kernels::kRifeAlign;
}

}  // namespace kirari::app::play
