// Le verdict des noyaux CUDA natifs dans la chaîne : la référence Vulkan, la comparaison, la bascule
// (chain_verdict.h).
#include "app/play/live/chain_verdict.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <utility>
#include <vector>

#include "app/play/engines/engine_switch.h"
#include "app/play/engines/kernel_verdict.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/pumped_task.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "onnx/sha256.h"

namespace kirari::app::play {

namespace {

constexpr std::string_view kVerdictFile = "kernel-verdicts.tsv";

std::expected<std::shared_ptr<BackendLibrary>, Refusal> vulkan_library(const PlayerPaths& paths) {
  std::vector<std::filesystem::path> vulkan;
  for (const std::filesystem::path& library : backend_candidates(paths))
    if (engine_of_library(library) == core::EngineId::Vulkan) vulkan.push_back(library);
  return BackendLibrary::open(vulkan);
}

// La sortie du même modèle sous Vulkan en mode référence : une instance à elle, sur le thread du travail, ses
// artefacts à part (gpu::kReferenceKernels), le réseau en F32 de bout en bout.
std::expected<kernels::RgbImage, Refusal> reference_output(std::shared_ptr<BackendLibrary> library,
                                                           gpu::BackendInit init, const ChainEngines& c,
                                                           const std::filesystem::path& onnx,
                                                           const kernels::RgbImage& input) {
  init.trials |= gpu::kReferenceKernels;
  const gpu::Shape shape{.dims = {1, 3, c.work.height, c.work.width}};
  const int out_width = c.work.width * c.factor;
  const int out_height = c.work.height * c.factor;
  return run_pumped<kernels::RgbImage>(
      "verdict",
      [library = std::move(library), init, onnx, shape, input, out_width,
       out_height]() -> std::expected<kernels::RgbImage, Refusal> {
        auto sha = onnx::sha256_file_known(onnx);
        if (!sha) return std::unexpected(std::move(sha.error()));
        auto backend = BackendLibrary::create(library, init);
        if (!backend) return std::unexpected(std::move(backend.error()));
        gpu::Progress progress;
        auto artifact = (*backend)->build({.id = core::to_utf8(onnx.stem()),
                                           .onnx_path = onnx,
                                           .sha256 = *sha,
                                           .precision = gpu::TensorType::F32},
                                          {.min = shape, .opt = shape, .max = shape}, progress);
        if (!artifact) return std::unexpected(std::move(artifact.error()));
        auto engine = (*backend)->load(*artifact);
        if (!engine) return std::unexpected(std::move(engine.error()));
        return run_for_verdict(**backend, **engine, input, out_width, out_height, gpu::TensorType::F32);
      });
}

}  // namespace

KernelCheck check_span_kernels(Player& p, const gpu::BackendInit& init, const ChainEngines& c,
                               const PlaySettings& settings) {
  if (!p.options.kernel_check || !settings.kernel_check) return KernelCheck::Skipped;
  if (c.backend_name != "cuda" || !c.engine || !c.model) return KernelCheck::Skipped;
  const auto log = log_channel("app");
  const gpu::BackendCaps caps = c.backend->capabilities();
  // CUDA ne dit que la version de son API (« CUDA 13.0 »), la même d'un pilote 580 à un 590 : la version
  // complète du pilote, lue par Vulkan, rejoue le verdict après une mise à jour.
  const KernelVerdictKey key{
      .card = caps.device_name,
      .driver = std::format("{} · {}", caps.driver_version, p.screen.device().driver_version),
      .module = p.library->path(),
      .model = c.model->path,
      .width = c.work.width,
      .height = c.work.height,
      .variant = c.span_variant ? static_cast<int>(c.span_variant->kind) : -1,
      .trials = init.trials};
  const std::filesystem::path file = p.paths.engines / kVerdictFile;
  if (const std::optional<KernelVerdictRecord> kept = cached_verdict(file, key)) {
    if (!kept->passed)
      log->warn("verdict des noyaux : SPAN {}x{} refusé sur cette carte ({:.1f} dB, verdict gardé)",
                c.work.width, c.work.height, kept->psnr_db);
    return kept->passed ? KernelCheck::Passed : KernelCheck::Refused;
  }
  auto library = vulkan_library(p.paths);
  if (!library) {
    log->info("verdict des noyaux : sans référence Vulkan ({})", library.error().detail);
    return KernelCheck::Skipped;
  }
  show_loading(p.screen, p.ui, i18n::ui_tr("Checking the CUDA kernels"));
  const kernels::RgbImage input = verdict_image(c.work.width, c.work.height);
  auto reference = reference_output(*library, init, c, c.model->path, input);
  if (!reference) {
    log->info("verdict des noyaux : référence Vulkan refusée ({}) ; SPAN sans verdict",
              reference.error().detail);
    return KernelCheck::Skipped;
  }
  // Les tenseurs de la chaîne sont en F16 (chain/run/upscale_*.cpp).
  auto native = run_for_verdict(*c.backend, *c.engine, input, reference->width(), reference->height(),
                                gpu::TensorType::F16);
  if (!native) {
    log->warn("verdict des noyaux : le SPAN CUDA n'a pas tourné ({})", native.error().detail);
    return KernelCheck::Refused;  // un moteur qui ne tourne pas sur une image ne tournera pas en lecture
  }
  const double db = verdict_psnr(*reference, *native);
  const double tile_db = verdict_worst_tile_psnr(*reference, *native);
  const bool passed = db >= kKernelVerdictMinDb && tile_db >= kKernelVerdictTileMinDb;
  const std::string_view said = passed ? "conforme" : "refusé";  // i18n-ok : journal
  const auto shown = [](double value) { return std::isfinite(value) ? value : 999.0; };
  log->info(
      "verdict des noyaux : SPAN {} {}x{}, {:.1f} dB contre la référence Vulkan (seuil {:.0f}), pire tuile "
      "{:.1f} dB (seuil {:.0f}) : {}",
      core::to_utf8(c.model->path.stem()), c.work.width, c.work.height, shown(db), kKernelVerdictMinDb,
      shown(tile_db), kKernelVerdictTileMinDb, said);
  if (auto kept = keep_verdict(file, key, {.passed = passed, .psnr_db = std::min(db, tile_db)}); !kept)
    log->warn("verdict des noyaux : non gardé ({})", kept.error().detail);
  return passed ? KernelCheck::Passed : KernelCheck::Refused;
}

std::expected<void, Refusal> move_chain_to_vulkan(Player& p, const gpu::BackendInit& init, ChainEngines& c) {
  auto library = vulkan_library(p.paths);
  if (!library) return std::unexpected(std::move(library.error()));
  auto backend = run_pumped<BackendLibrary::Instance>(
      "backend", [library = *library, init] { return BackendLibrary::create(library, init); });
  if (!backend) return std::unexpected(std::move(backend.error()));
  c.engine.reset();  // avant son backend
  c.span_variant.reset();
  c.backend->drain();
  c.backend = std::move(*backend);
  c.backend_name = c.backend->capabilities().name;
  p.library = std::move(*library);
  p.notice = i18n::ui_tr("Our CUDA kernels gave a wrong image on this card: Vulkan takes over (see log)");
  log_channel("app")->warn("verdict des noyaux : la chaîne passe sur {}",
                           core::to_utf8(p.library->path().filename()));
  return {};
}

}  // namespace kirari::app::play
