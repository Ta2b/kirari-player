// Hidden capture of a preset table (tune/presets.h) on the machine's card: each playback network at its
// playback size (reading_models.h), built as the player builds it by default ("Check kernels" and "Speed over
// precision" checked, strict gate for RIFE, DistilDRBA and TemporalFix), but with the full autotuner
// (kTrialVkAutotune, like --vk-autotune), in a fresh cache. The autotuner cache then goes to standard output,
// one "RELEVE|" line per layer, from which tools/vk/presets_from_cache.py draws the table. On a card of the
// family, in linux-release, without other load:
//   kirari_vk_backend_tests "[.table_capture]" | sed -n 's/^RELEVE|//p' > NvidiaAda-nvidia-rtx4070ti-2.tsv
//   mv NvidiaAda-nvidia-rtx4070ti-2.tsv tools/vk/presets/
//   python3 tools/vk/presets_from_cache.py && clang-format-20 -i src/gpu/vulkan/backend/tune/presets.cpp
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "gpu/backend.h"
#include "net_rig.h"
#include "onnx/sha256.h"
#include "reading_models.h"

namespace kirari::gpu::vk::test {

TEST_CASE("Relevé de la table pré-réglée de la carte, aux recettes du lecteur", "[.table_capture]") {
  TempDir dir("kirari-releve-table");
  const std::vector<ReadingModel> list = reading_models(dir.path() / "derived");
  if (list.empty()) SKIP("aucun modèle sous " << KIRARI_RIFE_MODEL_DIR);
  auto created = VulkanBackend::create(BackendInit{.cache_dir = dir.path() / "cache",
                                                   .log =
                                                       [](BackendLogLevel level, std::string_view line) {
                                                         if (level >= BackendLogLevel::Info)
                                                           std::cerr << line << '\n';
                                                       },
                                                   .trials = kTrialVkAutotune,
                                                   .kernel_check = true},
                                       {.autotune = true});
  if (!created) SKIP("pas de backend : " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  for (const ReadingModel& m : list) {
    std::cerr << "relevé : " << m.label << '\n';
    const ModelSpec spec{.id = m.onnx.stem().string(),
                         .onnx_path = m.onnx,
                         .sha256 = require_value(onnx::sha256_file(m.onnx)),
                         .precision = TensorType::F16};
    Progress progress;
    auto artifact = backend->build(spec, {.min = m.shape, .opt = m.shape, .max = m.shape}, progress);
    if (!artifact) FAIL(m.label << " : " << artifact.error().detail);
  }
  std::ifstream cache(dir.path() / "cache" / "vulkan" / "autotune.tsv");
  REQUIRE(cache);
  int lines = 0;
  for (std::string line; std::getline(cache, line); ++lines) std::cout << "RELEVE|" << line << '\n';
  CHECK(lines > 0);
}

}  // namespace kirari::gpu::vk::test
