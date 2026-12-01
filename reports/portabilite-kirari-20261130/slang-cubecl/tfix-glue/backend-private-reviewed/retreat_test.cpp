#include <iostream>
#include <stdexcept>

#include "app/play/links.h"
#include "app/play/stage_fallback.h"

using namespace kirari;
using namespace kirari::app::play;

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

int main() try {
  StageMemory memory;
  const auto key = fatal_stage_key(kTfixVulkanRefusalKey);
  require(is_fatal_stage_key(key) && blamed_stage_key(key) == kTfixVulkanRefusalKey, "clé perdue au ring");
  require(blamed_stage_key(fatal_stage_key(kSpanRefusalKey)) == kSpanRefusalKey, "clé NVIDIA modifiée");
  const Refusal local{.code = RefusalCode::VulkanCallFailed, .detail = "refus injecté", .key = key};
  require(!remember_tfix_vk_runtime(nullptr, local, "vulkan", 1920, 1080), "banc sans repli");
  for (const auto code : {RefusalCode::DeviceLost, RefusalCode::Cancelled, RefusalCode::SourceResized}) {
    auto refusal = local;
    refusal.code = code;
    require(!remember_tfix_vk_runtime(&memory, refusal, "vulkan", 1920, 1080), "arrêt/refus fatal mémorisé");
  }
  auto span = local;
  span.key = fatal_stage_key(kSpanRefusalKey);
  require(!remember_tfix_vk_runtime(&memory, span, "vulkan", 1920, 1080), "refus SPAN confondu");
  require(memory.empty(), "mémoire contaminée par un refus hors périmètre");
  require(remember_tfix_vk_runtime(&memory, local, "vulkan", 1920, 1080), "repli local absent");
  require(memory.find_inner(tfix_vk_runtime_key("vulkan", 1920, 1080)) != nullptr,
          "saut de TemporalFix absent");
  require(!memory.holds(ChainStage::Upscale, {}) && !memory.holds(ChainStage::Motion, {}),
          "SPAN/interpolation retirés");
  require(!memory.find_inner(tfix_vk_runtime_key("vulkan", 1280, 720)) &&
              !memory.find_inner(tfix_vk_runtime_key("tensorrt", 1920, 1080)),
          "clé taille/moteur contaminée");
  require(!remember_tfix_vk_runtime(&memory, local, "vulkan", 1920, 1080), "boucle de réouverture");
  memory.forget();
  require(memory.empty(), "Réessayer ne réinitialise pas");
  std::cout
      << "CPU PASS : fatal ring, 5 refus hors périmètre, repli S1 sans SPAN, isolation moteur, réessayer\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
