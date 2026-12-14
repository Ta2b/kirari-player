// L'instance de construction d'une ouverture (EngineRequest::builder, engine_build.h).
#include "app/play/engines/engine_build.h"

#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "stage_rig.h"

using namespace kirari;
using namespace kirari::app::play;

namespace {

void destroy_fake(gpu::Backend* backend) noexcept {
  delete backend;  // NOLINT(cppcoreguidelines-owning-memory) : l'instance du test, créée par new
}

std::expected<gpu::Artifact, Refusal> wait_result(EngineBuild& build) {
  const auto limit = std::chrono::steady_clock::now() + std::chrono::minutes(2);
  while (std::chrono::steady_clock::now() < limit) {
    if (std::optional<std::expected<gpu::Artifact, Refusal>> result = build.result()) return *result;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return std::unexpected(Refusal{RefusalCode::Cancelled, "délai du test"});
}

}  // namespace

// Le verdict des noyaux refusé fait passer la chaîne de CUDA à Vulkan au milieu d'une ouverture : l'instance
// gardée, créée par l'autre bibliothèque, ne construit pas les moteurs suivants (ils se chargent sous
// Vulkan).
TEST_CASE("EngineBuild : une instance d'une autre bibliothèque ne construit pas", "[app][engines]") {
  const std::filesystem::path path(KIRARI_BACKEND_VULKAN);
  if (path.empty() || !std::filesystem::is_regular_file(path)) SKIP("backend Vulkan non construit");
  auto library = BackendLibrary::open(std::span(&path, 1));
  REQUIRE(library);
  // L'instance d'une autre bibliothèque : un backend factice, qui refuse chaque construction en le disant.
  auto builder = std::make_shared<BackendLibrary::Instance>(
      new app::play::test::FakeBackend(),
      BackendLibrary::Destroy{.destroy = &destroy_fake, .library = nullptr});
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-engine-build";
  auto build = EngineBuild::start(
      EngineRequest{.library = *library,
                    .init = {.cache_dir = dir},
                    .model = {.id = "absent", .onnx_path = dir / "absent.onnx", .sha256 = "0"},
                    .builder = builder});
  REQUIRE(build);
  const auto result = wait_result(**build);
  // Le modèle n'existe pas : refusé, mais par le backend de la requête (ou à sa création, sans Vulkan).
  REQUIRE_FALSE(result);
  CHECK(result.error().detail.find("backend factice") == std::string::npos);
}
