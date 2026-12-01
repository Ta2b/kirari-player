// Calcul des noms de la vraie recette candidate, sans initialiser CUDA ni TensorRT.
#include <charconv>
#include <iostream>
#include <set>

#include "prepare/drba4k_prewarm.h"

int main(int argc, char** argv) {
  using namespace kirari;
  using namespace kirari::prepare;
  if (argc != 3) return 64;
  const std::string_view uuid = argv[2];  // UUID relevé sur le GPU, 32 caractères hexadécimaux
  if (uuid.size() != 32) return 64;
  TrtexecConfig config;
  config.runtime = {.major = 11, .minor = 5, .patch = 0, .headers_build = 63, .cuda_runtime = 13050};
  config.device = {.name = "NVIDIA GeForce RTX 4070 Ti", .sm_major = 8, .sm_minor = 9};
  for (std::size_t i = 0; i < config.device.uuid.size(); ++i) {
    unsigned value{};
    const auto begin = uuid.data() + i * 2;
    const auto parsed = std::from_chars(begin, begin + 2, value, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != begin + 2 || value > 255) return 64;
    config.device.uuid[i] = static_cast<std::uint8_t>(value);
  }
  config.raw_vendor = true;
  config.prebuilt_runtime_build = 63;
  config.prebuilt_builder_sha256 = "af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85";
  config.classic_prewarm = config.prewarm_cache = config.cache_only = true;
  config.certified_recipe = CertifiedRecipe::Drba4k115;
  const gpu::ModelSpec model{.id = "distildrba-4k",
                             .onnx_path = argv[1],
                             .sha256 = "33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648",
                             .precision = gpu::TensorType::F16,
                             .tuned = true};
  const gpu::Shape shape{{1, 7, 2176, 3840}};
  const gpu::ShapeSet shapes{shape, shape, shape};
  if (!drba4k_requires_certified_115(model, config, shapes) || !certified_115_raw_identity(config)) return 2;
  const auto source = read_model(model, config.input_name);
  if (!source) {
    std::cerr << source.error().detail << '\n';
    return 3;
  }
  std::set<std::string> inputs;
  for (const auto& input : source->summary.inputs) inputs.insert(input.name);
  if (source->summary.inputs.size() != 2 || inputs != std::set<std::string>{"pair01", "pair12"}) return 4;
  const auto plan = plan_build(config, model, *source, shapes);
  if (!plan || plan->prebuilt_file.empty()) return 5;
  auto generic = config;
  generic.certified_recipe = CertifiedRecipe::None;
  generic.classic_prewarm = generic.prewarm_cache = false;
  auto old = config;
  old.certified_recipe = CertifiedRecipe::None;
  const auto generic_plan = plan_build(generic, model, *source, shapes);
  const auto old_plan = plan_build(old, model, *source, shapes);
  if (!generic_plan || !old_plan || generic_plan->prebuilt_file == plan->prebuilt_file ||
      old_plan->prebuilt_file == plan->prebuilt_file || generic_plan->engine_file == plan->engine_file ||
      old_plan->engine_file == plan->engine_file) return 6;
  std::cout << "LOCAL=" << plan->engine_file << "\nPORTABLE=" << plan->prebuilt_file
            << "\nGENERIC=" << generic_plan->prebuilt_file << "\nUNCERTIFIED_CLASSIC=" << old_plan->prebuilt_file
            << "\nCONTENT=" << source->content_key << '\n';
}
