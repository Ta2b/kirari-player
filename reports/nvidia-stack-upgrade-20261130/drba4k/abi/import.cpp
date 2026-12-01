// Caller ABI du vrai module, liste de confiance synthétique, jamais signature de release.
#include "gpu/backend.h"
#include "gpu/prebuilt_plan.h"

#include <dlfcn.h>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  using namespace kirari;
  if (argc != 5 && argc != 9) return 64;
  const std::string_view mode = argv[4];
  if (mode != "normal" && mode != "cache-only") return 64;
  void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    std::cerr << dlerror() << '\n';
    return 1;
  }
  const auto abi = reinterpret_cast<gpu::BackendAbiFn>(dlsym(library, "kirari_backend_abi"));
  const auto layout = reinterpret_cast<gpu::BackendLayoutFn>(dlsym(library, "kirari_backend_layout"));
  const auto create = reinterpret_cast<gpu::BackendCreatePrebuiltV1Fn>(
      dlsym(library, "kirari_backend_create_prebuilt_v1"));
  const auto destroy = reinterpret_cast<gpu::BackendDestroyFn>(dlsym(library, "kirari_backend_destroy"));
  if (!abi || !layout || !create || !destroy || !gpu::check_backend_abi(abi(), layout())) return 5;
  Refusal refusal{};
  const gpu::BackendInit init{.cache_dir = argv[2],
                              .log = [](auto, std::string_view message) { std::cerr << message << '\n'; },
                              .trials = mode == "cache-only" ? gpu::kTrialTrtCacheOnly : 0,
                              .refusal = &refusal};
  gpu::PrebuiltPlan entry;
  if (argc == 9)
    entry = {.name = argv[5], .path = argv[6], .size = std::stoull(argv[8]), .sha256 = argv[7]};
  gpu::Backend* backend = create(gpu::kBackendAbi, &init, argc == 9 ? &entry : nullptr, argc == 9 ? 1 : 0);
  if (!backend) {
    std::cerr << "CREATE_REFUSAL=" << name(refusal.code) << ' ' << refusal.detail << '\n';
    return 2;
  }
  const gpu::Shape shape{{1, 7, 2176, 3840}};
  const gpu::ModelSpec model{.id = "distildrba-4k",
                             .onnx_path = argv[3],
                             .sha256 = "33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648",
                             .precision = gpu::TensorType::F16,
                             .tuned = true};
  gpu::Progress progress{};
  const auto artifact = backend->build(model, {shape, shape, shape}, progress);
  int status = 0;
  if (artifact) {
    std::cout << "ARTIFACT=" << artifact->path.string() << "\nREUSED=" << artifact->reused << '\n';
    const auto loaded = backend->load(*artifact);
    if (!loaded) {
      std::cerr << "LOAD_REFUSAL=" << name(loaded.error().code) << ' ' << loaded.error().detail << '\n';
      status = 4;
    } else {
      const auto inputs = (*loaded)->input_names();
      const auto outputs = (*loaded)->output_names();
      if (inputs.size() != 2 || std::set<std::string>(inputs.begin(), inputs.end()) !=
                                    std::set<std::string>{"pair01", "pair12"} ||
          outputs.size() != 1 || outputs[0] != "out") {
        std::cerr << "BINDINGS_REFUSAL=ModelMismatch\n";
        status = 6;
      } else {
        std::cout << "BINDINGS=pair01,pair12->out\n";
      }
    }
  } else {
    std::cerr << "REFUSAL=" << name(artifact.error().code) << ' ' << artifact.error().detail << '\n';
    status = 3;
  }
  destroy(backend);
  dlclose(library);
  return status;
}
