// Qualification du point d'entrée backend préconstruit ; le catalogue signé est testé séparément.
#include "gpu/backend.h"
#include "gpu/prebuilt_plan.h"

#include <dlfcn.h>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
  using namespace kirari;
  if (argc != 4 && argc != 6) return 64;
  void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    std::cerr << dlerror() << '\n';
    return 1;
  }
  const auto create = reinterpret_cast<gpu::BackendCreateFn>(dlsym(library, "kirari_backend_create"));
  const auto destroy = reinterpret_cast<gpu::BackendDestroyFn>(dlsym(library, "kirari_backend_destroy"));
  if (!create || !destroy) return 5;
  Refusal refusal{};
  gpu::BackendInit init{.cache_dir = argv[2],
                        .log = [](auto, std::string_view message) { std::cerr << message << '\n'; },
                        .trials = gpu::kTrialTrtCacheOnly,
                        .refusal = &refusal};
  gpu::Backend* backend = nullptr;
  if (argc == 6) {
    const std::filesystem::path path = argv[4];
    const auto prebuilt = reinterpret_cast<gpu::BackendCreatePrebuiltV1Fn>(
        dlsym(library, "kirari_backend_create_prebuilt_v1"));
    if (!prebuilt) return 5;
    const gpu::PrebuiltPlan plan{.name = path.filename().string(),
                                 .path = path,
                                 .size = std::filesystem::file_size(path),
                                 .sha256 = argv[5]};
    backend = prebuilt(gpu::kBackendAbi, &init, &plan, 1);
  } else {
    backend = create(gpu::kBackendAbi, &init);
  }
  if (!backend) {
    std::cerr << refusal.detail << '\n';
    return 2;
  }
  const gpu::Shape shape{{1, 7, 2176, 3840}};
  const gpu::ModelSpec model{.id = "drba4k-raw-import", .onnx_path = argv[3],
                             .sha256 = "33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648"};
  gpu::Progress progress{};
  const auto artifact = backend->build(model, {shape, shape, shape}, progress);
  int status = 0;
  if (artifact) {
    std::cout << "ARTIFACT=" << artifact->path.string() << "\nREUSED=" << artifact->reused << '\n';
    const auto loaded = backend->load(*artifact);
    if (!loaded) {
      std::cerr << loaded.error().detail << '\n';
      status = 4;
    }
  } else {
    std::cerr << "REFUSAL=" << int(artifact.error().code) << ' ' << artifact.error().detail << '\n';
    status = 3;
  }
  destroy(backend);
  dlclose(library);
  return status;
}
