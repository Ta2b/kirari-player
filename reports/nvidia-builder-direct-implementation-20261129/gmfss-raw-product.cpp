// Qualification du vrai constructeur backend sur la fusion GMFSS t2 exacte (cache privé).
#include "gpu/backend.h"

#include <dlfcn.h>
#include <iostream>

int main(int argc, char** argv) {
  using namespace kirari;
  if (argc != 4) return 64;
  void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    std::cerr << dlerror() << '\n';
    return 1;
  }
  const auto create = reinterpret_cast<gpu::BackendCreateFn>(dlsym(library, "kirari_backend_create"));
  const auto destroy = reinterpret_cast<gpu::BackendDestroyFn>(dlsym(library, "kirari_backend_destroy"));
  if (!create || !destroy) return 5;
  Refusal refusal{};
  const gpu::BackendInit init{.cache_dir = argv[2],
                              .log = [](auto, std::string_view message) { std::cerr << message << '\n'; },
                              .refusal = &refusal};
  gpu::Backend* backend = create(gpu::kBackendAbi, &init);
  if (!backend) {
    std::cerr << refusal.detail << '\n';
    return 2;
  }
  // half0, première entrée de la fusion, est à demi-résolution ; la sortie est 1152×1920.
  const gpu::Shape shape{{1, 3, 576, 960}};
  const std::filesystem::path model_path = argv[3];
  const gpu::ModelSpec model{.id = model_path.stem().string(),
                             .onnx_path = model_path,
                             .sha256 = "76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e",
                             .precision = gpu::TensorType::F16,
                             .tuned = false};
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
