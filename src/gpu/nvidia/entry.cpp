// Points d'entrée du module CUDA (gpu/backend.h). Aucune exception ne traverse la frontière C : un échec
// devient nullptr et un refus dans init->refusal.
#include <format>
#include <string>

#include "gpu/backend.h"
#include "gpu/guarded_backend.h"
#include "gpu/module_logs.h"
#include "gpu/nvidia/tensorrt_backend.h"

namespace {

void tell(const kirari::gpu::BackendInit* init, kirari::Refusal refusal) {
  if (init != nullptr && init->refusal != nullptr) *init->refusal = std::move(refusal);
}

}  // namespace

extern "C" KIRARI_BACKEND_EXPORT int kirari_backend_abi() noexcept {
  return kirari::gpu::kBackendAbi;
}

extern "C" KIRARI_BACKEND_EXPORT std::uint64_t kirari_backend_layout() noexcept {
  return kirari::gpu::kBackendLayout;
}

namespace {

kirari::gpu::Backend* create_backend(int abi, const kirari::gpu::BackendInit* init) noexcept {
  if (init == nullptr) return nullptr;
  if (abi != kirari::gpu::kBackendAbi) {
    tell(init,
         {kirari::RefusalCode::AbiMismatch,
          std::format("backend tensorrt : ABI {} demandée, {} fournie", abi, kirari::gpu::kBackendAbi)});
    return nullptr;
  }
  try {
    // Les canaux de la bibliothèque vers le journal du lecteur, comme pour Vulkan.
    kirari::gpu::route_module_logs(init->log);
    auto backend = kirari::gpu::cuda::TensorRtBackend::create(*init);
    if (!backend) {
      tell(init, std::move(backend.error()));
      return nullptr;
    }
    return new kirari::gpu::GuardedBackend(std::move(*backend));  // NOLINT(cppcoreguidelines-owning-memory)
  } catch (...) {
    tell(init, kirari::refusal_from_exception(kirari::RefusalCode::LibraryUnavailable, "backend tensorrt"));
    return nullptr;
  }
}

}  // namespace

extern "C" KIRARI_BACKEND_EXPORT kirari::gpu::Backend* kirari_backend_create(
    int abi, const kirari::gpu::BackendInit* init) noexcept {
  return create_backend(abi, init);
}

extern "C" KIRARI_BACKEND_EXPORT void kirari_backend_destroy(kirari::gpu::Backend* backend) noexcept {
  delete backend;
}
