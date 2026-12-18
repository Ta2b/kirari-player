// extern "C" entry points of a backend library built on VulkanBackend (gpu/backend.h): kirari_backend_vulkan.
// No exception crosses the boundary: the returned backend is wrapped by GuardedBackend
// (gpu/guarded_backend.h), an internal exception becomes a named refusal. The library's channels (core/log.h)
// go to the BackendInit::log callback; with several backends created, the last callback receives everything.
//
// Included by a single file of each library, which writes:
//   KIRARI_VULKAN_BACKEND_ENTRY_POINTS("Vulkan", options_function)
#pragma once

#include <exception>
#include <format>
#include <memory>
#include <string>
#include <string_view>

#include "gpu/backend.h"
#include "gpu/guarded_backend.h"
#include "gpu/module_logs.h"
#include "gpu/vulkan/backend/backend.h"

namespace kirari::gpu::vk::entry {

inline void tell(const BackendInit* init, Refusal refusal) {
  if (init != nullptr && init->refusal != nullptr) *init->refusal = std::move(refusal);
}

template <class MakeOptions>
Backend* create(int abi, const BackendInit* init, std::string_view label, MakeOptions make_options) noexcept {
  if (init == nullptr) return nullptr;
  if (abi != kBackendAbi) {
    tell(init, {RefusalCode::AbiMismatch,
                std::format("backend {} d'interface {}, appel en version {}", label, kBackendAbi, abi)});
    return nullptr;
  }
  try {
    route_module_logs(init->log);
    auto backend = VulkanBackend::create(*init, make_options());
    if (!backend) {
      tell(init, backend.error());
      return nullptr;
    }
    return new GuardedBackend(std::move(*backend));  // NOLINT(cppcoreguidelines-owning-memory)
  } catch (const std::exception& e) {
    tell(init, {RefusalCode::LibraryUnavailable, std::format("backend {} : exception {}", label, e.what())});
  } catch (...) {
    tell(init, {RefusalCode::LibraryUnavailable, std::format("backend {} : exception inconnue", label)});
  }
  return nullptr;
}

}  // namespace kirari::gpu::vk::entry

#define KIRARI_VULKAN_BACKEND_ENTRY_POINTS(label, make_options)                                          \
  extern "C" KIRARI_BACKEND_EXPORT int kirari_backend_abi() noexcept {                                   \
    return kirari::gpu::kBackendAbi;                                                                     \
  }                                                                                                      \
  extern "C" KIRARI_BACKEND_EXPORT std::uint64_t kirari_backend_layout() noexcept {                      \
    return kirari::gpu::kBackendLayout;                                                                  \
  }                                                                                                      \
  extern "C" KIRARI_BACKEND_EXPORT kirari::gpu::Backend* kirari_backend_create(                          \
      int abi, const kirari::gpu::BackendInit* init) noexcept {                                          \
    return kirari::gpu::vk::entry::create(abi, init, label, make_options);                               \
  }                                                                                                      \
  extern "C" KIRARI_BACKEND_EXPORT void kirari_backend_destroy(kirari::gpu::Backend* backend) noexcept { \
    delete backend;                                                                                      \
  }
