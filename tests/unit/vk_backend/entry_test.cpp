// kirari_backend_vulkan loaded as the player loads it: by its path, entry points read by name, version and
// fingerprint checked by check_backend_abi before kirari_backend_create. A library of another ABI is refused;
// a wrong version passed to create too.
#include <memory>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "gpu/backend.h"
#include "net_rig.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using namespace kirari;
using namespace kirari::gpu;

namespace {

// An open library, closed at destruction.
class Library {
 public:
  explicit Library(const char* path) {
#if defined(_WIN32)
    handle_ = LoadLibraryA(path);
#else
    handle_ = dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
  }
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  Library(Library&&) = delete;
  Library& operator=(Library&&) = delete;
  ~Library() {
    if (handle_ == nullptr) return;
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(handle_));
#else
    dlclose(handle_);
#endif
  }
  bool open() const { return handle_ != nullptr; }
  template <class Fn>
  Fn symbol(const char* name) const {
#if defined(_WIN32)
    return reinterpret_cast<Fn>(GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
    return reinterpret_cast<Fn>(dlsym(handle_, name));
#endif
  }

 private:
  void* handle_ = nullptr;
};

}  // namespace

TEST_CASE("Entrée : kirari_backend_vulkan se charge et vérifie son ABI", "[vk_backend][entry]") {
  const Library library(KIRARI_TEST_BACKEND);
  REQUIRE(library.open());
  const auto abi = library.symbol<BackendAbiFn>("kirari_backend_abi");
  const auto layout = library.symbol<BackendLayoutFn>("kirari_backend_layout");
  const auto create = library.symbol<BackendCreateFn>("kirari_backend_create");
  const auto destroy = library.symbol<BackendDestroyFn>("kirari_backend_destroy");
  REQUIRE(abi != nullptr);
  REQUIRE(layout != nullptr);
  REQUIRE(create != nullptr);
  REQUIRE(destroy != nullptr);
  CHECK(check_backend_abi(abi(), layout()).has_value());

  // Another version passed to create: nullptr and AbiMismatch, without touching the device.
  Refusal refusal;
  BackendInit init{.refusal = &refusal};
  CHECK(create(kBackendAbi + 1, &init) == nullptr);
  CHECK(refusal.code == RefusalCode::AbiMismatch);
  CHECK(create(kBackendAbi, nullptr) == nullptr);

  // A render device that is not Vulkan: DeviceMismatch.
  const GpuDevice cuda{.api = GpuApi::Cuda};
  init.render = &cuda;
  CHECK(create(kBackendAbi, &init) == nullptr);
  CHECK(refusal.code == RefusalCode::DeviceMismatch);

  // Without a device given: the backend creates its own, and logs through the callback.
  int messages = 0;
  init = BackendInit{.log = [&](BackendLogLevel, std::string_view) { ++messages; }, .refusal = &refusal};
  Backend* backend = create(kBackendAbi, &init);
  if (backend == nullptr) {
    if (refusal.code == RefusalCode::LibraryUnavailable || refusal.code == RefusalCode::DeviceUnavailable) {
      SKIP("aucun Vulkan : " << vk::test::describe(refusal));
    }
    FAIL(vk::test::describe(refusal));
  }
  CHECK(backend->capabilities().name == "vulkan");
  CHECK(messages > 0);
  CHECK(backend->kernels() != nullptr);
  destroy(backend);
}

TEST_CASE("Entrée : une bibliothèque d'une autre ABI est refusée", "[vk_backend][entry]") {
  const Library library(KIRARI_TEST_FAKE_BACKEND);
  REQUIRE(library.open());
  const auto abi = library.symbol<BackendAbiFn>("kirari_backend_abi");
  const auto layout = library.symbol<BackendLayoutFn>("kirari_backend_layout");
  REQUIRE(abi != nullptr);
  REQUIRE(layout != nullptr);
  const auto checked = check_backend_abi(abi(), layout());
  REQUIRE_FALSE(checked);
  CHECK(checked.error().code == RefusalCode::AbiMismatch);
  CHECK(library.symbol<BackendCreateFn>("kirari_backend_create") == nullptr);
}
