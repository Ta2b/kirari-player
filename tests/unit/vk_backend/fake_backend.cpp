// Dummy backend library of another version of the interface, built for the tests and never stored in the
// repository: the loader must refuse it before kirari_backend_create.
#include <cstdint>

#if defined(_WIN32)
#define KIRARI_FAKE_EXPORT __declspec(dllexport)
#else
#define KIRARI_FAKE_EXPORT __attribute__((visibility("default")))
#endif

extern "C" KIRARI_FAKE_EXPORT int kirari_backend_abi() noexcept {
  return 2;
}

extern "C" KIRARI_FAKE_EXPORT std::uint64_t kirari_backend_layout() noexcept {
  return 0;
}
