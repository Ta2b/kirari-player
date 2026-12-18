// Dummy shared library of the vk_compute tests: it opens like a Vulkan loader, but does not export
// vkGetInstanceProcAddr. The context must refuse it (LibraryUnavailable) instead of calling a missing symbol.
#if defined(_WIN32)
#define KIRARI_FAKE_EXPORT __declspec(dllexport)
#else
#define KIRARI_FAKE_EXPORT __attribute__((visibility("default")))
#endif

extern "C" KIRARI_FAKE_EXPORT int kirari_fake_vulkan_loader() {
  return 0;
}
