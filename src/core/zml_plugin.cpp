#include "core/zml_plugin.h"

#include <string>

#include "core/utf8_path.h"

namespace kirari {
std::filesystem::path zml_plugin_path(const std::filesystem::path& module, GpuVendor vendor) {
  const char* platform = nullptr;
  const char* development = nullptr;
  switch (vendor) {
    case GpuVendor::Nvidia:
      platform = "cuda";
      development = KIRARI_ZML_CUDA_PLUGIN;
      break;
    case GpuVendor::Amd:
      platform = "rocm";
      development = KIRARI_ZML_ROCM_PLUGIN;
      break;
    case GpuVendor::Intel:
      platform = "oneapi";
      development = KIRARI_ZML_ONEAPI_PLUGIN;
      break;
    case GpuVendor::Apple:
      platform = "metal";
      development = KIRARI_ZML_METAL_PLUGIN;
      break;
    default:
      return {};
  }
#if defined(_WIN32)
  auto library = std::string("zml_") + platform + ".dll";
#elif defined(__APPLE__)
  auto library = std::string("libzml_") + platform + ".dylib";
#else
  auto library = std::string("libzml_") + platform + ".so";
#endif
  auto local = module.parent_path() / "zml" / platform / "lib" / library;
  std::error_code ec;
  for (const auto& file : {local, core::path_from_utf8(development)}) {
    if (file.is_absolute() && std::filesystem::is_regular_file(file, ec)) return file;
  }
  return {};
}
}  // namespace kirari
