// Library loaded at run time: dlopen on Linux, LoadLibraryExW on Windows. Closed on destruction; a symbol is
// only valid while it lives.
#pragma once

#include <algorithm>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <string>
#include <type_traits>
#include <utility>

#include "core/types.h"
#include "core/utf8_path.h"

namespace kirari {

// Path as UTF-8 text for messages: path::string() throws on Windows for a character outside the ANSI code
// page.
inline std::string library_path_text(const std::filesystem::path& path) {
  std::string text = core::to_utf8(path);  // never throws, even on an NTFS name without valid UTF-8
#ifdef _WIN32
  std::ranges::replace(text, '\\', '/');
#endif
  return text;
}

enum class SymbolScope : std::uint8_t {
  Local,   // RTLD_LOCAL: symbols reserved to the libraries that depend on it
  Global,  // RTLD_GLOBAL: visible to the libraries opened afterwards
};

class DynamicLibrary {
 public:
  // Refuses (LibraryUnavailable) a relative path, or with the system loader's message.
  static std::expected<DynamicLibrary, Refusal> open(const std::filesystem::path& path,
                                                     SymbolScope scope = SymbolScope::Local);
  // A system library, by its bare name ("libvulkan.so.1", "vulkan-1.dll"): the system loader searches its own
  // directories (on Windows, System32 only: neither PATH, nor the player directory, nor those of libraries
  // already open). Reserved for names fixed in the code: a name read from a file goes through open.
  static std::expected<DynamicLibrary, Refusal> open_system(const char* name);

  DynamicLibrary(DynamicLibrary&& other) noexcept;
  DynamicLibrary& operator=(DynamicLibrary&& other) noexcept;
  DynamicLibrary(const DynamicLibrary&) = delete;
  DynamicLibrary& operator=(const DynamicLibrary&) = delete;
  ~DynamicLibrary();

  const std::filesystem::path& path() const { return path_; }

  // Fn is a function type: symbol<RunFn>("NvVFX_Run") returns a RunFn*.
  template <class Fn>
  std::expected<Fn*, Refusal> symbol(const char* name) const {
    void* address = raw_symbol(name);
    if (address == nullptr) {
      return std::unexpected(
          Refusal{RefusalCode::LibraryUnavailable,
                  std::format("symbol {} missing from {}", name, library_path_text(path_.filename()))});
    }
    // void* to function pointer: conditionally supported by C++, guaranteed by POSIX (dlsym) and by Windows
    // (GetProcAddress).
    static_assert(std::is_function_v<Fn> && sizeof(Fn*) == sizeof(void*));
    return reinterpret_cast<Fn*>(address);
  }

 private:
  DynamicLibrary(void* handle, std::filesystem::path path) : handle_(handle), path_(std::move(path)) {}
  void* raw_symbol(const char* name) const;
  void close();

  void* handle_ = nullptr;
  std::filesystem::path path_;
};

}  // namespace kirari
