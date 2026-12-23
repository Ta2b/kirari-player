#include "core/ansi_path.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "core/utf8_path.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <array>
#include <charconv>
#include <system_error>
#include <vector>
#include <windows.h>
#endif

namespace kirari::core {

std::optional<bool> ansi_page_decides(std::uint32_t page, std::u16string_view text) {
  if (text.empty() || page == 65001) return true;
  if (page == 0) {
    return std::ranges::all_of(text, [](char16_t c) { return c < 0x80; });  // unreadable: only ASCII is safe
  }
  return std::nullopt;
}

#ifdef _WIN32
namespace {

// The SYSTEM's ANSI code page, the one programs without a UTF-8 manifest read back (curl, tar).
// kirari's executables carry activeCodePage=UTF-8: for them CP_ACP is 65001, whatever the system's page. The
// registry holds the page Windows starts with, 65001 under "Use Unicode UTF-8"; the system's language, read
// without it, may still give its own page then. 0 when neither can be read.
UINT system_ansi_code_page() {
  std::array<char, 16> text{};
  DWORD size = static_cast<DWORD>(sizeof(text));
  UINT stored = 0;
  if (RegGetValueA(HKEY_LOCAL_MACHINE, "SYSTEM\\CurrentControlSet\\Control\\Nls\\CodePage", "ACP",
                   RRF_RT_REG_SZ, nullptr, text.data(), &size) == ERROR_SUCCESS &&
      std::from_chars(text.data(), text.data() + text.size(), stored).ec == std::errc{} && stored != 0)
    return stored;
  DWORD page = 0;
  const int written =
      GetLocaleInfoEx(LOCALE_NAME_SYSTEM_DEFAULT, LOCALE_IDEFAULTANSICODEPAGE | LOCALE_RETURN_NUMBER,
                      reinterpret_cast<LPWSTR>(&page), static_cast<int>(sizeof(page) / sizeof(wchar_t)));
  return written > 0 ? static_cast<UINT>(page) : 0;
}

// Can the text be written in the system's ANSI page without a replacement character?
bool ansi_representable(const std::wstring& text) {
  const UINT page = system_ansi_code_page();
  const std::u16string wide(text.begin(), text.end());
  if (const auto decided = ansi_page_decides(page, wide)) return *decided;
  BOOL replaced = FALSE;
  const int size = WideCharToMultiByte(page, WC_NO_BEST_FIT_CHARS, text.c_str(),
                                       static_cast<int>(text.size()), nullptr, 0, nullptr, &replaced);
  return size > 0 && replaced == FALSE;
}

std::wstring short_name(const std::wstring& existing) {
  const DWORD size = GetShortPathNameW(existing.c_str(), nullptr, 0);
  if (size == 0) return {};
  std::vector<wchar_t> out(size);
  const DWORD written = GetShortPathNameW(existing.c_str(), out.data(), size);
  if (written == 0 || written >= size) return {};
  return {out.data(), written};
}

}  // namespace
#endif

std::optional<std::string> ansi_command_path(const std::filesystem::path& path) {
#ifdef _WIN32
  if (ansi_representable(path.native())) return core::to_utf8(path);
  // The longest part that exists takes its short name; what remains (the file to write) is appended.
  std::filesystem::path existing = path;
  std::filesystem::path rest;
  std::error_code error;
  while (!existing.empty() && !std::filesystem::exists(existing, error)) {
    rest = rest.empty() ? existing.filename() : existing.filename() / rest;
    if (existing == existing.parent_path()) break;
    existing = existing.parent_path();
  }
  const std::wstring shortened = existing.empty() ? std::wstring() : short_name(existing.native());
  if (shortened.empty()) return std::nullopt;
  const std::filesystem::path candidate =
      rest.empty() ? std::filesystem::path(shortened) : std::filesystem::path(shortened) / rest;
  if (!ansi_representable(candidate.native())) return std::nullopt;
  return core::to_utf8(candidate);
#else
  return core::to_utf8(path);
#endif
}

std::string ansi_safe_path(const std::filesystem::path& path) {
  if (auto safe = ansi_command_path(path)) return std::move(*safe);
  return core::to_utf8(path);
}

}  // namespace kirari::core
