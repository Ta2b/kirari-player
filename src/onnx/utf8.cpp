#include "onnx/utf8.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "core/utf8.h"
#include "core/utf8_path.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <system_error>
#include <vector>
#include <windows.h>
#endif

namespace kirari::onnx {

std::string utf8_path(const std::filesystem::path& path) {
  return core::to_utf8(path);
}

std::filesystem::path path_from_utf8(std::string_view text) {
  return core::path_from_utf8(text);
}

std::optional<bool> ansi_page_decides(std::uint32_t page, std::u16string_view text) {
  if (text.empty() || page == 65001) return true;
  if (page == 0) {
    return std::ranges::all_of(text,
                               [](char16_t c) { return c < 0x80; });  // illisible : seul l'ASCII est sûr
  }
  return std::nullopt;
}

#ifdef _WIN32
namespace {

// La page de code ANSI du SYSTÈME, celle que relisent les programmes sans manifeste UTF-8 (trtexec, curl,
// tar). Les exécutables d'kirari portent activeCodePage=UTF-8 : pour eux CP_ACP vaut 65001, quelle que soit
// la page du système (B34-01). 0 quand elle ne se lit pas.
UINT system_ansi_code_page() {
  DWORD page = 0;
  const int written =
      GetLocaleInfoEx(LOCALE_NAME_SYSTEM_DEFAULT, LOCALE_IDEFAULTANSICODEPAGE | LOCALE_RETURN_NUMBER,
                      reinterpret_cast<LPWSTR>(&page), static_cast<int>(sizeof(page) / sizeof(wchar_t)));
  return written > 0 ? static_cast<UINT>(page) : 0;
}

// Le texte s'écrit-il dans la page ANSI du système sans caractère de remplacement ?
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
  // La plus longue partie qui existe prend son nom court ; ce qui reste (le fichier à écrire) est ajouté.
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

bool is_utf8(std::string_view text) {
  return core::is_utf8(text);
}

}  // namespace kirari::onnx
