// UTF-8 paths and texts: what Windows would read differently in its ANSI page.
#include "core/ansi_path.h"

#include <algorithm>
#include <array>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/utf8.h"
#include "core/utf8_path.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#endif

using namespace kirari::core;

TEST_CASE("is_utf8: valid and malformed forms", "[core][utf8]") {
  CHECK(is_utf8(""));
  CHECK(is_utf8("ASCII"));
  CHECK(is_utf8("é ü 日本 \xf0\x9f\x8e\x9e"));  // 2, 3 and 4 bytes
  CHECK(is_utf8("\xf4\x8f\xbf\xbf"));           // U+10FFFF, the last code point
  CHECK_FALSE(is_utf8("\xff"));                 // byte never valid
  CHECK_FALSE(is_utf8("\x80"));                 // isolated continuation byte
  CHECK_FALSE(is_utf8("\xc3"));                 // cut sequence
  CHECK_FALSE(is_utf8("\xc0\xaf"));             // overlong form of "/"
  CHECK_FALSE(is_utf8("\xe0\x80\xaf"));         // same over three bytes
  CHECK_FALSE(is_utf8("\xed\xa0\x80"));         // half of a UTF-16 pair
  CHECK_FALSE(is_utf8("\xf4\x90\x80\x80"));     // beyond U+10FFFF
  CHECK_FALSE(is_utf8("\xf5\x80\x80\x80"));     // lead byte out of range
}

TEST_CASE("ansi_safe_path: a path outside the ANSI code page takes its short name (A05-11, A06-02)",
          "[core][utf8]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / fs::path(u8"kirari-ansi-Юля-テスト");
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path existing = dir / "model.onnx";
  {
    std::ofstream(existing) << "x";
  }
  const fs::path to_write = dir / "aji-v3-abc.engine";  // not there yet: the name stays, the folder shortens
#ifdef _WIN32
  // The SYSTEM's ANSI page (that of trtexec), not the process's: kirari's UTF-8 manifest sets CP_ACP to 65001
  // whatever the system says.
  std::array<wchar_t, 16> page_text{};
  DWORD page_size = static_cast<DWORD>(sizeof(page_text));
  REQUIRE(RegGetValueW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\Nls\\CodePage", L"ACP",
                       RRF_RT_REG_SZ, nullptr, page_text.data(), &page_size) == ERROR_SUCCESS);
  const unsigned long system_page = std::wcstoul(page_text.data(), nullptr, 10);
  for (const fs::path& path : {existing, to_write}) {
    const auto safe = kirari::core::ansi_command_path(path);
    if (system_page == CP_UTF8) {
      // "Use Unicode UTF-8": everything can be written, the path stays whole.
      REQUIRE(safe.has_value());
      CHECK(*safe == kirari::core::to_utf8(path));
      continue;
    }
    // Without a short name on this volume (fsutil 8dot3name), no safe form: the refusal is said before
    // launching.
    if (!safe) {
      WARN("no 8.3 short name on this volume: safe form not found, reported by nullopt");
      CHECK(kirari::core::ansi_safe_path(path) == kirari::core::to_utf8(path));
      continue;
    }
    CHECK(std::ranges::all_of(*safe, [](char c) { return static_cast<unsigned char>(c) < 0x80; }));
    CHECK(fs::equivalent(kirari::core::path_from_utf8(*safe).parent_path(), dir));
    if (path == existing) {
      CHECK(fs::equivalent(kirari::core::path_from_utf8(*safe),
                           existing));  // the file takes its short name
    } else {
      CHECK(kirari::core::path_from_utf8(*safe).filename() == path.filename());
    }
  }
#else
  CHECK(kirari::core::ansi_command_path(existing) == kirari::core::to_utf8(existing));
  CHECK(kirari::core::ansi_safe_path(existing) == kirari::core::to_utf8(existing));
  CHECK(kirari::core::ansi_safe_path(to_write) == kirari::core::to_utf8(to_write));
#endif
  CHECK(kirari::core::ansi_safe_path(fs::path("C:/ascii/file.onnx")) == "C:/ascii/file.onnx");
  fs::remove_all(dir);
}

TEST_CASE("C04-07: an unreadable system code page does not render a non-representable ASCII path",
          "[core][utf8]") {
  using kirari::core::ansi_page_decides;
  // Page 0: reading the system page failed. ASCII passes, the rest is not proven.
  CHECK(ansi_page_decides(0, u"C:/models/rife.onnx") == std::optional<bool>(true));
  CHECK(ansi_page_decides(0, u"C:/mod\u00e8les/rife.onnx") == std::optional<bool>(false));
  CHECK(ansi_page_decides(0, u"") == std::optional<bool>(true));
  // System UTF-8: everything can be written.
  CHECK(ansi_page_decides(65001, u"C:/\u65e5\u672c/rife.onnx") == std::optional<bool>(true));
  // A real page (1252): only Windows can tell whether the text fits.
  CHECK_FALSE(ansi_page_decides(1252, u"C:/mod\u00e8les").has_value());
}
