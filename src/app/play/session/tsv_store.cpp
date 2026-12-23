// The session's tab-separated files (tsv_store.h).
#include "app/play/session/tsv_store.h"

#include <algorithm>
#include <chrono>
#include <system_error>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

namespace kirari::app::play::tsv {

bool same_path(std::string_view a, std::string_view b) {
#if defined(_WIN32)
  if (core::iequal(a, b)) return true;
  const std::wstring wa = core::path_from_utf8(a).wstring();
  const std::wstring wb = core::path_from_utf8(b).wstring();
  return CompareStringOrdinal(wa.data(), static_cast<int>(wa.size()), wb.data(), static_cast<int>(wb.size()),
                              TRUE) == CSTR_EQUAL;
#elif defined(__APPLE__)
  return core::iequal(a, b);
#else
  return a == b;
#endif
}

std::vector<std::string_view> lines(std::string_view text) {
  std::vector<std::string_view> out;
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    std::string_view line = text.substr(0, end);
    if (line.ends_with('\r')) line.remove_suffix(1);
    out.push_back(line);
    if (end == std::string_view::npos) break;
    text.remove_prefix(end + 1);
  }
  return out;
}

std::vector<std::string_view> fields(std::string_view line) {
  std::vector<std::string_view> out;
  for (std::size_t at = 0;;) {
    const std::size_t tab = line.find('\t', at);
    out.push_back(line.substr(at, tab == std::string_view::npos ? std::string_view::npos : tab - at));
    if (tab == std::string_view::npos) break;
    at = tab + 1;
  }
  return out;
}

std::string later_fields(std::string_view line, std::size_t known) {
  std::size_t at = 0;
  for (std::size_t i = 0; i < known; ++i) {
    at = line.find('\t', i == 0 ? 0 : at + 1);
    if (at == std::string_view::npos) return {};
  }
  return std::string(line.substr(at));
}

std::string one_line(std::string_view text) {
  std::string out(text);
  std::ranges::replace_if(out, [](char c) { return c == '\t' || c == '\n' || c == '\r'; }, ' ');
  return out;
}

std::optional<std::string> path_field(const std::filesystem::path& path) {
  std::error_code error;
  const std::filesystem::path absolute = std::filesystem::weakly_canonical(path, error);
  if (error) return std::nullopt;
  std::string text = core::to_utf8(absolute);
  if (text.empty() || text.find_first_of("\t\n\r") != std::string::npos) return std::nullopt;
  return text;
}

std::expected<std::string, Refusal> read_text(const std::filesystem::path& store, ReadFor why) {
  const int attempts = why == ReadFor::Rewrite ? 10 : 3;
  for (int attempt = 1;; ++attempt) {
    auto text = core::read_text_file_if_present(store);
    if (text) return std::move(*text).value_or(std::string());
    if (attempt == attempts) return std::unexpected(std::move(text.error()));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

std::expected<WriteTurn, Refusal> write_turn(const std::filesystem::path& store, std::mutex& writers) {
  std::unique_lock in_process(writers);
  std::filesystem::path lock_file = store;
  lock_file += ".lock";
  auto lock = onnx::KeyLock::acquire(lock_file, {}, onnx::LockWait::Block, std::chrono::seconds(2));
  if (!lock && lock.error().code == RefusalCode::CacheBusy) return std::unexpected(std::move(lock.error()));
  WriteTurn turn{.in_process = std::move(in_process), .between_players = std::nullopt};
  if (lock) turn.between_players.emplace(std::move(*lock));
  return turn;
}

}  // namespace kirari::app::play::tsv
