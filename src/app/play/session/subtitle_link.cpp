// Subtitles given by a web address (subtitle_link.h).
#include "app/play/session/subtitle_link.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <format>
#include <fstream>
#include <ios>
#include <span>
#include <system_error>
#include <utility>

#include "app/play/system/updater.h"
#include "app/play/ui/visible_error.h"
#include "core/fnv1a.h"
#include "core/text.h"
#include "core/utf8.h"
#include "core/utf8_path.h"
#include "subs/subtitle_track.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kScheme = "https://";
constexpr std::string_view kNoName = "subtitles";
constexpr std::size_t kLongestName = 120;                   // in bytes, before the extension
constexpr std::size_t kHeadBytes = std::size_t{64} * 1024;  // what script_format reads of a file
constexpr int kDownloadSeconds = 30;
// Beyond any session that still shows them.
constexpr std::chrono::days kKeptFor{14};

// --- Address ---

constexpr std::string_view kHex = "0123456789ABCDEF";

std::optional<char> escaped_byte(std::string_view text) {
  if (text.size() < 3 || text[0] != '%') return std::nullopt;
  const std::size_t high = kHex.find(core::ascii_upper(text[1]));
  const std::size_t low = kHex.find(core::ascii_upper(text[2]));
  if (high == std::string_view::npos || low == std::string_view::npos) return std::nullopt;
  return static_cast<char>((high << 4U) | low);
}

// text cut to `most` bytes, never inside a character.
std::string_view cut(std::string_view text, std::size_t most) {
  std::size_t end = 0;
  while (end < text.size()) {
    const std::size_t next = end + core::utf8_sequence_length(text, end);
    if (next > most) break;
    end = next;
  }
  return text.substr(0, end);
}

// --- Files ---

std::string head_of(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  std::string head(kHeadBytes, '\0');
  in.read(head.data(), static_cast<std::streamsize>(head.size()));
  head.resize(static_cast<std::size_t>(std::max<std::streamsize>(in.gcount(), 0)));
  return head;
}

void forget_old(const fs::path& dir) {
  std::error_code error;
  const auto limit = fs::file_time_type::clock::now() - kKeptFor;
  for (fs::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    std::error_code ignored;
    const auto written = fs::last_write_time(it->path(), ignored);
    if (!ignored && written < limit) fs::remove_all(it->path(), ignored);
  }
}

Refusal link_refusal(std::string_view key, std::string detail) {
  return {.code = RefusalCode::SubtitleUnreadable,
          .detail = std::move(detail),
          .recoverable = true,
          .key = std::string(key)};
}

}  // namespace

// --- Address and name ---

std::optional<std::string> subtitle_link(std::string_view text) {
  text = core::trim(text);
  if (text.size() <= kScheme.size() || !core::iequal(text.substr(0, kScheme.size()), kScheme))
    return std::nullopt;
  std::string url(kScheme);
  for (const char c : text.substr(kScheme.size())) {
    const auto byte = static_cast<unsigned char>(c);
    if (byte < 0x20 || byte == 0x7F) return std::nullopt;  // several lines: not an address
    if (byte < 0x80 && c != ' ' && c != '"' && c != '\\') {
      url += c;
      continue;
    }
    url += '%';
    url += kHex[byte >> 4U];
    url += kHex[byte & 0x0FU];
  }
  return url;
}

std::string linked_file_name(std::string_view url) {
  if (url.starts_with(kScheme)) url.remove_prefix(kScheme.size());
  url = url.substr(0, url.find_first_of("?#"));
  const std::size_t slash = url.rfind('/');
  if (slash == std::string_view::npos) return std::string(kNoName);
  url.remove_prefix(slash + 1);
  std::string name;
  for (std::size_t i = 0; i < url.size(); ++i) {
    char c = url[i];
    if (const auto byte = escaped_byte(url.substr(i))) {
      c = *byte;
      i += 2;
    }
    const auto byte = static_cast<unsigned char>(c);
    const bool refused = byte < 0x20 || byte == 0x7F || std::string_view("<>:\"/\\|?*").contains(c);
    name += refused ? '_' : c;
  }
  if (!core::is_utf8(name)) return std::string(kNoName);
  const std::string_view kept = core::trim(name, " .");
  return std::string(kept.empty() ? kNoName : kept);
}

// --- Format ---

std::string_view script_format(std::string_view head) {
  // Without its zeros, UTF-16 reads like ASCII, which is all these marks need.
  std::string text;
  text.reserve(head.size());
  for (const char c : head)
    if (c != '\0') text += core::ascii_lower(c);
  std::string_view start = text;
  for (const std::string_view mark : {"\xEF\xBB\xBF", "\xFF\xFE", "\xFE\xFF"})
    if (start.starts_with(mark)) start.remove_prefix(mark.size());
  start = core::trim(start);
  if (start.starts_with("webvtt")) return ".vtt";
  if (start.starts_with('<')) return {};  // a page can quote subtitles
  if (start.contains("[script info]") || start.contains("[events]")) return ".ass";
  if (start.contains("-->")) return ".srt";
  return {};
}

// --- Download ---

std::expected<fs::path, Refusal> download_subtitles(std::string_view url, const fs::path& dir,
                                                    const LinkFetch& fetch, const std::stop_token& stop) {
  forget_old(dir);
  // The same address asked again replaces its file; two addresses never share one, whatever their names.
  const fs::path folder =
      dir / std::format("{:016x}", core::fnv1a(std::as_bytes(std::span(url.data(), url.size()))));
  std::error_code error;
  fs::create_directories(folder, error);
  if (error)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{}: {}", core::to_utf8(folder.filename()), error.message()));
  const fs::path part = folder / "download.part";  // an ASCII name, which curl reads back everywhere
  if (auto got = fetch(url, part, stop); !got) {
    fs::remove(part, error);
    if (got.error().code == RefusalCode::Cancelled || got.error().code == RefusalCode::FileUnwritable)
      return std::unexpected(std::move(got.error()));
    return std::unexpected(link_refusal(kLinkUnreachableKey, std::move(got.error().detail)));
  }
  const std::string_view format = script_format(head_of(part));
  if (format.empty()) {
    fs::remove(part, error);
    return std::unexpected(link_refusal(kLinkNotSubtitlesKey, "neither ASS, SRT nor WebVTT"));
  }
  const fs::path named = core::path_from_utf8(linked_file_name(url));
  const std::string stem = core::to_utf8(subs::external_script(named) ? named.stem() : named);
  fs::path file = folder / core::path_from_utf8(std::format("{}{}", cut(stem, kLongestName), format));
  fs::rename(part, file, error);
  if (error)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{}: {}", core::to_utf8(file.filename()), error.message()));
  return file;
}

std::expected<fs::path, Refusal> download_subtitles(std::string_view url, const fs::path& dir,
                                                    const std::stop_token& stop) {
  return download_subtitles(
      url, dir,
      [](std::string_view from, const fs::path& file, const std::stop_token& asked) {
        return fetch_https_up_to(from, file, kLinkedSubtitleBytes, kDownloadSeconds, asked);
      },
      stop);
}

}  // namespace kirari::app::play
