// The plumbing shared by the derivations (RIFE, DistilDRBA, TemporalFix, both GMFSS): the "piece", "sizes"
// and "digests" lines of their manifests, the manifest already written, and the pieces, kept only if they
// have the size and SHA-256 stored in the manifest. A truncated piece (disk, antivirus, partial copy of a
// data folder) is no longer kept "because it exists": it is rewritten, instead of making the engine build
// fail at every launch. Each derivation keeps its own fields; a fix here applies to all five. Internal to
// onnx/.
#pragma once

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/file_sync.h"
#include "core/sha256.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/types.h"
#include "core/utf8_path.h"
#include "onnx/key_lock.h"
#include "onnx/onnx_scan.h"

namespace kirari::onnx {

// The model's stem as it starts the names of its pieces: a character Windows refuses in a file name (":" is
// legal under Linux) becomes "_", so that the pieces pass is_piece_file_name when their manifest is read
// back. The fingerprint in each name keeps two models apart. The extension is cut on the text of the file
// name, not by path::stem(): under Windows that stops at the first ":", read as an NTFS stream name, so
// "rife:4.25.onnx" became "rife".
inline std::string piece_stem(const std::filesystem::path& model) {
  std::string stem = core::to_utf8(model.filename());
  if (const std::size_t dot = stem.rfind('.'); dot != std::string::npos && dot > 0 && stem != "..")
    stem.resize(dot);
  for (char& c : stem) {
    if (static_cast<unsigned char>(c) < 0x20 || std::string_view("<>:\"|?*\\").contains(c)) c = '_';
  }
  return stem;
}

// Does the file exist with exactly this size?
inline bool file_has_size(const std::filesystem::path& file, std::uintmax_t size) {
  std::error_code error;
  const auto actual = std::filesystem::file_size(file, error);
  return !error && size > 0 && actual == size;
}

// "123 456 789": the sizes of a manifest's "sizes" line; nullopt if a word is not an integer.
inline std::optional<std::vector<std::uint64_t>> parse_sizes(std::string_view rest) {
  std::vector<std::uint64_t> sizes;
  while (!rest.empty()) {
    std::uint64_t value = 0;
    const char* first = rest.data();
    const auto [stop, error] = std::from_chars(first, first + rest.size(), value);
    if (error != std::errc{}) return std::nullopt;
    sizes.push_back(value);
    rest.remove_prefix(static_cast<std::size_t>(stop - first));
    while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
  }
  return sizes;
}

// "<hex> <hex> …": the SHA-256 digests of a manifest's "digests" line; nullopt if a word is not one.
inline std::optional<std::vector<std::string>> parse_digests(std::string_view rest) {
  std::vector<std::string> digests;
  while (!rest.empty()) {
    const std::size_t end = std::min(rest.find(' '), rest.size());
    const std::string_view word = rest.substr(0, end);
    if (!core::is_sha256_hex(word)) return std::nullopt;
    digests.emplace_back(word);
    rest.remove_prefix(std::min(end + 1, rest.size()));
  }
  return digests;
}

// The bytes of a piece, read as text for the SHA-256.
inline std::string_view byte_text(const std::vector<std::byte>& bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

// Is the written piece the one whose size and fingerprint we have? The size is not enough: a corruption at
// constant size (bad sector, partial restore of a data folder) must not stay.
inline bool file_matches(const std::filesystem::path& file, std::uintmax_t size, const std::string& digest) {
  if (!file_has_size(file, size)) return false;
  const auto actual = core::sha256_file_known(file);
  return actual && *actual == digest;
}

// Are all the pieces of a manifest there with the size and SHA-256 it stored? A manifest without sizes or
// fingerprints (an older one) is not trusted: it is redone, and the correct pieces are kept.
template <class Manifest>
bool pieces_intact(const std::filesystem::path& dir, const Manifest& manifest) {
  if (manifest.sizes.empty() || manifest.sizes.size() != manifest.pieces.size()) return false;
  if (manifest.digests.size() != manifest.pieces.size()) return false;
  for (std::size_t i = 0; i < manifest.pieces.size(); ++i) {
    if (!file_matches(dir / core::path_from_utf8(manifest.pieces[i]), manifest.sizes[i], manifest.digests[i]))
      return false;
  }
  return true;
}

// The "digests …" line of a manifest, or nothing when there is none.
inline std::string format_digests(const std::vector<std::string>& digests) {
  if (digests.empty()) return {};
  std::string text = "digests";
  for (const std::string& digest : digests) text += ' ' + digest;
  return text + '\n';
}

// The "sizes …" line of a manifest, or nothing when there is none.
inline std::string format_sizes(const std::vector<std::uint64_t>& sizes) {
  if (sizes.empty()) return {};
  std::string text = "sizes";
  for (const std::uint64_t size : sizes) text += ' ' + std::to_string(size);
  return text + '\n';
}

// --- Lines shared by the manifests ---

// A "key rest" line of a manifest.
struct ManifestLine {
  std::string_view key;
  std::string_view rest;
};

// The next non-empty line of text, removed from text; nothing at the end.
inline std::optional<ManifestLine> next_manifest_line(std::string_view& text) {
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    const std::string_view line = text.substr(0, end);
    text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
    if (line.empty()) continue;
    const std::size_t space = line.find(' ');
    return ManifestLine{
        .key = line.substr(0, space),
        .rest = space == std::string_view::npos ? std::string_view() : line.substr(space + 1)};
  }
  return std::nullopt;
}

// The number at the head of rest, removed with the spaces that follow it; nothing if it does not parse.
inline std::optional<int> next_number(std::string_view& rest) {
  int value = 0;
  const char* first = rest.data();
  const auto [stop, error] = std::from_chars(first, first + rest.size(), value);
  if (error != std::errc{}) return std::nullopt;
  rest.remove_prefix(static_cast<std::size_t>(stop - first));
  while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
  return value;
}

// "height width", nothing else; nothing: read.
inline std::optional<std::string> read_size(std::string_view rest, int& height, int& width) {
  const std::size_t gap = rest.find(' ');
  const std::string_view hs = rest.substr(0, gap);
  const std::string_view ws = gap == std::string_view::npos ? std::string_view() : rest.substr(gap + 1);
  const auto h = std::from_chars(hs.data(), hs.data() + hs.size(), height);
  const auto w = std::from_chars(ws.data(), ws.data() + ws.size(), width);
  if (h.ec != std::errc{} || w.ec != std::errc{} || h.ptr != hs.data() + hs.size() ||
      w.ptr != ws.data() + ws.size())
    return "unreadable size";
  return std::nullopt;
}

// A "piece", "sizes" or "digests" line: true if it is read, false if the key is another one, the problem if
// it is refused. A piece is a bare file name: never a folder, ".", "..", ":" or a name that Windows reads
// differently (is_piece_file_name).
template <class Manifest>
std::expected<bool, std::string> read_piece_line(std::string_view key, std::string_view rest,
                                                 Manifest& manifest) {
  if (key == "piece") {
    if (!is_piece_file_name(rest)) return std::unexpected("piece \"" + std::string(rest) + "\"");
    manifest.pieces.emplace_back(rest);
  } else if (key == "sizes") {
    auto sizes = parse_sizes(rest);
    if (!sizes) return std::unexpected(std::string("unreadable sizes"));
    manifest.sizes = std::move(*sizes);
  } else if (key == "digests") {
    auto digests = parse_digests(rest);
    if (!digests) return std::unexpected(std::string("unreadable fingerprints"));
    manifest.digests = std::move(*digests);
  } else {
    return false;
  }
  return true;
}

// As many sizes and fingerprints as pieces, when there are any (an older manifest has none).
template <class Manifest>
std::optional<std::string> piece_count_problem(const Manifest& manifest) {
  if (!manifest.sizes.empty() && manifest.sizes.size() != manifest.pieces.size())
    return "as many sizes as pieces expected";
  if (!manifest.digests.empty() && manifest.digests.size() != manifest.pieces.size())
    return "as many fingerprints as pieces expected";
  return std::nullopt;
}

// A manifest read from path then parsed by parse; FileUnreadable refusal, named by what, if it cannot be
// read.
template <class Parse>
auto load_manifest(const std::filesystem::path& path, std::string_view what, Parse parse)
    -> decltype(parse(std::string_view())) {
  auto text = core::read_text_file(path);
  if (!text)
    return refuse(RefusalCode::FileUnreadable, std::format("{}: {} unreadable", what, core::to_utf8(path)));
  return parse(*text);
}

// --- Writing a derivation ---

// The text of a manifest already written; nothing if there is none, and the derivation redoes it.
inline std::optional<std::string> read_manifest(const std::filesystem::path& path) {
  std::ifstream known(path);
  if (!known) return std::nullopt;
  return std::string{std::istreambuf_iterator<char>(known), std::istreambuf_iterator<char>()};
}

// A piece under dir/file: rewritten unless it is already there with its size and fingerprint; its name, size
// and fingerprint go into the manifest. write_atomic creates the folder, and its refusal says why it is
// missing.
// A name the manifest reader would refuse (a Windows device name, a trailing dot, ":") is refused before
// writing, naming the file, instead of a manifest written and then refused at every opening.
inline std::expected<void, Refusal> portable_piece(std::string_view file) {
  if (is_piece_file_name(file)) return {};
  return refuse(RefusalCode::FieldOutOfRange,
                std::format("derived piece \"{}\": not a portable file name, rename the model", file));
}

template <class Manifest>
std::expected<void, Refusal> keep_piece(const std::filesystem::path& dir, std::string file,
                                        const std::vector<std::byte>& model, Manifest& manifest) {
  if (auto portable = portable_piece(file); !portable) return portable;
  const std::string digest = core::sha256_hex(byte_text(model));
  const std::filesystem::path path = dir / core::path_from_utf8(file);
  if (!file_matches(path, model.size(), digest)) {
    if (auto written = core::write_atomic(path, model); !written)
      return std::unexpected(std::move(written.error()));
  }
  manifest.pieces.push_back(std::move(file));
  manifest.sizes.push_back(model.size());
  manifest.digests.push_back(digest);
  return {};
}

// Held while a derivation checks, then writes, its pieces and manifest: two instances (or two openings) that
// derive in the same folder no longer rename over a piece the other one is reading, which Windows refuses.
// One lock file per folder; a derivation takes seconds, so the wait is bounded at five minutes (not
// measured) instead of kMaxLockWait, and its refusal (CacheBusy) is the stage's ordinary retry.
inline std::expected<KeyLock, Refusal> derivation_lock(const std::filesystem::path& dir) {
  std::error_code error;
  std::filesystem::create_directories(dir, error);
  if (error)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("derived models: {} ({})", core::to_utf8(dir), error.message()));
  return KeyLock::acquire(dir / ".derive.lock", {}, LockWait::Block, std::chrono::minutes(5));
}

// The manifest, written last: its presence says the pieces are there.
inline std::expected<void, Refusal> write_manifest(const std::filesystem::path& path, std::string_view text) {
  const auto* raw = reinterpret_cast<const std::byte*>(text.data());
  return core::write_atomic(path, std::span(raw, text.size()));
}

}  // namespace kirari::onnx
