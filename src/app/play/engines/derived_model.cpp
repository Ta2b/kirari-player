// The derived models and their purge; the contract is in derived_model.h.
#include "app/play/engines/derived_model.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <format>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "core/file_sync.h"
#include "core/sha256.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"
#include "onnx/model_source.h"

namespace kirari::app::play {
namespace {

// "1920x1088" at the head of text, followed by a dash: returns the size, or nothing.
std::string_view size_token(std::string_view text) {
  const auto digits = [&](std::size_t from) {
    std::size_t at = from;
    while (at < text.size() && std::isdigit(static_cast<unsigned char>(text[at])) != 0) ++at;
    return at;
  };
  const std::size_t cross = digits(0);
  if (cross == 0 || cross >= text.size() || text[cross] != 'x') return {};
  const std::size_t end = digits(cross + 1);
  if (end == cross + 1 || end >= text.size() || text[end] != '-') return {};
  return text.substr(0, end);
}

// The version a family of pieces ends with ("<model>-fusion3-": 3) and the start of its files' names whatever
// their version ("<model>-fusion"); 0 for a family without a version.
struct FamilyVersion {
  std::string_view start;
  int number = 0;
};

FamilyVersion family_version(std::string_view family) {
  constexpr std::string_view kMark = "-fusion";
  const std::size_t mark = family.rfind(kMark);
  if (mark == std::string_view::npos) return {};
  FamilyVersion version{.start = family.substr(0, mark + kMark.size())};
  const std::string_view rest = family.substr(version.start.size());
  const auto [end, error] = std::from_chars(rest.data(), rest.data() + rest.size(), version.number);
  if (error != std::errc{} || std::string_view(end, rest.data() + rest.size()) != "-") return {};
  return version;
}

// The file of an earlier version of the family: nothing reads it any more.
bool outdated(std::string_view name, const FamilyVersion& family) {
  if (family.number == 0 || !name.starts_with(family.start)) return false;
  name.remove_prefix(family.start.size());
  int number = 0;
  const auto [end, error] = std::from_chars(name.data(), name.data() + name.size(), number);
  if (error != std::errc{} || number >= family.number) return false;
  const std::string_view rest(end, name.data() + name.size());
  return rest.starts_with('-') && !size_token(rest.substr(1)).empty();
}

// The file that keeps the SHA-256 of a derivative's bytes, next to it.
constexpr std::string_view kDigestExtension = ".sha256";

std::filesystem::path digest_file(const std::filesystem::path& derived) {
  std::filesystem::path file = derived;
  file += kDigestExtension;
  return file;
}

// Does the derivative still have the bytes it was written with? Its presence is not enough: a folder copied
// halfway or a damaged disk leaves a file the engine refuses at each opening. One without a digest (an
// earlier version's) is not trusted.
bool intact(const std::filesystem::path& derived) {
  const auto kept = core::read_text_file(digest_file(derived));
  if (!kept) return false;
  const auto actual = core::sha256_file_known(derived);
  return actual && *actual == core::trim(*kept);
}

// A derivative of prefix ("<source>-<suffix>-"): "t<version>-<fingerprint>.onnx" after it, or
// "<fingerprint>.onnx" for a derivative from before the versions; or its digest. The derivative of a longer
// suffix ("window-half" behind "window") is not one.
bool derived_name(std::string_view name, std::string_view prefix) {
  constexpr std::string_view kExtension = ".onnx";
  constexpr std::size_t kSha = 16;
  if (name.ends_with(kDigestExtension)) name.remove_suffix(kDigestExtension.size());
  if (!name.starts_with(prefix) || !name.ends_with(kExtension)) return false;
  std::string_view rest = name.substr(prefix.size(), name.size() - prefix.size() - kExtension.size());
  const auto all = [](std::string_view text, auto&& wanted) {
    return !text.empty() &&
           std::ranges::all_of(text, [&](char c) { return wanted(static_cast<unsigned char>(c)); });
  };
  if (rest.starts_with('t')) {
    const std::size_t dash = rest.find('-');
    if (dash == std::string_view::npos ||
        !all(rest.substr(1, dash - 1), [](unsigned char c) { return std::isdigit(c) != 0; }))
      return false;
    rest.remove_prefix(dash + 1);
  }
  return rest.size() == kSha && all(rest, [](unsigned char c) { return std::isxdigit(c) != 0; });
}

struct SizedGroup {
  // The file clock's origin may be in the future (2174 with libstdc++): start from the minimum.
  std::filesystem::file_time_type served = std::filesystem::file_time_type::min();
  std::vector<std::filesystem::path> files;
};

}  // namespace

int purge_sized_derivatives(const std::filesystem::path& dir, std::string_view family,
                            const std::filesystem::path& used, int keep, std::string_view sha16) {
  const std::string stem = core::to_utf8(used.stem());
  if (sha16.empty()) {
    if (stem.size() < 16) return 0;
    sha16 = std::string_view(stem).substr(stem.size() - 16);
  }
  // A name ending that is not a fingerprint (RIFE's manifest ends with its output): nothing is removed,
  // otherwise each file that does not carry it would pass for that of a replaced source.
  if (sha16.size() != 16 ||
      !std::ranges::all_of(sha16, [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; }))
    return 0;
  std::error_code error;
  std::filesystem::last_write_time(used, std::filesystem::file_time_type::clock::now(), error);
  int removed = 0;
  const auto drop = [&](const std::filesystem::path& file) {
    std::error_code gone;
    if (std::filesystem::remove(file, gone)) ++removed;
  };
  const FamilyVersion version = family_version(family);
  std::map<std::string, SizedGroup, std::less<>> groups;
  std::filesystem::directory_iterator it(dir, error);
  for (; !error && it != std::filesystem::directory_iterator(); it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    if (outdated(name, version)) {
      drop(it->path());
      continue;
    }
    if (!name.starts_with(family)) continue;
    const std::string_view size = size_token(std::string_view(name).substr(family.size()));
    if (size.empty()) continue;
    if (name.find(sha16) == std::string::npos) {
      drop(it->path());
      continue;
    }
    SizedGroup& group = groups[std::string(size)];
    std::error_code unread;
    const auto written = std::filesystem::last_write_time(it->path(), unread);
    if (!unread) group.served = std::max(group.served, written);
    group.files.push_back(it->path());
  }
  std::vector<const SizedGroup*> order;
  order.reserve(groups.size());
  for (const auto& [size, group] : groups) order.push_back(&group);
  std::ranges::sort(order, [](const SizedGroup* a, const SizedGroup* b) { return a->served > b->served; });
  for (std::size_t i = static_cast<std::size_t>(std::max(keep, 1)); i < order.size(); ++i)
    for (const std::filesystem::path& file : order[i]->files) drop(file);
  return removed;
}

std::expected<std::filesystem::path, Refusal> derived_model(const std::filesystem::path& source,
                                                            std::string_view suffix,
                                                            const std::filesystem::path& dir,
                                                            const ModelTransform& transform) {
  auto sha = core::sha256_file_known(source);
  if (!sha) return std::unexpected(std::move(sha.error()));
  // The transformations' version enters the name: a fix of with_motion_outputs, with_drba_motion_outputs or
  // with_fixed_dims redoes the derivatives instead of taking over the old ones.
  const std::string prefix = std::format("{}-{}-", core::to_utf8(source.stem()), suffix);
  std::filesystem::path target =
      dir /
      core::path_from_utf8(std::format("{}t{}-{}.onnx", prefix, kDerivedModelVersion, sha->substr(0, 16)));
  if (intact(target)) return target;

  auto model = onnx::read_onnx_bytes(source);
  if (!model) return std::unexpected(std::move(model.error()));
  auto derived = transform(*model);
  if (!derived) return std::unexpected(std::move(derived.error()));

  const std::string digest =
      core::sha256_hex({reinterpret_cast<const char*>(derived->data()), derived->size()});
  // The file of an earlier version, without its digest: already these bytes, it serves even if the disk is
  // full or the folder read-only.
  if (const auto present = core::sha256_file_known(target); !present || *present != digest)
    if (auto written = core::write_atomic(target, *derived); !written)
      return std::unexpected(written.error());
  // Not written, the model serves all the same: it is only derived again at the next opening.
  std::ignore = core::write_text_atomically(digest_file(target), digest + '\n');
  // The earlier derivatives of the same model and the same suffix (another source, another version) no longer
  // serve.
  std::error_code error;
  std::filesystem::directory_iterator it(dir, error);
  for (; !error && it != std::filesystem::directory_iterator(); it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    if (it->path() != target && it->path() != digest_file(target) && derived_name(name, prefix)) {
      std::error_code gone;
      std::filesystem::remove(it->path(), gone);
    }
  }
  return target;
}

}  // namespace kirari::app::play
