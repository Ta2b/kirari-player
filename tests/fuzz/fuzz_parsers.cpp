// The file and stream readers fed from outside: an ONNX model (the repository's only protobuf reader), an SRT
// or WebVTT file and its encoding, a .cube LUT, the update manifest, update.toml, the command line, and the
// answers of the online services (AniList, AniSkip, AnimeThemes, read by json_scan.h). Each reads arbitrary
// bytes without crashing or reading outside the buffer; some also check a property (fuzz_check.h).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../support/onnx_blend.h"
#include "app/play/player/options.h"
#include "app/play/session/anilist.h"
#include "app/play/session/animethemes.h"
#include "app/play/session/aniskip.h"
#include "app/play/session/episode_name.h"
#include "app/play/system/json_scan.h"
#include "app/play/system/updater.h"
#include "core/update_manifest.h"
#include "fuzz_check.h"
#include "fuzz_targets.h"
#include "lower/import.h"
#include "onnx/drba_split.h"
#include "onnx/onnx_dims.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"
#include "onnx/rife_split.h"
#include "render/cube_lut.h"
#include "subs/srt.h"
#include "subs/text_encoding.h"

namespace {

// A copy at the exact size, plus its terminator: ASan sees a read beyond it, except under 16 bytes, where the
// string's inline buffer hides it.
std::string text_of(const std::uint8_t* data, std::size_t size) {
  return {reinterpret_cast<const char*>(data), size};
}

}  // namespace

int kirari::fuzz::onnx(const std::uint8_t* data, std::size_t size) {
  const std::vector<std::byte> bytes(reinterpret_cast<const std::byte*>(data),
                                     reinterpret_cast<const std::byte*>(data) + size);
  (void)kirari::lower::load_onnx(bytes);
  return 0;
}

namespace {

// The ONNX readers of onnx/ on a model: nothing must crash or read outside the buffer.
void read_with_prepare(std::span<const std::byte> model) {
  (void)kirari::onnx::scan_onnx(model);
  (void)kirari::onnx::onnx_external_locations(model);
  (void)kirari::onnx::read_onnx_graph(model);
  (void)kirari::onnx::analyze_rife(model);
  (void)kirari::onnx::analyze_drba(model);
  (void)kirari::onnx::with_drba_motion_outputs(model);
  const std::array<kirari::onnx::NamedDim, 2> dims{kirari::onnx::NamedDim{.name = "height", .value = 64},
                                                   kirari::onnx::NamedDim{.name = "width", .value = 64}};
  (void)kirari::onnx::with_fixed_dims(model, dims);
}

}  // namespace

// The received bytes, then a real small model (blend_model) that they damage: the first two bytes give where,
// the rest is mixed in by exclusive or; an odd first byte cuts the model there.
int kirari::fuzz::prepare_onnx(const std::uint8_t* data, std::size_t size) {
  const std::vector<std::byte> raw(reinterpret_cast<const std::byte*>(data),
                                   reinterpret_cast<const std::byte*>(data) + size);
  read_with_prepare(raw);
  std::vector<std::byte> model = kirari::onnx::testing::blend_model("kirari-fuzz", "1");
  if (size >= 2 && !model.empty()) {
    const std::size_t at = ((std::size_t{data[0]} << 8U) | data[1]) % model.size();
    for (std::size_t i = 2; i < size && i < 66; ++i)
      model[(at + i - 2) % model.size()] ^= static_cast<std::byte>(data[i]);
    if ((data[0] & 1U) != 0U) model.resize(at);
  }
  read_with_prepare(model);
  return 0;
}

int kirari::fuzz::srt(const std::uint8_t* data, std::size_t size) {
  // The first byte picks a file name index: the branches of the legacy encodings.
  constexpr std::array<std::string_view, 8> kHints = {
      "", "ja", "zh", "zh_TW", "ko", "ru", "chs&jpn.forced", "big5"};
  const std::string_view hint = size > 0 ? kHints[data[0] % kHints.size()] : std::string_view{};
  const std::string utf8 = kirari::subs::to_utf8(text_of(data, size), hint);
  const auto convert = [](const auto& cues) {
    if (!cues) return;
    for (const auto& cue : *cues) {
      (void)kirari::subs::srt_text_to_ass(cue.text);
      (void)kirari::subs::webvtt_text_to_ass(cue.text);
    }
  };
  std::vector<std::string> skipped;
  convert(kirari::subs::parse_srt(utf8, &skipped));
  convert(kirari::subs::parse_webvtt("WEBVTT\n" + utf8, &skipped));
  return 0;
}

int kirari::fuzz::episode_names(const std::uint8_t* data, std::size_t size) {
  // A file name from a torrent, then after a line break the folder that holds it.
  const std::string text = text_of(data, size);
  const std::size_t cut = std::min(text.find('\n'), text.size());
  const std::string_view stem = std::string_view(text).substr(0, cut);
  const std::string_view folder =
      cut < text.size() ? std::string_view(text).substr(cut + 1) : std::string_view{};
  if (const auto name = kirari::app::play::episode_name(stem, folder)) {
    kirari::fuzz::require(name->episode >= 0 && name->episode <= 9999, "an episode has at most four digits");
    kirari::fuzz::require(name->season >= 0, "a season is never negative");
    (void)kirari::app::play::series_search(*name);
  }
  if (const auto place = kirari::app::play::episode_place(stem, folder)) {
    kirari::fuzz::require(place->part >= 0 && place->part < 1000, "a part is in thousandths");
  }
  return 0;
}

int kirari::fuzz::cube(const std::uint8_t* data, std::size_t size) {
  if (auto lut = kirari::render::parse_cube(text_of(data, size))) {
    // A LUT read is rewritten and read back.
    kirari::fuzz::require(kirari::render::parse_cube(kirari::render::write_cube(*lut)).has_value(),
                          "a written LUT is read back");
  }
  return 0;
}

int kirari::fuzz::manifest(const std::uint8_t* data, std::size_t size) {
  if (const auto manifest = kirari::core::parse_update_manifest(text_of(data, size))) {
    // The version is displayed and names files: nothing but a SemVer line.
    kirari::fuzz::require(!manifest->version.empty() && std::ranges::all_of(manifest->version,
                                                                            [](char c) {
                                                                              return (c >= '0' && c <= '9') ||
                                                                                     (c >= 'a' && c <= 'z') ||
                                                                                     (c >= 'A' && c <= 'Z') ||
                                                                                     c == '.' || c == '-';
                                                                            }),
                          "a read version is a SemVer line");
  }
  return 0;
}

int kirari::fuzz::update_state(const std::uint8_t* data, std::size_t size) {
  // update.toml: a state read is rewritten and read back identically.
  if (const auto state = kirari::app::play::parse_update_state(text_of(data, size))) {
    const auto reread = kirari::app::play::parse_update_state(kirari::app::play::format_update_state(*state));
    kirari::fuzz::require(reread.has_value() && *reread == *state,
                          "a read update.toml is read back identically");
  }
  return 0;
}

int kirari::fuzz::options(const std::uint8_t* data, std::size_t size) {
  // One argument per line.
  const std::string text = text_of(data, size);
  std::vector<std::string_view> args;
  std::string_view rest = text;
  while (!rest.empty()) {
    const std::size_t end = rest.find('\n');
    args.push_back(rest.substr(0, end));
    rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
  }
  (void)kirari::app::play::parse_play_options(args);
  return 0;
}

// An answer of AniList, AniSkip or AnimeThemes, or KWin's JSON: a server or a proxy can send anything. The
// enclosing object of any position is a part of the answer, between braces, that contains that position.
int kirari::fuzz::online_answers(const std::uint8_t* data, std::size_t size) {
  const std::string answer = text_of(data, size);
  (void)kirari::app::play::anilist_series(answer);
  (void)kirari::app::play::anilist_candidates(answer);
  (void)kirari::app::play::aniskip_themes(answer, 1440.0);
  for (const auto& theme : kirari::app::play::animethemes_audio(answer))
    (void)kirari::app::play::covers_episode(theme.episodes, 3);
  for (const std::string_view key : {"idMal", "startTime", "link", "userPreferred"}) {
    (void)kirari::app::play::json_number(answer, key);
    (void)kirari::app::play::json_string(answer, key);
    (void)kirari::app::play::json_text(answer, key);
  }
  for (std::size_t at = 0; at < answer.size(); at += 1 + answer.size() / 16) {
    const std::string_view object = kirari::app::play::json_enclosing_object(answer, at);
    if (object.empty()) continue;
    const auto start = static_cast<std::size_t>(object.data() - answer.data());
    kirari::fuzz::require(start <= at && at < start + object.size() && start + object.size() <= answer.size(),
                          "the enclosing object contains the position, inside the answer");
    kirari::fuzz::require(object.front() == '{' && object.back() == '}',
                          "an enclosing object is between braces");
  }
  return 0;
}
