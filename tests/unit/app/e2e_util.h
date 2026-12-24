// What the end-to-end cases share: reading the real player's capture (--snapshot) and statistics (--stats),
// and launching it.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include "../../support/scratch_dir.h"
#include "core/process.h"

namespace kirari::e2e {

namespace fs = std::filesystem;

struct Picture {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> rgb;
};

// A binary PPM (P6, 8 bits) as --snapshot writes it.
inline Picture read_ppm(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::string magic;
  int max = 0;
  Picture picture;
  in >> magic >> picture.width >> picture.height >> max;
  in.get();
  if (magic != "P6" || max != 255 || picture.width <= 0 || picture.height <= 0) return {};
  picture.rgb.resize(static_cast<std::size_t>(picture.width) * static_cast<std::size_t>(picture.height) * 3);
  in.read(reinterpret_cast<char*>(picture.rgb.data()),  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
          static_cast<std::streamsize>(picture.rgb.size()));
  return in ? picture : Picture{};
}

// The average luma (BT.709, full range) of a band in the middle of the width, between 30% and 45% of the
// height. The playback bar, shown during the first seconds, darkens the top of the window over 96 px and the
// bottom over about 185 px: in a 360-line window this band is the only one nothing covers. The centre of a
// 180-line window was under both gradients (image judged 38% darker than the source, and the test's range
// baked in that gap).
inline double clear_band_luma(const Picture& p) {
  double sum = 0;
  int count = 0;
  for (int y = p.height * 30 / 100; y < p.height * 45 / 100; ++y) {
    for (int x = p.width * 3 / 8; x < p.width * 5 / 8; ++x) {
      const std::size_t at =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x)) * 3;
      sum += 0.2126 * p.rgb[at] + 0.7152 * p.rgb[at + 1] + 0.0722 * p.rgb[at + 2];
      ++count;
    }
  }
  return count > 0 ? sum / count : 0;
}

// The "fresh" and "dropped" columns of --stats: new frames presented, and the total of skipped frames
// (cumulative from one line to the next).
struct Presented {
  int fresh = 0;
  std::int64_t dropped = 0;
  std::vector<std::int64_t> pts_us;  // of the new frames, in the order of their presentation
  std::vector<std::int64_t> lag_us;  // theirs behind the playback clock, which the sound leads
  std::vector<std::int64_t> gap_us;  // from one presentation to the next, the pace of the machine
};

inline Presented read_stats(const fs::path& path) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);
  std::vector<std::string> names;
  {
    std::istringstream header(line);
    for (std::string name; std::getline(header, name, '\t');) names.push_back(name);
  }
  Presented out;
  std::int64_t before = 0;
  while (std::getline(in, line)) {
    std::istringstream row(line);
    std::size_t column = 0;
    bool fresh = false;
    std::int64_t pts = 0;
    std::int64_t lag = 0;
    std::int64_t host = 0;
    for (std::string cell; std::getline(row, cell, '\t'); ++column) {
      if (column >= names.size()) break;
      if (cell.empty()) continue;
      if (names[column] == "fresh") fresh = cell == "1";
      if (names[column] == "pts_us") pts = std::stoll(cell);
      if (names[column] == "lag_us") lag = std::stoll(cell);
      if (names[column] == "host_us") host = std::stoll(cell);
      if (names[column] == "dropped") out.dropped = std::max<std::int64_t>(out.dropped, std::stoll(cell));
    }
    if (!fresh) continue;
    if (++out.fresh > 1) out.gap_us.push_back(host - before);
    before = host;
    out.pts_us.push_back(pts);
    out.lag_us.push_back(lag);
  }
  return out;
}

struct Run {
  std::int64_t code = -1;
  std::string output;  // the player's output, log included
};

// The real player, these arguments as they are; its output (log included) kept for INFO.
inline Run run_player(std::vector<std::string> args) {
  Run run;
  const auto exit = kirari::core::run_process(
      {.program = fs::path(KIRARI_PLAYER_EXE), .args = std::move(args), .timeout = std::chrono::seconds(120)},
      [&run](std::string_view line) {
        run.output += line;
        run.output += '\n';
      },
      std::stop_token{});
  if (exit && exit->kind == kirari::core::ExitKind::Exited) run.code = exit->code;
  return run;
}

inline fs::path fresh_dir(const std::string& name) {
  const fs::path dir = kirari::test::scratch_root() / name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

// The clip alone in the case's folder: write_clip puts all clips together, and a case without --seconds
// chained the others as next episodes.
inline fs::path alone(const fs::path& clip, const fs::path& dir) {
  const fs::path copy = dir / clip.filename();
  fs::copy_file(clip, copy, fs::copy_options::overwrite_existing);
  return copy;
}

}  // namespace kirari::e2e
