// The cache of analyzed shots (.shots), a binary file of the player's folder: the input as what follows the
// header, then a valid file it damages. A cache read holds together, since its shots go to the grade, to the
// interpolation and to the flash limiter without another check, and it is written back and read the same.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "fuzz_check.h"
#include "fuzz_damage.h"
#include "fuzz_folder.h"
#include "fuzz_targets.h"
#include "media/shot_cache.h"

namespace media = kirari::media;

namespace {

const std::string kKey = "0123456789abcdef";

const std::filesystem::path& folder() {
  static const kirari::fuzz::Folder made("shots");
  return made.path();
}

std::vector<std::byte> bytes_of(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<std::byte> bytes;
  std::transform(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>(),
                 std::back_inserter(bytes), [](char c) { return static_cast<std::byte>(c); });
  return bytes;
}

bool save(const media::CachedShots& cached) {
  return media::save_shot_cache(folder(), kKey, cached.shots, cached.complete, media::kShotCacheKeep,
                                cached.flashes, 0, cached.dims);
}

// A file as the analysis writes it: a fade, impacts, a flash sequence and its dimmed images.
const std::vector<std::byte>& valid_file() {
  static const std::vector<std::byte> bytes = [] {
    media::CachedShots cached;
    cached.shots = {
        {.start_us = 0, .end_us = 2'000'000, .cut_before = false},
        {.start_us = 2'000'000,
         .end_us = 6'000'000,
         .fade = true,
         .ramp_from_us = 3'000'000,
         .ramp_to_us = 5'000'000,
         .cut_inside = true,
         .impacts = {{.from_us = 2'500'000, .until_us = 2'600'000}},
         .rhythm = {.pairs = 95, .held = 47, .strong = 3, .changed = 0.2F, .grain = 1.0F, .still = 0.6F}}};
    cached.flashes = {{.from_us = 2'400'000, .until_us = 2'900'000}};
    cached.dims = {{.pts_us = 2'400'000, .gain = 0.5F}, {.pts_us = 2'441'708, .gain = 0.25F}};
    cached.complete = true;
    kirari::fuzz::require(save(cached), "a cache is written");
    return bytes_of(folder() / (kKey + ".shots"));
  }();
  return bytes;
}

void check(const std::vector<std::byte>& file) {
  kirari::fuzz::write_file(folder() / (kKey + ".shots"), file);
  const std::optional<media::CachedShots> cached = media::load_shot_cache(folder(), kKey);
  if (!cached) return;
  std::int64_t previous_end = 0;
  for (const media::Shot& shot : cached->shots) {
    kirari::fuzz::require(shot.start_us >= previous_end && shot.end_us > shot.start_us,
                          "the shots follow each other");
    kirari::fuzz::require(std::isfinite(shot.apl_mean_nits) && std::isfinite(shot.first.apl_nits),
                          "a light read is finite");
    kirari::fuzz::require(shot.rhythm.held <= shot.rhythm.pairs, "no more held pairs than pairs");
    previous_end = shot.end_us;
  }
  kirari::fuzz::require(std::ranges::is_sorted(cached->dims, {}, &media::FlashDim::pts_us),
                        "the dimmed images are in order");
  kirari::fuzz::require(save(*cached), "a cache read is written back");
  const std::optional<media::CachedShots> again = media::load_shot_cache(folder(), kKey);
  kirari::fuzz::require(again && again->shots.size() == cached->shots.size() && again->dims == cached->dims &&
                            again->complete == cached->complete,
                        "a cache written back reads the same");
}

}  // namespace

int kirari::fuzz::shots(const std::uint8_t* data, std::size_t size) {
  // Its magic, its analysis version and its variant: refused at once when they differ.
  constexpr std::size_t kHeader = 16;
  std::vector<std::byte> file(valid_file().begin(), valid_file().begin() + kHeader);
  std::transform(data, data + size, std::back_inserter(file),
                 [](std::uint8_t byte) { return static_cast<std::byte>(byte); });
  check(file);
  file = valid_file();
  damage(file, data, size);
  check(file);
  return 0;
}
