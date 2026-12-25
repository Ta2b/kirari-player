// The kernels on trial, on disk while a build tries them (Autotuner::duel). A driver that crashes on one, or
// a card that it hangs, takes the player with it, and the next opening would try the same kernel again, for
// ever. A kernel is written down before its first run of a build and struck out when the build ends: a line
// found at the next opening is a trial that never ended. After kMaxUnfinished of them in a row, the kernel is
// no longer tried on this card, until its driver or the version of the kernels (kLoweringVersion) changes;
// without the file, it is tried again.
#pragma once

#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/device/profile.h"

namespace kirari::gpu::vk::net {

// A single one can be a player stopped by hand or a power cut.
inline constexpr std::uint32_t kMaxUnfinished = 2;

class TrialGuard {
 public:
  // file: read here for barred(), and again before each change, since an export can write it too. Empty:
  // nothing is kept, everything may be tried.
  TrialGuard(std::filesystem::path file, const DeviceProfile& profile);

  // The variants no longer tried on this card, for the log.
  const std::vector<std::string>& barred() const { return barred_; }
  bool barred(std::string_view variant) const;

  // Before the first run of a variant in this build; without effect afterwards. False: it must not run, since
  // the file cannot be written and a crash would come back at each opening.
  bool enter(std::string_view variant);
  // The build ended, whatever it decided. Not after a loss of the device, which counts like a crash.
  void end();

 private:
  struct Line {
    std::string card;    // DeviceProfile::stable_key
    std::string driver;  // DeviceProfile::driver_build
    std::uint32_t lowering = 0;
    std::string variant;
    std::uint32_t unfinished = 0;
  };
  // Those of the other cards, and those of this one under its driver and these kernels: the others are out of
  // date.
  std::vector<Line> read() const;
  bool write(const std::vector<Line>& lines) const;
  bool here(const Line& line) const { return line.card == card_; }

  std::filesystem::path file_;
  std::string card_;
  std::string driver_;
  std::vector<std::string> barred_;
  std::set<std::string, std::less<>> entered_;  // by this build
};

}  // namespace kirari::gpu::vk::net
