// Resume memory (resume.tsv): any file in place of its own, where "@" becomes the path of a real video (the
// fuzzer thus finds lines that name it). Reading and rewriting do not crash; a remembered position reads
// back, whatever the file contained.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

#include "app/play/session/resume.h"
#include "fuzz_check.h"
#include "fuzz_targets.h"

namespace {

struct Place {
  std::filesystem::path dir;
  std::filesystem::path store;
  std::filesystem::path video;
};

const Place& place() {
  static const Place p = [] {
    Place made;
    made.dir = std::filesystem::temp_directory_path() / ("kirari-fuzz-resume-" + std::to_string(getpid()));
    std::filesystem::create_directories(made.dir);
    // The folder does not stay: a long campaign left one per process.
    std::atexit(+[] {
      std::error_code ignored;
      std::filesystem::remove_all(
          std::filesystem::temp_directory_path() / ("kirari-fuzz-resume-" + std::to_string(getpid())),
          ignored);
    });
    made.store = made.dir / "resume.tsv";
    made.video = made.dir / "vidéo.mkv";
    std::ofstream(made.video, std::ios::binary) << "1234567";
    return made;
  }();
  return p;
}

}  // namespace

int kirari::fuzz::resume(const std::uint8_t* data, std::size_t size) {
  namespace play = kirari::app::play;
  const Place& p = place();
  const std::string video = std::filesystem::weakly_canonical(p.video).string();
  std::string text;
  for (const char c : std::string_view(reinterpret_cast<const char*>(data), size)) {
    if (c == '@') {
      text += video;
    } else {
      text += c;
    }
  }
  std::ofstream(p.store, std::ios::binary | std::ios::trunc) << text;
  static_cast<void>(play::resume_position(p.store, p.video));
  constexpr std::int64_t kPosition = play::kResumeMinUs + 1'000'000;
  const auto identity = play::video_identity(p.video);
  kirari::fuzz::require(identity.has_value(), "the video is there");
  kirari::fuzz::require(play::remember_position(p.store, *identity, kPosition, 0).has_value(),
                        "the position is written");
  kirari::fuzz::require(play::resume_position(p.store, p.video) == kPosition,
                        "the kept position is read back");
  return 0;
}
