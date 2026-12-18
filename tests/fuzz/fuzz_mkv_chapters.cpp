// Matroska chapters: any file in place of an MKV, read by read_chapter_layout. The in-house EBML reader reads
// every MKV opened; it does not crash, does not read beyond its file, and the parts it returns hold together
// (start before end, never negative).
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <unistd.h>

#include "fuzz_check.h"
#include "fuzz_targets.h"
#include "media/mkv_chapters.h"

namespace {

const std::filesystem::path& place() {
  static const std::filesystem::path path = [] {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("kirari-fuzz-mkv-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    // The folder does not stay: a long campaign left one per process.
    std::atexit(+[] {
      std::error_code ignored;
      std::filesystem::remove_all(
          std::filesystem::temp_directory_path() / ("kirari-fuzz-mkv-" + std::to_string(getpid())), ignored);
    });
    return dir / "entrée.mkv";
  }();
  return path;
}

}  // namespace

int kirari::fuzz::mkv_chapters(const std::uint8_t* data, std::size_t size) {
  const std::filesystem::path& path = place();
  std::ofstream(path, std::ios::binary | std::ios::trunc)
      .write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
  const kirari::media::ChapterLayout layout = kirari::media::read_chapter_layout(path);
  for (const kirari::media::ChapterPart& part : layout.parts) {
    kirari::fuzz::require(part.start_us >= 0, "le début d'une partie n'est pas négatif");
    kirari::fuzz::require(part.end_us >= part.start_us, "une partie finit après son début");
  }
  kirari::fuzz::require(layout.parts.empty() || layout.ordered,
                        "des parties n'existent que pour une édition ordonnée");
  return 0;
}
