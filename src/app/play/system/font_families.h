// The fonts installed on this computer, by family name: the list the menu offers for the subtitles and the
// interface, and the file of one of them for ImGui. fontconfig on Linux, GDI on Windows: the names are the
// ones libass matches there (its fontconfig and DirectWrite providers), so that a family chosen here is found
// there.
#pragma once

#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

// The families able to write Latin letters, sorted without regard to case, each once. Slow when the system's
// cache is cold (hundreds of files): FontFamilies calls it on a thread.
std::vector<std::string> installed_families();

// A font file in memory, as ImGui takes it: its bytes, its number in a collection (.ttc) and what holds them.
struct FamilyFile {
  std::span<unsigned char> bytes;
  int index = 0;
  std::shared_ptr<const void> owner;
};
// The regular face of a family; nothing when the system does not have it (it would propose another one) or
// when its file does not read.
std::optional<FamilyFile> family_file(const std::string& family);

// The list, read once on a thread from the first request: the menu never waits for it.
class FontFamilies {
 public:
  // Starts the reading if it was not. The list once read, null before.
  const std::vector<std::string>* request();
  // A reading in progress.
  bool pending() const { return future_ && !read_; }

 private:
  std::shared_ptr<std::future<std::expected<std::vector<std::string>, Refusal>>> future_;
  std::vector<std::string> families_;
  bool read_ = false;
};

}  // namespace kirari::app::play
