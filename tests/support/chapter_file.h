// Matroska chapters read from a file on disk, for the tests and the fuzzer: the player reads them through the
// demuxer's AVIOContext (media/demuxer.cpp), which its interruption reaches.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>

#include "media/mkv_chapters.h"

namespace kirari::test {

// A file read through std::ifstream, with no possible interruption.
class ChapterFile final : public media::ByteSource {
 public:
  explicit ChapterFile(const std::filesystem::path& path) : in_(path, std::ios::binary) {
    in_.seekg(0, std::ios::end);
    size_ = in_ ? static_cast<std::uint64_t>(in_.tellg()) : 0;
  }
  std::uint64_t size() override { return size_; }
  bool read(std::uint64_t offset, std::span<std::uint8_t> out) override {
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(offset));
    return static_cast<bool>(
        in_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size())));
  }

 private:
  std::ifstream in_;
  std::uint64_t size_ = 0;
};

// The file's layout; a file that is not Matroska, unreadable or without chapters: a simple layout.
inline media::ChapterLayout read_chapter_file(const std::filesystem::path& path) {
  ChapterFile source(path);
  return media::read_chapter_layout(source);
}

}  // namespace kirari::test
