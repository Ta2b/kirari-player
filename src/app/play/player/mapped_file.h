// A file mapped into memory, read-only and copy-on-write: a CJK font of 20 to 60 MB is not read whole at each
// launch, FreeType only touches the pages of the requested glyphs.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>

namespace kirari::app::play {

class MappedFile {
 public:
  // Nothing if the file does not open, is empty or exceeds max_bytes.
  static std::shared_ptr<MappedFile> open(const std::filesystem::path& path, std::size_t max_bytes);
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile();

  unsigned char* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  MappedFile() = default;
  unsigned char* data_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace kirari::app::play
