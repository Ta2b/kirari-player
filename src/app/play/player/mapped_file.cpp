// Mapping a file into memory, Windows and POSIX: the contract is in mapped_file.h.
#include "app/play/player/mapped_file.h"

#include <cstdint>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kirari::app::play {

// The size comes from the open file, not from the path: a font replaced or truncated between the two does not
// leave a size larger than the mapping.
std::shared_ptr<MappedFile> MappedFile::open(const std::filesystem::path& path, std::size_t max_bytes) {
  std::shared_ptr<MappedFile> mapped(new MappedFile());
#ifdef _WIN32
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return nullptr;
  LARGE_INTEGER bytes{};
  if (!GetFileSizeEx(file, &bytes) || bytes.QuadPart <= 0 ||
      static_cast<std::uint64_t>(bytes.QuadPart) > max_bytes) {
    CloseHandle(file);
    return nullptr;
  }
  const auto size = static_cast<std::size_t>(bytes.QuadPart);
  HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_WRITECOPY, 0, 0, nullptr);
  CloseHandle(file);
  if (mapping == nullptr) return nullptr;
  void* view = MapViewOfFile(mapping, FILE_MAP_COPY, 0, 0, size);
  CloseHandle(mapping);  // the view keeps the mapping
  if (view == nullptr) return nullptr;
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return nullptr;
  struct stat facts{};
  if (fstat(fd, &facts) != 0 || facts.st_size <= 0 || static_cast<std::uint64_t>(facts.st_size) > max_bytes) {
    ::close(fd);
    return nullptr;
  }
  const auto size = static_cast<std::size_t>(facts.st_size);
  void* view = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
  ::close(fd);  // the mapping keeps the file
  if (view == MAP_FAILED) return nullptr;
#endif
  mapped->data_ = static_cast<unsigned char*>(view);
  mapped->size_ = size;
  return mapped;
}

MappedFile::~MappedFile() {
  if (data_ == nullptr) return;
#ifdef _WIN32
  UnmapViewOfFile(data_);
#else
  munmap(data_, size_);
#endif
}

}  // namespace kirari::app::play
