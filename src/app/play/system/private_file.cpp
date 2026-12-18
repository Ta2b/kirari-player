// A file readable by the user alone (private_file.h).
#include "app/play/system/private_file.h"

#include <format>
#include <fstream>
#include <random>
#include <system_error>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "core/file_sync.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

namespace fs = std::filesystem;

fs::path private_scratch_name(const fs::path& dir, std::string_view prefix, std::string_view suffix) {
  std::random_device seed;
  return dir / std::format("{}{:08x}{:08x}{}", prefix, seed(), seed(), suffix);
}

std::expected<void, Refusal> write_private_file(const fs::path& path, std::string_view text) {
  std::error_code error;
  fs::create_directories(path.parent_path(), error);
  const fs::path scratch =
      private_scratch_name(path.parent_path(), std::format(".{}.", core::to_utf8(path.filename())), ".tmp");
  const auto failed = [&](std::string_view what) {
    std::error_code ignored;
    fs::remove(scratch, ignored);
    return refuse(RefusalCode::FileUnwritable, std::format("{} : {}", core::to_utf8(path.filename()), what));
  };
  {
#if defined(_WIN32)
    std::ofstream create(scratch, std::ios::binary | std::ios::trunc);
    if (!create) return failed("création impossible");
#else
    // Created at once as 0600, and new: a file opened by someone else while it was readable by everyone,
    // before the permissions were set, would then read the text written through the same descriptor.
    const int fd = ::open(scratch.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (fd < 0) return failed("création impossible");
    ::close(fd);
#endif
  }
  fs::permissions(scratch, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace, error);
  if (error) return failed("droits non posés");
  {
    std::ofstream out(scratch, std::ios::binary | std::ios::trunc);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.close();
    if (!out) return failed("écriture impossible");
  }
  if (core::sync_file(scratch)) return failed("écriture impossible");
  if (core::rename_retrying(scratch, path)) return failed("renommage impossible");
  core::sync_directory(path.parent_path());
  return {};
}

}  // namespace kirari::app::play
