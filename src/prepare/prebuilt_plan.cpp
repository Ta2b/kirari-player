#include "prepare/prebuilt_plan.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "prepare/sha256.h"
#include "prepare/utf8.h"

namespace kirari::prepare {
namespace fs = std::filesystem;
namespace {

constexpr std::string_view kPrefix = "kirari-prebuilt-v1-";
constexpr std::string_view kSuffix = ".engine";

struct BundleFile {
  struct Close {
    void operator()(std::FILE* file) const { std::fclose(file); }
  };
  std::unique_ptr<std::FILE, Close> stream;
  std::uint64_t bytes = 0;
};

bool leaf_name(std::string_view name) {
  return !name.empty() && name != "." && name != ".." && std::ranges::all_of(name, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '.';
  });
}

std::expected<BundleFile, Refusal> open_bundle_file(const fs::path& bundle, std::string_view name) {
  if (!leaf_name(name)) return refuse(RefusalCode::FieldOutOfRange, "nom de fichier de paquet invalide");
  const fs::path path = bundle / path_from_utf8(name);
  const auto unavailable = [&] {
    return refuse(RefusalCode::FileUnreadable,
                  "fichier de paquet absent, lié ou illisible : " + utf8_path(path));
  };
#ifdef _WIN32
  struct Handle {
    HANDLE value = INVALID_HANDLE_VALUE;
    ~Handle() {
      if (value != INVALID_HANDLE_VALUE) CloseHandle(value);
    }
  };
  // Sans partage en écriture ou suppression : le dossier ne peut être remplacé pendant l'ouverture du
  // fichier. OPEN_REPARSE_POINT refuse aussi les jonctions du paquet, pas seulement les symlinks.
  Handle dir{CreateFileW(bundle.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr)};
  BY_HANDLE_FILE_INFORMATION info{};
  if (dir.value == INVALID_HANDLE_VALUE || !GetFileInformationByHandle(dir.value, &info) ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0)
    return unavailable();
  Handle file{CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_FLAG_OPEN_REPARSE_POINT, nullptr)};
  if (file.value == INVALID_HANDLE_VALUE || !GetFileInformationByHandle(file.value, &info) ||
      GetFileType(file.value) != FILE_TYPE_DISK ||
      (info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) != 0)
    return unavailable();
  const std::uint64_t bytes = (static_cast<std::uint64_t>(info.nFileSizeHigh) << 32U) | info.nFileSizeLow;
  const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(file.value), _O_RDONLY | _O_BINARY);
  if (fd < 0) return unavailable();
  file.value = INVALID_HANDLE_VALUE;  // le descripteur CRT possède désormais le handle
  std::FILE* stream = _fdopen(fd, "rb");
  if (stream == nullptr) _close(fd);
#else
  // openat lie le fichier au dossier réellement ouvert, même si le paquet est remplacé entre les deux.
  const int dir = open(bundle.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (dir < 0) return unavailable();
  const int fd = openat(dir, std::string(name).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  close(dir);
  if (fd < 0) return unavailable();
  struct stat info{};
  if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0) {
    close(fd);
    return unavailable();
  }
  const auto bytes = static_cast<std::uint64_t>(info.st_size);
  std::FILE* stream = fdopen(fd, "rb");
  if (stream == nullptr) close(fd);
#endif
  if (stream == nullptr) return unavailable();
  BundleFile file_result;
  file_result.stream.reset(stream);
  file_result.bytes = bytes;
  return file_result;
}

bool ended(std::FILE* stream) {
  return std::fgetc(stream) == EOF && std::ferror(stream) == 0;
}

}  // namespace

std::string_view prebuilt_platform() {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
  return "windows-x64";
#elif defined(__linux__) && defined(__x86_64__)
  return "linux-x64";
#elif defined(__linux__) && defined(__aarch64__)
  return "linux-arm64";
#else
  return {};
#endif
}

std::expected<std::string, Refusal> prebuilt_engine_name(const EngineIdentity& identity,
                                                         const CudaDevice& device, std::string_view platform,
                                                         std::string_view trtexec_sha256, int runtime_build) {
  if (!is_sha256_hex(identity.content) || !is_sha256_hex(trtexec_sha256) || identity.runtime.empty() ||
      identity.source_scheme.empty() || device.name.empty() || device.sm_major <= 0 || device.sm_minor < 0 ||
      platform.empty() || runtime_build <= 0)
    return refuse(RefusalCode::FieldMissing, "identité de classe du plan incomplète");
  Sha256 key;
  key.text("kirari-prebuilt-plan-v1");
  key.text(identity.source_scheme);
  key.text(identity.content);
  key.text(identity.settings);
  key.text(identity.runtime);
  key.integer(static_cast<std::uint64_t>(runtime_build));
  key.text(identity.build_environment);
  key.text(trtexec_sha256);
  key.text(platform);
  key.text(device.name);
  key.integer(static_cast<std::uint64_t>(device.sm_major));
  key.integer(static_cast<std::uint64_t>(device.sm_minor));
  return std::string(kPrefix) + key.hex() + std::string(kSuffix);
}

bool is_prebuilt_engine_name(std::string_view name) {
  return name.starts_with(kPrefix) && name.ends_with(kSuffix) &&
         name.size() == kPrefix.size() + 64 + kSuffix.size() &&
         is_sha256_hex(name.substr(kPrefix.size(), 64));
}

std::expected<std::string, Refusal> read_bundle_text(const fs::path& bundle, std::string_view name,
                                                     std::size_t max_bytes) {
  auto file = open_bundle_file(bundle, name);
  if (!file) return std::unexpected(file.error());
  if (file->bytes == 0 || file->bytes > max_bytes)
    return refuse(RefusalCode::FieldOutOfRange, "taille du fichier de paquet invalide");
  std::string text(static_cast<std::size_t>(file->bytes), '\0');
  if (std::fread(text.data(), 1, text.size(), file->stream.get()) != text.size() ||
      !ended(file->stream.get()))
    return refuse(RefusalCode::FileUnreadable, "fichier de paquet modifié durant la lecture");
  return text;
}

std::expected<void, Refusal> copy_prebuilt_plan(const gpu::PrebuiltPlan& plan, const fs::path& staged,
                                                const std::stop_token& stop) {
  if (!is_prebuilt_engine_name(plan.name) || plan.path.filename() != path_from_utf8(plan.name) ||
      !is_sha256_hex(plan.sha256) || plan.size == 0 || plan.size > gpu::kMaxPrebuiltPlanBytes)
    return refuse(RefusalCode::FieldOutOfRange, "entrée de plan préconstruit invalide");
  auto file = open_bundle_file(plan.path.parent_path(), plan.name);
  if (!file) return std::unexpected(file.error());
  if (file->bytes != plan.size)
    return refuse(RefusalCode::HashMismatch, "taille du plan préconstruit fausse");
  std::ofstream out(staged, std::ios::binary | std::ios::trunc);
  if (!out) return refuse(RefusalCode::CacheIo, "staging du plan préconstruit illisible");
  std::vector<char> buffer(1 << 20);
  std::uint64_t remaining = plan.size;
  while (remaining != 0) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "copie du plan annulée");
    const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(remaining, buffer.size()));
    if (std::fread(buffer.data(), 1, count, file->stream.get()) != count)
      return refuse(RefusalCode::HashMismatch, "lecture du plan préconstruit tronquée");
    out.write(buffer.data(), static_cast<std::streamsize>(count));
    if (!out) return refuse(RefusalCode::CacheIo, "écriture du plan préconstruit interrompue");
    remaining -= count;
  }
  if (!ended(file->stream.get())) return refuse(RefusalCode::HashMismatch, "taille du plan modifiée");
  out.close();
  if (!out) return refuse(RefusalCode::CacheIo, "fermeture du plan préconstruit refusée");
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "copie du plan annulée");
  std::error_code error;
  if (fs::file_size(staged, error) != plan.size || error)
    return refuse(RefusalCode::HashMismatch, "taille du plan copié fausse");
  auto digest = sha256_file(staged);
  if (!digest) return std::unexpected(digest.error());
  if (*digest != plan.sha256) return refuse(RefusalCode::HashMismatch, "SHA-256 du plan préconstruit faux");
  return {};
}

}  // namespace kirari::prepare
