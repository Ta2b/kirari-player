// The backend libraries; the contract is in backend_library.h.
#include "app/play/engines/backend_library.h"

#include <cstdint>
#include <format>
#include <mutex>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// --- Libraries kept open ---

// Entry point name, or nullptr. F is a function pointer (gpu/backend.h).
template <class F>
F symbol(const DynamicLibrary& library, const char* name) {
  auto found = library.symbol<std::remove_pointer_t<F>>(name);
  return found ? *found : nullptr;
}

struct Kept {
  std::mutex mutex;
  std::vector<std::shared_ptr<BackendLibrary>> libraries;
};

Kept& kept() {
  static Kept instance;
  return instance;
}

// The kept libraries close here, outside the lock, except the one choose returns.
void release_kept() {
  std::vector<std::shared_ptr<BackendLibrary>> released;
  {
    Kept& k = kept();
    const std::scoped_lock lock(k.mutex);
    released.swap(k.libraries);
  }
}

}  // namespace

void BackendLibrary::keep_open(std::shared_ptr<BackendLibrary> library) {
  if (library == nullptr) return;
  Kept& k = kept();
  const std::scoped_lock lock(k.mutex);
  k.libraries.push_back(std::move(library));
}

// --- Opening and replacement on disk ---

std::expected<std::shared_ptr<BackendLibrary>, Refusal> BackendLibrary::open(
    std::span<const std::filesystem::path> candidates) {
  std::string tried;
  // A module without an entry point or with another ABI does not stop the search: the next candidate is
  // tried. Without any valid module, AbiMismatch prevails, so that reinstalling an outdated module stays on
  // offer.
  RefusalCode code = RefusalCode::LibraryUnavailable;
  for (const auto& path : candidates) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
      tried += std::format("\n  {}: missing", core::to_utf8(path));
      continue;
    }
    {
      Kept& k = kept();
      const std::scoped_lock lock(k.mutex);
      for (const auto& held : k.libraries)
        if (held->path_ == path && !held->replaced_on_disk()) return held;  // same path as open received
    }
    std::shared_ptr<BackendLibrary> library(new BackendLibrary());
    // The file's date and size before loading: a module replaced during open is seen as replaced, never as
    // the one in memory.
    const std::filesystem::file_time_type stamp = std::filesystem::last_write_time(path, error);
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    // dlopen under Linux and macOS, LoadLibraryExW under Windows (dependencies looked for next to it).
    auto opened = DynamicLibrary::open(std::filesystem::absolute(path, error));
    if (!opened) {
      tried += std::format("\n  {}", opened.error().detail);
      continue;
    }
    library->handle_.emplace(std::move(*opened));
    library->path_ = path;
    library->stamp_ = stamp;
    library->size_ = size;
    const DynamicLibrary& handle = *library->handle_;
    const auto abi = symbol<gpu::BackendAbiFn>(handle, "kirari_backend_abi");
    const auto layout = symbol<gpu::BackendLayoutFn>(handle, "kirari_backend_layout");
    library->create_ = symbol<gpu::BackendCreateFn>(handle, "kirari_backend_create");
    library->destroy_ = symbol<gpu::BackendDestroyFn>(handle, "kirari_backend_destroy");
    if (abi == nullptr || layout == nullptr || library->create_ == nullptr || library->destroy_ == nullptr) {
      tried += std::format("\n  {}: entry point missing", core::to_utf8(path));
      continue;
    }
    if (auto ok = gpu::check_backend_abi(abi(), layout()); !ok) {
      tried += std::format("\n  {}: {}", core::to_utf8(path), ok.error().detail);
      code = RefusalCode::AbiMismatch;
      continue;
    }
    return library;
  }
  if (candidates.size() == 1 && tried.size() > 3) {
    // A single candidate: its refusal as is, without the list's header.
    return refuse(code, tried.substr(3));
  }
  return refuse(code, std::format("no backend library:{}", tried));
}

BackendLibrary::~BackendLibrary() = default;

bool BackendLibrary::replaced_on_disk() const {
  // The date alone is not enough: tar restores the archive's, and two modules with the same date would pass
  // for the same one. The size is added; two modules with the same date and the same size remain possible,
  // but that takes two builds dated the same and of the same length to the byte.
  std::error_code error;
  const auto now = std::filesystem::last_write_time(path_, error);
  if (error) return false;
  const std::uintmax_t size = std::filesystem::file_size(path_, error);
  return now != stamp_ || (!error && size != size_);
}

void BackendLibrary::Destroy::operator()(gpu::Backend* backend) const {
  if (backend != nullptr) destroy(backend);
}

// --- Backend choice and instances ---

std::expected<std::shared_ptr<BackendLibrary>, Refusal> BackendLibrary::choose(
    std::span<const std::filesystem::path> candidates, const gpu::BackendInit& init) {
  std::string tried;
  // Like open, a module with another ABI prevails over absence when nothing succeeded, so that the screen
  // offers to reinstall the outdated module instead of saying it is missing.
  RefusalCode code = RefusalCode::LibraryUnavailable;
  std::optional<RefusalCode> first_code;
  std::optional<Refusal> lost;
  for (const auto& path : candidates) {
    auto library = open(std::span(&path, 1));
    if (!library) {
      tried += std::format("\n  {}", library.error().detail);
      if (library.error().code == RefusalCode::AbiMismatch) code = RefusalCode::AbiMismatch;
      if (!first_code) first_code = library.error().code;
      continue;
    }
    if (auto probe = create(*library, init); !probe) {
      if (probe.error().code == RefusalCode::Cancelled) {
        release_kept();
        return std::unexpected(std::move(probe.error()));
      }
      // A CUDA context refused at creation (a card in exclusive-process mode already taken, 999 on waking)
      // does not mean the device is lost: the next engine is tried, and its own creation says so if the
      // device is. Nothing opening, the loss is returned (the relaunch follows).
      if (probe.error().code == RefusalCode::DeviceLost && !lost) lost = probe.error();
      tried +=
          std::format("\n  {}: {} ({})", core::to_utf8(path), probe.error().detail, name(probe.error().code));
      if (!first_code) first_code = probe.error().code;
      continue;
    }
    (*library)->passed_over_ = std::move(tried);
    if (!(*library)->passed_over_.empty()) (*library)->passed_over_code_ = first_code;
    release_kept();
    return library;
  }
  release_kept();
  if (lost) return std::unexpected(std::move(*lost));
  return refuse(code, std::format("no backend for this device:{}", tried));
}

std::expected<BackendLibrary::Instance, Refusal> BackendLibrary::create(
    const std::shared_ptr<BackendLibrary>& library, const gpu::BackendInit& init) {
  if (!library || !library->handle_)
    return refuse(RefusalCode::LibraryUnavailable, "backend library missing");
  Refusal refusal{RefusalCode::LibraryUnavailable, "kirari_backend_create without a refusal"};
  gpu::BackendInit with_refusal = init;
  with_refusal.refusal = &refusal;
  gpu::Backend* backend = nullptr;
  backend = library->create_(gpu::kBackendAbi, &with_refusal);
  if (backend == nullptr) return std::unexpected(std::move(refusal));
  return Instance(backend, Destroy{.destroy = library->destroy_, .library = library});
}

}  // namespace kirari::app::play
