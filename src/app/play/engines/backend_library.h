// A backend library loaded at run time (dlopen, LoadLibraryExW), its entry points checked
// (check_backend_abi), and the instances it creates.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "core/dynamic_library.h"
#include "core/types.h"
#include "gpu/backend.h"

namespace kirari::app::play {

class BackendLibrary {
 public:
  // The first present file of candidates. Refusals: none (LibraryUnavailable), missing symbol, different ABI
  // or fingerprint (AbiMismatch).
  static std::expected<std::shared_ptr<BackendLibrary>, Refusal> open(
      std::span<const std::filesystem::path> candidates);
  ~BackendLibrary();
  BackendLibrary(const BackendLibrary&) = delete;
  BackendLibrary& operator=(const BackendLibrary&) = delete;

  const std::filesystem::path& path() const { return path_; }
  // The candidates set aside before this one by choose, with their reason (one line each), empty otherwise.
  const std::string& passed_over() const { return passed_over_; }
  // The code of passed_over's first refusal (the preferred engine, tried first): the Engines page says
  // "update the driver" for SdkRejected.
  std::optional<RefusalCode> passed_over_code() const { return passed_over_code_; }
  // The file has changed since opening (engine reinstalled or updated): it must be reopened, once this one is
  // released, to load the new one.
  bool replaced_on_disk() const;
  // The file's size and date when it was opened: what was loaded, whatever the disk holds since.
  std::uintmax_t opened_size() const { return size_; }
  std::filesystem::file_time_type opened_time() const { return stamp_; }

  struct Destroy {
    gpu::BackendDestroyFn destroy = nullptr;
    std::shared_ptr<BackendLibrary> library;  // the library outlives its instances
    void operator()(gpu::Backend* backend) const;
  };
  using Instance = std::unique_ptr<gpu::Backend, Destroy>;

  // The first backend of candidates that accepts init's render device: CUDA on an NVIDIA card, Vulkan
  // elsewhere (AMD, Intel). Each candidate is opened then tried by an instance destroyed at once; a candidate
  // that is missing, has another ABI or refuses the device, a lost device included, gives its place to the
  // next one. Refusal: DeviceLost if a candidate lost the device and none opened, otherwise
  // LibraryUnavailable, with each candidate's reason.
  static std::expected<std::shared_ptr<BackendLibrary>, Refusal> choose(
      std::span<const std::filesystem::path> candidates, const gpu::BackendInit& init);

  // Keeps library open until the next choose: open of the same, unchanged file returns it instead of
  // reloading the backend (several seconds under Windows) between the version check and the choice.
  static void keep_open(std::shared_ptr<BackendLibrary> library);

  // One more instance, for a single thread. Refusal: the backend's.
  static std::expected<Instance, Refusal> create(const std::shared_ptr<BackendLibrary>& library,
                                                 const gpu::BackendInit& init);

 private:
  BackendLibrary() = default;
  std::optional<DynamicLibrary> handle_;
  std::filesystem::path path_;
  std::string passed_over_;
  std::optional<RefusalCode> passed_over_code_;
  std::filesystem::file_time_type stamp_{};
  std::uintmax_t size_ = 0;  // the file's size at opening, with stamp_
  gpu::BackendCreateFn create_ = nullptr;
  gpu::BackendDestroyFn destroy_ = nullptr;
};

}  // namespace kirari::app::play
