// Preparing an engine in the background (built the first time, then read from the cache) on a backend
// instance of its own: main keeps the window alive and shows the progress meanwhile.
#pragma once

#include <atomic>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "app/play/engines/backend_library.h"
#include "core/types.h"
#include "gpu/backend.h"

namespace kirari::app::play {

struct EngineRequest {
  std::shared_ptr<BackendLibrary> library;
  gpu::BackendInit init;  // render, cache_dir and log; render lives longer than the build
  gpu::ModelSpec model;
  gpu::ShapeSet shapes;
  // The build instance shared by the engines of the same opening (one build at a time); null: an instance of
  // its own, created on the thread. The thread also creates it when it is empty, and leaves it in builder for
  // the next one.
  std::shared_ptr<BackendLibrary::Instance> builder;
  // Wakes the waiting loop (wait_engine) as soon as the result is set, instead of its 100 ms round.
  void (*wake)(void*) = nullptr;
  void* wake_context = nullptr;
};

// A build refused at write time (BuilderFailed, CacheIo, FileUnwritable, IoFailed) while the cache folder has
// less than kBuildSpaceBytes free becomes InsufficientSpace: "disk full" on screen instead of a file or build
// error.
inline constexpr std::uintmax_t kBuildSpaceBytes = 256ULL * 1024 * 1024;
std::expected<gpu::Artifact, Refusal> with_space_reason(std::expected<gpu::Artifact, Refusal> outcome,
                                                        const std::filesystem::path& cache_dir,
                                                        std::uintmax_t needed = kBuildSpaceBytes);

class EngineBuild {
 public:
  static std::expected<std::unique_ptr<EngineBuild>, Refusal> start(EngineRequest request);
  ~EngineBuild();  // asks to stop: the build is interrupted, refused (Cancelled)
  EngineBuild(const EngineBuild&) = delete;
  EngineBuild& operator=(const EngineBuild&) = delete;

  // The result, once the build is finished; nothing before.
  std::optional<std::expected<gpu::Artifact, Refusal>> result();
  // "37 %: kernels: 12 / 37", for the OSD.
  std::string progress() const;
  // The backend's last marker: fraction and step.
  struct Status {
    float fraction = 0.0F;
    std::string stage;
  };
  Status status() const;

 private:
  EngineBuild() = default;
  void run(const std::stop_token& stop, const EngineRequest& request);

  mutable std::mutex mutex_;
  std::atomic<bool> told_build_{false};  // the bench's "build" event, said once
  std::optional<std::expected<gpu::Artifact, Refusal>> result_;
  float fraction_ = 0.0F;
  std::string stage_ = "démarrage";
  std::jthread thread_;  // dernier membre
};

}  // namespace kirari::app::play
