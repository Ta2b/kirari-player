#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "core/frame.h"
#include "core/gpu_device.h"

namespace kirari::media {
class HwDeviceSource;
}

namespace kirari::bake::ingress {

inline constexpr int kFrames = 2;

struct Profile {
  int width;
  int height;
  bool p010;

  constexpr int pixels() const { return width * height; }
  constexpr int code_bytes() const { return p010 ? 2 : 1; }
  constexpr int chroma_offset() const { return pixels() * code_bytes(); }
  constexpr int bytes() const { return chroma_offset() * 3 / 2; }
  constexpr int center() const { return p010 ? 512 : 128; }
};
inline constexpr Profile kNv12{192, 144, false};
inline constexpr Profile kP010{1920, 1080, true};

struct Point {
  std::uintptr_t semaphore;
  std::uint64_t value;
};

struct Ingress {
  Point copied;
  Point inferred;
  std::int64_t pts_us;
  std::uint64_t decoded_value;
  std::uint64_t returned_value;
};

struct BufferRange {
  std::uintptr_t buffer;
  std::size_t offset;
  std::size_t bytes;
};

struct RgbIngress {
  Point ready;
  Point done;
  std::int64_t pts_us;
  std::uint64_t decoded_value;
  std::uint64_t returned_value;
  ColorInfo color;
};

class Native {
 public:
  explicit Native(const std::filesystem::path& clip);
  Native(const std::filesystem::path& clip, const GpuDevice& render, const media::HwDeviceSource& source,
         Profile profile = kNv12, std::size_t frame_count = kFrames);
  Native(const GpuDevice& render, const media::HwDeviceSource& source);
  ~Native();
  Native(const Native&) = delete;
  Native& operator=(const Native&) = delete;

  const GpuDevice& device() const;
  Ingress copy(int frame, std::uintptr_t buffer, std::size_t offset, std::size_t capacity);
  // RGB FP16 NCHW serré. Le VkBuffer cible doit survivre au signal ready et à ses consommateurs.
  // L’image AVFrame reste retenue jusqu'à la retraite de l'enregistrement.
  RgbIngress ingest_rgb(int slot, BufferRange target);
  RgbIngress ingest_rgb(int slot, std::size_t frame, BufferRange target);
  RgbIngress ingest_rgb(int slot, const DecodedFrame& frame, BufferRange target);
  // Appeler après que la jointure et les consommateurs du signal ready ont terminé.
  void recycle(int slot);
  bool drain();

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace kirari::bake::ingress
