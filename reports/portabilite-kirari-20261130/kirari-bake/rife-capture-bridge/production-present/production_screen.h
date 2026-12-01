#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "app/play/placebo_screen.h"

namespace kirari::bake {

class ProductionScreenProbe {
 public:
  struct ReadyPoint {
    std::uintptr_t semaphore = 0;
    std::uint64_t value = 0;
  };
  struct RgbBufferView {
    // Même VkDevice que render(), RVB FP16 en trois plans denses [3,H,W], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT.
    std::uintptr_t buffer;
    std::size_t offset;
    std::size_t bytes;
    ReadyPoint ready;  // la soumission productrice de cette valeur doit déjà être en file
  };
  struct Options {
    int video_width;
    int video_height;
    app::play::ScreenOptions screen;
    ColorInfo color;
    render::GradeChoice grade;
    std::uint32_t slot_count = 3;
    bool require_hdr = true;
  };
  struct Receipt {
    app::play::ScreenTiming timing;
    ReadyPoint input_done;  // le moteur peut réutiliser le VkBuffer quand cette valeur est atteinte
    SlotFree slot_free;
  };
  struct Cadence {
    std::uint64_t submitted = 0;
    std::uint64_t confirmed = 0;
    double submitted_fps = 0.0;
    double confirmed_fps = 0.0;
  };

  ProductionScreenProbe(const Options& options, const std::filesystem::path& ring_shader);
  ~ProductionScreenProbe();
  ProductionScreenProbe(const ProductionScreenProbe&) = delete;
  ProductionScreenProbe& operator=(const ProductionScreenProbe&) = delete;

  const GpuDevice& render() const;
  const GpuDevice& ncnn_render() const;
  std::uint64_t ncnn_submissions() const;
  const media::HwDeviceSource& decode_device() const;
  ReadyPoint join_decoded(ReadyPoint first, ReadyPoint second);
  std::uintptr_t completion() const;
  void wait(ReadyPoint point) const;
  bool pump_events() const;

  // Les champs slot, génération et ready_value sont choisis par la sonde.
  Receipt present(RgbBufferView source, RingFrame frame, const std::filesystem::path& snapshot = {},
                  std::int64_t target_us = 0);
  Cadence cadence() const;
  bool hdr_output() const;
  std::string output_description() const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

// Le préréglage HDR anime standard de la chaîne, sans données de plan ni LUT supplémentaires.
render::GradeChoice default_anime_grade();

}  // namespace kirari::bake
