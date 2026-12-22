// Temporal stabilization (pifroggi's TemporalFix, docs/temporalfix.md): a network that reads seven working
// frames (three before, the frame, three after) and returns the frame without the shimmer from one frame to
// the next. It runs before SPAN and interpolation, at the working size: SPAN receives a stable frame and
// returns it stable, and the warp blends stable frames. RIFE estimates its motion on the stabilized frames at
// the working size; when it estimates on a smaller copy (motion at 720p), that copy is downscaled from the
// decoded frame, not stabilized. Its three strengths are
// three models (s1, s2, s3); the gpu stage holds three frames ahead (upscale_temporal.cpp).
#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace kirari::app::play {

enum class TemporalFix : std::uint8_t { Off, Light, Normal, Strong };

// The input name of the shipped models, and that of the window's feature inputs (onnx/onnx_cache.h).
inline constexpr std::string_view kTemporalFixInput = "input";
inline constexpr std::string_view kTemporalFixFeatures = "features";
inline constexpr int kTemporalFixCount = 4;

// The frames the network reads: kTemporalFixRadius before and after the frame.
inline constexpr int kTemporalFixRadius = 3;
inline constexpr int kTemporalFixFrames = 2 * kTemporalFixRadius + 1;

// The frames in flight that the gpu stage holds in addition (RingStage, extra_frames): the window of the
// farthest frame read ahead (look_ahead reads one that frames_ahead does not count).
constexpr std::size_t temporal_extra_frames(bool on) {
  return on ? static_cast<std::size_t>(kTemporalFixRadius) + 1 : 0;
}

struct TemporalFixLevel {
  std::string_view key;    // play.toml
  std::string_view label;  // menu, translated by i18n::tr
  std::string_view model;  // ONNX file from pifroggi/vs_temporalfix; empty: off
};

inline constexpr std::array<TemporalFixLevel, kTemporalFixCount> kTemporalFixLevels{{
    {"off", "Off", ""},
    {"light", "Light", "temporalfix_s1_v1.1_op18_fp16.onnx"},
    {"normal", "Normal", "temporalfix_s2_v1_op18_fp16.onnx"},
    {"strong", "Strong", "temporalfix_s3_v1_op18_fp16.onnx"},
}};

constexpr const TemporalFixLevel& level_of(TemporalFix fix) {
  return kTemporalFixLevels[static_cast<std::size_t>(fix)];
}
constexpr std::string_view name(TemporalFix fix) {
  return level_of(fix).key;
}
constexpr std::string_view label(TemporalFix fix) {
  return level_of(fix).label;
}

}  // namespace kirari::app::play
