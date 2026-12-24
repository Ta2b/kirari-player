// Engine preparation bar (build_progress.h): translated steps, expected duration scaled by pixels.
#include "app/play/ui/build_progress.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {

// --- Translated steps ---

std::string build_stage_text(std::string_view stage) {
  // The Vulkan builder's steps (gpu/vulkan/backend/net/build.cpp, tune/gate.cpp) are worded for the log: the
  // screen shows their meaning.
  if (stage == "import") return i18n::tr("Reading the model");
  if (stage.starts_with("pipelines: ")) return i18n::tr("Compiling the kernels");
  if (stage.starts_with("kernels: ")) return i18n::tr("Measuring kernels");
  if (stage == "lowered") return i18n::tr("Writing the kernels");
  if (stage.starts_with("gate: ")) return i18n::tr("Checking quality");
  // A step this screen does not know: nothing rather than the log's word, untranslated.
  return {};
}

// --- Expected duration ---

namespace {

constexpr double kPixelExponent = 0.8;
constexpr std::int64_t kReferencePixels = std::int64_t{1280} * 720;

// More pixels lengthen the build; fewer hardly shorten it (the fixed time dominates: SPAN 64 s at 540p
// against 60 s at 720p, RIFE 34 s at 960x576 against 23 s at 1280x768, measured on the 4070 Ti with the
// retired TensorRT builder; not measured again for Vulkan and CUDA).
double scaled(double seconds, std::int64_t from_pixels, std::int64_t to_pixels) {
  if (from_pixels <= 0 || to_pixels <= from_pixels) return seconds;
  return seconds *
         std::pow(static_cast<double>(to_pixels) / static_cast<double>(from_pixels), kPixelExponent);
}

}  // namespace

double expected_build_seconds(std::int64_t pixels, double first_s) {
  return scaled(first_s, kReferencePixels, pixels);
}

// --- Bar ---

BuildProgress::BuildProgress(double expected_seconds, std::int64_t started_us)
    : expected_s_(expected_seconds > 1.0 ? expected_seconds : 1.0), started_us_(started_us) {}

void BuildProgress::marker(float fraction, std::string_view stage) {
  // The steps that tell the real progress: the pipelines created, the kernel measurement and Vulkan's quality
  // gate (weighted by the cost of the measured layers).
  const bool vulkan =
      stage.starts_with("pipelines: ") || stage.starts_with("kernels: ") || stage.starts_with("gate: ");
  if (vulkan && fraction > 0.10F) stepped_ = true;
  // Without them, only the start and end markers serve as a floor.
  if (!stepped_ && fraction > 0.10F && fraction < 0.95F) return;
  marker_ = std::max(marker_, std::min(fraction, 0.99F));
}

double BuildProgress::elapsed_seconds(std::int64_t now_us) const {
  return static_cast<double>(std::max<std::int64_t>(now_us - started_us_, 0)) * 1e-6;
}

float BuildProgress::fraction(std::int64_t now_us) {
  if (finished_) return 1.0F;
  shown_ = std::max({shown_, marker_, stepped_ ? 0.0F : time_fraction(now_us)});
  return shown_;
}

float BuildProgress::time_fraction(std::int64_t now_us) const {
  const double p = elapsed_seconds(now_us) / expected_s_;
  // Linear up to 90 % of the expected duration, then slower and slower, without reaching 99 %.
  const double shaped = p < 0.9 ? p : 0.9 + 0.09 * (1.0 - std::exp(-(p - 0.9) * 4.0));
  return static_cast<float>(std::min(shaped, 0.99));
}

double BuildProgress::remaining_seconds(std::int64_t now_us) const {
  if (finished_) return 0.0;
  const double elapsed = elapsed_seconds(now_us);
  // Under 5 %, the observed speed does not say anything yet (reading the model, first tactics).
  if (!stepped_ || marker_ < 0.05F) return std::max(expected_s_ - elapsed, 0.0);
  // The whole build's duration, from the expected one at first to the observed pace (elapsed ÷ done) as the
  // steps advance; what is left of it is the part not done. A step that stalls lengthens the observed pace,
  // so the estimate goes up instead of freezing.
  const double done = marker_;
  const double whole = (1.0 - done) * expected_s_ + done * (elapsed / done);
  return (1.0 - done) * whole;
}

}  // namespace kirari::app::play
