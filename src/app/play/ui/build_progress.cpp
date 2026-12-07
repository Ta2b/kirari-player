// Barre de préparation d'un moteur (build_progress.h) : étapes traduites, durée attendue mise à l'échelle
// des pixels.
#include "app/play/ui/build_progress.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {

// --- Étapes traduites ---

std::string build_stage_text(std::string_view stage) {
  // Les étapes du constructeur Vulkan (gpu/vulkan/backend/net/build.cpp, tune/gate.cpp) sont dites en
  // français pour le journal : l'écran en montre le sens.
  if (stage.starts_with("noyaux : ")) return i18n::tr("Measuring kernels");
  if (stage.starts_with("porte : ")) return i18n::tr("Checking quality");
  return std::string(stage);
}

// --- Durée attendue ---

namespace {

constexpr double kPixelExponent = 0.8;
constexpr std::int64_t kReferencePixels = std::int64_t{1280} * 720;

// Plus de pixels allongent la construction ; moins ne la raccourcissent guère (le temps fixe domine :
// SPAN 64 s en 540p contre 60 s en 720p, RIFE 34 s en 960x576 contre 23 s en 1280x768, mesurés sur la
// 4070 Ti avec l'ancien constructeur TensorRT).
double scaled(double seconds, std::int64_t from_pixels, std::int64_t to_pixels) {
  if (from_pixels <= 0 || to_pixels <= from_pixels) return seconds;
  return seconds *
         std::pow(static_cast<double>(to_pixels) / static_cast<double>(from_pixels), kPixelExponent);
}

}  // namespace

double expected_build_seconds(std::int64_t pixels, double first_s) {
  return scaled(first_s, kReferencePixels, pixels);
}

// --- Barre ---

BuildProgress::BuildProgress(double expected_seconds, std::int64_t started_us)
    : expected_s_(expected_seconds > 1.0 ? expected_seconds : 1.0), started_us_(started_us) {}

void BuildProgress::marker(float fraction, std::string_view stage) {
  // Les étapes qui disent l'avancement réel : la mesure des noyaux et la porte de qualité de Vulkan
  // (pondérées par le coût des couches mesurées).
  const bool vulkan = stage.starts_with("noyaux : ") || stage.starts_with("porte : ");
  if (vulkan && fraction > 0.10F) stepped_ = true;
  // Sans elles, seuls les repères du début et de la fin servent de plancher.
  if (!stepped_ && fraction > 0.10F && fraction < 0.95F) return;
  marker_ = std::max(marker_, std::min(fraction, 0.99F));
}

double BuildProgress::elapsed_seconds(std::int64_t now_us) const {
  return static_cast<double>(std::max<std::int64_t>(now_us - started_us_, 0)) * 1e-6;
}

float BuildProgress::fraction(std::int64_t now_us) const {
  if (finished_) return 1.0F;
  if (stepped_) return marker_;
  const double p = elapsed_seconds(now_us) / expected_s_;
  // Linéaire jusqu'à 90 % de la durée attendue, puis de plus en plus lent, sans atteindre 99 %.
  const double shaped = p < 0.9 ? p : 0.9 + 0.09 * (1.0 - std::exp(-(p - 0.9) * 4.0));
  return std::max(marker_, static_cast<float>(std::min(shaped, 0.99)));
}

double BuildProgress::remaining_seconds(std::int64_t now_us) const {
  if (finished_) return 0.0;
  const double elapsed = elapsed_seconds(now_us);
  double total = expected_s_;
  // Sous 5 %, la vitesse observée ne dit encore rien (lecture du modèle, premières tactiques).
  if (stepped_ && marker_ >= 0.05F) {
    const double done = marker_;
    total = (1.0 - done) * expected_s_ + done * (elapsed / done);
  }
  return std::max(total - elapsed, 0.0);
}

}  // namespace kirari::app::play
