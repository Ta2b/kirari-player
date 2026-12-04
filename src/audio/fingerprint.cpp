// Empreinte audio (fingerprint.h) : fenêtre de Hann de 2048 points (256 ms), transformée réelle de libavutil
// (av_tx), énergie de 33 bandes logarithmiques, un bit par paire de bandes voisines.
#include "audio/fingerprint.h"

#include <array>
#include <cmath>
#include <complex>
#include <memory>
#include <numbers>

extern "C" {
#include <libavutil/tx.h>
}

namespace kirari::audio {
namespace {

constexpr int kWindow = 2048;
constexpr int kBands = 33;
constexpr double kLowHz = 300.0;
constexpr double kHighHz = 2000.0;

struct TxFree {
  void operator()(AVTXContext* tx) const { av_tx_uninit(&tx); }
};

// Les bornes des bandes, en rangs de la transformée.
std::array<int, kBands + 1> band_edges() {
  std::array<int, kBands + 1> edges{};
  for (int b = 0; b <= kBands; ++b) {
    const double hz = kLowHz * std::pow(kHighHz / kLowHz, static_cast<double>(b) / kBands);
    edges[static_cast<std::size_t>(b)] = static_cast<int>(std::lround(hz * kWindow / kFingerprintRate));
  }
  return edges;
}

}  // namespace

Fingerprint fingerprint(std::span<const float> mono) {
  Fingerprint out;
  if (mono.size() < static_cast<std::size_t>(kWindow)) return out;
  AVTXContext* raw = nullptr;
  av_tx_fn transform = nullptr;
  const float scale = 1.0F;
  if (av_tx_init(&raw, &transform, AV_TX_FLOAT_RDFT, 0, kWindow, &scale, 0) < 0 || raw == nullptr) return out;
  const std::unique_ptr<AVTXContext, TxFree> tx(raw);

  std::array<float, kWindow> hann{};
  for (int i = 0; i < kWindow; ++i)
    hann[static_cast<std::size_t>(i)] =
        0.5F - 0.5F * static_cast<float>(std::cos(2.0 * std::numbers::pi * i / (kWindow - 1)));
  const std::array<int, kBands + 1> edges = band_edges();

  alignas(32) std::array<float, kWindow + 2> frame{};
  alignas(32) std::array<std::complex<float>, kWindow / 2 + 1> spectrum{};
  std::array<double, kBands> previous{};
  const std::size_t frames = (mono.size() - kWindow) / kFingerprintHop + 1;
  out.bits.reserve(frames);
  out.loudness.reserve(frames);
  for (std::size_t n = 0; n < frames; ++n) {
    const float* in = mono.data() + n * kFingerprintHop;
    double power = 0.0;
    for (int i = 0; i < kWindow; ++i) {
      const auto k = static_cast<std::size_t>(i);
      power += static_cast<double>(in[k]) * in[k];
      frame[k] = in[k] * hann[k];
    }
    transform(tx.get(), spectrum.data(), frame.data(), sizeof(std::complex<float>));
    std::array<double, kBands> energy{};
    for (int b = 0; b < kBands; ++b)
      for (int k = edges[static_cast<std::size_t>(b)]; k < edges[static_cast<std::size_t>(b) + 1]; ++k)
        energy[static_cast<std::size_t>(b)] += std::norm(spectrum[static_cast<std::size_t>(k)]);
    std::uint32_t bits = 0;
    for (int b = 0; b + 1 < kBands; ++b) {
      const auto m = static_cast<std::size_t>(b);
      const double now = energy[m] - energy[m + 1];
      const double before = previous[m] - previous[m + 1];
      if (now - before > 0.0) bits |= 1U << static_cast<unsigned>(b);
    }
    previous = energy;
    out.bits.push_back(n == 0 ? 0U : bits);
    const double rms = std::sqrt(power / kWindow);
    out.loudness.push_back(rms > 1e-6 ? static_cast<float>(20.0 * std::log10(rms)) : -120.0F);
  }
  return out;
}

}  // namespace kirari::audio
