#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <string>
#include <string_view>

namespace kirari::gpu::cuda::rife_tile_trace {

// Sortie hôte privée, bornée, sans exception ni allocation. Un seul essai par journal.
inline thread_local bool active = false;

class Trial {
 public:
  Trial(bool wanted, std::string_view identity, int sm_count, int cuda_runtime, int trt, int trt_build,
        int model_width, int model_height, std::span<const std::string> digests) noexcept {
    if (!wanted || active || identity.empty() || identity.size() > 4096 || digests.size() > 6) return;
    constexpr char hex[] = "0123456789abcdef";
    char escaped[8193];
    std::size_t n = 0;
    for (char value : identity) {
      const auto byte = static_cast<unsigned char>(value);
      escaped[n++] = hex[byte >> 4];
      escaped[n++] = hex[byte & 15];
    }
    escaped[n] = '\0';
    char pieces[6 * 65 + 1];
    n = 0;
    for (const auto& digest : digests) {
      if (digest.size() != 64 || digest.find_first_not_of(hex) != std::string::npos) return;
      if (n != 0) pieces[n++] = ',';
      for (char c : digest) pieces[n++] = c;
    }
    if (n == 0) pieces[n++] = '-';
    pieces[n] = '\0';
    owns_ = active = true;
    std::fprintf(stderr, "KR425\tbegin\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%s\n", escaped, sm_count, cuda_runtime,
                 trt, trt_build, model_width, model_height, pieces);
  }
  Trial(const Trial&) = delete;
  Trial& operator=(const Trial&) = delete;
  ~Trial() { finish(false); }

  void finish(bool ok) noexcept {
    if (!owns_) return;
    std::fprintf(stderr, "KR425\tend\t%s\n", ok ? "trial_ok" : "trial_error");
    owns_ = active = false;
  }

 private:
  bool owns_ = false;
};

// Ordre wire documenté par SHAPE_FIELDS / CONFIG_FIELDS dans le décodeur.
using Shape = std::array<int, 17>;
using Config = std::array<int, 8>;

template <class C>
Config config(const C& c) noexcept {
  return {c.kc, c.ct, c.rows, c.ksplit, c.ahead, c.bands, c.compact_encoder, c.resident_residual};
}

class Layer {
 public:
  explicit Layer(Shape shape) noexcept : on_(active), shape_(shape) {}
  Layer(const Layer&) = delete;
  Layer& operator=(const Layer&) = delete;
  ~Layer() {
    if (!on_) return;
    const auto& s = shape_;
    std::fprintf(stderr, "KR425\tlayer\t%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", s[0], s[1],
                 s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15],
                 s[16]);
    for (std::size_t i = 0; i < size_; ++i) {
      const auto& [c, status, bits, differs] = candidates_[i];
      // Le score est le float déjà calculé par Bench ; ses bits évitent un arrondi et la locale.
      std::fprintf(stderr, "KR425\tcand\t%d,%d,%d,%d,%d,%d,%d,%d\t%s\t%08x\t%d\n", c[0], c[1], c[2], c[3],
                   c[4], c[5], c[6], c[7], status, static_cast<unsigned>(bits), differs);
    }
    if (outcome_) {
      const auto& c = winner_;
      std::fprintf(stderr, "KR425\tpick\t%d,%d,%d,%d,%d,%d,%d,%d\n", c[0], c[1], c[2], c[3], c[4], c[5], c[6],
                   c[7]);
    }
    std::fprintf(stderr, "KR425\tend-layer\t%s\n", overflow_ ? "overflow" : outcome_ ? outcome_ : "aborted");
  }

  void reset_candidates() noexcept {
    size_ = 0;
    overflow_ = false;
  }

  void scored(Config cfg, float ms, bool differs, bool eligible) noexcept {
    if (!on_) return;
    static_assert(std::numeric_limits<float>::is_iec559);
    if (!std::isfinite(ms)) {
      append({cfg, "unavailable", 0, -1});
      return;
    }
    append({cfg, eligible ? "eligible" : "parity_refused", std::bit_cast<std::uint32_t>(ms), differs});
  }
  void timing_error(Config cfg) noexcept {
    if (on_) append({cfg, "timing_error", 0, -1});
  }
  void picked(Config cfg, bool uploaded) noexcept {
    if (!on_) return;
    winner_ = cfg;
    outcome_ = uploaded ? "selected" : "upload_error";
  }

 private:
  struct Candidate {
    Config config;
    const char* status;
    std::uint32_t bits;
    int differs;
  };

  void append(Candidate row) noexcept {
    if (size_ < candidates_.size())
      candidates_[size_++] = row;
    else
      overflow_ = true;
  }

  bool on_, overflow_ = false;
  Shape shape_;
  Config winner_;
  const char* outcome_ = nullptr;
  std::size_t size_ = 0;
  // 72 formes ordinaires (36 × 2), 2 compactes, 6 en flux, 1 résidente au plus dans cette exportation.
  std::array<Candidate, 96> candidates_;
};

}  // namespace kirari::gpu::cuda::rife_tile_trace
