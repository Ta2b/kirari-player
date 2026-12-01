// Sonde privée d'ouverture, hors produit. Les lignes brutes vont sur stderr.
#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace kirari::gpu::cuda::gmfss_tiles_trace {

inline std::atomic<unsigned> sequence{0};
inline thread_local unsigned run = 0;
inline thread_local const char* network = "inconnu";
inline thread_local std::array<float, 3>* destination = nullptr;

struct Capture {
  explicit Capture(bool active) : previous(destination) { destination = active ? &batches : nullptr; }
  ~Capture() { destination = previous; }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;

  std::array<float, 3> batches{};
  std::array<float, 3>* previous;
};

inline bool enabled() {
  const char* value = std::getenv("KIRARI_AB_GMFSS_TRACE_TILES");  // env: banc
  return value != nullptr && std::string_view(value) == "1";
}

template <class... Args>
void line(const char* format, Args... args) {
  // Une seule écriture par ligne, même si paire et fusion chargent sur deux fils.
  char row[4096];
  const int count = std::snprintf(row, sizeof row, format, args...);
  if (count <= 0 || count >= static_cast<int>(sizeof row)) return;
  static_cast<void>(std::fwrite(row, 1, static_cast<std::size_t>(count), stderr));
}

struct Key {
  int index;
  int local;
  int sums;
};

template <class Layer, class Rows>
void shape(Key key, const Layer& l, Rows rows, const char* outcome, std::size_t candidates, int origin = -1) {
  line(
      "KT1\tshape\t%u\t%s\t%d\t%d\t%d\t%s\t%zu\t%d\t"
      "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.9g\t%d\t%d\n",
      run, network, key.index, key.local, key.sums, outcome, candidates, origin, l.piece,
      static_cast<int>(l.kind), l.ih, l.iw, l.oh, l.ow, l.cin, l.cout, l.in_ld, l.out_ld, l.skip_ld, l.phases,
      static_cast<int>(l.activation), static_cast<int>(l.blocked8), l.skip, l.from, l.to,
      static_cast<double>(l.in_slope), rows.ih, rows.oh);
}

struct Sample {
  const char* source;
  const char* status;
  bool reference;
  bool selected;
  bool differs;
  bool timed;
  std::array<float, 3> batches{};
};

template <class Timing>
Sample sample(const char* source, bool reference, const Timing* t, const std::array<float, 3>& batches) {
  if (t == nullptr) return {source, "cuda_error", reference, false, false, false};
  if (!std::isfinite(t->ms)) return {source, "unavailable", reference, false, t->differs, false};
  return {source, t->differs ? "parity" : "ok", reference, false, t->differs, true, batches};
}

template <class Config>
void candidate(Key key, const Config& c, const Sample& s) {
  line(
      "KT1\tcandidate\t%u\t%s\t%d\t%d\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.9g\t%.9g\t%."
      "9g\n",
      run, network, key.index, key.sums, s.source, s.status, static_cast<int>(s.reference),
      static_cast<int>(s.selected), static_cast<int>(s.differs), c.kc, c.ct, c.rows, c.ksplit, c.bands,
      static_cast<int>(c.ahead), static_cast<int>(c.compact_encoder), static_cast<int>(c.resident_residual),
      static_cast<int>(s.timed), static_cast<double>(s.batches[0]), static_cast<double>(s.batches[1]),
      static_cast<double>(s.batches[2]));
}

}  // namespace kirari::gpu::cuda::gmfss_tiles_trace
