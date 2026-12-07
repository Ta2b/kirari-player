// Plus long passage commun à deux empreintes (common_passage.h) : O(na × nb) comparaisons de 32 bits, moins
// d'une demi-seconde pour deux fois six minutes.
#include "audio/common_passage.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

namespace kirari::audio {
namespace {

constexpr int kWindow = 31;  // trames : une seconde
constexpr float kSilenceDb = -45.0F;
constexpr int kSnapFrames = 31;  // le silence cherché à une seconde au plus du bord

struct Run {
  long start = 0;  // en trames de a
  long length = 0;
  long shift = 0;  // indice dans b = indice dans a - shift
};

// Les bits qui diffèrent entre la trame ia de a et la trame ib de b ; tous quand l'une est silencieuse : un
// silence numérique donne la même empreinte partout.
int frame_error(const Fingerprint& a, long ia, const Fingerprint& b, long ib) {
  const auto i = static_cast<std::size_t>(ia);
  const auto j = static_cast<std::size_t>(ib);
  if (a.loudness[i] < kSilenceDb || b.loudness[j] < kSilenceDb) return 32;
  return std::popcount(a.bits[i] ^ b.bits[j]);
}

// Le plus long passage pour une translation : les trames de a de from à to (exclu) face à b.
Run best_run_at(const Fingerprint& a, const Fingerprint& b, long shift, long from, long to, int budget) {
  Run best{.shift = shift};
  const long count = to - from;
  if (count < kWindow) return best;
  std::vector<int> errors(static_cast<std::size_t>(count));
  for (long i = 0; i < count; ++i)
    errors[static_cast<std::size_t>(i)] = frame_error(a, from + i, b, from + i - shift);
  int sum = 0;
  for (long i = 0; i < kWindow; ++i) sum += errors[static_cast<std::size_t>(i)];
  long run_start = -1;
  for (long w = 0; w + kWindow <= count; ++w) {
    if (w > 0)
      sum += errors[static_cast<std::size_t>(w + kWindow - 1)] - errors[static_cast<std::size_t>(w - 1)];
    const bool same = sum <= budget;
    if (same && run_start < 0) run_start = w;
    if ((!same || w + kWindow == count) && run_start >= 0) {
      const long end = same ? w + kWindow : w - 1 + kWindow;
      if (end - run_start > best.length)
        best = Run{.start = from + run_start, .length = end - run_start, .shift = shift};
      run_start = -1;
    }
  }
  return best;
}

// La seconde glissante déborde du passage d'au plus une fenêtre de chaque côté : les bords reculent jusqu'à
// la première et la dernière trame vraiment semblables.
Run trim_edges(const Fingerprint& a, const Fingerprint& b, Run run, double max_bits) {
  const auto error = [&](long i) { return frame_error(a, i, b, i - run.shift); };
  long start = run.start;
  long end = run.start + run.length;
  const long first_limit = std::min(end, run.start + kWindow);
  while (start < first_limit && error(start) > max_bits) ++start;
  const long last_limit = std::max(start, end - kWindow);
  while (end > last_limit && error(end - 1) > max_bits) --end;
  return Run{.start = start, .length = end - start, .shift = run.shift};
}

// Le bord en trames, déplacé sur la trame la plus silencieuse à kSnapFrames près si elle est sous kSilenceDb.
long snap_to_silence(const Fingerprint& print, long edge) {
  const long lo = std::max(0L, edge - kSnapFrames);
  const long hi = std::min(static_cast<long>(print.loudness.size()) - 1, edge + kSnapFrames);
  long quietest = edge;
  // Le seuil pour départ : une trame retenue, fût-ce le bord lui-même, ne cède qu'à une plus silencieuse.
  float level = kSilenceDb;
  for (long i = lo; i <= hi; ++i) {
    const float db = print.loudness[static_cast<std::size_t>(i)];
    if (db < level) {
      quietest = i;
      level = db;
    }
  }
  return quietest;
}

}  // namespace

std::optional<Passage> longest_common_passage(const Fingerprint& a, const Fingerprint& b,
                                              const PassageSpec& spec, const std::stop_token& stop) {
  const long na = static_cast<long>(a.bits.size());
  const long nb = static_cast<long>(b.bits.size());
  if (na < kWindow || nb < kWindow || a.loudness.size() != a.bits.size() ||
      b.loudness.size() != b.bits.size())
    return std::nullopt;
  const int budget = static_cast<int>(spec.max_bits * kWindow);
  Run best;
  for (long shift = -(nb - kWindow); shift <= na - kWindow; ++shift) {
    if (stop.stop_requested()) return std::nullopt;
    const long from = std::max(0L, shift);
    const long to = std::min(na, nb + shift);
    if (to - from <= best.length) continue;  // trop court pour battre le meilleur
    const Run run = best_run_at(a, b, shift, from, to, budget);
    if (run.length > best.length) best = run;
  }
  if (best.length > 0) best = trim_edges(a, b, best, spec.max_bits);
  const double length_s = static_cast<double>(best.length) * kFingerprintFrameS;
  if (length_s < spec.min_s || length_s > spec.max_s) return std::nullopt;
  const long a_start = snap_to_silence(a, best.start);
  const long a_end = snap_to_silence(a, best.start + best.length);
  const auto seconds = [](long frame) { return static_cast<double>(frame) * kFingerprintFrameS; };
  return Passage{.a_start = seconds(a_start),
                 .a_end = seconds(a_end),
                 .b_start = seconds(a_start - best.shift),
                 .b_end = seconds(a_end - best.shift)};
}

}  // namespace kirari::audio
