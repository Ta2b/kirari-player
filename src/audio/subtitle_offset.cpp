// Le calage des sous-titres sur la parole (subtitle_offset.h). Les sommes cumulées de la note de voix donnent
// la note d'un décalage en un pas par réplique : toute la plage se cherche à 10 ms près, sans pas grossier.
#include "audio/subtitle_offset.h"

#include <algorithm>
#include <limits>
#include <random>
#include <stop_token>
#include <vector>

#include "audio/speech.h"

namespace kirari::audio {
namespace {

constexpr int kChanceDraws = 20;             // tirages des répliques semées au hasard
constexpr std::uint32_t kChanceSeed = 2026;  // fixe : un même fichier donne toujours le même verdict

// Une réplique en trames, [from, to).
struct Run {
  std::int64_t from = 0;
  std::int64_t to = 0;
};

// Les répliques qui se recouvrent (couches d'un karaoké, panneaux de typographie sur un dialogue) se fondent
// en une, comme le masque « sous-titre présent » de ffsubsync : une voix n'est comptée qu'une fois, et le
// calcul suit le nombre de passages, pas d'événements (un .ass de fansub en a des dizaines de milliers).
// Deux répliques qui se touchent sans se recouvrir restent deux : un SRT ordinaire garde sa note.
std::vector<Run> cue_runs(std::span<const CueSpan> cues, std::int64_t frames) {
  std::vector<Run> out;
  for (const CueSpan& cue : cues) {
    const std::int64_t from = std::max<std::int64_t>(cue.start_us / kSpeechFrameUs, 0);
    const std::int64_t to = std::min((cue.end_us + kSpeechFrameUs - 1) / kSpeechFrameUs, frames);
    if (from < to) out.push_back({.from = from, .to = to});
  }
  std::ranges::stable_sort(out, {}, &Run::from);
  std::vector<Run> merged;
  for (const Run& run : out) {
    if (!merged.empty() && run.from < merged.back().to)
      merged.back().to = std::max(merged.back().to, run.to);
    else
      merged.push_back(run);
  }
  return merged;
}

// La note des répliques décalées de shift trames : la voix sous chacune, par les sommes cumulées.
double note(std::span<const double> sums, std::span<const Run> runs, std::int64_t shift) {
  const auto frames = static_cast<std::int64_t>(sums.size()) - 1;
  double total = 0.0;
  for (const Run& run : runs) {
    const std::int64_t from = std::clamp<std::int64_t>(run.from + shift, 0, frames);
    const std::int64_t to = std::clamp<std::int64_t>(run.to + shift, 0, frames);
    total += sums[static_cast<std::size_t>(to)] - sums[static_cast<std::size_t>(from)];
  }
  return total;
}

struct Peak {
  std::int64_t shift = 0;
  double note = -std::numeric_limits<double>::infinity();
};

// Arrêtée par stop : un pic vide.
Peak best_shift(std::span<const double> sums, std::span<const Run> runs, std::int64_t reach,
                const std::stop_token& stop) {
  Peak peak;
  for (std::int64_t s = -reach; s <= reach; ++s) {
    if (stop.stop_requested()) return {};
    if (const double n = note(sums, runs, s); n > peak.note) peak = {.shift = s, .note = n};
  }
  return peak;
}

// Le meilleur pic des mêmes répliques semées au hasard dans le fichier.
double chance_peak(std::span<const double> sums, std::span<const Run> runs, std::int64_t reach,
                   const std::stop_token& stop) {
  const auto frames = static_cast<std::int64_t>(sums.size()) - 1;
  std::mt19937 draw(kChanceSeed);
  std::vector<Run> sown(runs.size());
  double best = -std::numeric_limits<double>::infinity();
  for (int k = 0; k < kChanceDraws; ++k) {
    for (std::size_t i = 0; i < runs.size(); ++i) {
      const std::int64_t length = runs[i].to - runs[i].from;
      std::uniform_int_distribution<std::int64_t> at(0, std::max<std::int64_t>(frames - length, 0));
      sown[i].from = at(draw);
      sown[i].to = sown[i].from + length;
    }
    best = std::max(best, best_shift(sums, sown, reach, stop).note);
  }
  return best;
}

}  // namespace

std::optional<OffsetFound> best_offset(std::span<const float> voice, std::span<const CueSpan> cues,
                                       std::int64_t max_shift_us, const std::stop_token& stop) {
  const auto frames = static_cast<std::int64_t>(voice.size());
  const std::vector<Run> runs = cue_runs(cues, frames);
  if (runs.empty()) return std::nullopt;
  std::vector<double> sums(voice.size() + 1, 0.0);
  for (std::size_t i = 0; i < voice.size(); ++i) sums[i + 1] = sums[i] + voice[i];
  const std::int64_t reach = max_shift_us / kSpeechFrameUs;
  const Peak found = best_shift(sums, runs, reach, stop);
  if (found.note <= 0.0) return std::nullopt;
  const double chance = chance_peak(sums, runs, reach, stop);
  if (stop.stop_requested()) return std::nullopt;
  const double strength = chance > 0.0 ? found.note / chance : std::numeric_limits<double>::infinity();
  if (strength < kOffsetMinStrength) return std::nullopt;
  return OffsetFound{.offset_us = found.shift * kSpeechFrameUs, .strength = strength};
}

}  // namespace kirari::audio
