#include "prepare/trtexec_progress.h"

#include <array>
#include <charconv>

#include "core/text.h"

namespace kirari::prepare {
namespace {

struct Marker {
  std::string_view text;  // sous-chaîne cherchée dans la ligne
  float fraction;
  std::string_view stage;
};

// Les noms d'étape sont des clés anglaises : l'interface les traduit (app/play/ui/build_progress.h,
// build_stage_text). Dans l'ordre d'apparition. Le choix des tactiques occupe l'essentiel du temps (22 s pour
// RIFE 4.26, 53 à 64 s pour SPAN sur la 4070 Ti).
constexpr std::array kMarkers = {
    Marker{"&&&& RUNNING", 0.02F, "Starting trtexec"},
    Marker{"Start parsing network model", 0.05F, "Reading the model"},
    Marker{"Finished parsing network model", 0.10F, "Choosing tactics"},
    Marker{"Total Activation Memory", 0.85F, "Planning memory"},
    Marker{"Engine generation completed", 0.90F, "Serializing the engine"},
    Marker{"Engine built in", 0.95F, "Engine built"},
    Marker{"&&&& PASSED", 1.0F, "Done"},
};

}  // namespace

std::optional<BuildStage> TrtexecProgress::monitored(std::string_view line) {
  constexpr std::string_view kTag = "&&&& PROGRESS ";
  if (!line.starts_with(kTag)) return std::nullopt;
  line.remove_prefix(kTag.size());
  const std::size_t space = line.find(' ');
  float done = 0.0F;
  const std::string_view number = line.substr(0, space);
  const auto [end, ec] = std::from_chars(number.data(), number.data() + number.size(), done);
  if (ec != std::errc{} || end != number.data() + number.size() || !(done >= 0.0F && done <= 1.0F))
    return std::nullopt;
  const std::string_view phase =
      space == std::string_view::npos ? std::string_view{} : line.substr(space + 1);
  // Les étapes du moniteur de TensorRT, entre la lecture du modèle (0,10) et la sérialisation (0,90).
  const bool serializing = phase.find("Serializ") != std::string_view::npos;
  return BuildStage{.fraction = kMonitorFrom + (kMonitorTo - kMonitorFrom) * done,
                    .stage = serializing ? "Serializing the engine" : "Choosing tactics"};
}

std::string TrtexecProgress::reported_version(std::string_view line) {
  if (line.find("&&&& RUNNING") == std::string_view::npos) return {};
  constexpr std::string_view kTag = "[TensorRT v";
  const std::size_t at = line.find(kTag);
  if (at == std::string_view::npos) return {};
  const std::size_t start = at + kTag.size();
  std::size_t end = start;
  while (end < line.size() && line[end] >= '0' && line[end] <= '9') ++end;
  if (end == start || end >= line.size() || line[end] != ']') return {};
  return "v" + std::string(line.substr(start, end - start));
}

std::optional<BuildStage> TrtexecProgress::feed(std::string_view line) {
  if (auto step = monitored(line); step) {
    if (step->fraction <= fraction_) return std::nullopt;
    fraction_ = step->fraction;
    return step;
  }
  if (line.find("&&&& FAILED") != std::string_view::npos) failed_ = true;
  if (line.find("&&&& PASSED") != std::string_view::npos) passed_ = true;
  if (line.find("[E]") != std::string_view::npos) last_error_ = core::trim(line);
  for (const Marker& marker : kMarkers) {
    if (line.find(marker.text) == std::string_view::npos || marker.fraction <= fraction_) continue;
    fraction_ = marker.fraction;
    return BuildStage{.fraction = marker.fraction, .stage = std::string(marker.stage)};
  }
  return std::nullopt;
}

}  // namespace kirari::prepare
