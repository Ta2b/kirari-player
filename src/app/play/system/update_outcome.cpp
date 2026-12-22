// The sentences of an installation or a rollback (interface in update_outcome.h).
#include "app/play/system/update_outcome.h"

#include <array>
#include <cstddef>
#include <format>
#include <optional>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {
namespace {

// In the order of UpdateOutcome. The first {} is the version, the second the number of launches.
constexpr std::array<const char*, 6> kSentences{
    "Kirari {} is installed",
    "Kirari {} could not be installed",
    "Kirari {} does not start on this computer",
    "Kirari {} stopped before playing a video {} times: the previous version is back until the next one",
    "Kirari {} played no video in {} launches: the previous version is back until the next one",
    "the installation of Kirari {} was interrupted: the previous version is back"};

struct Filled {
  std::array<std::string, 2> values;
  std::string_view rest;  // what follows the sentence
};

// What fills the {} of sentence in text; nothing if text does not start with that sentence. A version and a
// number hold no space.
std::optional<Filled> read_back(std::string_view sentence, std::string_view text) {
  Filled filled;
  for (std::string& value : filled.values) {
    const std::size_t hole = sentence.find("{}");
    if (hole == std::string_view::npos) break;
    if (!text.starts_with(sentence.substr(0, hole))) return std::nullopt;
    text.remove_prefix(hole);
    sentence.remove_prefix(hole + 2);
    value = text.substr(0, text.find(' '));
    text.remove_prefix(value.size());
  }
  if (!text.starts_with(sentence)) return std::nullopt;
  filled.rest = text.substr(sentence.size());
  return filled;
}

}  // namespace

std::string kept_outcome(UpdateOutcome outcome, std::string_view version, int times) {
  return std::vformat(kSentences.at(static_cast<std::size_t>(outcome)),
                      std::make_format_args(version, times));
}

std::string shown_outcome(std::string_view kept) {
  for (const char* const sentence : kSentences) {
    const auto filled = read_back(sentence, kept);
    if (filled && (filled->rest.empty() || filled->rest.starts_with(" (")))
      return i18n::tr_format(sentence, filled->values[0], filled->values[1]) + std::string(filled->rest);
  }
  return std::string(i18n::tr_view(kept));
}

}  // namespace kirari::app::play
