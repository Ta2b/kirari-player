// The engines in the settings menu (settings_engines.h).
#include "app/play/ui/menu/settings_engines.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include <imgui.h>

#include "app/play/ui/first_run.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

// --- Folder field and playback card ---

std::string clean_folder_text(std::string_view typed) {
  const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  while (!typed.empty() && blank(typed.front())) typed.remove_prefix(1);
  while (!typed.empty() && blank(typed.back())) typed.remove_suffix(1);
  if (typed.size() >= 2 && typed.front() == '"' && typed.back() == '"') {
    typed.remove_prefix(1);
    typed.remove_suffix(1);
  }
  return std::string(typed);
}

namespace {

// Does the folder accept writing? A test file establishes it; a folder that does not exist yet is judged on
// its parent, where creation will put it.
bool writable_folder(const std::filesystem::path& path) {
  std::error_code error;
  const std::filesystem::path where = std::filesystem::is_directory(path, error) ? path : path.parent_path();
  const std::filesystem::path probe = where / ".kirari-write-probe";
  {
    std::ofstream out(probe, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out << 'x';
    if (!out.flush()) return false;
  }
  std::filesystem::remove(probe, error);
  return true;
}

}  // namespace

void take_folder(std::string& value, FolderField& folder) {
  if (folder.asked.empty()) return;
  const FolderState* found = folder.disk.follow(folder.asked);
  if (found == nullptr) {
    if (folder.disk.silent())
      folder.problem = i18n::tr("The folder does not answer");
    else if (folder.disk.slow())
      folder.problem.clear();
    return;
  }
  folder.problem.clear();
  switch (*found) {
    case FolderState::Usable:
      value = folder.asked;
      folder.committed = folder.asked;
      break;
    case FolderState::File:
      folder.problem = i18n::tr("This is a file, not a folder.");
      break;
    case FolderState::Missing:
      folder.problem = i18n::tr("This folder does not exist.");
      break;
    case FolderState::ReadOnly:
      folder.problem = i18n::tr("This folder cannot be written to.");
      break;
  }
  folder.asked.clear();
}

FolderState folder_state(const std::string& folder) {
  std::error_code error;
  const std::filesystem::path path = core::path_from_utf8(folder);
  if (std::filesystem::exists(path, error) && !std::filesystem::is_directory(path, error))
    return FolderState::File;
  if (!std::filesystem::is_directory(path, error) &&
      !(path.has_parent_path() && std::filesystem::is_directory(path.parent_path(), error)))
    return FolderState::Missing;
  return writable_folder(path) ? FolderState::Usable : FolderState::ReadOnly;
}

void folder_field(const char* id, std::string& value, FolderField& folder) {
  // The field takes the setting back when it changed elsewhere (Undo, Redo, Reset all).
  if (!folder.read || folder.committed != value) {
    std::snprintf(folder.text.data(), folder.text.size(), "%s", value.c_str());
    folder.committed = value;
    folder.problem.clear();
    folder.asked.clear();
    folder.read = true;
  }
  ImGui::SetNextItemWidth(-(panel::button_width(i18n::tr("Default")) + ImGui::GetStyle().ItemSpacing.x));
  // The folder is taken at the end of the input (Enter or a click elsewhere), once checked: not at each
  // keystroke, where play.toml was rewritten with a half-typed path.
  ImGui::InputTextWithHint(std::format("##{}", id).c_str(), i18n::tr("Default folder"), folder.text.data(),
                           folder.text.size());
  if (ImGui::IsItemDeactivatedAfterEdit()) {
    const std::string typed = clean_folder_text(folder.text.data());
    std::snprintf(folder.text.data(), folder.text.size(), "%s",
                  typed.c_str());  // the field shows what counts
    folder.asked.clear();
    // A relative path would depend on the launch folder.
    if (typed.empty()) {
      value.clear();
      folder.committed.clear();
      folder.problem.clear();
    } else if (!core::path_from_utf8(typed).is_absolute()) {
      folder.problem = i18n::tr("Give a full path (starting at the root of a drive).");
    } else {
      folder.asked = typed;
      folder.disk.forget();  // the same folder, typed again once its rights are fixed
    }
  }
  if (!folder.drawn_only) take_folder(value, folder);
  ImGui::SameLine();
  if (panel::button(std::format("{}##{}", i18n::tr("Default"), id).c_str())) {
    value.clear();
    folder.committed.clear();
    folder.problem.clear();
    folder.asked.clear();
    folder.text[0] = '\0';
  }
  if (!folder.problem.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
    panel::wrapped(folder.problem.c_str());
    ImGui::PopStyleColor();
  } else if (!folder.asked.empty() && folder.disk.slow()) {
    note(i18n::tr("Waiting for the folder…"));
  }
}

namespace {

// The playback card, on a machine that has two or more (laptops). The setting keeps a name, and the first
// card of that name plays: two cards of the same model make one choice, which cannot tell them apart.
void gpu_choice(std::string& gpu, const std::vector<std::string>& gpus) {
  std::vector<std::string> names;
  for (const std::string& name : gpus)
    if (!std::ranges::contains(names, name)) names.push_back(name);
  if (names.size() < 2) return;
  const char* shown = gpu.empty() ? i18n::tr("Automatic (dedicated card first)") : gpu.c_str();
  if (panel::combo(i18n::tr("Graphics card"), shown, !gpu.empty())) {
    if (panel::option(i18n::tr("Automatic (dedicated card first)"), gpu.empty())) gpu.clear();
    for (const std::string& name : names)
      if (panel::option(name.c_str(), gpu == name)) gpu = name;
    ImGui::EndCombo();
  }
  panel::reset_on_right_click(gpu, std::string());
  panel::tip(i18n::tr("Graphics card"), i18n::tr("The card that plays the video. Recommended: Automatic."),
             panel::Apply::Restart);
}

}  // namespace

// --- Boxes ---

void engine_section(const SettingsChoices& choices, std::optional<core::EngineId>& draft, std::string& gpu) {
  section(i18n::tr("Engine and calibration"));
  const std::optional<core::EngineId> in_use = choices.engine_in_use;
  // Without a video, the engine shown may stand in for the preferred one (engine_note): picking it is a
  // choice.
  const bool plays = !choices.no_video;
  const core::EngineId shown = draft.value_or(in_use.value_or(core::EngineId::Vulkan));
  const char* const what = i18n::tr(
      "What runs upscaling and interpolation. CUDA runs our own kernels on NVIDIA RTX cards, "
      "the fastest there, with nothing to build. Metal runs native Metal 3/4 kernels on Apple Silicon. "
      "Vulkan works on every graphics card. Recommended: CUDA on NVIDIA RTX, Vulkan/Metal elsewhere.");
  if (choices.switchable.size() < 2) {
    panel::stated(i18n::tr("Backend"), engine_label(shown));
    panel::tip(i18n::tr("Backend"), what);
  } else {
    std::vector<std::string> names;
    std::vector<panel::Option<std::optional<core::EngineId>>> engines;
    names.reserve(choices.switchable.size());  // the options keep views of them
    for (const core::EngineId id : choices.switchable) {
      names.emplace_back(engine_label(id));
      engines.push_back({.value = id, .name = names.back().c_str()});
    }
    // Standing in for the preferred engine, the one that plays is not the one chosen: no button is lit, and
    // each can be taken.
    const bool stands_in = !plays && !draft && !choices.engine_note.empty();
    std::optional<core::EngineId> picked = stands_in ? std::nullopt : std::optional(shown);
    if (panel::choice(i18n::tr("Backend"), picked, picked,
                      std::span<const panel::Option<std::optional<core::EngineId>>>(engines),
                      {.body = what, .apply = panel::Apply::Reload}))
      draft = plays && picked == in_use ? std::nullopt : picked;
  }
  if (!choices.engine_note.empty()) note(choices.engine_note);
  gpu_choice(gpu, choices.gpus);
}

void engines_advanced(const SettingsChoices& choices, bool& kernel_check, bool& card_clock) {
  if (!choices.engine_in_use) return;
  section(i18n::tr("Engines"));
  const bool cuda = choices.engine_in_use == core::EngineId::Cuda;
  panel::check(
      i18n::tr("Check the kernels"), kernel_check, panel::defaults().kernel_check,
      {.body = cuda ? i18n::tr("The first time a model opens at a given size (upscaler, stabilization, "
                               "interpolation), its picture is compared with the Vulkan engine's reference. "
                               "If our CUDA kernels give a wrong picture on this card, Vulkan takes over; a "
                               "wrong picture already found stays refused with this box off. "
                               "Recommended: on.")
                    : i18n::tr("The first time a model opens at a given size, each layer is compared "
                               "with the plain kernel and the network's precision is judged; a wrong "
                               "or too lossy layer falls back. Off: nothing is checked, interpolation "
                               "and stabilization keep full-precision sums, and the upscaler can take "
                               "a quarter more time. Recommended: on."),
       .apply = panel::Apply::Reload});
  if (!choices.card_clock_offered) return;
  panel::check(
      i18n::tr("Raise the card's clock in motion"), card_clock, panel::defaults().card_clock,
      {.body = i18n::tr("Left alone, a Radeon lowers its clock during a video, and interpolation then makes "
                        "fewer frames. Kirari asks the card for a steady high clock while the picture moves "
                        "and the card falls behind, and gives it back on still shots. The card uses more "
                        "power during motion. Recommended: on.")});
}

void stages_note(const SettingsChoices& choices, std::vector<Input>& actions) {
  if (choices.stage_note.empty() && choices.motion_note.empty()) return;
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
  if (!choices.stage_note.empty()) panel::wrapped(choices.stage_note);
  if (!choices.motion_note.empty()) panel::wrapped(choices.motion_note);
  ImGui::PopStyleColor();
  ImGui::BeginDisabled(choices.preparing);
  if (panel::button(i18n::tr("Retry"))) actions.emplace_back(RetryStages{});
  ImGui::EndDisabled();
  panel::tip(i18n::tr("Retry"), i18n::tr("Prepares these engines again."), panel::Apply::Reload);
}

}  // namespace kirari::app::play
