// The settings panel's Audio tab: device and synchronisation.
#include "app/play/ui/menu/settings_sound.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <imgui.h>

#include "app/play/session/tracks.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/text_fit.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

// Another device chosen: the previous one's delay is kept for it, the new one's taken back. Following the
// system and naming the card the system takes (system_default) are the same device: the delay stays.
void switch_device_delay(PlaySettings& d, const std::string& before, std::string_view system_default) {
  if (d.audio_device == before) return;
  const bool same_card = !system_default.empty() && ((before.empty() && d.audio_device == system_default) ||
                                                     (d.audio_device.empty() && before == system_default));
  if (same_card) return;
  d.audio_device_delays_ms[before] = d.audio_delay_ms;
  const auto known = d.audio_device_delays_ms.find(d.audio_device);
  d.audio_delay_ms = known != d.audio_device_delays_ms.end() ? known->second : 0;
  d.audio_device_delays_ms.erase(d.audio_device);
}

// The output device: the system's, followed when it changes, or another one from the list.
void device_section(PlaySettings& d, const SettingsChoices& choices) {
  const std::string device_before = d.audio_device;
  section(i18n::tr("Device"));
  const SettingsChoices::AudioOut* chosen = nullptr;
  const SettingsChoices::AudioOut* system_default = nullptr;
  for (const SettingsChoices::AudioOut& out : choices.audio_outputs) {
    if (out.is_default) system_default = &out;
    if (!d.audio_device.empty() && out.name == d.audio_device) chosen = &out;
  }
  const SettingsChoices::AudioOut* active = chosen != nullptr ? chosen : system_default;
  // A single list: "The system's" first, followed when the system changes device, then each device. A saved
  // device that has disappeared stays the setting, named as such.
  const std::string follow_label = system_default != nullptr
                                       ? i18n::tr_format("System default ({})", system_default->name)
                                       : std::string(i18n::tr("System default"));
  const std::string shown = d.audio_device.empty() ? follow_label
                            : chosen != nullptr    ? chosen->name
                                                   : i18n::tr_format("{} (not connected)", d.audio_device);
  bool open = false;
  {
    const panel::BoldIf bold(!d.audio_device.empty());
    open = panel::begin_combo(panel::left(i18n::tr("Output device"), shown.c_str()).c_str(), shown.c_str());
  }
  if (open) {
    if (panel::option(follow_label.c_str(), d.audio_device.empty())) d.audio_device.clear();
    for (const SettingsChoices::AudioOut& out : choices.audio_outputs) {
      // Two devices with the same name have the same label: the ImGui identifier comes from the position.
      ImGui::PushID(static_cast<int>(&out - choices.audio_outputs.data()));
      if (panel::option(out.name.c_str(), chosen == &out)) d.audio_device = out.name;
      ImGui::PopID();
    }
    ImGui::EndCombo();
  }
  panel::reset_on_right_click(d.audio_device, std::string());
  panel::tip(i18n::tr("Output device"),
             i18n::tr("System default follows the device the system picks, even when it changes. "
                      "Recommended: system default."),
             panel::Apply::Reload);
  switch_device_delay(d, device_before,
                      system_default != nullptr ? system_default->name : std::string_view{});
  if (active != nullptr && active->channels > 0)
    note(i18n::tr_format("{} channels on this device.", active->channels));
  panel::check(i18n::tr("Night mode"), d.audio_night, false,
               {.body = i18n::tr("Narrows the dynamic range: quiet voices come up, explosions and music come "
                                 "down, for late viewing or small speakers. 5.1 and 7.1 tracks are always "
                                 "mixed down to the device's channels. Recommended: off."),
                .apply = panel::Apply::Reload});
}

bool sound_tab(PlaySettings& d, const SettingsChoices& choices) {
  device_section(d, choices);
  panel::advanced_header();
  section(i18n::tr("Sync"));
  // The sound then plays on the system's output, with its own delay (AudioPlayer::follow_device_delay).
  const bool here =
      d.audio_device.empty() || choices.audio_outputs.empty() ||
      std::ranges::contains(choices.audio_outputs, d.audio_device, &SettingsChoices::AudioOut::name);
  if (!here)
    note(
        i18n::tr_format("Audio delay of {}, which is not connected. A change is also heard on the output "
                        "that replaces it.",
                        d.audio_device));
  if (!panel::begin_grid("##synchro")) return false;
  panel::cell();
  // Without AlwaysClamp: Ctrl + click enters a delay beyond the rail, up to ±5,000 ms.
  const std::string delay_id = panel::left(i18n::tr("Audio delay"));
  {
    const panel::BoldIf bold(d.audio_delay_ms != panel::defaults().audio_delay_ms);
    panel::slider_int(delay_id.c_str(), &d.audio_delay_ms, limits::kAudioDelaySlider.lo,
                      limits::kAudioDelaySlider.hi, std::format("{} ms", d.audio_delay_ms),
                      ImGuiSliderFlags_None);
  }
  const bool held = ImGui::IsItemActive();
  panel::reset_on_right_click(d.audio_delay_ms, panel::defaults().audio_delay_ms);
  static_assert(limits::kAudioDelayMs.hi == 5000, "the tooltip text says ±5,000 ms");
  panel::tip(
      i18n::tr("Audio delay"),
      i18n::tr("Positive delays the sound. Kept for this output device. Ctrl+click to type a value (up "
               "to ±5,000 ms). Recommended: 0."));
  if (!panel::rows_open()) {  // a row has its own arrow back to the default
    panel::cell();
    if (panel::button(i18n::tr("Reset to 0"))) d.audio_delay_ms = 0;
  }
  d.audio_delay_ms = std::clamp(d.audio_delay_ms, limits::kAudioDelayMs.lo, limits::kAudioDelayMs.hi);
  panel::cell();
  panel::check(
      i18n::tr("Sync playback to the display"), d.display_sync, panel::defaults().display_sync,
      {.body = i18n::tr("On a fixed-rate display, every frame lasts the same time: no regular judder. "
                        "Playback speed changes by at most 0.125 %, and sound follows inaudibly. "
                        "Recommended: on.")});
  panel::cell();
  const std::string latency_id = panel::left(i18n::tr("Display latency"));
  {
    const panel::BoldIf bold(d.video_latency_ms != panel::defaults().video_latency_ms);
    panel::slider_int(latency_id.c_str(), &d.video_latency_ms, limits::kVideoLatencyMs.lo,
                      limits::kVideoLatencyMs.hi,
                      d.video_latency_ms == 0 ? std::string(i18n::tr("estimated"))
                                              : std::format("{} ms", d.video_latency_ms));
  }
  panel::reset_on_right_click(d.video_latency_ms, panel::defaults().video_latency_ms);
  panel::tip(i18n::tr("Display latency"),
             i18n::tr("The time between choosing a frame and seeing it. Set it if the picture seems early or "
                      "late. Recommended: estimated (0)."));
  d.video_latency_ms = std::clamp(d.video_latency_ms, limits::kVideoLatencyMs.lo, limits::kVideoLatencyMs.hi);
  panel::end_grid();
  return held;
}

}  // namespace kirari::app::play
