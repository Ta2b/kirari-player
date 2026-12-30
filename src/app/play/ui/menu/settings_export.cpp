// The Export tab (settings_export.h): sizes and codecs offered, output file check, chain and encoding, then
// the tab.
#include "app/play/ui/menu/settings_export.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

#include <imgui.h>

#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_chain_tabs.h"
#include "app/play/ui/screen_frame.h"
#include "app/play/ui/text_fit.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/source_fit.h"
#include "core/utf8_path.h"
#include "export/container.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

namespace {

// --- Sizes and codecs ---

// Beyond this, the MKV's rounding to the millisecond shows in the gaps between frames.
constexpr int kExactRateFps = 100;

constexpr std::array<int, 6> kHeights{kExportChainHeight, kExportSourceHeight, 720, 1080, 1440, 2160};

std::string height_label(int height, ExportSize chain, ExportSize source) {
  const ExportSize size = export_size(chain, source, height);
  if (height == kExportChainHeight)
    return i18n::tr_format("Playback output · {}x{}", size.width, size.height);
  if (height == kExportSourceHeight) return i18n::tr_format("Source · {}x{}", size.width, size.height);
  return std::format("{}p · {}x{}", height, size.width, size.height);
}

// What will be missing or wrong in the file, in the menu's warning colour.
void warning(const std::string& text) {
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
  panel::wrapped(text.c_str());
  ImGui::PopStyleColor();
}

const char* codec_note(exporter::Codec codec) {
  switch (codec) {
    case exporter::Codec::Hevc:
      return i18n::tr("HEVC 10-bit: plays almost everywhere, encoded by the GPU.");
    case exporter::Codec::Av1:
      return i18n::tr(
          "AV1 10-bit: smaller at equal quality; encoded by the GPU (RTX 40/50, Radeon RX 7000/9000, Intel "
          "Arc), otherwise by the CPU, more slowly.");
    case exporter::Codec::H264:
      return i18n::tr("H.264 8-bit: for older players; gradients are coarser.");
    case exporter::Codec::Lossless:
      return i18n::tr("FFV1 lossless, 4:2:0 10-bit, encoded by the CPU: very large files, for editing.");
  }
  return "";
}

// --- Output file ---

void copy_path(std::array<char, 4096>& to, const std::string& text) {
  copy_text(to, text);
}

// What the name alone says against this output, or nothing.
std::string name_problem(const std::filesystem::path& output, exporter::Codec codec) {
  if (output.empty()) return i18n::tr("Choose the output file.");
  const std::optional<exporter::Container> container = exporter::container_of(output);
  if (!container) return i18n::tr("The output is an MKV, MP4 or MOV: its name ends in .mkv, .mp4 or .mov.");
  if (!exporter::carries(*container, codec)) return i18n::tr("FFV1 does not fit in a MOV: use .mkv or .mp4.");
  return {};
}

std::string disk_problem(OutputState state) {
  switch (state) {
    case OutputState::New:
    case OutputState::Exists:
      break;
    case OutputState::NoFolder:
      return i18n::tr("This folder does not exist.");
    case OutputState::Source:
      return i18n::tr("This file is the video being played.");
    case OutputState::Fat32:
      return i18n::tr(
          "This drive is FAT32: a file there stops at 4 GiB, too small for an export. Choose a "
          "folder on an NTFS, exFAT or ext4 drive.");
  }
  return {};
}

// The last verdict on the output file, under its field.
void output_note(const ExportDraft& draft, bool checked) {
  if (!draft.problem.empty()) {
    warning(draft.problem);
  } else if (draft.exists) {
    note(i18n::tr("This file exists: it is replaced only when the export succeeds."));
  } else if (!checked && (draft.naming.slow() || draft.disk.slow())) {
    note(i18n::tr("Waiting for the folder…"));
  }
}

// A disk that takes long: the last verdict no longer holds, and a silent one is said.
template <class Asked>
void say_waiting(ExportDraft& draft, const Asked& disk) {
  if (!disk.slow() && !disk.silent()) return;
  draft.problem = disk.silent() ? i18n::tr("The folder does not answer") : "";
  draft.exists = false;
}

// The verdict on the output file, its name first, then what the disk says of it, asked again once per second.
// False as long as the disk has not answered: nothing starts before.
bool check_output(ExportDraft& draft, const std::filesystem::path& output,
                  const std::filesystem::path& source, exporter::Codec codec) {
  if (std::string problem = name_problem(output, codec); !problem.empty()) {
    draft.problem = std::move(problem);
    draft.exists = false;
    return true;
  }
  const OutputState* state = draft.disk.follow({.output = output, .source = source}, std::chrono::seconds(1));
  if (state != nullptr) {
    draft.problem = disk_problem(*state);
    draft.exists = *state == OutputState::Exists;
    return true;
  }
  say_waiting(draft, draft.disk);
  return false;
}

// The proposed name follows the size and the frame rate until the user writes one. False as long as the
// video's folder has not said which names are taken.
bool propose_name(ExportDraft& draft, const NameQuestion& asked) {
  const std::string named =
      std::format("{}x{} {}/{}", asked.size.width, asked.size.height, asked.rate.num, asked.rate.den);
  if (draft.path_edited || named == draft.named_for) return true;
  const std::filesystem::path* name = draft.naming.follow(asked);
  if (name == nullptr) {
    say_waiting(draft, draft.naming);
    return false;
  }
  copy_path(draft.path, core::to_utf8(*name));
  draft.named_for = named;
  return true;
}

// --- Chain and encoding ---

// A folded part of the page, as wide as its boxes: ImGui's own header goes past them on both sides. Neutral:
// in the accent, it was more striking than the Export button.
bool fold(const char* label) {
  const float u = theme::unit();
  const bool rows = panel::wants_rows();
  const ImGuiID id = ImGui::GetID(label);
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const ImVec2 size{std::max(ImGui::GetContentRegionAvail().x, 1.0F),
                    std::max((rows ? theme::look().row_least : 32.0F) * u, ImGui::GetFrameHeight())};
  bool open = ImGui::TreeNodeGetOpen(id);
  if (ImGui::InvisibleButton(label, size, ImGuiButtonFlags_EnableNav)) {
    open = !open;
    ImGui::TreeNodeSetOpen(id, open);
  }
  const theme::Palette& c = theme::colors();
  const float round = (rows ? theme::look().group_round : 6.0F) * u;
  const ImVec2 end{at.x + size.x, at.y + size.y};
  // The ground of a group, where the theme gives them one.
  const ImVec4 rest = rows && c.surface.w > 0.02F ? c.surface : c.raised;
  ImDrawList* list = ImGui::GetWindowDrawList();
  list->AddRectFilled(at, end, ImGui::GetColorU32(ImGui::IsItemHovered() ? c.raised_hover : rest), round);
  if (theme::look().group_edge > 0.0F)
    list->AddRect(at, end, ImGui::GetColorU32(c.line), round, ImDrawFlags_None, theme::look().group_edge * u);
  // The arrow points down once open.
  const ImVec2 middle{at.x + 18.0F * u, at.y + size.y * 0.5F};
  const float half = 4.5F * u;
  const ImVec2 from = open ? ImVec2(-half, -half * 0.5F) : ImVec2(-half * 0.5F, -half);
  const ImVec2 tip = open ? ImVec2(0.0F, half * 0.5F) : ImVec2(half * 0.5F, 0.0F);
  const ImVec2 to = open ? ImVec2(half, -half * 0.5F) : ImVec2(-half * 0.5F, half);
  for (const ImVec2 point : {from, tip, to}) list->PathLineTo({middle.x + point.x, middle.y + point.y});
  list->PathStroke(ImGui::GetColorU32(ImGuiCol_Text), 1.6F * u);
  list->AddText({at.x + 34.0F * u, at.y + std::floor((size.y - ImGui::GetFontSize()) * 0.5F)},
                ImGui::GetColorU32(ImGuiCol_Text), label);
  return open;
}

// The export's chain: the Upscaling and Interpolation tabs, without the screen's limits. The choices are only
// copied when a header is open (both are folded by default), and the tips do not promise a reload.
void chain_headers(ExportJob& job, const SettingsChoices& choices) {
  std::optional<SettingsChoices> chain_choices;
  const auto unbound = [&]() -> const SettingsChoices& {
    if (!chain_choices) {
      chain_choices = choices;
      chain_choices->display_hz = 0.0;
      chain_choices->slow_networks = false;  // the export does not have to keep up with playback
    }
    return *chain_choices;
  };
  panel::state().exporting = true;
  if (fold(i18n::tr("Upscaling"))) {
    ImGui::PushID("export-image");
    image_tab(job.chain, unbound());
    upscale_advanced(job.chain, unbound());
    panel::end_group();  // the open box is a child window: it closes before PopID
    ImGui::PopID();
  }
  if (fold(i18n::tr("Interpolation"))) {
    ImGui::PushID("export-fluidity");
    fluidity_tab(job.chain, unbound(), true);
    motion_advanced(job.chain, unbound(), true);
    panel::end_group();
    ImGui::PopID();
  }
  panel::state().exporting = false;
}

// Playback grades each source frame before the warp; the export grades each output frame, interpolated ones
// included (Grade::Target::Yuv, docs/anime-hdr.md). The gap on interpolated frames is not measured.
void grade_order_note(const ExportJob& job) {
  const Factor factor = export_factor(job.chain);
  if (factor.num <= factor.den) return;
  note(
      i18n::tr("The export grades the interpolated frames themselves, playback grades before interpolating: "
               "highlights on interpolated frames can differ slightly (not measured)."));
}

// The file's anime HDR grade, set here apart from playback, and the format that carries it.
void grade_section(ExportJob& job, bool source_hdr) {
  section(i18n::tr("HDR anime grade"));
  ImGui::BeginDisabled(source_hdr);
  panel::checkbox(i18n::tr("Grade the export"), &job.chain.grade);
  ImGui::BeginDisabled(!job.chain.grade);
  // H.264 only has 8 bits: HDR10 cannot be taken with it.
  std::array<panel::Option<ExportRange>, kExportRangeCount> ranges{{
      {.value = ExportRange::Auto, .name = i18n::tr("Auto")},
      {.value = ExportRange::Hdr10, .name = i18n::tr("HDR10")},
      {.value = ExportRange::Sdr, .name = i18n::tr("SDR")},
  }};
  for (auto& range : ranges) range.offered = export_range_allowed(range.value, job.codec);
  panel::choice(i18n::tr("Dynamic range"), job.range, ExportRange(job.range),
                std::span<const panel::Option<ExportRange>>(ranges), {});
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (source_hdr) {
    note(i18n::tr("The source is already HDR: it is exported as is, without the grade."));
    if (export_banding(source_hdr, job.codec))
      warning(
          i18n::tr("H.264 has 8 bits, too few for HDR: gradients will show banding. HEVC and AV1 keep 10."));
    return;
  }
  if (!job.chain.grade) {
    note(
        i18n::tr("Without the grade the file keeps the picture of the chain, in the source's colors (SDR)."));
    return;
  }
  // H.264 only has 8 bits: PQ would make steps there, the export always comes out in SDR in it.
  if (!export_range_allowed(job.range, job.codec) ||
      (job.range == ExportRange::Auto && job.codec == exporter::Codec::H264)) {
    note(i18n::tr("H.264 has 8 bits, too few for HDR10 without banding: the graded file comes out in SDR."));
  } else {
    note(job.range == ExportRange::Sdr
             ? i18n::tr("Graded SDR (BT.709), like playback on an SDR screen: plays everywhere.")
             : i18n::tr("HDR10 (PQ, BT.2020, 1000 nits): needs an HDR screen; SDR screens show it dim or "
                        "washed out."));
  }
  grade_order_note(job);
}

// What the file does not take from playback. The flash limiter only runs on screen (docs/flash-limiter.md).
// The playback's audio delay compensates the latency of this output device (Sound tab, kept per device):
// the file plays on other devices, so it goes in only when asked. The subtitles' corrects the video: it goes
// in unless refused. An external subtitle file is not muxed.
void playback_differences(ExportJob& job, const PlaySettings& running, const SettingsChoices& choices,
                          const std::string& left_out) {
  note(i18n::tr("The flash limiter does not apply to the file: its flashes stay as in the source."));
  if (!choices.subtitle_file.empty())
    note(i18n::tr("The subtitle file shown in playback is a separate file: the export does not include it."));
  if (running.subtitle_delay_ms != 0 && choices.subtitle_in_video && !left_out.contains("subtitles")) {
    const std::string label =
        i18n::tr_format("Shift the subtitles as in playback ({} ms)", running.subtitle_delay_ms);
    panel::checkbox((label + "##subtitle-delay").c_str(), &job.subtitle_delay);
    note(i18n::tr("Only the subtitle track chosen in playback is shifted."));
  }
  if (running.audio_delay_ms == 0) return;
  const std::string label =
      i18n::tr_format("Shift the audio by the playback delay ({} ms)", running.audio_delay_ms);
  panel::checkbox((label + "##audio-delay").c_str(), &job.audio_delay);
  note(
      i18n::tr("This delay compensates your current speakers or headphones: other devices play the file "
               "out of sync if it is applied."));
}

// The tracks the file will not hold, said while another container can still be chosen, not after hours.
void left_out_note(const std::string& tracks) {
  if (!tracks.empty()) warning(i18n::tr_format("Tracks of the video the file will not contain: {}", tracks));
}

// The codec, the quality and the fixed frame rate of the exported file.
void encoding_section(ExportJob& job, double source_fps) {
  section(i18n::tr("Encoding"));
  const std::array<panel::Option<exporter::Codec>, exporter::kCodecCount> codecs{{
      {exporter::Codec::Hevc, "HEVC", codec_note(exporter::Codec::Hevc)},
      {exporter::Codec::Av1, "AV1", codec_note(exporter::Codec::Av1)},
      {exporter::Codec::H264, "H.264", codec_note(exporter::Codec::H264)},
      {exporter::Codec::Lossless, "FFV1", codec_note(exporter::Codec::Lossless)},
  }};
  panel::choice(i18n::tr("Codec"), job.codec, exporter::Codec(job.codec), std::span(codecs), {});
  note(codec_note(job.codec));
  const std::array<panel::Option<exporter::Quality>, exporter::kQualityCount> qualities{{
      {exporter::Quality::VeryHigh, i18n::tr("Very high##quality")},
      {exporter::Quality::High, i18n::tr("High##quality")},
      {exporter::Quality::Standard, i18n::tr("Standard")},
  }};
  panel::choice(i18n::tr("Quality"), job.quality, exporter::Quality(job.quality), std::span(qualities),
                {.unavailable = panel::unless(job.codec != exporter::Codec::Lossless,
                                              i18n::tr("this codec loses nothing"))});
  if (job.codec != exporter::Codec::Lossless)
    note(i18n::tr(
        "Very high aims for a picture identical to playback; High and Standard make smaller files."));
  // Without interpolation, each source frame comes out as it is: the frame rate is fixed anyway.
  const Factor exported = export_factor(job.chain, source_fps);
  ImGui::BeginDisabled(exported.num <= exported.den);
  panel::checkbox(i18n::tr("Constant frame rate"), &job.constant_rate);
  ImGui::EndDisabled();
  note(job.constant_rate ? i18n::tr("At scene cuts and held drawings the previous frame repeats, so the file "
                                    "keeps a constant frame rate any editor reads.")
                         : i18n::tr("Frames the chain does not interpolate are left out: variable frame "
                                    "rate, a bit smaller, fine in players."));
}

}  // namespace

std::filesystem::path proposed_name(const NameQuestion& asked) {
  return default_export_path(asked.source, asked.size, asked.rate);
}

OutputState output_state(const OutputQuestion& asked) {
  std::error_code error;
  if (!std::filesystem::is_directory(asked.output.parent_path(), error)) return OutputState::NoFolder;
  if (std::filesystem::equivalent(asked.output, asked.source, error)) return OutputState::Source;
  // The export would stop at 4 GiB, after tens of minutes: refused before it starts.
  if (on_fat32(asked.output.parent_path())) return OutputState::Fat32;
  return std::filesystem::exists(asked.output, error) ? OutputState::Exists : OutputState::New;
}

// --- The tab ---

void export_experimental_note() {
  if (!panel::wants_rows()) ImGui::Dummy({0.0F, ImGui::GetFontSize() * 0.3F});  // no row of tabs above it
  {
    const panel::PageInset inset;
    panel::badge_here(i18n::tr("Experimental"), theme::colors().warn);
  }
  note(i18n::tr("The export is not finished yet: a file can come out wrong or the export can stop."));
}

namespace {

// Beyond 60 fps, many TVs and phones refuse or stutter.
void rate_warning(media::Rational rate) {
  if (rate.den <= 0 || rate.num <= 60 * rate.den) return;
  warning(i18n::tr_format("{:.0f} fps: many TVs and phones refuse or stutter above 60.",
                          static_cast<double>(rate.num) / rate.den));
}

}  // namespace

const char* export_button_label(const ExportDraft& draft) {
  return draft.ready && draft.ready->replace ? i18n::tr("Replace the file and export")
                                             : i18n::tr("Start export");
}

void export_button(ExportDraft& draft, std::vector<Input>& actions) {
  if (!draft.ready) return;
  const ExportDraft::Ready& ready = *draft.ready;
  ImGui::BeginDisabled(ready.blocked);
  if (accent_button(export_button_label(draft), {0.0F, 0.0F}))
    actions.emplace_back(StartExport{.job = ready.job});
  ImGui::EndDisabled();
}

void follow_playback(ExportDraft& draft, const PlaySettings& running) {
  if (!draft.chain_set || (draft.job.chain == draft.taken && running != draft.taken)) {
    draft.job.chain = running;
    draft.taken = running;
    draft.chain_set = true;
  }
}

void export_tab(ExportDraft& draft, const PlaySettings& running, const SettingsChoices& choices) {
  draft.ready.reset();
  if (choices.source_file.empty()) {  // the home screen: no video to export
    note(i18n::tr("Open a video: the export uses its settings and is named next to it."));
    return;
  }
  ExportJob& job = draft.job;
  // Another video (drag and drop, next file): the chain, the proposed name and a path entered for the
  // previous one no longer hold.
  if (draft.source != choices.source_file) {
    draft.source = choices.source_file;
    draft.chain_set = false;
    draft.path_edited = false;
    draft.named_for.clear();
    draft.naming.forget();
  }
  follow_playback(draft, running);
  const ExportSize source{.width = choices.source_width, .height = choices.source_height};
  const ExportSize chain =
      chain_output(fit_upscaling(job.chain, choices.source_hdr), source.width, source.height);

  // The size and the encoding side by side, as in Dolphin, then the file and its button; the chain, set like
  // playback by default, goes into Advanced.
  if (!panel::begin_boxes()) return;
  panel::next_box();
  section(i18n::tr("Resolution"));
  if (panel::combo(i18n::tr("Size"), height_label(job.height, chain, source).c_str())) {
    for (const int height : kHeights) {
      if (panel::option(height_label(height, chain, source).c_str(), height == job.height))
        job.height = height;
    }
    ImGui::EndCombo();
  }
  const ExportSize size = export_size(chain, source, job.height);
  auto size_problem = export_source_problem(source);
  if (!size_problem) size_problem = export_size_problem(size);
  if (size_problem) {
    warning(visible_error(*size_problem));
  } else if (size.height > chain.height) {
    note(
        i18n::tr("Above the playback output, libplacebo scales further (EWA Lanczos): a bigger file, no more "
                 "detail."));
  } else if (size.height < chain.height) {
    note(i18n::tr("Below the playback output, libplacebo scales down with its best filter (EWA Lanczos)."));
  }

  // The grade under the size, in the same column: the encoding, higher up, holds the other one on its own.
  grade_section(job, choices.source_hdr);
  panel::next_box();
  encoding_section(job, choices.source_fps);

  panel::end_boxes();
  section(i18n::tr("File"));
  const media::Rational rate = export_rate(choices.source_rate, export_factor(job.chain, choices.source_fps));
  rate_warning(rate);
  const bool named = propose_name(draft, {.source = choices.source_file, .size = size, .rate = rate});
  // A field over the whole width, its button on the right: the box's title says what it is.
  ImGui::SetNextItemWidth(
      -(panel::button_width(i18n::tr("Suggested name")) + ImGui::GetStyle().ItemSpacing.x));
  if (ImGui::InputText("##file", draft.path.data(), draft.path.size())) draft.path_edited = true;
  ImGui::SameLine();
  if (panel::button(i18n::tr("Suggested name"))) {
    draft.path_edited = false;
    draft.named_for.clear();
    draft.naming.forget();  // a file may have taken the name since
  }
  // A name alone, or a relative path, is read from the source's folder.
  std::filesystem::path output = core::path_from_utf8(draft.path.data());
  if (!output.empty() && output.is_relative()) output = choices.source_file.parent_path() / output;
  const bool checked = named && check_output(draft, output, choices.source_file, job.codec);
  const exporter::Container container =
      exporter::container_of(output).value_or(exporter::Container::Matroska);
  output_note(draft, checked);
  if (container == exporter::Container::Matroska) {
    note(i18n::tr(
        "Audio, subtitles, fonts and chapters are copied without loss. Playback stops during the export; "
        "Esc cancels."));
    if (rate.den > 0 && rate.num >= kExactRateFps * rate.den)
      note(
          i18n::tr("At this frame rate MKV rounds frames to the millisecond; .mp4 or .mov keeps exact times "
                   "but drops subtitles and fonts."));
  } else {
    note(
        i18n::tr("MP4 and MOV keep exact frame times, chapters and compatible audio, but no subtitles or "
                 "fonts. Use .mkv to keep everything. Esc cancels."));
  }
  const std::string& left_out = choices.export_left_out.at(static_cast<std::size_t>(container));
  left_out_note(left_out);
  playback_differences(job, running, choices, left_out);
  ExportJob start = job;
  start.output = output;
  draft.ready = ExportDraft::Ready{.job = std::move(start),
                                   .replace = draft.exists,
                                   .blocked = !checked || !draft.problem.empty() || size_problem.has_value()};

  panel::advanced_header();
  section(i18n::tr("Picture chain"));
  if (panel::button(i18n::tr("Use the playback settings"))) draft.taken = job.chain = running;
  note(job.chain == running ? i18n::tr("Same engines and settings as playback, with no skipped frame.")
                            : i18n::tr("The export's own settings below differ from playback's."));
  panel::end_group();
  chain_headers(job, choices);
}

}  // namespace kirari::app::play
