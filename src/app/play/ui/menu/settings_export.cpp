// L'onglet Export (settings_export.h) : tailles et codecs proposés, vérification du fichier de sortie,
// chaîne et encodage, puis l'onglet.
#include "app/play/ui/menu/settings_export.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <system_error>

#include <imgui.h>

#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_chain_tabs.h"
#include "app/play/ui/text_fit.h"
#include "app/play/ui/visible_error.h"
#include "core/utf8_path.h"
#include "export/container.h"

namespace kirari::app::play {

using panel::kWarn;
using panel::note;
using panel::section;

namespace {

// --- Tailles et codecs ---

// Au-delà, l'arrondi du MKV à la milliseconde se voit dans les écarts entre images.
constexpr int kExactRateFps = 100;

constexpr std::array<int, 6> kHeights{kExportChainHeight, kExportSourceHeight, 720, 1080, 1440, 2160};

std::string height_label(int height, ExportSize chain, ExportSize source) {
  const ExportSize size = export_size(chain, source, height);
  if (height == kExportChainHeight)
    return i18n::tr_format("Playback output · {}x{}", size.width, size.height);
  if (height == kExportSourceHeight) return i18n::tr_format("Source · {}x{}", size.width, size.height);
  return std::format("{}p · {}x{}", height, size.width, size.height);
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

// --- Fichier de sortie ---

void copy_path(std::array<char, 4096>& to, const std::string& text) {
  copy_text(to, text);
}

// Ce qui empêche d'exporter vers ce fichier, ou rien.
std::string path_problem(const std::filesystem::path& output, const std::filesystem::path& source,
                         exporter::Codec codec) {
  std::error_code error;
  if (output.empty()) return i18n::tr("Choose the output file.");
  const std::optional<exporter::Container> container = exporter::container_of(output);
  if (!container) return i18n::tr("The output is an MKV, MP4 or MOV: its name ends in .mkv, .mp4 or .mov.");
  if (!exporter::carries(*container, codec)) return i18n::tr("FFV1 does not fit in a MOV: use .mkv or .mp4.");
  if (!std::filesystem::is_directory(output.parent_path(), error))
    return i18n::tr("This folder does not exist.");
  if (std::filesystem::equivalent(output, source, error))
    return i18n::tr("This file is the video being played.");
  return {};
}

// Le verdict sur le chemin de sortie, recalculé au plus une fois par seconde ou quand il change.
const ExportDraft::PathCheck& checked_path(ExportDraft& draft, const std::filesystem::path& output,
                                           const std::filesystem::path& source, exporter::Codec codec) {
  ExportDraft::PathCheck& seen = draft.check;
  const auto now = std::chrono::steady_clock::now();
  if (!seen.valid || seen.output != output || seen.source != source || seen.codec != codec ||
      now - seen.at >= std::chrono::seconds(1)) {
    std::error_code error;
    seen.output = output;
    seen.source = source;
    seen.codec = codec;
    seen.problem = path_problem(output, source, codec);
    seen.exists = seen.problem.empty() && std::filesystem::exists(output, error);
    seen.at = now;
    seen.valid = true;
  }
  return seen;
}

// --- Chaîne et encodage ---

// Un en-tête repliable neutre : l'accent plein le rendait plus voyant que le bouton Exporter.
bool neutral_header(const char* label) {
  ImGui::PushStyleColor(ImGuiCol_Header, theme::kRaised);
  ImGui::PushStyleColor(ImGuiCol_HeaderHovered, theme::kRaisedHover);
  ImGui::PushStyleColor(ImGuiCol_HeaderActive, theme::kRaisedActive);
  const bool open = ImGui::CollapsingHeader(label);
  ImGui::PopStyleColor(3);
  return open;
}

// La chaîne de l'export : les onglets Agrandissement et Interpolation, sans les limites de l'écran.
void chain_headers(ExportJob& job, const SettingsChoices& choices) {
  SettingsChoices chain_choices = choices;
  chain_choices.display_hz = 0.0;
  chain_choices.slow_networks = false;  // l'export n'a pas à tenir la lecture
  if (neutral_header(i18n::tr("Upscaling"))) {
    ImGui::PushID("export-image");
    image_tab(job.chain, chain_choices);
    upscale_advanced(job.chain, chain_choices);
    panel::end_group();  // l'encadré ouvert est une fenêtre fille : il se ferme avant le PopID
    ImGui::PopID();
  }
  if (neutral_header(i18n::tr("Interpolation"))) {
    ImGui::PushID("export-fluidity");
    fluidity_tab(job.chain, chain_choices, true);
    motion_advanced(job.chain, chain_choices, true);
    panel::end_group();
    ImGui::PopID();
  }
}

const char* range_label(ExportRange range) {
  switch (range) {
    case ExportRange::Auto:
      return i18n::tr("Auto");
    case ExportRange::Hdr10:
      return i18n::tr("HDR10");
    case ExportRange::Sdr:
      return i18n::tr("SDR");
  }
  return "";
}

// Le grade HDR anime du fichier, réglé ici à part de la lecture, et le format qui le porte.
void grade_section(ExportJob& job, bool source_hdr) {
  section(i18n::tr("HDR anime grade"));
  ImGui::BeginDisabled(source_hdr);
  ImGui::Checkbox(i18n::tr("Grade the export"), &job.chain.grade);
  ImGui::BeginDisabled(!job.chain.grade);
  if (panel::combo(i18n::tr("Dynamic range"), range_label(job.range))) {
    for (int i = 0; i < kExportRangeCount; ++i) {
      const auto range = static_cast<ExportRange>(i);
      ImGui::BeginDisabled(!export_range_allowed(range, job.codec));
      if (panel::option(range_label(range), range == job.range)) job.range = range;
      ImGui::EndDisabled();
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (source_hdr) {
    note(i18n::tr("The source is already HDR: it is exported as is, without the grade."));
    return;
  }
  if (!job.chain.grade) {
    note(
        i18n::tr("Without the grade the file keeps the picture of the chain, in the source's colors (SDR)."));
    return;
  }
  // H.264 n'a que 8 bits : le PQ y ferait des paliers, l'export y sort toujours en SDR.
  if (!export_range_allowed(job.range, job.codec) ||
      (job.range == ExportRange::Auto && job.codec == exporter::Codec::H264)) {
    note(i18n::tr("H.264 has 8 bits, too few for HDR10 without banding: the graded file comes out in SDR."));
    return;
  }
  note(
      job.range == ExportRange::Sdr
          ? i18n::tr("Graded SDR (BT.709), like playback on an SDR screen: plays everywhere.")
          : i18n::tr("HDR10 (PQ, BT.2020, 1000 nits): needs an HDR screen; SDR screens show it dim or washed "
                     "out."));
}

// Le codec, la qualité et la cadence fixe du fichier exporté.
void encoding_section(ExportJob& job, double source_fps) {
  section(i18n::tr("Encoding"));
  if (panel::combo(i18n::tr("Codec"), codec_label(job.codec))) {
    for (int i = 0; i < exporter::kCodecCount; ++i) {
      const auto codec = static_cast<exporter::Codec>(i);
      if (panel::option(codec_label(codec), codec == job.codec)) job.codec = codec;
    }
    ImGui::EndCombo();
  }
  note(codec_note(job.codec));
  ImGui::BeginDisabled(job.codec == exporter::Codec::Lossless);
  if (panel::combo(i18n::tr("Quality"), quality_label(job.quality))) {
    for (int i = 0; i < exporter::kQualityCount; ++i) {
      const auto quality = static_cast<exporter::Quality>(i);
      if (panel::option(quality_label(quality), quality == job.quality)) job.quality = quality;
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  if (job.codec != exporter::Codec::Lossless)
    note(i18n::tr(
        "Very high aims for a picture identical to playback; High and Standard make smaller files."));
  // Sans interpolation, chaque image source sort telle quelle : la cadence est fixe de toute façon.
  const Factor exported = export_factor(job.chain, source_fps);
  ImGui::BeginDisabled(exported.num <= exported.den);
  ImGui::Checkbox(i18n::tr("Constant frame rate"), &job.constant_rate);
  ImGui::EndDisabled();
  note(job.constant_rate ? i18n::tr("At scene cuts and held drawings the previous frame repeats, so the file "
                                    "keeps a constant frame rate any editor reads.")
                         : i18n::tr("Frames the chain does not interpolate are left out: variable frame "
                                    "rate, a bit smaller, fine in players."));
}

}  // namespace

// --- L'onglet ---

void export_experimental_note() {
  note(i18n::tr("The export is not finished yet: a file can come out wrong or the export can stop."));
  panel::badge(i18n::tr("Experimental"), panel::kExperimental);
}

namespace {

// Au-delà de 60 i/s, bien des téléviseurs et téléphones refusent ou saccadent.
void rate_warning(media::Rational rate) {
  if (rate.den <= 0 || rate.num <= 60 * rate.den) return;
  ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
  panel::wrapped(i18n::tr_format("{:.0f} fps: many TVs and phones refuse or stutter above 60.",
                                 static_cast<double>(rate.num) / rate.den)
                     .c_str());
  ImGui::PopStyleColor();
}

}  // namespace

void export_button(ExportDraft& draft, std::vector<Input>& actions) {
  if (!draft.ready) return;
  const ExportDraft::Ready& ready = *draft.ready;
  ImGui::BeginDisabled(ready.blocked);
  // Un fichier existant n'est remplacé que sur un bouton qui le dit (P3.92).
  if (ImGui::Button(ready.replace ? i18n::tr("Replace the file and export") : i18n::tr("Start export"))) {
    actions.emplace_back(StartExport{.job = ready.job});
  }
  ImGui::EndDisabled();
}

void export_tab(ExportDraft& draft, const PlaySettings& running, const SettingsChoices& choices) {
  draft.ready.reset();
  if (choices.source_file.empty()) {  // l'écran d'accueil : aucune vidéo à exporter
    note(i18n::tr("Open a video: the export uses its settings and is named next to it."));
    return;
  }
  ExportJob& job = draft.job;
  // Une autre vidéo (glisser-déposer, fichier suivant) : la chaîne, le nom proposé et un chemin
  // saisi pour la précédente ne valent plus.
  if (draft.source != choices.source_file) {
    draft.source = choices.source_file;
    draft.chain_set = false;
    draft.path_edited = false;
    draft.named_for.clear();
  }
  if (!draft.chain_set) {
    job.chain = running;
    draft.chain_set = true;
  }
  const ExportSize source{.width = choices.source_width, .height = choices.source_height};
  const ExportSize chain = chain_output(job.chain, source.width, source.height);

  // La taille et l'encodage côte à côte, comme chez Dolphin, puis le fichier et son bouton ; la chaîne,
  // réglée comme la lecture par défaut, passe dans l'Avancé.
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
    ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
    panel::wrapped(visible_error(*size_problem).c_str());
    ImGui::PopStyleColor();
  } else if (size.height > chain.height) {
    note(
        i18n::tr("Above the playback output, libplacebo scales further (EWA Lanczos): a bigger file, no more "
                 "detail."));
  } else if (size.height < chain.height) {
    note(i18n::tr("Below the playback output, libplacebo scales down with its best filter (EWA Lanczos)."));
  }

  // Le grade sous la taille, dans la même colonne : l'encodage, plus haut, tient seul l'autre.
  grade_section(job, choices.source_hdr);
  panel::next_box();
  encoding_section(job, choices.source_fps);

  panel::end_boxes();
  section(i18n::tr("File"));
  const media::Rational rate = export_rate(choices.source_rate, export_factor(job.chain, choices.source_fps));
  rate_warning(rate);
  const std::string named = std::format("{}x{} {}/{}", size.width, size.height, rate.num, rate.den);
  if (!draft.path_edited && named != draft.named_for && !choices.source_file.empty()) {
    copy_path(draft.path, core::to_utf8(default_export_path(choices.source_file, size, rate)));
    draft.named_for = named;
  }
  // Un champ sur toute la largeur, son bouton à droite : le titre de l'encadré dit ce que c'est.
  const ImGuiStyle& style = ImGui::GetStyle();
  ImGui::SetNextItemWidth(-(ImGui::CalcTextSize(i18n::tr("Suggested name")).x + 2.0F * style.FramePadding.x +
                            style.ItemSpacing.x));
  if (ImGui::InputText("##fichier", draft.path.data(), draft.path.size())) draft.path_edited = true;
  ImGui::SameLine();
  if (ImGui::Button(i18n::tr("Suggested name"))) {
    draft.path_edited = false;
    draft.named_for.clear();
  }
  // P3.92 : un nom seul, ou un chemin relatif, se lit depuis le dossier de la source.
  std::filesystem::path output = core::path_from_utf8(draft.path.data());
  if (!output.empty() && output.is_relative()) output = choices.source_file.parent_path() / output;
  const ExportDraft::PathCheck& seen = checked_path(draft, output, choices.source_file, job.codec);
  const std::string& problem = seen.problem;
  const exporter::Container container =
      exporter::container_of(output).value_or(exporter::Container::Matroska);
  if (!problem.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
    panel::wrapped(problem.c_str());
    ImGui::PopStyleColor();
  } else if (seen.exists) {
    note(i18n::tr("This file exists: it is replaced only when the export succeeds."));
  }
  if (container == exporter::Container::Matroska) {
    note(
        i18n::tr("Audio, subtitles, fonts and chapters are copied as is. Playback stops during the export; "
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
  ExportJob start = job;
  start.output = output;
  draft.ready = ExportDraft::Ready{.job = std::move(start),
                                   .replace = seen.exists,
                                   .blocked = !problem.empty() || size_problem.has_value()};

  panel::advanced_header();
  if (ImGui::Button(i18n::tr("Use the playback settings"))) job.chain = running;
  note(i18n::tr("Same engines and settings as playback, with no skipped frame."));
  chain_headers(job, choices);
}

}  // namespace kirari::app::play
