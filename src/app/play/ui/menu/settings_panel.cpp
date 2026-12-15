// Le menu des paramètres (settings_panel.h) : la liste des onglets, la colonne des catégories, le pied
// « Appliquer », annuler et rétablir, la place du panneau et son dessin.
#include "app/play/ui/menu/settings_panel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/menu/close_button.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_bench_results.h"
#include "app/play/ui/menu/settings_chain_tabs.h"
#include "app/play/ui/menu/settings_color_tabs.h"
#include "app/play/ui/menu/settings_engines.h"
#include "app/play/ui/menu/settings_export.h"
#include "app/play/ui/menu/settings_languages.h"
#include "app/play/ui/menu/settings_online.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_sound.h"
#include "app/play/ui/menu/settings_upscale_engine.h"
#include "app/play/ui/text_fit.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/window_motion.h"
#include "chain/plan/auto_config.h"
#include "core/engines.h"

namespace kirari::app::play {
namespace {

using panel::kWarn;

// --- Onglets et catégories ---

// Les onglets, dans l'ordre de l'écran ; les catégories se déduisent du changement de `category` (ADR 0012,
// à la manière de Dolphin) : Général, Vidéo, Audio, Langues, Export.
constexpr std::array<SettingsPage, 10> kPages{{
    {Page::Application, "General",
     "Application"},                             // langue, épisode suivant, mises à jour, lecteur par défaut
    {Page::Statistics, "General", "On screen"},  // FPS, statistiques
    {Page::Online, "General", "Online"},         // listes d'anime, génériques en ligne, Discord
    {Page::VideoGeneral, "Video", "General"},    // préréglage, sortie HDR, moteur et carte
    {Page::Upscaling, "Video", "Upscaling"},
    {Page::Interpolation, "Video", "Interpolation"},
    {Page::Image, "Video", "Image"},  // couleurs, HDR ; LUT et grade en avancé
    {Page::Audio, "Audio", "Audio"},
    {Page::Languages, "Languages", "Languages"},  // langues préférées, sous-titres
    {Page::Export, "Export", "Export"},
}};
static_assert(kPages[3].id == Page::VideoGeneral);  // l'onglet ouvert d'abord (settings_panel.h : page_)

// La catégorie d'un onglet, comptée de 0 dans l'ordre de la colonne.
int category_of(int page) {
  int category = 0;
  for (int i = 1; i <= page; ++i) {
    if (std::string_view(kPages[static_cast<std::size_t>(i)].category) !=
        kPages[static_cast<std::size_t>(i - 1)].category)
      ++category;
  }
  return category;
}

// Le premier onglet d'une catégorie.
int first_page(int category) {
  for (int i = 0; i < static_cast<int>(kPages.size()); ++i) {
    if (category_of(i) == category) return i;
  }
  return 0;
}

int category_count() {
  return category_of(static_cast<int>(kPages.size()) - 1) + 1;
}

}  // namespace

std::span<const SettingsPage> settings_pages() {
  return kPages;
}

// --- Colonne, onglets et page ---

SettingsPanel::SettingsPanel() : export_(std::make_unique<ExportDraft>()) {}
// Une connexion à une liste en cours : son état change sans entrée de l'utilisateur.
bool SettingsPanel::lists_busy() const {
  return lists_ && lists_->job && lists_->job->state().busy.has_value();
}

bool SettingsPanel::busy() const {
  // alpha_ : le panneau revient après un curseur relâché, en quelques images, même en pause.
  return open_ && ((machine_ && machine_->running()) || (sync_ && sync_->job.running()) || lists_busy() ||
                   alpha_ < 0.99F);
}

void SettingsPanel::close() {
  open_ = false;
  appear_.follow(false, host_now_us());
  if (sync_) sync_->job.cancel();
}

SettingsPanel::~SettingsPanel() = default;

// La colonne des catégories, comme celle de Dolphin : une ligne par catégorie, la choisie sur un fond
// d'accent. Elle ramène à l'onglet vu en dernier dans la catégorie.
void SettingsPanel::draw_categories(float scale) {
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const float row_height = ImGui::GetFontSize() + 16.0F * scale;
  const float row_step = row_height + 2.0F * scale;
  const int current = category_of(page_);
  const float dt = ImGui::GetIO().DeltaTime;
  // Le fond d'accent glisse d'une catégorie à l'autre, le survol s'allume et s'éteint en fondu (motion.h).
  // GetColorU32 applique l'opacité du panneau (style.Alpha) : tout s'efface avec lui à la fermeture.
  if (!std::exchange(highlight_set_, true)) highlight_.value = static_cast<float>(current);
  const float lit_row = highlight_.step(static_cast<float>(current), dt, 320.0F, 0.72F);
  hover_.resize(static_cast<std::size_t>(category_count()), 0.0F);
  const ImVec2 origin = ImGui::GetCursorScreenPos();
  const float row_width = ImGui::GetContentRegionAvail().x;
  const ImU32 accent = ImGui::GetColorU32(theme::accent_deep());
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0F, 2.0F * scale});
  // Les survols d'abord, puis le fond d'accent par-dessus, puis les textes : InvisibleButton ne dessine rien.
  std::vector<ImVec2> rows(static_cast<std::size_t>(category_count()));
  for (int category = 0; category < category_count(); ++category) {
    const auto index = static_cast<std::size_t>(category);
    rows[index] = ImGui::GetCursorScreenPos();
    ImGui::PushID(category);
    if (ImGui::InvisibleButton("##categorie", {row_width, row_height}) && category != current) {
      const int remembered = category_page_[index];
      page_ = remembered >= 0 ? remembered : first_page(category);
      select_tab_ = page_;
    }
    ImGui::PopID();
    hover_[index] =
        approach(hover_[index], ImGui::IsItemHovered() && category != current ? 1.0F : 0.0F, dt, 20.0F);
    if (hover_[index] > 0.0F)
      draw->AddRectFilled(rows[index], {rows[index].x + row_width, rows[index].y + row_height},
                          ImGui::GetColorU32(theme::with_alpha(theme::kRaised, hover_[index])), 4.0F * scale);
  }
  const ImVec2 lit{origin.x, origin.y + lit_row * row_step};
  draw->AddRectFilled(lit, {lit.x + row_width, lit.y + row_height}, accent, 4.0F * scale);
  for (int category = 0; category < category_count(); ++category) {
    const ImVec2 at = rows[static_cast<std::size_t>(category)];
    draw->AddText({at.x + 12.0F * scale, at.y + (row_height - ImGui::GetFontSize()) * 0.5F},
                  ImGui::GetColorU32(ImGuiCol_Text),
                  i18n::tr(kPages[static_cast<std::size_t>(first_page(category))].category));
  }
  ImGui::PopStyleVar();
}

// Les onglets de la catégorie en cours ; rien pour une catégorie d'un seul onglet.
void SettingsPanel::draw_tabs() {
  const int category = category_of(page_);
  const int first = first_page(category);
  int count = 0;
  for (int i = first; i < static_cast<int>(kPages.size()) && category_of(i) == category; ++i) ++count;
  if (count < 2) return;
  if (!ImGui::BeginTabBar("##onglets")) return;
  ImVec2 lit_min{};
  ImVec2 lit_max{};
  for (int i = first; i < first + count; ++i) {
    const ImGuiTabItemFlags flags = select_tab_ == i ? ImGuiTabItemFlags_SetSelected : 0;
    if (ImGui::BeginTabItem(i18n::tr(kPages[static_cast<std::size_t>(i)].name), nullptr, flags)) {
      lit_min = ImGui::GetItemRectMin();
      lit_max = ImGui::GetItemRectMax();
      if (select_tab_ < 0 || select_tab_ == i) page_ = i;
      ImGui::EndTabItem();
    }
  }
  select_tab_ = -1;
  ImGui::EndTabBar();
  // Le trait d'accent sous l'onglet choisi glisse vers le suivant ; le bout qui mène part plus vite que
  // l'autre, le trait s'étire en route puis se resserre (comme les onglets d'Android).
  if (lit_max.x <= lit_min.x) return;
  if (std::exchange(tab_category_, category) != category) {
    tab_left_ = Spring{.value = lit_min.x};
    tab_right_ = Spring{.value = lit_max.x};
  }
  const float dt = ImGui::GetIO().DeltaTime;
  const bool rightward = lit_min.x > tab_left_.value;
  const float left = tab_left_.step(lit_min.x, dt, rightward ? 170.0F : 420.0F, 0.9F);
  const float right = tab_right_.step(lit_max.x, dt, rightward ? 420.0F : 170.0F, 0.9F);
  const float unit = ImGui::GetFontSize() / 16.0F;
  const float inset = 6.0F * unit;
  ImGui::GetWindowDrawList()->AddRectFilled({left + inset, lit_max.y - 3.0F * unit},
                                            {std::max(right - inset, left + inset), lit_max.y},
                                            ImGui::GetColorU32(theme::accent()), 1.5F * unit);
}

void SettingsPanel::draw_page(const PlaySettings& running, const SettingsChoices& choices,
                              std::vector<Input>& actions, Result& result, bool& delay_held,
                              bool& sub_delay_held) {
  switch (kPages[static_cast<std::size_t>(page_)].id) {
    case Page::Application: {
      application_page(draft_, choices, updates_, system_, actions);
      panel::advanced_header();
      // Les captures et « Tout réinitialiser » côte à côte : deux encadrés courts.
      if (panel::begin_boxes()) {
        panel::next_box();
        application_advanced(draft_, screenshots_folder_);
        panel::next_box();
        if (reset_section(draft_, choices.settings_dir)) result.reopen = draft_;
        panel::end_boxes();
      }
      break;
    }
    case Page::Statistics: {
      statistics_page(draft_);
      break;
    }
    case Page::Online: {
      if (!lists_) lists_ = std::make_unique<ListsNote>();
      online_page(draft_, *lists_, choices.lists.get(), choices.settings_dir);
      break;
    }
    case Page::VideoGeneral: {
      video_general_page(draft_, choices, actions, engine_draft_);
      panel::advanced_header();
      // Une ligne de la calibration appliquée l'est tout de suite, sans « Appliquer » : c'est ce qu'on a
      // demandé. Son encadré s'empile sous l'Affichage.
      if (!machine_) machine_ = std::make_unique<MachineNote>();
      if (display_section(draft_, choices,
                          [&] { return bench_results_section(draft_, choices, *machine_, actions); }) &&
          draft_ != running)
        result.reopen = draft_;
      engines_advanced(choices, draft_.kernel_check);
      break;
    }
    case Page::Upscaling: {
      image_tab(draft_, choices);
      panel::advanced_header();
      upscale_advanced(draft_, choices);
      break;
    }
    case Page::Interpolation: {
      fluidity_tab(draft_, choices);
      panel::advanced_header();
      motion_advanced(draft_, choices);
      break;
    }
    case Page::Image: {
      image_page(draft_, choices);
      break;
    }
    case Page::Audio: {
      delay_held = sound_tab(draft_, choices);
      break;
    }
    case Page::Languages: {
      if (!sync_) sync_ = std::make_unique<SubtitleSyncNote>();
      sub_delay_held = languages_page(draft_, choices.source_file, choices.subtitle_file, *sync_);
      break;
    }
    case Page::Export: {
      export_experimental_note();
      export_tab(*export_, running, choices);
      break;
    }
  }
}

// --- Appliquer, annuler, rétablir ---

// Ce qui passe sans « Appliquer » : sans vidéo, tout sauf ce que seul un lancement prend (idle_part) ;
// pendant une vidéo, la part directe (live_part).
PlaySettings SettingsPanel::applied_now(const PlaySettings& running, const SettingsChoices& choices) const {
  if (choices.no_video) return idle_part(running, draft_);
  return live_part(running, draft_, choices.rife_loaded, choices.chain());
}

void SettingsPanel::measure_pending(const PlaySettings& running, const SettingsChoices& choices) {
  pending_text_.clear();
  pending_cost_ = ChangeCost::None;
  const Change pending =
      change_between(applied_now(running, choices), draft_, choices.rife_loaded, choices.chain());
  std::string reason;
  if (pending.cost == ChangeCost::Reopen || pending.cost == ChangeCost::Restart) {
    pending_cost_ = pending.cost;
    reason = pending.reason;
  }
  // Un autre moteur choisi dans Vidéo > Général : la vidéo se rouvre avec lui, au même endroit. Sans vidéo,
  // il passe tout de suite (draw_footer).
  if (!choices.no_video && engine_draft_ && engine_draft_ != choices.engine_in_use) {
    const std::string engine =
        i18n::tr_format("the engine changes to {} (prepared the first time for each model and size)",
                        engine_label(*engine_draft_));
    reason =
        reason.empty() ? engine + i18n::tr(" ; playback resumes at the same spot") : engine + " ; " + reason;
    if (pending_cost_ == ChangeCost::None) pending_cost_ = ChangeCost::Reopen;
  }
  if (pending_cost_ != ChangeCost::None)
    pending_text_ = i18n::tr_format("To apply: {}. Closing the panel discards these changes.", reason);
}

namespace {

// Un libellé de réglage dans un bouton : coupé à max caractères (UTF-8), avec « … ».
std::string short_label(const std::string& label, std::size_t max) {
  std::size_t chars = 0;
  for (std::size_t at = 0; at < label.size(); ++at) {
    if ((static_cast<unsigned char>(label[at]) & 0xC0U) == 0x80U) continue;
    if (++chars > max) return label.substr(0, at) + "\u2026";
  }
  return label;
}

constexpr std::size_t kUndoLabelChars = 28;

}  // namespace

void SettingsPanel::draw_undo_redo() {
  const std::string& undo = history_.undo_label();
  const std::string shown = undo.empty() ? std::string(i18n::tr("Undo"))
                                         : i18n::tr_format("Undo: {}", short_label(undo, kUndoLabelChars));
  // Ctrl+Z et Ctrl+Y (ou Ctrl+Maj+Z), hors d'un champ de texte, qui garde les siens.
  const bool typing = ImGui::GetIO().WantTextInput;
  const bool undo_key = !typing && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z);
  const bool redo_key = !typing && (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y) ||
                                    ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z));
  if (undo_key && history_.can_undo()) draft_ = history_.undo(draft_);
  if (redo_key && history_.can_redo()) draft_ = history_.redo(draft_);
  ImGui::BeginDisabled(!history_.can_undo());
  if (ImGui::Button((shown + "###annuler").c_str())) draft_ = history_.undo(draft_);
  if (!undo.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
    ImGui::SetTooltip("%s", undo.c_str());
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(!history_.can_redo());
  if (ImGui::Button(i18n::tr("Redo"))) draft_ = history_.redo(draft_);
  if (const std::string& redo = history_.redo_label();
      !redo.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
    ImGui::SetTooltip("%s", i18n::tr_format("Redo: {}", redo).c_str());
  ImGui::EndDisabled();
}

void SettingsPanel::draw_footer(const PlaySettings& running, const SettingsChoices& choices,
                                const PlaySettings& before, bool delay_held, bool sub_delay_held,
                                std::vector<Input>& actions, Result& result) {
  // Un réglage de la chaîne fait à la main : le préréglage devient Personnalisé (les valeurs restent). Avant
  // l'historique : un réglage et son passage en Personnalisé ne font qu'une entrée d'annulation (C23-05).
  if (draft_.preset != Preset::Custom && draft_.preset == before.preset &&
      preset_chain_differs(before, draft_))
    draft_.preset = Preset::Custom;
  // Annuler et rétablir : un état n'est retenu que lorsque plus aucun curseur n'est tenu (un glissement
  // compte pour un seul changement).
  if (!ImGui::IsAnyItemActive()) history_.settle(draft_, std::exchange(panel::state().changed_label, {}));
  draw_undo_redo();
  {
    const ImVec2 lo = ImGui::GetItemRectMin();
    const ImVec2 hi = ImGui::GetItemRectMax();
    const float gap = ImGui::GetStyle().ItemSpacing.x * 3.0F;
    float right = ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x;
    // Le bouton Exporter, calé à droite du pied : visible sans faire défiler la page (D16).
    if (kPages[static_cast<std::size_t>(page_)].id == Page::Export && export_->ready) {
      const char* label =
          export_->ready->replace ? i18n::tr("Replace the file and export") : i18n::tr("Start export");
      const float width = ImGui::CalcTextSize(label).x + 2.0F * ImGui::GetStyle().FramePadding.x;
      right -= width;
      ImGui::SameLine();
      ImGui::SetCursorScreenPos(ImVec2(right, lo.y));
      export_button(*export_, actions);
      right -= gap;
    }
    toast_slot_ = {.left = hi.x + gap, .top = lo.y, .right = right, .bottom = hi.y};
  }
  ImGui::PopItemWidth();

  // La part directe s'applique tout de suite ; le reste attend « Appliquer ».
  PlaySettings live = applied_now(running, choices);
  if (choices.no_video && engine_draft_) {
    if (engine_draft_ != choices.engine_in_use) actions.emplace_back(UseEngine{.id = *engine_draft_});
    engine_draft_.reset();
  }
  // Chaque délai recale le son (il reprend les blocs en file) : un glissement hacherait le son à
  // chaque image, le délai s'applique donc au relâchement (saisie au clavier comprise).
  if (delay_held) live.audio_delay_ms = running.audio_delay_ms;
  if (sub_delay_held) live.subtitle_delay_ms = running.subtitle_delay_ms;
  if (live != running) result.live = live;
  // Le bandeau est celui dont la hauteur a été réservée au début de l'image (pending_text_, C23-02). Un même
  // bandeau pour tout ce qui attend : recharger la vidéo ou relancer le lecteur, que le bouton dit.
  if (pending_text_.empty()) return;
  ImGui::Spacing();
  ImGui::Separator();
  ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
  panel::wrapped(pending_text_);
  ImGui::PopStyleColor();
  const bool restart = pending_cost_ == ChangeCost::Restart;
  if (ImGui::Button(restart ? i18n::tr("Apply (restarts the player)")
                            : i18n::tr("Apply (reloads the video)"))) {
    if (engine_draft_ && engine_draft_ != choices.engine_in_use)
      actions.emplace_back(UseEngine{.id = *engine_draft_});
    engine_draft_.reset();
    if (restart) {
      result.restart = draft_;
    } else if (draft_ != live) {
      result.reopen = draft_;
    }
  }
  ImGui::SameLine();
  if (ImGui::Button(i18n::tr("Discard changes"))) {
    draft_ = live;
    engine_draft_.reset();
  }
}

// --- Molette et place du panneau ---

void SettingsPanel::scroll_categories() {
  const ImGuiIO& io = ImGui::GetIO();
  // La molette sur la colonne passe d'une catégorie à la suivante ou à la précédente. Une catégorie par
  // geste, pas par cran : une molette libre ou un pavé tactile envoie des dizaines de crans (B23-10).
  if (ImGui::IsWindowHovered() && io.MouseWheel != 0.0F && !wheel_locked_) {
    if (wheel_ * io.MouseWheel < 0.0F) wheel_ = 0.0F;  // le sens a changé : un nouveau geste
    wheel_ += io.MouseWheel;
    if (std::abs(wheel_) >= 1.0F) {
      const int step = wheel_ < 0.0F ? 1 : -1;
      const int category = std::clamp(category_of(page_) + step, 0, category_count() - 1);
      const int remembered = category_page_[static_cast<std::size_t>(category)];
      page_ = remembered >= 0 ? remembered : first_page(category);
      select_tab_ = page_;
      wheel_ = 0.0F;
      wheel_idle_s_ = 0.0F;
      wheel_locked_ = true;
    }
  }
  if (wheel_locked_) {
    // Le geste dure tant que la molette tourne ; un court calme le termine.
    wheel_idle_s_ += io.DeltaTime;
    if (io.MouseWheel != 0.0F) wheel_idle_s_ = 0.0F;
    if (wheel_idle_s_ > 0.35F) wheel_locked_ = false;
  }
}

int SettingsPanel::place(float scale, PanelBackdrop backdrop) {
  // Pendant une vidéo, le panneau se déplace par son titre et se redimensionne par tous ses bords, dans la
  // fenêtre moins une marge. Sa place, en parts de la fenêtre (panel_size.h), revient à chaque ouverture et
  // suit la fenêtre quand elle change de taille. La première fois : à droite, sous le titre, au-dessus de la
  // barre de lecture. Sans vidéo : une place fixe à droite, qui laisse à gauche celle de la carte de l'écran
  // (home_view.cpp : 420 points au moins), et la place choisie pendant une vidéo reste intacte.
  const ImGuiIO& io = ImGui::GetIO();
  const bool fixed = backdrop == PanelBackdrop::Screen;
  const float pad = 18.0F * scale;
  const PanelArea area{std::max(320.0F * scale, io.DisplaySize.x - 2.0F * pad),
                       std::max(240.0F * scale, io.DisplaySize.y - 2.0F * pad)};
  const float first_width = std::min(1100.0F * scale, area.width);
  const float first_top = 40.0F * scale;
  const PanelRect first{.x = area.width - first_width,
                        .y = first_top,
                        .width = first_width,
                        .height = std::max(240.0F * scale, area.height - first_top - 102.0F * scale)};
  const bool switched = std::exchange(backdrop_, backdrop) != backdrop;
  const PanelRect wanted = fixed ? fixed_panel(area, first_width, 520.0F * scale, 600.0F * scale - pad)
                                 : size_.target(area, first);
  const ImGuiCond imposed =
      fixed || switched || size_.area_changed() ? ImGuiCond_Always : ImGuiCond_Appearing;
  ImGui::SetNextWindowPos({pad + wanted.x, pad + wanted.y}, imposed);
  ImGui::SetNextWindowSize({wanted.width, wanted.height}, imposed);
  if (!fixed)
    ImGui::SetNextWindowSizeConstraints(
        {std::min(520.0F * scale, area.width), std::min(260.0F * scale, area.height)},
        {area.width, area.height});
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
  return fixed ? kFlags | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize : kFlags;
}

// --- Dessin du panneau ---

// Le panneau grandit depuis la roue des réglages (en bas à droite, au-dessus de la barre) et y rentre ;
// sans vidéo, depuis son centre. 92 % → 100 %, sur les courbes d'entrée et de sortie de motion.h.
void SettingsPanel::grow(bool fixed, float appeared) const {
  if (window_ == nullptr || appeared >= 1.0F) return;
  const ImVec2 pos = window_->Pos;
  const ImVec2 size = window_->Size;
  const ImVec2 pivot =
      fixed ? ImVec2(pos.x + size.x * 0.5F, pos.y + size.y * 0.5F) : ImVec2(pos.x + size.x, pos.y + size.y);
  transform_window(window_, pivot, 0.92F + 0.08F * appeared, {});
}

// La page de l'onglet, qui glisse en paraissant quand on en change (page_motion_).
void SettingsPanel::draw_sliding_page(const PlaySettings& running, const SettingsChoices& shown,
                                      std::vector<Input>& actions, Result& result, bool& delay_held,
                                      bool& sub_delay_held, float footer, float scale, std::int64_t now) {
  category_page_[static_cast<std::size_t>(category_of(page_))] = page_;
  // Une page trop étroite garde sa disposition et gagne une barre de défilement horizontale, comme chez
  // Dolphin, plutôt que de tasser ses colonnes.
  const float page_min = 680.0F * scale;
  if (ImGui::GetContentRegionAvail().x < page_min) ImGui::SetNextWindowContentSize(ImVec2(page_min, 0.0F));
  if (const int before_page = std::exchange(shown_page_, page_); before_page != page_) {
    // La page arrive du côté où l'on va : d'en bas pour une catégorie plus bas dans la colonne, de droite
    // pour un onglet plus à droite.
    const int from_category = before_page >= 0 ? category_of(before_page) : category_of(page_);
    const float sign = page_ > before_page ? 1.0F : -1.0F;
    page_from_ = before_page < 0                       ? std::array{0.0F, 0.0F}
                 : from_category != category_of(page_) ? std::array{0.0F, sign}
                                                       : std::array{sign, 0.0F};
    page_motion_.restart(now);
  }
  const float page_in = page_motion_.amount(now);
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * page_in);
  ImGui::BeginChild("##page", ImVec2(0, -footer), ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar);
  const ImGuiWindow* page_window = ImGui::GetCurrentWindow();
  panel::begin_page();
  ImGui::PushID(page_);
  {
    // Chaque ligne de la page dit si elle a changé le brouillon (note_row), pour « Annuler : … ».
    PlaySettings seen = draft_;
    panel::state().row_changed = [&] {
      if (draft_ == seen) return false;
      seen = draft_;
      return true;
    };
    panel::state().row_label.clear();
    draw_page(running, shown, actions, result, delay_held, sub_delay_held);
    panel::note_row("");
    panel::state().row_changed = nullptr;
  }
  panel::end_page();
  ImGui::PopID();
  ImGui::EndChild();
  {
    const float travel = (1.0F - page_in) * 36.0F * scale;
    transform_window(page_window, {}, 1.0F, ImVec2(page_from_[0] * travel, page_from_[1] * travel));
  }
  ImGui::PopStyleVar();
}

SettingsPanel::Result SettingsPanel::draw(const PlaySettings& running, const SettingsChoices& choices,
                                          float scale, std::vector<Input>& actions, PanelBackdrop backdrop) {
  Result result;
  const std::int64_t now = host_now_us();
  if (!open_ && !appear_.moving(now)) return result;
  // Fermé, le panneau s'efface encore quelques images : il ne répond plus et ne rend rien.
  const bool closing = !open_;
  // Réglages changés ailleurs (Tab, volume) : le panneau les reprend, sans perdre ce qui attend.
  if (running != seen_) {
    const ExternalChange external = external_changes(seen_, running, draft_);
    draft_ = follow_running(draft_, seen_, running, choices.rife_loaded);
    history_.adopt(external, running);  // le volume des touches ne se rejoue pas avec « Annuler » (B23-01)
    seen_ = running;
  }
  const ImGuiIO& io = ImGui::GetIO();
  // Un curseur en direct tenu à l'image précédente : le panneau s'efface pour laisser voir la vidéo, puis
  // revient au relâchement. Sans vidéo derrière (accueil, construction d'un moteur), il reste opaque.
  const bool fixed = backdrop == PanelBackdrop::Screen;
  const bool dim = std::exchange(panel::state().dim, false) && !fixed;
  const float target = dim ? 0.18F : 1.0F;
  alpha_ += (target - alpha_) * std::min(1.0F, io.DeltaTime * 14.0F);
  if (std::abs(target - alpha_) < 0.01F) alpha_ = target;
  const float pad = 18.0F * scale;
  const float appeared = appear_.amount(now);
  const int flags =
      place(scale, backdrop) | (closing ? ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav : 0);
  bool keep = true;
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, alpha_ * appeared);
  // Sans p_open : la croix est la nôtre (close_button.h), au survol rond comme ceux de la barre.
  if (ImGui::Begin((std::string(i18n::tr("Settings")) + "###settings").c_str(), nullptr, flags)) {
    if (panel::close_button()) keep = false;
    span_ = {.left = ImGui::GetWindowPos().x, .right = ImGui::GetWindowPos().x + ImGui::GetWindowWidth()};
    window_ = ImGui::GetCurrentWindow();
    if (!fixed)
      size_.observe({.x = ImGui::GetWindowPos().x - pad,
                     .y = ImGui::GetWindowPos().y - pad,
                     .width = ImGui::GetWindowWidth(),
                     .height = ImGui::GetWindowHeight()});
    ImGui::PushItemWidth(-ImGui::GetWindowWidth() * 0.42F);
    bool delay_held = false;
    bool sub_delay_held = false;
    // L'état d'avant les widgets de l'image : copié seulement quand il a changé, pas à chaque image (B23-09).
    if (before_ != draft_) before_ = draft_;
    const PlaySettings& before = before_;
    // Une calibration refaite ici vaut tout de suite pour « Auto », sans attendre la vidéo suivante (B07-13).
    std::optional<SettingsChoices> recalibrated;
    if (machine_ && machine_->fresh && *machine_->fresh != choices.calibrated) {
      recalibrated.emplace(choices);
      recalibrated->calibrated = *machine_->fresh;
    }
    const SettingsChoices& shown = recalibrated ? *recalibrated : choices;
    // Le bandeau « Appliquer » de cette image, mesuré avant de tracer les colonnes : sa hauteur suit son
    // texte, quelle que soit la langue ou le nombre de raisons (C23-02).
    const ImGuiStyle& style = ImGui::GetStyle();
    measure_pending(running, shown);
    float banner = 0.0F;
    if (!pending_text_.empty()) {
      const std::string measured = french_spaces(pending_text_);
      const float text_height =
          ImGui::CalcTextSize(measured.c_str(), nullptr, false, ImGui::GetContentRegionAvail().x).y;
      // Espace, filet, texte, rangée de boutons : l'espacement entre chacun.
      banner = text_height + ImGui::GetFrameHeight() + 4.0F * style.ItemSpacing.y + 2.0F * scale;
    }
    // Sous les deux colonnes : annuler et rétablir (et le bandeau « Appliquer » quand il est là).
    const float footer = banner + ImGui::GetFrameHeightWithSpacing() + 2.0F * style.ItemSpacing.y;
    const float column = std::min(170.0F * scale, ImGui::GetWindowWidth() * 0.26F);
    // Barre de défilement fine, collée au bord extérieur des deux zones.
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 8.0F * scale);
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarRounding, 4.0F * scale);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0F * scale, 6.0F * scale));
    ImGui::BeginChild("##categories", ImVec2(column, -footer), ImGuiChildFlags_Borders);
    ImGui::PopStyleVar();
    scroll_categories();
    draw_categories(scale);
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginGroup();
    draw_tabs();
    draw_sliding_page(running, shown, actions, result, delay_held, sub_delay_held, footer, scale, now);
    ImGui::EndGroup();
    ImGui::PopStyleVar(2);
    draw_footer(running, shown, before, delay_held, sub_delay_held, actions, result);
  }
  ImGui::End();
  ImGui::PopStyleVar();
  grow(fixed, appeared);
  if (!keep) close();
  return closing ? Result{} : result;
}

}  // namespace kirari::app::play
