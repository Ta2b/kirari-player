// The settings menu (settings_panel.h): the list of tabs, the category column, the "Apply" footer, undo and
// redo, the panel's place and its drawing.
#include "app/play/ui/menu/settings_panel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/controls_draw.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/glass_windows.h"
#include "app/play/ui/menu/close_button.h"
#include "app/play/ui/menu/font_field.h"
#include "app/play/ui/menu/page_list.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_calibration.h"
#include "app/play/ui/menu/settings_chain_tabs.h"
#include "app/play/ui/menu/settings_color_tabs.h"
#include "app/play/ui/menu/settings_engines.h"
#include "app/play/ui/menu/settings_export.h"
#include "app/play/ui/menu/settings_languages.h"
#include "app/play/ui/menu/settings_online.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_sound.h"
#include "app/play/ui/menu/settings_subtitles.h"
#include "app/play/ui/menu/settings_upscale_engine.h"
#include "app/play/ui/text_fit.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/window_motion.h"
#include "app/play/ui/window_tip.h"
#include "chain/plan/auto_config.h"
#include "core/engines.h"

namespace kirari::app::play {
std::span<const SettingsPage> settings_pages() {
  return kPages;
}

// --- Column, tabs and page ---

SettingsPanel::SettingsPanel()
    : export_(std::make_unique<ExportDraft>()), fonts_(std::make_unique<FontPicker>()) {
  // One remembered tab per category: a ninth category needs a larger array.
  static_assert(category_count() <= static_cast<int>(std::tuple_size_v<decltype(category_page_)>));
}

void SettingsPanel::open(const PlaySettings& running) {
  open_ = true;
  appear_.follow(true, host_now_us());
  draft_ = running;
  seen_ = running;
  history_.reset(running);
  engine_draft_.reset();
  trail_.clear();
  if (calibration_) calibration_->copied.clear();
}

void SettingsPanel::show(Page page) {
  const auto at = std::ranges::find(kPages, page, &SettingsPage::id);
  page_ = static_cast<int>(at - kPages.begin());
  select_tab_ = page_;
}

// A connection to a list in progress: its state changes without user input.
bool SettingsPanel::lists_busy() const {
  return lists_ && lists_->job && lists_->job->state().busy.has_value();
}

bool SettingsPanel::task_running() const {
  return (sync_ && sync_->job.running()) || lists_busy() || screenshots_folder_.disk.waiting() ||
         system_.pending || updates_.pending || fonts_->families.pending() || export_->waiting() ||
         (calibration_ && calibration_->battery.waiting());
}

bool SettingsPanel::busy() const {
  // alpha_: the panel comes back after a slider is released, in a few frames, even while paused.
  return open_ && (task_running() || task_drawn_ || alpha_ < 0.99F);
}

void SettingsPanel::close() {
  open_ = false;
  appear_.follow(false, host_now_us());
  if (sync_) sync_->job.cancel();
}

SettingsPanel::~SettingsPanel() = default;

std::optional<PlaySettings> SettingsPanel::folder_answer(const PlaySettings& running) {
  if (open_ || screenshots_folder_.asked.empty()) return std::nullopt;
  PlaySettings answered = running;
  take_folder(answered.screenshot_dir, screenshots_folder_);
  return answered != running ? std::optional(std::move(answered)) : std::nullopt;
}

namespace {

// The row of tabs a category needs to write its names whole: their texts, without the margins inside each
// tab.
struct TabRow {
  float texts = 0.0F;
  int count = 0;
  float width(float margin) const {
    return texts + static_cast<float>(count) * (2.0F * margin + kTabRounding) +
           static_cast<float>(count - 1) * ImGui::GetStyle().ItemInnerSpacing.x;
  }
  static constexpr float kTabRounding = 1.0F;  // ImGui adds a pixel to each tab
};

TabRow tab_row(int category) {
  TabRow row;
  for (int i = first_page(category); i < static_cast<int>(kPages.size()) && category_of(i) == category; ++i) {
    row.texts += panel::label_width(i18n::tr(kPages[static_cast<std::size_t>(i)].name));
    ++row.count;
  }
  return row;
}

constexpr float kCategoryInset = 12.0F;   // of a category's name in its row, in points
constexpr float kCategoryPadding = 6.0F;  // of the column around its rows

// The column's width: a quarter of the panel at most. A narrow panel takes it down to its longest name, for
// the tabs beside it: French names are longer. The same whatever the category, so that nothing moves from
// one to the other.
float category_column(float scale) {
  const float usual = std::min(170.0F * scale, ImGui::GetWindowWidth() * 0.26F);
  const ImGuiStyle& style = ImGui::GetStyle();
  float names = 0.0F;
  float tabs = 0.0F;
  for (int category = 0; category < category_count(); ++category) {
    const char* name = i18n::tr(kPages[static_cast<std::size_t>(first_page(category))].category);
    names = std::max(names, panel::label_width(name));
    tabs = std::max(tabs, tab_row(category).width(style.FramePadding.x));
  }
  names += 2.0F * (kCategoryInset + kCategoryPadding) * scale;
  const float left = ImGui::GetContentRegionAvail().x - style.ItemSpacing.x - tabs;
  return std::clamp(left, std::min(names, usual), usual);
}

}  // namespace

// The category column, like Dolphin's: one row per category, the chosen one on an accent background. It
// brings back the tab last seen in the category.
void SettingsPanel::draw_categories(float scale) {
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const float row_height = ImGui::GetFontSize() + 16.0F * scale;
  const float row_step = row_height + 2.0F * scale;
  const int current = category_of(page_);
  const float dt = ImGui::GetIO().DeltaTime;
  // The accent background slides from one category to the other, the hover fades in and out (motion.h).
  // GetColorU32 applies the panel's opacity (style.Alpha): everything fades out with it at closing.
  if (!std::exchange(highlight_set_, true)) highlight_.value = static_cast<float>(current);
  const float lit_row = highlight_.step(static_cast<float>(current), dt, 320.0F, 0.72F);
  hover_.resize(static_cast<std::size_t>(category_count()), 0.0F);
  const ImVec2 origin = ImGui::GetCursorScreenPos();
  const float row_width = ImGui::GetContentRegionAvail().x;
  const ImU32 accent = ImGui::GetColorU32(theme::accent_deep());
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0F, 2.0F * scale});
  // The hovers first, then the accent background on top, then the texts: InvisibleButton draws nothing.
  std::vector<ImVec2> rows(static_cast<std::size_t>(category_count()));
  for (int category = 0; category < category_count(); ++category) {
    const auto index = static_cast<std::size_t>(category);
    rows[index] = ImGui::GetCursorScreenPos();
    ImGui::PushID(category);
    if (ImGui::InvisibleButton("##category", {row_width, row_height}) && category != current) {
      const int remembered = category_page_[index];
      page_ = remembered >= 0 ? remembered : first_page(category);
      select_tab_ = page_;
    }
    ImGui::PopID();
    hover_[index] =
        approach(hover_[index], ImGui::IsItemHovered() && category != current ? 1.0F : 0.0F, dt, 20.0F);
    if (hover_[index] > 0.0F)
      draw->AddRectFilled(rows[index], {rows[index].x + row_width, rows[index].y + row_height},
                          ImGui::GetColorU32(theme::with_alpha(theme::colors().raised, hover_[index])),
                          4.0F * scale);
  }
  const ImVec2 lit{origin.x, origin.y + lit_row * row_step};
  draw->AddRectFilled(lit, {lit.x + row_width, lit.y + row_height}, accent, 4.0F * scale);
  for (int category = 0; category < category_count(); ++category) {
    const ImVec2 at = rows[static_cast<std::size_t>(category)];
    draw->AddText({at.x + kCategoryInset * scale, at.y + (row_height - ImGui::GetFontSize()) * 0.5F},
                  ImGui::GetColorU32(ImGuiCol_Text),
                  i18n::tr(kPages[static_cast<std::size_t>(first_page(category))].category));
  }
  ImGui::PopStyleVar();
}

// The tabs of the current category; nothing for a category with a single tab.
void SettingsPanel::draw_tabs() {
  const int category = category_of(page_);
  const int first = first_page(category);
  const TabRow row = tab_row(category);
  const int count = row.count;
  if (count < 2) return;
  // A row too wide gives up its margins, down to a few points, before ImGui cuts the names with "…".
  const ImVec2 margins = ImGui::GetStyle().FramePadding;
  const float missing = row.width(margins.x) - ImGui::GetContentRegionAvail().x;
  const float margin =
      std::clamp(margins.x - missing / (2.0F * static_cast<float>(count)), margins.x * 0.4F, margins.x);
  ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(margin, margins.y));
  const bool open = ImGui::BeginTabBar("##tabs");
  if (!open) {
    ImGui::PopStyleVar();
    return;
  }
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
  ImGui::PopStyleVar();
  // The accent line under the chosen tab slides towards the next one; the leading end moves faster than the
  // other, the line stretches along the way then tightens (like Android's tabs).
  if (lit_max.x <= lit_min.x) return;
  if (std::exchange(tab_category_, category) != category) {
    tab_left_ = Spring{.value = lit_min.x};
    tab_right_ = Spring{.value = lit_max.x};
  }
  const float dt = ImGui::GetIO().DeltaTime;
  const bool rightward = lit_min.x > tab_left_.value;
  const float left = tab_left_.step(lit_min.x, dt, rightward ? 170.0F : 420.0F, 0.9F);
  const float right = tab_right_.step(lit_max.x, dt, rightward ? 420.0F : 170.0F, 0.9F);
  const float unit = theme::unit();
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
      application_page(draft_, choices, *fonts_, updates_, system_, actions);
      panel::advanced_header();
      // Screenshots and "Reset all" side by side: two short boxes.
      if (panel::begin_boxes()) {
        panel::next_box();
        application_advanced(draft_, screenshots_folder_);
        panel::next_box();
        if (reset_section(draft_, choices)) {
          before_ = draft_;  // chosen whole, not a setting made by hand: its preset stays (preset_after_edit)
          // Nothing changed (already at the defaults): no reload for nothing.
          if (draft_ != running) confirm(running, draft_, choices, result);
        }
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
      // "Back to the calibrated profile" and an applied trial row apply at once, without "Apply": that is
      // what was asked for. The trials stack under Display.
      if (!calibration_) calibration_ = std::make_unique<CalibrationNote>();
      if (video_general_page(draft_, choices, actions, engine_draft_,
                             [&] { return calibration_rows(draft_, choices, *calibration_, actions); }) &&
          draft_ != running)
        confirm(running, draft_, choices, result);
      panel::advanced_header();
      if (display_section(draft_, choices, [&] { return calibration_trials(draft_, choices); }) &&
          draft_ != running)
        confirm(running, draft_, choices, result);
      engines_advanced(choices, draft_.kernel_check, draft_.card_clock);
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
    case Page::Subtitles: {
      if (!sync_) sync_ = std::make_unique<SubtitleSyncNote>();
      sub_delay_held = subtitles_page(draft_,
                                      {.video = choices.source_file,
                                       .subtitles = choices.subtitle_file,
                                       .styled = choices.subtitle_styled},
                                      *sync_, *fonts_);
      break;
    }
    case Page::Languages: {
      languages_page(draft_);
      break;
    }
    case Page::Export: {
      export_experimental_note();
      export_tab(*export_, running, choices);
      break;
    }
  }
}

// --- Apply, undo, redo ---

void SettingsPanel::confirm(const PlaySettings& running, const PlaySettings& draft,
                            const SettingsChoices& choices, Result& result) {
  if (change_between(running, draft, choices.rife_loaded, choices.chain()).cost == ChangeCost::Restart) {
    result.restart = draft;
  } else {
    result.reopen = draft;
  }
}

// What goes through without "Apply": without a video, everything except what only a launch takes (idle_part);
// during a video, the direct part (live_part).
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
  // Another engine chosen in Video > General: the video reopens with it, at the same place. Without a video,
  // it goes through at once (draw_footer).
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

// A setting label in a button: cut at max characters (UTF-8), with "…".
std::string short_label(const std::string& label, std::size_t max) {
  std::size_t chars = 0;
  for (std::size_t at = 0; at < label.size(); ++at) {
    if ((static_cast<unsigned char>(label[at]) & 0xC0U) == 0x80U) continue;
    if (++chars > max) return label.substr(0, at) + "\u2026";
  }
  return label;
}

constexpr std::size_t kUndoLabelChars = 28;

const char* apply_label(ChangeCost cost) {
  return cost == ChangeCost::Restart ? i18n::tr("Apply (restarts the player)")
                                     : i18n::tr("Apply (reloads the video)");
}

}  // namespace

bool SettingsPanel::exports_from(int page) const {
  return kPages[static_cast<std::size_t>(page)].id == Page::Export && export_->ready;
}

// Ctrl+Z and Ctrl+Y (or Ctrl+Shift+Z), outside a text field, which keeps its own.
void SettingsPanel::take_undo_keys() {
  if (ImGui::GetIO().WantTextInput) return;
  const bool undo = ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z);
  const bool redo = ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y) ||
                    ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z);
  if (undo && history_.can_undo()) draft_ = history_.undo(draft_);
  if (redo && history_.can_redo()) draft_ = history_.redo(draft_);
}

void SettingsPanel::draw_undo_redo(float width) {
  const std::string& undo = history_.undo_label();
  const ImGuiStyle& style = ImGui::GetStyle();
  const float room =
      width - panel::button_width(i18n::tr("Redo")) - style.ItemSpacing.x - 2.0F * style.FramePadding.x;
  const std::string shown =
      ellipsize(undo.empty() ? std::string(i18n::tr("Undo"))
                             : i18n::tr_format("Undo: {}", short_label(undo, kUndoLabelChars)),
                room);
  ImGui::BeginDisabled(!history_.can_undo());
  if (panel::button((shown + "###annuler").c_str())) draft_ = history_.undo(draft_);
  if (!undo.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) draw_tip_beside(undo);
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(!history_.can_redo());
  if (panel::button(i18n::tr("Redo"))) draft_ = history_.redo(draft_);
  if (const std::string& redo = history_.redo_label();
      !redo.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
    draw_tip_beside(i18n::tr_format("Redo: {}", redo));
  ImGui::EndDisabled();
}

void SettingsPanel::draw_footer(const PlaySettings& running, const SettingsChoices& choices,
                                const PlaySettings& before, bool delay_held, bool sub_delay_held,
                                std::vector<Input>& actions, Result& result) {
  // A chain setting made by hand: the preset becomes Custom (the values stay); an Auto taste keeps Auto.
  // Before the history: a setting and its switch to Custom make only one undo entry.
  draft_.preset = preset_after_edit(before, draft_);
  // Undo and redo: a state is only kept when no slider is held any more (a drag counts as a single change).
  if (!ImGui::IsAnyItemActive()) history_.settle(draft_, std::exchange(panel::state().changed_label, {}));
  take_undo_keys();
  if (theme::look().nav == theme::Nav::Tabs) {
    const float gap = ImGui::GetStyle().ItemSpacing.x * 3.0F;
    float right = ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x;
    // The Export button, set to the right of the footer: visible without scrolling the page. Its room is
    // taken off that of "Undo", which names a setting.
    const bool exports = exports_from(page_);
    const float export_left = right - (exports ? panel::button_width(export_button_label(*export_)) : 0.0F);
    if (exports) right = export_left - gap;
    draw_undo_redo(right - ImGui::GetCursorScreenPos().x);
    const ImVec2 lo = ImGui::GetItemRectMin();
    const ImVec2 hi = ImGui::GetItemRectMax();
    if (exports) {
      ImGui::SameLine();
      ImGui::SetCursorScreenPos(ImVec2(export_left, lo.y));
      ImGui::BeginDisabled(choices.preparing);
      export_button(*export_, actions);
      ImGui::EndDisabled();
    }
    toast_slot_ = {.left = hi.x + gap, .top = lo.y, .right = right, .bottom = hi.y};
  } else if (exports_from(page_)) {
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 8.0F * theme::unit());  // off the page that scrolls above
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x -
                         panel::button_width(export_button_label(*export_)));
    ImGui::BeginDisabled(choices.preparing);
    export_button(*export_, actions);
    ImGui::EndDisabled();
  }

  // The direct part applies at once; the rest waits for "Apply".
  PlaySettings live = applied_now(running, choices);
  if (std::exchange(updates_.restart_asked, false)) {
    result.restart = live;
    return;
  }
  if (choices.no_video && engine_draft_) {
    actions.emplace_back(UseEngine{.id = *engine_draft_});
    engine_draft_.reset();
  }
  // Each delay realigns the sound (it takes back the queued blocks): a drag would chop the sound at each
  // frame, so the delay applies on release (keyboard input included).
  if (delay_held) live.audio_delay_ms = running.audio_delay_ms;
  if (sub_delay_held) live.subtitle_delay_ms = running.subtitle_delay_ms;
  if (live != running) result.live = live;
  // The banner is the one whose height was reserved at the start of the frame (pending_text_). One banner for
  // everything that waits: reloading the video or restarting the player, which the button states.
  if (pending_text_.empty()) return;
  ImGui::Spacing();
  ImGui::Separator();
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
  panel::wrapped(pending_text_);
  ImGui::PopStyleColor();
  const bool restart = pending_cost_ == ChangeCost::Restart;
  if (panel::button(apply_label(pending_cost_))) {
    if (engine_draft_ && engine_draft_ != choices.engine_in_use)
      actions.emplace_back(UseEngine{.id = *engine_draft_});
    engine_draft_.reset();
    if (restart) {
      result.restart = draft_;
    } else if (draft_ != live) {
      result.reopen = draft_;
    }
  }
  panel::same_line_if_fits(i18n::tr("Discard changes"));
  if (panel::button(i18n::tr("Discard changes"))) {
    draft_ = live;
    engine_draft_.reset();
  }
}

// --- Wheel and panel place ---

void SettingsPanel::scroll_categories() {
  const ImGuiIO& io = ImGui::GetIO();
  // The wheel on the column goes from one category to the next or the previous one. One category per gesture,
  // not per notch: a free-spinning wheel or a touchpad sends dozens of notches.
  if (ImGui::IsWindowHovered() && io.MouseWheel != 0.0F && !wheel_locked_) {
    if (wheel_ * io.MouseWheel < 0.0F) wheel_ = 0.0F;  // the direction changed: a new gesture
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
    // The gesture lasts as long as the wheel turns; a short calm ends it.
    wheel_idle_s_ += io.DeltaTime;
    if (io.MouseWheel != 0.0F) wheel_idle_s_ = 0.0F;
    if (wheel_idle_s_ > 0.35F) wheel_locked_ = false;
  }
}

namespace {

constexpr float kBesideSheet = 520.0F;  // the least width of the bar beside a sheet, in points

}  // namespace

// The part of the window that a sheet leaves the bar; none while it does not reach down to it.
std::optional<float> SettingsPanel::beside_sheet(float scale) const {
  if (!open_ || window_ == nullptr || theme::look().place != theme::Place::Edge) return std::nullopt;
  const ImVec2 screen = ImGui::GetIO().DisplaySize;
  const float bottom = window_->Pos.y + window_->Size.y;
  const bool reaches = bottom > screen.y - controls_height(screen, scale);
  const bool docked = window_->Pos.x + window_->Size.x > screen.x - 60.0F * scale;
  if (!reaches || !docked || window_->Pos.x < kBesideSheet * scale) return std::nullopt;
  return window_->Pos.x;
}

int SettingsPanel::place(float scale, PanelBackdrop backdrop) {
  // During a video, the panel moves by its title and resizes by all its edges, within the window minus a
  // margin. Its place, as shares of the window (panel_size.h), comes back at each opening and follows the
  // window when it changes size. The first time: on the right, under the title, above the playback bar.
  // Without a video, nothing to leave free above or below: the whole height, and a place of its own, so that
  // the one chosen during a video stays intact. Classic's is fixed there, on the right, and leaves on the
  // left that of the home page (home_view.h: 420 points at least).
  const ImGuiIO& io = ImGui::GetIO();
  const bool alone = backdrop == PanelBackdrop::Screen;
  const bool fixed = alone && theme::current() == UiTheme::Classic;
  const float pad = 18.0F * scale;
  const PanelArea area{std::max(320.0F * scale, io.DisplaySize.x - 2.0F * pad),
                       std::max(240.0F * scale, io.DisplaySize.y - 2.0F * pad)};
  const theme::Look& look = theme::look();
  if (std::exchange(placed_, theme::current()) != theme::current())
    size_ = home_size_ = {};  // each theme has its place
  const float first_width = std::min(look.panel_width * scale, area.width);
  // A sheet over the whole height leaves the bar enough room beside it, or stays over it.
  const bool sheet = look.place == theme::Place::Edge && area.width - first_width > kBesideSheet * scale;
  const float first_top = sheet ? 0.0F : 40.0F * scale;
  PanelRect first{
      .x = area.width - first_width,
      .y = first_top,
      .width = first_width,
      .height = std::max(240.0F * scale,
                         area.height - first_top - controls_height(io.DisplaySize, scale) - 2.0F * scale)};
  // In a low window, the bar leaves its place: over it, a page shows more than two settings.
  if (!sheet && first.height < 340.0F * scale)
    first = {.x = first.x, .width = first.width, .height = area.height};
  if (sheet || alone) {
    first.y = 0.0F;
    first.height = area.height;
  }
  if (look.place == theme::Place::Centre) {
    first.height = std::min(look.panel_height * scale, area.height);
    first.x = (area.width - first.width) * 0.5F;
    first.y = (area.height - first.height) * 0.5F;
  }
  const PanelArea least{.width = std::min(520.0F * scale, area.width),
                        .height = std::min(260.0F * scale, area.height)};
  const bool switched = std::exchange(backdrop_, backdrop) != backdrop;
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
  if (!fixed && look.place == theme::Place::Full) {
    ImGui::SetNextWindowPos({0.0F, 0.0F}, ImGuiCond_Always);
    ImGui::SetNextWindowSize(io.DisplaySize, ImGuiCond_Always);
    return kFlags | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize;
  }
  const PanelRect wanted = fixed ? fixed_panel(area, first_width, 520.0F * scale, 600.0F * scale - pad)
                                 : size_here().target(area, first, least);
  const ImGuiCond imposed =
      fixed || switched || size_here().area_changed() ? ImGuiCond_Always : ImGuiCond_Appearing;
  ImGui::SetNextWindowPos({pad + wanted.x, pad + wanted.y}, imposed);
  ImGui::SetNextWindowSize({wanted.width, wanted.height}, imposed);
  if (!fixed) {
    PanelArea most = area;
    if (imposed == ImGuiCond_Appearing && window_ != nullptr) {
      // ImGui only keeps a corner of a dragged window in view: NewFrame has just moved this one to the
      // pointer, and it is brought back inside before it is drawn.
      const PanelRect dragged{.x = window_->Pos.x - pad,
                              .y = window_->Pos.y - pad,
                              .width = window_->SizeFull.x,
                              .height = window_->SizeFull.y};
      const PanelRect kept = kept_inside(dragged, area);
      if (kept != dragged) ImGui::SetNextWindowPos({pad + kept.x, pad + kept.y});
      most = room_to_resize(kept, area, io.MousePos.x - pad, io.MousePos.y - pad);
    }
    ImGui::SetNextWindowSizeConstraints({least.width, least.height}, {std::max(least.width, most.width),
                                                                      std::max(least.height, most.height)});
  }
  return fixed ? kFlags | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize : kFlags;
}

// --- Drawing the panel ---

// The panel grows from the settings wheel (at the bottom right, above the bar) and goes back into it; without
// a video, from its centre. 92 % → 100 %, on motion.h's entry and exit curves.
void SettingsPanel::grow(bool fixed, float appeared) const {
  if (window_ == nullptr || appeared >= 1.0F) return;
  const ImVec2 pos = window_->Pos;
  const ImVec2 size = window_->Size;
  const bool centred =
      fixed || (theme::look().place != theme::Place::Side && theme::look().place != theme::Place::Edge);
  const ImVec2 pivot =
      centred ? ImVec2(pos.x + size.x * 0.5F, pos.y + size.y * 0.5F) : ImVec2(pos.x + size.x, pos.y + size.y);
  transform_window(window_, pivot, 0.92F + 0.08F * appeared, {});
}

// The tab's page, which slides when appearing as it changes (page_motion_).
void SettingsPanel::draw_sliding_page(const PlaySettings& running, const SettingsChoices& shown,
                                      std::vector<Input>& actions, Result& result, bool& delay_held,
                                      bool& sub_delay_held, float footer, float scale, std::int64_t now) {
  category_page_[static_cast<std::size_t>(category_of(page_))] = page_;
  // A page too narrow for two columns stacks its boxes in one, as wide as a column of the narrowest page of
  // two, rather than squeezing them. Narrower still, it gains a horizontal scrollbar, as in Dolphin. Only
  // then: with the flag, ImGui keeps the page as wide as it was before its vertical scrollbar appeared.
  const float two_columns = 680.0F * scale;
  const float one_column = two_columns * 0.5F;
  const float room =
      page_width_ > 0.0F ? page_width_ - 2.0F * page_margins_[0] : ImGui::GetContentRegionAvail().x;
  const bool scrolls_across = room < one_column;
  panel::state().columns = room < two_columns ? 1 : 2;
  if (scrolls_across) ImGui::SetNextWindowContentSize(ImVec2(one_column, 0.0F));
  if (const int before_page = std::exchange(shown_page_, page_); before_page != page_) {
    // The page arrives from the side one is going to: from below for a category lower in the column, from the
    // right for a tab further right.
    const int from_category = before_page >= 0 ? category_of(before_page) : category_of(page_);
    const float sign = page_ > before_page ? 1.0F : -1.0F;
    page_from_ = before_page < 0                       ? std::array{0.0F, 0.0F}
                 : from_category != category_of(page_) ? std::array{0.0F, sign}
                                                       : std::array{sign, 0.0F};
    page_motion_.restart(now);
    ImGui::SetNextWindowScroll({0.0F, 0.0F});  // one window for all the pages: each one opens at its top
  }
  const float page_in = page_motion_.amount(now);
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * page_in);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(page_margins_[0], page_margins_[1]));
  ImGui::BeginChild("##page", ImVec2(page_width_, -footer),
                    page_width_ > 0.0F ? ImGuiChildFlags_AlwaysUseWindowPadding : ImGuiChildFlags_None,
                    scrolls_across ? ImGuiWindowFlags_HorizontalScrollbar : ImGuiWindowFlags_None);
  ImGui::PopStyleVar();
  const ImGuiWindow* page_window = ImGui::GetCurrentWindow();
  panel::begin_page();
  ImGui::PushID(page_);
  {
    // Each row of the page says whether it changed the draft (note_row), for "Undo: …".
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
  // Closed, the panel still fades out for a few frames: it no longer responds and returns nothing.
  const bool closing = !open_;
  // Settings changed elsewhere (Tab, volume): the panel takes them back, without losing what is waiting.
  if (running != seen_) {
    const ExternalChange external = external_changes(seen_, running, draft_);
    draft_ = follow_running(draft_, seen_, running);
    history_.adopt(external, running);  // the keys' volume is not replayed with "Undo"
    seen_ = running;
  }
  const ImGuiIO& io = ImGui::GetIO();
  // A live slider held in the previous frame: the panel fades out to let the video be seen, then comes back
  // on release. Without a video behind it (home screen, engine build), it stays opaque.
  const bool fixed = backdrop == PanelBackdrop::Screen && theme::current() == UiTheme::Classic;
  const bool dim = std::exchange(panel::state().dim, false) && !fixed;
  const float target = dim ? 0.18F : 1.0F;
  alpha_ += (target - alpha_) * std::min(1.0F, io.DeltaTime * 14.0F);
  if (std::abs(target - alpha_) < 0.01F) alpha_ = target;
  const float pad = 18.0F * scale;
  const float appeared = appear_.amount(now);
  const int flags =
      place(scale, backdrop) | (closing ? ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav : 0);
  bool keep = true;
  const bool classic = theme::look().nav == theme::Nav::Tabs;
  draw_scrim(alpha_ * appeared, backdrop);
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, alpha_ * appeared);
  if (!classic) {
    const bool whole = !fixed && theme::look().place == theme::Place::Full;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0F, 0.0F));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, whole ? 0.0F : ImGui::GetStyle().WindowRounding);
    if (theme::look().blocks) ImGui::SetNextWindowBgAlpha(0.0F);
  }
  // Without p_open: the close button is ours (close_button.h), with a round hover like the bar's.
  // Its title is drawn here too, in the font of the titles.
  constexpr const char* title = "###settings";
  const bool shown = ImGui::Begin(title, nullptr, classic ? flags : flags | ImGuiWindowFlags_NoTitleBar);
  // For the window alone: its popups and its tooltips keep their own margins.
  if (!classic) ImGui::PopStyleVar(2);
  if (shown) {
    span_ = {.left = ImGui::GetWindowPos().x, .right = ImGui::GetWindowPos().x + ImGui::GetWindowWidth()};
    window_ = ImGui::GetCurrentWindow();
    if (!fixed && theme::look().place != theme::Place::Full)
      size_here().observe({.x = ImGui::GetWindowPos().x - pad,
                           .y = ImGui::GetWindowPos().y - pad,
                           .width = ImGui::GetWindowWidth(),
                           .height = ImGui::GetWindowHeight()});
    // The state from before the frame's widgets: copied only when it has changed, not at each frame.
    if (before_ != draft_) before_ = draft_;
    task_drawn_ = task_running();
    // Whatever the page: the one that asked may have been left before the answer.
    screenshots_folder_.drawn_only = closing;
    if (!closing) take_folder(draft_.screenshot_dir, screenshots_folder_);
    if (!closing && sync_) take_sync(draft_, choices.subtitle_file, *sync_);
    take_finished(system_);
    take_finished(updates_);
    measure_pending(running, choices);
    // Thin scrollbar, stuck to the outer edge of the areas.
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 8.0F * scale);
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarRounding, 4.0F * scale);
    keep = classic ? draw_columns(running, choices, actions, result, scale, now)
                   : draw_layout(running, choices, actions, result, scale, now);
    ImGui::PopStyleVar(2);
    back_window(alpha_ * appeared);
  }
  ImGui::End();
  ImGui::PopStyleVar();
  grow(fixed, appeared);
  if (!keep) close();
  return closing ? Result{} : result;
}

// The height of the "Apply" banner, measured before drawing the columns: it follows its text, whatever the
// language or the number of reasons.
float SettingsPanel::banner_height(float width, float scale) const {
  if (pending_text_.empty()) return 0.0F;
  const ImGuiStyle& style = ImGui::GetStyle();
  const std::string measured = french_spaces(pending_text_);
  const float text = ImGui::CalcTextSize(measured.c_str(), nullptr, false, width).y;
  // Space, rule, text, row of buttons: the spacing between each. "Discard" goes under "Apply" on a narrow
  // panel (same_line_if_fits).
  float banner = text + ImGui::GetFrameHeight() + 4.0F * style.ItemSpacing.y + 2.0F * scale;
  if (panel::button_width(apply_label(pending_cost_)) + style.ItemSpacing.x +
          panel::button_width(i18n::tr("Discard changes")) >
      width)
    banner += ImGui::GetFrameHeightWithSpacing();
  return banner;
}

void SettingsPanel::draw_window_title() const {
  const ImGuiStyle& style = ImGui::GetStyle();
  const ImRect bar = window_->TitleBarRect();
  ImFont* bold = panel::state().bold;
  ImGui::PushClipRect(bar.Min, bar.Max, false);
  ImGui::GetWindowDrawList()->AddText(bold != nullptr ? bold : ImGui::GetFont(), ImGui::GetFontSize(),
                                      {bar.Min.x + style.WindowPadding.x, bar.Min.y + style.FramePadding.y},
                                      ImGui::GetColorU32(ImGuiCol_Text), i18n::tr("Settings"));
  ImGui::PopClipRect();
}

// Classic: the categories in a column, the tabs and their page, then undo and redo (and the "Apply" banner
// when it is there) under both. False when the cross was clicked.
bool SettingsPanel::draw_columns(const PlaySettings& running, const SettingsChoices& choices,
                                 std::vector<Input>& actions, Result& result, float scale, std::int64_t now) {
  const bool keep = !panel::close_button();
  draw_window_title();
  const ImGuiStyle& style = ImGui::GetStyle();
  ImGui::PushItemWidth(-ImGui::GetWindowWidth() * 0.42F);
  page_margins_ = {};
  page_width_ = 0.0F;
  panel::state().beside = false;
  bool delay_held = false;
  bool sub_delay_held = false;
  const float footer = banner_height(ImGui::GetContentRegionAvail().x, scale) +
                       ImGui::GetFrameHeightWithSpacing() + 2.0F * style.ItemSpacing.y;
  const float column = category_column(scale);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                      ImVec2(kCategoryPadding * scale, kCategoryPadding * scale));
  ImGui::BeginChild("##categories", ImVec2(column, -footer), ImGuiChildFlags_Borders);
  ImGui::PopStyleVar();
  scroll_categories();
  draw_categories(scale);
  ImGui::EndChild();
  ImGui::SameLine();
  ImGui::BeginGroup();
  draw_tabs();
  draw_sliding_page(running, choices, actions, result, delay_held, sub_delay_held, footer, scale, now);
  ImGui::EndGroup();
  ImGui::PopItemWidth();
  draw_footer(running, choices, before_, delay_held, sub_delay_held, actions, result);
  return keep;
}

// The other themes (settings_layout.cpp): the pages in a column or a rail, a strip over the page. False when
// the cross was clicked.
bool SettingsPanel::draw_layout(const PlaySettings& running, const SettingsChoices& choices,
                                std::vector<Input>& actions, Result& result, float scale, std::int64_t now) {
  const theme::Look& look = theme::look();
  const Layout at = lay_out(scale);
  draw_backdrop(at, scale);
  bool closed = at.bar > 0.0F && draw_title_bar(at, scale);
  if (look.nav == theme::Nav::Rail) {
    draw_rail_nav(at, scale);
  } else {
    closed = draw_list_nav(at, scale) || closed;
  }
  const float parts = draw_page_parts(at, scale);
  const float width = at.page_right - at.page_left;
  const float widest = look.content_widest > 0.0F ? look.content_widest * scale : width;
  const float margin = std::max(look.page_pad * scale, (width - widest) * 0.5F);
  page_margins_ = {margin, 6.0F * scale};
  page_width_ = width - (look.window_edge > 0.0F ? 2.0F * scale : 0.0F);
  panel::state().beside = at.pane > 0.0F;
  const float inner = width - 2.0F * look.page_pad * scale;
  const bool exports = exports_from(page_);
  float footer = banner_height(inner, scale);
  if (exports) footer += ImGui::GetFrameHeightWithSpacing();
  if (footer > 0.0F) footer += 10.0F * scale;
  bool delay_held = false;
  bool sub_delay_held = false;
  footer = std::max(footer, scale) + at.foot;
  ImGui::SetCursorScreenPos({at.page_left, at.page_top + parts});
  draw_sliding_page(running, choices, actions, result, delay_held, sub_delay_held, footer, scale, now);
  closed = draw_header(at, scale) || closed;
  if (at.foot > 0.0F) draw_foot(at, scale);
  ImGui::SetCursorScreenPos({at.page_left + look.page_pad * scale, at.bottom - footer});
  // A child of the page's width: the banner wraps in it rather than in the window.
  ImGui::BeginChild("##footer", {std::max(inner, 1.0F), footer - at.foot}, ImGuiChildFlags_None,
                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
  draw_footer(running, choices, before_, delay_held, sub_delay_held, actions, result);
  ImGui::EndChild();
  draw_explained(at, scale);
  return !closed;
}

// The video darkened behind a menu laid in its middle; not while a live slider is held, which shows it.
void SettingsPanel::draw_scrim(float shown, PanelBackdrop backdrop) const {
  const float dark = theme::look().scrim;
  if (backdrop == PanelBackdrop::Screen || dark <= 0.0F) return;
  const float lit = std::clamp((shown - 0.18F) / 0.82F, 0.0F, 1.0F);
  ImGui::GetBackgroundDrawList()->AddRectFilled(
      {0.0F, 0.0F}, ImGui::GetIO().DisplaySize,
      ImGui::ColorConvertFloat4ToU32({0.0F, 0.0F, 0.0F, dark * lit}));
}

}  // namespace kirari::app::play
