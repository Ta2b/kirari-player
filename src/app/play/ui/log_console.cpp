// The console (log_console.h).
#include "app/play/ui/log_console.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include <imgui.h>
#include <imgui_internal.h>  // BringWindowToDisplayFront

#include "app/play/i18n/i18n.h"
#include "app/play/ui/card_button.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {
namespace {

// In points, but for the share of the window's height it takes at most.
constexpr float kMargin = 12.0F;
constexpr float kPad = 12.0F;
constexpr float kLeastHeight = 220.0F;
constexpr float kLeastOverBar = 150.0F;
constexpr float kHeightShare = 0.55F;
constexpr float kRowGap = 2.0F;
constexpr float kPaneFill = 0.97F;
constexpr float kCopiedS = 2.0F;
// The palettes have no colour for an error: this red reads on all their backgrounds, which are dark.
constexpr ImVec4 kErrorInk = theme::rgb(0xFF8A80);

bool is_problem(const LogLine& line) {
  return line.level >= spdlog::level::warn;
}

ImVec4 ink_of(const LogLine& line) {
  if (line.level >= spdlog::level::err) return kErrorInk;
  if (line.level == spdlog::level::warn) return theme::colors().warn;
  return line.level < spdlog::level::info ? theme::colors().text_secondary : theme::colors().text;
}

}  // namespace

// --- Lines ---

void LogConsole::toggle() {
  if (open_) {
    close();
    return;
  }
  open_ = true;
  drawn_ = false;
  to_end_ = true;
}

void LogConsole::close() {
  open_ = false;
  copied_s_ = 0.0F;
  rows_.clear();
  problems_ = 0;
  read_ = 0;
}

void LogConsole::show_problems_only(bool only) {
  if (only == problems_only_) return;
  problems_only_ = only;
  to_end_ = true;
}

bool LogConsole::shows(const Row& row) const {
  return !problems_only_ || is_problem(row.line);
}

void LogConsole::measure(Row& row) const {
  row.height = ImGui::CalcTextSize(row.shown.c_str(), nullptr, false, wrap_).y;
}

void LogConsole::read() {
  grown_ = source_.received() != read_;
  for (LogLine& line : source_.read_from(read_)) {
    if (rows_.size() == LogHistory::kKept) {
      const Row& oldest = rows_.front();
      if (shows(oldest)) dropped_ += oldest.height + kRowGap * theme::unit();
      if (is_problem(oldest.line)) --problems_;
      rows_.pop_front();
    }
    if (is_problem(line)) ++problems_;
    std::string shown = line.module + ": " + line.text;
    rows_.push_back({.line = std::move(line), .shown = std::move(shown)});
    measure(rows_.back());
  }
}

std::string LogConsole::text() const {
  std::string out;
  for (const Row& row : rows_) {
    if (!shows(row)) continue;
    const auto level = spdlog::level::to_string_view(row.line.level);
    out += row.line.time + " [";
    out.append(level.data(), level.size());
    out += "] " + row.shown + "\n";
  }
  return out;
}

// --- Window ---

void LogConsole::draw(float scale, ImVec2 bar) {
  const float s = scale;
  const ImVec2 screen = ImGui::GetIO().DisplaySize;
  const float whole = screen.y - 2.0F * kMargin * s;
  const float room = whole - bar.y >= kLeastOverBar * s ? whole - bar.y : whole;
  ImGui::SetNextWindowPos({kMargin * s, kMargin * s});
  ImGui::SetNextWindowSize(
      {std::max(screen.x - bar.x - 2.0F * kMargin * s, 1.0F),
       std::max(std::min(std::max(screen.y * kHeightShare, kLeastHeight * s), room), 1.0F)});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {kPad * s, kPad * s});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, theme::look().popup_round * s);
  // Lines are read here: nothing of the menu behind shows through, and a pane lets through a hint of the
  // video.
  ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::with_alpha(theme::colors().window,
                                                             theme::look().panel.on() ? kPaneFill : 1.0F));
  ImGui::Begin("##console", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                   ImGuiWindowFlags_NoScrollWithMouse);
  // Over the settings menu that opened it, which a click brings to the front; a list open there stays above.
  if (!ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel))
    ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
  draw_buttons();
  if (open_) draw_rows();
  ImGui::End();
  ImGui::PopStyleColor();
  ImGui::PopStyleVar(2);
  drawn_ = true;
}

void LogConsole::draw_buttons() {
  // A window too low for it leaves the room to the lines.
  if (ImGui::GetWindowHeight() >= kLeastHeight * theme::unit()) {
    ImGui::PushFont(theme::strong_font(), 0.0F);
    ImGui::TextUnformatted(i18n::tr("Console"));
    ImGui::PopFont();
  }
  copied_s_ = std::max(copied_s_ - ImGui::GetIO().DeltaTime, 0.0F);
  const std::string problems = i18n::tr_format("Warnings and errors ({})", problems_);
  const std::array<const char*, 4> labels{i18n::tr("Everything"), problems.c_str(),
                                          copied_s_ > 0.0F ? i18n::tr("Copied") : i18n::tr("Copy"),
                                          i18n::tr("Close")};
  std::array<float, 4> needs{};
  std::ranges::transform(labels, needs.begin(), card_button_width);
  const std::vector<CardSlot> slots =
      card_row(needs, ImGui::GetContentRegionAvail().x, ImGui::GetStyle().ItemSpacing.x);
  int pressed = -1;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (i > 0 && !slots[i].new_line) ImGui::SameLine();
    const bool chosen = i == (problems_only_ ? 1U : 0U);
    // The count changes under the pointer: it stays out of the button's identity.
    const std::string label = std::string(labels[i]) + "###console" + std::to_string(i);
    if (card_button(label.c_str(), slots[i].width, chosen)) pressed = static_cast<int>(i);
    if (i == 2)
      panel::tip(i18n::tr("Copy"),
                 i18n::tr("Copies the lines shown, to paste them where you ask for help. Of your "
                          "videos, they only give the file names. For a bug, \"Report a problem\" "
                          "(General > Application) also gives your card and your settings."));
  }
  if (ImGui::GetWindowHeight() >= kLeastHeight * theme::unit()) ImGui::Spacing();
  if (pressed == 0 || pressed == 1) show_problems_only(pressed == 1);
  if (pressed == 2) {
    ImGui::SetClipboardText(text().c_str());
    copied_s_ = kCopiedS;
  }
  if (pressed == 3) close();
}

void LogConsole::draw_rows() {
  const float gap = kRowGap * theme::unit();
  // The bar keeps its place, for the lines to keep their breaks, and shows once there is something to scroll.
  for (const ImGuiCol slot :
       {ImGuiCol_ScrollbarGrab, ImGuiCol_ScrollbarGrabHovered, ImGuiCol_ScrollbarGrabActive})
    ImGui::PushStyleColor(slot, scrolls_ ? ImGui::GetStyleColorVec4(slot) : ImVec4{});
  ImGui::BeginChild("##lines", {0.0F, 0.0F}, ImGuiChildFlags_None,
                    ImGuiWindowFlags_NoNav | ImGuiWindowFlags_AlwaysVerticalScrollbar);
  scrolls_ = ImGui::GetScrollMaxY() > 0.0F;
  const float times = ImGui::CalcTextSize("00:00:00").x + ImGui::GetFontSize();
  const float wrap = std::max(ImGui::GetContentRegionAvail().x - times, ImGui::GetFontSize());
  const float view = ImGui::GetWindowHeight();
  // A window resized moves the end away from who was reading it.
  if (follows_ && (view != view_ || wrap != wrap_ || ImGui::GetFontSize() != font_size_)) to_end_ = true;
  view_ = view;
  if (wrap != wrap_ || ImGui::GetFontSize() != font_size_) {
    wrap_ = wrap;
    font_size_ = ImGui::GetFontSize();
    for (Row& row : rows_) measure(row);
  }
  // Read at the end of the previous content: a reader who scrolled up keeps their place.
  const bool at_end = std::exchange(to_end_, false) || ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.0F;
  follows_ = at_end;
  read();
  const float dropped = std::exchange(dropped_, 0.0F);
  if (!at_end && dropped > 0.0F) ImGui::SetScrollY(std::max(ImGui::GetScrollY() - dropped, 0.0F));

  ImDrawList* list = ImGui::GetWindowDrawList();
  const ImVec2 start = ImGui::GetCursorScreenPos();
  const ImVec2 clip_min = list->GetClipRectMin();
  const ImVec2 clip_max = list->GetClipRectMax();
  const ImU32 quiet = ImGui::GetColorU32(theme::colors().text_secondary);
  float y = start.y;
  for (const Row& row : rows_) {
    if (!shows(row)) continue;
    if (y + row.height >= clip_min.y && y <= clip_max.y) {
      list->AddText({start.x, y}, quiet, row.line.time.c_str());
      list->AddText(ImGui::GetFont(), ImGui::GetFontSize(), {start.x + times, y},
                    ImGui::GetColorU32(ink_of(row.line)), row.shown.c_str(), nullptr, wrap_);
    }
    y += row.height + gap;
  }
  if (y == start.y) {
    panel::note(problems_only_ ? i18n::tr("No warning and no error among the last messages.")
                               : i18n::tr("No message yet."));
  } else {
    ImGui::Dummy({0.0F, y - start.y});
    if (at_end) ImGui::SetScrollHereY(1.0F);
  }
  ImGui::EndChild();
  ImGui::PopStyleColor(3);
}

}  // namespace kirari::app::play
