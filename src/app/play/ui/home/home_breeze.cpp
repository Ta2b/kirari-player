// Breeze's home page, after Dolphin and Plasma's own windows: a toolbar, the folders of the videos as places
// in a column, the last video in a frame tinted by its image, the others in a grid.
#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/home/home_page.h"
#include "core/utf8_path.h"

namespace kirari::app::play::home {
namespace {

constexpr float kTools = 50.0F;
constexpr float kPlaces = 228.0F;
constexpr ImVec4 kHead = theme::rgb(0x292C30);
constexpr ImVec4 kSide = theme::rgb(0x141618);
constexpr ImVec4 kInk = theme::rgb(0xFCFCFC);
constexpr ImVec4 kDim = theme::rgb(0xB3BAC2);
constexpr ImVec4 kLine = theme::rgb(0xFCFCFC, 0.20F);

Push tool() {
  return {.height = 34.0F,
          .pad = 12.0F,
          .round = 5.0F,
          .icon = 20.0F,
          .text = 13.5F,
          .rest = theme::rgb(0x31353A),
          .lit = theme::mix(theme::rgb(0x31353A), theme::accent(), 0.30F),
          .ink = kInk,
          .edge = theme::rgb(0xFCFCFC, 0.24F)};
}

// The folders of the videos, in the order of the list.
std::vector<std::filesystem::path> folders(const Page& p) {
  std::vector<std::filesystem::path> found;
  for (const RecentRow& row : p.videos())
    if (std::filesystem::path folder = row.file.parent_path(); !std::ranges::contains(found, folder))
      found.push_back(std::move(folder));
  return found;
}

bool place_line(Page& p, float y, Icon sign, const std::string& name, std::size_t count, bool current) {
  const Rect r{5.0F, y, kPlaces - 10.0F, 34.0F};
  ImGui::PushID(name.c_str());
  ImGui::SetCursorScreenPos(p.at(r.x, r.y));
  const bool pressed = ImGui::InvisibleButton("##place", {r.w * p.unit, r.h * p.unit});
  const bool over = ImGui::IsItemHovered();
  ImGui::PopID();
  if (current) fill(p, r, theme::accent_deep(), 5.0F);
  if (current || over) outline(p, r, theme::accent(), 5.0F);
  icon(p, sign, r.x + 20.0F, r.middle(), 20.0F, kInk);
  const std::string number = std::to_string(count);
  const Type small{.size = 12.5F, .color = current ? kInk : kDim};
  write(p, r.right() - 10.0F - wide(number, small), r.middle(), number, small);
  const Type type{.size = 13.5F, .color = kInk};
  write(p, r.x + 40.0F, r.middle(), cut(name, r.w - 78.0F, type), type);
  return pressed;
}

void places(Page& p, float top) {
  fill(p, {0.0F, top, kPlaces, std::max(p.height, 4000.0F)}, kSide);
  fill(p, {kPlaces, top, 1.0F, std::max(p.height, 4000.0F)}, kLine);
  write(p, 14.0F, top + 20.0F, i18n::tr("Places"), {.size = 13.0F, .color = kDim});
  float y = top + 36.0F;
  const std::vector<std::filesystem::path> found = folders(p);
  if (!std::ranges::contains(found, p.view.place)) p.view.place.clear();
  if (place_line(p, y, Icon::Play, i18n::tr("All videos"), p.videos().size(), p.view.place.empty()))
    p.view.place.clear();
  if (found.size() < 2) return;
  for (const std::filesystem::path& folder : found) {
    y += 36.0F;
    const auto count = static_cast<std::size_t>(std::ranges::count_if(
        p.videos(), [&](const RecentRow& row) { return row.file.parent_path() == folder; }));
    if (place_line(p, y, Icon::Folder, core::to_utf8(folder.filename()), count, p.view.place == folder))
      p.view.place = folder;
  }
}

void hero(Page& p, std::size_t index, const Rect& r) {
  const RecentRow& row = p.videos()[index];
  const Hit hit = video(p, index, r);
  fill(p, r, kHead, 6.0F);
  blurred(p, index, r, 6.0F);
  fill(p, r, theme::rgb(0x000000, 0.52F), 6.0F);
  outline(p, r, hit.lit() ? theme::accent() : kLine, 6.0F, hit.chosen ? 2.0F : 1.0F);
  const float tall = r.h - 44.0F;
  const Rect image{r.x + 22.0F, r.y + 22.0F, tall * 16.0F / 9.0F, tall};
  still(p, index, image, 5.0F);
  outline(p, image, theme::rgb(0xFCFCFC, 0.18F), 5.0F);
  const float x = image.right() + 28.0F;
  const float room = r.right() - x - 24.0F;
  const Type title{.size = 25.0F, .color = kInk};
  float y = r.middle() - 64.0F;
  write(p, x, y, i18n::tr("Continue watching"), {.size = 13.0F, .color = theme::rgb(0xE4E8EB)});
  write(p, x, y + 27.0F, cut(row.title, room, title), title);
  write(p, x, y + 54.0F, row.remaining, {.size = 13.0F, .color = theme::rgb(0xE4E8EB)});
  progress(p, index, {x, y + 78.0F, std::min(300.0F, room), 6.0F}, theme::rgb(0xFCFCFC, 0.24F),
           theme::accent(), 3.0F);
  ImGui::SetNextItemAllowOverlap();
  if (push(p, "##resume_now", x, y + 102.0F, tool(), Icon::Play, i18n::tr("Resume")))
    p.view.open_recent = index;
  cross(p, index, r.right() - 24.0F, r.y + 24.0F, hit);
}

void card(Page& p, std::size_t index, const Rect& r) {
  const RecentRow& row = p.videos()[index];
  const Hit hit = video(p, index, r);
  const Rect image{r.x, r.y, r.w, r.w * 9.0F / 16.0F};
  if (hit.lit())
    fill(p, {r.x - 6.0F, r.y - 6.0F, r.w + 12.0F, r.h + 8.0F}, theme::with_alpha(theme::accent(), 0.30F),
         6.0F);
  still(p, index, image, 5.0F);
  outline(p, image, hit.lit() ? theme::accent() : theme::rgb(0xFCFCFC, 0.18F), 5.0F,
          hit.chosen ? 2.0F : 1.0F);
  progress(p, index, {image.x + 6.0F, image.bottom() - 12.0F, image.w - 12.0F, 6.0F},
           theme::rgb(0x141618, 0.86F), theme::accent(), 3.0F);
  const Type title{.size = 13.5F, .color = kInk};
  const float x = r.x + r.w * 0.5F;
  write_centred(p, x, image.bottom() + 17.0F, cut(row.title, r.w, title), title);
  write_centred(p, x, image.bottom() + 36.0F, row.remaining, {.size = 12.0F, .color = kDim});
  cross(p, index, r.right() - 20.0F, r.y + 20.0F, hit);
}

void toolbar(Page& p, float side) {
  fill(p, {0.0F, 0.0F, p.width, kTools}, kHead);
  fill(p, {0.0F, kTools - 1.0F, p.width, 1.0F}, kLine);
  Push open = tool();
  const std::string_view label = i18n::tr("Open a video");
  // As wide as the column under it.
  if (side > 0.0F) open.pad += std::max((side - 14.0F - push_width(open, label)) * 0.5F, 0.0F);
  open_button(p, 7.0F, 8.0F, open, label);
  Push flat = tool();
  flat.rest = {};
  flat.edge = {};
  const std::string_view settings = i18n::tr("Settings");
  settings_button(p, p.width - 8.0F - push_width(flat, settings), 8.0F, flat, settings);
  if (side <= 0.0F) return;
  const std::string where =
      p.view.place.empty() ? std::string(i18n::tr("All videos")) : core::to_utf8(p.view.place.filename());
  const Type title{.size = 18.0F, .color = kInk};
  write(p, side + 24.0F, kTools * 0.5F, cut(where, p.width - side - 200.0F, title), title);
}

}  // namespace

void breeze(Page& p) {
  fill(p, {0.0F, 0.0F, p.width, std::max(p.height, 4000.0F)}, theme::rgb(0x1B1E20));
  if (p.videos().empty()) return welcome(p, tool(), tool());
  const float side = p.width >= 860.0F ? kPlaces : 0.0F;
  if (side > 0.0F)
    places(p, kTools);
  else
    p.view.place.clear();

  std::vector<std::size_t> shown;
  for (std::size_t k = 0; k < p.videos().size(); ++k)
    if (p.view.place.empty() || p.videos()[k].file.parent_path() == p.view.place) shown.push_back(k);

  const float left = side + 24.0F;
  const float width = p.width - left - 12.0F - 12.0F;
  float y = kTools + 22.0F;
  const float tall = std::clamp(p.height * 0.317F, 190.0F, 300.0F);
  hero(p, shown.front(), {left, y, width, tall});
  y += tall + 24.0F;
  constexpr float kGap = 24.0F;
  const std::size_t columns = std::max<std::size_t>(static_cast<std::size_t>((width + kGap) / 260.0F), 2);
  const float each = (width - kGap * static_cast<float>(columns - 1)) / static_cast<float>(columns);
  const float step = each * 9.0F / 16.0F + 72.0F;
  for (std::size_t k = 1; k < shown.size(); ++k) {
    const std::size_t at = k - 1;
    const std::size_t line = at / columns;
    card(p, shown[k],
         {left + static_cast<float>(at % columns) * (each + kGap), y + static_cast<float>(line) * step, each,
          each * 9.0F / 16.0F + 48.0F});
  }
  // The bar at the foot, as Dolphin's: a small frame in the corner of the view.
  const std::string status = i18n::tr("Drop a file on this window to open it.");
  const Type small{.size = 12.5F, .color = theme::rgb(0xDFE3E6)};
  const Rect chip{side + 6.0F, std::max(p.height - 32.0F, p.bottom + 14.0F), wide(status, small) + 20.0F,
                  26.0F};
  fill(p, chip, kHead, 5.0F);
  outline(p, chip, kLine, 5.0F);
  write(p, chip.x + 10.0F, chip.middle(), status, small);
  toolbar(p, side);
}

}  // namespace kirari::app::play::home
