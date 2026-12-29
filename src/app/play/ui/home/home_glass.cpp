// The home page of macOS's themes, after Apple TV's "Up Next": the last video large, the others around it,
// each with its name in a capsule; glass on the video's own colours in Liquid Glass, plain in macOS.
#include <algorithm>
#include <array>
#include <numbers>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/glass_windows.h"
#include "app/play/ui/home/home_page.h"

namespace kirari::app::play::home {
namespace {

constexpr ImVec4 kWhite = theme::rgb(0xFFFFFF);
constexpr float kGap = 16.0F;
constexpr float kCapsule = 40.0F;

bool lets_through(const Page& p) {
  return theme::look().bar.on() && !p.covered;
}

// A capsule, in glass or plain.
void pane(Page& p, const Rect& r, float round) {
  if (!lets_through(p)) {
    fill(p, r, theme::look().bar.on() ? theme::rgb(0x101014, 0.60F) : theme::rgb(0x1C1C20, 0.80F), round);
    return outline(p, r, theme::rgb(0xFFFFFF, 0.24F), round);
  }
  draw_pane(p.list, theme::look().bar, p.at(r.x, r.y), p.at(r.right(), r.bottom()),
            std::min(round, r.h * 0.5F) * p.unit, ImGui::GetStyle().Alpha);
}

Push capsule_button(bool strong) {
  return {.height = 34.0F,
          .pad = 11.0F,
          .round = 17.0F,
          .icon = 19.0F,
          .text = 14.0F,
          .strong = strong,
          .lit = theme::rgb(0xFFFFFF, 0.16F),
          .ink = kWhite};
}

// How far the video was watched, around the play sign.
void ring(Page& p, std::size_t index, float x, float y, float radius) {
  const float share = std::max(p.videos()[index].progress, 0.0F);
  const ImVec2 centre = p.at(x, y);
  const float r = radius * p.unit;
  const float thick = std::max(1.5F, 2.5F * p.unit);
  constexpr float kTop = -0.5F * std::numbers::pi_v<float>;
  p.list->AddCircleFilled(centre, r, ImGui::GetColorU32(theme::rgb(0x000000, 0.34F)));
  p.list->AddCircle(centre, r - thick * 0.5F, ImGui::GetColorU32(theme::rgb(0xFFFFFF, 0.28F)), 0, thick);
  if (share > 0.0F) {
    p.list->PathArcTo(centre, r - thick * 0.5F, kTop, kTop + share * 2.0F * std::numbers::pi_v<float>);
    p.list->PathStroke(ImGui::GetColorU32(kWhite), ImDrawFlags_None, thick);
  }
  icon(p, Icon::Play, x + radius * 0.04F, y, radius * 0.95F, kWhite);
}

struct Tile {
  Rect card;
  Rect cap;
  bool large = false;
};

// One, two, or a large one and the others two by two beside it.
std::vector<Tile> layout(const Page& p, float left, float top, float width) {
  const std::size_t count = std::min<std::size_t>(p.videos().size(), 5);
  std::vector<Tile> tiles;
  const float column = (width - 3.0F * kGap) / 4.0F;
  const float small = column * 0.66F;
  const auto add = [&](Rect card, bool large) {
    const float in = large ? 14.0F : 8.0F;
    const float cap = large ? 68.0F : 48.0F;
    tiles.push_back({.card = card,
                     .cap = {card.x + in, card.bottom() - in - cap, card.w - 2.0F * in, cap},
                     .large = large});
  };
  if (count <= 2 || p.width < 700.0F) {
    const float each = count == 1 || p.width < 700.0F ? std::min(width, 720.0F) : (width - kGap) * 0.5F;
    float x = left + (count == 1 || p.width < 700.0F ? (width - each) * 0.5F : 0.0F);
    float y = top;
    for (std::size_t k = 0; k < count; ++k) {
      add({x, y, each, each * 9.0F / 16.0F}, true);
      if (p.width < 700.0F)
        y += each * 9.0F / 16.0F + kGap;
      else
        x += each + kGap;
    }
    return tiles;
  }
  add({left, top, column * 2.0F + kGap, small * 2.0F + kGap}, true);
  for (std::size_t k = 1; k < count; ++k) {
    const auto at = static_cast<float>(k - 1);
    // Three videos: the two at the right take the whole of their column.
    const bool stacked = count == 3;
    const std::size_t line = (k - 1) / 2;
    const float across = stacked ? 0.0F : static_cast<float>((k - 1) % 2);
    const float down = stacked ? at : static_cast<float>(line);
    const float w = stacked || (count == 4 && k == 3) ? column * 2.0F + kGap : column;
    add({left + (2.0F + across) * (column + kGap), top + down * (small + kGap), w, small}, false);
  }
  return tiles;
}

}  // namespace

void glass(Page& p) {
  const Rect whole{0.0F, 0.0F, p.width, std::max(p.height, 4000.0F)};
  fill(p, whole, theme::rgb(0x101014));
  if (p.videos().empty()) {
    Push main = capsule_button(true);
    main.height = kCapsule;
    main.round = kCapsule * 0.5F;
    main.pad = 18.0F;
    main.rest = theme::accent();
    main.lit = theme::mix(theme::accent(), kWhite, 0.14F);
    main.ink = theme::on_accent();
    Push quiet = main;
    quiet.rest = theme::rgb(0xFFFFFF, 0.14F);
    quiet.lit = theme::rgb(0xFFFFFF, 0.22F);
    quiet.ink = kWhite;
    return welcome(p, main, quiet);
  }
  blurred(p, 0, {0.0F, 0.0F, p.width, p.height});
  fill(p, {0.0F, 0.0F, p.width, p.height}, theme::rgb(0x000000, 0.46F));

  const float width = std::min(1116.0F, p.width - 64.0F);
  const float left = (p.width - width) * 0.5F;
  const float tall = (width - 3.0F * kGap) / 4.0F * 0.66F * 2.0F + kGap;
  const float top = std::max((p.height - tall) * 0.5F + 28.0F, 124.0F);
  const std::vector<Tile> tiles = layout(p, left, top, width);

  // The images first, then every pane, then what is written on them: a pane reads what is under all of them.
  std::array<Hit, 5> hits{};
  for (std::size_t k = 0; k < tiles.size(); ++k) {
    const Tile& tile = tiles[k];
    const float round = tile.large ? 30.0F : 24.0F;
    hits.at(k) = video(p, k, tile.card);
    still(p, k, tile.card, round);
    if (hits.at(k).lit()) fill(p, tile.card, theme::rgb(0xFFFFFF, 0.08F), round);
    if (hits.at(k).chosen) outline(p, tile.card, kWhite, round, 3.0F);
  }
  const Push open = capsule_button(true);
  Push gear = capsule_button(false);
  gear.pad = 8.0F;
  const std::string_view label = i18n::tr("Open a video");
  const float tools = push_width(open, label) + push_width(gear, {}) + 6.0F;
  const Rect corner{p.width - 14.0F - tools, 14.0F, tools, kCapsule};
  const Type name{.size = 13.5F, .color = kWhite, .strong = true};
  const Rect brand{14.0F, 14.0F, wide("Kirari", name) + 58.0F, kCapsule};
  pane(p, corner, kCapsule * 0.5F);
  pane(p, brand, kCapsule * 0.5F);
  for (const Tile& tile : tiles) pane(p, tile.cap, tile.large ? 24.0F : 17.0F);

  draw_logo(p, brand.x + 12.0F, brand.y + 9.0F, 22.0F, 5.0F);
  write(p, brand.x + 42.0F, brand.middle(), "Kirari", name);
  open_button(p, corner.x + 3.0F, corner.y + 3.0F, open, label);
  settings_button(p, corner.right() - 3.0F - push_width(gear, {}), corner.y + 3.0F, gear, {});
  write(p, left + 4.0F, top - 38.0F, i18n::tr("Up next"), {.size = 34.0F, .color = kWhite, .strong = true});
  for (std::size_t k = 0; k < tiles.size(); ++k) {
    const Tile& tile = tiles[k];
    const RecentRow& row = p.videos()[k];
    const float disc = tile.large ? 21.0F : 16.0F;
    const Type title{.size = tile.large ? 20.0F : 14.0F, .color = kWhite, .strong = true};
    const float x = tile.cap.x + (tile.large ? 20.0F : 14.0F);
    const float room = tile.cap.w - 2.0F * disc - (tile.large ? 52.0F : 34.0F);
    write(p, x, tile.cap.middle() - (tile.large ? 11.0F : 9.0F), cut(row.title, room, title), title);
    write(p, x, tile.cap.middle() + (tile.large ? 14.0F : 10.0F), row.remaining,
          {.size = tile.large ? 14.0F : 12.0F, .color = theme::rgb(0xFFFFFF, 0.90F)});
    ring(p, k, tile.cap.right() - disc - (tile.large ? 14.0F : 8.0F), tile.cap.middle(), disc);
    cross(p, k, tile.card.right() - 24.0F, tile.card.y + 24.0F, hits.at(k));
  }
  const float foot = tiles.back().card.bottom() > top + tall ? tiles.back().card.bottom() : top + tall;
  write(p, left + 4.0F, foot + 28.0F, i18n::tr("Drop a file on this window to open it."),
        {.color = theme::rgb(0xFFFFFF, 0.86F)});
}

}  // namespace kirari::app::play::home
