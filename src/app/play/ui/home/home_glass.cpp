// The home page of macOS's themes, after the row of the videos in progress in Apple's TV app: the last video
// large, the others around it, what is left of each written at the foot of its image. Glass is for what
// floats over the page, the two capsules at the top; plain in macOS.
#include <algorithm>
#include <array>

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

// The foot of an image: its title, then the play sign, how far it was watched and what is left, on one line.
void foot_of(Page& p, std::size_t index, const Rect& card, bool large) {
  const RecentRow& row = p.videos()[index];
  const float round = large ? 18.0F : 12.0F;
  const float shade = std::min(card.h, large ? 150.0F : 92.0F);
  fade(p, {card.x, card.bottom() - shade, card.w, shade}, 0.0F, 0.78F, round, ImDrawFlags_RoundCornersBottom);
  const float in = large ? 20.0F : 14.0F;
  const float line = card.bottom() - in - 4.0F;
  const Type left{.size = large ? 14.0F : 12.0F, .color = theme::rgb(0xFFFFFF, 0.92F), .strong = true};
  icon(p, Icon::Play, card.x + in + 6.0F, line, large ? 17.0F : 14.0F, kWhite);
  const float bar = card.x + in + (large ? 24.0F : 20.0F);
  // Shorter, before a wide font cuts the time left.
  const float beside = card.right() - in - bar - 10.0F - wide(row.remaining, left);
  const float length = std::clamp(beside, 24.0F, large ? 96.0F : 40.0F);
  float x = bar;
  if (row.progress >= 0.0F) {
    progress(p, index, {bar, line - 2.5F, length, 5.0F}, theme::rgb(0xFFFFFF, 0.34F), kWhite, 2.5F);
    x += length + 10.0F;
  }
  write(p, x, line, cut(row.remaining, card.right() - in - x, left), left);
  const Type title{.size = large ? 22.0F : 14.0F, .color = kWhite, .strong = true};
  write(p, card.x + in, line - (large ? 28.0F : 21.0F), cut(row.title, card.w - 2.0F * in, title), title);
}

struct Tile {
  Rect card;
  bool large = false;
};

// One, two, or a large one and the others two by two beside it.
std::vector<Tile> layout(const Page& p, float left, float top, float width) {
  const std::size_t count = std::min<std::size_t>(p.videos().size(), 5);
  std::vector<Tile> tiles;
  const float column = (width - 3.0F * kGap) / 4.0F;
  const float small = column * 0.66F;
  const auto add = [&](Rect card, bool large) { tiles.push_back({.card = card, .large = large}); };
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

  // The images first, then the panes: they read what is under both.
  std::array<Hit, 5> hits{};
  for (std::size_t k = 0; k < tiles.size(); ++k) {
    const Tile& tile = tiles[k];
    const float round = tile.large ? 18.0F : 12.0F;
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

  draw_logo(p, brand.x + 12.0F, brand.y + 9.0F, 22.0F, 5.0F);
  write(p, brand.x + 42.0F, brand.middle(), "Kirari", name);
  open_button(p, corner.x + 3.0F, corner.y + 3.0F, open, label);
  settings_button(p, corner.right() - 3.0F - push_width(gear, {}), corner.y + 3.0F, gear, {});
  write(p, left + 4.0F, top - 30.0F, i18n::tr("Continue watching"),
        {.size = 26.0F, .color = kWhite, .strong = true});
  for (std::size_t k = 0; k < tiles.size(); ++k) {
    const Rect& card = tiles[k].card;
    foot_of(p, k, card, tiles[k].large);
    cross(p, k, card.right() - 24.0F, card.y + 24.0F, hits.at(k));
  }
  const float foot = tiles.back().card.bottom() > top + tall ? tiles.back().card.bottom() : top + tall;
  write(p, left + 4.0F, foot + 28.0F, i18n::tr("Drop a file on this window to open it."),
        {.color = theme::rgb(0xFFFFFF, 0.86F)});
}

}  // namespace kirari::app::play::home
