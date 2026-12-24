// The card driving the window's screen, compared with the rendering one. On a hybrid laptop (Optimus without
// MUX, PRIME), the screen is connected to the iGPU: Vulkan presents from the RTX and the system copies each
// frame to the iGPU. No G-SYNC, extra latency and PCIe bandwidth; the BIOS's or the vendor tool's "dGPU only"
// mode avoids it. On a desktop, the cable is on the motherboard: moving it to the card avoids it.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "app/play/i18n/i18n.h"
#include "core/gpu_device.h"

struct SDL_Window;

namespace kirari::app::play {

struct ScreenCard {
  std::string name;      // "Intel(R) UHD Graphics" under Windows; "PCI 8086:a7a0" under Linux
  bool renders = false;  // the rendering card also drives the screen
};

// Linux: the card of a DRM connector ("card1-DP-2": card1); empty if it names none. Pure.
std::string drm_card_of(std::string_view connector);

// The card of the window's screen; nothing if it does not read (macOS, a single card, no sysfs). connector:
// that of DisplayFacts (Linux). Window's thread.
std::optional<ScreenCard> screen_card(SDL_Window* window, std::string_view connector,
                                      const GpuDevice& render);

// The log sentence: "screen on card X, rendering on Y". Pure.
std::string screen_card_line(const ScreenCard& card, std::string_view render_name);

// The mismatch deserves an on-screen warning when the copy costs: 4K and above, or 144 Hz and above. Pure.
constexpr bool screen_card_warns(const ScreenCard& card, int display_height, double display_hz) {
  return !card.renders && (display_height >= 2160 || display_hz >= 143.5);
}

// What the user can do about it, once per pair of cards (notices.toml), whatever the answer: a Linux laptop
// or one whose external port is wired to the iGPU has no other mode to switch to. desktop: no battery, hence
// no "dGPU only" mode.
i18n::Translated screen_card_notice(const std::filesystem::path& notices, const ScreenCard& card,
                                    std::string_view render_name, bool desktop);

// When the chain opens: the screen's card in the log, and the sentence for the screen when the copy costs.
// notices empty (a scripted run): the log only.
i18n::Translated note_render_device(SDL_Window* window, std::string_view connector, const GpuDevice& render,
                                    const std::filesystem::path& notices);

}  // namespace kirari::app::play
