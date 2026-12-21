// Colours and grade of the libplacebo screen: the source's space, the grade of each target (PQ or SDR at its
// exponent) and the measurement of the true black ramp. Opening in placebo_open.cpp, presentation in
// placebo_screen.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_vulkan.h>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/vulkan.h>

#include "app/play/player/options.h"
#include "app/play/screen/placebo_impl.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/osd_text.h"
#include "core/clock.h"
#include "core/log.h"
#include "render/display_model.h"
#include "render/output_tune.h"

namespace kirari::app::play {
namespace {

// --- Colour spaces and a target's grade ---

// Nits of a PQ code (ST 2084).
double pq_nits(double e) {
  const double p = std::pow(std::clamp(e, 0.0, 1.0), 1.0 / 78.84375);
  return 10000.0 * std::pow(std::max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);
}

// The transfer exponent of an SDR BT.709 target; nothing if the grade cannot work there.
std::optional<double> sdr_gamma(const pl_color_space& color) {
  if (color.primaries != PL_COLOR_PRIM_BT_709) return std::nullopt;
  switch (color.transfer) {
    case PL_COLOR_TRC_SRGB:
    case PL_COLOR_TRC_GAMMA22:
      return 2.2;
    case PL_COLOR_TRC_BT_1886:
    case PL_COLOR_TRC_GAMMA24:
      return 2.4;
    default:
      return std::nullopt;
  }
}

// A target's grade: that of PQ; towards an SDR screen, the PQ rendering brought back to SDR
// (GradeChoice::sdr_anime), at the target's exponent.
std::optional<render::GradeParams> grade_for(const render::GradeChoice& choice, const pl_color_space& color) {
  if (color.transfer == PL_COLOR_TRC_PQ) return choice.pq;
  const std::optional<double> gamma = sdr_gamma(color);
  if (!gamma || !choice.sdr_anime) return std::nullopt;
  render::GradeParams params = *choice.sdr_anime;
  params.sdr_gamma = *gamma;
  return params;
}

pl_color_space color_space_of(const ColorInfo& color) {
  pl_color_space space{};
  switch (color.primaries) {
    case Primaries::Bt709:
      space.primaries = PL_COLOR_PRIM_BT_709;
      break;
    case Primaries::Bt601_625:
      space.primaries = PL_COLOR_PRIM_BT_601_625;
      break;
    case Primaries::Bt601_525:
      space.primaries = PL_COLOR_PRIM_BT_601_525;
      break;
    case Primaries::Bt2020:
      space.primaries = PL_COLOR_PRIM_BT_2020;
      break;
    case Primaries::DciP3:
      space.primaries = PL_COLOR_PRIM_DCI_P3;
      break;
    case Primaries::DisplayP3:
      space.primaries = PL_COLOR_PRIM_DISPLAY_P3;
      break;
  }
  switch (color.transfer) {
    case Transfer::Bt1886:
      space.transfer = PL_COLOR_TRC_BT_1886;
      break;
    case Transfer::Srgb:
      space.transfer = PL_COLOR_TRC_SRGB;
      break;
    case Transfer::Linear:
      space.transfer = PL_COLOR_TRC_LINEAR;
      break;
    case Transfer::Pq:
      space.transfer = PL_COLOR_TRC_PQ;
      break;
    case Transfer::Hlg:
      space.transfer = PL_COLOR_TRC_HLG;
      break;
  }
  if (color.hdr) {  // the source's peak and light (TrueHDR: the peak it was given)
    space.hdr.max_luma = color.hdr->max_luminance;
    space.hdr.min_luma = color.hdr->min_luminance;
    space.hdr.max_cll = color.hdr->max_cll;
    space.hdr.max_fall = color.hdr->max_fall;
  }
  return space;
}

}  // namespace

// --- Source, finishing and Anime4K ---

void PlaceboScreen::set_source_color(const ColorInfo& color) {
  const pl_color_space space = color_space_of(color);
  if (!pl_color_space_equal(&space, &impl_->source)) ++impl_->grade_serial;
  impl_->source = space;
}

void PlaceboScreen::set_sample_aspect(double sar) {
  impl_->sample_aspect = std::isfinite(sar) && sar > 0.0 ? sar : 1.0;
}

void PlaceboScreen::set_finish(FinalScaler scaler, bool deband, int sharpness) {
  impl_->final_scaler = scaler;
  impl_->deband = deband;
  impl_->sharpness = std::clamp(sharpness, 0, 100);
  if (impl_->sharpen) impl_->sharpen->set_strength(impl_->sharpness / 100.0);
}

void PlaceboScreen::set_grain(int percent) {
  if (impl_->film_grain) impl_->film_grain->set_strength(std::clamp(percent, 0, 100) / 100.0);
}

void PlaceboScreen::set_flash_dims(FlashDims dims) {
  impl_->flash_dims = std::move(dims);
}

std::expected<void, Refusal> PlaceboScreen::set_anime4k(const std::optional<render::Anime4kChoice>& choice) {
  if (!choice) {
    impl_->anime4k.reset();
    return {};
  }
  if (impl_->anime4k && impl_->anime4k->choice() == *choice) return {};
  impl_->anime4k.reset();
  auto made = render::Anime4k::create(impl_->vk->gpu, *choice);
  if (!made) return std::unexpected(std::move(made.error()));
  impl_->anime4k.emplace(std::move(*made));
  return {};
}

std::span<const pl_hook* const> PlaceboScreen::anime4k_hooks() const {
  if (!impl_->anime4k) return {};
  return impl_->anime4k->hooks();
}

// --- Choosing the grade ---

void PlaceboScreen::set_grade(const render::GradeChoice& choice) {
  impl_->grade_next.reset();
  impl_->grade_choice = choice;
  impl_->select_grade(impl_->target_color);
}

void PlaceboScreen::set_grade_after(const render::GradeChoice& choice, const RingFrame& after) {
  if (after.pts_us == kNoPts) {
    set_grade(choice);
    return;
  }
  Impl& s = *impl_;
  if (!s.grade_next) s.grade_next_since_us = host_now_us();  // a series of changes keeps its start
  s.grade_next = choice;
  s.grade_next_pts = after.pts_us;
  s.grade_next_epoch = after.epoch;
}

void PlaceboScreen::Impl::take_next_grade(const RingFrame* frame) {
  if (!grade_next) return;
  constexpr std::int64_t kWaitUs = 250'000;
  const bool due = frame == nullptr || frame->epoch != grade_next_epoch || frame->pts_us == kNoPts ||
                   frame->pts_us > grade_next_pts || host_now_us() - grade_next_since_us > kWaitUs;
  if (!due) return;
  grade_choice = *grade_next;
  grade_next.reset();
}

std::expected<void, Refusal> PlaceboScreen::set_looks(
    const std::array<const render::CubeLut*, render::kLookSlots>& luts) {
  if (!impl_->grade) return refuse(RefusalCode::HdrUnavailable, "look: no grade on this output");
  if (auto set = impl_->grade->set_looks(luts); !set) return set;
  ++impl_->grade_serial;
  impl_->select_grade(impl_->target_color);  // the look's parameters go back into the new hook
  return {};
}

void PlaceboScreen::Impl::select_grade(const pl_color_space& target) {
  std::optional<render::GradeParams> params = grade_for(grade_choice, target);
  const std::optional<bool> before = grade_loaded_pq;
  grade_loaded_pq.reset();
  if (grade && params) {
    if (*params != grade->params()) {
      grade->set_params(*params);
      ++grade_serial;
    }
    note_look_path(*params);
    grade_loaded_pq = target.transfer == PL_COLOR_TRC_PQ;
  }
  if (grade_loaded_pq != before) ++grade_serial;
}

// The look's path in the log, at each change: the 129³-point table (one read per pixel) or the stack LUT by
// LUT, and why. The end profile only says it through the pass's name, and the stack is expensive (measured at
// 165 Hz: 3.2 ms per frame in 4K out of the grade's 3.7).
void PlaceboScreen::Impl::note_look_path(const render::GradeParams& params) {
  if (std::ranges::none_of(params.look_mixes, [](double mix) { return mix > 0.0; })) return;
  const bool wanted = params.look_table > 0.5;
  const bool active = grade && grade->look_table_active();  // called under "if (grade && params)"
  const int path = active ? 0 : wanted ? 1 : 2;
  if (std::exchange(look_path_noted, path) == path) return;
  if (active) {
    channel->info("look: 129³-point table, one read per pixel");
  } else if (wanted) {
    channel->warn(
        "look: table refused by the GPU, stack LUT by LUT (look pass several times more expensive)");
  } else {
    channel->info(
        "look: stack LUT by LUT, \"LUT in a single table\" setting off (look pass several "
        "times more expensive)");
  }
}

// --- "kwin" pass and HDR10 metadata ---

// KDE's SDR brightness the "kwin" pass imitates: that of the screen contract (read from KDE) when
// --hdr-metadata has no value and KDE gives it, otherwise the option's.
double PlaceboScreen::Impl::sdr_reference() const {
#if defined(_WIN32)
  // Windows does not apply its SDR white to an application's PQ: content = screen (k = 1), the pass
  // compresses like KWin at 203 nits, towards the screen's peak read from DXGI.
  return render::kContentReferenceNits;
#else
  if (kde_sdr_auto && contract && contract->from_compositor) return contract->reference_nits;
  if (kde_sdr_nits) return *kde_sdr_nits;
  // Without KDE (GNOME, Hyprland, Sway…): no known SDR white, PQ goes through as is as under Windows (content
  // = screen, k = 1), and the pass compresses towards the screen's peak.
  return render::kContentReferenceNits;
#endif
}

// The last pass (compression towards the screen's peak, then the highlights) and the metadata: wherever the
// output is in PQ, except with --no-hdr-metadata. Without it, the LUT asks for about 6,000 nits for a white
// and any compositor that does not compress itself (GNOME, Hyprland) clips beyond 75 % of the code.
bool PlaceboScreen::Impl::kwin_metadata() const {
  return kde_sdr_auto || kde_sdr_nits.has_value();
}

void PlaceboScreen::Impl::match_kwin() {
  if (!grade || swapchain == nullptr) return;
  if (sdr_forced) {  // swapchain in SDR: nothing to announce, and an announcement would put it back into
                     // HDR10
    if (kwin_applied) ++grade_serial;
    kwin_applied.reset();
    grade->set_kwin_match(std::nullopt);
    return;
  }
  const bool on = kwin_metadata() && hdr_output && grade_loaded_pq == true;
  // The grade's peak is in content units; the pass clips at the panel's peak, and the output announces the
  // content's: KWin brings it back to its white (render::kwin_hint).
  const render::GradeParams& params = grade->params();
  const double peak = params.peak;
  const double reference = sdr_reference();
  const render::KwinHint hint = render::kwin_hint(peak, reference);
  const std::optional<render::Grade::KwinMatch> match =
      on ? std::optional(render::Grade::KwinMatch{.reference = reference, .peak = hint.panel_peak_nits})
         : std::nullopt;
  // At each presentation, nothing is redone as long as the pairing does not change (Grade knows it).
  if (match != kwin_applied) ++grade_serial;
  kwin_applied = match;
  grade->set_kwin_match(match);
  // Without a grade on an HDR10 output (source already HDR, or grade off), and without an announcement,
  // libplacebo would believe the target is at 10,000 nits and would let the screen clip a source mastered
  // higher than it. The screen contract's peak is therefore announced, and libplacebo brings the source back
  // to that peak.
  const bool bare = !on && kwin_metadata() && hdr_output && grade_loaded_pq != true && contract.has_value();
  const double max_nits = on ? hint.max_content_nits : bare ? contract->content_peak_nits() : 0.0;
  // MaxFALL: the screen contract's when it knows it (the limiter's full screen), otherwise the real average
  // of an all-white frame: the surface white the last pass renders, in content units (at the fixed lift, not
  // the shot's: the announcement does not move at each cut). Without the last pass (`on` false), nothing.
  const double max_fall = on ? announced_fall(max_nits, reference) : 0.0;
  if (max_nits == hinted_max_nits && max_fall == hinted_max_fall) return;
  hinted_max_nits = max_nits;
  hinted_max_fall = max_fall;
  pl_color_space space = pl_color_space_hdr10;
  if (max_nits > 0.0) {
    space.hdr.max_luma = static_cast<float>(max_nits);
    space.hdr.min_luma = 0.0001F;
    space.hdr.max_cll = static_cast<float>(max_nits);
    space.hdr.max_fall = static_cast<float>(max_fall);  // 0 without a grade: unknown, not announced
  }
  pl_swapchain_colorspace_hint(swapchain, &space);
  channel->info(
      "--hdr-metadata: announced maximum {:.0f} nits, MaxFALL {:.0f} (peak {:.0f}, SDR white {:.0f})",
      max_nits, max_fall, peak, reference);
}

double PlaceboScreen::Impl::announced_fall(double max_nits, double reference) {
  const double contract_fall = contract ? render::contract_metadata(*contract).max_fall : 0.0;
  if (contract_fall > 0.0) return std::min(max_nits, contract_fall);
  if (!grade) return 0.0;  // without a grade, the rendered white is not known: MaxFALL not announced
  const std::optional<render::OutputTune> tune = grade->output();
  return std::min(max_nits, tune ? tune->white * render::kContentReferenceNits / reference : max_nits);
}

// --- Grade of each presentation ---

void PlaceboScreen::Impl::ready_grade(const RingFrame* frame) {
  take_next_grade(frame);
  select_grade(target_color);
  match_kwin();
  publish_source_grade(target_color);
}

// The grade before the warp follows the screen, always where it applies: on a graded output, HDR10 or SDR,
// without Anime4K (it enlarges the SDR source before the grade, and an already graded frame would reach it).
// Sharpening does not set it aside: it stays on screen, on the frame enlarged by the display, after the grade
// (render/sharpen.h). In SDR too: grading each source once rather than each presentation gains 13 % in
// playback under Vulkan there (RTX 4070 Ti, Windows, rc.51, five ABBA pairs, 97.9 → 111.0 fps), and the first
// source of a shot, graded with the previous shot, cannot be told apart (docs/anime-hdr.md).
void PlaceboScreen::Impl::publish_source_grade(const pl_color_space& target) {
  SourceGradeState state;
  if (!grade || !graded(target)) {
    state.off = "no grade on this output";
  } else if (anime4k) {
    state.off = "Anime4K";
  } else if (frame_grain && film_grain && film_grain->strength() > 0.0) {
    state.off = "grain AV1";  // grain is added back on screen, before the grade: not on an already graded
                              // frame
  } else {
    state.params = grade->params();
    state.looks = grade->shared_looks();
    state.kwin = kwin_applied;
  }
  state.source = source;
  state.target = target;
  state.output = graded_outputs.publish(target);
  state.deband = deband;
  source_grade_share->put(std::move(state));
}

bool PlaceboScreen::Impl::graded(const pl_color_space& target) const {
  const bool pq = target.transfer == PL_COLOR_TRC_PQ;
  return grade && grade_loaded_pq == pq && (pq || sdr_gamma(target).has_value());
}

// --- True black ramp ---

namespace {
// The nits of an SDR code read at the ramp's output. SDR output of the anime method: true black works on the
// PQ frame, which the last pass divides by tm_white; a code there is thus worth code^gamma × tm_white.
// Without this pass (sdr_tm off), the scale is the peak.
double sdr_code_nits(const render::GradeParams& params, double code) {
  return std::pow(code, params.sdr_gamma) * (params.sdr_tm > 0.5 ? params.tm_white : params.peak);
}
}  // namespace

std::expected<std::vector<double>, Refusal> PlaceboScreen::grade_ramp(std::span<const float> levels) {
  Impl& s = *impl_;
  if (!s.grade || !s.graded(s.target_color))
    return refuse(RefusalCode::HdrUnavailable, "true black ramp: no grade on this output");
  const pl_gpu gpu = s.vk->gpu;
  if (s.ramp_renderer == nullptr) s.ramp_renderer = pl_renderer_create(s.log, gpu);
  if (!s.ramp_grade) {
    auto grade = render::Grade::create(gpu);
    if (!grade) return std::unexpected(std::move(grade.error()));
    s.ramp_grade.emplace(std::move(*grade));
  }
  render::GradeParams params = s.grade->params();
  params.black_lo = 0.0;  // true black aligns to what comes out without it
  params.black_hi = 0.0;
  // The ramp also goes through the LUT stack, which true black follows on screen; measured without it, its
  // thresholds would crush the first eight steps a second time. The same LUTs, at the same intensities.
  // Shared with the screen and compared by identity: neither a copy nor an 8 MB comparison at each ramp.
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks = s.grade->shared_looks();
  if (s.last_ramp && s.last_ramp->params == params && s.last_ramp->hdr == s.hdr_output &&
      std::ranges::equal(s.last_ramp->levels, levels) && s.last_ramp->looks == looks)
    return s.last_ramp->nits;
  if (s.ramp_looks != looks) {
    if (auto set = s.ramp_grade->set_looks(looks); !set) return std::unexpected(std::move(set.error()));
    s.ramp_looks = looks;
  }
  s.ramp_grade->set_params(params);
  // A 16 px band per step, 128 rows: enough for the grade's 1/8 and 1/32 maps.
  constexpr int kBand = 16;
  constexpr int kRows = 128;
  const int width = kBand * static_cast<int>(levels.size());
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(width) * kRows * 4);
  for (int y = 0; y < kRows; ++y) {
    for (int x = 0; x < width; ++x) {
      const auto value = static_cast<std::uint16_t>(
          std::lround(std::clamp(levels[static_cast<std::size_t>(x / kBand)], 0.0F, 1.0F) * 65535.0F));
      const std::size_t at =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 4;
      pixels[at] = pixels[at + 1] = pixels[at + 2] = value;
      pixels[at + 3] = 65535;
    }
  }
  pl_tex_params tex{};
  tex.w = width;
  tex.h = kRows;
  tex.format = pl_find_named_fmt(gpu, "rgba16");
  tex.sampleable = true;
  tex.host_writable = true;
  tex.initial_data = pixels.data();
  pl_tex in = pl_tex_create(gpu, &tex);
  tex.initial_data = nullptr;
  tex.sampleable = false;
  tex.host_writable = false;
  tex.renderable = true;
  tex.host_readable = true;
  pl_tex out = pl_tex_create(gpu, &tex);
  const auto frame_of = [&](pl_tex texture, const pl_color_space& color) {
    pl_frame frame{};
    frame.num_planes = 1;
    frame.planes[0].texture = texture;
    frame.planes[0].components = 4;
    for (int c = 0; c < 4; ++c) frame.planes[0].component_mapping[c] = c;
    frame.repr = pl_color_repr_rgb;
    frame.color = color;
    frame.crop = {0, 0, static_cast<float>(width), static_cast<float>(kRows)};
    return frame;
  };
  bool done = in != nullptr && out != nullptr;
  if (done) {
    const pl_frame image = frame_of(in, s.source);  // like a ring frame
    const pl_frame target = frame_of(out, s.target_color);
    pl_render_params render = pl_render_default_params;
    render.dither_params = nullptr;
    const std::span<const pl_hook* const> hooks = s.ramp_grade->hooks();
    render.hooks = hooks.data();
    render.num_hooks = static_cast<int>(hooks.size());
    done = pl_render_image(s.ramp_renderer, &image, &target, &render);
    pl_tex_transfer_params download{};
    download.tex = out;
    download.ptr = pixels.data();
    done = done && pl_tex_download(gpu, &download);
  }
  pl_tex_destroy(gpu, &in);
  pl_tex_destroy(gpu, &out);
  if (!done) return refuse(RefusalCode::VendorCallFailed, "true black ramp: render or readback");
  std::vector<double> nits;
  nits.reserve(levels.size());
  const std::size_t middle = static_cast<std::size_t>(kRows / 2) * static_cast<std::size_t>(width);
  for (std::size_t i = 0; i < levels.size(); ++i) {
    const std::size_t at = (middle + i * kBand + kBand / 2) * 4;
    const std::uint16_t peak = std::max({pixels[at], pixels[at + 1], pixels[at + 2]});
    const double code = peak / 65535.0;
    nits.push_back(s.hdr_output ? pq_nits(code) : sdr_code_nits(params, code));
  }
  s.last_ramp = Impl::RampMeasure{.params = params,
                                  .levels = {levels.begin(), levels.end()},
                                  .hdr = s.hdr_output,
                                  .nits = nits,
                                  .looks = std::move(looks)};
  return nits;
}

}  // namespace kirari::app::play
