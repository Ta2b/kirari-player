// Couleurs et grade de l'écran libplacebo : l'espace de la source, le grade de chaque cible (PQ ou
// SDR à son exposant) et la mesure de la rampe du vrai noir. Ouverture dans placebo_open.cpp,
// présentation dans placebo_screen.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iterator>
#include <optional>
#include <span>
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

// --- Espaces de couleur et grade d'une cible ---

// Nits d'un code PQ (ST 2084).
double pq_nits(double e) {
  const double p = std::pow(std::clamp(e, 0.0, 1.0), 1.0 / 78.84375);
  return 10000.0 * std::pow(std::max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);
}

// L'exposant du transfert d'une cible SDR BT.709 ; rien si le grade ne sait pas y travailler.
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

// Le grade d'une cible : celui du PQ ; vers un écran SDR, le rendu PQ ramené au SDR (GradeChoice::sdr_anime),
// à l'exposant de la cible.
std::optional<render::GradeParams> grade_for(const render::GradeChoice& choice, const pl_color_space& color) {
  if (color.transfer == PL_COLOR_TRC_PQ) return choice.pq;
  const std::optional<double> gamma = sdr_gamma(color);
  if (!gamma || !choice.sdr_anime) return std::nullopt;
  render::GradeParams params = *choice.sdr_anime;
  params.sdr_gamma = *gamma;
  return params;
}

// L'essai du grade avant le warp en sortie SDR (KIRARI_AB_SDR_SOURCE_GRADE, registre des essais). Sous
// Vulkan, en sortie SDR, le grade de l'écran tourne à chaque présentation et coûte 20 % de la lecture, contre
// 8,5 % en HDR10 où chaque source est gradée une fois (RTX 4070 Ti). L'essai donne aussi à chaque source le
// grade de son plan, tiré d'avance de la pré-analyse (set_grade_ahead), en SDR comme en HDR10.
bool sdr_source_grade_trial() {
  static const bool on = [] {
    const char* value = std::getenv("KIRARI_AB_SDR_SOURCE_GRADE");  // env: banc
    return value != nullptr && std::string_view(value) == "1";
  }();
  return on;
}

// Les grades des plans à venir pour cette cible ; un plan sans grade sur elle n'y est pas.
std::vector<GradeAhead> ahead_params(std::span<const GradeAheadChoice> ahead, const pl_color_space& target) {
  std::vector<GradeAhead> out;
  out.reserve(ahead.size());
  for (const GradeAheadChoice& next : ahead) {
    if (auto params = grade_for(next.choice, target))
      out.push_back({.from_us = next.from_us, .params = *params});
  }
  return out;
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
  if (color.hdr) {  // crête et lumière de la source (TrueHDR : le pic qu'on lui a donné)
    space.hdr.max_luma = color.hdr->max_luminance;
    space.hdr.min_luma = color.hdr->min_luminance;
    space.hdr.max_cll = color.hdr->max_cll;
    space.hdr.max_fall = color.hdr->max_fall;
  }
  return space;
}

}  // namespace

// --- Source, finition et Anime4K ---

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

// --- Choix du grade ---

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
  if (!s.grade_next) s.grade_next_since_us = host_now_us();  // une suite de changements garde son départ
  s.grade_next = choice;
  s.grade_next_pts = after.pts_us;
  s.grade_next_epoch = after.epoch;
}

void PlaceboScreen::set_grade_ahead(std::vector<GradeAheadChoice> ahead, std::uint32_t epoch) {
  Impl& s = *impl_;
  if (ahead == s.grade_ahead && epoch == s.grade_ahead_epoch) return;
  s.grade_ahead = std::move(ahead);
  s.grade_ahead_epoch = epoch;
  s.publish_source_grade(s.target_color);
}

bool PlaceboScreen::wants_grade_ahead() const {
  return sdr_source_grade_trial();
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
  if (!impl_->grade) return refuse(RefusalCode::HdrUnavailable, "look : pas de grade sur cette sortie");
  if (auto set = impl_->grade->set_looks(luts); !set) return set;
  ++impl_->grade_serial;
  impl_->select_grade(impl_->target_color);  // les paramètres du look repartent dans le nouveau hook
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

// Le chemin du look au journal, à chaque changement : la table de 129³ points (une lecture par pixel) ou la
// pile LUT par LUT, et pourquoi. Le profil de fin ne le dit que par le nom de la passe, et la pile coûte cher
// (mesuré à 165 Hz : 3,2 ms par image en 4K sur les 3,7 du grade).
void PlaceboScreen::Impl::note_look_path(const render::GradeParams& params) {
  if (std::ranges::none_of(params.look_mixes, [](double mix) { return mix > 0.0; })) return;
  const bool wanted = params.look_table > 0.5;
  const bool active = grade && grade->look_table_active();  // appelée sous « if (grade && params) »
  const int path = active ? 0 : wanted ? 1 : 2;
  if (std::exchange(look_path_noted, path) == path) return;
  if (active) {
    channel->info("look : table de 129³ points, une lecture par pixel");
  } else if (wanted) {
    channel->warn(
        "look : table refusée par le GPU, pile LUT par LUT (passe du look plusieurs fois plus chère)");
  } else {
    channel->info(
        "look : pile LUT par LUT, réglage « LUT en une seule table » éteint (passe du look plusieurs "
        "fois plus chère)");
  }
}

// --- Passe « kwin » et métadonnées HDR10 ---

// La luminosité SDR de KDE que la passe « kwin » imite : celle du contrat d'écran (lue dans KDE) quand
// --hdr-metadata n'a pas de valeur et que KDE la donne, sinon celle de l'option.
double PlaceboScreen::Impl::sdr_reference() const {
#if defined(_WIN32)
  // Windows n'applique pas son blanc SDR au PQ d'une application : contenu = écran (k = 1), la passe
  // compresse comme KWin à 203 nits, vers le pic de l'écran lu dans DXGI.
  return render::kContentReferenceNits;
#else
  if (kde_sdr_auto && contract && contract->from_compositor) return contract->reference_nits;
  if (kde_sdr_nits) return *kde_sdr_nits;
  // Sans KDE (GNOME, Hyprland, Sway…) : aucun blanc SDR connu, le PQ passe tel quel comme sous Windows
  // (contenu = écran, k = 1), et la passe compresse vers le pic de l'écran.
  return render::kContentReferenceNits;
#endif
}

// La dernière passe (compression vers le pic de l'écran, puis les éclats) et les métadonnées : partout où la
// sortie est en PQ, sauf --no-hdr-metadata. Sans elle, la LUT demande environ 6 000 nits pour un blanc et
// tout compositeur qui ne compresse pas lui-même (GNOME, Hyprland) écrête au-delà de 75 % du code.
bool PlaceboScreen::Impl::kwin_metadata() const {
  return kde_sdr_auto || kde_sdr_nits.has_value();
}

void PlaceboScreen::Impl::match_kwin() {
  if (!grade || swapchain == nullptr) return;
  if (sdr_forced) {  // swapchain en SDR : rien à annoncer, et une annonce la remettrait en HDR10
    if (kwin_applied) ++grade_serial;
    kwin_applied.reset();
    grade->set_kwin_match(std::nullopt);
    return;
  }
  const bool on = kwin_metadata() && hdr_output && grade_loaded_pq == true;
  // Le pic du grade est en unités du contenu ; la passe écrête au pic du panneau, et la sortie annonce celui
  // du contenu : KWin le ramène à son blanc (render::kwin_hint).
  const render::GradeParams& params = grade->params();
  const double peak = params.peak;
  const double reference = sdr_reference();
  const render::KwinHint hint = render::kwin_hint(peak, reference);
  const std::optional<render::Grade::KwinMatch> match =
      on ? std::optional(render::Grade::KwinMatch{.reference = reference, .peak = hint.panel_peak_nits})
         : std::nullopt;
  // C41-04 : à chaque présentation, rien n'est refait tant que l'appariement ne change pas (Grade le sait).
  if (match != kwin_applied) ++grade_serial;
  kwin_applied = match;
  grade->set_kwin_match(match);
  // A41-08 : sans grade sur une sortie HDR10 (source déjà HDR, ou grade coupé), et sans annonce, libplacebo
  // croirait la cible à 10 000 nits et laisserait l'écran écrêter une source masterisée plus haut que lui.
  // Le pic du contrat d'écran est donc annoncé, et libplacebo ramène la source à ce pic.
  const bool bare = !on && kwin_metadata() && hdr_output && grade_loaded_pq != true && contract.has_value();
  const double max_nits = on ? hint.max_content_nits : bare ? contract->content_peak_nits() : 0.0;
  // MaxFALL (P3.59, A41-02) : celui du contrat d'écran quand il le connaît (le plein écran du limiteur),
  // sinon la moyenne réelle d'une image toute blanche : le blanc des surfaces que la dernière passe rend, en
  // unités du contenu (au relèvement fixe, pas celui du plan : l'annonce ne bouge pas à chaque coupe).
  // Sans la dernière passe (`on` faux), rien.
  const double max_fall = on ? announced_fall(max_nits, reference) : 0.0;
  if (max_nits == hinted_max_nits && max_fall == hinted_max_fall) return;
  hinted_max_nits = max_nits;
  hinted_max_fall = max_fall;
  pl_color_space space = pl_color_space_hdr10;
  if (max_nits > 0.0) {
    space.hdr.max_luma = static_cast<float>(max_nits);
    space.hdr.min_luma = 0.0001F;
    space.hdr.max_cll = static_cast<float>(max_nits);
    space.hdr.max_fall = static_cast<float>(max_fall);  // 0 sans grade : inconnu, non annoncé
  }
  pl_swapchain_colorspace_hint(swapchain, &space);
  channel->info("--hdr-metadata : maximum annoncé {:.0f} nits, MaxFALL {:.0f} (pic {:.0f}, blanc SDR {:.0f})",
                max_nits, max_fall, peak, reference);
}

double PlaceboScreen::Impl::announced_fall(double max_nits, double reference) {
  const double contract_fall = contract ? render::contract_metadata(*contract).max_fall : 0.0;
  if (contract_fall > 0.0) return std::min(max_nits, contract_fall);
  if (!grade) return 0.0;  // sans grade, le blanc rendu n'est pas connu : MaxFALL non annoncé
  const std::optional<render::OutputTune> tune = grade->output();
  return std::min(max_nits, tune ? tune->white * render::kContentReferenceNits / reference : max_nits);
}

// --- Grade de chaque présentation ---

void PlaceboScreen::Impl::ready_grade(const RingFrame* frame) {
  take_next_grade(frame);
  select_grade(target_color);
  match_kwin();
  publish_source_grade(target_color);
}

// Le grade avant le warp suit l'écran, toujours là où il s'applique : sur une sortie HDR10 gradée, sans
// Anime4K (il agrandit la source SDR avant le grade, et une image déjà gradée lui arriverait en PQ). La
// netteté ne l'écarte pas : elle reste à l'écran, sur l'image agrandie par l'affichage, après le grade et en
// valeurs PQ comme pour toute source HDR (render/sharpen.h).
void PlaceboScreen::Impl::publish_source_grade(const pl_color_space& target) {
  SourceGradeState state;
  const bool pq = target.transfer == PL_COLOR_TRC_PQ;
  if (!grade || !graded(target)) {
    state.off = "pas de grade sur cette sortie";
  } else if (!pq && !sdr_source_grade_trial()) {
    state.off = "sortie SDR";
  } else if (anime4k) {
    state.off = "Anime4K";
  } else if (frame_grain && film_grain && film_grain->strength() > 0.0) {
    state.off = "grain AV1";  // le grain se rajoute à l'écran, avant le grade : pas sur une image déjà gradée
  } else {
    state.params = grade->params();
    state.looks = grade->shared_looks();
    state.kwin = kwin_applied;
    if (sdr_source_grade_trial()) {
      state.ahead = ahead_params(grade_ahead, target);
      state.ahead_epoch = grade_ahead_epoch;
    }
  }
  state.source = source;
  state.target = target;
  state.deband = deband;
  source_grade_share->put(std::move(state));
}

bool PlaceboScreen::Impl::graded(const pl_color_space& target) const {
  const bool pq = target.transfer == PL_COLOR_TRC_PQ;
  return grade && grade_loaded_pq == pq && (pq || sdr_gamma(target).has_value());
}

// --- Rampe du vrai noir ---

namespace {
// Les nits d'un code SDR lu en sortie de la rampe. Sortie SDR de la méthode anime : le vrai noir travaille
// sur l'image en PQ, que la dernière passe divise par tm_white ; un code y vaut donc code^gamma × tm_white
// (A41-07). Sans cette passe (sdr_tm éteint), l'échelle est le pic.
double sdr_code_nits(const render::GradeParams& params, double code) {
  return std::pow(code, params.sdr_gamma) * (params.sdr_tm > 0.5 ? params.tm_white : params.peak);
}
}  // namespace

std::expected<std::vector<double>, Refusal> PlaceboScreen::grade_ramp(std::span<const float> levels) {
  Impl& s = *impl_;
  if (!s.grade || !s.graded(s.target_color))
    return refuse(RefusalCode::HdrUnavailable, "rampe du vrai noir : pas de grade sur cette sortie");
  const pl_gpu gpu = s.vk->gpu;
  if (s.ramp_renderer == nullptr) s.ramp_renderer = pl_renderer_create(s.log, gpu);
  if (!s.ramp_grade) {
    auto grade = render::Grade::create(gpu);
    if (!grade) return std::unexpected(std::move(grade.error()));
    s.ramp_grade.emplace(std::move(*grade));
  }
  render::GradeParams params = s.grade->params();
  params.black_lo = 0.0;  // le vrai noir se cale sur ce qui sort sans lui
  params.black_hi = 0.0;
  // P3.61 : la rampe passe aussi par la pile de LUT, que le vrai noir suit à l'écran ; mesurée sans elle, ses
  // seuils écraseraient une seconde fois les huit premières marches. Les mêmes LUT, aux mêmes intensités.
  // Partagées avec l'écran et comparées par identité (C41-05) : ni copie ni comparaison de 8 Mo à chaque
  // rampe.
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks = s.grade->shared_looks();
  if (s.last_ramp && s.last_ramp->params == params && s.last_ramp->hdr == s.hdr_output &&
      std::ranges::equal(s.last_ramp->levels, levels) && s.last_ramp->looks == looks)
    return s.last_ramp->nits;
  if (s.ramp_looks != looks) {
    if (auto set = s.ramp_grade->set_looks(looks); !set) return std::unexpected(std::move(set.error()));
    s.ramp_looks = looks;
  }
  s.ramp_grade->set_params(params);
  // Une bande de 16 px par marche, 128 lignes : assez pour les cartes 1/8 et 1/32 du grade.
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
    const pl_frame image = frame_of(in, s.source);  // comme une image de l'anneau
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
  if (!done) return refuse(RefusalCode::VendorCallFailed, "rampe du vrai noir : rendu ou relecture");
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
