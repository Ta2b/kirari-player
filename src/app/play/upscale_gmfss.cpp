// GMFSS Fortuna Union dans l'étage gpu (upscale_stage.h, kernels/spec/gmfss.h). Le graphe « paire » une fois
// par paire, sur a et b à la taille de RIFE ; à chaque image voulue, huit splats (l'image et les
// caractéristiques du niveau 1, les niveaux 2 et 3, deux côtés) puis le graphe « fusion », qui reçoit
// l'instant.
//
// Le mélange (GmfssUse::Middle) : une paire qui bouge fort (mouvement mesuré au seuil strong_px) a ses
// clés, des images GMFSS qui servent de sources à RIFE : une au milieu, deux ou trois aux instants k / (n +
// 1) quand le mouvement est grand (gmfss_keys). Une paire qui bouge moins a sa clé quand le crédit de temps
// déborde (gmfss_.spare). Chaque autre instant t est fait par RIFE mouvement sur son sous-intervalle (a, K1),
// (K1, K2)… (Kn, b), puis le warp de l'étage ; un instant sur une clé est la clé elle-même. Le mouvement y
// est deux à quatre fois plus petit, là où RIFE fait le moins de fantômes, et les formes viennent de GMFSS.
// Mesuré sur Re:Zero (docs/reports/gmfss-union-qualite-2026-11-14.md). Les autres paires restent à RIFE seul.
//
// GMFSS seul (GmfssUse::Only) : la fusion à chaque instant, comme RIFE image, sans RIFE.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <span>
#include <string>
#include <string_view>

#include "app/play/frame_latency.h"
#include "app/play/links.h"
#include "app/play/upscale_stage.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {
namespace {

// Les plans [first, first + count) d'un tenseur F16 1 × c × h × w : les plans se suivent en mémoire, la
// tranche est le même tampon décalé de first plans.
gpu::Tensor channel_slice(const gpu::Tensor& whole, std::int64_t first, std::int64_t count) {
  gpu::Tensor slice = whole;
  const std::int64_t plane = whole.shape.dims[2] * whole.shape.dims[3];
  slice.shape.dims[1] = count;
  slice.offset += static_cast<std::uint64_t>(first * plane) * sizeof(std::uint16_t);
  return slice;
}

// Les plans remplis de GMFSS : la taille de RIFE au multiple de kGmfssAlign (GMFlow divise par 64, le RIFE
// d'une fusion à IFNet remplacé travaille à la demi-taille au 1/64).
kernels::RifeGeometry gmfss_geometry(int width, int height) {
  return kernels::rife_geometry(width, height, kernels::kGmfssAlign);
}

std::expected<void, Refusal> alloc_f16(gpu::Backend& backend, std::unique_ptr<gpu::TensorBuffer>& into,
                                       int channels, int width, int height) {
  auto tensor = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, channels, height, width}});
  if (!tensor) return std::unexpected(std::move(tensor.error()));
  into = std::move(*tensor);
  return {};
}

// Ce que le mode demande à l'étage : les deux graphes ; le mélange avec RIFE mouvement ; GMFSS seul sans
// autre interpolation, à la taille de travail.
std::expected<void, Refusal> gmfss_fits(const UpscaleSetup& s, bool by_motion, bool drba) {
  if (s.gmfss.pair == nullptr || s.gmfss.fusion == nullptr)
    return refuse(RefusalCode::FieldMissing, "GMFSS : les graphes « paire » et « fusion » manquent");
  if (s.gmfss.use == GmfssUse::Middle && !by_motion)
    return refuse(RefusalCode::FieldMissing, "GMFSS au milieu : RIFE mouvement manque");
  const bool alone = s.rife == nullptr && !by_motion && !drba;
  if (s.gmfss.use == GmfssUse::Only &&
      (!alone || s.rife_width != s.work_width || s.rife_height != s.work_height))
    return refuse(RefusalCode::FieldOutOfRange,
                  "GMFSS seul : sans RIFE ni DistilDRBA, à la taille de travail");
  if (s.gmfss.pair->input_names().size() != 1 || s.gmfss.fusion->output_names().size() != 1)
    return refuse(RefusalCode::GraphInvalid,
                  "GMFSS : une entrée à la paire, une sortie à la fusion attendues");
  return {};
}

// Les tenseurs nommés des deux graphes, aux plans remplis g : par côté, half et feature à 1/2, puis par
// niveau l (1/2, 1/4, 1/8) source (niveaux 2 et 3), motion et warped ; enfin time, 1 × 1 × 1 × 1.
std::expected<void, Refusal> allocate_named(gpu::Backend& backend, GmfssBuffers& gmfss,
                                            const kernels::RifeGeometry& g) {
  std::vector<std::pair<std::string, std::array<int, 2>>> wanted;  // nom, plans et diviseur
  for (int side = 0; side < 2; ++side) {
    wanted.push_back({std::format("half{}", side), {kernels::kGmfssImagePlanes, 2}});
    wanted.push_back({std::format("feature{}_1", side), {kernels::kGmfssFeaturePlanes, 2}});
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const int channels = kernels::gmfss_warped_channels(level);
      if (level > 1) wanted.push_back({std::format("source{}_{}", side, level), {channels, 1 << level}});
      wanted.push_back(
          {std::format("motion{}_{}", side, level), {kernels::kGmfssMotionChannels, 1 << level}});
      wanted.push_back({std::format("warped{}_{}", side, level), {channels, 1 << level}});
    }
  }
  for (const auto& [name, dims] : wanted) {
    const bool doubled = !name.starts_with("warped");  // une sortie de la paire : un tenseur par jeu
    for (int set = 0; set < (doubled ? 2 : 1); ++set) {
      std::unique_ptr<gpu::TensorBuffer> tensor;
      const int scale = dims[1];
      if (auto ok = alloc_f16(backend, tensor, dims[0], g.padded_width / scale, g.padded_height / scale); !ok)
        return ok;
      gmfss.named.emplace_back(set == 0 ? name : name + "#1", std::move(tensor));
    }
  }
  std::unique_ptr<gpu::TensorBuffer> time;
  if (auto ok = alloc_f16(backend, time, 1, 1, 1); !ok) return ok;
  gmfss.named.emplace_back("time", std::move(time));
  return {};
}

const gpu::Tensor* named_tensor(const GmfssBuffers& gmfss, std::string_view name) {
  const auto found = std::ranges::find(gmfss.named, name, [](const auto& entry) { return entry.first; });
  return found == gmfss.named.end() ? nullptr : &found->second->tensor();
}

// Le tenseur name du jeu set : sa copie « #1 » au second jeu, sinon le commun (warped, time).
const gpu::Tensor* set_tensor(const GmfssBuffers& gmfss, std::string_view name, std::uint32_t set) {
  if (set == 1) {
    if (const gpu::Tensor* own = named_tensor(gmfss, std::string(name) + "#1")) return own;
  }
  return named_tensor(gmfss, name);
}

// Les tenseurs dans l'ordre que dit le moteur ; un nom inconnu vient d'un autre export.
std::expected<void, Refusal> order_tensors(const GmfssBuffers& gmfss, std::uint32_t set,
                                           std::span<const std::string> names, std::vector<gpu::Tensor>& into,
                                           std::string_view graph) {
  for (const std::string& name : names) {
    const gpu::Tensor* found = set_tensor(gmfss, name, set);
    if (found == nullptr)
      return refuse(RefusalCode::GraphInvalid,
                    std::format("GMFSS : tenseur « {} » inconnu dans le graphe {}", name, graph));
    into.push_back(*found);
  }
  return {};
}

// Chaque côté pousse ses sources par son mouvement ; au niveau 1, l'image puis les caractéristiques, chacune
// dans sa tranche de warped{k}_1.
void list_splats(GmfssBuffers& gmfss, std::uint32_t set) {
  const auto at = [&](const std::string& name) { return *set_tensor(gmfss, name, set); };
  std::vector<GmfssBuffers::Splat>& splats = gmfss.splats[set];
  for (int side = 0; side < 2; ++side) {
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const gpu::Tensor motion = at(std::format("motion{}_{}", side, level));
      const gpu::Tensor warped = at(std::format("warped{}_{}", side, level));
      if (level > 1) {
        splats.push_back({.side = side,
                          .source = at(std::format("source{}_{}", side, level)),
                          .motion = motion,
                          .warped = warped});
        continue;
      }
      splats.push_back({.side = side,
                        .source = at(std::format("half{}", side)),
                        .motion = motion,
                        .warped = channel_slice(warped, 0, kernels::kGmfssImagePlanes)});
      splats.push_back(
          {.side = side,
           .source = at(std::format("feature{}_1", side)),
           .motion = motion,
           .warped = channel_slice(warped, kernels::kGmfssImagePlanes, kernels::kGmfssFeaturePlanes)});
    }
  }
}

void record_feature_views(GmfssBuffers& gmfss, std::span<const std::string> names) {
  auto& views = gmfss.features;
  for (std::size_t side = 0; side < 2; ++side) {
    for (std::size_t level = 0; level < kernels::kGmfssLevels; ++level) {
      const std::string name = std::format("{}{}_{}", level == 0 ? "feature" : "source", side, level + 1);
      const auto found = std::ranges::find(names, name);
      if (found == names.end()) return;
      const auto index = static_cast<std::size_t>(found - names.begin());
      views.outputs[side][level] = index;
      for (std::size_t set = 0; set < 2; ++set)
        views.banks[views.bound[set][side]][level] = gmfss.pair_outputs[set][index];
    }
  }
  views.present = true;
}

void bind_feature_views(GmfssBuffers& gmfss, std::uint32_t set, bool reuse) {
  auto& views = gmfss.features;
  if (!views.present || (!views.moved && !reuse)) return;
  views.moved = true;
  const auto previous = views.bound[set ^ 1U];
  std::array<std::size_t, 2> free{};
  std::size_t count = 0;
  // La paire précédente peut encore servir sur la voie d'interpolation. Sa B ne devient qu'une lecture
  // de A. Les nouvelles sorties s'écrivent dans les deux banques que cette paire ne lit pas.
  for (std::size_t bank = 0; bank < views.banks.size(); ++bank) {
    if (bank != previous[0] && bank != previous[1]) free[count++] = bank;
  }
  views.bound[set] = {reuse ? previous[1] : free[0], free[1]};
  for (std::size_t side = 0; side < 2; ++side) {
    const auto& planes = views.banks[views.bound[set][side]];
    for (std::size_t level = 0; level < planes.size(); ++level) {
      gmfss.pair_outputs[set][views.outputs[side][level]] = planes[level];
      // list_splats range l'image avant les trois niveaux de caractéristiques, pour chaque côté.
      gmfss.splats[set][side * (planes.size() + 1) + level + 1].source = planes[level];
    }
  }
}

std::expected<void, Refusal> enqueue_pair(const UpscaleSetup& setup, GmfssBuffers& gmfss, std::uint32_t set,
                                          std::uint64_t left) {
  const bool reuse = setup.gmfss.pair->next_gmfss_pair(left != 0 && left == gmfss.last_pair_right);
  bind_feature_views(gmfss, set, reuse);
  const std::array inputs{gmfss.frames->tensor()};
  return blame_stage(setup.backend->enqueue(*setup.gmfss.pair, inputs, gmfss.pair_outputs[set]),
                     kMotionRefusalKey);
}

// Tri des paires de GMFSS seul (rife_triage.h) : une paire impossible ou un panoramique pur se fait par le
// warp de la caméra (kernels/spec/motion_camera.h), sans la paire ni la fusion. Faux : la fusion tourne
// (paire ordinaire, sans --pair-triage, ou backend sans motion_camera, dit une fois au journal).
std::expected<bool, Refusal> by_camera(gpu::KernelOps& ops, GmfssBuffers& gmfss, const RifeTriage& triage,
                                       const gpu::Tensor& a, const gpu::Tensor& b, float t,
                                       const gpu::Tensor& into) {
  const PairSort sort = triage.now();
  if ((sort != PairSort::Fade && sort != PairSort::Pan) || !gmfss.camera_flow || gmfss.camera_refused)
    return false;
  const gpu::Tensor& flow = gmfss.camera_flow->tensor();
  const gpu::Motion motion{.flow = flow,
                           .mask = gmfss.camera_mask->tensor(),
                           .area = {.x = 0,
                                    .y = 0,
                                    .width = static_cast<int>(flow.shape.dims[3]),
                                    .height = static_cast<int>(flow.shape.dims[2])}};
  if (!gmfss.camera_ready) {
    // Travail et GMFSS à la même taille (gmfss_fits) : la caméra de la carte se lit telle quelle.
    if (auto ok = ops.motion_camera(triage.camera(), 1.0F, motion); !ok) {
      if (ok.error().code != RefusalCode::FormatUnsupported) return std::unexpected(std::move(ok.error()));
      log_channel("gpu")->warn("GMFSS : mouvement de la caméra refusé ({}), la fusion fait chaque paire",
                               ok.error().detail);
      gmfss.camera_refused = true;
      return false;
    }
    gmfss.camera_ready = true;
    ++gmfss.camera_pairs;
  }
  if (auto ok = ops.warp_blend(a, b, motion, t, into); !ok) return std::unexpected(std::move(ok.error()));
  ++gmfss.camera_images;
  return true;
}

}  // namespace

std::expected<void, Refusal> UpscaleStage::allocate_gmfss() {
  if (auto ok = allocate_half(); !ok) return ok;  // appelé à la fin d'allocate, après l'échelle par paire
  gmfss_.early_t.fill(-1.0F);
  const GmfssSetup& setup = setup_.gmfss;
  if (setup.use == GmfssUse::Off) return {};
  if (auto ok = gmfss_fits(setup_, by_motion(), drba()); !ok) return ok;
  gpu::Backend& backend = *setup_.backend;
  const kernels::RifeGeometry g = gmfss_geometry(setup_.rife_width, setup_.rife_height);
  if (auto ok =
          alloc_f16(backend, gmfss_.frames, kernels::kGmfssFramePlanes, g.padded_width, g.padded_height);
      !ok)
    return ok;
  if (auto ok = alloc_f16(backend, gmfss_.out, 3, g.padded_width, g.padded_height); !ok) return ok;
  if (auto ok = allocate_named(backend, gmfss_, g); !ok) return ok;
  gmfss_.time = *named_tensor(gmfss_, "time");
  for (std::uint32_t set = 0; set < 2; ++set) {
    if (auto ok = order_tensors(gmfss_, set, setup.pair->output_names(), gmfss_.pair_outputs[set], "paire");
        !ok)
      return ok;
    if (auto ok =
            order_tensors(gmfss_, set, setup.fusion->input_names(), gmfss_.fusion_inputs[set], "fusion");
        !ok)
      return ok;
    list_splats(gmfss_, set);
  }
  record_feature_views(gmfss_, setup.pair->output_names());
  if (setup.use == GmfssUse::Only) {
    if (!setup_.pair_triage) return {};
    // Le tri des paires : le mouvement de la caméra, à la taille de travail (celle de GMFSS seul).
    if (auto ok = alloc_f16(backend, gmfss_.camera_flow, 4, setup_.rife_width, setup_.rife_height); !ok)
      return ok;
    return alloc_f16(backend, gmfss_.camera_mask, 1, setup_.rife_width, setup_.rife_height);
  }
  // Le mélange : chaque clé à la taille de RIFE, puis à celle de travail et après SPAN si le warp les lit ;
  // l'entrée de RIFE des sous-intervalles.
  const int w = setup_.work_width;
  const int h = setup_.work_height;
  const std::uint32_t keys = std::clamp<std::uint32_t>(setup.max_keys, 1, kGmfssMaxKeys);
  for (std::uint32_t k = 0; k < keys; ++k) {
    GmfssKey& key = gmfss_.keys[k];
    if (auto ok = alloc_f16(backend, key.middle, 3, setup_.rife_width, setup_.rife_height); !ok) return ok;
    if (setup_.rife_width != w || setup_.rife_height != h) {
      if (auto ok = alloc_f16(backend, key.work, 3, w, h); !ok) return ok;
    }
    if (warps_spanned()) {
      if (auto ok = alloc_f16(backend, key.spanned, 3, w * kSpanFactor, h * kSpanFactor); !ok) return ok;
    }
  }
  if (setup_.rife_width != w || setup_.rife_height != h) {
    if (auto ok = allocate_compose(); !ok) return ok;
  }
  const kernels::RifeGeometry r =
      kernels::rife_geometry(setup_.rife_width, setup_.rife_height, setup_.rife_align);
  return alloc_f16(backend, gmfss_.input, setup_.rife_planes, r.padded_width, r.padded_height);
}

std::expected<void, Refusal> UpscaleStage::allocate_compose() {
  // Une seule échelle du travail à RIFE (MotionGrid) : les deux axes au même rapport, à 1 % près.
  const double rx = static_cast<double>(setup_.work_width) / setup_.rife_width;
  const double ry = static_cast<double>(setup_.work_height) / setup_.rife_height;
  if (!setup_.gmfss.compose || std::abs(rx - ry) > 0.01 * rx) return {};
  constexpr int kSplatted = kernels::kGmfssImagePlanes + 1;  // et la couverture
  for (std::size_t side = 0; side < 2; ++side) {
    if (auto ok =
            alloc_f16(*setup_.backend, gmfss_.high[side], kSplatted, setup_.work_width, setup_.work_height);
        !ok)
      return ok;
    if (auto ok =
            alloc_f16(*setup_.backend, gmfss_.low[side], kSplatted, setup_.rife_width, setup_.rife_height);
        !ok)
      return ok;
  }
  return {};
}

std::expected<void, Refusal> UpscaleStage::compose_key(const GmfssKey& key, float t) {
  // Les sources de la paire tirées par le flot du niveau 1 à l'instant t de la clé (splat tiré : le détail de
  // la source tel quel, là où le splat poussé l'étalait), à la taille de travail et à celle de RIFE, puis
  // K = H + up(F − L) dans key.work.
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const kernels::RifeGeometry g = gmfss_geometry(setup_.rife_width, setup_.rife_height);
  const float ox = static_cast<float>(g.left) / 2.0F;
  const float oy = static_cast<float>(g.top) / 2.0F;
  const float scale = 2.0F * static_cast<float>(setup_.work_width) / static_cast<float>(setup_.rife_width);
  gmfss_.jobs.clear();
  for (std::uint32_t side = 0; side < 2; ++side) {
    const std::uint32_t image = side == 0 ? current_ ^ 1U : current_;
    const gpu::Tensor motion = *set_tensor(gmfss_, std::format("motion{}_1", side), gmfss_.set);
    const float s = kernels::gmfss_side_time(static_cast<int>(side), t);
    gmfss_.jobs.push_back({.source = rgb_[image]->tensor(),
                           .motion = motion,
                           .s = s,
                           .out = gmfss_.high[side]->tensor(),
                           .grid = {.scale = scale, .x = ox, .y = oy},
                           .coverage = true,
                           .pull = true});
    gmfss_.jobs.push_back({.source = rife_source(image),
                           .motion = motion,
                           .s = s,
                           .out = gmfss_.low[side]->tensor(),
                           .grid = {.scale = 2.0F, .x = ox, .y = oy},
                           .coverage = true,
                           .pull = true});
  }
  KIRARI_TRACE("gmfss.cle");  // Nsight Systems : les splats tirés et la composition de la clé
  if (auto ok = ops.soft_splat_fill(gmfss_.jobs, gpu::Tensor{}, t); !ok) return ok;
  return ops.gmfss_compose(
      {.high_a = gmfss_.high[0]->tensor(),
       .high_b = gmfss_.high[1]->tensor(),
       .low_a = gmfss_.low[0]->tensor(),
       .low_b = gmfss_.low[1]->tensor(),
       .fusion = gmfss_.out->tensor(),
       .window = {.x = g.left, .y = g.top, .width = setup_.rife_width, .height = setup_.rife_height},
       .t = t,
       .out = key.work->tensor()});
}

bool UpscaleStage::gmfss_pair() const {
  // Une B lissée n'est pas une source : la paire reste à RIFE. Le mouvement est celui que la paire a décidé
  // (begin_motion_pair : le sien, ou celui de la précédente relu sans attente) ; le mélange n'a pas de paire
  // prise d'emblée à chaque instant (motion_direct), la passe du milieu de RIFE mesure chaque paire. Le
  // seuil est donné à 720 lignes : mis à la hauteur où RIFE mesure.
  // Jamais de clé sur une paire qui bouge peu (gmfss_moving) ; sous le seuil, la clé ne se pose que si le
  // crédit déborde (gmfss_.spare).
  if (gmfss_.behind || !gmfss_moving()) return false;
  // Tri des paires (rife_triage.h) : une paire que la carte fond (en entier ou par endroits) reste à RIFE et
  // à son fondu ; une clé GMFSS y referait les fantômes que le fondu évite.
  if (triage_.now() == PairSort::Fade || triage_.now() == PairSort::Masked) return false;
  return gmfss_strong() || gmfss_.spare;
}

bool UpscaleStage::gmfss_moving() const {
  // À 720 lignes, le plancher choisi, au moins 4 px pour une clé sous le seuil (gmfss_.spare). Mesuré sur
  // Re:Zero (720p, demi-flot, 40 fenêtres de sept images) : sous 15 px, RIFE seul fait 36,8 dB contre 35,5
  // avec une clé, plus douce ; à juger à l'œil (gmfss_key_floor).
  constexpr float kSpareFloorPx = 4.0F;
  if (setup_.gmfss.use != GmfssUse::Middle || smooth_first_ || copy_pair_) return false;
  const float floor = gmfss_strong() ? setup_.gmfss.floor_px : std::max(setup_.gmfss.floor_px, kSpareFloorPx);
  return pair_motion_ >= floor * static_cast<float>(setup_.rife_height) / 720.0F;
}

bool UpscaleStage::gmfss_strong() const {
  if (setup_.gmfss.use != GmfssUse::Middle || smooth_first_ || copy_pair_) return false;
  return pair_motion_ >= setup_.gmfss.strong_px * static_cast<float>(setup_.rife_height) / 720.0F;
}

std::expected<void, Refusal> UpscaleStage::run_gmfss(float t, const gpu::Tensor& into) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (gmfss_only()) {  // fusion déjà enfilée à l'arrivée de la paire (run_gmfss_early)
    auto camera = by_camera(ops, gmfss_, triage_, rife_source(current_ ^ 1U), rife_source(current_), t, into);
    if (!camera) return std::unexpected(std::move(camera.error()));
    if (*camera) return {};
    for (std::size_t k = 0; k < gmfss_.early_t.size(); ++k) {
      if (gmfss_.early_t[k] == t) return ops.rife_crop(gmfss_.early[k]->tensor(), into);
    }
  }
  if (auto ok = fuse_gmfss(t, gmfss_.out->tensor()); !ok) return ok;
  return ops.rife_crop(gmfss_.out->tensor(), into);
}

std::expected<void, Refusal> UpscaleStage::run_gmfss_pair() {
  // Sur sa voie et dans l'autre jeu de tenseurs : la paire tourne pendant les fusions encore en file de la
  // paire d'avant, qui lisent leur jeu (gpu/lanes.h : le backend pose les attentes entre voies, sur les
  // images d'entrée écrites par la mesure et sur le jeu que des fusions lisent encore).
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Lane back = lane_;
  gmfss_.set ^= 1U;
  use_lane(gpu::Lane::Pair);
  auto ok = ops.gmfss_frames(rife_source(current_ ^ 1U), rife_source(current_), gmfss_.frames->tensor());
  if (ok) ok = enqueue_pair(setup_, gmfss_, gmfss_.set, source_serial_[current_ ^ 1U]);
  use_lane(back);
  gmfss_.last_pair_right = ok ? source_serial_[current_] : 0;
  if (!ok) return ok;
  gmfss_.pair_ready = true;
  ++gmfss_.pairs;
  return {};
}

bool UpscaleStage::gmfss_ahead_expired() const {
  if (!gmfss_only() || setup_.clock == nullptr || (setup_.live && setup_.live->free_active())) return false;
  const DecodedFrame* after = next();
  if (after == nullptr || ahead_.id != after->id || after->pts_us == kNoPts) return false;
  const ClockSnapshot clock = setup_.clock->snapshot();
  if (!clock.valid || clock.epoch != after->epoch || !(clock.rate > 0.0)) return false;
  const auto host = host_now_us();
  static const bool predict_deadline = [] {
    const char* value = std::getenv("KIRARI_AB_GMFSS_AHEAD_DEADLINE");  // env: banc
    return value != nullptr && std::string_view(value) == "1";
  }();
  // Les intermédiaires de la grille fixe précèdent la source droite.
  if (after->pts_us < clock.media_at(host)) return true;
  if (!predict_deadline || !cadence_ || (setup_.live && setup_.live->auto_active())) return false;
  // Rejouer la grille sur une copie laisse la voie à la demande disponible si l’horloge se recale.
  auto projected = *cadence_;
  const auto future = projected.push(core::stamp_of(*after));
  if (future.event != core::GridEvent::Pair) return false;
  const auto factor = projected.factor();
  const auto period =
      std::max<std::int64_t>(pts_gap_us(head_.pts_us, after->pts_us), 0) * factor.den / factor.num;
  const auto ready = ready_media_us(clock, host, period, latency_us());
  return std::ranges::none_of(future.instants(), [ready](const core::OutputInstant& at) {
    return !at.is_source() && (!at.pts_us || *at.pts_us >= ready);
  });
}

std::expected<void, Refusal> UpscaleStage::run_gmfss_ahead() {
  // La paire en cours a eu son graphe « paire » (sinon le jeu de l'autre côté pourrait encore lui servir) ;
  // le mélange ne le lance que si celle-ci bougeait fort : la suivante bougera sans doute de même. Rien
  // pendant une tenue lissée, où l'image d'après n'est pas la B de la paire suivante.
  if (setup_.gmfss.use == GmfssUse::Off) return {};
  // La paire en cours a-t-elle eu une fusion depuis le dernier passage ? (ahead_cool)
  if (gmfss_.fusions != gmfss_.fusions_seen) {
    gmfss_.ahead_cool = false;
  } else if (gmfss_.ahead_adopted) {
    gmfss_.ahead_cool = true;
    ++gmfss_.ahead_wasted;
  }
  gmfss_.fusions_seen = gmfss_.fusions;
  gmfss_.ahead_adopted = false;
  if (gmfss_only() && late_fate_now_) return {};
  if (!gmfss_.pair_ready || gmfss_.ahead_queued || gmfss_.ahead_cool) return {};
  if ((!gmfss_only() && !gmfss_strong()) || smooth_first_ || smooth_second_ || !ahead_.id) return {};
  if (gmfss_ahead_expired()) {
    ++gmfss_.ahead_declined_expired;
    return {};
  }
  // Le mélange sans le crédit d'une M à l'image d'après : la paire suivante ira à RIFE, rien à préparer.
  if (!gmfss_only() && gmfss_.credit_us + gmfss_.credit_step_us < setup_.gmfss.cost_us) return {};
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const std::uint32_t set = gmfss_.set ^ 1U;
  const gpu::Tensor& next = ahead_.small ? ahead_.small->tensor() : ahead_.rgb->tensor();
  const gpu::Lane back = lane_;
  use_lane(gpu::Lane::Pair);
  auto ok = ops.gmfss_frames(rife_source(current_), next, gmfss_.frames->tensor());
  if (ok) ok = enqueue_pair(setup_, gmfss_, set, source_serial_[current_]);
  use_lane(back);
  gmfss_.last_pair_right = 0;
  if (!ok) return ok;
  gmfss_.ahead_queued = true;
  gmfss_.ahead_frame = ahead_.id->value;
  gmfss_.ahead_epoch = ahead_.epoch;
  gmfss_.ahead_left = source_serial_[current_];
  ++gmfss_.ahead_pairs;
  return {};
}

void UpscaleStage::adopt_gmfss_ahead(const DecodedFrame& frame, bool taken) {
  // next_source vient de passer : l'image de gauche est current_ ^ 1. La paire faite en avance sert si
  // l'image d'après est bien celle-ci, prise telle qu'ingérée en avance, à droite de la même image.
  const bool same = taken && gmfss_.ahead_queued && gmfss_.ahead_frame == frame.id.value &&
                    gmfss_.ahead_epoch == frame.epoch && gmfss_.ahead_left == source_serial_[current_ ^ 1U];
  gmfss_.ahead_queued = false;
  if (!same) return;
  gmfss_.set ^= 1U;
  gmfss_.last_pair_right = source_serial_[current_];
  gmfss_.pair_ready = true;
  gmfss_.ahead_adopted = true;
  ++gmfss_.ahead_used;
}

std::expected<void, Refusal> UpscaleStage::fuse_gmfss(float t, const gpu::Tensor& padded) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (!gmfss_.pair_ready) {  // le graphe « paire » sert toutes les images de la paire
    if (auto ok = run_gmfss_pair(); !ok) return ok;
  }
  gmfss_.jobs.clear();
  for (const GmfssBuffers::Splat& splat : gmfss_.splats[gmfss_.set]) {
    gmfss_.jobs.push_back({.source = splat.source,
                           .motion = splat.motion,
                           .s = kernels::gmfss_side_time(splat.side, t),
                           .out = splat.warped});
  }
  std::array results{padded};
  const std::vector<gpu::Tensor>& inputs = gmfss_.fusion_inputs[gmfss_.set];
  static const bool packed = [] {
    const char* value = std::getenv("KIRARI_AB_GMFSS_PACKED_SPLATS");  // env: banc
    return value != nullptr && (std::string_view(value) == "1" || std::string_view(value) == "2");
  }();
  if (packed) {
    auto fused = ops.gmfss_fuse_splats(*setup_.gmfss.fusion, gmfss_.jobs, gmfss_.time, t, inputs, results);
    if (fused) {
      ++gmfss_.fusions;
      return {};
    }
    if (fused.error().code != RefusalCode::FormatUnsupported)
      return blame_stage(std::move(fused), kMotionRefusalKey);
  }
  {
    KIRARI_TRACE("gmfss.splats");  // Nsight Systems : l'envoi des huit splats et de l'instant
    if (auto ok = ops.soft_splat_fill(gmfss_.jobs, gmfss_.time, t); !ok) return ok;
  }
  if (auto ok =
          blame_stage(setup_.backend->enqueue(*setup_.gmfss.fusion, inputs, results), kMotionRefusalKey);
      !ok)
    return ok;
  ++gmfss_.fusions;
  return {};
}

std::expected<void, Refusal> UpscaleStage::run_gmfss_early() {
  // Comme les passes à l'arrivée de RIFE (upscale_early.cpp) : sans elles, une fusion partait à chaque slot
  // rendu par l'écran et le GPU attendait entre elles. Les splats et la fusion d'un instant se suivent sur la
  // voie d'interpolation, dans l'ordre : warped et time servent à tour de rôle sans se marcher dessus. Le
  // mélange y fait M ; les demi-paires de RIFE restent au slot.
  gmfss_.early_t.fill(-1.0F);
  // En Instantané, fate peut abandonner l'instant pendant l'attente du slot. La fusion à la demande
  // garde le même instant et les mêmes entrées, et ne lance rien avant le verdict.
  if (gmfss_only() && late_fate_now_) return {};
  if (!early_possible()) return {};  // early_.runs et gmfss_.early ont kMaxInstantsPerPair places
  const gpu::Lane back = lane_;
  use_lane(gpu::Lane::Interpolate);
  std::expected<void, Refusal> ok;
  if (!gmfss_only()) {
    if (gmfss_pair()) ok = make_keys();
    use_lane(back);
    return ok;
  }
  // Paire impossible ou panoramique pur : le warp de la caméra, au slot (by_camera), sans fusion.
  const bool camera = (triage_.now() == PairSort::Fade || triage_.now() == PairSort::Pan) &&
                      gmfss_.camera_flow && !gmfss_.camera_refused;
  const kernels::RifeGeometry g = gmfss_geometry(setup_.rife_width, setup_.rife_height);
  for (std::uint32_t k = 0; k < outputs_ && ok && !camera; ++k) {
    const float t = instants_[k].t;
    if (t <= 0.0F || t >= 1.0F) continue;
    if (!gmfss_.early[k]) {
      if (auto made = alloc_f16(*setup_.backend, gmfss_.early[k], 3, g.padded_width, g.padded_height);
          !made) {
        log_channel("gpu")->warn("GMFSS : tampons des fusions à l'arrivée refusés ({}), fusions au slot",
                                 made.error().detail);
        early_.refused = true;
        break;
      }
    }
    ok = fuse_gmfss(t, gmfss_.early[k]->tensor());
    if (ok) {
      gmfss_.early_t[k] = t;
      ++gmfss_.early_fusions;
    }
  }
  use_lane(back);
  return ok;
}

std::uint32_t UpscaleStage::gmfss_keys() const {
  // Une clé par paire du mélange, une de plus à chaque doublement du mouvement au-delà de kGmfssKeyStepPx
  // (à 720 lignes) : plus le mouvement est grand, plus RIFE a de chemin à inventer. Pas plus de clés que
  // d'instants interpolés, ni que le crédit n'en paie (gmfss_.extra_keys).
  if (!gmfss_pair()) return 0;
  return std::min({gmfss_motion_keys(), 1 + gmfss_.extra_keys, std::max<std::uint32_t>(intermediates_, 1)});
}

std::uint32_t UpscaleStage::gmfss_motion_keys() const {
  constexpr float kGmfssKeyStepPx = 30.0F;
  const float step = kGmfssKeyStepPx * static_cast<float>(setup_.rife_height) / 720.0F;
  std::uint32_t keys = 1;
  for (float at = step; pair_motion_ >= at && keys < kGmfssMaxKeys; at *= 2.0F) ++keys;
  return std::min(keys, std::clamp<std::uint32_t>(setup_.gmfss.max_keys, 1, kGmfssMaxKeys));
}

std::expected<void, Refusal> UpscaleStage::make_keys() {
  const std::uint32_t keys = gmfss_keys();
  while (gmfss_.keys_made < keys) {
    const std::uint32_t k = gmfss_.keys_made;
    const float t = static_cast<float>(k + 1) / static_cast<float>(keys + 1);
    if (auto ok = make_key(k, t); !ok) return ok;
    ++gmfss_.keys_made;
  }
  return {};
}

// Le décor fixe repris des sources (spec gmfss_still), à la taille de la clé qui s'affiche : sans lui, la
// clé était plus molle que ses voisines sur toute l'image, et la couleur de ses traits changeait. Un backend
// sans l'opération garde la clé.
std::expected<void, Refusal> UpscaleStage::keep_still(const GmfssKey& key, float t) {
  const bool work = key.work != nullptr;
  auto still = setup_.backend->kernels()->gmfss_still(
      {.key = work ? key.work->tensor() : key.middle->tensor(),
       .a = work ? rgb_[current_ ^ 1U]->tensor() : rife_source(current_ ^ 1U),
       .b = work ? rgb_[current_]->tensor() : rife_source(current_),
       .t = t});
  if (!still && still.error().code != RefusalCode::FormatUnsupported) return still;
  return {};
}

std::expected<void, Refusal> UpscaleStage::make_key(std::uint32_t k, float t) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  GmfssKey& key = gmfss_.keys[k];
  key.fraction = t;
  key.grade_attempted = false;
  key.graded = false;
  if (auto ok = run_gmfss(t, key.middle->tensor()); !ok) return ok;
  if (key.work && gmfss_.high[0]) {  // la composition, ou l'agrandissement si le backend la refuse
    auto composed = compose_key(key, t);
    if (!composed && composed.error().code != RefusalCode::FormatUnsupported) return composed;
    if (!composed) {
      log_channel("gpu")->warn("GMFSS : composition refusée ({}), clé agrandie", composed.error().detail);
      gmfss_.high = {};
      gmfss_.low = {};
    } else {
      ++gmfss_.composed;
    }
  }
  if (key.work && !gmfss_.high[0]) {  // RIFE plus petit que le travail (travail 1080p, RIFE 720p) : agrandie
    if (auto ok = ops.resample(key.middle->tensor(), kernels::Filter::Spline36, key.work->tensor()); !ok)
      return ok;
  }
  if (auto ok = keep_still(key, t); !ok) return ok;
  // La première clé paie la paire, les suivantes leur fusion et leurs splats : un coût fixe de la paire,
  // que le mode Rapide ne compte pas dans l'écart de ses images.
  const std::int64_t key_us = k == 0 ? setup_.gmfss.cost_us : setup_.gmfss.cost_us - setup_.gmfss.pair_us;
  gmfss_.credit_us -= key_us;
  if (setup_.live) setup_.live->auto_fixed(gmfss_.frame_id, key_us);
  if (k == 0 && !gmfss_strong()) ++gmfss_.spare_keys;
  if (k > 0) ++gmfss_.more_keys;
  key.serial = ++serials_;  // jamais celui d'une source
  if (!warps_spanned()) return {};
  const gpu::Lane back = lane_;
  use_lane(gpu::Lane::Upscale);
  const std::array inputs{key.work ? key.work->tensor() : key.middle->tensor()};
  std::array results{key.spanned->tensor()};
  auto ok = blame_stage(setup_.backend->enqueue(*setup_.engine, inputs, results), kSpanRefusalKey);
  // En avance, le drapeau du tampon B peut encore appartenir à une autre source. Tant que les deux
  // endpoints n'ont pas été préparés, la clé reste en SDR ; son grade se décide à sa première lecture.
  if (ok && spanned_now_ && (!smooth_first_ || smooth_spanned_) && pair_graded()) ok = grade_gmfss_key(key);
  use_lane(back);
  return ok;
}

std::expected<void, Refusal> UpscaleStage::grade_gmfss_key(GmfssKey& key) {
  if (key.grade_attempted) return {};
  key.grade_attempted = true;
  if (!setup_.grader || setup_.yuv_slots) return {};
  auto effects =
      setup_.live ? setup_.live->effect_book().for_source(head_.epoch, head_.pts_us, head_.id) : std::nullopt;
  // La clé GMFSS vient des deux vraies sources de la paire, mais n'est ni leur dessin ni leur PTS.
  if (!previous_ || !effects || effects->left != previous_->id || effects->from_us != previous_->pts_us)
    effects.reset();
  const GradedSource source{
      .epoch = head_.epoch, .effects = std::move(effects), .synthetic_fraction = key.fraction};
  const gpu::Lane back = lane_;
  use_lane(gpu::Lane::Upscale);
  auto graded = setup_.grader->grade(*setup_.backend->kernels(), key.spanned->tensor(), debanded_, source);
  use_lane(back);
  if (!graded) {
    if (!graded.error().recoverable || graded.error().code == RefusalCode::DeviceLost)
      return std::unexpected(std::move(graded.error()));
    log_channel("gpu")->warn("grade avant le warp (GMFSS) : {} ; l'écran reprend le grade",
                             graded.error().detail);
    setup_.grader.reset();
    return {};
  }
  key.graded = *graded;
  return {};
}

std::expected<void, Refusal> UpscaleStage::span_rife(const KeySide& left, const KeySide& right, float u) {
  // Le sous-intervalle à son instant u ; l'entrée de RIFE n'est réécrite que pour un autre sous-intervalle.
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const std::array<std::uint64_t, 2> images{left.serial, right.serial};
  const gpu::Tensor& input = gmfss_.input->tensor();
  if (gmfss_.in_pair && gmfss_.in_images == images && rife_time_) {
    if (gmfss_.in_t != u) {
      if (auto ok = ops.rife_time(input, u); !ok) return ok;
    }
  } else {
    auto ok = ops.rife_input(*left.rife, *right.rife, u, input);
    gmfss_.in_pair = ok.has_value();
    if (!ok) return ok;
    gmfss_.in_images = images;
  }
  gmfss_.in_t = u;
  std::array results{flow_->tensor(), mask_->tensor()};
  // Le moteur garde l'encodage de sa dernière passe : celui de la paire en cours n'y est plus.
  const std::uint32_t buffer = rife_pair_;
  rife_pair_ = copies_;  // un tampon d'entrée qui n'est pas celui de rife_ins_
  auto queued = enqueue_on(*setup_.rife_motion, input, images, rife_encoded_, results);
  rife_pair_ = buffer;
  warm_from_ = nullptr;
  if (!queued) return queued;
  ++rife_runs_;
  ++gmfss_.halves;
  return {};
}

std::expected<void, Refusal> UpscaleStage::interpolate_middle(float t, const gpu::Tensor& a,
                                                              const gpu::Tensor& b, const Target& out) {
  if (auto ok = make_keys(); !ok) return ok;
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const std::uint32_t keys = gmfss_.keys_made;
  if (warps_spanned()) {
    const bool wanted = pair_graded();  // les deux vraies sources sont maintenant prêtes
    for (std::uint32_t k = 0; k < keys; ++k) {
      GmfssKey& key = gmfss_.keys[k];
      if (wanted) {
        if (auto ok = grade_gmfss_key(key); !ok) return ok;
      }
      // Une clé refusée ou laissée SDR par un changement de recette ne peut ni être montrée seule en
      // PQ ni être mélangée à ces sources. Répéter a, sans changer la cadence ni étiqueter M à tort.
      if (key.graded != wanted) return repeat_grade_a(out);
    }
  }
  const float step = 1.0F / static_cast<float>(keys + 1);
  // Le sous-intervalle de t : entre la clé i − 1 (ou a) et la clé i (ou b).
  const auto i = std::min(static_cast<std::uint32_t>(t / step), keys);
  const float u = (t - static_cast<float>(i) * step) / step;
  const auto shown = [this](std::uint32_t k) -> const gpu::Tensor& {
    const GmfssKey& key = gmfss_.keys[k];
    return warps_spanned() ? key.spanned->tensor() : key.work ? key.work->tensor() : key.middle->tensor();
  };
  constexpr float kOnKey = 1.0e-4F;
  const auto on = [&](std::uint32_t k) -> std::expected<void, Refusal> {  // la clé elle-même
    const gpu::Tensor& m = shown(k);
    if (out.ring != nullptr) return ops.write_ring(m, *out.ring->slot, out.ring->sync);
    return ops.resample(m, kernels::Filter::Area, *out.tensor);  // même taille : copie exacte
  };
  if (i > 0 && u < kOnKey) return on(i - 1);
  if (i < keys && u > 1.0F - kOnKey) return on(i);
  const KeySide left =
      i == 0 ? KeySide{.rife = &rife_source(current_ ^ 1U), .serial = source_serial_[current_ ^ 1U]}
             : KeySide{.rife = &gmfss_.keys[i - 1].middle->tensor(), .serial = gmfss_.keys[i - 1].serial};
  const KeySide right =
      i == keys ? KeySide{.rife = &rife_source(current_), .serial = source_serial_[current_]}
                : KeySide{.rife = &gmfss_.keys[i].middle->tensor(), .serial = gmfss_.keys[i].serial};
  if (auto ok = span_rife(left, right, u); !ok) return ok;
  const gpu::Motion motion{.flow = flow_->tensor(), .mask = mask_->tensor(), .area = mid_motion(mid_).area};
  return blend(i == 0 ? a : shown(i - 1), i == keys ? b : shown(i), motion, 0.5F, out);
}

}  // namespace kirari::app::play
