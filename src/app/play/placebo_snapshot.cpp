// Instantané de PlaceboScreen : la composition de la fenêtre rendue une fois de plus, dans l'espace SDR de
// la fenêtre (sRGB si elle est en HDR), dans une texture hors écran relue sur l'hôte et écrite en PPM. Outil
// de vérification (--snapshot), hors du chemin de lecture. Un fichier en « .pq.ppm » garde la sortie HDR
// telle que l'écran la reçoit (PQ BT.2020, grade compris), en PPM 16 bits.
#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <fstream>
#include <string>
#include <vector>

#include "app/play/placebo_impl.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

namespace {

std::optional<PresentedLayout> display_layout(const pl_frame& target, const std::filesystem::path& path) {
  if (target.num_planes != 1 || target.planes[0].texture == nullptr ||
      target.repr.sys != PL_COLOR_SYSTEM_RGB || pl_color_levels_guess(&target.repr) != PL_COLOR_LEVELS_FULL)
    return std::nullopt;
  const bool pq = target.color.transfer == PL_COLOR_TRC_PQ && target.color.primaries == PL_COLOR_PRIM_BT_2020;
  // Pas de conversion implicite en SDR ni de fichier PQ qui contiendrait d'autres codes.
  if (core::to_utf8(path).ends_with(".pq.ppm") != pq ||
      (pl_color_transfer_is_hdr(target.color.transfer) && !pq))
    return std::nullopt;
  const pl_fmt fmt = target.planes[0].texture->params.format;
  if (fmt == nullptr || (fmt->caps & PL_FMT_CAP_HOST_READABLE) == 0) return std::nullopt;
  return presented_layout(*fmt, target.planes[0]);
}

bool same_target(const pl_frame& target, pl_tex tex) {
  if (target.num_planes != 1 || target.planes[0].texture == nullptr || tex == nullptr) return false;
  const auto& out = target.planes[0].texture->params;
  return tex->params.w == out.w && tex->params.h == out.h && tex->params.format == out.format;
}

}  // namespace

bool PlaceboScreen::Impl::snapshot_readable(const pl_frame& target, pl_tex tex) const {
  if (!snapshot || !same_target(target, tex) || !display_layout(target, *snapshot)) return false;
  return tex->params.host_readable ||
         (tex->params.blit_src && (tex->params.format->caps & PL_FMT_CAP_BLITTABLE) != 0);
}

bool PlaceboScreen::Impl::snapshot_clean_possible(const pl_frame& target) const {
  if (!snapshot || !display_layout(target, *snapshot)) return false;
  const auto& out = target.planes[0].texture->params;
  constexpr auto caps = static_cast<pl_fmt_caps>(PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_BLITTABLE);
  return out.blit_dst && (out.format->caps & caps) == caps;
}

std::expected<void, Refusal> PlaceboScreen::Impl::save_presented_snapshot(const pl_frame& target, pl_tex tex,
                                                                          const std::filesystem::path& path) {
  const auto layout = display_layout(target, path);
  if (!layout || !same_target(target, tex))
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "instantané présenté : cible incompatible"});
  const pl_gpu gpu = vk->gpu;
  const auto& src = tex->params;
  pl_tex readback = nullptr;
  if (!src.host_readable) {
    if (!src.blit_src || (src.format->caps & PL_FMT_CAP_BLITTABLE) == 0)
      return std::unexpected(
          Refusal{RefusalCode::FormatUnsupported, "instantané présenté : copie interdite"});
    pl_tex_params params{};
    params.w = src.w;
    params.h = src.h;
    params.format = src.format;
    params.host_readable = true;
    params.blit_dst = true;
    readback = pl_tex_create(gpu, &params);
    if (readback == nullptr)
      return std::unexpected(
          Refusal{RefusalCode::VendorCallFailed, "instantané présenté : allocation de copie"});
    pl_tex_blit_params blit{};
    blit.src = tex;
    blit.dst = readback;
    pl_tex_blit(gpu, &blit);
  }
  const bool ppm16 = target.color.transfer == PL_COLOR_TRC_PQ || layout->bits > 8;
  std::vector<std::uint8_t> pixels(static_cast<std::size_t>(src.w) * static_cast<std::size_t>(src.h) *
                                   layout->bytes);
  pl_tex_transfer_params download{};
  download.tex = readback != nullptr ? readback : tex;
  download.ptr = pixels.data();
  const bool read = pl_tex_download(gpu, &download);
  if (readback != nullptr) pl_tex_destroy(gpu, &readback);
  if (!read)
    return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "instantané présenté : relecture refusée"});
  const auto raster = presented_raster(pixels, *layout, ppm16);
  std::ofstream file(path, std::ios::binary);
  file << std::format("P6\n{} {}\n{}\n", src.w, src.h, ppm16 ? 65535 : 255);
  file.write(reinterpret_cast<const char*>(raster.data()), static_cast<std::streamsize>(raster.size()));
  if (!file) return std::unexpected(Refusal{RefusalCode::IoFailed, "écriture de l'instantané présenté"});
  channel->info("instantané présenté {} : codes écran {}, RGB {} bits, primaires {}, transfert {}, PPM{}",
                core::to_utf8(path.filename()), src.format->name, layout->bits,
                static_cast<int>(target.color.primaries), static_cast<int>(target.color.transfer),
                ppm16 ? 16 : 8);
  return {};
}

std::expected<bool, Refusal> PlaceboScreen::Impl::compose_snapshot_video(const pl_frame* image,
                                                                         const pl_frame& target,
                                                                         OutputSize out,
                                                                         const RingFrame* frame) {
  if (!snapshot_clean_possible(target)) return false;
  const pl_gpu gpu = vk->gpu;
  const pl_tex dst = target.planes[0].texture;
  pl_tex_params params{};
  params.w = dst->params.w;
  params.h = dst->params.h;
  params.format = dst->params.format;
  params.renderable = true;
  params.blit_src = true;
  params.blit_dst = true;
  params.host_readable = true;
  pl_tex clean = pl_tex_create(gpu, &params);
  if (clean == nullptr) return false;  // refus avant la seule avance du grade
  pl_frame into = target;
  into.planes[0].texture = clean;
  into.overlays = nullptr;
  into.num_overlays = 0;
  auto drawn = compose(image, into);
  if (drawn) {
    pl_tex_blit_params blit{};
    blit.src = clean;
    blit.dst = dst;
    pl_tex_blit(gpu, &blit);
    drawn = draw_overlays(target, {target.overlays, static_cast<std::size_t>(target.num_overlays)});
    if (drawn) take_snapshot(image, target, out, nullptr, frame, clean);
  }
  pl_tex_destroy(gpu, &clean);
  if (!drawn) return std::unexpected(std::move(drawn.error()));
  return true;
}

std::expected<void, Refusal> PlaceboScreen::Impl::save_snapshot(const pl_frame* image, const pl_frame& target,
                                                                OutputSize out, const ImDrawData* ui_data,
                                                                const std::filesystem::path& path) {
  const pl_gpu gpu = vk->gpu;
  pl_tex_params params{};
  params.w = out.width;
  params.h = out.height;
  // PQ seulement si l'écran le reçoit ; sinon l'instantané reste en SDR.
  const bool pq = core::to_utf8(path).ends_with(".pq.ppm") && target.color.transfer == PL_COLOR_TRC_PQ;
  // Constat 6 de l'audit du grade : le grade chargé est celui du PQ ; rendu en sRGB, l'instantané sort sans
  // lui (coché ou décoché, le même fichier). Seul .pq.ppm est fidèle : le journal le dit.
  if (!pq && target.color.transfer == PL_COLOR_TRC_PQ && grade && channel)
    channel->warn(
        "instantané {} : sortie HDR10, l'image SDR est sans grade ; un nom en .pq.ppm garde "
        "l'image gradée telle que l'écran la reçoit",
        core::to_utf8(path.filename()));
  params.format = pl_find_named_fmt(gpu, pq ? "rgba16" : "rgba8");
  params.renderable = true;
  params.blit_dst = true;
  params.host_readable = true;
  pl_tex tex = pl_tex_create(gpu, &params);
  if (tex == nullptr)
    return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_tex_create (instantané)"});
  pl_frame sdr = target;
  sdr.num_planes = 1;
  sdr.planes[0] = {};
  sdr.planes[0].texture = tex;
  sdr.planes[0].components = 4;
  for (int c = 0; c < 4; ++c) sdr.planes[0].component_mapping[c] = c;
  sdr.repr = pl_color_repr_rgb;
  if (snapshot_filter.video_only) {
    // Un banc compare les pixels de la vidéo, pas l'état du curseur, les dégradés animés de la barre ou
    // les sous-titres. Ne modifier ni la vraie composition de l'écran ni l'instantané historique.
    sdr.overlays = nullptr;
    sdr.num_overlays = 0;
  }
  // A10-18 : une fenêtre SDR donne l'instantané dans son propre espace (primaires et courbe de la surface),
  // ce que l'écran reçoit ; avant, toujours sRGB, donc une image qui n'était pas celle de la fenêtre dès que
  // la surface n'était pas en sRGB. Une fenêtre HDR sans « .pq.ppm » reste rendue en sRGB.
  sdr.color = snapshot_keeps_target(pq, pl_color_transfer_is_hdr(target.color.transfer))
                  ? target.color
                  : pl_color_space_srgb;
  sdr.crop = {0, 0, static_cast<float>(out.width), static_cast<float>(out.height)};
  if (image != nullptr)
    pl_rect2df_aspect_set(&sdr.crop, pl_rect2df_aspect(&image->crop) * static_cast<float>(sample_aspect),
                          0.0F);
  const std::size_t bytes = pq ? 2 : 1;
  std::vector<std::uint8_t> pixels(static_cast<std::size_t>(out.width) *
                                   static_cast<std::size_t>(out.height) * 4 * bytes);
  auto rendered = compose(image, sdr);
  if (rendered && !snapshot_filter.video_only) draw_ui(ui_data, sdr);
  pl_tex_transfer_params download{};
  download.tex = tex;
  download.ptr = pixels.data();
  const bool read = rendered && pl_tex_download(gpu, &download);
  pl_tex_destroy(gpu, &tex);
  if (!rendered) return rendered;
  if (!read) return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_tex_download (instantané)"});
  std::ofstream file(path, std::ios::binary);
  file << std::format("P6\n{} {}\n{}\n", out.width, out.height, pq ? 65535 : 255);
  for (std::size_t i = 0; i < pixels.size(); i += 4 * bytes) {
    if (!pq) {
      file.write(reinterpret_cast<const char*>(&pixels[i]), 3);
      continue;
    }
    for (std::size_t c = 0; c < 3; ++c) {  // PPM 16 bits : poids fort d'abord
      const std::array<char, 2> sample{static_cast<char>(pixels[i + 2 * c + 1]),
                                       static_cast<char>(pixels[i + 2 * c])};
      file.write(sample.data(), 2);
    }
  }
  if (!file) return std::unexpected(Refusal{RefusalCode::IoFailed, "écriture de l'instantané"});
  channel->info("instantané écrit : {}", core::to_utf8(path.filename()));
  return {};
}

void PlaceboScreen::Impl::take_snapshot(const pl_frame* image, const pl_frame& target, OutputSize out,
                                        const ImDrawData* drawn_ui, const RingFrame* frame, pl_tex presented,
                                        std::string_view refusal) {
  if (!snapshot || !snapshot_filter.accepts(frame)) return;
  std::filesystem::path path = *snapshot;
  if (snapshot_count > 1) {
    // « nom.pq.ppm » → « nom-001.pq.ppm », « nom.ppm » → « nom-001.ppm ».
    const std::string file = core::to_utf8(path.filename());
    const std::size_t dot = file.ends_with(".pq.ppm") ? file.size() - 7 : file.rfind('.');
    path.replace_filename(
        core::path_from_utf8(std::format("{}-{:03}{}", file.substr(0, dot), snapshot_index + 1,
                                         dot == std::string::npos ? std::string() : file.substr(dot))));
  }
  if (++snapshot_index >= snapshot_count) snapshot.reset();
  if (snapshot_index == 1 && snapshot_filter.video_only)
    channel->info("instantané vidéo seule : sans interface ni incrustations");
  if (snapshot_filter.presented && presented == nullptr) {
    channel->warn("instantané présenté {} : refus ({}) au PTS {} us ; aucun second rendu",
                  core::to_utf8(path.filename()), refusal, frame != nullptr ? frame->pts_us : kNoPts);
    return;
  }
  auto saved = snapshot_filter.presented ? save_presented_snapshot(target, presented, path)
                                         : save_snapshot(image, target, out, drawn_ui, path);
  if (!saved) {
    channel->warn("instantané {} : {}", core::to_utf8(path.filename()), saved.error().detail);
    return;
  }
  note_snapshot_effects(core::to_utf8(path.filename()), frame);
  if (snapshot_filter.presented && frame != nullptr)
    channel->info("instantané présenté : génération {}, époque {}, slot {}, signal {}", frame->generation,
                  frame->epoch, frame->slot, frame->ready_value);
  if (frame != nullptr)
    channel->info("instantané {} : pts {} us, paire {}→{}, instant {}/{}", core::to_utf8(path.filename()),
                  frame->pts_us, frame->left.value, frame->right.value, frame->t_num, frame->t_den);
}

namespace {

// « 16:20,042 » : le pts d'une image à la milliseconde, pour reconnaître la même image d'une capture à
// l'autre.
std::string clock_ms(std::int64_t pts_us) {
  if (pts_us == kNoPts) return "?";
  const std::int64_t ms = std::max<std::int64_t>(pts_us, 0) / 1000;
  return std::format("{}:{:02},{:03}", ms / 60'000, (ms / 1000) % 60, ms % 1000);
}

}  // namespace

// L'essai du PC du 19/11 ne pouvait pas dire d'une capture si la carte de la scène était déjà là, ni si deux
// captures montraient la même image : le journal dit à chaque instantané l'image (son pts, source ou instant
// interpolé) et son masque, celui de l'écran ou celui de la source gradée avant le warp.
void PlaceboScreen::Impl::note_snapshot_effects(const std::string& name, const RingFrame* frame) const {
  if (!grade) return;
  const std::string image =
      std::format("image {} à {}", shown_source ? "source" : "interpolée", clock_ms(shown_pts));
  const std::string where = frame_graded ? "grade avant le warp" : "écran";
  EffectSummary seen;
  if (frame_graded) {
    const auto exact =
        frame && frame->left == frame->right
            ? source_grade_share->effects(frame->generation, frame->epoch, frame->pts_us, frame->right)
            : std::nullopt;
    if (!exact) {
      channel->info(
          "instantané {} ({}) : masque des effets ({}) non mesuré pour cette image, "
          "aucun masque d'une autre source ne lui est attribué",
          name, image, where);
      return;
    }
    seen = *exact;
  } else {
    seen = effect_summary(effects.mask(), effects_on);
    seen.pts_us = shown_pts;
  }
  if (!seen.on) {
    channel->info(
        "instantané {} ({}) : masque des effets ({}) neutre : pas encore de carte de la scène, ou rien "
        "de retenu ni d'effet sûr",
        name, image, where);
    return;
  }
  channel->info(
      "instantané {} ({}) : masque des effets ({}) de {} × {} tuiles, effet sûr sur {:.0f} % d'entre "
      "elles, marge des éclats retenue sur {:.0f} %",
      name, image, where, seen.cols, seen.rows, 100.0 * seen.sure, 100.0 * seen.held);
}

}  // namespace kirari::app::play
