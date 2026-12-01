// Le grade avant le warp (source_grade.h), côté libplacebo : deux images au protocole du ring (core/ring.h),
// l'entrée que le backend écrit et la sortie qu'il relit, un renderer et un grade à part. Tout tourne sur le
// fil de l'agrandissement ; pl_gpu y est sûr (pl_gpu_limits.thread_safe sous Vulkan).
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "app/play/placebo_impl.h"
#include "app/play/source_grade.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

constexpr std::uint32_t kIn = 0;
constexpr std::uint32_t kOut = 1;
// Le numéro de slot que le backend voit pour ces deux images. Elles portent la génération du ring de
// l'écran, et le backend TensorRT reconnaît un slot importé à son seul numéro dans la génération
// (TensorRtBackend::slot) : avec 0 et 1, il écrivait dans les slots 0 et 1 de l'écran et attendait leurs
// sémaphores, et la lecture se figeait. Les deux derniers numéros (64 au plus) restent hors du ring.
constexpr std::uint32_t kBackendIndex = 62;

std::unexpected<Refusal> grade_refusal(Refusal error, bool source_intact) {
  error.recoverable = source_intact && error.code != RefusalCode::DeviceLost;
  return std::unexpected(std::move(error));
}

pl_frame frame_of(pl_tex tex, const pl_color_space& color) {
  pl_frame frame{};
  frame.num_planes = 1;
  frame.planes[0].texture = tex;
  frame.planes[0].components = 3;
  frame.planes[0].component_mapping[0] = 0;
  frame.planes[0].component_mapping[1] = 1;
  frame.planes[0].component_mapping[2] = 2;
  frame.repr = pl_color_repr_rgb;
  frame.color = color;
  frame.crop = {0, 0, static_cast<float>(tex->params.w), static_cast<float>(tex->params.h)};
  return frame;
}

class PlaceboSourceGrader final : public SourceGrader {
 public:
  PlaceboSourceGrader(pl_gpu gpu, pl_log log, std::shared_ptr<SourceGradeShare> share, bool external,
                      double source_fps, std::uint32_t generation)
      : gpu_(gpu),
        log_(log),
        share_(std::move(share)),
        external_(external),
        fps_(source_fps),
        generation_(generation) {}
  PlaceboSourceGrader(const PlaceboSourceGrader&) = delete;
  PlaceboSourceGrader& operator=(const PlaceboSourceGrader&) = delete;
  PlaceboSourceGrader(PlaceboSourceGrader&&) = delete;
  PlaceboSourceGrader& operator=(PlaceboSourceGrader&&) = delete;
  ~PlaceboSourceGrader() override {
    // Aussi sans aucune image gradée : la mesure dit alors pourquoi l'écran a tout gradé.
    if (graded_ > 0 || left_ > 0) {
      log_channel("app")->info(
          "grade avant le warp : {} images sources gradées, moyenne GPU {:.3f} ms ; {} laissées à l'écran{}",
          graded_, timed_ > 0 ? static_cast<double>(gpu_ns_) / 1e6 / static_cast<double>(timed_) : 0.0, left_,
          left_ > 0 ? std::format(" ({})", left_why_) : std::string());
    }
    if (const auto line = effect_tally_line("grade avant le warp", effects_tally_))
      log_channel("app")->info("{}", *line);
    ring_.clear(gpu_);
    pl_renderer_destroy(&renderer_);
    grade_.reset();
  }

  std::expected<bool, Refusal> grade(gpu::KernelOps& ops, const gpu::Tensor& rgb, bool debanded,
                                     const GradedSource& source) override {
    const SourceGradeState state = share_->get(generation_);
    if (!state.params) {
      ++left_;
      left_why_ = state.off;
      return false;
    }
    if (rgb.shape.dims.size() != 4)
      return grade_refusal({.code = RefusalCode::ShapeInvalid, .detail = "grade avant le warp : tenseur"},
                           true);
    const int width = static_cast<int>(rgb.shape.dims[3]);
    const int height = static_cast<int>(rgb.shape.dims[2]);
    if (auto ok = open(width, height); !ok) return grade_refusal(std::move(ok.error()), true);
    if (auto ok = follow(state); !ok) return grade_refusal(std::move(ok.error()), true);
    follow_effects(source);

    // Entrée : le backend écrit (attente de sa libération, signal impair), libplacebo la lit puis la rend.
    const std::uint64_t in_ready = in_ready_ == 0 ? 1 : in_ready_ + 2;
    if (auto ok = ops.write_ring(rgb, slots_[kIn], {.wait_value = in_ready - 1, .signal_value = in_ready});
        !ok)
      return grade_refusal(std::move(ok.error()), true);
    in_ready_ = in_ready;
    const RingFrame in{.slot = kIn, .generation = ring_generation_, .ready_value = in_ready};
    const RingFrame out{.slot = kOut, .generation = ring_generation_, .ready_value = out_free_};
    auto in_tex = ring_.acquire(gpu_, in);
    if (!in_tex) return grade_refusal(std::move(in_tex.error()), true);
    auto out_tex = ring_.acquire(gpu_, out);
    if (!out_tex) {
      ring_.retire(gpu_, in);
      return grade_refusal(std::move(out_tex.error()), true);
    }
    const bool drawn = render(*in_tex, *out_tex, state, state.deband && !debanded);
    // Rendus au backend même après un échec : les valeurs des sémaphores restent croissantes.
    ring_.retire(gpu_, in);
    ring_.retire(gpu_, out);
    const std::uint64_t out_ready = out_free_ + 1;
    out_free_ = out_ready + 1;
    if (!drawn)
      return grade_refusal(
          {.code = RefusalCode::VendorCallFailed, .detail = "grade avant le warp : pl_render_image"}, true);
    // Sortie : libplacebo l'a écrite (signal impair), le backend la relit dans le tenseur puis la libère.
    if (auto ok = ops.read_ring(slots_[kOut], {.wait_value = out_ready, .signal_value = out_free_}, rgb);
        !ok) {
      // Un backend sans read_ring (ou un format refusé) n'a pas écrit ; les autres erreurs ne prouvent pas
      // que le tenseur de source est intact, notamment après le lancement avant le signal du slot.
      const bool intact = ok.error().code == RefusalCode::FormatUnsupported;
      return grade_refusal(std::move(ok.error()), intact);
    }
    ++graded_;
    return true;
  }

 private:
  // Les deux images à la taille des slots du ring de l'écran ; refaites si elle change.
  std::expected<void, Refusal> open(int width, int height) {
    if (!slots_.empty() && slots_[kIn].width == width && slots_[kIn].height == height) return {};
    // La sortie est la cible de pl_render_image : sans renderable, libplacebo la refuse (rc.13, TensorRT).
    auto slots = ring_.create(gpu_, width, height, 2, external_, RingFormat::Rgba16Unorm, true);
    if (!slots) return std::unexpected(std::move(slots.error()));
    ring_generation_ = slots->front().generation;
    // Le backend n'a qu'une génération de ring à la fois (la plus récente retire les vues des autres) : ces
    // deux images portent celle du ring de l'écran.
    for (RingSlotDesc& slot : *slots) {
      slot.generation = generation_;
      slot.index += kBackendIndex;
    }
    slots_ = std::move(*slots);
    in_ready_ = 0;
    out_free_ = 0;
    if (renderer_ == nullptr) renderer_ = pl_renderer_create(log_, gpu_);
    if (renderer_ == nullptr) return refuse(RefusalCode::VendorCallFailed, "pl_renderer_create");
    return {};
  }

  // Le grade à part suit celui de l'écran : ses LUT (par identité), ses paramètres, la passe de sortie.
  std::expected<void, Refusal> follow(const SourceGradeState& state) {
    if (!state.params) return {};  // sans grade, rien à suivre (l'appelant l'a déjà écarté)
    const render::GradeParams& wanted = *state.params;
    if (!grade_) {
      auto made = render::Grade::create(gpu_);
      if (!made) return std::unexpected(std::move(made.error()));
      grade_.emplace(std::move(*made));
      looks_.reset();
    }
    render::Grade& grade = *grade_;
    if (!looks_ || *looks_ != state.looks) {
      if (auto ok = grade.set_looks(state.looks); !ok) return ok;
      looks_ = state.looks;
    }
    if (grade.params() != wanted) grade.set_params(wanted);
    grade.set_kwin_match(state.kwin);
    // Une fois par source : les lissages du grade gardent leur durée en secondes.
    grade.set_video_fps(fps_);
    return {};
  }

  // Éclats sur les seuls effets (effect_book.h) : le masque de cette source, posé dans le grade à part comme
  // l'écran le pose dans le sien (PlaceboScreen::Impl::follow_effects).
  void follow_effects(const GradedSource& source) {
    if (!grade_) return;  // jamais : follow vient de le poser
    if (source.synthetic_fraction) {
      // La clé GMFSS n'est pas la source b : ne pas lui prêter le masque plein de b, ni déplacer
      // l'historique des sources (la prochaine tenue doit encore suivre la vraie source).
      render::EffectMask transient;
      const float t = *source.synthetic_fraction;
      if (t > 0.0F && t < 1.0F && source.effects && source.effects->epoch == source.epoch &&
          effect_can_boost(source.effects) && !source.effects->tiles->hold)
        transient.update(*source.effects->tiles, t);
      grade_->set_effect_mask(&transient);
      return;  // pas de note de source ni de mesure au PTS de b pour une clé intermédiaire
    }
    const auto exact = source.effects && source.effects->right == source.id ? source.effects : std::nullopt;
    effects_.source(source.epoch, source.pts_us, exact);
    const bool on = grade_->set_effect_mask(&effects_.mask());
    effects_tally_.count(exact.has_value(), on, effects_.mask(), source.pts_us);
    EffectSummary seen = effect_summary(effects_.mask(), on);
    seen.pts_us = source.pts_us;
    seen.epoch = source.epoch;
    seen.source = source.id;
    share_->note_effects(generation_, seen);
    if (const auto& refused = grade_->effect_mask_refusal(); refused && !effects_refusal_noted_) {
      effects_refusal_noted_ = true;
      log_channel("app")->warn(
          "grade avant le warp : passe du masque des effets refusée ({}), marge des éclats sur toute lumière",
          refused->detail);
    }
  }

  bool render(pl_tex in, pl_tex out, const SourceGradeState& state, bool deband) {
    static const pl_deband_params kQuietDeband = [] {
      pl_deband_params quiet = pl_deband_default_params;
      quiet.grain = 0.0F;
      return quiet;
    }();
    pl_render_params params = pl_render_default_params;
    params.dither_params = nullptr;  // RGBA16 : l'écran tramera vers sa sortie
    if (deband) params.deband_params = &kQuietDeband;
    if (!grade_) return false;  // follow() pose le grade avant tout rendu
    const std::span<const pl_hook* const> hooks = grade_->hooks();
    params.hooks = hooks.data();
    params.num_hooks = static_cast<int>(hooks.size());
    params.info_priv = this;
    params.info_callback = [](void* priv, const pl_render_info* info) {
      if (info->stage != PL_RENDER_STAGE_FRAME || info->pass == nullptr) return;
      auto& self = *static_cast<PlaceboSourceGrader*>(priv);
      self.gpu_ns_ += info->pass->last;
      if (info->index == 0) ++self.timed_;
    };
    const pl_frame image = frame_of(in, state.source);
    const pl_frame target = frame_of(out, state.target);
    return pl_render_image(renderer_, &image, &target, &params);
  }

  pl_gpu gpu_;
  pl_log log_;
  std::shared_ptr<SourceGradeShare> share_;  // lu à chaque source, et le masque des effets y est noté
  bool external_;
  double fps_;
  std::uint32_t generation_;
  PlaceboRing ring_;
  std::uint32_t ring_generation_ = 0;
  std::vector<RingSlotDesc> slots_;
  std::uint64_t in_ready_ = 0;  // dernière valeur prête de l'entrée (impaire), 0 avant la première
  std::uint64_t out_free_ = 0;  // valeur où la sortie est libre (paire), 0 avant le premier rendu
  pl_renderer renderer_ = nullptr;
  std::optional<render::Grade> grade_;
  EffectFollower effects_;
  EffectTally effects_tally_;  // les sources gradées (journal de fin)
  bool effects_refusal_noted_ = false;
  std::optional<std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots>> looks_;
  std::uint64_t graded_ = 0;
  std::uint64_t gpu_ns_ = 0;
  std::uint64_t timed_ = 0;
  std::uint64_t left_ = 0;     // images laissées à l'écran : rien publié à grader (SourceGradeState::off)
  std::string_view left_why_;  // la dernière raison
};

}  // namespace

std::shared_ptr<SourceGrader> PlaceboScreen::source_grader(bool external, double source_fps,
                                                           std::uint32_t generation) {
  return std::make_shared<PlaceboSourceGrader>(impl_->vk->gpu, impl_->log, impl_->source_grade_share,
                                               external, source_fps, generation);
}

}  // namespace kirari::app::play
