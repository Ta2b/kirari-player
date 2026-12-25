// Grade (grade.h): the settings, the LUTs and the display match, handed to the pass (grade_pass.h), and the
// emitter detector's hook. Method and measurements: docs/anime-hdr.md.
//
// SDR output of the anime method (GradeParams::sdr_tm): the pass reads the target's SDR image, places its
// white at sdr_white in BT.2020, grades it as toward an HDR display, then brings it back to SDR.
#include "render/grade.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

#include "render/grade_pass.h"
#include "render/shaders.h"

namespace kirari::render {
namespace {

// The detector's text for the stage: in libplacebo, PREOUTPUT receives RGB after color management; OUTPUT
// already receives YCbCr.
std::string detector_text(Grade::Target target) {
  std::string text(shaders::emitters);
  if (target == Grade::Target::Display) return text;
  constexpr std::string_view from = "//!HOOK OUTPUT\n";
  constexpr std::string_view to = "//!HOOK PREOUTPUT\n";
  for (std::size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size()))
    text.replace(at, from.size(), to);
  return text;
}

}  // namespace

struct Grade::Impl {
  std::unique_ptr<GradePass> pass;
  // The emitter detector and its parameter, the level of the source's white.
  const pl_hook* detector = nullptr;
  pl_var_data* detector_white = nullptr;
  std::array<const pl_hook*, 2> hooks{};

  GradeParams params;
  std::array<std::shared_ptr<const CubeLut>, kLookSlots> sources;
  std::optional<KwinMatch> kwin;
  // Recomputed as soon as the parameters, the stack or the display change; nothing without the compression.
  std::optional<OutputTune> tune;
  // Read from a frame the grade was already applied to; made on its first read after a change.
  std::optional<GradeCurve> curve;

  std::array<const CubeLut*, kLookSlots> looks() const {
    std::array<const CubeLut*, kLookSlots> out{};
    std::ranges::transform(sources, out.begin(), [](const auto& lut) { return lut.get(); });
    return out;
  }
  bool emitters() const { return kwin && (params.emit_strength > 0.0 || params.emit_view > 0.5); }
  void apply() {
    tune = kwin ? std::optional(output_tune(params, looks(), kwin->reference, kwin->peak)) : std::nullopt;
    curve.reset();
    detector_white->f = static_cast<float>(source_white(params));
    pass->set(params, tune);
  }

  Impl() = default;
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;
  ~Impl() { pl_mpv_user_shader_destroy(&detector); }
};

std::expected<Grade, Refusal> Grade::create(pl_gpu gpu, Target target) {
  auto impl = std::make_unique<Impl>();
  auto pass = GradePass::create(gpu, target == Target::Yuv ? PL_HOOK_PRE_OUTPUT : PL_HOOK_OUTPUT);
  if (!pass) return std::unexpected(std::move(pass.error()));
  impl->pass = std::move(*pass);
  const std::string text = detector_text(target);
  impl->detector = pl_mpv_user_shader_parse(gpu, text.data(), text.size());
  if (impl->detector == nullptr || impl->detector->num_parameters != 1)
    return std::unexpected(
        Refusal{RefusalCode::VendorCallFailed, "pl_mpv_user_shader_parse (emitters.hook)"});
  impl->detector_white = impl->detector->parameters[0].data;
  impl->hooks = {impl->detector, impl->pass->hook()};
  impl->apply();
  return Grade(std::move(impl));
}

// --- Settings ---

void Grade::set_params(const GradeParams& params) {
  impl_->params = params;
  impl_->apply();
}

const GradeParams& Grade::params() const {
  return impl_->params;
}

void Grade::set_kwin_match(std::optional<KwinMatch> match) {
  // Called at each presentation: output_tune, one traversal of the stack, is only redone if the match
  // changes. Clamped once here: the pass and output_tune target the same display. The peak follows the
  // reference: only their ratio counts in the PQ signal, and KDE's slider goes down to 5 nits.
  if (match) {
    const double reference = std::clamp(match->reference, 50.0, 1000.0);
    match->peak = std::clamp(match->peak * reference / std::max(match->reference, 1.0), 100.0, 10000.0);
    match->reference = reference;
  }
  if (match == impl_->kwin) return;
  impl_->kwin = match;
  impl_->apply();
}

std::expected<void, Refusal> Grade::set_looks(const std::array<const CubeLut*, kLookSlots>& luts) {
  std::array<std::shared_ptr<const CubeLut>, kLookSlots> sources;
  for (std::size_t i = 0; i < kLookSlots; ++i) {
    if (luts[i] == nullptr) continue;
    for (std::size_t j = 0; j < i && !sources[i]; ++j)
      if (sources[j] && (luts[j] == luts[i] || *sources[j] == *luts[i])) sources[i] = sources[j];
    // Already set (the same stack set again): kept without a copy.
    for (std::size_t j = 0; j < kLookSlots && !sources[i]; ++j)
      if (impl_->sources[j].get() == luts[i]) sources[i] = impl_->sources[j];
    if (!sources[i]) sources[i] = std::make_shared<const CubeLut>(*luts[i]);
  }
  return set_looks(sources);
}

std::expected<void, Refusal> Grade::set_looks(
    const std::array<std::shared_ptr<const CubeLut>, kLookSlots>& luts) {
  std::array<const CubeLut*, kLookSlots> slots{};
  for (std::size_t i = 0; i < kLookSlots; ++i) slots[i] = luts[i].get();
  if (auto set = impl_->pass->set_looks(slots); !set) return set;
  impl_->sources = luts;
  impl_->apply();
  return {};
}

std::array<std::shared_ptr<const CubeLut>, kLookSlots> Grade::shared_looks() const {
  return impl_->sources;
}

// --- State ---

std::optional<OutputTune> Grade::output() const {
  return impl_->tune;
}

const std::optional<GradeCurve>& Grade::curve() const {
  if (!impl_->curve && impl_->params.sdr_tm <= 0.5)
    impl_->curve = grade_curve(impl_->params, impl_->looks(), impl_->tune);
  return impl_->curve;
}

bool Grade::look_active() const {
  const std::array<const CubeLut*, kLookSlots> luts = impl_->looks();
  return LookChain{.luts = luts, .mixes = impl_->params.look_mixes}.active();
}

std::span<const pl_hook* const> Grade::hooks() const {
  const std::span<const pl_hook* const> all = impl_->hooks;
  return impl_->emitters() ? all : all.subspan(1);
}

bool Grade::takes(const pl_color_space& source, const pl_color_space& target) {
  return impl_->pass->takes(source, target);
}

bool Grade::draw(pl_dispatch dispatch, pl_tex in, pl_tex out) {
  return impl_->pass->draw(dispatch, in, out);
}

std::uint64_t Grade::table_fills() const {
  return impl_->pass->fills();
}

bool Grade::failed() const {
  return impl_->pass->failed();
}

Grade::Grade(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Grade::Grade(Grade&&) noexcept = default;
Grade& Grade::operator=(Grade&&) noexcept = default;
Grade::~Grade() = default;

}  // namespace kirari::render
