// Grade (grade.h): the three hooks read by libplacebo (the per-pixel grade, the look, the true black) and the
// writing of their //!PARAM, including those of the last pass (output_tune.h) and of the single-table look.
// Method and measurements: docs/anime-hdr.md; the LUT stack: docs/luts.md.
//
// SDR output of the anime method (GradeParams::sdr_tm): the anime pass reads the target's SDR image and puts
// it into PQ BT.2020 itself (its white at sdr_white), without one more full-size pass; the following passes
// work as toward an HDR display, and the last one (anime-hdr-black.hook) brings it back to SDR.
#include "render/grade.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "render/look_table.h"
#include "render/output_tune.h"
#include "render/shaders.h"

namespace kirari::render {
namespace {

// --- Hook parameters ---

// A //!PARAM and the GradeParams field that sets it.
struct ParamBinding {
  std::string_view name;
  double GradeParams::* field = nullptr;
};

double value_of(const GradeParams& params, const ParamBinding& binding) {
  return params.*binding.field;
}

constexpr std::array kGradeParams = {
    ParamBinding{"peak", &GradeParams::peak},
    ParamBinding{"paper", &GradeParams::paper},
    ParamBinding{"shadows", &GradeParams::shadows},
    ParamBinding{"shadow_knee", &GradeParams::shadow_knee},
    ParamBinding{"adapt", &GradeParams::adapt},
    ParamBinding{"sdr_white", &GradeParams::sdr_white},
    ParamBinding{"sdr_tm", &GradeParams::sdr_tm},
    ParamBinding{"sdr_gamma", &GradeParams::sdr_gamma},
    ParamBinding{"fs_series", &GradeParams::fs_series},
    ParamBinding{"an_lift", &GradeParams::an_lift},
    ParamBinding{"an_punch", &GradeParams::an_punch},
    ParamBinding{"an_chroma", &GradeParams::an_chroma},
};

constexpr std::array kLookParams = {
    ParamBinding{"look_white", &GradeParams::look_white},
    ParamBinding{"look_pq", &GradeParams::look_pq},
    ParamBinding{"look_clean", &GradeParams::look_clean},
};

// --- Look hook text ---

// The name of the parameter or texture of the `slot`-th slot (0: the first, without a number).
std::string slot_name(std::string_view base, std::size_t slot) {
  return slot == 0 ? std::string(base) : std::format("{}{}", base, slot + 1);
}

// The input of a LUT's grid in the hook: c, or c brought to its domain (DOMAIN_MIN/MAX, LUT_3D_INPUT_RANGE),
// like sample_lut. The shipped LUTs have no domain: their text does not change.
std::string lut_input(const CubeLut& lut) {
  constexpr std::array<float, 3> kUnitMin{0.0F, 0.0F, 0.0F};
  constexpr std::array<float, 3> kUnitMax{1.0F, 1.0F, 1.0F};
  if (lut.domain_min == kUnitMin && lut.domain_max == kUnitMax) return "c";
  const std::array<float, 3>& lo = lut.domain_min;
  const std::array<float, 3>& hi = lut.domain_max;
  return std::format("(c - vec3({:.9g}, {:.9g}, {:.9g})) / vec3({:.9g}, {:.9g}, {:.9g})", lo[0], lo[1], lo[2],
                     hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
}

// The distinct LUTs of the slots, in the order of their textures (AJG_LUT, AJG_LUT2…), and the texture each
// slot reads. Two slots with the same content share a texture (the default stack: 19 slots, 4 textures).
struct LookTextures {
  std::vector<const CubeLut*> distinct;
  std::array<std::size_t, kLookSlots> texture{};
};

LookTextures look_textures(const std::array<const CubeLut*, kLookSlots>& luts) {
  LookTextures out;
  for (std::size_t i = 0; i < kLookSlots; ++i) {
    if (luts[i] == nullptr) continue;
    const auto same = std::ranges::find_if(
        out.distinct, [&](const CubeLut* seen) { return seen == luts[i] || *seen == *luts[i]; });
    out.texture[i] = static_cast<std::size_t>(same - out.distinct.begin());
    if (same == out.distinct.end()) out.distinct.push_back(luts[i]);
  }
  return out;
}

// The look hook text for the LUTs set, without the texture blocks. The file's //@LOOK_...@ marks receive the
// strengths (one //!PARAM per slot, adjustable without re-reading the hook), the textures and the chain: each
// occupied slot reads its LUT and blends into it, in order. The single-table look (render/look_table.h)
// reuses its GLSL.
std::string look_glsl(const std::array<const CubeLut*, kLookSlots>& luts, const LookTextures& textures) {
  std::string params;
  std::string chain = "vec3 ajl_chain(vec3 c) {\n";
  for (std::size_t i = 0; i < kLookSlots; ++i) {
    const std::string mix = slot_name("look_mix", i);
    if (i > 0) {
      params += std::format(
          "//!PARAM {}\n//!DESC LUT {} strength (0 = none)\n//!TYPE float\n//!MINIMUM 0.0\n"
          "//!MAXIMUM 1.0\n0.0\n\n",
          mix, i + 1);
    }
    if (luts[i] == nullptr) continue;
    chain += std::format(
        "    if ({0} > 0.0) {{\n        vec3 pos = (clamp({4}, 0.0, 1.0) * {1}.0 + 0.5) / {2}.0;\n"
        "        c = mix(c, clamp({3}_tex(pos).rgb, 0.0, 1.0), {0});\n    }}\n",
        mix, luts[i]->size - 1, luts[i]->size, slot_name("AJG_LUT", textures.texture[i]),
        lut_input(*luts[i]));
  }
  chain += "    return c;\n}\n";
  std::string binds;
  for (std::size_t t = 0; t < textures.distinct.size(); ++t)
    binds += std::format("//!BIND {}\n", slot_name("AJG_LUT", t));
  std::string text(shaders::anime_hdr_look);
  const auto replace = [&text](std::string_view mark, const std::string& with) {
    const std::size_t at = text.find(mark);
    if (at != std::string::npos) text.replace(at, mark.size(), with);
  };
  replace("//@LOOK_PARAMS@", params);
  replace("//@LOOK_BINDS@\n", binds);  // without a LUT, the line disappears: an empty line would cut the
                                       // header
  replace("//@LOOK_CHAIN@", chain);
  return text;
}

// The whole hook: the text, then its //!TEXTURE blocks (a texture's body runs until the next directive).
std::string look_text(const std::array<const CubeLut*, kLookSlots>& luts) {
  const LookTextures textures = look_textures(luts);
  std::string text = look_glsl(luts, textures);
  text += '\n';
  for (std::size_t t = 0; t < textures.distinct.size(); ++t)
    text += lut_texture_block(*textures.distinct[t], slot_name("AJG_LUT", t));
  return text;
}

// --- Reading the hooks ---

constexpr std::array kBlackParams = {
    ParamBinding{"black_lo", &GradeParams::black_lo},
    ParamBinding{"black_hi", &GradeParams::black_hi},
    ParamBinding{"sdr_gamma", &GradeParams::sdr_gamma},
    ParamBinding{"sdr_tm", &GradeParams::sdr_tm},
    ParamBinding{"tm_white", &GradeParams::tm_white},
    ParamBinding{"tm_top", &GradeParams::tm_top},
    ParamBinding{"an_gamut", &GradeParams::an_gamut},
    ParamBinding{"emit_strength", &GradeParams::emit_strength},
    ParamBinding{"emit_view", &GradeParams::emit_view},
};

pl_var_data* find_param(const pl_hook& hook, std::string_view name) {
  for (int i = 0; i < hook.num_parameters; ++i) {
    const pl_hook_par& par = hook.parameters[i];
    if (par.type == PL_VAR_FLOAT && name == par.name) return par.data;
  }
  return nullptr;
}

struct ParsedHook {
  const pl_hook* hook = nullptr;
  std::vector<std::pair<pl_var_data*, ParamBinding>> params;
};

std::expected<ParsedHook, Refusal> parse(pl_gpu gpu, std::string_view text, std::string_view file,
                                         std::span<const ParamBinding> bindings, Grade::Target target,
                                         std::span<const ParamBinding> more = {}) {
  std::string before_encoding;
  if (target == Grade::Target::Yuv) {
    // In libplacebo, PREOUTPUT receives RGB after color management; OUTPUT already receives YCbCr.
    constexpr std::string_view from = "//!HOOK OUTPUT\n";
    constexpr std::string_view to = "//!HOOK PREOUTPUT\n";
    before_encoding = text;
    for (std::size_t at = before_encoding.find(from); at != std::string::npos;
         at = before_encoding.find(from, at + to.size())) {
      before_encoding.replace(at, from.size(), to);
    }
    text = before_encoding;
  }
  ParsedHook out;
  out.hook = pl_mpv_user_shader_parse(gpu, text.data(), text.size());
  if (out.hook == nullptr) {
    return std::unexpected(
        Refusal{RefusalCode::VendorCallFailed, std::format("pl_mpv_user_shader_parse ({})", file)});
  }
  std::vector<ParamBinding> all(bindings.begin(), bindings.end());
  all.insert(all.end(), more.begin(), more.end());
  for (const ParamBinding& binding : all) {
    pl_var_data* data = find_param(*out.hook, binding.name);
    if (data == nullptr) {
      pl_mpv_user_shader_destroy(&out.hook);
      return std::unexpected(
          Refusal{RefusalCode::FieldMissing, std::format("//!PARAM {} missing from {}", binding.name, file)});
    }
    out.params.emplace_back(data, binding);
  }
  return out;
}

// The look hook read by libplacebo, which creates the textures: on the rendering thread.
std::expected<ParsedHook, Refusal> parse_look(pl_gpu gpu, std::string_view text, Grade::Target target) {
  // A mark left behind (unexpected end of line) would cut the header: the hook would only compile at render
  // time, and libplacebo would drop it without telling the player.
  for (const std::string_view mark : {"//@LOOK_PARAMS@", "//@LOOK_BINDS@", "//@LOOK_CHAIN@"})
    if (text.find(mark) != std::string_view::npos)
      return std::unexpected(
          Refusal{RefusalCode::FieldMissing, "anime-hdr-look.hook: LOOK mark not replaced"});
  return parse(gpu, text, "anime-hdr-look.hook", kLookParams, target);
}

}  // namespace

// --- Creation and look ---

struct Grade::Impl {
  std::optional<Grade::KwinMatch> kwin;  // set_kwin_match, rewritten into a remade hook
  bool kwin_put = false;                 // kwin already written into the hooks
  void put_kwin();
  // The HDR output: the top of the curve, the rendered white and the highlight ceiling, recomputed as soon as
  // the parameters, the stack or the display change; nothing without the last pass.
  std::optional<OutputTune> tune;
  void put_output();
  // Read from a frame the grade was already applied to; made on its first read after a change.
  std::optional<GradeCurve> curve;
  ParsedHook grade;
  ParsedHook look;
  ParsedHook black;
  std::array<const pl_hook*, 3> hooks{};
  GradeParams params;
  pl_gpu gpu = nullptr;
  Target target = Target::Display;
  // The look's LUTs (copies: those of set_looks only live for the duration of the call), one per distinct
  // content, shared between the slots that repeat it (the shipped stack has 19 of them for 4 files).
  std::array<std::shared_ptr<const CubeLut>, kLookSlots> sources;
  std::array<const CubeLut*, kLookSlots> looks() const {
    std::array<const CubeLut*, kLookSlots> out{};
    for (std::size_t i = 0; i < kLookSlots; ++i) out[i] = sources[i].get();
    return out;
  }
  void write_params();
  // The single-table look (GradeParams::look_table): created at first need (34 MB), its LUTs redone after
  // set_looks; refused, the exact hook stays.
  std::unique_ptr<LookTable> table;
  bool table_refused = false;
  bool table_stale = true;  // the table's LUTs are no longer the ones set
  void put_table();

  Impl() = default;
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;
  ~Impl() {
    pl_mpv_user_shader_destroy(&grade.hook);
    pl_mpv_user_shader_destroy(&look.hook);
    pl_mpv_user_shader_destroy(&black.hook);
  }
};

std::expected<Grade, Refusal> Grade::create(pl_gpu gpu, Target target) {
  auto impl = std::make_unique<Impl>();
  impl->gpu = gpu;
  impl->target = target;
  // The parameters, then the anime pass.
  std::string text(shaders::anime_hdr_params);
  text += shaders::anime_hdr_anime;
  auto grade = parse(gpu, text, "anime-hdr-anime", kGradeParams, target);
  if (!grade) return std::unexpected(grade.error());
  impl->grade = std::move(*grade);
  auto look = parse_look(gpu, look_text({}), target);
  if (!look) return std::unexpected(look.error());
  impl->look = std::move(*look);
  auto black = parse(gpu, shaders::anime_hdr_black, "anime-hdr-black.hook", kBlackParams, target);
  if (!black) return std::unexpected(black.error());
  impl->black = std::move(*black);
  impl->hooks = {impl->grade.hook, impl->look.hook, impl->black.hook};
  Grade out(std::move(impl));
  out.set_params(GradeParams{});
  return out;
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
  auto look = parse_look(impl_->gpu, look_text(slots), impl_->target);
  if (!look) return std::unexpected(look.error());
  pl_mpv_user_shader_destroy(&impl_->look.hook);
  impl_->look = std::move(*look);
  impl_->hooks[1] = impl_->look.hook;
  impl_->sources = luts;
  impl_->table_stale = true;
  impl_->write_params();  // the parameters go into the new hook
  return {};
}

std::array<std::shared_ptr<const CubeLut>, kLookSlots> Grade::shared_looks() const {
  return impl_->sources;
}

Grade::Grade(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Grade::Grade(Grade&&) noexcept = default;
Grade& Grade::operator=(Grade&&) noexcept = default;
Grade::~Grade() = default;

// --- Writing the parameters ---

void Grade::set_params(const GradeParams& params) {
  impl_->params = params;
  impl_->write_params();
}

void Grade::Impl::write_params() {
  for (const ParsedHook* hook : {&grade, &look, &black}) {
    for (const auto& [data, binding] : hook->params) data->f = static_cast<float>(value_of(params, binding));
  }
  // The strength of each slot; a slot without a LUT stays at 0, skipped.
  const pl_hook& look_hook = *look.hook;
  const std::array<const CubeLut*, kLookSlots> luts = looks();
  const bool active = LookChain{.luts = luts, .mixes = params.look_mixes}.active();
  for (std::size_t i = 0; i < kLookSlots; ++i) {
    if (pl_var_data* mix = find_param(look_hook, slot_name("look_mix", i)))
      mix->f = sources[i] ? static_cast<float>(std::clamp(params.look_mixes[i], 0.0, 1.0)) : 0.0F;
  }
  // The softened toe goes with the HDR stack: its thresholds follow the source's lifted white.
  if (pl_var_data* toe = find_param(look_hook, "look_toe")) {
    const double white = params.adapt > 0.5 ? params.sdr_white : params.paper;
    toe->f = static_cast<float>(active && params.look_pq > 0.5 ? white * kAnimeLift : 0.0);
  }
  if (pl_var_data* on = find_param(look_hook, "look_on")) on->f = active ? 1.0F : 0.0F;
  put_output();
  put_table();
}

// The table reads the same //!PARAM as the exact hook: both return the same stack.
void Grade::Impl::put_table() {
  const std::array<const CubeLut*, kLookSlots> luts = looks();
  // Without a LUT to apply (an SDR output cuts the stack), the exact hook skips its pass: no table to hold.
  if (params.look_table <= 0.5 || !LookChain{.luts = luts, .mixes = params.look_mixes}.active()) {
    hooks[1] = look.hook;
    return;
  }
  if (!table && !table_refused) {
    auto made = LookTable::create(gpu, target == Target::Yuv ? PL_HOOK_PRE_OUTPUT : PL_HOOK_OUTPUT);
    if (made) {
      table = std::move(*made);
      table_stale = true;
    } else {
      table_refused = true;
    }
  }
  if (table && table_stale) {
    const LookTextures textures = look_textures(luts);
    if (table->set_looks(look_glsl(luts, textures), textures.distinct)) {
      table_stale = false;
    } else {
      table.reset();
      table_refused = true;
    }
  }
  if (table) {
    const pl_hook& hook = *look.hook;
    const auto value = [&hook](std::string_view name, float fallback) {
      const pl_var_data* data = find_param(hook, name);
      return data != nullptr ? data->f : fallback;
    };
    LookTable::Inputs in;
    for (std::size_t i = 0; i < kLookSlots; ++i) in.mixes[i] = value(slot_name("look_mix", i), 0.0F);
    in.white = value("look_white", 203.0F);
    in.pq = value("look_pq", 0.0F);
    in.toe = value("look_toe", 0.0F);
    in.gamma = value("look_gamma", 2.4F);
    in.clean = value("look_clean", 0.0F);
    in.on = value("look_on", 0.0F) > 0.5F;
    table->set_inputs(in);
  }
  hooks[1] = table && !table->failed() ? table->hook() : look.hook;
}

void Grade::Impl::put_output() {
  const std::array<const CubeLut*, kLookSlots> luts = looks();
  tune = kwin ? std::optional(output_tune(params, luts, kwin->reference, kwin->peak)) : std::nullopt;
  curve.reset();
  if (pl_var_data* emit = find_param(*grade.hook, "emit_on"))
    emit->f = (kwin && (params.emit_strength > 0.0 || params.emit_view > 0.5)) ? 1.0F : 0.0F;
  const auto put = [this](std::string_view name, double value) {
    if (pl_var_data* data = find_param(*black.hook, name)) data->f = static_cast<float>(value);
  };
  if (tune) {
    put("kwin_curve", std::clamp(tune->curve_peak, 50.0, 100000.0));
    put("kwin_gain", std::clamp(tune->curve_gain, 0.05, 1.0));
    put("kwin_surface", std::clamp(tune->white, 50.0, 10000.0));
  }
}

void Grade::set_kwin_match(std::optional<KwinMatch> match) {
  // Called at each presentation; the last pass (output_tune, one traversal of the stack) is only redone if
  // the match changes. set_params and set_looks redo it themselves. Clamped once here: the shader (put_kwin)
  // and the last pass (output_tune) target the same display. The peak follows the reference: only their ratio
  // counts in the PQ signal, and KDE's slider goes down to 5 nits.
  if (match) {
    const double reference = std::clamp(match->reference, 50.0, 1000.0);
    match->peak = std::clamp(match->peak * reference / std::max(match->reference, 1.0), 100.0, 10000.0);
    match->reference = reference;
  }
  if (impl_->kwin_put && match == impl_->kwin) return;
  impl_->kwin = match;
  impl_->kwin_put = true;
  impl_->put_kwin();
}

void Grade::Impl::put_kwin() {
  const auto put = [this](std::string_view name, double value) {
    if (pl_var_data* data = find_param(*black.hook, name)) data->f = static_cast<float>(value);
  };
  put("kwin_on", kwin ? 1.0 : 0.0);
  if (kwin) {
    put("kwin_ref", kwin->reference);
    put("kwin_peak", kwin->peak);
  }
  put_output();
}

// --- Grade state ---

std::optional<float> Grade::param(std::string_view name) const {
  for (const pl_hook* hook : {impl_->grade.hook, impl_->black.hook})
    if (const pl_var_data* data = find_param(*hook, name)) return data->f;
  return std::nullopt;
}

std::optional<OutputTune> Grade::output() const {
  return impl_->tune;
}

const std::optional<GradeCurve>& Grade::curve() const {
  if (!impl_->curve && impl_->params.sdr_tm <= 0.5)
    impl_->curve = grade_curve(impl_->params, impl_->looks(), impl_->tune);
  return impl_->curve;
}

const GradeParams& Grade::params() const {
  return impl_->params;
}

bool Grade::look_active() const {
  const std::array<const CubeLut*, kLookSlots> luts = impl_->looks();
  return LookChain{.luts = luts, .mixes = impl_->params.look_mixes}.active();
}

bool Grade::look_table_active() const {
  return impl_->hooks[1] != impl_->look.hook;
}

std::uint64_t Grade::look_table_builds() const {
  return impl_->table ? impl_->table->builds() : 0;
}

std::span<const pl_hook* const> Grade::hooks() const {
  // The table failed while rendering: the exact hook takes its place for the next frames. The table object
  // stays (the renderer keeps its hook's address).
  if (impl_->table && impl_->hooks[1] == impl_->table->hook() && impl_->table->failed())
    impl_->hooks[1] = impl_->look.hook;
  return std::span<const pl_hook* const>(impl_->hooks.data(), impl_->hooks.size());
}

}  // namespace kirari::render
