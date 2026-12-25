// The grade's pass and its table (grade_pass.h): the text of the two shaders for the parts in use, their
// values, and the two ways in, a hook of the renderer or a source image. Method: docs/anime-hdr.md; the LUT
// stack: docs/luts.md.
#include "render/grade_pass.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "render/display_model.h"
#include "render/gamut_widening.h"
#include "render/grade_axis.h"
#include "render/shaders.h"
#include "render/source_light.h"

namespace kirari::render {
namespace {

// --- Descriptors and values ---

pl_shader_desc sampled(const char* name, pl_tex tex, pl_tex_sample_mode mode) {
  pl_shader_desc d{};
  d.desc.name = name;
  d.desc.type = PL_DESC_SAMPLED_TEX;
  d.binding.object = tex;
  d.binding.address_mode = PL_TEX_ADDRESS_CLAMP;
  d.binding.sample_mode = mode;
  return d;
}

pl_shader_desc storage(const char* name, pl_tex tex) {
  pl_shader_desc d{};
  d.desc.name = name;
  d.desc.type = PL_DESC_STORAGE_IMG;
  d.desc.access = PL_DESC_ACCESS_WRITEONLY;
  d.binding.object = tex;
  return d;
}

// A uniform read from `data`, floats of the shape `var` declares.
pl_shader_var uniform(pl_var var, const void* data) {
  return pl_shader_var{.var = var, .data = data, .dynamic = false};
}

using Nodes = std::array<float, kGradeTableSize>;

template <std::size_t N>
pl_shader_var array_uniform(const char* name, const std::array<float, N>& values) {
  pl_var var = pl_var_float(name);
  var.dim_a = static_cast<int>(N);
  return uniform(var, values.data());
}

// --- Text of the stack ---

// The distinct LUTs of the slots, and the one each slot reads: the default stack has 11 slots and 4 LUTs.
struct Stack {
  std::vector<const CubeLut*> distinct;
  std::array<std::size_t, kLookSlots> lut{};
};

Stack stack_of(const std::array<const CubeLut*, kLookSlots>& luts) {
  Stack out;
  for (std::size_t i = 0; i < kLookSlots; ++i) {
    if (luts.at(i) == nullptr) continue;
    const auto same = std::ranges::find_if(
        out.distinct, [&](const CubeLut* seen) { return seen == luts.at(i) || *seen == *luts.at(i); });
    out.lut.at(i) = static_cast<std::size_t>(same - out.distinct.begin());
    if (same == out.distinct.end()) out.distinct.push_back(luts.at(i));
  }
  return out;
}

// Where a color falls in a LUT: itself, or brought to its domain (DOMAIN_MIN/MAX, LUT_3D_INPUT_RANGE), like
// sample_lut.
std::string lut_input(const CubeLut& lut) {
  constexpr std::array<float, 3> kUnitMin{0.0F, 0.0F, 0.0F};
  constexpr std::array<float, 3> kUnitMax{1.0F, 1.0F, 1.0F};
  if (lut.domain_min == kUnitMin && lut.domain_max == kUnitMax) return "c";
  const std::array<float, 3>& lo = lut.domain_min;
  const std::array<float, 3>& hi = lut.domain_max;
  return std::format("(c - vec3({:.9e}, {:.9e}, {:.9e})) / vec3({:.9e}, {:.9e}, {:.9e})", lo[0], lo[1], lo[2],
                     hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
}

// The occupied slots in order, each LUT blended at its strength, from kg_mix[first].
std::string stack_glsl(const std::array<const CubeLut*, kLookSlots>& luts, const Stack& stack) {
  std::string out = "vec3 kg_stack(vec3 c, int first) {\n";
  for (std::size_t i = 0; i < kLookSlots; ++i) {
    if (luts.at(i) == nullptr) continue;
    out += std::format(
        "    if (kg_mix[first + {0}] > 0.0) c = mix(c, kg_lut(KG_LUT{1}, {2}, {3}.0), kg_mix[first + "
        "{0}]);\n",
        i, stack.lut.at(i), lut_input(*luts.at(i)), luts.at(i)->size - 1);
  }
  return out + "    return c;\n}\n";
}

// --- Values ---

// What the pass reads, computed once per change of settings.
struct Values {
  std::array<int, 2> size{};
  float scale = 1.0F;
  float lift = 1.0F;
  float deep = 0.0F;
  float shadow_knee = 1.0F;
  float punch = 0.0F;
  float pivot = 1.0F;
  float chroma = 1.0F;
  float peak = 1000.0F;
  std::array<float, 2> black{};  // thresholds of the true black, on the output
  float dark = 0.0F;             // light under which a pixel may be below them
  std::array<float, 2> top{};    // the display's peak: PQ code, nits
  std::array<float, 4> emit{};   // strength, heat map, surface white and peak (displayed nits)
  float ratio = 1.0F;            // displayed nits per nit of the signal
  std::array<float, 2> tm{};     // SDR: surface white, highlight margin
  float sdr_gamma = 2.2F;
  float sdr_white = 203.0F;
};

// What the table holds: it is filled again when this changes.
struct Content {
  std::array<float, 2 * kLookSlots> mixes{};  // the strengths of the stack, then those of the reference look
  float toe = 0.0F;                           // the source's lifted white; 0: no look
  float reference = 0.0F;                     // 0: no compression
  float curve = 0.0F;
  float gain = 1.0F;
  float gamut = 0.0F;
  std::array<float, 2> ends{};  // nits of the signal: the source's white and the display's peak
  GrayCurve grays;              // the curve of grays; top 0: none, nor the light and hue of colors
  GradeAxis axis;
  bool look() const { return toe > 0.0F; }
  bool display() const { return reference > 0.0F; }
  bool vivid() const { return grays.top > 0.0; }
  // The sliders of the LUTs moved from 0, where colors follow the curve of grays.
  bool moved() const {
    return vivid() &&
           !std::ranges::equal(std::span(mixes).first(kLookSlots), std::span(mixes).last(kLookSlots));
  }
  // The stack is read node by node: without the curve of grays, or for what its sliders add.
  bool stacked() const { return look() && (!vivid() || moved()); }
  bool any() const { return look() || display(); }
  friend bool operator==(const Content&, const Content&) = default;
};

// The parts of the pass in use: each set is another shader.
struct Parts {
  bool tabled = false;
  bool clean = false;
  bool black = false;
  bool sdr = false;
  bool emit = false;
  friend bool operator==(const Parts&, const Parts&) = default;
};

// The pixels of a tile and of each of its threads.
struct Tile {
  int wide = 16;
  int high = 16;
  int across = 1;
  int down = 1;
  int threads_x() const { return wide / across; }
  int threads_y() const { return high / down; }
};
// With neighbours to read, a wide tile shares its margin between more pixels, and four pixels per thread keep
// it within 512 threads. A pixel alone shares nothing: the smallest tiles leave the fewest threads idle at
// the edges.
constexpr Tile kTile{.wide = 64, .high = 32, .across = 1, .down = 4};
constexpr Tile kAloneTile{.wide = 16, .high = 16, .across = 1, .down = 1};

// The shared memory of a tile: the luminances of its pixels and their margin, the maxima of its blocks
// (grade-pass.glsl).
std::size_t shared_bytes(const Tile& tile, const Parts& parts) {
  const int margin = 2 * (parts.black ? 8 : 6);
  const int luma = (tile.wide + margin) * (tile.high + margin);
  const int blocks = (tile.wide / 8 + 2) * (tile.high / 8 + 2);
  return sizeof(float) * static_cast<std::size_t>((parts.clean ? luma : 0) + (parts.black ? blocks : 0));
}

// The brightest light the anime pass gives an SDR source, a quarter more for what scaling adds to an edge.
double brightest(const GradeParams& p) {
  // More saturation at the same luminance has no bound but the shoulder.
  if (p.an_chroma > 1.0) return p.peak;
  const double white = source_white(p) * p.an_lift;
  const double pivot = 0.4 * source_white(p);
  // The punch lifts the most luminous color, or the darkest pure one (BT.709 blue) when it is negative.
  constexpr double kBlueLuma = 0.0593;
  const double gain = std::max({1.0, std::pow(white / pivot, 0.55 * p.an_punch),
                                std::pow(kBlueLuma * white / pivot, 0.40 * p.an_punch)});
  return std::min(p.peak, 1.25 * white * gain);
}

}  // namespace

// --- State ---

struct GradePass::Impl {
  pl_gpu gpu = nullptr;
  pl_fmt table_fmt = nullptr;
  Tile tile;

  std::vector<pl_tex> luts;
  std::vector<std::string> lut_names;
  std::array<const CubeLut*, kLookSlots> slots{};
  std::string stack;

  pl_tex table = nullptr;
  std::optional<Content> filled;  // what the table holds
  std::uint64_t fills = 0;
  std::atomic<bool> failed{false};  // the last pass; written by the render thread

  GradeParams params;
  std::optional<OutputTune> tune;
  Values values;
  Content content;
  Parts parts;
  std::string pass_text;  // the shader of `parts`, without kg_source()

  std::string encoded;  // the hook's shader
  std::string direct;   // that of a source image; empty: the pair of spaces needs the renderer
  pl_color_space direct_source{};
  pl_color_space direct_target{};
  bool direct_known = false;

  pl_hook hook{};

  Impl() = default;
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;
  ~Impl() {
    for (pl_tex& lut : luts) pl_tex_destroy(gpu, &lut);
    pl_tex_destroy(gpu, &table);
  }

  void set_values();
  void set_texts();
  void add_axis(std::vector<pl_shader_var>& vars) const;
  bool fill(pl_dispatch dispatch);
  bool ready(pl_dispatch dispatch);
  bool run(pl_dispatch dispatch, const std::string& text, pl_tex in, pl_tex out, int width, int height,
           float scale);
  pl_hook_res hooked(const pl_hook_params& p);
};

// --- Settings ---

void GradePass::Impl::set_values() {
  const GradeParams& p = params;
  const double white = source_white(p);
  const bool sdr = p.sdr_tm > 0.5;
  const LookChain chain{.luts = slots, .mixes = p.look_mixes};
  // An SDR output takes neither the stack nor the compression.
  const bool look = !sdr && chain.active();
  const bool display = !sdr && tune.has_value();
  const double k = display ? tune->reference / kContentReferenceNits : 1.0;

  content = {};
  if (look) {
    const std::array<double, kLookSlots>& rest = rest_mixes(p);
    const auto strength = [&](double mix, std::size_t i) {
      return slots.at(i) == nullptr ? 0.0F : static_cast<float>(std::clamp(mix, 0.0, 1.0));
    };
    for (std::size_t i = 0; i < kLookSlots; ++i) {
      content.mixes.at(i) = strength(p.look_mixes.at(i), i);
      content.mixes.at(kLookSlots + i) = strength(rest.at(i), i);
    }
    // The softened toe goes with the stack: its thresholds follow the source's lifted white.
    content.toe = static_cast<float>(white * kAnimeLift);
  }
  if (display) {
    content.reference = static_cast<float>(tune->reference);
    content.curve = static_cast<float>(tune->curve_peak);
    content.gain = static_cast<float>(tune->curve_gain);
    content.gamut = static_cast<float>(p.an_gamut);
    if (look && tune->grays.top > 0.0) {
      content.grays = tune->grays;
      content.ends = {static_cast<float>(tune->grays.top / k), static_cast<float>(tune->panel_peak / k)};
    }
  }
  content.axis = grade_axis(brightest(p));

  parts = {.tabled = look || display,
           .clean = look && p.look_clean > 0.5,
           .black = p.black_hi > p.black_lo,
           .sdr = sdr,
           .emit = display && (p.emit_strength > 0.0 || p.emit_view > 0.5)};

  values.lift = static_cast<float>(p.an_lift);
  values.deep = static_cast<float>(black_depth(p));
  values.shadow_knee = static_cast<float>(p.shadow_knee);
  values.punch = static_cast<float>(p.an_punch);
  values.pivot = static_cast<float>(0.4 * white);
  values.chroma = static_cast<float>(p.an_chroma);
  values.peak = static_cast<float>(p.peak);
  values.sdr_gamma = static_cast<float>(p.sdr_gamma);
  values.sdr_white = static_cast<float>(p.sdr_white);
  values.tm = {static_cast<float>(p.tm_white), static_cast<float>(p.tm_top)};
  // The thresholds of the true black are nits of the look's output; the pass compares what the compression
  // makes of them.
  const auto shown = [&](double nits) {
    return static_cast<float>(
        display ? compress_neutral(nits, tune->reference, tune->curve_peak) * tune->curve_gain / k : nits);
  };
  values.black = {shown(p.black_lo), shown(p.black_hi)};
  // A tenth more: the look's gray is a luminance, the threshold compares the brightest channel.
  values.dark = static_cast<float>(
      1.1 * (look && parts.black ? look_light(chain, look_toe(white * kAnimeLift), p.black_hi) : p.black_hi));
  values.top = {1.0F, 10000.0F};
  if (display) {
    const double peak = tune->panel_peak / k;
    values.top = {static_cast<float>(pq::from_nits(peak)), static_cast<float>(peak)};
    values.emit = {static_cast<float>(p.emit_strength), p.emit_view > 0.5 ? 1.0F : 0.0F,
                   static_cast<float>(tune->white), static_cast<float>(tune->panel_peak)};
  }
  values.ratio = static_cast<float>(k);
}

void GradePass::Impl::set_texts() {
  tile = parts.clean || parts.black ? kTile : kAloneTile;
  pass_text = std::format(
      "#define KG_WIDE {}\n#define KG_HIGH {}\n#define KG_EACH ivec2({}, {})\n#define KG_EACH_COUNT {}\n"
      "#define KG_NODES {}\n#define KG_TABLED {:d}\n#define KG_AXIS {:d}\n#define KG_CLEAN {:d}\n"
      "#define KG_BLACK {:d}\n#define KG_SDR {:d}\n#define KG_EMIT {:d}\n{}",
      tile.wide, tile.high, tile.across, tile.down, tile.across * tile.down, kGradeTableSize, parts.tabled,
      parts.tabled, parts.clean, parts.black, parts.sdr, parts.emit, shaders::grade_common);
  encoded = pass_text + encoded_light_glsl(parts.sdr) + std::string(shaders::grade_pass);
  direct_known = false;
}

void GradePass::set(const GradeParams& params, const std::optional<OutputTune>& tune) {
  const Parts before = impl_->parts;
  impl_->params = params;
  impl_->tune = tune;
  impl_->set_values();
  if (!(impl_->parts == before) || impl_->encoded.empty()) impl_->set_texts();
  // libplacebo drops a hook that failed for the renderer's life, by its signature: new settings give the pass
  // another try under another one (a table refused for lack of memory, a faulty LUT removed).
  if (impl_->failed.exchange(false)) ++impl_->hook.signature;
}

std::expected<void, Refusal> GradePass::set_looks(const std::array<const CubeLut*, kLookSlots>& luts) {
  const Stack stack = stack_of(luts);
  std::vector<pl_tex> made;
  const auto drop = [this](std::vector<pl_tex>& textures) {
    for (pl_tex& tex : textures) pl_tex_destroy(impl_->gpu, &tex);
  };
  const pl_fmt fmt = pl_find_named_fmt(impl_->gpu, "rgba32f");
  for (const CubeLut* lut : stack.distinct) {
    std::vector<float> rgba(lut->rgb.size() / 3 * 4, 1.0F);
    for (std::size_t i = 0; i < lut->rgb.size() / 3; ++i) std::copy_n(&lut->rgb[3 * i], 3, &rgba[4 * i]);
    pl_tex_params tp{};
    tp.w = lut->size;
    tp.h = lut->size;
    tp.d = lut->size;
    tp.format = fmt;
    tp.sampleable = true;
    tp.initial_data = rgba.data();
    tp.debug_tag = PL_DEBUG_TAG;
    pl_tex tex = fmt != nullptr ? pl_tex_create(impl_->gpu, &tp) : nullptr;
    if (tex == nullptr) {
      drop(made);
      return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "look: LUT texture"});
    }
    made.push_back(tex);
  }
  drop(impl_->luts);
  impl_->luts = std::move(made);
  impl_->lut_names.clear();
  for (std::size_t i = 0; i < impl_->luts.size(); ++i) impl_->lut_names.push_back(std::format("KG_LUT{}", i));
  impl_->slots = luts;
  impl_->stack = stack_glsl(luts, stack);
  impl_->filled.reset();
  return {};
}

// --- Table ---

void GradePass::Impl::add_axis(std::vector<pl_shader_var>& vars) const {
  vars.push_back(uniform(pl_var_float("kg_axis_shift"), &content.axis.shift));
  vars.push_back(uniform(pl_var_vec3("kg_axis_low"), content.axis.poly.data()));
  vars.push_back(uniform(pl_var_vec2("kg_axis_high"), &content.axis.poly[3]));
}

bool GradePass::Impl::fill(pl_dispatch dispatch) {
  Nodes nits{};
  Nodes codes{};
  Nodes grays{};
  const auto curve_rest = static_cast<float>(content.grays.rest_peak);
  for (std::size_t i = 0; i < nits.size(); ++i) {
    const double at = axis_nits(content.axis, static_cast<double>(i));
    nits.at(i) = static_cast<float>(at);
    codes.at(i) = static_cast<float>(pq::from_nits(at));
    if (content.vivid() && tune)
      grays.at(i) =
          static_cast<float>(shown_gray(params, slots, *tune, at) * kContentReferenceNits / tune->reference);
  }
  std::vector<pl_shader_desc> descs;
  if (content.stacked()) {
    for (std::size_t t = 0; t < luts.size(); ++t)
      descs.push_back(sampled(lut_names[t].c_str(), luts[t], PL_TEX_SAMPLE_NEAREST));
  }
  descs.push_back(storage("KG_TABLE", table));
  std::vector<pl_shader_var> vars{array_uniform("kg_axis_nits", nits)};
  if (content.stacked()) {
    vars.push_back(array_uniform("kg_axis_code", codes));
    vars.push_back(array_uniform("kg_mix", content.mixes));
  }
  if (content.look()) vars.push_back(uniform(pl_var_float("kg_toe"), &content.toe));
  if (content.display()) {
    vars.push_back(uniform(pl_var_float("kg_reference"), &content.reference));
    vars.push_back(uniform(pl_var_float("kg_curve"), &content.curve));
    vars.push_back(uniform(pl_var_float("kg_gain"), &content.gain));
    vars.push_back(uniform(pl_var_float("kg_gamut"), &content.gamut));
  }
  if (content.vivid()) {
    vars.push_back(uniform(pl_var_vec2("kg_ends"), content.ends.data()));
    vars.push_back(array_uniform("kg_axis_gray", grays));
    vars.push_back(array_uniform("kg_widening", p3_widening()));
    vars.push_back(uniform(pl_var_float("kg_curve_rest"), &curve_rest));
    add_axis(vars);
  }
  std::string text(shaders::grade_table);
  constexpr std::string_view kMark = "//@KG_STACK@";
  text.replace(text.find(kMark), kMark.size(), content.stacked() ? stack : std::string());
  text = std::format(
      "#define KG_NODES {}\n#define KG_LOOK {:d}\n#define KG_DISPLAY {:d}\n#define KG_VIVID {:d}\n"
      "#define KG_MOVED {:d}\n#define KG_SLOTS {}\n#define KG_AXIS {:d}\n{}{}",
      kGradeTableSize, content.stacked(), content.display(), content.vivid(), content.moved(), kLookSlots,
      content.vivid(), shaders::grade_common, text);
  pl_custom_shader custom{};
  custom.header = text.c_str();
  custom.body = "kg_build();";
  custom.description = "Kirari HDR - table of the look and the display";
  custom.input = PL_SHADER_SIG_NONE;
  custom.output = PL_SHADER_SIG_NONE;
  custom.descriptors = descs.data();
  custom.num_descriptors = static_cast<int>(descs.size());
  custom.variables = vars.data();
  custom.num_variables = static_cast<int>(vars.size());
  custom.compute = true;
  // Tiles of 8 x 8 x 8 nodes, 4 per thread, and the nodes around them in shared memory (grade-table.glsl).
  custom.compute_group_size[0] = 8;
  custom.compute_group_size[1] = 16;
  custom.compute_shmem = std::size_t{10} * 10 * 10 * 4 * sizeof(float);
  pl_shader sh = pl_dispatch_begin(dispatch);
  if (!pl_shader_custom(sh, &custom)) {
    pl_dispatch_abort(dispatch, &sh);
    return false;
  }
  constexpr int kGroups = (kGradeTableSize + 7) / 8;
  pl_dispatch_compute_params run{};
  run.shader = &sh;
  run.dispatch_size[0] = kGroups;
  run.dispatch_size[1] = kGroups;
  run.dispatch_size[2] = kGroups;
  return pl_dispatch_compute(dispatch, &run);
}

// The table holds what the pass is about to read: made at the first need (33 MB), filled when its content
// changes.
bool GradePass::Impl::ready(pl_dispatch dispatch) {
  if (!parts.tabled || filled == content) return true;
  if (table == nullptr) {
    pl_tex_params tp{};
    tp.w = kGradeTableSize;
    tp.h = kGradeTableSize;
    tp.d = kGradeTableSize;
    tp.format = table_fmt;
    tp.sampleable = true;
    tp.storable = true;
    tp.debug_tag = PL_DEBUG_TAG;
    table = pl_tex_create(gpu, &tp);
    if (table == nullptr) return false;
  }
  if (!fill(dispatch)) return false;
  filled = content;
  ++fills;
  return true;
}

// --- The pass ---

bool GradePass::Impl::run(pl_dispatch dispatch, const std::string& text, pl_tex in, pl_tex out, int width,
                          int height, float scale) {
  if (!ready(dispatch)) return false;
  Values& v = values;
  v.size = {width, height};
  v.scale = scale;
  std::vector<pl_shader_desc> descs{sampled("KG_IMAGE", in, PL_TEX_SAMPLE_NEAREST), storage("KG_OUT", out)};
  std::vector<pl_shader_var> vars{
      uniform(pl_var_ivec2("kg_size"), v.size.data()),
      uniform(pl_var_float("kg_scale"), &v.scale),
      uniform(pl_var_float("kg_lift"), &v.lift),
      uniform(pl_var_float("kg_deep"), &v.deep),
      uniform(pl_var_float("kg_shadow_knee"), &v.shadow_knee),
      uniform(pl_var_float("kg_punch"), &v.punch),
      uniform(pl_var_float("kg_pivot"), &v.pivot),
      uniform(pl_var_float("kg_chroma"), &v.chroma),
      uniform(pl_var_float("kg_peak"), &v.peak),
  };
  if (parts.tabled) {
    descs.push_back(sampled("KG_TABLE", table, PL_TEX_SAMPLE_LINEAR));
    add_axis(vars);
    vars.push_back(uniform(pl_var_vec2("kg_top"), v.top.data()));
  }
  if (parts.black) {
    vars.push_back(uniform(pl_var_vec2("kg_black"), v.black.data()));
    if (parts.tabled) vars.push_back(uniform(pl_var_float("kg_dark"), &v.dark));
  }
  if (parts.sdr) {
    vars.push_back(uniform(pl_var_float("kg_sdr_gamma"), &v.sdr_gamma));
    vars.push_back(uniform(pl_var_float("kg_sdr_white"), &v.sdr_white));
    vars.push_back(uniform(pl_var_vec2("kg_tm"), v.tm.data()));
  }
  if (parts.emit) {
    vars.push_back(uniform(pl_var_vec4("kg_emit"), v.emit.data()));
    vars.push_back(uniform(pl_var_float("kg_ratio"), &v.ratio));
  }
  pl_custom_shader custom{};
  custom.header = text.c_str();
  custom.body = "kg_grade();";
  custom.description = "Kirari HDR - grade";
  custom.input = PL_SHADER_SIG_NONE;
  custom.output = PL_SHADER_SIG_NONE;
  custom.descriptors = descs.data();
  custom.num_descriptors = static_cast<int>(descs.size());
  custom.variables = vars.data();
  custom.num_variables = static_cast<int>(vars.size());
  custom.compute = true;
  custom.compute_group_size[0] = tile.threads_x();
  custom.compute_group_size[1] = tile.threads_y();
  custom.compute_shmem = shared_bytes(tile, parts);
  pl_shader sh = pl_dispatch_begin(dispatch);
  if (!pl_shader_custom(sh, &custom)) {
    pl_dispatch_abort(dispatch, &sh);
    return false;
  }
  pl_dispatch_compute_params go{};
  go.shader = &sh;
  go.dispatch_size[0] = (width + tile.wide - 1) / tile.wide;
  go.dispatch_size[1] = (height + tile.high - 1) / tile.high;
  go.dispatch_size[2] = 1;
  return pl_dispatch_compute(dispatch, &go);
}

pl_hook_res GradePass::Impl::hooked(const pl_hook_params& p) {
  const int width = static_cast<int>(std::lround(pl_rect_w(p.rect)));
  const int height = static_cast<int>(std::lround(pl_rect_h(p.rect)));
  pl_color_repr repr = p.repr;
  const float scale = pl_color_repr_normalize(&repr);
  pl_tex out = p.get_tex(p.priv, width, height);
  pl_hook_res res{};
  const bool ok =
      out != nullptr && out->params.storable && run(p.dispatch, encoded, p.tex, out, width, height, scale);
  failed = !ok;
  if (!ok) {
    res.failed = true;
    return res;
  }
  res.output = PL_HOOK_SIG_TEX;
  res.tex = out;
  res.repr = p.repr;
  res.color = p.color;
  res.components = 4;
  res.rect = {0.0F, 0.0F, static_cast<float>(width), static_cast<float>(height)};
  return res;
}

const pl_hook* GradePass::hook() const {
  return &impl_->hook;
}

bool GradePass::takes(const pl_color_space& source, const pl_color_space& target) {
  Impl& s = *impl_;
  if (s.parts.emit) return false;  // the detector is a hook of the renderer
  if (!s.direct_known || !pl_color_space_equal(&source, &s.direct_source) ||
      !pl_color_space_equal(&target, &s.direct_target)) {
    const std::optional<std::string> light = source_light_glsl(source, target);
    s.direct = light ? s.pass_text + *light + std::string(shaders::grade_pass) : std::string();
    s.direct_source = source;
    s.direct_target = target;
    s.direct_known = true;
  }
  return !s.direct.empty();
}

bool GradePass::draw(pl_dispatch dispatch, pl_tex in, pl_tex out) {
  Impl& s = *impl_;
  if (s.direct.empty()) return false;
  const bool ok = s.run(dispatch, s.direct, in, out, out->params.w, out->params.h, 1.0F);
  s.failed = !ok;
  return ok;
}

// --- Creation and state ---

std::expected<std::unique_ptr<GradePass>, Refusal> GradePass::create(pl_gpu gpu, pl_hook_stage stage) {
  const auto refuse = [](std::string why) {
    return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "grade: " + std::move(why)});
  };
  auto impl = std::make_unique<Impl>();
  impl->gpu = gpu;
  if (!gpu->glsl.compute) return refuse("no compute shaders");
  const auto fits = [&](const Tile& tile) {
    const auto wide = static_cast<std::uint32_t>(tile.threads_x());
    const auto high = static_cast<std::uint32_t>(tile.threads_y());
    return gpu->glsl.max_group_threads >= wide * high && gpu->glsl.max_group_size[0] >= wide &&
           gpu->glsl.max_group_size[1] >= high &&
           gpu->glsl.max_shmem_size >= shared_bytes(tile, {.clean = true, .black = true});
  };
  if (!fits(kTile) || !fits(kAloneTile)) return refuse("compute tiles too small");
  constexpr auto kCaps = PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_LINEAR | PL_FMT_CAP_STORABLE;
  for (const char* name : {"rgba16", "rgba32f", "rgba16f"}) {
    const pl_fmt fmt = pl_find_named_fmt(gpu, name);
    if (fmt == nullptr || (fmt->caps & kCaps) != kCaps) continue;
    impl->table_fmt = fmt;
    break;
  }
  if (impl->table_fmt == nullptr) return refuse("no filterable and storable format for the table");
  impl->hook.stages = stage;
  impl->hook.input = PL_HOOK_SIG_TEX;
  impl->hook.priv = impl.get();
  impl->hook.hook = [](void* priv, const pl_hook_params* params) {
    return static_cast<Impl*>(priv)->hooked(*params);
  };
  impl->hook.signature = 0x4b49524152494844ULL;  // "KIRARIHD"
  return std::unique_ptr<GradePass>(new GradePass(std::move(impl)));
}

std::uint64_t GradePass::fills() const {
  return impl_->fills;
}

bool GradePass::failed() const {
  return impl_->failed.load();
}

GradePass::GradePass(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GradePass::~GradePass() = default;

}  // namespace kirari::render
