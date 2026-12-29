// The Dear ImGui interface drawn by libplacebo (interface in placebo_imgui.h): ImGui's textures, direct
// drawing or the interface kept in a texture.
#include "app/play/screen/placebo_imgui.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <imgui.h>
#include <libplacebo/shaders/colorspace.h>
#include <libplacebo/shaders/custom.h>
#include <libplacebo/shaders/sampling.h>

#include "app/play/screen/dirty_rects.h"
#include "app/play/ui/glass_shape.h"

// The graphics layer's refusals carry FeatureUnavailable ("driver" family), not the file or model codes
// (FormatUnsupported, InputMismatch) that visible_error tells the user as such.
namespace kirari::app::play {
namespace {

constexpr const char* kBackendName = "kirari_play_libplacebo";

Refusal render_failed(const char* call) {
  return Refusal{RefusalCode::VendorCallFailed, call};
}

bool has_caps(pl_fmt_caps have, pl_fmt_caps needed) {
  return (static_cast<unsigned>(have) & static_cast<unsigned>(needed)) == static_cast<unsigned>(needed);
}

// ImGui's clip rectangle, in target pixels; empty if it leaves the target.
pl_rect2d clip_rect(const ImDrawCmd& cmd, pl_tex target) {
  const auto to_pixel = [](float v, int limit) {
    return std::clamp(static_cast<int>(std::lround(v)), 0, limit);
  };
  return pl_rect2d{.x0 = to_pixel(cmd.ClipRect.x, target->params.w),
                   .y0 = to_pixel(cmd.ClipRect.y, target->params.h),
                   .x1 = to_pixel(cmd.ClipRect.z, target->params.w),
                   .y1 = to_pixel(cmd.ClipRect.w, target->params.h)};
}

// ImGui's colours as they show on this target.
pl_color_space interface_color(const pl_frame& target, float white_nits) {
  pl_color_space ui = pl_color_space_srgb;
  if (pl_color_space_is_hdr(&target.color)) ui.hdr.max_luma = white_nits;
  return ui;
}

}  // namespace

// --- ImGui's textures ---

ImGuiLayer::ImGuiLayer(pl_gpu gpu, pl_log log)
    : gpu_(gpu), dispatch_(pl_dispatch_create(log, gpu)), glass_(gpu) {}

ImGuiLayer::~ImGuiLayer() {
  for (pl_tex& tex : textures_) pl_tex_destroy(gpu_, &tex);
  pl_tex_destroy(gpu_, &cache_);
  pl_tex_destroy(gpu_, &under_);
  pl_dispatch_destroy(&dispatch_);
}

void ImGuiLayer::configure(ImGuiIO& io) {
  io.BackendRendererName = kBackendName;
  io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
}

pl_tex ImGuiLayer::texture_of(std::uint64_t id) const {
  if (id == ImTextureID_Invalid || id > textures_.size()) return nullptr;
  return textures_[static_cast<std::size_t>(id - 1)];
}

std::uint64_t ImGuiLayer::adopt(pl_tex tex) {
  auto free = std::ranges::find(textures_, nullptr);
  if (free == textures_.end()) free = textures_.insert(textures_.end(), nullptr);
  *free = tex;
  return static_cast<std::uint64_t>(free - textures_.begin()) + 1;
}

void ImGuiLayer::destroy(ImTextureData& texture) {
  const std::uint64_t id = texture.GetTexID();
  if (texture_of(id) != nullptr) {
    // libplacebo defers the real destruction until after the GPU work in progress.
    pl_tex_destroy(gpu_, &textures_[static_cast<std::size_t>(id - 1)]);
  }
  texture.SetTexID(ImTextureID_Invalid);
  texture.SetStatus(ImTextureStatus_Destroyed);
}

void ImGuiLayer::release_textures(ImGuiPlatformIO& platform) {
  for (ImTextureData* texture : platform.Textures) {
    if (texture_of(texture->GetTexID()) == nullptr) continue;
    destroy(*texture);
    // ImGui only asks again for its atlas's textures: a registered texture (the logo) keeps its pixels and is
    // recreated on the next screen.
    if (texture->Pixels != nullptr) texture->SetStatus(ImTextureStatus_WantCreate);
  }
}

std::expected<void, Refusal> ImGuiLayer::update_texture(ImTextureData& texture) {
  if (texture.Status == ImTextureStatus_WantDestroy) {
    destroy(texture);
    return {};
  }
  if (texture.Status != ImTextureStatus_WantCreate && texture.Status != ImTextureStatus_WantUpdates)
    return {};

  pl_tex tex = texture_of(texture.GetTexID());
  const bool create = texture.Status == ImTextureStatus_WantCreate || tex == nullptr;
  if (create) {
    if (tex != nullptr) destroy(texture);  // recreated (atlas enlarged)
    pl_tex_params params{};
    params.w = texture.Width;
    params.h = texture.Height;
    params.format = pl_find_named_fmt(gpu_, texture.Format == ImTextureFormat_Alpha8 ? "r8" : "rgba8");
    params.sampleable = true;
    params.host_writable = true;
    params.debug_tag = "kirari interface";
    if (params.format == nullptr)
      return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "rgba8 or r8"});
    tex = pl_tex_create(gpu_, &params);
    if (tex == nullptr) return std::unexpected(render_failed("pl_tex_create (interface texture)"));
    texture.SetTexID(adopt(tex));
  }
  // The whole texture at creation, otherwise each updated rectangle alone: libplacebo v7.387's Vulkan path
  // copies the rectangle's own extent from its own offset (vulkan/gpu_tex.c: imageExtent = pl_rect_w(rc)),
  // ptr pointing at its first texel with the atlas's pitch (gpu/utils.c reads the bare minimum from there).
  const auto upload = [&](int x, int y, int w, int h) -> std::expected<void, Refusal> {
    if (w <= 0 || h <= 0) return {};
    pl_tex_transfer_params transfer{};
    transfer.tex = tex;
    transfer.rc = {.x0 = x, .y0 = y, .z0 = 0, .x1 = x + w, .y1 = y + h, .z1 = 1};
    transfer.row_pitch = static_cast<std::size_t>(texture.GetPitch());
    transfer.ptr = texture.GetPixelsAt(x, y);
    if (!pl_tex_upload(gpu_, &transfer))
      return std::unexpected(render_failed("pl_tex_upload (interface texture)"));
    return {};
  };
  if (create) {
    if (auto sent = upload(0, 0, texture.Width, texture.Height); !sent) return sent;
  } else {
    for (const ImTextureRect& rect : texture.Updates) {
      if (auto sent = upload(rect.x, rect.y, rect.w, rect.h); !sent) return sent;
    }
  }
  texture.SetStatus(ImTextureStatus_OK);
  return {};
}

// --- Kept interface ---

std::expected<void, Refusal> ImGuiLayer::draw(const ImDrawData& data, const pl_frame& target,
                                              float white_nits, std::uint64_t serial, pl_tex picture) {
  pl_dispatch_reset_frame(dispatch_);
  if (data.Textures != nullptr) {
    for (ImTextureData* texture : *data.Textures) {
      if (auto ok = update_texture(*texture); !ok) return ok;
    }
  }
  const pl_tex target_tex = target.planes[0].texture;
  if (!has_caps(target_tex->params.format->caps, PL_FMT_CAP_BLENDABLE))
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "interface target cannot blend"});
  if (data.DisplayPos.x != 0.0F || data.DisplayPos.y != 0.0F || data.FramebufferScale.x != 1.0F ||
      data.FramebufferScale.y != 1.0F) {
    return std::unexpected(
        Refusal{RefusalCode::FeatureUnavailable, "interface: DisplayPos (0, 0) and scale 1 expected"});
  }
  const bool readable = GlassPass::readable(picture, target);
  // Panes of glass come between what is under them and what is on them: two textures, even for one frame.
  if (serial == 0 && !(readable && has_glass(&data)))
    return draw_lists(data, {}, target, target_tex, white_nits, nullptr);
  if (serial == 0 || !cache_matches(serial, target, white_nits, readable)) {
    auto kept = keep(data, target, white_nits, serial, readable);
    if (!kept) return std::unexpected(std::move(kept.error()));
    if (!*kept) return draw_lists(data, {}, target, target_tex, white_nits, nullptr);
  }
  if (plan_.under > 0) {
    if (auto done = blend_kept(under_, under_bounds_, target_tex); !done) return done;
  }
  if (!plan_.live.empty()) {
    const GlassPass::Behind behind{.picture = picture, .under = plan_.under > 0 ? under_ : nullptr};
    if (auto done = glass_.draw(dispatch_, plan_.live, behind, target, interface_color(target, white_nits));
        !done)
      return done;
  }
  return blend_kept(cache_, cache_bounds_, target_tex);
}

void ImGuiLayer::drop_cache() {
  pl_tex_destroy(gpu_, &cache_);
  pl_tex_destroy(gpu_, &under_);
  glass_.release();
  cache_serial_ = 0;
}

bool ImGuiLayer::make_kept(pl_tex& kept, pl_tex like) {
  if (kept == nullptr || kept->params.w != like->params.w || kept->params.h != like->params.h) {
    pl_tex_destroy(gpu_, &kept);
    constexpr auto kNeeded =
        static_cast<pl_fmt_caps>(PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_BLENDABLE |
                                 PL_FMT_CAP_LINEAR | PL_FMT_CAP_BLITTABLE);
    pl_tex_params params{};
    params.w = like->params.w;
    params.h = like->params.h;
    // A floating-point target (scRGB under Windows) carries values beyond 1: a texture kept in normalized
    // integers would clip them and dull the interface. Otherwise rgba16, more precise on [0, 1].
    const bool float_target = like->params.format->type == PL_FMT_FLOAT;
    const std::array<const char*, 2> names = float_target ? std::array<const char*, 2>{"rgba16f", "rgba32f"}
                                                          : std::array<const char*, 2>{"rgba16", "rgba16f"};
    for (const char* name : names) {
      const pl_fmt fmt = pl_find_named_fmt(gpu_, name);
      if (fmt != nullptr && has_caps(fmt->caps, kNeeded)) {
        params.format = fmt;
        break;
      }
    }
    params.sampleable = true;
    params.renderable = true;
    params.blit_dst = true;  // pl_tex_clear
    params.debug_tag = "kirari kept interface";
    if (params.format != nullptr) kept = pl_tex_create(gpu_, &params);
    if (kept == nullptr) return false;
  }
  pl_tex_clear(gpu_, kept, std::array<float, 4>{0.0F, 0.0F, 0.0F, 0.0F}.data());
  return true;
}

std::expected<bool, Refusal> ImGuiLayer::keep(const ImDrawData& data, const pl_frame& target,
                                              float white_nits, std::uint64_t serial, bool readable) {
  cache_serial_ = 0;
  const pl_tex target_tex = target.planes[0].texture;
  plan_ = plan_glass(data, readable);
  if (!make_kept(cache_, target_tex)) return false;
  under_bounds_.clear();
  if (plan_.under == 0) {
    pl_tex_destroy(gpu_, &under_);
  } else {
    if (!make_kept(under_, target_tex)) return false;
    if (auto drawn = draw_lists(data, {.to = plan_.under}, target, under_, white_nits, &under_bounds_);
        !drawn)
      return std::unexpected(std::move(drawn.error()));
  }
  std::vector<pl_rect2d> bounds;
  if (auto drawn =
          draw_lists(data, {.from = plan_.under, .plain = &plan_.plain}, target, cache_, white_nits, &bounds);
      !drawn)
    return std::unexpected(std::move(drawn.error()));
  cache_serial_ = serial;
  cache_flipped_ = target.planes[0].flipped;
  cache_white_ = white_nits;
  cache_color_ = target.color;
  cache_repr_ = target.repr;
  cache_bounds_ = std::move(bounds);
  readable_ = readable;
  return true;
}

bool ImGuiLayer::cache_matches(std::uint64_t serial, const pl_frame& target, float white_nits,
                               bool readable) const {
  const pl_tex t = target.planes[0].texture;
  return cache_ != nullptr && cache_serial_ == serial && readable_ == readable &&
         cache_->params.w == t->params.w && cache_->params.h == t->params.h &&
         cache_flipped_ == target.planes[0].flipped && cache_white_ == white_nits &&
         pl_color_space_equal(&cache_color_, &target.color) &&
         pl_color_repr_equal(&cache_repr_, &target.repr);
}

// A kept texture, already premultiplied by pl_alpha_overlay (colour × alpha, accumulated alpha), blends with
// "over": target × (1 − alpha) + colour. Only the rectangles covered by the interface are touched.
std::expected<void, Refusal> ImGuiLayer::blend_kept(pl_tex kept, const std::vector<pl_rect2d>& bounds,
                                                    pl_tex target_tex) {
  // One pass per band (title at the top, bar at the bottom): their union would cover the whole height and
  // read the whole kept texture at each presentation.
  for (const pl_rect2d& b : bounds) {
    if (b.x1 <= b.x0 || b.y1 <= b.y0) continue;
    pl_shader sh = pl_dispatch_begin(dispatch_);
    pl_sample_src src{};
    src.tex = kept;
    src.rect = {static_cast<float>(b.x0), static_cast<float>(b.y0), static_cast<float>(b.x1),
                static_cast<float>(b.y1)};
    if (!pl_shader_sample_direct(sh, &src)) {
      pl_dispatch_abort(dispatch_, &sh);
      return std::unexpected(render_failed("pl_shader_sample_direct (kept interface)"));
    }
    static constexpr pl_blend_params kPremultiplied{.src_rgb = PL_BLEND_ONE,
                                                    .dst_rgb = PL_BLEND_ONE_MINUS_SRC_ALPHA,
                                                    .src_alpha = PL_BLEND_ONE,
                                                    .dst_alpha = PL_BLEND_ONE_MINUS_SRC_ALPHA};
    pl_dispatch_params params{};
    params.shader = &sh;
    params.target = target_tex;
    params.rect = b;
    params.blend_params = &kPremultiplied;
    if (!pl_dispatch_finish(dispatch_, &params))
      return std::unexpected(render_failed("pl_dispatch_finish (kept interface)"));
  }
  return {};
}

// --- Command lists ---

std::expected<void, Refusal> ImGuiLayer::draw_lists(const ImDrawData& data, const Part& part,
                                                    const pl_frame& target, pl_tex into, float white_nits,
                                                    std::vector<pl_rect2d>* bounds) {
  std::size_t rank = 0;
  for (const ImDrawList* list : data.CmdLists) {
    for (const ImDrawCmd& cmd : list->CmdBuffer) {
      const std::size_t at = rank++;
      if (at < part.from || at >= part.to) continue;
      if (const GlassShape* pane = glass_of(cmd)) {
        // Without a list of the plain ones, all of them are.
        if (part.plain != nullptr && !std::ranges::binary_search(*part.plain, at)) continue;
        auto drawn = glass_.draw_plain(dispatch_, *pane, into, target, interface_color(target, white_nits));
        if (!drawn) return std::unexpected(std::move(drawn.error()));
        if (bounds != nullptr) add_dirty_rect(*bounds, *drawn);
        continue;
      }
      if (cmd.UserCallback != nullptr) {
        if (cmd.UserCallback != ImDrawCallback_ResetRenderState) cmd.UserCallback(list, &cmd);
        continue;
      }
      if (auto drawn = draw_command(*list, cmd, target, into, white_nits, bounds); !drawn) return drawn;
    }
  }
  return {};
}

std::expected<void, Refusal> ImGuiLayer::draw_command(const ImDrawList& list, const ImDrawCmd& cmd,
                                                      const pl_frame& target, pl_tex into, float white_nits,
                                                      std::vector<pl_rect2d>* bounds) {
  const pl_tex tex = texture_of(cmd.GetTexID());
  const pl_rect2d scissors = clip_rect(cmd, into);
  if (tex == nullptr || cmd.ElemCount == 0 || scissors.x1 <= scissors.x0 || scissors.y1 <= scissors.y0)
    return {};
  const pl_fmt float2 = pl_find_vertex_fmt(gpu_, PL_FMT_FLOAT, 2);
  const pl_fmt rgba8 = pl_find_named_fmt(gpu_, "rgba8");
  if (float2 == nullptr || rgba8 == nullptr || !has_caps(rgba8->caps, PL_FMT_CAP_VERTEX))
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "interface vertex formats"});
  const std::array<pl_vertex_attrib, 3> attribs{{
      {.name = "kirari_pos", .fmt = float2, .offset = offsetof(ImDrawVert, pos)},
      {.name = "kirari_uv", .fmt = float2, .offset = offsetof(ImDrawVert, uv)},
      {.name = "kirari_color", .fmt = rgba8, .offset = offsetof(ImDrawVert, col)},
  }};
  pl_color_repr repr = target.repr;
  repr.alpha = PL_ALPHA_INDEPENDENT;  // straight alpha: the pl_alpha_overlay blend wants it so
  const bool flipped = target.planes[0].flipped;
  const int height = into->params.h;

  pl_shader sh = pl_dispatch_begin(dispatch_);
  const pl_shader_desc desc{.desc = {.name = "kirari_ui_tex", .type = PL_DESC_SAMPLED_TEX},
                            .binding = {.object = tex, .sample_mode = PL_TEX_SAMPLE_LINEAR}};
  const bool alpha_only = tex->params.format->num_components == 1;
  pl_custom_shader custom{};
  custom.description = "interface ImGui";
  custom.body = alpha_only
                    ? "color = kirari_color * vec4(1.0, 1.0, 1.0, texture(kirari_ui_tex, kirari_uv).r);"
                    : "color = kirari_color * texture(kirari_ui_tex, kirari_uv);";
  custom.input = PL_SHADER_SIG_NONE;
  custom.output = PL_SHADER_SIG_COLOR;
  custom.descriptors = &desc;
  custom.num_descriptors = 1;
  if (!pl_shader_custom(sh, &custom)) {
    pl_dispatch_abort(dispatch_, &sh);
    return std::unexpected(render_failed("pl_shader_custom (interface)"));
  }
  pl_shader_color_map(sh, nullptr, interface_color(target, white_nits), target.color, nullptr, false);
  pl_shader_encode_color(sh, &repr);

  pl_dispatch_vertex_params params{};
  params.shader = &sh;
  params.target = into;
  params.scissors = scissors;
  params.blend_params = &pl_alpha_overlay;
  params.vertex_attribs = attribs.data();
  params.num_vertex_attribs = static_cast<int>(attribs.size());
  params.vertex_stride = sizeof(ImDrawVert);
  params.vertex_position_idx = 0;
  params.vertex_coords = PL_COORDS_ABSOLUTE;
  params.vertex_flipped = flipped;
  params.vertex_type = PL_PRIM_TRIANGLE_LIST;
  params.vertex_count = static_cast<int>(cmd.ElemCount);
  params.vertex_data = list.VtxBuffer.Data + cmd.VtxOffset;
  params.index_data = list.IdxBuffer.Data + cmd.IdxOffset;
  params.index_fmt = sizeof(ImDrawIdx) == 2 ? PL_INDEX_UINT16 : PL_INDEX_UINT32;
  if (!pl_dispatch_vertex(dispatch_, &params))
    return std::unexpected(render_failed("pl_dispatch_vertex (interface)"));
  if (bounds != nullptr) {
    // libplacebo flips the clip with the vertices (vertex_flipped): the same, in texture rows.
    const pl_rect2d in_tex{.x0 = scissors.x0,
                           .y0 = flipped ? height - scissors.y1 : scissors.y0,
                           .x1 = scissors.x1,
                           .y1 = flipped ? height - scissors.y0 : scissors.y1};
    add_dirty_rect(*bounds, in_tex);
  }
  return {};
}

}  // namespace kirari::app::play
