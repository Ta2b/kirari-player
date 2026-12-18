// Drawing the Dear ImGui interface through libplacebo (pl_dispatch_vertex), last, on top of the composed
// frame. The ImGui context and the interface belong to ui.cpp: this layer only does the "renderer backend",
// textures included (ImGuiBackendFlags_RendererHasTextures, 1.92).
//
// ImGui's colours are 8-bit sRGB with straight alpha; in an HDR target, their white is white_nits. Blending
// happens in the target's encoding, as ImGui does everywhere.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

#include <libplacebo/dispatch.h>
#include <libplacebo/renderer.h>

#include "core/types.h"

struct ImDrawData;
struct ImGuiIO;
struct ImGuiPlatformIO;
struct ImTextureData;

namespace kirari::app::play {

// Dirty rectangles of the kept interface: at most kMaxDirtyRects bands, those that touch merged.
inline constexpr std::size_t kMaxDirtyRects = 8;
void add_dirty_rect(std::vector<pl_rect2d>& rects, pl_rect2d added);

class ImGuiLayer {
 public:
  ImGuiLayer(pl_gpu gpu, pl_log log);
  ImGuiLayer(const ImGuiLayer&) = delete;
  ImGuiLayer& operator=(const ImGuiLayer&) = delete;
  ~ImGuiLayer();

  // Announces the backend to ImGui (name, RendererHasTextures, VtxOffset); ui.cpp calls it once.
  static void configure(ImGuiIO& io);

  // Honours data's texture requests, then draws its lists on target.planes[0], with the clip rectangles.
  // FeatureUnavailable: target that cannot be blended, missing texture or vertex format, or DisplayPos and
  // scale other than (0, 0) and 1 (the interface works in output pixels); VendorCallFailed: texture or pass
  // refused.
  //
  // Non-zero serial (UiFrame::serial): the interface with this number is kept in a texture. As long as
  // neither it nor the target (size, colours) changes, it blends in a single pass, over the rectangle it
  // covers, instead of one pass per ImGui command. The "over" blend being associative, the result is that of
  // direct drawing (16-bit texture per component). 0: direct drawing.
  std::expected<void, Refusal> draw(const ImDrawData& data, const pl_frame& target, float white_nits,
                                    std::uint64_t serial = 0);
  // Returns the kept texture (hidden interface): up to 66 MB of video memory in 4K.
  void drop_cache();

  // Destroys the textures this layer created for ImGui's textures and marks them destroyed: before destroying
  // the layer if the ImGui context outlives it.
  void release_textures(ImGuiPlatformIO& platform);

 private:
  std::expected<void, Refusal> update_texture(ImTextureData& texture);
  // ImTextureID of a texture of this layer: its rank in textures_ plus one (0: none).
  pl_tex texture_of(std::uint64_t id) const;
  std::uint64_t adopt(pl_tex tex);
  void destroy(ImTextureData& texture);

  // Draws data's lists into `into` (the target, or the kept texture, of the same size); bounds receives the
  // disjoint clip rectangles, in texture coordinates.
  std::expected<void, Refusal> draw_lists(const ImDrawData& data, const pl_frame& target, pl_tex into,
                                          float white_nits, std::vector<pl_rect2d>* bounds);
  std::expected<void, Refusal> blend_cache(pl_tex target_tex);
  bool cache_matches(std::uint64_t serial, const pl_frame& target, float white_nits) const;

  pl_gpu gpu_;
  pl_dispatch dispatch_ = nullptr;
  std::vector<pl_tex> textures_;  // created by this layer, destroyed with it; nullptr: free slot
  // The kept interface, in premultiplied alpha, in the target's encoding.
  pl_tex cache_ = nullptr;
  std::uint64_t cache_serial_ = 0;  // 0: nothing kept
  bool cache_flipped_ = false;
  float cache_white_ = 0.0F;
  pl_color_space cache_color_{};
  pl_color_repr cache_repr_{};
  std::vector<pl_rect2d> cache_bounds_;  // the covered bands, one per disjoint rectangle
};

}  // namespace kirari::app::play
