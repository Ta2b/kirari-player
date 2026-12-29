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

#include "app/play/screen/glass_pass.h"
#include "app/play/screen/glass_plan.h"
#include "core/types.h"

struct ImDrawCmd;
struct ImDrawData;
struct ImDrawList;
struct ImGuiIO;
struct ImGuiPlatformIO;
struct ImTextureData;

namespace kirari::app::play {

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
  //
  // picture: the target's content again, in a texture that can be read, for the panes of glass
  // (glass_pass.h), drawn at each presentation between the kept textures; null: the panes are plain.
  std::expected<void, Refusal> draw(const ImDrawData& data, const pl_frame& target, float white_nits,
                                    std::uint64_t serial = 0, pl_tex picture = nullptr);
  // Returns the kept textures (hidden interface): up to 66 MB of video memory in 4K, as much again for what
  // lies under panes of glass.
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

  // Some of the commands, counted over all the lists, and the panes among them drawn plain.
  struct Part {
    std::size_t from = 0;
    std::size_t to = SIZE_MAX;
    const std::vector<std::size_t>* plain = nullptr;
  };
  // Draws a part of data's lists into `into` (the target, or a kept texture, of the same size); bounds
  // receives the disjoint clip rectangles, in texture coordinates.
  std::expected<void, Refusal> draw_lists(const ImDrawData& data, const Part& part, const pl_frame& target,
                                          pl_tex into, float white_nits, std::vector<pl_rect2d>* bounds);
  std::expected<void, Refusal> draw_command(const ImDrawList& list, const ImDrawCmd& cmd,
                                            const pl_frame& target, pl_tex into, float white_nits,
                                            std::vector<pl_rect2d>* bounds);
  // A texture that keeps a part of the interface, empty; false: refused.
  bool make_kept(pl_tex& kept, pl_tex like);
  // The kept textures, drawn again from data. False: no texture, the interface is drawn directly.
  std::expected<bool, Refusal> keep(const ImDrawData& data, const pl_frame& target, float white_nits,
                                    std::uint64_t serial, bool readable);
  std::expected<void, Refusal> blend_kept(pl_tex kept, const std::vector<pl_rect2d>& bounds,
                                          pl_tex target_tex);
  bool cache_matches(std::uint64_t serial, const pl_frame& target, float white_nits, bool readable) const;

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
  // The panes of glass of the kept interface, and what it draws under them.
  GlassPass glass_;
  GlassPlan plan_;
  bool readable_ = false;  // the plan was made for a picture that can be read
  pl_tex under_ = nullptr;
  std::vector<pl_rect2d> under_bounds_;
};

}  // namespace kirari::app::play
