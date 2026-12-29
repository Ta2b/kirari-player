// What the two ends of ArtCNN on held weights share (artcnn_held_head.comp, artcnn_held_tail.comp;
// nets/artcnn/held.h): the frame, by address since NVIDIA's compiler tests each access through a binding against its
// size, and the borders where the folds of two layers count too much (artcnn_border.glsl).
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint CHANNELS = 16;  // of the network, 16 or 32

layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer Halves { float16_t v; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Pairs { f16vec2 v; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer PairsOut { f16vec2 v; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Fours { uvec4 v; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Twos { uvec2 v; };
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer FoursOut { uvec4 v; };
layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer TwosOut { uvec2 v; };

#define KIRARI_ARTCNN_FRAME                            \
  int height, width;                                   \
  int cut; /* rows of a piece, or columns of one */    \
  float luma_r, luma_g, luma_b;                        \
  float red, blue; /* the green from the two others */ \
  float low, high;

const uint kBorders = 8u;  // rows then columns, the first one, the last one, and the corners
struct Border {
  int row, column;  // 1 the first one, 2 the last one, 0 none
};
Border border(uint i) { return Border(int(i + 1u) / 3, int(i + 1u) % 3); }
