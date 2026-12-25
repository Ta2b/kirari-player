// ArtCNN in one dispatch (artcnn.comp): the size of a group, its shared memory, and what a lane makes.
#ifndef KIRARI_ARTCNN_GROUP_GLSL
#define KIRARI_ARTCNN_GROUP_GLSL

#ifndef KIRARI_ARTCNN_CHANNELS
#error "KIRARI_ARTCNN_CHANNELS, the channels of the network (16 or 32), is given at compile time"
#endif

// --- Sizes ---

layout(local_size_x_id = 1) in;  // kStrip · kParts lanes
// Columns of a strip, those that it loses included. Half of it is a multiple of the subgroup.
layout(constant_id = 0) const uint kStrip = 128u;

const uint kChannels = KIRARI_ARTCNN_CHANNELS;
const uint kParts = kChannels / 16u;  // the sixteen channels that a lane makes, among those of the network
const uint kEights = kChannels / 8u;  // uvec4 of the channels of a pixel
const uint kWords = kChannels / 2u;   // uint of the channels of a pixel
const uint kPairs = kStrip / 2u;      // of columns
const int kLost = 5;                  // columns on each side of a strip

layout(push_constant) uniform Frame {
  int height;
  int width;
  int rows;                     // of a piece
  float luma_r, luma_g, luma_b;
  float red;                    // green = luma + red · (R' − luma) + blue · (B' − luma)
  float blue;
  float low;                    // bounds of the enlarged luma
  float high;
} frame;

// --- Shared memory ---

// The activations of a layer, at the points that the next one multiplies: by plane, a point each; by eight
// channels; the even columns of the strip, then the odd ones, after two pairs of columns, always 0, that the
// first lanes read on their left. The last layer reads six points. The wide ones read four, and pass their
// sums from lane to lane in the two other planes.
const uint kRun = kPairs + 2u;
const uint kSumsPlane = 4u;
shared uvec4 acts[6u * kEights * 2u * kRun];
uint act_at(uint plane, uint eight, uint odd, uint slot) {
  return ((plane * kEights + eight) * 2u + odd) * kRun + slot;
}

// The luma − 0.5, by pairs of columns: three pairs before the first of the strip, two after the last. A ring
// of eight rows.
const uint kLumaRun = kPairs + 5u;
shared uint lumas[8u * kLumaRun];

// On the way out: the colours, for the neighbours; with two parts, the sums of the row that the other makes.
shared uvec4 passed[(kParts == 2u ? 6u : 2u) * kPairs];

// --- Lanes ---

uint pair;  // of columns, in the strip
uint side;  // its first column, 0, or the other one, 1
uint part;  // which sixteen channels
uint role;  // side + 2 · part
int left;   // the column of the frame that the first layer makes for the first column of the strip

void place_lane() {
  pair = (gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID) % kPairs;
  // The mask changes nothing. It bounds the place of the weights for the driver, which then leaves the
  // constant part of the addresses to the instructions.
  role = (gl_SubgroupID * gl_SubgroupSize / kPairs) & (2u * kParts - 1u);
  side = role & 1u;
  part = role >> 1u;
  left = int(gl_WorkGroupID.x * (kStrip - uint(2 * kLost))) - 1;
}

#endif  // KIRARI_ARTCNN_GROUP_GLSL
