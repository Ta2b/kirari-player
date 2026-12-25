// ArtCNN with its weights in the registers (artcnn_held.comp): what the tasks of a group share, its memory,
// its steps and the weights.
#ifndef KIRARI_ARTCNN_HELD_GROUP_GLSL
#define KIRARI_ARTCNN_HELD_GROUP_GLSL

#include "artcnn_frame.glsl"

#ifndef KIRARI_ARTCNN_CHANNELS
#error "KIRARI_ARTCNN_CHANNELS, the channels of the network (16 or 32), is given at compile time"
#endif
const uint C = KIRARI_ARTCNN_CHANNELS;

#define TWO(i) [[unroll]] for (uint i = 0u; i < 2u; ++i)
#define EACH(i, n) [[unroll]] for (uint i = 0u; i < n; ++i)

// --- Words of two halves ---

// A choice between two values that are already there: the compiler of the card makes a branch of an
// expression with a ?, and it only has selections of whole words.
uint pick(bool which, uint a, uint b) {
  return mix(b, a, which);
}
int pick(bool which, int a, int b) {
  return mix(b, a, which);
}
f16vec2 halves(uint v) {
  return unpackFloat2x16(v);
}
uint word(f16vec2 v) {
  return packFloat2x16(v);
}
f16vec2 both(float v) {
  return f16vec2(v);
}

uint lane;  // among the 32 of the subgroup

uint swapped(uint v, const uint with) {
  return subgroupShuffleXor(v, with);
}

// --- Strips ---

const uint kSteps = C == 16u ? 12u : 15u;  // of a stage: as many as the shared memory allows
const uint kStepPairs = 64u / C;           // of columns, in a step
const uint kPairs = kStepPairs * kSteps;   // in a strip

const int kSpan = int(2u * kPairs), kUseful = kSpan - 10, kPast = 6, kFirst = -1;
const int kOuter = 8, kInner = 8;
const int kHead = 0, kFoot = 0;
#include "artcnn_strips.glsl"

// --- Shared memory ---

// The activations of the first four layers, where the next one multiplies: by slot, one for each of the last
// three steps; by quarter, a pair of columns for 16 channels, a half of the channels of a pair for 32; by
// column; by point of the rows; by eight channels. The last layer reads its own at the step after only: two
// slots.
const uint kSlot = 64u;
shared uvec4 acts[11u * kSlot];
uint act_at(uint layer, uint quarter, uint column, uint point, uint eight) {
  return (12u * layer + quarter) * 16u + 8u * column + ((2u * point + eight) ^ ((quarter & 1u) << 2u));
}
uint next_slot(uint slot) {
  return pick(slot == 2u * kSlot, 0u, slot + kSlot);
}

// Their last two rows, for all the pairs of the strip: of the first layer, then of the wide ones, where a
// lane has two words, or one with 32 channels.
shared uvec4 first_rows[32u * kSteps];
#if KIRARI_ARTCNN_CHANNELS == 16
#define Kept uvec2
#else
#define Kept uint
#endif
shared Kept wide_rows[12u * C * kSteps];

// The luma less a half, by pairs of columns, from the third column before those of the first layer on: six
// rows, then the first four again.
const uint kLumaRun = kPairs + 4u;
shared uint lumas[10u * kLumaRun + 32u];  // the last ones for the lanes that have nothing to put
const uint kBlack = 0xB800B800u;  // −0.5 twice

// What red and blue have more than the luma: four rows, from a pair before those that leave.
const uint kTintRun = kPairs + 2u;
shared uvec2 tints[4u * kTintRun + 32u];  // the same

// The enlarged luma, two phases a word. The skip, by row (two of one parity, three of the other), by column
// of a pair, by phase of the rows, then by pairs; what the last layer has already made of the next two rows;
// what leaves, for the last two steps, or three with 16 channels.
const uint kSkipRun = kPairs / 2u + 2u;
const uint kWaitsAt = 20u * kSkipRun;
const uint kDoneAt = kWaitsAt + 4u * kPairs, kDoneSlot = 4u * kStepPairs;
#if KIRARI_ARTCNN_CHANNELS == 16
shared uvec2 phases[kDoneAt + 3u * kDoneSlot];

// The sums of the last layer, for the last four of its turns: by row of taps and point, then by lane.
const uint kPointsTurn = 6u * 32u;
shared uint points[4u * kPointsTurn];
#else
shared uvec2 phases[kDoneAt + 2u * kDoneSlot];
#endif

// --- Steps ---

// Steps between what comes in and the others: when the wide layers multiply, the last one, and when the image
// leaves.
#if KIRARI_ARTCNN_CHANNELS == 16
const uint kWideLag[3] = uint[3](4u, 7u, 10u);
const uint kLastLag = 13u, kSumsLag = 14u, kOutLag = 16u;
#else
const uint kWideLag[3] = uint[3](4u, 6u, 8u);
const uint kLastLag = 10u, kOutLag = 12u;
#endif

void idle(uint steps) {
  [[dont_unroll]] for (; steps > 0u; --steps) barrier();
}

// The steps of a stage, a bit each, where a layer makes the first or the last column of the frame: its pairs
// are `behind` columns on the left of those of the first layer.
uint steps_with(int strip, const int behind) {
  uint steps = 0u;
  TWO(i) {
    const int pair = ((i == 0u ? 0 : frame.width - 1) - left_of(strip) + behind) >> 1;
    if (pair >= 0 && pair < int(kPairs)) steps |= 1u << uint(pair) / kStepPairs;
  }
  return steps;
}

// --- Weights ---

// In the order of the backend (nets/artcnn/pack_held.cpp): those of a lane of each wide layer, of the last
// one, of the first one and the skip; then what the borders of the frame change in these two, and in the last
// one.
layout(std430, binding = 2) readonly buffer Weights { uvec4 v[]; } weights;
const uint kWideLanes = C == 16u ? 16u : 64u, kWideQuads = 34u;
const uint kLastQuads = 24u;
const uint kEndLanes = C / 4u, kEndQuads = 33u;
const uint kLastAt = 3u * kWideLanes * kWideQuads;
const uint kEndsAt = kLastAt + C * kLastQuads;
const uint kEndBorders = kEndsAt + kEndLanes * kEndQuads;
const uint kLastSides = kEndBorders + 8u * kEndLanes * 8u;
const uint kLastRows = kLastSides + 2u * C * 8u;
const uint kLastCorners = kLastRows + 2u * C * 12u;

// Of the lane, for all of the dispatch.
f16vec2 taps[4u * kWideQuads];
void load_taps(uint at, const uint quads) {
  EACH(i, quads) {
    const uvec4 q = weights.v[at + i];
    EACH(j, 4u) taps[4u * i + j] = halves(q[j]);
  }
}

#endif  // KIRARI_ARTCNN_HELD_GROUP_GLSL
