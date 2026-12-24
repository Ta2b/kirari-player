// The way of ArtCNN's kernel (nets/artcnn/stream.cuh) through an image, and what it keeps in shared memory.
// C++20: read by nvcc and by the host's code that packs the weights.
#pragma once

#include <cstdint>
#include <vector_types.h>

namespace kirari::gpu::cuda::artcnn {

inline constexpr int kWarps = 12, kThreads = 32 * kWarps;
inline constexpr int kWide = 3;                               // layers of C inputs and C outputs
inline constexpr int kPairs = 16;                             // of columns: the rows of an mma
inline constexpr int kRows = 2;                               // that a stage gives
inline constexpr int kPoints = kRows + 2, kSums = kRows + 4;  // of the rows: wide layers, last layer
// The shared memory that a block can have: the RTX 20 gives less.
inline constexpr int kFull = 101376, kTuring = 65536;

// C channels, in kShared bytes of shared memory.
template <int C, int kBytes = kFull>
struct Shape {
  static_assert((C == 16 || C == 32) && (kBytes == kFull || kBytes == kTuring));
  static constexpr int kChannels = C, kShared = kBytes;
  // With 32 channels, a warp takes the sixteen pairs of a unit and half of the channels; with 16, half of the
  // 32 pairs and all the channels. The same places in shared memory.
  static constexpr int kChunks = C / 16, kGroups = 2 / kChunks;
  static constexpr int kUnit = 32 * kGroups, kSpan = 2 * kUnit;  // columns of a unit, of a strip
  // The columns of a strip whose neighbours were all computed: five less on each side.
  static constexpr int kReach = 5, kUseful = kSpan - 2 * kReach;
  static constexpr int kTaps = 6;  // columns that a pair sees in the last layer

  // --- Shared memory, in bytes ---
  static constexpr int kLine = 128, kPlane = kPairs * kLine;  // a pair of columns, a row of a unit
  static constexpr int kSlot = kPoints * kPlane, kThin = kRows * kPlane;  // of a unit
  // Two buffers for an activation, one for each unit of a strip, so that one is filled while the other is
  // read. In the memory of an RTX 20, the last ones only have one, which costs a few percent (simulated).
  static constexpr int kDouble = kBytes == kFull ? kWide + 1
                                 : C == 32       ? 0
                                                 : 1;  // the activations that have two
  static constexpr int kSlots = kWide + (kDouble < kWide ? kDouble : kWide);
  static constexpr int kThinAt = kSlots * kSlot;  // the rows of the last activation
  static constexpr int kEdgeAt =
      kThinAt + (kDouble > kWide ? 2 : 1) * kThin;  // the last pairs of the left units
  static constexpr int kEdge = kPoints * kLine;
  static constexpr int kThinEdgeAt = kEdgeAt + kWide * 2 * kEdge, kThinEdge = 2 * kRows * kLine;
  // With 32 channels, the weights leave no register for the last two rows of the activations between two wide
  // layers: a unit of a warp has them here.
  static constexpr bool kKeeps = C == 32;
  static constexpr int kKeptAt = kThinEdgeAt + 2 * kThinEdge, kKept = 2 * kPlane / 2;
  static constexpr int kPartAt = kKeptAt + (kKeeps ? (kWide - 1) * 4 * kKept : 0);  // sums of the last layer
  static constexpr int kPart = 1024;                                                // of a unit
  static constexpr int kColumns = kSpan + 4;                                        // of the rings
  // Stages that the rings hold, and rows. Those of the stage t take the places of rows that the ends of the
  // network still read until the stage t - kBack.
  static constexpr int kTurns = kBytes == kFull ? 15 : 11, kRing = kTurns * kRows,
                       kBack = kTurns - (kRows + 8) / kRows;
  static constexpr int kLag =
      kBack - 2 < 5 ? kBack - 2 : 5;  // from the stage that comes in to the one that goes out
  static constexpr int kColourAt = kPartAt + 4 * kPart, kColour = kColumns * 4;
  static constexpr int kLightAt = kColourAt + kRing * kColour, kLight = kColumns * 2;
  static constexpr int kZeroAt = (kLightAt + kRing * kLight + 127) / 128 * 128;  // a line
  static constexpr int kCountAt = kZeroAt + 128, kCounts = 32;
  static constexpr int kStagesAt = kCountAt + kCounts * 4, kTableAt = kStagesAt + 4;
  static constexpr int kStages = (kShared - kTableAt) / 4;
  static_assert(kStages > 100);

  // Stages before the first one that gives rows: a row needs the luma from seven rows above it on; the first
  // one of the image, only the two rows above.
  static constexpr int kWarm = (2 * 7 + kRows - 1) / kRows, kTop = (2 + 7 + kRows - 1) / kRows;

  // What a stage of a strip costs next to the others: more at the sides of the image (measured on an L4).
  static constexpr unsigned kInside = 16, kAside = C == 16 ? 24 : 18;

  // --- Weights, in words of a lane ---
  // Wide: the points of the rows, those of the columns but the last one, inputs, tiles; then two biases.
  static constexpr int kWideWords = kPoints * 4 * kChunks * 4 + 2, kWideFours = (kWideWords + 3) / 4;
  // Ends: the first layer, the last one, what this one takes from the luma.
  static constexpr int kFirst = 16, kLast = kSums * kTaps * 2, kLuma = 2 * kGroups;
  static constexpr int kEndWords = kFirst + kLast + kLuma, kEndFours = (kEndWords + 3) / 4;
  // Each of the eight borders: four tiles of the first layer, the sums of the last one, its luma.
  static constexpr int kBorders = 8, kBorderSums = 4, kBorderLight = kBorderSums + 2 * kSums,
                       kBorderFours = kBorderLight / 4 + 1;
  // One after the other, by four words, each for both halves.
  static constexpr int kEndsAt = 2 * kWide * kWideFours, kBordersAt = kEndsAt + 2 * kEndFours,
                       kFours = kBordersAt + 2 * kBorders * kBorderFours;
};

struct Params {
  const char* in = nullptr;        // three planes of halves
  char* out = nullptr;             // three planes, twice as high and as wide
  const uint4* weights = nullptr;  // pack
  int height = 0, width = 0;
  int strips = 0, down = 0;  // strips; stages that give rows in each
  long plane = 0;            // bytes of a plane of the input
  float luma[3] = {};
  float red = 0.F, blue = 0.F;  // of green: what the two others say of it
  float low = 0.F, high = 1.F;  // of the enlarged luma
  std::uint32_t zero = 0;       // always: what the compiler cannot know, see Wide::multiply
};

}  // namespace kirari::gpu::cuda::artcnn
