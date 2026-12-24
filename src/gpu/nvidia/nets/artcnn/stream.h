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
// Whether the blocks of a card keep columns from a strip to the next with 32 channels, by the major number of
// its compute capability: on an RTX 30 or 40. An RTX 20 would take 6 % longer (T4, 1080p). An RTX 50 was
// never measured: less time than without them, at the three sizes of docs/cuda-kernels.md, would lift this.
__host__ __device__ constexpr bool keeps_columns(int major) {
  return major > 7 && major < 12;
}

// --- Stages ---

// What a block does at a stage, in a word (plan.h): whether it gives the rows of the image; whether it only
// brings the image in, as the first ones of a piece of strip do; by unit, whether no layer computes a pixel
// at a border of the image or outside; whether the block has just made the same rows of the strip on the
// left; whether it will make those of the strip on the right. Then the row of the stage, kRowsAbove more, and
// half of the column where its strip begins, one more.
inline constexpr std::uint32_t kGives = 1U, kDry = 2U, kNoBorder = 4U, kFollows = 16U, kLeaves = 32U;
// After the last one: a word that no stage has. A warp that looks ahead finds no column to ask for in it.
inline constexpr std::uint32_t kOver = ~(kFollows | kLeaves);
inline constexpr int kRowAt = 6, kColumnAt = 19, kField = (1 << 13) - 1, kRowsAbove = 8;
// The height or the width of the largest image that these words can describe.
inline constexpr int kLargest = kRows * (kField - kRowsAbove);

// C channels, in kShared bytes of shared memory. kGrouped: whether a block can make several strips side by
// side, and keep the last columns of one for the next (seam.cuh). The cards that keep none have a kernel
// without it: this one took 3 % longer when it had none to keep (L4, 1080p).
template <int C, int kBytes = kFull, bool kGrouped = C == 32 && kBytes == kFull>
struct Shape {
  static_assert((C == 16 || C == 32) && (kBytes == kFull || kBytes == kTuring));
  static_assert(!kGrouped || (C == 32 && kBytes == kFull));
  static constexpr int kChannels = C, kShared = kBytes;
  static constexpr bool kRoomy = kBytes == kFull;
  // With 16 channels, a warp takes half of the 32 pairs of columns of a unit, and all the channels. With 32,
  // it takes the sixteen pairs of a unit; the weights of the wide layers then leave no register for what
  // comes after the sums: their warps leave these where the next activation will be, and others finish the
  // work in place.
  static constexpr bool kFollowed = C == 32;
  // Whether the last of these activations comes from the warps that read it, for others not to wait for it:
  // an RTX 20 waits much more than it computes. Elsewhere it comes from the warps of the image.
  static constexpr bool kFinished = kFollowed && !kRoomy;
  // Whether a warp pauses between two looks at a count, which leaves the scheduler and the shared memory to
  // those that have something to do. Measured on a T4: 4 % less time with 16 channels, 2 % more with 32. The
  // wide layers never do: the others wait for them (3 % less time again).
  static constexpr bool kPauses = C == 16 && !kRoomy;
  // Whether the rows of a stage take turns in the same instructions, each where the one before it was. The
  // warps of an RTX 20 wait for theirs: the code of all the tasks is larger than the caches near them.
  // Measured on a T4: 2 % less time with 16 channels, 1 % more with 32.
  static constexpr bool kBrief = C == 16 && !kRoomy;
  static constexpr bool kKeeps = kGrouped;
  static constexpr int kChunks = C / 16, kGroups = 2 / kChunks;
  static constexpr int kUnit = 32 * kGroups, kSpan = 2 * kUnit;  // columns of a unit, of a strip
  // The columns of a strip whose neighbours were all computed: five less on each side.
  static constexpr int kReach = 5, kUseful = kSpan - 2 * kReach;
  static constexpr int kTaps = 6;  // columns that a pair sees in the last layer

  // --- Activations in shared memory ---
  // Two buffers for an activation, one for each unit of a strip, so that one is filled while the other is
  // read. There is less room on an RTX 20: a single one after the first activation with 16 channels, at both
  // ends of the network with 32.
  __host__ __device__ static constexpr int buffers(int activation) {
    return kRoomy || (kFollowed ? activation != 0 && activation != kWide : activation == 0) ? 2 : 1;
  }
  __host__ __device__ static constexpr int buffer(int activation, int side) {
    if (kRoomy) return 2 * activation + side;
    if (kFollowed) return activation == 0 ? 0 : 2 * activation - 1 + (activation == kWide ? 0 : side);
    return activation == 0 ? side : 1 + activation;
  }
  // The rows of a unit are in a buffer at the points of a transform (kPoints), each in runs: one for each
  // column of a pair and each eight channels, where the pairs of columns have sixteen bytes each. The eight
  // that an ldmatrix reads are on distinct banks, and all that a lane reads or writes in a unit is at fixed
  // distances from what it has in the first run.
  //
  // After the pairs of the unit, a run has a second place for the last one of a left unit, which the right
  // one still reads when the next stage writes the left one again. A right unit has no use for its own: there
  // is what the left units find on their left, zeros or the columns that a block kept. Runs have one place
  // more where all the buffers but the first ones are single, and where the last activation has two pairs to
  // find on its left.
  static constexpr int kUnitPairs = kUnit / 2, kEights = C / 8;
  static constexpr int kZeros = kKeeps || !(kFollowed || kRoomy) ? 1 : 0;
  static constexpr int kRun = 16 * (kUnitPairs + 1 + kZeros), kPlane = 2 * kEights * kRun;
  static constexpr int kSlot = kPoints * kPlane;
  // The place of a point among the four. Those of a warp of a followed layer are one after the other, in the
  // order that it takes them.
  __host__ __device__ static constexpr int plane(int point) {
    return (kFollowed && point < 2 ? 1 - point : point) * kPlane;
  }
  // The last activation has its two rows as they are, and a pair sees two others on its left. With 16
  // channels, they have buffers of their own. With 32, they are where the second points of the two warps
  // were; on an RTX 20, the second place of the last pair but one is in a buffer of another activation.
  static constexpr int kLastRun = kFollowed ? kRun : 16 * (kUnitPairs + 2 + kZeros),
                       kLastPlane = kFollowed ? 2 * kPlane : 2 * kEights * kLastRun,
                       kLastFirst = kFollowed ? kPlane : 0;
  static constexpr int kLastSlot = kFollowed ? kSlot : kRows * kLastPlane;
  __host__ __device__ static constexpr int slot(int activation, int side) {
    const int i = buffer(activation, side), wide = buffer(kWide, 0);
    return i < wide ? i * kSlot : wide * kSlot + (i - wide) * kLastSlot;
  }
  // How many pairs of a unit the one on its right needs.
  __host__ __device__ static constexpr int needed(int activation) { return activation == kWide ? 2 : 1; }
  // How far the second place of a pair is from its own, `back` pairs before the end of a left unit.
  __host__ __device__ static constexpr int away(int activation, int back) {
    if (!kFollowed || kKeeps) return 16 * needed(activation);
    return back == 1 ? 16 : slot(kWide - 1, 1) - slot(kWide, 0) + 16 * back;
  }
  // Where a strip finds the pair that is `back` pairs before its first one. Zeros are the same for all.
  __host__ __device__ static constexpr int before(int activation, int back) {
    if (kKeeps) return slot(activation, 1) + 16 * (kUnitPairs + needed(activation) - back);
    if (kFollowed) return slot(1, 1) + 16 * kUnitPairs;
    if (kRoomy) return slot(activation, 1) + 16 * kUnitPairs;
    return slot(activation, 0) + 16 * (kUnitPairs + needed(activation));
  }

  // --- The rest of it ---
  static constexpr int kPartAt = slot(kWide, 1) + kLastSlot;  // sums of the last layer, for two stages
  static constexpr int kPart = 1024;                          // of a unit
  static constexpr int kColumns = kSpan + 4;                  // of the rings
  static constexpr int kBefore = kKeeps ? 6 : 0;              // more of them on the left of a strip
  // Stages that the rings hold, and rows. Those of the stage t take the places of rows that the ends of the
  // network still read until the stage t - kBack.
  static constexpr int kTurns = kRoomy ? 12 : 11, kRing = kTurns * kRows,
                       kBack = kTurns - (kRows + 8) / kRows;
  // From the stage that comes in to the one that goes out: about the time that a row takes through the
  // network.
  static constexpr int kLag = kFollowed ? 4 : 5;
  static_assert(kLag < kBack);
  // Red and blue, unless there is no room: the image is then read a second time, when its rows go out.
  static constexpr bool kColours = !kFollowed || kRoomy;
  static constexpr int kColourAt = kPartAt + 4 * kPart, kColour = (kBefore + kColumns) * 4;
  // The luma: the last rows of the ring are above the first ones too, and some columns on the left of all,
  // for what a pixel reads around it to be at fixed distances. A second time a column further if there is
  // room, for the pairs that begin on an odd one to be words.
  static constexpr int kAbove = 10, kLeft = 6, kLight = (kColumns + kLeft) * 2;
  static constexpr bool kTwice = kRoomy;
  static constexpr int kLightAt = kColourAt + (kColours ? kRing * kColour : 0),
                       kOdd = (kAbove + kRing) * kLight + 2;
  static_assert(kLight % 4 == 0);
  static constexpr int kCountAt = (kLightAt + (kTwice ? 2 : 1) * kOdd + 15) / 16 * 16, kCounts = 32;
  // How many stages the block has, then the words of these (Plan).
  static constexpr int kStagesAt = kCountAt + kCounts * 4, kTableAt = kStagesAt + 4;
  static constexpr int kWords = (kShared - kStagesAt) / 4;
  static_assert(kStagesAt % 16 == 0 && kWords > 100);
  // What a block keeps of a stage in the memory of the card: by activation, then by warp, the pairs of
  // columns that the next strip needs.
  static constexpr int kKeptPair = 128;
  __host__ __device__ static constexpr int kept(int activation, int half) {
    return (2 * activation + half * needed(activation)) * kKeptPair;
  }
  static constexpr int kKept = kept(kWide, 2);

  // Stages before the first one that gives rows: a row needs the luma from seven rows above it on; the first
  // one of the image, only the two rows above.
  static constexpr int kWarm = (2 * 7 + kRows - 1) / kRows, kTop = (2 + 7 + kRows - 1) / kRows;

  // What a stage of a strip costs next to the others: more at the sides of the image (measured on an L4 and
  // on a T4). The last strip costs as much when its right unit is outside the image: its left one alone would
  // wait for a single buffer, twice as long.
  static constexpr int kInside = 32, kAside = kRoomy ? (C == 16 ? 42 : 37) : (C == 16 ? 38 : 46);

  // --- Weights, in words of a lane ---
  // Wide: the points of the rows, those of the columns, inputs, tiles; then the biases, a word for each tile.
  static constexpr int kWideWords = kPoints * 4 * kChunks * 4 + 2 * kChunks,
                       kWideFours = (kWideWords + 3) / 4;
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
  // Plan: the words of the blocks, `most` for each; the columns that they keep, of `keep` stages each.
  const std::uint32_t* words = nullptr;
  char* kept = nullptr;
  int most = 0, keep = 0;
  long plane = 0;  // bytes of a plane of the input
  float luma[3] = {};
  float red = 0.F, blue = 0.F;                     // of green: what the two others say of it
  float low = 0.F, high = 1.F;                     // of the enlarged luma
  std::uint32_t zero = 0;                          // always: what the compiler cannot know, see Turn
  const char *second = nullptr, *third = nullptr;  // planes of the input
};

}  // namespace kirari::gpu::cuda::artcnn
