// The way of ArtCNN's blocks through an image (nets/artcnn/plan.h), on the processor: every pixel is given
// once, by a stage that comes after all those that it needs in its block.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/nets/artcnn/plan.h"
#include "gpu/nvidia/nets/artcnn/stream.h"

namespace kirari::test {
namespace {

using namespace gpu::cuda::artcnn;

struct Size {
  int height = 0, width = 0;
};
struct Stage {
  int row, x;
  std::uint32_t flags;
  bool has(std::uint32_t flag) const { return (flags & flag) != 0; }
};

// The stages of a block, after its words were found whole.
template <class S>
std::vector<Stage> stages(const Plan& plan, int block) {
  const std::uint32_t* const words = plan.words.data() + static_cast<std::ptrdiff_t>(block) * plan.most;
  const auto count = static_cast<int>(words[0]);
  REQUIRE(count > 0);
  REQUIRE(count + 3 <= plan.most);
  CHECK(words[count + 1] == kDry);
  CHECK(words[count + 2] == kOver);
  std::vector<Stage> to;
  for (int i = 1; i <= count; ++i) {
    REQUIRE(words[i] != kOver);
    to.push_back({.row = static_cast<int>(words[i] >> kRowAt & kField) - kRowsAbove,
                  .x = 2 * static_cast<int>(words[i] >> kColumnAt) - 1,
                  .flags = words[i] & ((1U << kRowAt) - 1)});
  }
  return to;
}

// Whether a warp finds columns to ask for or to leave in the words of a block, what follows its stages too.
bool keeps_columns(const Plan& plan, int block) {
  const std::uint32_t* const words = plan.words.data() + static_cast<std::ptrdiff_t>(block) * plan.most;
  return std::any_of(words + 1, words + plan.most,
                     [](std::uint32_t word) { return (word & (kFollows | kLeaves)) != 0; });
}

// Whether the stages before the first rows of a piece are those that it needs; how many stages it has.
template <class S>
std::size_t piece(const std::vector<Stage>& of, std::size_t first) {
  std::size_t gives = first, end = first + 1;
  while (end < of.size() && of[end].x == of[first].x && of[end].row == of[end - 1].row + 1) ++end;
  while (gives < end && !of[gives].has(kGives)) ++gives;
  REQUIRE(gives < end);
  const int from = of[gives].row;
  CHECK(from - of[first].row == (from == 0 ? S::kTop : S::kWarm));
  for (std::size_t i = first; i < end; ++i) {
    CHECK(of[i].has(kGives) == (i >= gives));
    // The first activation is the furthest ahead: its rows serve those kReach above them, and kReach more.
    const bool serves = kRows * of[i].row + S::kReach + 1 >= (from == 0 ? 0 : kRows * from - S::kReach);
    CHECK(of[i].has(kDry) == !serves);
  }
  return end - first;
}

// Whether a strip that follows another one finds its columns: left at the same row, and not replaced since.
void check_kept(const std::vector<Stage>& of, int keep, int span) {
  std::map<int, const Stage*> kept;  // by place
  for (const Stage& s : of) {
    const int place = (s.row + kRowsAbove) & (keep - 1);
    if (s.has(kFollows)) {
      const auto found = kept.find(place);
      REQUIRE(found != kept.end());
      CHECK(found->second->row == s.row);
      CHECK(found->second->x == s.x - span);
    }
    if (s.has(kLeaves)) kept[place] = &s;
  }
}

template <class S>
void check_plan(const Size& size, int sms, bool keeps) {
  INFO(std::format("{} channels, {} bytes, {}x{}, {} SMs, keeps {}", S::kChannels, S::kShared, size.width,
                   size.height, sms, keeps));
  const Plan p = plan<S>(size.height, size.width, sms, keeps);
  REQUIRE(p.words.size() == static_cast<std::size_t>(p.blocks) * static_cast<std::size_t>(p.most));
  REQUIRE(p.most <= S::kWords);
  const int down = (size.height + kRows - 1) / kRows;
  std::vector<int> given(static_cast<std::size_t>(down) * static_cast<std::size_t>(size.width));
  bool kept = false;
  for (int block = 0; block < p.blocks; ++block) {
    const std::vector<Stage> of = stages<S>(p, block);
    for (std::size_t i = 0; i < of.size();) i += piece<S>(of, i);
    check_kept(of, p.keep, S::kSpan);
    kept = kept || keeps_columns(p, block);
    for (const Stage& s : of) {
      for (int side = 0; side < 2; ++side)
        if (s.has(kNoBorder << side)) {
          CHECK(std::min(s.row * kRows, s.x + S::kUnit * side - S::kReach) >= 1);
          CHECK(s.row * kRows + S::kReach + kRows - 1 <= size.height - 2);
          CHECK(s.x + S::kUnit * (side + 1) - 1 <= size.width - 2);
        }
      if (!s.has(kGives)) continue;
      // As in ImageWorker::write.
      const int first = s.x > 0 && !s.has(kFollows) ? s.x + S::kReach : std::max(s.x - S::kReach, 0),
                end = std::min(s.x - S::kReach + S::kSpan, size.width);
      for (int x = first; x < end; ++x)
        ++given[static_cast<std::size_t>(s.row) * static_cast<std::size_t>(size.width) +
                static_cast<std::size_t>(x)];
    }
  }
  CHECK(std::ranges::all_of(given, [](int times) { return times == 1; }));
  // Without any, the kernel has no memory for them.
  CHECK((p.keep > 1) == kept);
  if (!keeps) CHECK(!kept);
}

}  // namespace

TEST_CASE("ArtCNN's blocks: each pixel once, after all that it needs", "[backend_cuda][artcnn]") {
  for (const Size& size : {Size{1, 1}, Size{1, kLargest}, Size{kLargest, 1}, Size{5, 59}, Size{4, 113},
                           Size{817, 1303}, Size{720, 1280}, Size{1080, 1920}, Size{1440, 2560}})
    for (const int sms : {1, 24, 58, 170}) {
      check_plan<Shape<16>>(size, sms, false);
      check_plan<Shape<32>>(size, sms, false);
      check_plan<Shape<32>>(size, sms, true);
      check_plan<Shape<16, kTuring>>(size, sms, false);
      check_plan<Shape<32, kTuring>>(size, sms, false);
    }
}

TEST_CASE("ArtCNN's blocks: the columns that they keep leave them less to do", "[backend_cuda][artcnn]") {
  for (const Size& size : {Size{720, 1280}, Size{1080, 1920}, Size{1440, 2560}})
    for (const int sms : {24, 58}) {
      const Plan alone = plan<Shape<32>>(size.height, size.width, sms, false),
                 kept = plan<Shape<32>>(size.height, size.width, sms, true);
      INFO(std::format("{}x{}, {} SMs", size.width, size.height, sms));
      CHECK(kept.keep > 1);
      CHECK(kept.most < alone.most);
    }
}

}  // namespace kirari::test
