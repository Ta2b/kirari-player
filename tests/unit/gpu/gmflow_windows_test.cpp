// The regions, the waves and the launches of nets/gmflow/windows.h and the stages of nets/gmflow/stages.h,
// without CUDA: a launch of the attention replayed on the host, warp after warp, in the order that its kernel
// follows (nets/gmflow/attention_order.h). Each token must meet every token of its window that was beside it
// before the shift, once and no other, whatever the number of SMs.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/nets/gmflow/attention_order.h"
#include "gpu/nvidia/nets/gmflow/stages.h"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {
namespace {

constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

struct Layer {
  std::string name;
  int height, width, splits, images;
};

// The two scales of GMFSS's flow, for some of the sizes that the player opens; 1080p also in images aligned
// to 64, whose windows have an odd number of rows.
const std::vector<Layer>& layers() {
  static const std::vector<Layer> all{
      {"720p, 1/4", 96, 160, 8, 4},         {"720p, 1/8", 48, 80, 2, 2},
      {"1440x1080, 1/4", 144, 184, 8, 4},   {"1440x1080, 1/8", 72, 92, 2, 2},
      {"1080p, 1/4", 144, 240, 8, 4},       {"1080p, 1/8", 72, 120, 2, 2},
      {"1080p by 64, 1/4", 136, 240, 8, 4}, {"1080p by 64, 1/8", 68, 120, 2, 2}};
  return all;
}

// What a token may look at, as GMFlow's mask says: the window of the shifted image, and in it the part that
// the shift did not bring from the other end.
std::vector<int> mask(const Layer& l, bool shifted) {
  const int h = l.height / l.splits, w = l.width / l.splits;
  const int down = shifted ? h / 2 : 0, right = shifted ? w / 2 : 0;
  std::vector<int> out(at(l.height * l.width));
  for (int y = 0; y < l.height; ++y)
    for (int x = 0; x < l.width; ++x) {
      const int window = y / h * l.splits + x / w;
      const int part = (y >= l.height - down ? 2 : 0) + (x >= l.width - right ? 1 : 0);
      out[at((y + down) % l.height * l.width + (x + right) % l.width)] = 4 * window + part;
    }
  return out;
}

// The tiles of values that a warp added up for its queries.
using Met = std::vector<int>;

// The attention of a wave, warp after warp: for each tile of queries, what it met.
class Replay {
 public:
  Replay(const Launch& launch, int tiles) : launch_(launch), left_(launch.blocks.size()), seen_(at(tiles)) {
    for (std::size_t sm = 0; sm < launch.blocks.size(); ++sm)
      for (int warp = 0; warp < kWarps; ++warp) run(sm, warp);
  }
  const std::string& failure() const { return failure_; }
  const std::vector<Met>& seen() const { return seen_; }

 private:
  void fail(const std::string& why) {
    if (failure_.empty()) failure_ = why;
  }
  void run(std::size_t sm, int warp) {
    const Block& block = launch_.blocks[sm];
    const auto jobs = [this](int i) { return launch_.jobs[at(i)]; };
    Course course(jobs, block.first, block.last);
    for (int job = block.first; job < block.last; ++job) {
      const Seat mine = seat(jobs(job), warp);
      Met met;
      int weighed = -1;  // the keys of the turn before
      for (int u = 0; u <= mine.all; ++u, course.advance()) {
        const int keys = course.keys(mine.stream), values = course.values(mine.stream);
        if (mine.query >= 0 && (keys >= 0) != (u < mine.steps)) fail("a turn without its keys");
        if (u >= 1 && u <= mine.steps) {
          if (values != weighed) fail("other weights than those of the values");
          met.push_back(values);
        }
        weighed = keys;
      }
      if (mine.query >= 0) finish(sm, warp, job, mine.query, std::move(met));
    }
    for (int stream = 0; stream < kStreams; ++stream)
      if (course.keys(stream) >= 0 || course.values(stream) >= 0) fail("a tile past the end");
  }
  void finish(std::size_t sm, int warp, int job, int query, Met met) {
    const Block& block = launch_.blocks[sm];
    if (block.gives != 0 && job == block.first) {
      left_[sm][at(warp)] = std::move(met);
      return;
    }
    if (job + 1 == block.last) {
      if (block.take + block.takes > static_cast<int>(sm))
        return fail("an SM waits for itself or a later one");
      for (int from = block.take; from < block.take + block.takes; ++from) {
        const Met other = std::exchange(left_[at(from)][at(warp)], {});
        met.insert(met.end(), other.begin(), other.end());
      }
    }
    if (!seen_[at(query)].empty()) fail("queries computed twice");
    seen_[at(query)] = std::move(met);
  }

  const Launch& launch_;
  std::vector<std::array<Met, kWarps>> left_;  // what an SM leaves to the others
  std::vector<Met> seen_;
  std::string failure_;
};

// What the passes of an SM cost, as fill counts them.
double cost(const Launch& launch, const Block& b, const Costs& of) {
  double all = 0.;
  for (int i = b.first; i < b.last; ++i) all += launch.jobs[at(i)].steps + of.finish;
  return all - (b.gives != 0 ? of.finish - of.cut : 0.) + (b.takes > 0 ? of.cut : 0.);
}

// What each tile of queries must meet.
std::vector<Met> truth(const Cut& cut, Wave wave, int images, bool cross) {
  std::vector<Met> out;
  const int first = cut.regions[at(wave.first)].first;
  const Region& end = cut.regions[at(wave.last - 1)];
  const int tiles = end.first + end.tiles() - first;
  for (int image = 0; image < images; ++image)
    for (int r = wave.first; r < wave.last; ++r) {
      const Region& region = cut.regions[at(r)];
      const int other = cross ? (image + images / 2) % images : image;
      Met keys;
      for (int t = 0; t < region.tiles(); ++t) keys.push_back(other * tiles + region.first - first + t);
      out.insert(out.end(), at(region.tiles()), keys);
    }
  return out;
}

}  // namespace

TEST_CASE("GMFlow: a region is what its tokens may look at", "[gpu][gmflow][native]") {
  for (const Layer& l : layers())
    for (const bool shifted : {false, true}) {
      INFO(l.name << (shifted ? ", shifted" : ""));
      const Cut c = cut(l.height, l.width, l.splits, shifted);
      const std::vector<int> allowed = mask(l, shifted);
      std::vector<int> times(allowed.size(), 0);
      std::map<int, int> regions;
      int tiles = 0;
      bool padded = true;
      for (const Region& region : c.regions) {
        REQUIRE(region.first == tiles);
        tiles += region.tiles();
        const int* order = c.order.data() + at(region.first) * kTile;
        const int part = allowed[at(order[0])];
        CHECK(++regions[part] == 1);
        for (int i = 0; i < region.tokens; ++i) {
          REQUIRE(order[i] >= 0);
          ++times[at(order[i])];
          REQUIRE(allowed[at(order[i])] == part);
        }
        for (int i = region.tokens; i < region.tiles() * kTile; ++i)
          padded = padded && order[i] == ~order[region.tokens - 1];
      }
      CHECK(padded);
      CHECK(c.tiles() == tiles);
      CHECK(std::ranges::all_of(times, [](int n) { return n == 1; }));
      CHECK(std::ranges::is_sorted(c.regions, std::ranges::greater{}, &Region::tokens));
    }
}

TEST_CASE("GMFlow: the waves hold every region once, in the memory asked", "[gpu][gmflow][native]") {
  for (const Layer& l : layers())
    for (const std::int64_t most : {200, 1000, 4000, 1 << 20}) {
      INFO(l.name << ", " << most << " tiles");
      const Cut c = cut(l.height, l.width, l.splits, true);
      int next = 0;
      for (const Wave& w : waves(c, l.images, most)) {
        CHECK(w.first == next);
        CHECK(w.last > w.first);
        next = w.last;
        const Region& end = c.regions[at(w.last - 1)];
        const int tiles = (end.first + end.tiles() - c.regions[at(w.first)].first) * l.images;
        // A region more than an even share, at most.
        CHECK((w.last == w.first + 1 || tiles <= most + c.regions[at(w.first)].tiles() * l.images));
      }
      CHECK(next == static_cast<int>(c.regions.size()));
    }
}

TEST_CASE("GMFlow: every query meets the keys of its region once, on every card", "[gpu][gmflow][native]") {
  struct Case {
    bool cross;
    std::int64_t most;  // the tiles of a wave
    int sms;
  };
  for (const Layer& l : layers())
    for (const bool shifted : {false, true}) {
      const Cut c = cut(l.height, l.width, l.splits, shifted);
      for (const Case& card : {Case{false, 600, 24}, Case{true, 600, 60}, Case{false, 1 << 20, 1},
                               Case{true, 1 << 20, 170}, Case{false, 1 << 20, 5000}})
        for (const Wave& w : waves(c, l.images, card.most)) {
          INFO(l.name << (shifted ? ", shifted" : "") << (card.cross ? ", cross" : "") << ", regions "
                      << w.first << " to " << w.last << ", " << card.sms << " SMs");
          const Launch s = launch(c, w, l.images, card.cross, card.sms);
          const std::vector<Met> want = truth(c, w, l.images, card.cross);
          REQUIRE(static_cast<int>(s.blocks.size()) <= card.sms);
          const Replay replay(s, static_cast<int>(want.size()));
          REQUIRE(replay.failure() == "");
          std::vector<Met> seen = replay.seen();
          for (Met& met : seen) std::ranges::sort(met);
          REQUIRE(seen == want);
        }
    }
}

TEST_CASE("GMFlow: the SMs of a card share a launch evenly", "[gpu][gmflow][native]") {
  for (const Layer& l : layers())
    for (const int sms : {24, 36, 58, 60, 68, 128, 170})
      for (const bool cross : {false, true}) {
        const Cut c = cut(l.height, l.width, l.splits, false);
        const Launch s = launch(c, {0, static_cast<int>(c.regions.size())}, l.images, cross, sms);
        const Costs of = pass_costs(cross);
        double all = 0., longest = 0.;
        for (const Block& block : s.blocks) {
          all += cost(s, block, of);
          longest = std::max(longest, cost(s, block, of));
        }
        INFO(l.name << ", " << sms << " SMs, cross " << cross << ": " << longest << " against " << all / sms);
        CHECK(longest <= all / sms + of.finish + 2. * of.cut + 1.);
      }
}

TEST_CASE("GMFlow: the weights of the MLP come in the order of the products", "[gpu][gmflow][native]") {
  for (int from = 0; from < 16; ++from)
    for (int to = from + 1; to <= 16; ++to) {
      INFO("slices " << from << " to " << to);
      const Part part{.from = from, .to = to};
      std::vector<std::array<int, 3>> read, sent;
      const auto product = [&](int second, int slice) {
        for (int i = 0; i < (second != 0 ? kLastStages : kFirstStages); ++i)
          read.push_back({second, slice, i});
      };
      product(0, from);
      for (int slice = from; slice < to; ++slice) {
        if (slice + 1 < to) product(0, slice + 1);
        product(1, slice);
      }
      for (int i = 0; i < kRuns; ++i)
        for (int place = run(part, i).place; place < run(part, i).place + run(part, i).stages; ++place) {
          const Stage s = stored_at(place);
          sent.push_back({s.second ? 1 : 0, s.slice, s.index});
        }
      CHECK(sent == read);

      // A stage is asked for three stages ahead, past the first products of the stage that is read: those of
      // the stage before are over. The tokens of the pass after come with its first stages.
      for (int quarter = 0; quarter < kFirstStages; ++quarter) {
        const auto last =
            std::ranges::find_last_if(read, [&](const auto& p) { return p[0] == 0 && p[2] == quarter; });
        const auto over = static_cast<int>(last.begin() - read.begin()) + 1;
        CHECK(over <= static_cast<int>(read.size()) + quarter - 3);
      }
    }
}

TEST_CASE("GMFlow: the MLP goes up the images, once over every token", "[gpu][gmflow][native]") {
  const Costs costs{.finish = .5, .cut = .1, .least = 1};
  for (const Layer& l : layers())
    for (const int sms : {24, 58, 60, 170}) {
      const int tokens = l.height * l.width, passes = (l.images * tokens + kGroup - 1) / kGroup;
      INFO(l.name << ", " << sms << " SMs");
      const Shares s = share_tokens(l.images, tokens, 16, costs, sms);
      std::vector<std::vector<int>> slices(at(passes), std::vector<int>(16, 0));
      std::map<int, std::vector<int>> rows;  // by the turn of the SMs in which a pass ends
      for (const Block& block : s.blocks)
        for (int i = block.first; i < block.last; ++i) {
          const Part& part = s.parts[at(i)];
          REQUIRE((part.pass >= 0 && part.pass < passes));
          for (int slice = part.from; slice < part.to; ++slice) ++slices[at(part.pass)][at(slice)];
          if (i > block.first || block.gives == 0)
            rows[i - block.first].push_back(part.pass * kGroup % tokens / l.width);
        }
      CHECK(std::ranges::all_of(
          slices, [](const auto& pass) { return std::ranges::all_of(pass, [](int n) { return n == 1; }); }));
      int lowest = l.height;
      for (const auto& [turn, of] : rows) {
        CHECK(std::ranges::max(of) <= lowest);
        lowest = std::ranges::min(of);
      }
    }
}

}  // namespace kirari::gpu::cuda::gmflow
