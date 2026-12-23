// The regions, the waves and the launches of nets/gmflow/windows.h and the stages of nets/gmflow/stages.h,
// without CUDA: a launch of the attention replayed on the host, warp after warp, in the order that its kernel
// follows (nets/gmflow/attention_order.h). Each token must meet every token of its window that was beside it
// before the shift, once and no other, whatever the number of SMs, and each tile be read when it is there.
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

// The two scales of GMFSS's flow, for some of the sizes that the player opens.
const std::vector<Layer>& layers() {
  static const std::vector<Layer> all{{"720p, 1/4", 96, 160, 8, 4},       {"720p, 1/8", 48, 80, 2, 2},
                                      {"1440x1080, 1/4", 144, 184, 8, 4}, {"1440x1080, 1/8", 72, 92, 2, 2},
                                      {"1080p, 1/4", 144, 240, 8, 4},     {"1080p, 1/8", 72, 120, 2, 2}};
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

// Something in shared memory: a tile of the keys or of the values, of one of the regions of a pass, for the
// even or the odd steps.
struct Place {
  Tiles tiles = Tiles::kKeys;
  int stream = 0, odd = 0;
  bool operator==(const Place&) const = default;
  std::size_t index() const { return at((tiles == Tiles::kKeys ? 0 : 4) + 2 * stream + odd); }
};
struct Ask {
  int tile = 0, turn = 0;
  bool operator==(const Ask&) const = default;
};
using Asks = std::array<std::vector<Ask>, 8>;  // for each place, in the order of the turns
struct Read {
  Place from;
  int tile = 0;
  int turns = 0;  // those over
};

// The tiles of keys that a warp gathered for its queries, and how many of their keys counted.
using Met = std::vector<std::pair<int, int>>;

// What an SM leaves to the others.
struct Left {
  std::array<Met, kWarps> sums;
};

// A warp of the attention, which answers what its kernel does: it notes the tiles that it asks for and those
// that it reads.
class Warp {
 public:
  Warp(const Launch& launch, std::size_t sm, int warp, std::vector<Left>& left)
      : launch_(launch), block_(launch.blocks[sm]), sm_(sm), warp_(warp), left_(left) {
    ask(Tiles::kKeys, block_.first, step_at(block_.first), kThere);
    ask(Tiles::kKeys, block_.first + 1, step_at(block_.first + 1), kThere);
    ask(Tiles::kValues, block_.first, step_at(block_.first), 0);
    ask(Tiles::kValues, block_.first + 1, step_at(block_.first + 1), 0);
    seat_ = seat(launch.jobs[at(step_at(block_.first).job)], warp);
    attend_in_order(*this, block_.first);
  }
  const Asks& asks() const { return asks_; }
  const std::vector<std::pair<int, Met>>& done() const { return done_; }  // the queries, what they met

  // The first thing that went wrong.
  std::string failure() const {
    if (!failure_.empty()) return failure_;
    std::array<std::size_t, 8> next{};
    for (const Read& r : reads_) {
      // Two turns make a tile there; it stays until the end of the turn that follows the last reading.
      const std::vector<Ask>& asks = asks_[r.from.index()];
      std::size_t& i = next[r.from.index()];
      while (i < asks.size() && asks[i].turn + 2 <= r.turns) ++i;
      if (i == 0 || asks[i - 1].tile != r.tile) return "another tile is there";
      if (i < asks.size() && asks[i].turn < r.turns + 2) return "a tile turns while it is read";
    }
    return {};
  }

  // --- What attend_in_order asks ---

  Step step_at(int i) {
    if (i < block_.first || i >= block_.last + kAhead) fail("a step of another block");
    return launch_.steps[at(i)];
  }
  Span span(int first) const { return {first + seat_.steps, first + seat_.all}; }
  void turn(Tiles tiles, int step, const Step& s) { ask(tiles, step, s, ++turns_); }
  void fetch_keys(int step) { ready_ = operands(Tiles::kKeys, step); }
  void fetch_values(int step) { ready_ = operands(Tiles::kValues, step); }

  template <typename Last>
  void compare(int step, const Last& last) {
    read(Tiles::kKeys, step);
    scores_ = {step, false};
    last();
  }
  template <typename Middle, typename Last>
  void compare_and_weigh(int step, const Middle& middle, const Last& last) {
    read(Tiles::kKeys, step);
    middle();
    fetch_keys(step);
    read(Tiles::kKeys, step);
    if (keys_of(scores_.step) != kTile) fail("padding that counts");
    weigh_at(kTile);
    next_ = {step, false};
    last();
  }
  void weigh() { weigh_at(seat_.last); }
  void keep() { scores_ = next_; }
  void clear() {
    if (!met_.empty()) fail("sums that nobody read");
    cleared_ = true;
  }
  template <typename Last>
  void gather(int step, const Last& last) {
    read(Tiles::kValues, step);
    if (scores_.step != step || !scores_.weighed || !cleared_) fail("other weights than those of the values");
    met_.emplace_back(tile_of(step), counted_);
    last();
  }
  template <typename Refill>
  bool finish(int end, const Refill& refill) {
    if (turns_ < 2) fail("the merge before its weights");
    refill();
    const int job = step_at(end - 1).job;
    const Seat done = seat(launch_.jobs[at(job)], warp_);
    const bool last = end == block_.last;
    if (done.query >= 0) {
      if (block_.gives != 0 && end - done.all == block_.first) {
        left_[sm_].sums[at(warp_)] = met_;
      } else {
        if (last) take();
        done_.emplace_back(done.query, met_);
      }
    }
    met_.clear();
    cleared_ = false;
    seat_ = last ? Seat{} : seat(launch_.jobs[at(job + 1)], warp_);
    return !last;
  }

 private:
  static constexpr int kThere = -2;  // the turn of what is there from the start
  struct Tile {
    int step = -1;
    bool weighed = false;
  };

  void fail(const std::string& why) {
    if (failure_.empty()) failure_ = why;
  }
  void ask(Tiles tiles, int step, const Step& s, int turn) {
    for (int stream = 0; stream < kStreams; ++stream)
      if (s.keys[stream] >= 0)
        asks_[Place{tiles, stream, step & 1}.index()].push_back({s.keys[stream], turn});
  }
  // The tile of a step, −1 if there is none: the kernel then reads something that it does not use.
  int tile_of(int step) { return step < block_.last ? step_at(step).keys[seat_.stream] : -1; }
  Read operands(Tiles tiles, int step) { return {{tiles, seat_.stream, step & 1}, tile_of(step), turns_}; }
  // The products with a tile, whose first operands were read before.
  void read(Tiles tiles, int step) {
    if (ready_.from != Place{tiles, seat_.stream, step & 1} || ready_.tile != tile_of(step) ||
        ready_.tile < 0)
      fail("the operands of other products");
    reads_.push_back(ready_);
    reads_.push_back(operands(tiles, step));
  }
  int keys_of(int step) {
    const Job& job = launch_.jobs[at(step_at(step).job)];
    const Seat s = seat(job, warp_);
    return step_at(step + 1).job == step_at(step).job && step + 1 < block_.last && tile_of(step + 1) >= 0
               ? kTile
               : s.last;
  }
  void weigh_at(int keys) {
    if (scores_.weighed) fail("a softmax done twice");
    scores_.weighed = true;
    counted_ = keys;
  }
  void take() {
    if (block_.take + block_.takes > static_cast<int>(sm_))
      return fail("an SM waits for itself or a later one");
    for (int from = block_.take; from < block_.take + block_.takes; ++from) {
      Met& other = left_[at(from)].sums[at(warp_)];
      met_.insert(met_.end(), other.begin(), other.end());
      other.clear();
    }
  }

  const Launch& launch_;
  const Block& block_;
  std::size_t sm_;
  int warp_, turns_ = 0;
  std::vector<Left>& left_;
  Seat seat_;
  Asks asks_;
  std::vector<Read> reads_;
  Read ready_;
  Tile scores_, next_;
  int counted_ = 0;
  bool cleared_ = false;
  Met met_;
  std::vector<std::pair<int, Met>> done_;
  std::string failure_;
};

// The attentions of a wave, block after block: for each tile of queries, what it met.
class Replay {
 public:
  Replay(const Launch& launch, int tiles) : seen_(at(tiles)) {
    std::vector<Left> left(launch.blocks.size());
    for (std::size_t sm = 0; sm < launch.blocks.size(); ++sm) {
      Asks asks;
      for (int warp = 0; warp < kWarps; ++warp) {
        const Warp w(launch, sm, warp, left);
        if (failure_.empty()) failure_ = w.failure();
        // They bring the tiles together.
        if (warp == 0) asks = w.asks();
        if (w.asks() != asks && failure_.empty()) failure_ = "a warp that turns otherwise";
        for (const auto& [query, met] : w.done()) {
          if (!seen_[at(query)].empty()) failure_ = "queries computed twice";
          seen_[at(query)] = met;
        }
      }
    }
  }
  const std::string& failure() const { return failure_; }
  const std::vector<Met>& seen() const { return seen_; }

 private:
  std::vector<Met> seen_;
  std::string failure_;
};

// What the passes of an SM cost, as fill counts them.
double cost(const Launch& launch, const Block& b) {
  double all = 0.;
  int job = -1;
  for (int i = b.first; i < b.last; ++i) {
    all += 1.;
    if (launch.steps[at(i)].job == job) continue;
    job = launch.steps[at(i)].job;
    all += kPassCosts.finish;
  }
  return all - (b.gives != 0 ? kPassCosts.finish - kPassCosts.cut : 0.) + (b.takes > 0 ? kPassCosts.cut : 0.);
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
      for (int t = 0; t < region.tiles(); ++t)
        keys.emplace_back(other * tiles + region.first - first + t,
                          std::min(region.tokens - t * kTile, kTile));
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
    for (const int sms : {24, 36, 58, 60, 68, 128, 170}) {
      const Cut c = cut(l.height, l.width, l.splits, false);
      const Launch s = launch(c, {0, static_cast<int>(c.regions.size())}, l.images, false, sms);
      double all = 0., longest = 0.;
      for (const Block& block : s.blocks) {
        all += cost(s, block);
        longest = std::max(longest, cost(s, block));
      }
      INFO(l.name << ", " << sms << " SMs: " << longest << " against " << all / sms);
      CHECK(longest <= all / sms + kPassCosts.finish + 2. * kPassCosts.cut + 1.);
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

}  // namespace kirari::gpu::cuda::gmflow
