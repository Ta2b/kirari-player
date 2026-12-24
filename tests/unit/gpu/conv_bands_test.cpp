// The chains, the waves and the rings of kernels/conv/bands.h, without CUDA: the launches of a chain replayed
// row by row. Each row read must be the one its layer wrote, in rings where other tensors take its place, and
// every row must be written once. Then where the network is cut for a card.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/kernels/conv/bands.h"

namespace kirari::gpu::cuda::bands {
namespace {

constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

// The rows of the input that a row of the output is made of.
Rows window(Reach reach, int y) {
  switch (reach) {
    case Reach::kSame:
      return {y - 1, y + 2};
    case Reach::kHalf:
      return {2 * y - 1, 2 * y + 2};
    case Reach::kDouble:
      return {(y + 1) / 2 - 1, (y + 1) / 2 + 1};
    case Reach::kPair:
      return {y - 2, y + 3};
  }
  return {};
}

// The memory of a network while its chains run.
class Rig {
 public:
  explicit Rig(const Net& net) : net_(net) {
    for (std::size_t t = 0; t < net.tensors.size(); ++t) {
      const bool input = std::ranges::none_of(net.layers, [&](const Layer& l) { return at(l.to) == t; });
      whole_.emplace_back(net.tensors[t].height, input ? Row{static_cast<int>(t), 0} : Row{});
      if (input)
        for (int y = 0; y < net.tensors[t].height; ++y) whole_[t][at(y)].y = y;
    }
  }

  void run(const Plan& plan) {
    spaces_.clear();
    for (const Space& s : plan.spaces) spaces_.emplace_back(s.rows);
    std::vector<int> done(plan.places.size(), 0);
    for (const std::vector<Rows>& wave : plan.waves)
      for (std::size_t i = 0; i < wave.size(); ++i) {
        const Layer& l = net_.layers[at(plan.first) + i];
        const Rows rows = wave[i];
        if (rows.from != done[i]) fail("a layer leaves rows out");
        done[i] = std::max(done[i], rows.to);
        if (rows.empty()) continue;
        if (l.skip >= 0) read(plan, l.skip, rows);
        // Other tiles may have written before this one reads its neighbours.
        for (int y = rows.from; y < rows.to; ++y) place(plan, l.to, y) = {l.to, y};
        const int height = net_.tensors[at(l.from)].height;
        for (int y = rows.from; y < rows.to; ++y) {
          const Rows from = window(l.reach, y);
          read(plan, l.from, {std::max(from.from, 0), std::min(from.to, height)});
        }
      }
    for (std::size_t i = 0; i < done.size(); ++i)
      if (done[i] != net_.tensors[at(net_.layers[at(plan.first) + i].to)].height)
        fail("a layer is not finished");
  }
  const std::string& first_failure() const { return failure_; }

 private:
  struct Row {
    int tensor = -1, y = -1;
  };

  Row& place(const Plan& plan, int tensor, int y) {
    for (std::size_t i = 0; i < plan.places.size(); ++i) {
      const Place& p = plan.places[i];
      if (net_.layers[at(plan.first) + i].to != tensor || p.space < 0) continue;
      const int rows = plan.spaces[at(p.space)].rows;
      return spaces_[at(p.space)][at(((y + p.shift) % rows + rows) % rows)];
    }
    return whole_[at(tensor)][at(y)];
  }
  void read(const Plan& plan, int tensor, Rows rows) {
    for (int y = rows.from; y < rows.to; ++y)
      if (const Row have = place(plan, tensor, y); have.tensor != tensor || have.y != y)
        fail("row " + std::to_string(y) + " of tensor " + std::to_string(tensor) + ": found row " +
             std::to_string(have.y) + " of tensor " + std::to_string(have.tensor));
  }
  void fail(std::string what) {
    if (failure_.empty()) failure_ = std::move(what);
  }

  const Net& net_;
  std::vector<std::vector<Row>> whole_, spaces_;
  std::string failure_;
};

// A network of three scales drawn at random: any earlier tensor as input, a residual now and then.
Net drawn(std::mt19937& random, int layers, int height) {
  const auto pick = [&](std::size_t count) {
    return std::uniform_int_distribution<std::size_t>(0, count - 1)(random);
  };
  Net net;
  std::vector<int> scale;
  const auto tensor = [&](int s, bool kept) {
    net.tensors.push_back({.height = height >> s, .row = std::int64_t{1000} << pick(2), .kept = kept});
    scale.push_back(s);
    return static_cast<int>(net.tensors.size()) - 1;
  };
  for (int s = 0; s < 3; ++s) tensor(s, true);
  for (int i = 0; i < layers; ++i) {
    // The last tensors more often than the others, as in a network.
    const std::size_t count = net.tensors.size();
    const std::size_t from = pick(3) == 0 ? pick(count) : count - 1 - pick(std::min<std::size_t>(count, 3));
    Layer l;
    l.from = static_cast<int>(from);
    int s = scale[from];
    switch (pick(6)) {
      case 0:
        if (s < 2) l.reach = Reach::kHalf, ++s;
        break;
      case 1:
        if (s > 0) l.reach = Reach::kDouble, --s;
        break;
      case 2:
        l.reach = Reach::kPair;
        break;
      default:
        break;
    }
    std::vector<int> same;
    for (std::size_t t = 0; t < count; ++t)
      if (scale[t] == s) same.push_back(static_cast<int>(t));
    if (pick(2) == 0) l.skip = same[pick(same.size())];
    l.to = tensor(s, pick(6) == 0);
    if (l.skip >= 0) net.tensors.back().row = net.tensors[at(l.skip)].row;
    net.layers.push_back(l);
  }
  net.tensors.back().kept = true;
  return net;
}

// A pass over the image and back through its half and its quarter, 64, 128 and 192 channels at 16:9: each
// scale has layers by pairs, the second one over its residual.
Net pass(int height) {
  Net net;
  const int width = height * 16 / 9 / 32 * 32;
  const auto tensor = [&](int scale, bool kept) {
    net.tensors.push_back(
        {.height = height >> scale, .row = std::int64_t{width >> scale} * 128 * (scale + 1), .kept = kept});
    return static_cast<int>(net.tensors.size()) - 1;
  };
  const auto same = [&](int from, int skip, int scale, bool kept) {
    const int pieces = scale + 1, to = tensor(scale, kept);
    net.layers.push_back({.reach = Reach::kSame,
                          .from = from,
                          .skip = skip,
                          .to = to,
                          .cost = {.launches = pieces,
                                   .pieces = pieces,
                                   .high = cell(Reach::kSame),
                                   .across = ((width >> scale) + 31) / 32,
                                   .tile = 5000.,
                                   .start = 12800.}});
    return to;
  };
  const auto other = [&](Reach reach, int from, int scale) {
    const int to = tensor(scale, false);
    net.layers.push_back({.reach = reach,
                          .from = from,
                          .to = to,
                          .cost = {.pieces = scale + 1,
                                   .high = cell(reach),
                                   .across = ((width >> scale) + 31) / 32,
                                   .tile = 5000.,
                                   .start = 8000.}});
    return to;
  };
  int now = tensor(0, true);
  for (int scale = 0; scale < 3; ++scale) {
    if (scale > 0) now = other(Reach::kHalf, now, scale);
    for (int i = 0; i < 2; ++i) now = same(same(now, -1, scale, false), now, scale, false);
  }
  for (int scale = 1; scale >= 0; --scale) {
    now = other(Reach::kDouble, now, scale);
    for (int i = 0; i < 2; ++i) now = same(same(now, -1, scale, false), now, scale, scale == 0 && i == 1);
  }
  return net;
}

constexpr std::int64_t kMiB = std::int64_t{1} << 20;
constexpr Card kRtx3080{5 * kMiB, 68, 400.}, kRtx4060{24 * kMiB, 24, 98.}, kRtx4070Ti{48 * kMiB, 60, 174.},
    kRtx4090{72 * kMiB, 128, 360.}, kRtx5090{88 * kMiB, 170, 670.};

}  // namespace

TEST_CASE("Bands: each row read is the one its layer wrote", "[gpu][bands]") {
  std::mt19937 random(20);
  for (int i = 0; i < 60; ++i) {
    const int height = 32 * std::uniform_int_distribution<int>(1, 6)(random);
    const Net net = drawn(random, 12, height);
    const auto layers = static_cast<int>(net.layers.size());
    for (int band = 4; band <= height + 4; band += band < 24 ? 4 : 36) {
      Rig rig(net);
      for (int first = 0, last = 0; first < layers; first = last) {
        last = std::min(layers, first + std::uniform_int_distribution<int>(1, 8)(random));
        const Chain chain(net, first, last);
        Plan plan = place(chain, cut(chain, band));
        plan.first = first, plan.last = last;
        rig.run(plan);
      }
      INFO("network " << i << ", " << height << " rows, waves of " << band << ": " << rig.first_failure());
      REQUIRE(rig.first_failure().empty());
    }
  }
}

TEST_CASE("Bands: the launches are over whole cells, down to the bottom of the image", "[gpu][bands]") {
  const Net net = pass(280);
  const auto layers = static_cast<int>(net.layers.size());
  for (int first = 0; first < layers; first += 6) {
    const Chain chain(net, first, std::min(first + 6, layers));
    for (int band = 8; band <= 288; band += 8)
      for (const std::vector<Rows>& wave : cut(chain, band))
        for (std::size_t i = 0; i < wave.size(); ++i) {
          INFO("layer " << first << " + " << i << ", waves of " << band << ", rows " << wave[i].from << " to "
                        << wave[i].to);
          const int whole = cell(chain.layer(i).reach);
          CHECK((wave[i].count() % whole == 0 || wave[i].to == chain.height(i)));
        }
  }
}

TEST_CASE("Bands: the network cut for each card", "[gpu][bands]") {
  for (const int height : {256, 384, 576, 736, 1088}) {
    const Net net = pass(height);
    for (const Card& card : {kRtx3080, kRtx4060, kRtx4070Ti, kRtx4090, kRtx5090}) {
      const std::vector<Plan> plans = split(net, card);
      INFO(height << " rows, " << card.cache / kMiB << " MiB, " << card.sms << " SM: " << plans.size()
                  << " chains");
      Rig rig(net);
      int next = 0;
      double chains = 0., alone = 0.;
      for (const Plan& plan : plans) {
        CHECK(plan.first == next);
        next = plan.last;
        const Chain chain(net, plan.first, plan.last);
        const bool cached = fits(chain, plan.waves, card);
        CHECK((cached || chain.size() == 1));
        chains += time(chain, plan.waves, card, cached);
        rig.run(plan);
      }
      CHECK(next == static_cast<int>(net.layers.size()));
      CHECK(rig.first_failure() == "");
      for (int i = 0; i < next; ++i) {
        const Chain chain(net, i, i + 1);
        alone += time(chain, cut(chain, height), card, fits(chain, cut(chain, height), card));
      }
      CHECK(chains <= alone * (1. + 1e-9));
    }
  }
  const auto longest = [](const std::vector<Plan>& plans) {
    int layers = 0;
    for (const Plan& p : plans) layers = std::max(layers, p.last - p.first);
    return layers;
  };
  CHECK(longest(split(pass(576), kRtx3080)) == 1);  // no chain fits
  CHECK(longest(split(pass(576), kRtx4070Ti)) > 1);
  const std::vector<Plan> small = split(pass(128), kRtx4090);
  CHECK(std::ranges::all_of(small, [](const Plan& p) { return p.waves.size() == 1; }));  // the image fits
}

TEST_CASE("Bands: a card that does not tell the rate of its memory", "[gpu][bands]") {
  CHECK(memory_rate(0, 192, 2'760'000, 60) == 180.);
  CHECK(memory_rate(1'313'000, 0, 2'760'000, 60) == 180.);
  CHECK(memory_rate(1'313'000, 192, 0, 60) == 180.);
  CHECK(memory_rate(10'501'000, 192, 2'760'000, 60) > 160.);  // an RTX 4070 Ti
  CHECK(memory_rate(10'501'000, 192, 2'760'000, 60) < 165.);
  Card unknown = kRtx4070Ti;
  unknown.memory = memory_rate(0, 0, 0, unknown.sms);
  CHECK(split(pass(576), unknown).size() > 1);
}

}  // namespace kirari::gpu::cuda::bands
