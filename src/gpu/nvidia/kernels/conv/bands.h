// The schedule of a network of convolutions by chains and bands, without CUDA (docs/cuda-kernels.md).
//
// A layer over the whole image writes a tensor the L2 does not hold: the memory carries it there and back,
// for longer than the layer takes to compute. A chain of layers therefore goes down the image in waves: in
// each, every layer does the rows the next ones need, and its output only keeps the rows still to be read,
// in a ring the tensors of the chain share. A wave is a few rows, so that the chain stays in the L2, and
// many tiles, so that the launches work longer than they prepare: the longer the chain, the fewer the rows.
// split() cuts the network where the whole takes the least time on the card.
//
// tests/unit/gpu/conv_bands_test.cpp replays the waves on the host and checks that each row read is the one
// its layer wrote.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace kirari::gpu::cuda::bands {

// --- Network ---

struct Rows {
  int from = 0, to = 0;
  constexpr bool empty() const { return from >= to; }
  constexpr int count() const { return to - from; }
};

// The rows of the input a row of the output reads.
enum class Reach : std::uint8_t {
  kSame,    // 3×3: row y reads y − 1 to y + 1
  kHalf,    // 3×3 of stride 2: 2y − 1 to 2y + 1, by pairs of rows
  kDouble,  // 4×4 transposed of stride 2: ⌊(y − 1) / 2⌋ and the next one
  kPair,    // two rows of the output per row of the input, counted as one: y − 2 to y + 2
};
// The rows of the input, from its first one, that the rows of the output before `to` read.
constexpr int needed(Reach reach, int to) {
  switch (reach) {
    case Reach::kSame:
      return to + 1;
    case Reach::kHalf:
      return 2 * to;
    case Reach::kDouble:
      return to / 2 + 1;
    case Reach::kPair:
      return to + 2;
  }
  return to;
}
// The first row of the input that the rows of the output from `from` on read.
constexpr int first_read(Reach reach, int from) {
  switch (reach) {
    case Reach::kSame:
      return std::max(from - 1, 0);
    case Reach::kHalf:
      return std::max(2 * from - 2, 0);
    case Reach::kDouble:
      return std::max((from - 1) / 2, 0);
    case Reach::kPair:
      return std::max(from - 2, 0);
  }
  return from;
}

// What a layer takes, in cycles of an SM: launches one after the other, a piece of the inputs each, that add
// to the output; each on `pieces` of the outputs side by side, which share the SMs, of `across` tiles per
// `high` rows of the output; after a start (the weights to bring).
struct Cost {
  int launches = 1, pieces = 1, high = 1, across = 1;
  double tile = 0., start = 0.;
};

// It reads from, adds skip row by row (−1: nothing) and writes to, which may take the place of skip: a tile
// reads its own pixels before it writes them.
struct Layer {
  Reach reach = Reach::kSame;
  int from = 0, skip = -1, to = 0;
  Cost cost;
};

// kept: an input of the network, or an output read after it.
struct Tensor {
  int height = 0;
  std::int64_t row = 0;  // bytes
  bool kept = false;
};

struct Net {
  std::vector<Tensor> tensors;
  std::vector<Layer> layers;  // in the order they run
};

// The layers [first, last) of the network, seen from their chain.
class Chain {
 public:
  // from, skip: the layer of the chain that writes what this one reads; −1: none does. ring: only the chain
  // reads its output; otherwise the memory has all its rows. moves: the whole tensors it is the first of the
  // chain to read or write; those after it find their rows in the L2.
  struct Link {
    int from = -1, skip = -1;
    bool ring = false;
    std::vector<int> moves;
  };

  Chain(const Net& net, int first, int last)
      : net_(&net),
        layers_(std::span(net.layers).subspan(at(first), at(last - first))),
        links_(layers_.size()) {
    for (std::size_t i = 0; i < layers_.size(); ++i) {
      const int t = layers_[i].to;
      const auto reads = [&](const Layer& l) { return l.from == t || l.skip == t; };
      links_[i].ring = !net.tensors[at(t)].kept && std::ranges::any_of(layers_, reads) &&
                       std::ranges::none_of(std::span(net.layers).subspan(at(last)), reads);
      tallest_ = std::max(tallest_, height(i));
      for (std::size_t j = i + 1; j < layers_.size(); ++j) {
        if (layers_[j].from == t) links_[j].from = static_cast<int>(i);
        if (layers_[j].skip == t) links_[j].skip = static_cast<int>(i);
      }
    }
    std::vector<int> met;
    const auto meets = [&](std::size_t i, int tensor, int writer) {
      if (tensor < 0 || (writer >= 0 && links_[at(writer)].ring)) return;
      if (std::ranges::find(met, tensor) != met.end()) return;
      met.push_back(tensor);
      links_[i].moves.push_back(tensor);
    };
    for (std::size_t i = 0; i < layers_.size(); ++i) {
      meets(i, layers_[i].from, links_[i].from);
      meets(i, layers_[i].skip, links_[i].skip);
      meets(i, layers_[i].to, static_cast<int>(i));
    }
  }

  std::size_t size() const { return layers_.size(); }
  const Layer& layer(std::size_t i) const { return layers_[i]; }
  const Link& link(std::size_t i) const { return links_[i]; }
  const Tensor& tensor(int id) const { return net_->tensors[at(id)]; }
  int height(std::size_t i) const { return tensor(layers_[i].to).height; }  // of the output
  int tallest() const { return tallest_; }

 private:
  static std::size_t at(int i) { return static_cast<std::size_t>(i); }
  const Net* net_;
  std::span<const Layer> layers_;
  std::vector<Link> links_;
  int tallest_ = 1;
};

// --- Waves ---

// The rows of each layer of the chain in each wave.
using Waves = std::vector<std::vector<Rows>>;

// The rows of the output in a cell of the resident Winograd: a launch over whole ones wastes nothing.
constexpr int cell(Reach reach) {
  return reach == Reach::kSame ? 4 : reach == Reach::kDouble ? 10 : 1;
}

// The waves for a band of rows of the tallest output (at least its height: a single wave). From the last
// layer to the first, each one does what the next ones need: the first ones are ahead.
inline Waves cut(const Chain& chain, int band) {
  Waves waves;
  std::vector<int> done(chain.size(), 0);
  for (std::int64_t edge = band;; edge += band) {
    const bool last = edge >= chain.tallest();
    std::vector<int> wanted(chain.size(), 0);
    std::vector<Rows> wave(chain.size());
    for (std::size_t i = chain.size(); i-- > 0;) {
      const Layer& l = chain.layer(i);
      const int height = chain.height(i);
      int end = wanted[i];
      if (!chain.link(i).ring)
        end = last ? height : std::max(end, static_cast<int>(edge * height / chain.tallest()));
      const int whole = cell(l.reach);
      end = std::min(done[i] + (std::max(end - done[i], 0) + whole - 1) / whole * whole, height);
      wave[i] = {.from = done[i], .to = end};
      done[i] = end;
      if (const int from = chain.link(i).from; from >= 0 && !wave[i].empty())
        wanted[static_cast<std::size_t>(from)] =
            std::max(wanted[static_cast<std::size_t>(from)],
                     std::min(needed(l.reach, end), chain.height(static_cast<std::size_t>(from))));
      if (const int skip = chain.link(i).skip; skip >= 0)
        wanted[static_cast<std::size_t>(skip)] = std::max(wanted[static_cast<std::size_t>(skip)], end);
    }
    waves.push_back(std::move(wave));
    if (last) return waves;
  }
}

// The rows of the ring of a layer that wait to be read while the layer `now` of a wave runs, or once it is
// done. Those already written, from the first one that a layer still has to read.
inline Rows alive(const Chain& chain, const std::vector<Rows>& wave, std::size_t ring, std::size_t now,
                  bool after) {
  Rows rows{.from = std::numeric_limits<int>::max(), .to = ring <= now ? wave[ring].to : wave[ring].from};
  for (std::size_t i = ring + 1; i < chain.size(); ++i) {
    const Chain::Link& link = chain.link(i);
    const bool from = link.from == static_cast<int>(ring), skip = link.skip == static_cast<int>(ring);
    if (!from && !skip) continue;
    const int next = i < now || (after && i == now) ? wave[i].to : wave[i].from;
    if (next >= chain.height(i)) continue;
    rows.from = std::min(rows.from, from ? first_read(chain.layer(i).reach, next) : next);
  }
  return rows.empty() ? Rows{} : rows;
}

// --- Rings ---

// The place of a ring: its row y at row (y + shift) modulo the rows of its space, which the rings of the
// chain with rows of the same size share. space −1: a whole tensor.
struct Place {
  int space = -1, shift = 0;
};
struct Space {
  std::int64_t row = 0;  // bytes
  int rows = 0;
};
struct Plan {
  int first = 0, last = 0;  // the layers of the network
  Waves waves;
  std::vector<Place> places;  // of the output of each layer
  std::vector<Space> spaces;
};

// The rows alive of each ring at each launch of the waves: while it runs, then once it is done.
struct Moment {
  std::size_t layer = 0;
  std::vector<Rows> during, after;
};
inline std::vector<Moment> moments(const Chain& chain, const Waves& waves) {
  std::vector<Moment> all;
  for (const std::vector<Rows>& wave : waves)
    for (std::size_t i = 0; i < chain.size(); ++i) {
      if (wave[i].empty()) continue;
      Moment m{
          .layer = i, .during = std::vector<Rows>(chain.size()), .after = std::vector<Rows>(chain.size())};
      for (std::size_t r = 0; r < chain.size(); ++r) {
        if (!chain.link(r).ring) continue;
        m.during[r] = alive(chain, wave, r, i, false);
        m.after[r] = alive(chain, wave, r, i, true);
      }
      all.push_back(std::move(m));
    }
  return all;
}

// Whether two rings at their shifts never take a row of each other, on an endless tape: the rows alive at a
// moment hold there in fewer rows than the space has, so that they stay apart modulo its rows.
inline bool apart(const Chain& chain, std::span<const Moment> all, std::size_t a, int shift_a, std::size_t b,
                  int shift_b) {
  // The output of a layer over the residual it adds: the rows it has added no longer count.
  const auto over = [&](std::size_t layer, std::size_t output, std::size_t residual) {
    const Chain::Link& link = chain.link(layer);
    return shift_a == shift_b && layer == output && link.skip == static_cast<int>(residual) &&
           link.from != link.skip;
  };
  return std::ranges::all_of(all, [&](const Moment& m) {
    const Rows x = over(m.layer, b, a) ? m.after[a] : m.during[a];
    const Rows y = over(m.layer, a, b) ? m.after[b] : m.during[b];
    return x.empty() || y.empty() || x.to + shift_a <= y.from + shift_b || y.to + shift_b <= x.from + shift_a;
  });
}

// The rings of the chain, in the order its layers write them: each at the shift that makes its space grow
// least.
inline Plan place(const Chain& chain, Waves waves) {
  Plan plan{.waves = std::move(waves), .places = std::vector<Place>(chain.size()), .spaces = {}};
  const std::vector<Moment> all = moments(chain, plan.waves);
  std::vector<std::vector<Rows>> taken;  // of each space at each moment
  for (std::size_t i = 0; i < chain.size(); ++i) {
    if (!chain.link(i).ring) continue;
    const std::int64_t row = chain.tensor(chain.layer(i).to).row;
    auto space =
        static_cast<std::size_t>(std::ranges::find(plan.spaces, row, &Space::row) - plan.spaces.begin());
    if (space == plan.spaces.size()) {
      plan.spaces.push_back({.row = row});
      taken.emplace_back(all.size());
    }
    const auto with = [&](std::size_t m, int shift) {
      const Rows own = all[m].during[i], old = taken[space][m];
      if (own.empty()) return old;
      const Rows moved{.from = own.from + shift, .to = own.to + shift};
      return old.empty() ? moved
                         : Rows{.from = std::min(old.from, moved.from), .to = std::max(old.to, moved.to)};
    };
    const auto fits = [&](int shift) {
      for (std::size_t j = 0; j < i; ++j)
        if (plan.places[j].space == static_cast<int>(space) &&
            !apart(chain, all, i, shift, j, plan.places[j].shift))
          return false;
      return true;
    };
    int best = 0, least = std::numeric_limits<int>::max();
    const int most = plan.spaces[space].rows + chain.height(i);
    for (int k = 0; k <= 2 * most; ++k) {
      const int shift = k % 2 == 0 ? k / 2 : -(k + 1) / 2;  // 0, −1, 1, −2, 2…
      int rows = plan.spaces[space].rows;
      for (std::size_t m = 0; m < all.size() && rows < least; ++m)
        rows = std::max(rows, with(m, shift).count());
      if (rows < least && fits(shift)) best = shift, least = rows;
    }
    for (std::size_t m = 0; m < all.size(); ++m) taken[space][m] = with(m, best);
    plan.places[i] = {.space = static_cast<int>(space), .shift = best};
    plan.spaces[space].rows = least;
  }
  return plan;
}

// --- Cut of the network ---

struct Card {
  std::int64_t cache = 0;  // L2, bytes
  int sms = 1;
  double memory = 1.;  // bytes per cycle of the SMs
};
// What the memory gives or takes in a cycle of the SMs: two transfers per clock on each bit of its bus, of
// which nine tenths are data in practice. Rates in kHz, the bus in bits. A card that does not tell, a virtual
// one for example, counts as a GeForce: about three bytes per SM.
constexpr double memory_rate(int memory, int width, int clock, int sms) {
  if (memory <= 0 || width <= 0 || clock <= 0) return 3. * sms;
  return .9 * 2. * memory * (width / 8.) / clock;
}
// The part of the L2 a wave can count on.
inline constexpr double kCacheShare = 0.8;
// The layers of a chain at most: beyond, the rows that wait take more of the L2 than they save.
inline constexpr int kLongest = 6;
// The rows of the tallest output a band is a multiple of.
inline constexpr int kStep = 8;

// The bytes a layer reads or writes of a tensor for some rows of its output.
inline std::int64_t bytes(const Chain& chain, std::size_t i, int tensor, Rows rows) {
  const Tensor& t = chain.tensor(tensor);
  return std::int64_t{rows.count()} * t.height / chain.height(i) * t.row;
}

// What the waves keep in the L2: the rows alive at the busiest moment, and those of the whole tensors that a
// wave reads and writes.
inline bool fits(const Chain& chain, const Waves& waves, const Card& card) {
  const double room = kCacheShare * static_cast<double>(card.cache);
  std::int64_t streams = 0;
  const std::vector<Rows>& middle = waves[waves.size() / 2];
  for (std::size_t i = 0; i < chain.size(); ++i)
    for (const int t : chain.link(i).moves) streams += bytes(chain, i, t, middle[i]);
  for (const std::vector<Rows>& wave : waves)
    for (std::size_t i = 0; i < chain.size(); ++i) {
      std::int64_t sum = streams;
      for (std::size_t r = 0; r < chain.size(); ++r)
        if (chain.link(r).ring)
          sum += alive(chain, wave, r, i, false).count() * chain.tensor(chain.layer(r).to).row;
      if (static_cast<double>(sum) > room) return false;
    }
  return true;
}

// The time of the waves, in cycles: each layer as long as the SMs that have the most tiles, or as what it
// moves to and from the memory. cached: what the waves keep stays in the L2; without, every launch goes
// through the memory.
inline double time(const Chain& chain, const Waves& waves, const Card& card, bool cached) {
  double total = 0.;
  for (const std::vector<Rows>& wave : waves)
    for (std::size_t i = 0; i < chain.size(); ++i) {
      if (wave[i].empty()) continue;
      const Cost& c = chain.layer(i).cost;
      const int tiles = (wave[i].count() + c.high - 1) / c.high * c.across,
                sms = std::max(card.sms / c.pieces, 1);
      const double work = c.launches * (c.start + c.tile * ((tiles + sms - 1) / sms));
      std::int64_t moved = 0;
      for (const int t : chain.link(i).moves) moved += bytes(chain, i, t, wave[i]);
      // The launches after the first one read the output again.
      if (!cached) moved += 2 * (c.launches - 1) * bytes(chain, i, chain.layer(i).to, wave[i]);
      total += std::max(work, static_cast<double>(moved) / card.memory);
    }
  return total;
}

// The best band of a chain, and its time. Several layers, or several waves, only count if they stay in the
// L2.
struct Choice {
  int band = 0;
  double time = std::numeric_limits<double>::max();
};
inline Choice best_band(const Chain& chain, const Card& card) {
  Choice best;
  const auto trial = [&](int band) {
    const Waves waves = cut(chain, band);
    const bool cached = fits(chain, waves, card);
    if (!cached && (chain.size() > 1 || band < chain.tallest())) return false;
    if (const double t = time(chain, waves, card, cached); t < best.time) best = {.band = band, .time = t};
    return cached;
  };
  if (trial(chain.tallest())) return best;
  // The shortest band, over whole cells at every scale, for each number of waves.
  for (int count = 2, last = 0;; ++count) {
    const int band = (chain.tallest() + count * kStep - 1) / (count * kStep) * kStep;
    if (band <= kStep) break;
    if (band != last) trial(band);
    last = band;
  }
  return best;
}

// The chains of the network, one after the other, that take the least time together.
inline std::vector<Plan> split(const Net& net, const Card& card) {
  const auto count = static_cast<int>(net.layers.size());
  struct Best {
    double time = std::numeric_limits<double>::max();
    int first = 0, band = 0;
  };
  std::vector<Best> best(static_cast<std::size_t>(count) + 1);
  best[0].time = 0.;
  for (int last = 1; last <= count; ++last)
    for (int first = last - 1; first >= std::max(last - kLongest, 0); --first) {
      const Choice choice = best_band(Chain(net, first, last), card);
      const double sum = best[static_cast<std::size_t>(first)].time + choice.time;
      Best& b = best[static_cast<std::size_t>(last)];
      // For the same time, the shorter chain.
      if (choice.band > 0 && sum < b.time * (1. - 1e-9))
        b = {.time = sum, .first = first, .band = choice.band};
    }
  std::vector<Plan> plans;
  for (int last = count; last > 0; last = best[static_cast<std::size_t>(last)].first) {
    const Best& b = best[static_cast<std::size_t>(last)];
    const Chain chain(net, b.first, last);
    Plan plan = place(chain, cut(chain, b.band));
    plan.first = b.first, plan.last = last;
    plans.push_back(std::move(plan));
  }
  std::ranges::reverse(plans);
  return plans;
}

}  // namespace kirari::gpu::cuda::bands
