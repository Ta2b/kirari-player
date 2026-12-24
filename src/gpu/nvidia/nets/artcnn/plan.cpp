// Sections: Stages; Pieces; Words.
#include "gpu/nvidia/nets/artcnn/plan.h"

#include <algorithm>
#include <cstddef>
#include <utility>

#include "gpu/nvidia/nets/artcnn/stream.h"

namespace kirari::gpu::cuda::artcnn {

namespace {

constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

// --- Stages ---

// Before the first rows of a piece, that of the row `from`.
template <class S>
int warm(int from) {
  return from == 0 ? S::kTop : S::kWarm;
}
// Whether neither the first activation of the stage nor any other one serves the piece.
template <class S>
bool dry(int row, int from) {
  return kRows * (row + 1) + S::kReach <= (from == 0 ? 0 : kRows * from - S::kReach);
}
// What the stages before the first rows cost, next to the others: the dry ones, a quarter (measured on an
// L4).
template <class S>
double ahead(int from) {
  double cost = 0.;
  for (int row = from - warm<S>(from); row < from; ++row) cost += dry<S>(row, from) ? .25 : 1.;
  return cost;
}

// --- Pieces ---

// Strips side by side, whose rows the same blocks make.
struct Group {
  int first = 0, strips = 0;
  double cost = 0.;  // of a row of stages
};
// The rows of stages of a group that a block makes.
struct Piece {
  int block, group, from, rows;
};

// The columns of `strips` strips in `groups` groups. Those on both sides of a group are lost, but for the
// sides of the image.
template <class S>
int columns(int strips, int groups) {
  return S::kSpan * strips - 2 * S::kReach * groups + 4;
}

template <class S>
std::vector<Group> grouped(int strips, int groups) {
  std::vector<Group> to(at(groups));
  int first = 0;
  for (int g = 0; g < groups; ++g) {
    const int many = strips / groups + (g < strips % groups ? 1 : 0),
              aside = (g == 0 ? 1 : 0) + (g + 1 == groups ? 1 : 0);
    to[at(g)] = {first, many, many + aside * (double{S::kAside} / S::kInside - 1.)};
    first += many;
  }
  return to;
}

// Each block takes the next rows, for a given cost at most. Nothing if this is less than a row.
template <class S>
std::vector<Piece> cut(const std::vector<Group>& groups, int down, double cost) {
  std::vector<Piece> to;
  int block = -1;
  double left = 0.;
  for (int g = 0; g < static_cast<int>(groups.size()); ++g) {
    const double each = groups[at(g)].cost;
    for (int from = 0; from < down;) {
      const double before = ahead<S>(from);
      const auto fit = [&] { return static_cast<int>(left / each - before + 1e-9); };
      if (fit() < 1) {
        ++block;
        left = cost;
        if (fit() < 1) return {};
      }
      const int rows = std::min(fit(), down - from);
      to.push_back({block, g, from, rows});
      left -= (rows + before) * each;
      from += rows;
    }
  }
  return to;
}

// Those that end first: by number of groups, then by cost.
template <class S>
struct Cut {
  std::vector<Group> groups;
  std::vector<Piece> pieces;
  double cost = 0.;
};
template <class S>
Cut<S> choose(int width, int down, int blocks, bool keeps) {
  Cut<S> best;
  for (int many = 1, strips = 1; many <= strips; ++many) {
    while (columns<S>(strips, many) < width) ++strips;
    if (!keeps && many < strips) continue;
    Cut<S> other{.groups = grouped<S>(strips, many), .pieces = {}, .cost = 0.};
    double low = 0.;
    for (const Group& g : other.groups) other.cost += g.cost * (down + S::kWarm);
    for (int i = 0; i < 40; ++i) {
      const double middle = .5 * (low + other.cost);
      const std::vector<Piece> pieces = cut<S>(other.groups, down, middle);
      (pieces.empty() || pieces.back().block >= blocks ? low : other.cost) = middle;
    }
    // As long with more groups: fewer columns to keep.
    if (!best.pieces.empty() && other.cost > best.cost + 1e-6) continue;
    other.pieces = cut<S>(other.groups, down, other.cost);
    best = std::move(other);
  }
  return best;
}

// --- Words ---

template <class S>
std::uint32_t word(int height, int width, const Piece& piece, int row, int x) {
  const int y = row * kRows;
  const bool idle = dry<S>(row, piece.from), rows = !idle && y > 0 && y + S::kReach + kRows < height;
  std::uint32_t to = static_cast<std::uint32_t>((x + 1) / 2) << kColumnAt |
                     static_cast<std::uint32_t>(row + kRowsAbove) << kRowAt | (idle ? kDry : 0U) |
                     (row >= piece.from ? kGives : 0U);
  for (int side = 0; side < 2; ++side)
    if (rows && x + S::kUnit * side > S::kReach && x + S::kUnit * (side + 1) < width) to |= kNoBorder << side;
  return to;
}

}  // namespace

template <class S>
Plan plan(int height, int width, int sms, bool keeps) {
  Plan to;
  std::vector<std::vector<std::uint32_t>> words;
  // Several blocks per SM when the stages of one do not fit.
  for (int blocks = sms; to.most == 0 || to.most > S::kWords; blocks += sms) {
    const Cut<S> best = choose<S>(width, (height + kRows - 1) / kRows, blocks, keeps);
    to = Plan();
    words.assign(at(best.pieces.back().block + 1), {});
    for (const Piece& piece : best.pieces) {
      const Group& group = best.groups[at(piece.group)];
      const int first = piece.from - warm<S>(piece.from), end = piece.from + piece.rows;
      while (group.strips > 1 && to.keep < end - first) to.keep *= 2;
      for (int i = 0; i < group.strips; ++i)
        for (int row = first; row < end; ++row) {
          std::uint32_t v = word<S>(height, width, piece, row,
                                    S::kSpan * (group.first + i) - 2 * S::kReach * piece.group - 1);
          if ((v & kDry) == 0) v |= (i > 0 ? kFollows : 0U) | (i + 1 < group.strips ? kLeaves : 0U);
          words[at(piece.block)].push_back(v);
        }
    }
    for (const auto& of : words) to.most = std::max(to.most, static_cast<int>(of.size()) + 3);
  }
  to.blocks = static_cast<int>(words.size());
  to.words.assign(words.size() * at(to.most), kOver);
  for (std::size_t i = 0; i < words.size(); ++i) {
    std::uint32_t* const here = to.words.data() + i * at(to.most);
    here[0] = static_cast<std::uint32_t>(words[i].size());
    std::copy(words[i].begin(), words[i].end(), here + 1);
    here[words[i].size() + 1] = kDry;
  }
  return to;
}

template Plan plan<Shape<16>>(int, int, int, bool);
template Plan plan<Shape<32>>(int, int, int, bool);
template Plan plan<Shape<16, kTuring>>(int, int, int, bool);
template Plan plan<Shape<32, kTuring>>(int, int, int, bool);

}  // namespace kirari::gpu::cuda::artcnn
