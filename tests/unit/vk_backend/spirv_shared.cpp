#include "spirv_shared.h"

#include <algorithm>
#include <numeric>
#include <set>
#include <utility>

namespace kirari::gpu::vk::test {
namespace {

constexpr std::uint32_t kMagic = 0x07230203;
constexpr std::uint64_t kMask = 0xFFFFFFFFULL;  // the evaluated constants are 32-bit uints
constexpr int kMaxDepth = 64;

// Instructions (spirv.h, version 1.6).
constexpr std::uint32_t kOpCapability = 17;
constexpr std::uint32_t kOpTypeBool = 20;
constexpr std::uint32_t kOpTypeInt = 21;
constexpr std::uint32_t kOpTypeFloat = 22;
constexpr std::uint32_t kOpTypeVector = 23;
constexpr std::uint32_t kOpTypeArray = 28;
constexpr std::uint32_t kOpTypeStruct = 30;
constexpr std::uint32_t kOpTypePointer = 32;
constexpr std::uint32_t kOpConstantTrue = 41;
constexpr std::uint32_t kOpConstantFalse = 42;
constexpr std::uint32_t kOpConstant = 43;
constexpr std::uint32_t kOpConstantComposite = 44;
constexpr std::uint32_t kOpSpecConstantTrue = 48;
constexpr std::uint32_t kOpSpecConstantFalse = 49;
constexpr std::uint32_t kOpSpecConstant = 50;
constexpr std::uint32_t kOpSpecConstantComposite = 51;
constexpr std::uint32_t kOpSpecConstantOp = 52;
constexpr std::uint32_t kOpVariable = 59;
constexpr std::uint32_t kOpAccessChain = 65;
constexpr std::uint32_t kOpInBoundsAccessChain = 66;
constexpr std::uint32_t kOpDecorate = 71;
constexpr std::uint32_t kOpBitcast = 124;
constexpr std::uint32_t kOpPhi = 245;
constexpr std::uint32_t kOpLoopMerge = 246;
constexpr std::uint32_t kOpBranchConditional = 250;
constexpr std::uint32_t kOpCooperativeMatrixLengthKHR = 4460;
constexpr std::uint32_t kDecorationSpecId = 1;
constexpr std::uint32_t kStorageWorkgroup = 4;
constexpr std::uint32_t kStoragePrivate = 6;
constexpr std::uint32_t kStorageFunction = 7;
constexpr std::uint32_t kLoopUnroll = 1;
constexpr std::uint32_t kCooperativeMatrixKHR = 6022;
// Operations of OpSpecConstantOp.
constexpr std::uint32_t kCompositeExtract = 81;
constexpr std::uint32_t kIAdd = 128;
constexpr std::uint32_t kISub = 130;
constexpr std::uint32_t kIMul = 132;
constexpr std::uint32_t kUDiv = 134;
constexpr std::uint32_t kUMod = 137;
constexpr std::uint32_t kLogicalEqual = 164;
constexpr std::uint32_t kLogicalNotEqual = 165;
constexpr std::uint32_t kLogicalOr = 166;
constexpr std::uint32_t kLogicalAnd = 167;
constexpr std::uint32_t kLogicalNot = 168;
constexpr std::uint32_t kSelect = 169;
constexpr std::uint32_t kIEqual = 170;
constexpr std::uint32_t kINotEqual = 171;
constexpr std::uint32_t kUGreaterThan = 172;
constexpr std::uint32_t kUGreaterThanEqual = 174;
constexpr std::uint32_t kULessThan = 176;
constexpr std::uint32_t kULessThanEqual = 178;
constexpr std::uint32_t kSLessThanEqual = 179;
constexpr std::uint32_t kShiftRightLogical = 194;
constexpr std::uint32_t kShiftLeftLogical = 196;
constexpr std::uint32_t kBitwiseOr = 197;
constexpr std::uint32_t kBitwiseAnd = 199;

struct Module {
  std::map<std::uint32_t, std::vector<std::uint32_t>> defs;  // identifier → its instruction
  std::map<std::uint32_t, std::uint32_t> spec_ids;           // constant → SpecId
  std::vector<std::uint32_t> shared;                         // pointer types of the Workgroup variables
};

std::uint32_t opcode(const std::vector<std::uint32_t>& w) {
  return w[0] & 0xFFFFU;
}

// The identifier that the instruction defines: first for a type, after the result type otherwise.
std::optional<std::uint32_t> result_id(std::uint32_t op, std::span<const std::uint32_t> w) {
  if (op >= kOpTypeBool && op <= kOpTypePointer && w.size() >= 2) return w[1];
  if (op >= kOpConstantTrue && op <= kOpSpecConstantOp && w.size() >= 3) return w[2];
  return std::nullopt;
}

// Each instruction in turn; false: unreadable module.
template <typename Visit>
bool each_instruction(std::span<const std::uint32_t> words, Visit visit) {
  if (words.size() < 5 || words[0] != kMagic) return false;
  for (std::size_t at = 5; at < words.size();) {
    const std::uint32_t count = words[at] >> 16U;
    if (count == 0 || at + count > words.size()) return false;
    visit(words[at] & 0xFFFFU, words.subspan(at, count));
    at += count;
  }
  return true;
}

std::optional<Module> parse(std::span<const std::uint32_t> words) {
  Module m;
  const bool read = each_instruction(words, [&](std::uint32_t op, std::span<const std::uint32_t> w) {
    if (op == kOpDecorate && w.size() >= 4 && w[2] == kDecorationSpecId) m.spec_ids[w[1]] = w[3];
    if (op == kOpVariable && w.size() >= 4 && w[3] == kStorageWorkgroup) m.shared.push_back(w[1]);
    if (const auto id = result_id(op, w)) m.defs[*id] = std::vector<std::uint32_t>(w.begin(), w.end());
  });
  return read ? std::optional(std::move(m)) : std::nullopt;
}

class Evaluator {
 public:
  Evaluator(const Module& m, const std::map<std::uint32_t, std::uint32_t>& constants)
      : m_(m), constants_(constants) {}

  std::optional<std::uint64_t> value(std::uint32_t id, int depth = 0) const {
    const auto found = m_.defs.find(id);
    if (depth > kMaxDepth || found == m_.defs.end()) return std::nullopt;
    const std::vector<std::uint32_t>& w = found->second;
    switch (opcode(w)) {
      case kOpConstant:
        return w.size() >= 4 ? std::optional<std::uint64_t>(w[3]) : std::nullopt;
      case kOpConstantTrue:
        return 1;
      case kOpConstantFalse:
        return 0;
      case kOpSpecConstant:
        return w.size() >= 4 ? std::optional<std::uint64_t>(spec(id, w[3])) : std::nullopt;
      case kOpSpecConstantTrue:
        return spec(id, 1) != 0 ? 1 : 0;
      case kOpSpecConstantFalse:
        return spec(id, 0) != 0 ? 1 : 0;
      case kOpSpecConstantOp:
        return operation(w, depth + 1);
      default:
        return std::nullopt;
    }
  }

  std::optional<std::uint64_t> type_bytes(std::uint32_t type, int depth = 0) const {
    const auto found = m_.defs.find(type);
    if (depth > kMaxDepth || found == m_.defs.end()) return std::nullopt;
    const std::vector<std::uint32_t>& w = found->second;
    const std::uint32_t op = opcode(w);
    if ((op == kOpTypeInt || op == kOpTypeFloat) && w.size() >= 3) return w[2] / 8;
    if (op == kOpTypeVector && w.size() >= 4) {
      const auto e = type_bytes(w[2], depth + 1);
      return e ? std::optional<std::uint64_t>(*e * w[3]) : std::nullopt;
    }
    if (op == kOpTypeArray && w.size() >= 4) {
      const auto e = type_bytes(w[2], depth + 1);
      const auto n = value(w[3]);
      return e && n ? std::optional<std::uint64_t>(*e * *n) : std::nullopt;
    }
    if (op == kOpTypeStruct) {
      std::uint64_t sum = 0;
      for (std::size_t k = 2; k < w.size(); ++k) {
        const auto e = type_bytes(w[k], depth + 1);
        if (!e) return std::nullopt;
        sum += *e;
      }
      return sum;
    }
    return std::nullopt;
  }

 private:
  std::uint64_t spec(std::uint32_t id, std::uint64_t fallback) const {
    const auto sid = m_.spec_ids.find(id);
    if (sid == m_.spec_ids.end()) return fallback;
    const auto given = constants_.find(sid->second);
    return given == constants_.end() ? fallback : given->second;
  }

  // Constituent index of a composite constant (gl_WorkGroupSize).
  std::optional<std::uint64_t> extract(std::uint32_t composite, std::uint32_t index, int depth) const {
    const auto found = m_.defs.find(composite);
    if (found == m_.defs.end()) return std::nullopt;
    const std::vector<std::uint32_t>& c = found->second;
    const std::uint32_t op = opcode(c);
    if ((op != kOpConstantComposite && op != kOpSpecConstantComposite) || 3 + index >= c.size())
      return std::nullopt;
    return value(c[3 + index], depth);
  }

  std::optional<std::uint64_t> operation(const std::vector<std::uint32_t>& w, int depth) const {
    if (w.size() < 5) return std::nullopt;
    const std::uint32_t op = w[3];
    if (op == kCompositeExtract) return w.size() >= 6 ? extract(w[4], w[5], depth) : std::nullopt;
    const auto a = value(w[4], depth);
    if (!a) return std::nullopt;
    if (op == kLogicalNot) return *a == 0 ? 1 : 0;
    if (w.size() < 6) return std::nullopt;
    const auto b = value(w[5], depth);
    if (!b) return std::nullopt;
    if (op == kSelect) {
      if (w.size() < 7) return std::nullopt;
      return *a != 0 ? b : value(w[6], depth);
    }
    return binary(op, *a, *b);
  }

  static std::optional<std::uint64_t> binary(std::uint32_t op, std::uint64_t a, std::uint64_t b) {
    switch (op) {
      case kIAdd:
        return (a + b) & kMask;
      case kISub:
        return (a - b) & kMask;
      case kIMul:
        return (a * b) & kMask;
      case kUDiv:
        return b == 0 ? std::nullopt : std::optional<std::uint64_t>(a / b);
      case kUMod:
        return b == 0 ? std::nullopt : std::optional<std::uint64_t>(a % b);
      case kIEqual:
      case kLogicalEqual:
        return a == b ? 1 : 0;
      case kINotEqual:
      case kLogicalNotEqual:
        return a != b ? 1 : 0;
      case kUGreaterThan:
        return a > b ? 1 : 0;
      case kUGreaterThanEqual:
        return a >= b ? 1 : 0;
      case kULessThan:
        return a < b ? 1 : 0;
      case kULessThanEqual:
        return a <= b ? 1 : 0;
      case kLogicalOr:
        return (a != 0 || b != 0) ? 1 : 0;
      case kLogicalAnd:
        return (a != 0 && b != 0) ? 1 : 0;
      case kShiftRightLogical:
        return b < 32 ? std::optional<std::uint64_t>(a >> b) : std::nullopt;
      case kShiftLeftLogical:
        return b < 32 ? std::optional<std::uint64_t>((a << b) & kMask) : std::nullopt;
      case kBitwiseOr:
        return a | b;
      case kBitwiseAnd:
        return a & b;
      default:
        return std::nullopt;
    }
  }

  const Module& m_;
  const std::map<std::uint32_t, std::uint32_t>& constants_;
};

// Reads the loops of a module in its order: how many of those to unroll turn a number of times that depends
// on something else than its constants (the values of its specialization included).
class LoopBounds {
 public:
  void visit(std::uint32_t op, std::span<const std::uint32_t> w) {
    if (op == kOpLoopMerge && w.size() >= 4) {
      loop_ = (w[3] & kLoopUnroll) != 0 ? std::optional(Loop{.end = w[1], .next = w[2]}) : std::nullopt;
    } else if (op == kOpBranchConditional && w.size() >= 4 && loop_) {  // the first one: that of its test
      const bool leaves = w[2] == loop_->end || w[3] == loop_->end;
      if (!leaves || !fixed(w[1])) ++moving_;
      loop_.reset();
    } else if (constant(op, w)) {
      constants_.insert(w[2]);
    } else if (w.size() >= 5 && (op == kIAdd || op == kISub || op == kOpPhi || comparison(op))) {
      defs_[w[2]] = std::vector<std::uint32_t>(w.begin(), w.end());
    }
  }

  bool holds(std::uint32_t id) const { return constants_.contains(id); }
  int moving() const { return moving_; }

 private:
  struct Loop {
    std::uint32_t end = 0;   // the block after it
    std::uint32_t next = 0;  // the block that goes to the next turn
  };

  static bool comparison(std::uint32_t op) { return op >= kIEqual && op <= kSLessThanEqual; }

  bool constant(std::uint32_t op, std::span<const std::uint32_t> w) const {
    if (op >= kOpConstantTrue && op <= kOpSpecConstantOp && w.size() >= 3) return true;
    if (op == kOpCooperativeMatrixLengthKHR && w.size() >= 4) return true;
    return op == kOpBitcast && w.size() >= 4 && holds(w[3]);
  }

  // The test compares a counter with a constant, and the counter starts from one.
  bool fixed(std::uint32_t test) const {
    const auto found = defs_.find(test);
    if (found == defs_.end() || !comparison(opcode(found->second))) return false;
    const std::uint32_t a = found->second[3];
    const std::uint32_t b = found->second[4];
    return holds(a) != holds(b) && starts_fixed(holds(a) ? b : a);
  }

  bool starts_fixed(std::uint32_t counter) const {
    auto found = defs_.find(counter);
    if (found != defs_.end() && opcode(found->second) != kOpPhi)  // i + 1 < N
      found = defs_.find(holds(found->second[3]) ? found->second[4] : found->second[3]);
    if (found == defs_.end() || opcode(found->second) != kOpPhi) return true;  // read from a variable
    const std::vector<std::uint32_t>& from = found->second;  // then [value][block it comes from]
    for (std::size_t k = 3; k + 1 < from.size(); k += 2)
      if (from[k + 1] != loop_->next && !holds(from[k])) return false;
    return true;
  }

  std::set<std::uint32_t> constants_;
  std::map<std::uint32_t, std::vector<std::uint32_t>> defs_;
  std::optional<Loop> loop_;
  int moving_ = 0;
};

}  // namespace

std::optional<std::uint64_t> spirv_shared_bytes(std::span<const std::uint32_t> words,
                                                const std::map<std::uint32_t, std::uint32_t>& constants) {
  const auto sizes = spirv_shared_sizes(words, constants);
  if (!sizes) return std::nullopt;
  return std::accumulate(sizes->begin(), sizes->end(), std::uint64_t{0});
}

std::optional<std::vector<std::uint64_t>> spirv_shared_sizes(
    std::span<const std::uint32_t> words, const std::map<std::uint32_t, std::uint32_t>& constants) {
  const std::optional<Module> m = parse(words);
  if (!m) return std::nullopt;
  const Evaluator eval(*m, constants);
  std::vector<std::uint64_t> sizes;
  for (const std::uint32_t pointer : m->shared) {
    const auto found = m->defs.find(pointer);
    if (found == m->defs.end() || opcode(found->second) != kOpTypePointer || found->second.size() < 4)
      return std::nullopt;
    const auto bytes = eval.type_bytes(found->second[3]);
    if (!bytes) return std::nullopt;
    sizes.push_back(*bytes);
  }
  return sizes;
}

bool spirv_uses_matrices(std::span<const std::uint32_t> words) {
  for (std::size_t at = 5; at + 1 < words.size() && (words[at] & 0xFFFFU) == kOpCapability;
       at += words[at] >> 16U) {
    if (words[at + 1] == kCooperativeMatrixKHR) return true;
    if (words[at] >> 16U == 0) return false;
  }
  return false;
}

std::map<std::uint32_t, std::uint32_t> spec_constants(std::span<const std::uint32_t> constants) {
  std::map<std::uint32_t, std::uint32_t> out;
  for (std::size_t i = 0; i < constants.size(); ++i) out[static_cast<std::uint32_t>(i)] = constants[i];
  return out;
}

std::optional<LeftToDriver> spirv_left_to_driver(std::span<const std::uint32_t> words) {
  LoopBounds bounds;
  std::set<std::uint32_t> variables;
  LeftToDriver left;
  const bool read = each_instruction(words, [&](std::uint32_t op, std::span<const std::uint32_t> w) {
    bounds.visit(op, w);
    if (op == kOpVariable && w.size() >= 4 && (w[3] == kStoragePrivate || w[3] == kStorageFunction))
      variables.insert(w[2]);
    if (op == kOpLoopMerge && w.size() >= 4 && (w[3] & kLoopUnroll) != 0) ++left.loops;
    if ((op == kOpAccessChain || op == kOpInBoundsAccessChain) && w.size() >= 5 && variables.contains(w[3]) &&
        !std::ranges::all_of(w.subspan(4), [&](std::uint32_t id) { return bounds.holds(id); }))
      ++left.places;
  });
  left.moving_loops = bounds.moving();
  return read ? std::optional(left) : std::nullopt;
}

}  // namespace kirari::gpu::vk::test
