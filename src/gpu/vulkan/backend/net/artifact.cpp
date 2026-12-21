// The Vulkan engine's artifact: serialization, check and reading back; the contract is in artifact.h.
#include "gpu/vulkan/backend/net/artifact.h"

#include <array>
#include <bit>
#include <cstring>
#include <format>
#include <type_traits>
#include <utility>
#include <variant>

#include "core/xxh64.h"

namespace kirari::gpu::vk::net {
namespace {

constexpr std::array<char, 8> kMagic{'A', 'J', 'P', 'V', 'K', 'N', 'E', 'T'};

// A vector of numbers (the weights in float, the integers of the values) whose bytes in memory are already
// those of the format: on a little-endian host, it is written and read in one block. Same format, 22.5 MB of
// weights for DistilDRBA read without one call per float.
template <class T>
constexpr bool kBlockCopy = std::endian::native == std::endian::little &&
                            (std::is_same_v<T, float> || (std::is_integral_v<T> && !std::is_same_v<T, bool>));

// --- Binary writing and reading ---

// Little-endian writing: integers, floats (bits), enumerations and booleans on one byte, strings and vectors
// preceded by their size on 64 bits.
class Writer {
 public:
  template <class T>
  void operator()(const T& value) {
    if constexpr (std::is_same_v<T, bool>) {
      raw(std::uint8_t{value ? std::uint8_t{1} : std::uint8_t{0}});
    } else if constexpr (std::is_enum_v<T>) {
      raw(static_cast<std::uint8_t>(value));
    } else if constexpr (std::is_same_v<T, float>) {
      raw(std::bit_cast<std::uint32_t>(value));
    } else if constexpr (std::is_integral_v<T>) {
      raw(value);
    } else if constexpr (std::is_same_v<T, std::string>) {
      raw(static_cast<std::uint64_t>(value.size()));
      const auto* chars = reinterpret_cast<const std::byte*>(value.data());
      out_.insert(out_.end(), chars, chars + value.size());
    } else {
      fields(*this, value);
    }
  }

  template <class T>
  void operator()(const std::vector<T>& values) {
    raw(static_cast<std::uint64_t>(values.size()));
    if constexpr (kBlockCopy<T>) {
      const auto* first = reinterpret_cast<const std::byte*>(values.data());
      out_.insert(out_.end(), first, first + values.size() * sizeof(T));
    } else {
      for (const T& v : values) (*this)(v);
    }
  }

  template <class T, std::size_t N>
  void operator()(const std::array<T, N>& values) {
    for (const T& v : values) (*this)(v);
  }

  std::vector<std::byte> take() { return std::move(out_); }
  std::vector<std::byte>& bytes() { return out_; }

 private:
  template <class T>
  void raw(T value) {
    for (std::size_t k = 0; k < sizeof(T); ++k) {
      out_.push_back(static_cast<std::byte>((static_cast<std::uint64_t>(value) >> (8 * k)) & 0xFFU));
    }
  }

  std::vector<std::byte> out_;
};

// Symmetric reading; the first read outside the bytes, or an enumeration outside its bound, stops everything
// (failed()).
class Reader {
 public:
  explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

  template <class T>
  void operator()(T& value) {
    if constexpr (std::is_same_v<T, bool>) {
      value = raw<std::uint8_t>() != 0;
    } else if constexpr (std::is_enum_v<T>) {
      value = static_cast<T>(raw<std::uint8_t>());
    } else if constexpr (std::is_same_v<T, float>) {
      value = std::bit_cast<float>(raw<std::uint32_t>());
    } else if constexpr (std::is_integral_v<T>) {
      value = raw<T>();
    } else if constexpr (std::is_same_v<T, std::string>) {
      const std::uint64_t size = count(1);
      if (failed_) return;
      value.assign(reinterpret_cast<const char*>(bytes_.data() + at_), size);
      at_ += size;
    } else {
      fields(*this, value);
    }
  }

  template <class T>
  void operator()(std::vector<T>& values) {
    const std::uint64_t size = count(kBlockCopy<T> ? sizeof(T) : 1);
    values.clear();
    if (failed_) return;
    values.resize(size);
    if constexpr (kBlockCopy<T>) {
      if (size > 0) std::memcpy(values.data(), bytes_.data() + at_, size * sizeof(T));
      at_ += size * sizeof(T);
    } else {
      for (T& v : values) (*this)(v);
    }
  }

  template <class T, std::size_t N>
  void operator()(std::array<T, N>& values) {
    for (T& v : values) (*this)(v);
  }

  void fail() { failed_ = true; }
  bool failed() const { return failed_; }
  bool done() const { return at_ == bytes_.size(); }

 private:
  template <class T>
  T raw() {
    if (failed_ || bytes_.size() - at_ < sizeof(T)) {
      failed_ = true;
      return T{};
    }
    std::uint64_t v = 0;
    for (std::size_t k = 0; k < sizeof(T); ++k)
      v |= std::to_integer<std::uint64_t>(bytes_[at_ + k]) << (8 * k);
    at_ += sizeof(T);
    return static_cast<T>(v);
  }

  // A vector or string size: each element takes at least one byte.
  std::uint64_t count(std::uint64_t min_element) {
    const auto size = raw<std::uint64_t>();
    if (failed_ || size > (bytes_.size() - at_) / min_element) {
      failed_ = true;
      return 0;
    }
    return size;
  }

  std::span<const std::byte> bytes_;
  std::size_t at_ = 0;
  bool failed_ = false;
};

// --- Fields of values, tensors and epilogues ---

// Fields of each structure, in order: the same function writes and reads.
template <class Ar, class S>
void fields(Ar& ar, S& v)
  requires std::is_same_v<std::remove_const_t<S>, lower::Value>
{
  ar(v.type);
  ar(v.dims);
  ar(v.f);
  ar(v.i);
}

template <class Ar, class S>
void fields(Ar& ar, S& t)
  requires std::is_same_v<std::remove_const_t<S>, lower::Tensor>
{
  ar(t.name);
  ar(t.kind);
  ar(t.type);
  ar(t.dims);
  ar(t.known);
  ar(t.value);
  ar(t.layout);
}

template <class Ar, class S>
void fields(Ar& ar, S& e)
  requires std::is_same_v<std::remove_const_t<S>, lower::Epilogue>
{
  ar(e.residual);
  ar(e.act);
  ar(e.alpha);
  ar(e.lo);
  ar(e.hi);
  ar(e.gate);
  ar(e.space);
  ar(e.space_mode);
}

// Attributes: each alternative of lower::Attrs.
template <class Ar, class S>
void attr_fields(Ar& ar, S& a) {
  using A = std::remove_const_t<S>;
  if constexpr (std::is_same_v<A, lower::ConvAttrs>) {
    ar(a.kernel), ar(a.strides), ar(a.dilations), ar(a.pads), ar(a.auto_pad), ar(a.group), ar(a.epilogue),
        ar(a.in_quant), ar(a.out_quant);
  } else if constexpr (std::is_same_v<A, lower::ConvTransposeAttrs>) {
    ar(a.kernel), ar(a.strides), ar(a.dilations), ar(a.pads), ar(a.output_padding), ar(a.output_shape);
    ar(a.auto_pad), ar(a.group);
  } else if constexpr (std::is_same_v<A, lower::LeakyReluAttrs>) {
    ar(a.alpha);
  } else if constexpr (std::is_same_v<A, lower::AxisAttrs>) {
    ar(a.axis);
  } else if constexpr (std::is_same_v<A, lower::SplitAttrs>) {
    ar(a.axis), ar(a.num_outputs);
  } else if constexpr (std::is_same_v<A, lower::ReshapeAttrs>) {
    ar(a.allowzero);
  } else if constexpr (std::is_same_v<A, lower::TransposeAttrs>) {
    ar(a.perm);
  } else if constexpr (std::is_same_v<A, lower::ShapeAttrs>) {
    ar(a.start), ar(a.end);
  } else if constexpr (std::is_same_v<A, lower::CastAttrs>) {
    ar(a.to);
  } else if constexpr (std::is_same_v<A, lower::ModAttrs>) {
    ar(a.fmod);
  } else if constexpr (std::is_same_v<A, lower::BlockAttrs>) {
    ar(a.blocksize), ar(a.mode);
  } else if constexpr (std::is_same_v<A, lower::PadAttrs>) {
    ar(a.mode);
  } else if constexpr (std::is_same_v<A, lower::ResizeAttrs>) {
    ar(a.mode), ar(a.coord), ar(a.nearest), ar(a.axes);
  } else if constexpr (std::is_same_v<A, lower::GridSampleAttrs>) {
    ar(a.mode), ar(a.padding), ar(a.align_corners), ar(a.grid_nchw);
  } else if constexpr (std::is_same_v<A, lower::ReduceAttrs>) {
    ar(a.keepdims), ar(a.noop_with_empty_axes);
  } else if constexpr (std::is_same_v<A, lower::PoolAttrs>) {
    ar(a.kernel), ar(a.strides), ar(a.pads), ar(a.auto_pad), ar(a.count_include_pad);
  } else if constexpr (std::is_same_v<A, lower::CumSumAttrs>) {
    ar(a.exclusive), ar(a.reverse);
  } else if constexpr (std::is_same_v<A, lower::FillAttrs>) {
    ar(a.type), ar(a.f), ar(a.i);
  } else if constexpr (std::is_same_v<A, lower::NormAttrs>) {
    ar(a.axis), ar(a.epsilon);
  } else if constexpr (std::is_same_v<A, lower::LumaChromaAttrs>) {
    ar(a.luma), ar(a.lo), ar(a.hi), ar(a.out_lo), ar(a.out_hi);
  }
}

template <std::size_t... I>
bool emplace_attrs(lower::Attrs& attrs, std::size_t index, std::index_sequence<I...> /*unused*/) {
  return ((index == I ? (attrs.emplace<I>(), true) : false) || ...);
}

void attrs_io(Writer& ar, const lower::Attrs& attrs) {
  ar(static_cast<std::uint8_t>(attrs.index()));
  std::visit([&](const auto& a) { attr_fields(ar, a); }, attrs);
}

void attrs_io(Reader& ar, lower::Attrs& attrs) {
  std::uint8_t index = 0;
  ar(index);
  if (!emplace_attrs(attrs, index, std::make_index_sequence<std::variant_size_v<lower::Attrs>>{})) {
    ar.fail();
    return;
  }
  std::visit([&](auto& a) { attr_fields(ar, a); }, attrs);
}

// --- Fields of the graph and the program ---

template <class Ar, class S>
void fields(Ar& ar, S& n)
  requires std::is_same_v<std::remove_const_t<S>, lower::Node>
{
  ar(n.name);
  ar(n.op);
  attrs_io(ar, n.attrs);
  ar(n.inputs);
  ar(n.outputs);
}

template <class Ar, class S>
void fields(Ar& ar, S& g)
  requires std::is_same_v<std::remove_const_t<S>, lower::Graph>
{
  ar(g.tensors);
  ar(g.nodes);
  ar(g.inputs);
  ar(g.outputs);
  ar(g.opset);
}

template <class Ar, class S>
void fields(Ar& ar, S& c)
  requires std::is_same_v<std::remove_const_t<S>, KernelChoice>
{
  ar(c.variant);
  ar(c.tuning);
}

template <class Ar, class S>
void fields(Ar& ar, S& b)
  requires std::is_same_v<std::remove_const_t<S>, Binding>
{
  ar(b.kind);
  ar(b.index);
}

template <class Ar, class S>
void fields(Ar& ar, S& d)
  requires std::is_same_v<std::remove_const_t<S>, Dispatch>
{
  ar(d.node);
  ar(d.shader);
  ar(d.constants);
  ar(d.bindings);
  ar(d.push);
  ar(d.groups);
  ar(d.subgroup);
}

template <class Ar, class S>
void fields(Ar& ar, S& h)
  requires std::is_same_v<std::remove_const_t<S>, ShaderHash>
{
  ar(h.shader);
  ar(h.hash);
}

template <class Ar, class S>
void fields(Ar& ar, S& n)
  requires std::is_same_v<std::remove_const_t<S>, PrecisionNotice>
{
  ar(n.layers);
  ar(n.loss_measured);
  ar(n.loss_db);
  ar(n.gain_measured);
  ar(n.gain_percent);
  ar(n.gain_from_table);
  ar(n.half_storage);
}

template <class Ar, class S>
void fields(Ar& ar, S& a)
  requires std::is_same_v<std::remove_const_t<S>, ArtifactData>
{
  ar(a.lowering);
  ar(a.model_id);
  ar(a.model_sha256);
  ar(a.device_key);
  ar(a.fp16);
  ar(a.strict);
  ar(a.half_storage);
  ar(a.graph);
  ar(a.choices);
  ar(a.dispatches);
  ar(a.shaders);
  ar(a.notice);
}

// The enumerations that choose a code path on the host stay within their bounds (the last value of each):
// tensor kind, type and layout, operation, fill type, binding kind. The others (activation, padding, resize,
// grid, block and pad modes…) only become shader constants; a file whose xxHash64 sum holds carries what
// the build wrote.
bool host_enums_valid(const ArtifactData& a) {
  for (const lower::Tensor& t : a.graph.tensors) {
    if (t.kind > lower::TensorKind::Activation || t.type > lower::DataType::I64 ||
        t.layout > lower::Layout::Nhwc16 || t.value.type > lower::DataType::I64) {
      return false;
    }
  }
  for (const lower::Node& n : a.graph.nodes) {
    if (n.op > lower::kLastOpKind) return false;
    const auto* fill = std::get_if<lower::FillAttrs>(&n.attrs);
    if (fill != nullptr && fill->type > lower::DataType::I64) return false;
  }
  for (const Dispatch& d : a.dispatches) {
    for (const Binding& b : d.bindings) {
      if (b.kind > BindingKind::Scratch) return false;
    }
  }
  return true;
}

}  // namespace

// --- Hashes, serialization ---

std::uint64_t fnv1a(std::span<const std::byte> bytes, std::uint64_t hash) {
  for (const std::byte b : bytes) {
    hash ^= std::to_integer<std::uint64_t>(b);
    hash *= 0x100000001B3ULL;
  }
  return hash;
}

std::uint64_t spirv_hash(std::span<const std::uint32_t> words) {
  return fnv1a(std::as_bytes(words));
}

std::vector<std::byte> serialize(const ArtifactData& data) {
  Writer w;
  for (const char c : kMagic) w(static_cast<std::uint8_t>(c));
  w(kArtifactVersion);
  w(data);
  const std::uint64_t sum = core::xxh64(w.bytes());
  w(sum);
  return w.take();
}

std::optional<ArtifactStamp> read_stamp(std::span<const std::byte> head) {
  Reader reader(head);
  for (const char c : kMagic) {
    std::uint8_t got = 0;
    reader(got);
    if (reader.failed() || got != static_cast<std::uint8_t>(c)) return std::nullopt;
  }
  ArtifactStamp stamp;
  reader(stamp.version);
  if (reader.failed()) return std::nullopt;
  if (stamp.version != kArtifactVersion) return stamp;
  std::string model_id;
  std::string model_sha256;
  reader(stamp.lowering);
  reader(model_id);
  reader(model_sha256);
  reader(stamp.device_key);
  if (reader.failed()) return std::nullopt;
  return stamp;
}

std::expected<ArtifactData, Refusal> deserialize(std::span<const std::byte> bytes) {
  constexpr std::size_t kHeader = kMagic.size() + 4;
  if (bytes.size() < kHeader + 8) {
    return std::unexpected(
        Refusal{RefusalCode::CacheIo, std::format("artifact of {} B, truncated", bytes.size())});
  }
  Reader header(bytes.first(kHeader));
  for (const char c : kMagic) {
    std::uint8_t got = 0;
    header(got);
    if (got != static_cast<std::uint8_t>(c)) {
      return std::unexpected(Refusal{RefusalCode::FormatVersion, "not a Vulkan engine artifact"});
    }
  }
  std::uint32_t version = 0;
  header(version);
  if (version != kArtifactVersion) {
    return std::unexpected(
        Refusal{RefusalCode::FormatVersion,
                std::format("artifact in format {}, {} expected", version, kArtifactVersion)});
  }
  const std::span<const std::byte> body = bytes.first(bytes.size() - 8);
  Reader tail(bytes.last(8));
  std::uint64_t sum = 0;
  tail(sum);
  if (sum != core::xxh64(body))
    return std::unexpected(Refusal{RefusalCode::HashMismatch, "wrong artifact checksum"});
  Reader reader(body.subspan(kHeader));
  ArtifactData data;
  reader(data);
  if (reader.failed() || !reader.done() || !host_enums_valid(data)) {
    return std::unexpected(
        Refusal{RefusalCode::CacheIo, "artifact unreadable: field truncated or out of bounds"});
  }
  return data;
}

}  // namespace kirari::gpu::vk::net
