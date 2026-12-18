// Minimal EBML reading: header, segment, SeekHead and Chapters, nothing else. Each size is bounded by its
// parent and by the file size; a wrong byte returns a simple layout, never a refusal. Element IDs: RFC 8794
// (EBML) and RFC 9559 (Matroska).
#include "media/mkv_chapters.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <optional>
#include <vector>

namespace kirari::media {
namespace {

// --- IDs and bounds ---

constexpr std::uint32_t kEbml = 0x1A45DFA3;
constexpr std::uint32_t kSegment = 0x18538067;
constexpr std::uint32_t kSeekHead = 0x114D9B74;
constexpr std::uint32_t kSeek = 0x4DBB;
constexpr std::uint32_t kSeekId = 0x53AB;
constexpr std::uint32_t kSeekPosition = 0x53AC;
constexpr std::uint32_t kCluster = 0x1F43B675;
constexpr std::uint32_t kChapters = 0x1043A770;
constexpr std::uint32_t kEditionEntry = 0x45B9;
constexpr std::uint32_t kEditionFlagOrdered = 0x45DD;
constexpr std::uint32_t kChapterAtom = 0xB6;
constexpr std::uint32_t kChapterSegmentUid = 0x6E67;
constexpr std::uint32_t kChapterSegmentEditionUid = 0x6EBC;
constexpr std::uint32_t kEditionFlagDefault = 0x45DB;
constexpr std::uint32_t kChapterTimeStart = 0x91;
constexpr std::uint32_t kChapterTimeEnd = 0x92;
constexpr std::uint32_t kChapterFlagEnabled = 0x4598;
constexpr std::uint64_t kNsPerUs = 1000;
constexpr std::size_t kMaxParts = 1024;
constexpr std::uint64_t kUnknownSize = ~std::uint64_t{0};
constexpr std::uint64_t kMaxChaptersBytes = std::uint64_t{16} << 20U;  // well beyond a thousand chapters
constexpr int kMaxTopElements = 64;                                    // before the first Cluster

// --- EBML elements ---

// An element header: ID (marker included), data size, where the data starts.
struct Element {
  std::uint32_t id = 0;
  std::uint64_t size = 0;
  std::uint64_t data = 0;
};

// Reads a variable-length integer; `keep_marker` for an ID. std::nullopt on an invalid byte.
template <class Read>
std::optional<std::uint64_t> vint(Read& read, bool keep_marker, int& length) {
  const std::optional<std::uint8_t> first = read();
  if (!first || *first == 0) return std::nullopt;
  length = 1;
  while ((*first & (0x80U >> (length - 1))) == 0) ++length;
  if (length > 8 || (keep_marker && length > 4)) return std::nullopt;
  std::uint64_t value = keep_marker ? *first : (*first & (0xFFU >> length));
  bool all_ones = value == (0xFFU >> length);
  for (int i = 1; i < length; ++i) {
    const std::optional<std::uint8_t> next = read();
    if (!next) return std::nullopt;
    value = (value << 8U) | *next;
    all_ones = all_ones && *next == 0xFF;
  }
  return !keep_marker && all_ones ? kUnknownSize : value;
}

class File {
 public:
  explicit File(ByteSource& source) : source_(source), size_(source.size()) {}
  std::uint64_t size() const { return size_; }

  std::optional<Element> element(std::uint64_t at) {
    // A header fits in 12 bytes at most (4-byte ID, 8-byte size): a single read.
    std::array<std::uint8_t, 12> head{};
    if (at >= size_) return std::nullopt;
    const std::size_t count = static_cast<std::size_t>(std::min<std::uint64_t>(head.size(), size_ - at));
    if (!source_.read(at, std::span(head).first(count))) return std::nullopt;
    std::size_t used = 0;
    const auto read = [&]() -> std::optional<std::uint8_t> {
      if (used >= count) return std::nullopt;
      return head[used++];
    };
    int id_length = 0;
    int size_length = 0;
    const auto id = vint(read, true, id_length);
    if (!id) return std::nullopt;
    const auto size = vint(read, false, size_length);
    if (!size) return std::nullopt;
    const std::uint64_t data = at + static_cast<std::uint64_t>(id_length + size_length);
    if (*size != kUnknownSize && (data > size_ || *size > size_ - data)) return std::nullopt;
    return Element{.id = static_cast<std::uint32_t>(*id), .size = *size, .data = data};
  }

  std::optional<std::vector<std::uint8_t>> bytes(const Element& e) {
    if (e.size == kUnknownSize || e.size > kMaxChaptersBytes) return std::nullopt;
    std::vector<std::uint8_t> out(e.size);
    if (!source_.read(e.data, out)) return std::nullopt;
    return out;
  }

 private:
  ByteSource& source_;
  std::uint64_t size_ = 0;
};

// A file read through std::ifstream: for tests and tools, with no possible interruption.
class StreamSource final : public ByteSource {
 public:
  explicit StreamSource(const std::filesystem::path& path) : in_(path, std::ios::binary) {
    in_.seekg(0, std::ios::end);
    size_ = in_ ? static_cast<std::uint64_t>(in_.tellg()) : 0;
  }
  std::uint64_t size() override { return size_; }
  bool read(std::uint64_t offset, std::span<std::uint8_t> out) override {
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(offset));
    return static_cast<bool>(
        in_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size())));
  }

 private:
  std::ifstream in_;
  std::uint64_t size_ = 0;
};

// The elements of a block already read into memory, one by one.
class Block {
 public:
  explicit Block(const std::vector<std::uint8_t>& bytes, std::size_t from = 0, std::size_t to = 0)
      : bytes_(bytes), at_(from), end_(to == 0 ? bytes.size() : to) {}

  std::optional<Element> next() {
    if (at_ >= end_) return std::nullopt;
    const auto read = [this]() -> std::optional<std::uint8_t> {
      if (at_ >= end_) return std::nullopt;
      return bytes_[at_++];
    };
    int id_length = 0;
    int size_length = 0;
    const auto id = vint(read, true, id_length);
    const auto size = id ? vint(read, false, size_length) : std::nullopt;
    if (!size || *size == kUnknownSize || *size > end_ - at_) return std::nullopt;
    const Element e{.id = static_cast<std::uint32_t>(*id), .size = *size, .data = at_};
    at_ += static_cast<std::size_t>(*size);
    return e;
  }
  std::uint64_t uint(const Element& e) const {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < e.size && i < 8; ++i) value = (value << 8U) | bytes_[e.data + i];
    return value;
  }
  Block inside(const Element& e) const {
    return Block(bytes_, static_cast<std::size_t>(e.data), static_cast<std::size_t>(e.data + e.size));
  }

 private:
  const std::vector<std::uint8_t>& bytes_;
  std::size_t at_;
  std::size_t end_;
};

// --- Editions and chapters ---

void read_atom(Block atom, ChapterLayout& layout, int depth) {
  while (const auto e = atom.next()) {
    if (e->id == kChapterSegmentUid || e->id == kChapterSegmentEditionUid) layout.linked = true;
    if (e->id == kChapterAtom && depth < 8) read_atom(atom.inside(*e), layout, depth + 1);
  }
}

// The parts of a chapter of an ordered edition, in this file and enabled: the chapter itself, or, if it
// contains any, its nested chapters in order (RFC 9559, 20.2.4: a parent's end does not count for playback).
// A disabled parent or one from another segment takes its children out with it.
void parts_of(Block atom, std::vector<ChapterPart>& parts, int depth) {
  ChapterPart part;
  bool enabled = true;
  bool elsewhere = false;
  std::vector<Block> nested;
  while (const auto e = atom.next()) {
    if (e->id == kChapterTimeStart) part.start_us = static_cast<std::int64_t>(atom.uint(*e) / kNsPerUs);
    if (e->id == kChapterTimeEnd) part.end_us = static_cast<std::int64_t>(atom.uint(*e) / kNsPerUs);
    if (e->id == kChapterFlagEnabled) enabled = atom.uint(*e) != 0;
    if (e->id == kChapterSegmentUid || e->id == kChapterSegmentEditionUid) elsewhere = true;
    if (e->id == kChapterAtom && depth < 8) nested.push_back(atom.inside(*e));
  }
  if (!enabled || elsewhere) return;
  if (!nested.empty()) {
    for (const Block& child : nested) parts_of(child, parts, depth + 1);
    return;
  }
  if (part.end_us > part.start_us && parts.size() < kMaxParts) parts.push_back(part);
}

struct Edition {
  bool ordered = false;
  bool by_default = false;
  std::vector<ChapterPart> parts;
};

Edition read_edition(Block entry, ChapterLayout& layout) {
  Edition edition;
  while (const auto e = entry.next()) {
    if (e->id == kEditionFlagOrdered) edition.ordered = entry.uint(*e) != 0;
    if (e->id == kEditionFlagDefault) edition.by_default = entry.uint(*e) != 0;
    if (e->id != kChapterAtom) continue;
    read_atom(entry.inside(*e), layout, 0);
    parts_of(entry.inside(*e), edition.parts, 0);
  }
  return edition;
}

ChapterLayout read_chapters(const std::vector<std::uint8_t>& bytes) {
  ChapterLayout layout;
  std::optional<Edition> played;
  Block chapters(bytes);
  while (const auto element = chapters.next()) {
    if (element->id != kEditionEntry) continue;
    Edition edition = read_edition(chapters.inside(*element), layout);
    layout.ordered = layout.ordered || edition.ordered;
    if (!played || (edition.by_default && !played->by_default)) played = std::move(edition);
  }
  if (played && played->ordered) layout.parts = std::move(played->parts);
  return layout;
}

// The position of the Chapters a SeekHead names, relative to the start of the segment's data.
std::optional<std::uint64_t> chapters_in_seek_head(const std::vector<std::uint8_t>& bytes) {
  Block head(bytes);
  while (const auto seek = head.next()) {
    if (seek->id != kSeek) continue;
    Block entry = head.inside(*seek);
    std::uint64_t id = 0;
    std::optional<std::uint64_t> position;
    while (const auto e = entry.next()) {
      if (e->id == kSeekId) id = entry.uint(*e);
      if (e->id == kSeekPosition) position = entry.uint(*e);
    }
    if (id == kChapters && position) return position;
  }
  return std::nullopt;
}

}  // namespace

// --- Reading the segment ---

ChapterLayout read_chapter_layout(const std::filesystem::path& path) {
  StreamSource source(path);
  return read_chapter_layout(source);
}

ChapterLayout read_chapter_layout(ByteSource& source) {
  File file(source);
  const auto header = file.element(0);
  if (!header || header->id != kEbml || header->size == kUnknownSize) return {};
  const auto segment = file.element(header->data + header->size);
  if (!segment || segment->id != kSegment) return {};
  const std::uint64_t end = segment->size == kUnknownSize ? file.size() : segment->data + segment->size;
  std::uint64_t at = segment->data;
  for (int n = 0; n < kMaxTopElements && at < end; ++n) {
    const auto e = file.element(at);
    if (!e || e->size == kUnknownSize) return {};
    if (e->id == kChapters) {
      const auto bytes = file.bytes(*e);
      return bytes ? read_chapters(*bytes) : ChapterLayout{};
    }
    if (e->id == kSeekHead) {
      const auto bytes = file.bytes(*e);
      if (const auto position = bytes ? chapters_in_seek_head(*bytes) : std::nullopt) {
        const auto chapters = file.element(segment->data + *position);
        if (!chapters || chapters->id != kChapters) return {};
        const auto inside = file.bytes(*chapters);
        return inside ? read_chapters(*inside) : ChapterLayout{};
      }
    }
    if (e->id == kCluster) return {};  // chapters come before the images, or through the SeekHead
    at = e->data + e->size;
  }
  return {};
}

}  // namespace kirari::media
