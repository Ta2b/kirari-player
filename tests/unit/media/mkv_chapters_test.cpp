// Matroska's ordered and linked chapters, recognized in files written byte by byte: FFmpeg's muxer cannot
// write EditionFlagOrdered or ChapterSegmentUID.
#include "media/mkv_chapters.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/chapter_file.h"
#include "../../support/scratch_dir.h"

using kirari::media::read_chapter_layout;
using kirari::test::read_chapter_file;

namespace {

using Bytes = std::vector<std::uint8_t>;

// An element: its ID (marker included), its size on eight bytes, its data.
Bytes element(std::initializer_list<std::uint8_t> id, const Bytes& payload) {
  Bytes out(id);
  out.push_back(0x01);
  for (int shift = 48; shift >= 0; shift -= 8)
    out.push_back(static_cast<std::uint8_t>(payload.size() >> shift));
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

Bytes join(std::initializer_list<Bytes> parts) {
  Bytes out;
  for (const Bytes& part : parts) out.insert(out.end(), part.begin(), part.end());
  return out;
}

Bytes chapters(bool ordered, bool linked) {
  const Bytes uid = element({0x6E, 0x67}, Bytes(16, 0xAB));
  const Bytes atom = element({0xB6}, join({element({0x73, 0xC4}, {0x01}), linked ? uid : Bytes{}}));
  const Bytes edition = element(
      {0x45, 0xB9}, join({element({0x45, 0xDD}, {ordered ? std::uint8_t{1} : std::uint8_t{0}}), atom}));
  return element({0x10, 0x43, 0xA7, 0x70}, edition);
}

std::filesystem::path write(const std::string& name, const Bytes& segment_payload) {
  const std::filesystem::path path = kirari::test::scratch_root() / name;
  const Bytes file =
      join({element({0x1A, 0x45, 0xDF, 0xA3}, {}), element({0x18, 0x53, 0x80, 0x67}, segment_payload)});
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
  return path;
}

}  // namespace

TEST_CASE("Matroska chapters: simple, ordered, linked edition (A14-03)", "[media][chapters]") {
  CHECK(read_chapter_file(write("kirari-chap-plain.mkv", chapters(false, false))).plain());
  const auto ordered = read_chapter_file(write("kirari-chap-ordered.mkv", chapters(true, false)));
  CHECK(ordered.ordered);
  CHECK_FALSE(ordered.linked);
  const auto linked = read_chapter_file(write("kirari-chap-linked.mkv", chapters(true, true)));
  CHECK(linked.ordered);
  CHECK(linked.linked);
}

TEST_CASE("Matroska chapters: found through the SeekHead after a first Cluster", "[media][chapters]") {
  // SeekHead (fixed size), Cluster, then Chapters: the SeekHead's position is relative to the segment.
  const Bytes cluster = element({0x1F, 0x43, 0xB6, 0x75}, Bytes(64, 0));
  const auto seek_head = [&](std::uint64_t position) {
    Bytes pos(8);
    for (int i = 0; i < 8; ++i)
      pos[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(position >> (56 - 8 * i));
    const Bytes seek = element(
        {0x4D, 0xBB}, join({element({0x53, 0xAB}, {0x10, 0x43, 0xA7, 0x70}), element({0x53, 0xAC}, pos)}));
    return element({0x11, 0x4D, 0x9B, 0x74}, seek);
  };
  const std::uint64_t at = seek_head(0).size() + cluster.size();
  const auto layout =
      read_chapter_file(write("kirari-chap-seek.mkv", join({seek_head(at), cluster, chapters(false, true)})));
  CHECK(layout.linked);
  CHECK_FALSE(layout.ordered);
}

TEST_CASE("Matroska chapters: other format or truncated file, simple layout", "[media][chapters]") {
  CHECK(read_chapter_file(kirari::test::scratch_root() / "kirari-chap-absent.mkv").plain());
  const std::filesystem::path text = kirari::test::scratch_root() / "kirari-chap-text.mkv";
  std::ofstream(text) << "pas du Matroska";
  CHECK(read_chapter_file(text).plain());
  Bytes cut = chapters(true, false);
  cut.resize(cut.size() / 2);
  CHECK(read_chapter_file(write("kirari-chap-cut.mkv", cut)).plain());
}

namespace {

Bytes ns(std::uint64_t value) {
  Bytes out(8);
  for (int i = 0; i < 8; ++i)
    out[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(value >> (56 - 8 * i));
  return out;
}

// A chapter from start_s to end_s seconds; disabled: ChapterFlagEnabled = 0; linked: in another segment.
Bytes atom(std::uint64_t start_s, std::uint64_t end_s, bool disabled = false, bool linked = false) {
  return element({0xB6}, join({element({0x73, 0xC4}, {0x01}), element({0x91}, ns(start_s * 1'000'000'000)),
                               element({0x92}, ns(end_s * 1'000'000'000)),
                               disabled ? element({0x45, 0x98}, {0x00}) : Bytes{},
                               linked ? element({0x6E, 0x67}, Bytes(16, 0xAB)) : Bytes{}}));
}

// A parent chapter that starts at start_s, without an end (RFC 9559, 20.2.4), and its nested chapters.
Bytes parent(std::uint64_t start_s, std::initializer_list<Bytes> nested, bool disabled = false) {
  Bytes body = join({element({0x73, 0xC4}, {0x02}), element({0x91}, ns(start_s * 1'000'000'000)),
                     disabled ? element({0x45, 0x98}, {0x00}) : Bytes{}});
  for (const Bytes& a : nested) body.insert(body.end(), a.begin(), a.end());
  return element({0xB6}, body);
}

Bytes edition(bool ordered, bool by_default, std::initializer_list<Bytes> atoms) {
  Bytes body = join({element({0x45, 0xDD}, {ordered ? std::uint8_t{1} : std::uint8_t{0}}),
                     element({0x45, 0xDB}, {by_default ? std::uint8_t{1} : std::uint8_t{0}})});
  for (const Bytes& a : atoms) body.insert(body.end(), a.begin(), a.end());
  return element({0x45, 0xB9}, body);
}

}  // namespace

TEST_CASE("Matroska chapters: the parts of the played ordered edition, in its order", "[media][chapters]") {
  // The first edition, simple, is not the default one; the second, ordered, is. Its disabled chapter and its
  // linked credits are not parts of this file.
  const Bytes both = element(
      {0x10, 0x43, 0xA7, 0x70},
      join({edition(false, false, {atom(0, 10)}),
            edition(true, true,
                    {atom(4, 6), atom(0, 2), atom(2, 4, true), atom(0, 90, false, true), atom(6, 10)})}));
  const auto layout = read_chapter_file(write("kirari-chap-parts.mkv", both));
  CHECK(layout.ordered);
  CHECK(layout.linked);
  REQUIRE(layout.parts.size() == 3);
  CHECK(layout.parts[0].start_us == 4'000'000);
  CHECK(layout.parts[0].end_us == 6'000'000);
  CHECK(layout.parts[1].start_us == 0);
  CHECK(layout.parts[2].end_us == 10'000'000);

  // Links of an edition that is not played hide nothing: the whole file plays.
  const Bytes other_linked = element({0x10, 0x43, 0xA7, 0x70},
                                     join({edition(false, true, {atom(0, 10)}),
                                           edition(true, false, {atom(0, 90, false, true), atom(0, 10)})}));
  CHECK_FALSE(read_chapter_file(write("kirari-chap-other.mkv", other_linked)).linked);

  // Without a default edition, the first is played: simple, it gives no part.
  const Bytes first_plain =
      element({0x10, 0x43, 0xA7, 0x70},
              join({edition(false, false, {atom(0, 10)}), edition(true, false, {atom(4, 6)})}));
  const auto plain = read_chapter_file(write("kirari-chap-first.mkv", first_plain));
  CHECK(plain.ordered);
  CHECK(plain.parts.empty());
}

namespace {

// A file in memory: this is what the demuxer plugs into its AVIOContext.
class MemorySource final : public kirari::media::ByteSource {
 public:
  explicit MemorySource(Bytes bytes) : bytes_(std::move(bytes)) {}
  std::uint64_t size() override { return bytes_.size(); }
  bool read(std::uint64_t offset, std::span<std::uint8_t> out) override {
    if (offset > bytes_.size() || out.size() > bytes_.size() - offset) return false;
    std::copy_n(bytes_.begin() + static_cast<std::ptrdiff_t>(offset), out.size(), out.begin());
    return true;
  }

 private:
  Bytes bytes_;
};

}  // namespace

TEST_CASE("Matroska chapters: read through a byte source (C14-09)", "[media][chapters]") {
  const Bytes segment = chapters(true, true);
  MemorySource source(
      join({element({0x1A, 0x45, 0xDF, 0xA3}, {}), element({0x18, 0x53, 0x80, 0x67}, segment)}));
  const auto layout = read_chapter_layout(source);
  CHECK(layout.ordered);
  CHECK(layout.linked);
  MemorySource empty(Bytes{});
  CHECK(read_chapter_layout(empty).plain());
}

TEST_CASE("Matroska chapters: an ordered edition plays the nested chapters of a parent",
          "[media][chapters]") {
  // RFC 9559, 20.2.4: a parent's end does not count, its nested chapters are the parts played, in their
  // order; a disabled parent takes its own out.
  const Bytes nested =
      element({0x10, 0x43, 0xA7, 0x70}, edition(true, true,
                                                {atom(0, 2), parent(4, {atom(8, 9), parent(4, {atom(4, 5)})}),
                                                 parent(20, {atom(20, 30)}, true)}));
  const auto layout = read_chapter_file(write("kirari-chap-nested.mkv", nested));
  REQUIRE(layout.parts.size() == 3);
  CHECK(layout.parts[0].end_us == 2'000'000);
  CHECK(layout.parts[1].start_us == 8'000'000);
  CHECK(layout.parts[2].start_us == 4'000'000);
  CHECK(layout.parts[2].end_us == 5'000'000);
}
