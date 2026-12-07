// Le calendrier des bandes du SPAN FP16 natif (nets/span/band_plan.h), sans CUDA : les vagues de
// NativeBody::wave (nets/span/native16.cu) rejouées ligne par ligne, avec ce que chaque couche lit (son halo,
// la tuile verticale alignée à 4 lignes, le résiduel de la porte, les quatre tranches de conv_cat). Chaque
// ligne lue doit venir de la couche attendue, à cette image, et ne pas avoir été abandonnée dans le L2
// depuis (essai --span-l2-discard) : c'est ce qui garde la sortie au bit près. Et l'abandon doit couvrir
// presque tout T1, T2 et les entrées X, sans quoi l'essai ne mesurerait rien.
#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "gpu/nvidia/nets/span/band_plan.h"

namespace kirari::gpu::cuda::span_bands {
namespace {

enum Tensor : std::size_t { kS0, kK1, kX0, kX1, kT1, kT2, kTensors };

struct Shape {
  int fh = 0;
  int band = 0;    // 0 : une seule vague
  int blocks = 8;  // 2 à 8
  bool vertical = false;
  bool fused = false;  // dernière porte et conv_cat dans le même noyau
  bool drop = true;
};

class Rig {
 public:
  explicit Rig(const Shape& shape) : s_(shape) {
    for (auto& rows : owner_) rows.assign(static_cast<std::size_t>(s_.fh), -1);
    for (auto& rows : alive_) rows.assign(static_cast<std::size_t>(s_.fh), false);
    dead_rows_.fill(0);
  }

  void frame(int index) {
    stamp_ = index * 100;
    std::array<int, 2 + 3 * 8> done{};
    std::array<int, 2 + 3 * 8> dropped{};
    const int band = s_.band > 0 ? s_.band : s_.fh;
    for (int top = 0; top < s_.fh; top += band) {
      Front front{.fh = s_.fh, .end = std::min(s_.fh, top + band), .done = done.data()};
      wave(front, dropped.data());
    }
    read(kS0, Rows{0, s_.fh}, cat_layer());  // to_pixel
  }

  int failures() const { return failures_; }
  std::string first_failure() const { return first_; }
  // Lignes abandonnées par tampon, sur toutes les images.
  int dead(Buffer buffer) const { return dead_rows_[static_cast<std::size_t>(buffer)]; }

 private:
  int cat_layer() const { return 3 * s_.blocks + 1; }

  // Ce qu'une 3 × 3 lit de son entrée pour sortir rows : la tuile verticale part de la ligne alignée à 4.
  Rows halo(Rows rows) const {
    const int from = s_.vertical ? (rows.from & ~3) - 1 : rows.from - 1;
    return Rows{from, rows.to + 1};
  }
  Rows own(Rows rows) const { return Rows{s_.vertical ? rows.from & ~3 : rows.from, rows.to}; }

  void read(std::size_t tensor, Rows want, int writer) {
    for (int y = std::max(0, want.from); y < std::min(s_.fh, want.to); ++y) {
      const auto at = static_cast<std::size_t>(y);
      const int expected = stamp_ + writer;
      if (owner_[tensor][at] == expected && alive_[tensor][at]) continue;
      if (failures_++ == 0)
        first_ = "tampon " + std::to_string(tensor) + ", ligne " + std::to_string(y) + " : attendu " +
                 std::to_string(expected) + ", trouvé " + std::to_string(owner_[tensor][at]) +
                 (alive_[tensor][at] ? "" : " (abandonnée)");
    }
  }
  void write(std::size_t tensor, Rows rows, int layer) {
    for (int y = rows.from; y < rows.to; ++y) {
      owner_[tensor][static_cast<std::size_t>(y)] = stamp_ + layer;
      alive_[tensor][static_cast<std::size_t>(y)] = true;
    }
  }

  void discard(int block, const int* done, int* dropped) {
    const DeadRows dead = dead_rows(block, s_.blocks, s_.fh, done, dropped);
    for (int i = 0; i < dead.count; ++i) {
      const DeadRange& range = dead.ranges[static_cast<std::size_t>(i)];
      const std::size_t tensor = range.buffer == Buffer::kT1   ? kT1
                                 : range.buffer == Buffer::kT2 ? kT2
                                                               : (block % 2 == 0 ? kX0 : kX1);
      for (int y = range.from; y < range.to; ++y) alive_[tensor][static_cast<std::size_t>(y)] = false;
      dead_rows_[static_cast<std::size_t>(range.buffer)] += range.to - range.from;
    }
  }

  // Le miroir de NativeBody::wave : mêmes fronts, dans le même ordre.
  void wave(Front& front, int* dropped) {
    const int quantum = s_.vertical ? 2 : 1;
    const int last = s_.blocks - 1;
    const std::size_t x[2] = {kX0, kX1};
    write(kS0, front.next(0), 0);
    for (int b = 0; b < s_.blocks; ++b) {
      if (s_.drop && b > 0) discard(b - 1, front.done, dropped);
      const std::size_t in = b == 0 ? kS0 : b == 1 ? kK1 : x[static_cast<std::size_t>(b % 2)];
      const int in_writer = b == 0 ? 0 : conv_layer(b - 1, 2);
      const std::size_t out = b == 0 ? kK1 : x[static_cast<std::size_t>((b + 1) % 2)];
      const Rows r1 = front.next(1, quantum);
      if (r1.from < r1.to) read(in, halo(r1), in_writer);
      write(kT1, r1, conv_layer(b, 0));
      const Rows r2 = front.next(1, quantum);
      if (r2.from < r2.to) read(kT1, halo(r2), conv_layer(b, 0));
      write(kT2, r2, conv_layer(b, 1));
      const Rows r3 = front.next(1, quantum);
      if (r3.from < r3.to) {
        read(kT2, halo(r3), conv_layer(b, 1));
        read(in, own(r3), in_writer);
      }
      if (s_.fused && b == last) {
        const Rows cat = front.next(0);
        read_cat(cat, false);
        continue;
      }
      write(out, r3, conv_layer(b, 2));
    }
    if (s_.drop) discard(last, front.done, dropped);
    if (!s_.fused) read_cat(front.next(0), true);
  }

  void read_cat(Rows rows, bool last_output) {
    if (rows.from >= rows.to) return;
    read(kS0, rows, 0);
    read(kK1, rows, conv_layer(0, 2));
    read(kT1, rows, conv_layer(s_.blocks - 1, 0));
    if (last_output) read(s_.blocks % 2 == 0 ? kX0 : kX1, rows, conv_layer(s_.blocks - 1, 2));
    write(kS0, rows, cat_layer());
  }

  Shape s_;
  int stamp_ = 0;
  std::array<std::vector<int>, kTensors> owner_;
  std::array<std::vector<bool>, kTensors> alive_;
  std::array<int, 3> dead_rows_{};
  int failures_ = 0;
  std::string first_;
};

}  // namespace

TEST_CASE("Bandes du SPAN : chaque ligne lue vient de la couche attendue, abandon compris", "[gpu][span]") {
  const int fh = GENERATE(48, 50, 135, 270, 540);
  const int band = GENERATE(0, 5, 8, 32, 116, 120, 128);
  const int blocks = GENERATE(2, 3, 5, 8);
  const bool vertical = GENERATE(false, true);
  const bool fused = GENERATE(false, true);
  const bool drop = GENERATE(false, true);
  INFO("fh " << fh << ", bande " << band << ", blocs " << blocks << ", vertical " << vertical << ", fondu "
             << fused << ", abandon " << drop);
  Rig rig(
      Shape{.fh = fh, .band = band, .blocks = blocks, .vertical = vertical, .fused = fused, .drop = drop});
  rig.frame(1);
  rig.frame(2);
  INFO(rig.first_failure());
  CHECK(rig.failures() == 0);
}

// L'essai doit abandonner presque tout ce qui est mort : à 1080p (540 lignes de demi-résolution) en bandes de
// 128, au moins 90 % des lignes de T1 (sept blocs sur huit), de T2 (huit) et des entrées X (six).
TEST_CASE("Bandes du SPAN : l'abandon couvre presque tous les tampons morts", "[gpu][span]") {
  const bool vertical = GENERATE(false, true);
  const int band = GENERATE(116, 128);
  constexpr int kFh = 540, kBlocks = 8;
  Rig rig(Shape{.fh = kFh, .band = band, .blocks = kBlocks, .vertical = vertical, .fused = vertical});
  rig.frame(1);
  REQUIRE(rig.failures() == 0);
  CHECK(rig.dead(Buffer::kT1) >= 9 * (kBlocks - 1) * kFh / 10);
  CHECK(rig.dead(Buffer::kT2) >= 9 * kBlocks * kFh / 10);
  CHECK(rig.dead(Buffer::kInput) >= 9 * (kBlocks - 2) * kFh / 10);
  CHECK(rig.dead(Buffer::kT1) <= (kBlocks - 1) * kFh);
}

// D05-N13 : en une seule vague, chaque lecteur finit l'image : tout son tampon meurt, jusqu'à la dernière
// ligne (sans la fin d'image, kDeadMargin lignes resteraient au L2).
TEST_CASE("Bandes du SPAN : une seule vague abandonne les tampons morts jusqu'à la dernière ligne",
          "[gpu][span]") {
  const bool vertical = GENERATE(false, true);
  constexpr int kFh = 135, kBlocks = 8;
  Rig rig(Shape{.fh = kFh, .band = 0, .blocks = kBlocks, .vertical = vertical, .fused = vertical});
  rig.frame(1);
  REQUIRE(rig.failures() == 0);
  CHECK(rig.dead(Buffer::kT1) == (kBlocks - 1) * kFh);
  CHECK(rig.dead(Buffer::kT2) == kBlocks * kFh);
  CHECK(rig.dead(Buffer::kInput) == (kBlocks - 2) * kFh);
}

// Une couche déjà plus loin que ce que la vague lui permet ne recule pas : ses lignes restent faites, et la
// suivante part de là.
TEST_CASE("Bandes du SPAN : le front ne recule jamais", "[gpu][span]") {
  std::array<int, 2> done{10, 0};
  Front front{.fh = 64, .end = 9, .done = done.data()};
  const Rows rows = front.next(1);
  CHECK(rows.from == 10);
  CHECK(rows.to == 10);
  CHECK(done[0] == 10);
  CHECK(front.end == 10);
}

}  // namespace kirari::gpu::cuda::span_bands
