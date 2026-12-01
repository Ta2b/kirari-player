#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

#include "kernels/ref/color.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife.h"

namespace {
namespace fs = std::filesystem;
namespace k = kirari::kernels;
constexpr auto kGeometry = k::rife_geometry(1920, 1080);
constexpr auto kPixels = static_cast<std::size_t>(kGeometry.width) * kGeometry.height;
constexpr auto kPaddedPixels = static_cast<std::size_t>(kGeometry.padded_width) * kGeometry.padded_height;
constexpr auto kRawWords = kPixels * 3 / 2;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

std::vector<std::uint16_t> read(const fs::path& path) {
  const auto bytes = 2 * kRawWords * sizeof(std::uint16_t);
  require(fs::file_size(path) == bytes, "deux images P010 1920×1080 attendues");
  std::vector<std::uint16_t> out(2 * kRawWords);
  require(
      static_cast<bool>(std::ifstream(path, std::ios::binary)
                            .read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes))),
      "lecture incomplète du P010");
  require(!std::equal(out.data(), out.data() + kRawWords, out.data() + kRawWords),
          "les deux images P010 doivent être distinctes");
  return out;
}

void save(const fs::path& path, const std::vector<std::uint16_t>& data) {
  const auto bytes = static_cast<std::streamsize>(data.size() * sizeof(data.front()));
  require(static_cast<bool>(
              std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), bytes)),
          "écriture du tenseur incomplète");
}

std::vector<std::uint16_t> rgb(std::span<const std::uint16_t, kRawWords> raw) {
  k::YuvImage yuv(k::Format::P010, kGeometry.width, kGeometry.height, 0, 0, 0);
  std::copy_n(raw.data(), kPixels, yuv.y.data.data());
  const auto* cbcr = raw.data() + kPixels;
  for (std::size_t i = 0; i < yuv.u.data.size(); ++i) {
    yuv.u.data[i] = cbcr[2 * i];
    yuv.v.data[i] = cbcr[2 * i + 1];
  }
  constexpr k::ref::ColorSpec color{k::Matrix::Bt2020Ncl, k::Range::Limited, k::Siting::Left};
  auto ref = k::ref::yuv_to_rgb(yuv, color, k::kChainChromaFilter);
  if (!ref) throw std::runtime_error(ref.error().detail);
  std::vector<std::uint16_t> bits(3 * kPixels);
  for (std::size_t c = 0; c < ref->planes.size(); ++c) {
    const auto& plane = ref->planes[c].data;
    require(std::all_of(plane.begin(), plane.end(),
                        [](float v) { return std::isfinite(v) && std::abs(v) < 65504; }),
            "la référence RGB ne tient pas en FP16");
    std::ranges::transform(plane, bits.data() + c * kPixels, k::ref::float_to_half);
  }
  return bits;
}

void put_image(std::vector<std::uint16_t>& pair, const std::vector<std::uint16_t>& image, std::size_t first) {
  constexpr auto width = static_cast<std::size_t>(kGeometry.width);
  constexpr auto stride = static_cast<std::size_t>(kGeometry.padded_width);
  constexpr auto active = static_cast<std::size_t>(kGeometry.top) * stride + kGeometry.left;
  for (std::size_t c = 0; c < 3; ++c) {
    const auto* in = image.data() + c * kPixels;
    auto* out = pair.data() + (first + c) * kPaddedPixels + active;
    for (std::size_t row = 0; row < static_cast<std::size_t>(kGeometry.height); ++row)
      std::copy_n(in + row * width, width, out + row * stride);
  }
}

std::vector<std::uint16_t> make_pair(const std::vector<std::uint16_t>& a,
                                     const std::vector<std::uint16_t>& b) {
  std::vector<std::uint16_t> pair(k::kRifeInputChannels * kPaddedPixels, 0);
  put_image(pair, a, k::kRifeChannelA);
  put_image(pair, b, k::kRifeChannelB);
  const auto time = k::ref::float_to_half(0.5F);
  const auto step_x = k::ref::float_to_half(k::rife_mesh_step(kGeometry.padded_width));
  const auto step_y = k::ref::float_to_half(k::rife_mesh_step(kGeometry.padded_height));
  std::fill_n(pair.data() + k::kRifeChannelTime * kPaddedPixels, kPaddedPixels, time);
  std::fill_n(pair.data() + k::kRifeChannelStepX * kPaddedPixels, kPaddedPixels, step_x);
  std::fill_n(pair.data() + k::kRifeChannelStepY * kPaddedPixels, kPaddedPixels, step_y);
  const auto width = static_cast<std::size_t>(kGeometry.padded_width);
  std::vector<std::uint16_t> mesh_x(width);
  for (int x = 0; x < kGeometry.padded_width; ++x)
    mesh_x[static_cast<std::size_t>(x)] = k::ref::float_to_half(k::rife_mesh(x, kGeometry.padded_width));
  for (int y = 0; y < kGeometry.padded_height; ++y) {
    const auto row = static_cast<std::size_t>(y) * width;
    std::ranges::copy(mesh_x, pair.data() + k::kRifeChannelMeshX * kPaddedPixels + row);
    std::fill_n(pair.data() + k::kRifeChannelMeshY * kPaddedPixels + row, width,
                k::ref::float_to_half(k::rife_mesh(y, kGeometry.padded_height)));
  }
  return pair;
}
}  // namespace

int main(int argc, char** argv) try {
  static_assert(std::endian::native == std::endian::little);
  require(argc == 3, "usage : p010_rife_fixture ORACLE_P010 SORTIE");
  const auto raw = read(argv[1]);
  const auto a = rgb(std::span<const std::uint16_t, kRawWords>(raw.data(), kRawWords));
  const auto b = rgb(std::span<const std::uint16_t, kRawWords>(raw.data() + kRawWords, kRawWords));
  require(a != b, "les deux vues RGB de référence doivent être distinctes");
  const fs::path folder(argv[2]);
  require(fs::create_directory(folder) || (fs::is_directory(folder) && fs::is_empty(folder)),
          "dossier des fixtures neuf attendu");
  save(folder / "A.f16", a);
  save(folder / "B.f16", b);
  auto pair = make_pair(a, b);
  save(folder / "both.f16", pair);
  const auto sample = k::kRifeChannelTime * kPaddedPixels;
  pair[sample] = k::ref::float_to_half(0.75F);
  save(folder / "times.f16", pair);
  pair[sample] = k::ref::float_to_half(0.5F);
  std::swap_ranges(pair.data(), pair.data() + 3 * kPaddedPixels, pair.data() + 3 * kPaddedPixels);
  save(folder / "next.f16", pair);
  std::cout << "paires=3 fenetre_y=" << kGeometry.top << " dimensions=" << kGeometry.padded_width << "x"
            << kGeometry.padded_height << " plans=" << k::kRifeInputChannels << '\n';
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
