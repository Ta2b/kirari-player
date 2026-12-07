// GMFSS Fortuna Union par le backend CUDA (gpu/kernel_ops.h) contre kernels/ref : l'entrée de la paire et
// le softmax splatting par additions atomiques CUDA, sur sa grille avec couverture, et la composition à la
// taille de travail. Sans GPU NVIDIA, le test se SKIP.
#include "kernels/ref/gmfss.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_fixture.h"
#include "gpu/nvidia/nets/gmfss/kernels.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/tolerance.h"
#include "node_parity.h"

namespace {

using namespace kirari;
using namespace kirari::test;
namespace k = kirari::kernels;

constexpr int kW = 40;
constexpr int kH = 24;

// Des plans dans [lo, hi], déjà arrondis en FP16 comme le tenseur les garde.
std::vector<k::PlaneF> planes(int count, int seed, float lo, float hi, int w = kW, int h = kH) {
  std::vector<k::PlaneF> out;
  for (int c = 0; c < count; ++c) {
    k::PlaneF plane(w, h);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const float u = 0.5F + 0.5F * std::sin(0.37F * static_cast<float>(x + seed * 7 + c * 3) +
                                               0.23F * static_cast<float>(y - seed));
        plane.at(x, y) = k::ref::half_to_float(k::ref::float_to_half(lo + (hi - lo) * u));
      }
    }
    out.push_back(std::move(plane));
  }
  return out;
}

std::vector<float> flat(const std::vector<k::PlaneF>& planes) {
  std::vector<float> out;
  for (const k::PlaneF& plane : planes) out.insert(out.end(), plane.data.begin(), plane.data.end());
  return out;
}

// Seuil de parité des noyaux GMFSS contre la référence CPU (node_parity.h).
constexpr double kGmfssNmse = 5e-7;  // mesuré au plus 3,4e-8 (RTX 4070 Ti)

float worst_of(const std::vector<float>& got, const std::vector<float>& expected) {
  REQUIRE(got.size() == expected.size());
  float worst = 0.0F;
  for (std::size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(got[i] - expected[i]));
  return worst;
}

}  // namespace

TEST_CASE("GMFSS : normalisation des splats directement dans les canaux par pixel",
          "[backend_cuda][cuda][gmfss]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  namespace cuda = gpu::cuda;
  const int width = GENERATE(35, 36);
  constexpr int height = 17, channels = 12, stride = 32, dst_channel = 8;
  const auto plane = static_cast<std::size_t>(width) * height;
  const auto buffer = [&](gpu::TensorType type, int count) {
    auto tensor = loaded.backend->alloc_tensor(type, {.dims = {1, count, height, width}});
    REQUIRE(tensor);
    return std::move(*tensor);
  };
  auto source = buffer(gpu::TensorType::F16, channels);
  auto motion = buffer(gpu::TensorType::F16, 3);
  auto sums = buffer(gpu::TensorType::F32, 9);
  auto planar = buffer(gpu::TensorType::F16, channels);
  auto packed = buffer(gpu::TensorType::F16, stride);
  upload(source->tensor(), flat(planes(channels, 2, -2.F, 2.F, width, height)));
  std::vector<float> flow(3 * plane, 0.F);
  for (std::size_t i = 0; i < plane; ++i) flow[i + 2 * plane] = static_cast<float>(i % 31) / 9.F - 1.F;
  upload(motion->tensor(), flow);
  const std::vector<float> sentinel(plane * stride, -10.F);
  const auto half_data = [](const gpu::Tensor& t) {
    return reinterpret_cast<std::uint16_t*>(t.handle + t.offset);
  };
  auto* scratch = reinterpret_cast<float*>(sums->tensor().handle + sums->tensor().offset);
  const auto run = [&](const gpu::Tensor& output, int pixel_stride) {
    const int stage = 4;  // la deuxième étape commence dans un groupe de huit canaux
    for (int first = 0; first < channels; first += stage) {
      const std::size_t from = static_cast<std::size_t>(first) * plane;
      const std::size_t to = pixel_stride < 0    ? dst_channel * plane
                             : pixel_stride == 0 ? from
                                                 : static_cast<std::size_t>(dst_channel + first);
      cuda::SoftSplatBatch batch{.count = 1};
      batch.jobs[0] = {.source = half_data(source->tensor()) + from,
                       .motion = half_data(motion->tensor()),
                       .width = width,
                       .height = height,
                       .channels = stage,
                       .s = 0.75F,
                       .sums = scratch,
                       .out = half_data(output) + to,
                       .weight_planes = stage,
                       .reuse_weights = first != 0,
                       .out_pitch = pixel_stride,
                       .out_first = first};
      const std::size_t clear =
          static_cast<std::size_t>(stage + (first == 0 ? 1 : 0)) * plane * sizeof(float);
      REQUIRE(cuda::launch_soft_splat_all(batch, scratch, clear, nullptr) == cudaSuccess);
    }
  };
  run(planar->tensor(), 0);
  std::vector<std::uint16_t> a(plane * channels), b(plane * stride);
  REQUIRE(cudaMemcpy(a.data(), half_data(planar->tensor()), a.size() * sizeof(a[0]),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int pitch : {stride, -stride}) {
    if (pitch < 0 && width % 2 != 0) continue;
    upload(packed->tensor(), sentinel);
    run(packed->tensor(), pitch);
    REQUIRE(cudaMemcpy(b.data(), half_data(packed->tensor()), b.size() * sizeof(b[0]),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (std::size_t pixel = 0; pixel < plane; ++pixel) {
      for (int c = 0; c < stride; ++c) {
        const auto channel = static_cast<std::size_t>(c);
        const std::size_t offset =
            pitch > 0 ? pixel * stride + channel : (channel / 8) * 8 * plane + pixel * 8 + channel % 8;
        const std::uint16_t expected = c >= dst_channel && c < dst_channel + channels
                                           ? a[static_cast<std::size_t>(c - dst_channel) * plane + pixel]
                                           : k::ref::float_to_half(-10.F);
        CHECK(b[offset] == expected);
      }
    }
  }
}

TEST_CASE("Backend CUDA : un grand splat conserve ses plans", "[backend_cuda][cuda][gmfss]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  constexpr int kWidth = 1024;
  constexpr int kHeight = 512;
  constexpr int kChannels = 32;
  constexpr std::size_t kPlane = static_cast<std::size_t>(kWidth) * kHeight;
  const auto alloc = [&](int channels) {
    auto tensor =
        loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, channels, kHeight, kWidth}});
    REQUIRE(tensor);
    return std::move(*tensor);
  };
  auto source = alloc(kChannels);
  auto motion = alloc(k::kGmfssMotionChannels);
  auto output = alloc(kChannels);
  auto time = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 1, 1, 1}});
  REQUIRE(time);
  const auto tone = [](int c) { return static_cast<float>(c + 1) / 64.0F; };
  {
    std::vector<float> values(kPlane * kChannels);
    for (int c = 0; c < kChannels; ++c)
      std::fill_n(values.data() + static_cast<std::size_t>(c) * kPlane, kPlane, tone(c));
    upload(source->tensor(), values);
  }
  {
    std::vector<float> flow(kPlane * k::kGmfssMotionChannels, 0.0F);
    std::fill_n(flow.begin(), kPlane, 1.0F);  // une seule contribution par destination, décalée à droite
    upload(motion->tensor(), flow);
  }
  const std::array jobs{gpu::KernelOps::SplatJob{
      .source = source->tensor(), .motion = motion->tensor(), .s = 1.0F, .out = output->tensor()}};
  REQUIRE(loaded.backend->kernels()->soft_splat_fill(jobs, (*time)->tensor(), 0.5F));
  CHECK(download((*time)->tensor()) == std::vector<float>{0.5F});
  const auto got = download(output->tensor());
  REQUIRE(got.size() == kPlane * kChannels);
  for (int c = 0; c < kChannels; ++c) {
    CAPTURE(c);
    const std::size_t base = static_cast<std::size_t>(c) * kPlane;
    const float value = tone(c);
    CHECK(got[base] == 0.0F);
    CHECK(got[base + 1] == value);
    CHECK(got[base + kPlane - 1] == value);
  }
}

TEST_CASE("GMFSS : un splat indexé dense réutilise les poids sans mélanger les sources",
          "[backend_cuda][cuda][gmfss]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  namespace cuda = gpu::cuda;
  constexpr int width = 32, height = 12, plane = width * height, channels = 4;
  constexpr int center = (height / 2) * width + width / 2;
  const auto allocate = [&](gpu::TensorType type, std::int64_t elements) {
    auto result = loaded.backend->alloc_tensor(type, {.dims = {1, 1, 1, elements}});
    REQUIRE(result);
    return std::move(*result);
  };
  const auto pointer = [](const auto& buffer) { return reinterpret_cast<void*>(buffer->tensor().handle); };
  auto motion = allocate(gpu::TensorType::F16, 3 * plane);
  auto a = allocate(gpu::TensorType::F16, channels * plane);
  auto b = allocate(gpu::TensorType::F16, channels * plane);
  auto planar = allocate(gpu::TensorType::F16, channels * plane);
  auto packed = allocate(gpu::TensorType::F16, 8 * plane);
  auto time = allocate(gpu::TensorType::F16, 4);
  const auto bytes = cuda::indexed_splat_bytes(width, height);
  REQUIRE(bytes > 0);
  auto scratch = allocate(gpu::TensorType::F32, static_cast<std::int64_t>((bytes + 3) / 4));
  std::vector<float> flow(3 * plane, 0.F);
  for (int i = 0; i < plane; ++i) {
    flow[static_cast<std::size_t>(i)] = static_cast<float>(width / 2 - i % width);
    flow[static_cast<std::size_t>(plane + i)] = static_cast<float>(height / 2 - i / width);
  }
  upload(motion->tensor(), flow);
  upload(a->tensor(), std::vector<float>(channels * plane, 0.125F));
  upload(b->tensor(), std::vector<float>(channels * plane, 0.5F));
  upload(packed->tensor(), std::vector<float>(8 * plane, -4.F));
  cuda::SoftSplatBatch batch{.count = 2, .fill = pointer(time), .fill_count = 4, .fill_value = 0.25F};
  batch.jobs[0] = {.source = pointer(a),
                   .motion = pointer(motion),
                   .width = width,
                   .height = height,
                   .channels = channels,
                   .s = 1.F,
                   .out = pointer(planar)};
  batch.jobs[1] = batch.jobs[0];
  batch.jobs[1].source = pointer(b);
  batch.jobs[1].out = pointer(packed);
  batch.jobs[1].out_pitch = -16;
  batch.jobs[1].out_first = 4;
  CHECK(cuda::launch_indexed_splats(batch, pointer(scratch), bytes - 1, nullptr) == cudaErrorInvalidValue);
  REQUIRE(cuda::launch_indexed_splats(batch, pointer(scratch), bytes, nullptr) == cudaSuccess);
  std::vector<float> expected_planar(channels * plane, 0.F), expected_packed(8 * plane, -4.F);
  for (std::size_t c = 0; c < channels; ++c) expected_planar[c * plane + center] = 0.125F;
  for (std::size_t px = 0; px < plane; ++px) {
    for (std::size_t c = 4; c < 8; ++c) expected_packed[px * 8 + c] = px == center ? 0.5F : 0.F;
  }
  CHECK(download(planar->tensor()) == expected_planar);
  CHECK(download(packed->tensor()) == expected_packed);
  CHECK(download(time->tensor()) == std::vector<float>(4, 0.25F));
}

TEST_CASE("Backend CUDA : les splats d'un instant en un passage, l'instant rempli",
          "[backend_cuda][cuda][gmfss][parite]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  REQUIRE(loaded.backend->capabilities().gmfss);
  gpu::KernelOps& ops = *loaded.backend->kernels();
  auto alloc = [&](int channels) {
    auto t = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, channels, kH, kW}});
    REQUIRE(t);
    return std::move(*t);
  };
  // ±6 px : les contributions restent dans la fenêtre partagée de leur tuile. De −14 à 22 px : la fenêtre
  // suit le déplacement moyen de la tuile, les écarts au-delà de sa marge vont directement aux sommes
  // globales, et une partie sort de l'image.
  for (const auto& [lo, hi] : {std::pair{-6.0F, 6.0F}, std::pair{-14.0F, 22.0F}}) {
    CAPTURE(lo, hi);
    constexpr float t = 0.3F;
    // Deux côtés, trois sources de plans différents (19 : deux groupes, le second incomplet), la dernière
    // écrite dans une tranche d'un tenseur plus grand (l'image du niveau 1 dans warped{k}_1).
    constexpr std::array channels{19, 7, 3};
    std::vector<std::vector<k::PlaneF>> sources;
    std::vector<k::ref::SplatMotion> motions;
    std::vector<std::unique_ptr<gpu::TensorBuffer>> tensors;
    std::vector<gpu::KernelOps::SplatJob> jobs;
    int seed = 10;
    for (int side = 0; side < 2; ++side) {
      for (const int c : channels) {
        sources.push_back(planes(c, seed++, 0.0F, 1.0F));
        const std::vector<k::PlaneF> flow = planes(2, seed++, lo, hi);
        const std::vector<k::PlaneF> metric = planes(1, seed++, -k::kGmfssMetricLimit, k::kGmfssMetricLimit);
        motions.push_back({{flow[0], flow[1], metric[0]}});
        tensors.push_back(alloc(c));
        tensors.push_back(alloc(k::kGmfssMotionChannels));
        tensors.push_back(alloc(c + 2));
        const std::size_t n = tensors.size();
        upload(tensors[n - 3]->tensor(), flat(sources.back()));
        upload(tensors[n - 2]->tensor(),
               flat(std::vector<k::PlaneF>(motions.back().planes.begin(), motions.back().planes.end())));
        gpu::Tensor out = tensors[n - 1]->tensor();  // plans 2 à c + 1
        out.shape.dims[1] = c;
        out.offset += 2U * kW * kH * sizeof(std::uint16_t);
        jobs.push_back({.source = tensors[n - 3]->tensor(),
                        .motion = tensors[n - 2]->tensor(),
                        .s = k::gmfss_side_time(side, t),
                        .out = out});
      }
    }
    auto time = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 1, 1, 1}});
    REQUIRE(time);
    REQUIRE(ops.soft_splat_fill(jobs, (*time)->tensor(), t));
    for (const float v : download((*time)->tensor()))
      CHECK(v == k::ref::half_to_float(k::ref::float_to_half(t)));
    for (std::size_t j = 0; j < jobs.size(); ++j) {
      CAPTURE(j);
      const auto want = k::ref::soft_splat(sources[j], motions[j], jobs[j].s);
      REQUIRE(want);
      const std::vector<float> whole = download(tensors[3 * j + 2]->tensor());
      const std::size_t plane = static_cast<std::size_t>(kW) * kH;
      const std::vector<float> got(whole.begin() + static_cast<std::ptrdiff_t>(2 * plane), whole.end());
      // Seul l'ordre des additions change les arrondis (atomiques, fenêtre partagée puis globale), puis le
      // FP16 de la sortie.
      CHECK(worst_of(got, flat(*want)) <= k::tolerance::kRgbF16);
      check_node("gmfss.splat", got, flat(*want), kGmfssNmse);
    }
    if (lo < 0.0F && hi > 10.0F) {
      // L'instant dans la mémoire d'un splat, trop de splats, une sortie qui est une entrée, un instant hors
      // de [0, 1] : le lot entier est refusé.
      const auto shared = ops.soft_splat_fill(jobs, jobs[1].source, t);
      REQUIRE_FALSE(shared);
      CHECK(shared.error().code == RefusalCode::ShapeInvalid);
      std::vector<gpu::KernelOps::SplatJob> many(9, jobs[0]);
      const auto too_many = ops.soft_splat_fill(many, (*time)->tensor(), t);
      REQUIRE_FALSE(too_many);
      CHECK(too_many.error().code == RefusalCode::FieldOutOfRange);
      const auto late = ops.soft_splat_fill(jobs, (*time)->tensor(), 1.5F);
      REQUIRE_FALSE(late);
      CHECK(late.error().code == RefusalCode::FieldOutOfRange);
      jobs[2].out = jobs[2].motion;
      const auto shape = ops.soft_splat_fill(jobs, (*time)->tensor(), t);
      REQUIRE_FALSE(shape);
      CHECK(shape.error().code == RefusalCode::ShapeInvalid);
    }
  }
}

TEST_CASE("Backend CUDA : l'entrée de la paire de GMFSS, a puis b dans leur fenêtre, bords recopiés",
          "[backend_cuda][cuda][gmfss]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  gpu::KernelOps& ops = *loaded.backend->kernels();
  constexpr int w = 50;
  constexpr int h = 30;
  const k::RifeGeometry g = k::rife_geometry(w, h, k::kGmfssAlign);
  auto a = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto b = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto frames = loaded.backend->alloc_tensor(
      gpu::TensorType::F16, {.dims = {1, k::kGmfssFramePlanes, g.padded_height, g.padded_width}});
  REQUIRE((a && b && frames));
  const std::vector<k::PlaneF> pa = planes(3, 1, 0.0F, 1.0F, w, h);
  const std::vector<k::PlaneF> pb = planes(3, 2, 0.0F, 1.0F, w, h);
  upload((*a)->tensor(), flat(pa));
  upload((*b)->tensor(), flat(pb));
  REQUIRE(ops.gmfss_frames((*a)->tensor(), (*b)->tensor(), (*frames)->tensor()));
  const std::vector<float> got = download((*frames)->tensor());
  const std::size_t plane =
      static_cast<std::size_t>(g.padded_width) * static_cast<std::size_t>(g.padded_height);
  for (int c = 0; c < k::kGmfssFramePlanes; ++c) {
    const k::PlaneF& source = c < 3 ? pa[static_cast<std::size_t>(c)] : pb[static_cast<std::size_t>(c - 3)];
    for (int y = 0; y < g.padded_height; ++y) {
      for (int x = 0; x < g.padded_width; ++x) {
        // Le bord recopie le pixel le plus proche de l'image.
        const float want = source.at(std::clamp(x - g.left, 0, w - 1), std::clamp(y - g.top, 0, h - 1));
        const float value = got[static_cast<std::size_t>(c) * plane +
                                static_cast<std::size_t>(y) * static_cast<std::size_t>(g.padded_width) +
                                static_cast<std::size_t>(x)];
        if (value != want)
          FAIL_CHECK("plan " << c << " (" << x << ", " << y << ") : " << value << " au lieu de " << want);
      }
    }
  }
  const auto odd = ops.gmfss_frames((*a)->tensor(), (*frames)->tensor(), (*frames)->tensor());
  REQUIRE_FALSE(odd);
  CHECK(odd.error().code == RefusalCode::ShapeInvalid);
}
