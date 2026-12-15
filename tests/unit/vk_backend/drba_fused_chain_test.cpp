// DistilDRBA fusionné de bout en bout sur le backend Vulkan (D7), en test caché (le vrai DistilDRBA v2 lite
// lu en place ; des minutes sur lavapipe) : le manifeste dérivé (onnx/drba_split.h) construit et chargé,
// contre le DistilDRBA entier sur le même backend, sur trois images synthétiques décalées, des deux côtés de
// l'image du milieu (tau 0,5 et 1,25) : PSNR d'au moins 50 dB ; la variante mouvement, rejouée par le warp
// de référence contre l'image du DistilDRBA entier.
// Aussi contre l'interpréteur en float, qui ne partage aucun noyau avec le moteur : au moins 55 dB (A45-11).
// ci.yml le lance, lancé à la main, sur le modèle téléchargé ; sans modèle il est sauté.
//   kirari_vk_backend_tests "[.drba_fused]"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "fused_reference.h"
#include "onnx/drba_split.h"
#include "onnx/model_source.h"
#include "onnx/onnx_dims.h"
#include "onnx/sha256.h"
#include "worse.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;

// Un dessin d'anime synthétique : aplats, dégradé, traits nets ; shift le décale vers la droite.
std::vector<kernels::PlaneF> drawing(int h, int w, int shift) {
  std::vector<kernels::PlaneF> planes;
  for (int c = 0; c < 3; ++c) {
    kernels::PlaneF plane(w, h, 0.0F);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const int u = std::max(0, x - shift);
        float v = 0.25F + 0.1F * static_cast<float>(c);
        if (u > w / 3 && u < 2 * w / 3 && y > h / 4) v = 0.7F - 0.1F * static_cast<float>(c);
        if (y > h / 2) v += 0.25F * static_cast<float>(u) / static_cast<float>(w);
        if ((u + 2 * y) % 37 < 2) v = 0.05F;
        plane.at(x, y) = std::clamp(v, 0.F, 1.F);
      }
    }
    planes.push_back(std::move(plane));
  }
  return planes;
}

// Une paire en 7 plans, comme rife_input : la première image, la seconde, tau / 2.
std::vector<kernels::PlaneF> pair_of(const std::vector<kernels::PlaneF>& a,
                                     const std::vector<kernels::PlaneF>& b, int h, int w, float tau) {
  std::vector<kernels::PlaneF> planes(a);
  planes.insert(planes.end(), b.begin(), b.end());
  planes.emplace_back(w, h, tau / 2.0F);
  return planes;
}

ShapeSet fixed(const Shape& shape) {
  return {.min = shape, .opt = shape, .max = shape};
}

ModelSpec spec_of(const fs::path& file) {
  auto sha = onnx::sha256_file(file);
  REQUIRE(sha);
  return {.id = file.stem().string(), .onnx_path = file, .sha256 = *sha, .precision = TensorType::F16};
}

}  // namespace

TEST_CASE("DistilDRBA fusionné : la chaîne Vulkan contre le DistilDRBA entier", "[vk_backend][.drba_fused]") {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("modèle absent : " << onnx.string());
  // Sans matrices aussi : X_1 et X_2 y sont écrits en Nhwc16 par leur colle, comme avec. Le bloc 2 sommé en
  // float16 (défaut avec matrices, comme la queue du natif CUDA) ou sous la porte stricte ; sans matrices, la
  // porte stricte seule : la combinaison n'est pas générée plutôt que sautée, car l'étape des moteurs
  // fusionnés de ci.yml refuse tout cas sauté.
  const auto [trials, sums16] = GENERATE(table<std::uint32_t, bool>({
      {0U, false},
      {0U, true},
      {kTrialVkNoMatrix, false},
  }));
  CAPTURE(trials, sums16);
  TempDir dir("kirari-drba-fused-vk");
  std::unique_ptr<VulkanBackend> backend =
      make_backend(dir.path() / "cache", {.drba_tail_strict = !sums16}, trials);
  if (!backend->capabilities().drba_fused) SKIP("appareil sans stockage 16 bits");
  constexpr int h = 64;
  constexpr int w = 128;
  const Shape input_shape{.dims = {1, 7, h, w}};
  Progress progress;
  const auto manifest = onnx::derive_drba_fused(onnx, dir.path(), h, w);
  REQUIRE(manifest);
  auto fused_artifact = backend->build(spec_of(*manifest), fixed(input_shape), progress);
  if (!fused_artifact) FAIL(fused_artifact.error().detail);
  auto fused = backend->load(*fused_artifact);
  if (!fused) FAIL(fused.error().detail);
  REQUIRE((*fused)->input_names().size() == 2);
  // Le DistilDRBA entier, aux dimensions fixées comme le lecteur le charge (deux entrées : figé).
  const auto bytes = onnx::read_onnx_bytes(onnx);
  REQUIRE(bytes);
  const std::vector<onnx::NamedDim> dims{{"H", h}, {"W", w}};
  const auto static_bytes = onnx::with_fixed_dims(*bytes, dims);
  REQUIRE(static_bytes);
  const fs::path static_onnx = dir.path() / "distil_drba_v2_lite-fixe.onnx";
  {
    std::ofstream out(static_onnx, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(static_bytes->data()),
              static_cast<std::streamsize>(static_bytes->size()));
  }
  auto whole_artifact = backend->build(spec_of(static_onnx), fixed(input_shape), progress);
  if (!whole_artifact) FAIL(whole_artifact.error().detail);
  auto whole = backend->load(*whole_artifact);
  if (!whole) FAIL(whole.error().detail);

  const auto img0 = drawing(h, w, 0);
  const auto img1 = drawing(h, w, 4);
  const auto img2 = drawing(h, w, 8);
  auto in01 = rgb_tensor(*backend, w, h, TensorType::F16, 7);
  auto in12 = rgb_tensor(*backend, w, h, TensorType::F16, 7);
  const std::array inputs{in01->tensor(), in12->tensor()};
  const auto run = [&](Engine& engine, int planes) {
    auto out = rgb_tensor(*backend, w, h, TensorType::F16, planes);
    std::unique_ptr<TensorBuffer> mask;
    std::vector<Tensor> all{out->tensor()};
    if (planes == 4) {
      mask = rgb_tensor(*backend, w, h, TensorType::F16, 1);
      all.push_back(mask->tensor());
    }
    for (int i = 0; i < 2; ++i) REQUIRE(backend->enqueue(engine, inputs, all));  // le second rejoue
    return planes_from(read_tensor(*backend, out->tensor(), static_cast<std::size_t>(planes * h * w * 2)), w,
                       h, planes, TensorType::F16);
  };
  // D6 : les mêmes images à un autre instant, annoncé par next_times_only : l'encodeur et post sautés.
  const auto times_only = [&](float tau) {
    write_tensor(*backend, in01->tensor(), planes_bytes(pair_of(img0, img1, h, w, tau), TensorType::F16));
    write_tensor(*backend, in12->tensor(), planes_bytes(pair_of(img1, img2, h, w, tau), TensorType::F16));
    auto out = rgb_tensor(*backend, w, h, TensorType::F16, 3);
    std::array all{out->tensor()};
    (*fused)->next_times_only();
    REQUIRE(backend->enqueue(**fused, inputs, all));
    return planes_from(read_tensor(*backend, out->tensor(), static_cast<std::size_t>(3 * h * w * 2)), w, h, 3,
                       TensorType::F16);
  };
  for (const auto& [tau, reuse] :
       {std::pair{0.5F, false}, std::pair{1.25F, false}, std::pair{0.75F, true}, std::pair{0.25F, true}}) {
    write_tensor(*backend, in01->tensor(), planes_bytes(pair_of(img0, img1, h, w, tau), TensorType::F16));
    write_tensor(*backend, in12->tensor(), planes_bytes(pair_of(img1, img2, h, w, tau), TensorType::F16));
    const auto want = run(**whole, 3);
    const auto got = reuse ? times_only(tau) : run(**fused, 3);
    double square = 0.0;
    double worst = 0.0;
    std::size_t count = 0;
    for (std::size_t c = 0; c < 3; ++c) {
      for (std::size_t i = 0; i < want[c].data.size(); ++i) {
        const double d = static_cast<double>(got[c].data[i]) - static_cast<double>(want[c].data[i]);
        square += d * d;
        worst = worse(worst, std::abs(d));
        ++count;
      }
    }
    const double mse = square / static_cast<double>(count);
    const double psnr = mse == 0.0 ? 200.0 : 10.0 * std::log10(1.0 / mse);
    WARN("tau " << tau << (reuse ? " (temps seul)" : "") << " : PSNR " << psnr
                << " dB contre le DistilDRBA entier, écart maximal " << worst);
    CHECK(psnr >= 50.0);
    if (!reuse) {
      // Contre une référence qui ne passe par aucun noyau Vulkan : l'interpréteur, en float (A45-11).
      const auto reference = interpreter_planes(
          static_onnx, {pair_of(img0, img1, h, w, tau), pair_of(img1, img2, h, w, tau)}, h, w, 3);
      const double fidelity = planes_psnr(got, reference);
      WARN("tau " << tau << " : PSNR " << fidelity << " dB contre l'interpréteur en float");
      CHECK(fidelity >= 55.0);
    }
  }
  // La variante mouvement, à tau 0,5 : le flot et le masque du warp final, rejoués par le warp de référence
  // (l'image du centre par le flot 0-1 et le masque, celle du côté par le flot 2-3, comme
  // interpolate_drba_motion), contre l'image du DistilDRBA entier (S3-06).
  write_tensor(*backend, in01->tensor(), planes_bytes(pair_of(img0, img1, h, w, 0.5F), TensorType::F16));
  write_tensor(*backend, in12->tensor(), planes_bytes(pair_of(img1, img2, h, w, 0.5F), TensorType::F16));
  auto flow_out = rgb_tensor(*backend, w, h, TensorType::F16, 4);
  auto mask_out = rgb_tensor(*backend, w, h, TensorType::F16, 1);
  std::array outputs{flow_out->tensor(), mask_out->tensor()};
  REQUIRE(backend->enqueue(**fused, inputs, outputs));
  const auto flow =
      planes_from(read_tensor(*backend, flow_out->tensor(), static_cast<std::size_t>(4 * h * w * 2)), w, h, 4,
                  TensorType::F16);
  const auto mask =
      planes_from(read_tensor(*backend, mask_out->tensor(), static_cast<std::size_t>(h * w * 2)), w, h, 1,
                  TensorType::F16);
  float largest = 0.0F;
  for (const auto& plane : flow)
    for (const float v : plane.data) largest = std::max(largest, std::abs(v));
  CHECK(largest < 64.0F);
  const auto half = [](const std::vector<kernels::PlaneF>& image) {
    std::vector<kernels::PlaneF> out = image;
    for (kernels::PlaneF& plane : out)
      for (float& v : plane.data) v = kernels::ref::round_to_half(v);
    return out;
  };
  const auto replayed = motion_image(half(img1), half(img0), flow, mask[0], true);
  const double psnr = planes_psnr(replayed, run(**whole, 3));
  WARN("mouvement : PSNR " << psnr << " dB, le warp de référence contre le DistilDRBA entier");
  CHECK(psnr >= 55.0);  // 76,7 dB mesurés sous lavapipe
}

}  // namespace kirari::gpu::vk::test
