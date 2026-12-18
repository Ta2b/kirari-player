// KernelOps of the Vulkan backend against the reference kernels/ref, through the contract's interface:
// backend tensors, decoded frames in host memory, ring slot created on the same device. Tolerances of
// kernels/spec/tolerance.h; named refusals of the contract before any submission.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/sync.h"
#include "kernels/ref/color.h"
#include "kernels/ref/detect.h"
#include "kernels/ref/resample.h"
#include "kernels/ref/rife.h"
#include "kernels/ref/warp.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/tolerance.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
namespace k = kirari::kernels;

namespace {

std::vector<TensorType> types_of(const vk::VulkanBackend& backend) {
  std::vector<TensorType> types{TensorType::F32};
  if (backend.profile().target.f16_storage) types.push_back(TensorType::F16);
  return types;
}

k::RgbImage download(vk::VulkanBackend& backend, const TensorBuffer& t, int w, int h) {
  const std::size_t element = t.tensor().type == TensorType::F16 ? 2 : 4;
  return rgb_from(read_tensor(backend, t.tensor(), element * 3 * static_cast<std::size_t>(w * h)), w, h,
                  t.tensor().type);
}

ColorInfo color_of(ColorMatrix m, ColorRange r, ChromaSiting s) {
  return ColorInfo{.matrix = m, .range = r, .siting = s};
}

k::ref::ColorSpec ref_color(const ColorInfo& c) {
  const k::Matrix m = c.matrix == ColorMatrix::Bt601       ? k::Matrix::Bt601
                      : c.matrix == ColorMatrix::Bt2020Ncl ? k::Matrix::Bt2020Ncl
                                                           : k::Matrix::Bt709;
  const k::Siting s = c.siting == ChromaSiting::Center    ? k::Siting::Center
                      : c.siting == ChromaSiting::TopLeft ? k::Siting::TopLeft
                                                          : k::Siting::Left;
  return {
      .matrix = m, .range = c.range == ColorRange::Full ? k::Range::Full : k::Range::Limited, .siting = s};
}

}  // namespace

TEST_CASE("KernelOps : ingestion d'images hôte contre kernels/ref", "[vk_backend][kernels]") {
  TempDir dir("kernels");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  const std::array<ColorInfo, 3> colors{
      color_of(ColorMatrix::Bt709, ColorRange::Limited, ChromaSiting::Left),
      color_of(ColorMatrix::Bt2020Ncl, ColorRange::Full, ChromaSiting::TopLeft),
      color_of(ColorMatrix::Bt601, ColorRange::Limited, ChromaSiting::Center)};
  int n = 0;
  for (const k::Format f : {k::Format::Nv12, k::Format::P010, k::Format::Yuv420p, k::Format::Yuv444p16}) {
    for (const TensorType type : types_of(*backend)) {
      const ColorInfo color = colors[static_cast<std::size_t>(n++) % colors.size()];
      INFO("format " << static_cast<int>(f) << ", type " << static_cast<int>(type));
      const k::YuvImage image = synthetic_yuv(f, 22, 14, static_cast<std::uint32_t>(n));
      const DecodedFrame frame = host_frame(image, color, static_cast<std::uint32_t>(n));
      auto rgb = rgb_tensor(*backend, 22, 14, type);
      const IngestSpec spec;
      require_ok(ops.ingest(frame, spec, rgb->tensor()));
      const auto want = k::ref::yuv_to_rgb(image, ref_color(color), spec.chroma);
      REQUIRE(want);
      CHECK(max_abs_diff(download(*backend, *rgb, 22, 14), stored(*want, type)) <= k::tolerance::kRgbF16);
    }
  }
  // The host crop no longer allocates anything at the second pass: same recordings. The read waits for the
  // end of the first pass, otherwise its transfer memory, still busy, would make it take another (and another
  // recording) depending on the device's speed.
  const k::YuvImage image = synthetic_yuv(k::Format::Nv12, 22, 14, 99);
  auto rgb = rgb_tensor(*backend, 22, 14, TensorType::F32);
  const DecodedFrame frame = host_frame(image, colors[0], 99);
  require_ok(ops.ingest(frame, {}, rgb->tensor()));
  (void)download(*backend, *rgb, 22, 14);
  const std::size_t before = dynamic_cast<vk::VulkanKernelOps&>(ops).recordings();
  require_ok(ops.ingest(frame, {}, rgb->tensor()));
  CHECK(dynamic_cast<vk::VulkanKernelOps&>(ops).recordings() == before);
}

TEST_CASE("KernelOps : les copies d'images hôte passent par le fil d'envoi", "[vk_backend][kernels]") {
  TempDir dir("envoi");
  auto backend = make_backend(dir.path());
  auto& ops = dynamic_cast<vk::VulkanKernelOps&>(*backend->kernels());
  const ColorInfo color = color_of(ColorMatrix::Bt709, ColorRange::Limited, ChromaSiting::Left);
  auto rgb = rgb_tensor(*backend, 48, 32, TensorType::F32);
  // Each ingestion queues its copy without waiting for it; the batch only leaves once they are all done (the
  // read makes it leave), and the image is returned after its copy.
  std::weak_ptr<const FrameData> held;
  for (std::uint32_t n = 1; n <= 4; ++n) {
    const k::YuvImage image = synthetic_yuv(k::Format::Nv12, 48, 32, n);
    const DecodedFrame frame = host_frame(image, color, n);
    held = frame.data;
    require_ok(ops.ingest(frame, {}, rgb->tensor()));
    const auto want = k::ref::yuv_to_rgb(image, ref_color(color), IngestSpec{}.chroma);
    REQUIRE(want);
    CHECK(max_abs_diff(download(*backend, *rgb, 48, 32), stored(*want, TensorType::F32)) <=
          k::tolerance::kRgbF16);
    CHECK(ops.uploads_pending() == 0);
  }
  require_ok(backend->context().wait_on_host(backend->queue().last()));
  auto spare = rgb_tensor(*backend, 48, 32, TensorType::F32);
  require_ok(backend->kernels()->resample(rgb->tensor(), k::Filter::Area,
                                          spare->tensor()));  // reclaim: the retained image is returned
  (void)download(*backend, *rgb, 48, 32);
  CHECK(held.expired());
}

TEST_CASE("KernelOps : la mémoire de la carte se lit pour les statistiques (A45-14)",
          "[vk_backend][kernels]") {
  TempDir dir("memoire");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  const auto before = ops.device_memory();
  if (!before) SKIP("VK_EXT_memory_budget absent de cet appareil");
  CHECK(before->total > 0);
  CHECK(before->used <= before->total);
  // One more tensor does not lower what is taken.
  auto big = rgb_tensor(*backend, 1920, 1080, TensorType::F32);
  const auto after = ops.device_memory();
  REQUIRE(after);
  CHECK(after->total == before->total);
  CHECK(after->used <= after->total);
}

TEST_CASE("KernelOps : refus nommés du contrat", "[vk_backend][kernels]") {
  TempDir dir("refus");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  auto small = rgb_tensor(*backend, 16, 8, TensorType::F32);
  auto big = rgb_tensor(*backend, 32, 16, TensorType::F32);
  require_refusal(ops.resample(small->tensor(), k::Filter::Area, big->tensor()), RefusalCode::ShapeInvalid);
  require_refusal(ops.resample({}, k::Filter::Area, {}), RefusalCode::ShapeInvalid);
  Tensor bytes = small->tensor();
  bytes.type = TensorType::U8;
  require_refusal(ops.resample(bytes, k::Filter::Bilinear, big->tensor()), RefusalCode::FormatUnsupported);
  const Motion motion{.flow = big->tensor(), .mask = big->tensor(), .area = {0, 0, 32, 16}};
  require_refusal(ops.warp_blend(big->tensor(), big->tensor(), motion, 1.0F, big->tensor()),
                  RefusalCode::FieldOutOfRange);
  const DecodedFrame frame =
      host_frame(synthetic_yuv(k::Format::Nv12, 18, 10, 3),
                 color_of(ColorMatrix::Bt709, ColorRange::Limited, ChromaSiting::Left), 3);
  // Smaller, the tensor requests a reduction; larger, it is refused.
  require_refusal(ops.ingest(frame, {}, big->tensor()), RefusalCode::ShapeInvalid);
}

TEST_CASE("KernelOps : rééchantillonnage, sortie de RIFE, warp", "[vk_backend][kernels]") {
  TempDir dir("chaine");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  for (const TensorType type : types_of(*backend)) {
    INFO("type " << static_cast<int>(type));
    // Spline36 resampling upward, Area downward.
    const k::RgbImage image = stored(synthetic_rgb(40, 24, 5), type);
    auto in = rgb_tensor(*backend, 40, 24, type);
    write_tensor(*backend, in->tensor(), rgb_bytes(image, type));
    for (const auto& [w, h, filter] :
         {std::tuple{64, 36, k::Filter::Spline36}, std::tuple{20, 12, k::Filter::Area}}) {
      auto out = rgb_tensor(*backend, w, h, type);
      require_ok(ops.resample(in->tensor(), filter, out->tensor()));
      const auto want = k::ref::resize(image, w, h, filter);
      REQUIRE(want);
      CHECK(max_abs_diff(download(*backend, *out, w, h), stored(*want, type)) <= k::tolerance::kRgbF16);
    }

    // RIFE output: the window of an image padded mod 64 (ref::rife_prepare).
    const k::YuvImage yuv = synthetic_yuv(k::Format::Nv12, 70, 38, 6);
    const k::RifeGeometry g = k::rife_geometry(70, 38);
    auto padded = rgb_tensor(*backend, g.padded_width, g.padded_height, type);
    const auto prepared = k::ref::rife_prepare(yuv, k::Range::Full);
    REQUIRE(prepared);
    const k::RgbImage got_padded = stored(*prepared, type);
    write_tensor(*backend, padded->tensor(), rgb_bytes(got_padded, type));
    auto cropped = rgb_tensor(*backend, 70, 38, type);
    require_ok(ops.rife_crop(padded->tensor(), cropped->tensor()));
    const auto crop = k::ref::rife_crop(got_padded, g);
    REQUIRE(crop);
    CHECK(max_abs_diff(download(*backend, *cropped, 70, 38), *crop) == 0.0F);

    // Warp and blend: motion in a window of larger padded planes.
    const k::RgbImage a = stored(synthetic_rgb(24, 16, 7), type);
    const k::RgbImage b = stored(synthetic_rgb(24, 16, 8), type);
    k::ref::Motion motion{.area = {4, 2, 24, 16}};
    for (std::size_t c = 0; c < 4; ++c)
      motion.flow[c] =
          stored(synthetic_rgb(32, 20, 9 + static_cast<std::uint32_t>(c), -3.0F, 3.0F), type).planes[0];
    motion.mask = stored(synthetic_rgb(32, 20, 13), type).planes[0];
    auto ta = rgb_tensor(*backend, 24, 16, type);
    auto tb = rgb_tensor(*backend, 24, 16, type);
    auto flow = rgb_tensor(*backend, 32, 20, type, 4);
    auto mask = rgb_tensor(*backend, 32, 20, type, 1);
    auto out = rgb_tensor(*backend, 24, 16, type);
    write_tensor(*backend, ta->tensor(), rgb_bytes(a, type));
    write_tensor(*backend, tb->tensor(), rgb_bytes(b, type));
    write_tensor(*backend, flow->tensor(), planes_bytes(motion.flow, type));
    write_tensor(*backend, mask->tensor(), planes_bytes(std::span(&motion.mask, 1), type));
    const Motion m{.flow = flow->tensor(), .mask = mask->tensor(), .area = motion.area};
    for (const float t : {0.5F, 0.25F}) {
      require_ok(ops.warp_blend(ta->tensor(), tb->tensor(), m, t, out->tensor()));
      const auto want = t == 0.5F ? k::ref::warp_blend(a, b, motion) : k::ref::warp_blend_at(a, b, motion, t);
      REQUIRE(want);
      CHECK(max_abs_diff(download(*backend, *out, 24, 16), stored(*want, type)) <= k::tolerance::kWarp);
    }
  }
}

TEST_CASE("KernelOps : un tampon détruit fait oublier ses enregistrements", "[vk_backend][kernels]") {
  // A handle value is reused after destruction: a recording that bound the old buffer is never replayed
  // again, its descriptors carrying the address of returned memory.
  TempDir dir("oubli");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  auto& vulkan = dynamic_cast<vk::VulkanKernelOps&>(ops);
  const k::RgbImage image = stored(synthetic_rgb(40, 24, 5), TensorType::F32);
  auto in = rgb_tensor(*backend, 40, 24, TensorType::F32);
  write_tensor(*backend, in->tensor(), rgb_bytes(image, TensorType::F32));
  auto kept = rgb_tensor(*backend, 20, 12, TensorType::F32);
  auto dropped = rgb_tensor(*backend, 20, 12, TensorType::F32);
  require_ok(ops.resample(in->tensor(), k::Filter::Area, kept->tensor()));
  require_ok(ops.resample(in->tensor(), k::Filter::Area, dropped->tensor()));
  const std::size_t both = vulkan.recordings();
  dropped.reset();
  // Recreated with the same size: often the same handle, and the result must stay correct.
  auto again = rgb_tensor(*backend, 20, 12, TensorType::F32);
  require_ok(ops.resample(in->tensor(), k::Filter::Area, kept->tensor()));
  CHECK(vulkan.recordings() == both - 1);
  require_ok(ops.resample(in->tensor(), k::Filter::Area, again->tensor()));
  CHECK(vulkan.recordings() == both);
  const auto want = k::ref::resize(image, 20, 12, k::Filter::Area);
  REQUIRE(want);
  CHECK(max_abs_diff(download(*backend, *again, 20, 12), stored(*want, TensorType::F32)) <=
        k::tolerance::kRgbF16);
}

TEST_CASE("KernelOps : écriture d'un slot du ring", "[vk_backend][kernels]") {
  TempDir dir("ring");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  auto image = vk::StorageImage::create(backend->context(), backend->memory(), 20, 12);
  if (!image && image.error().code == RefusalCode::FeatureUnavailable) SKIP(describe(image.error()));
  REQUIRE(image);
  auto semaphore = require_value(vk::TimelineSemaphore::create(backend->context(), 0));
  const auto bits = [](auto handle) { return vk::detail::to_bits(handle); };
  const RingSlotDesc slot{.index = 0,
                          .generation = 1,
                          .width = 20,
                          .height = 12,
                          .image = bits(image->image()),
                          .semaphore = bits(semaphore.handle())};
  for (const TensorType type : types_of(*backend)) {
    const k::RgbImage rgb = stored(synthetic_rgb(20, 12, 21, -0.2F, 1.2F), type);
    auto t = rgb_tensor(*backend, 20, 12, type);
    write_tensor(*backend, t->tensor(), rgb_bytes(rgb, type));
    const std::uint64_t wait = type == TensorType::F32 ? 0 : 2;
    if (wait > 0) require_ok(semaphore.signal(wait));  // render returns the slot
    require_ok(ops.write_ring(t->tensor(), slot, {.wait_value = wait, .signal_value = wait + 1}));
    require_ok(backend->context().wait_on_host(semaphore.at(wait + 1)));
    const auto codes = require_value(vk::read_rgba16(backend->context(), backend->memory(), *image));
    const auto want = k::ref::to_rgba16(rgb);
    REQUIRE(want);
    CHECK(codes == *want);
  }
  // Even or decreasing signal, other size: refused.
  auto t = rgb_tensor(*backend, 20, 12, TensorType::F32);
  require_refusal(ops.write_ring(t->tensor(), slot, {.wait_value = 4, .signal_value = 4}),
                  RefusalCode::FieldOutOfRange);
  auto other = rgb_tensor(*backend, 22, 12, TensorType::F32);
  require_refusal(ops.write_ring(other->tensor(), slot, {.wait_value = 4, .signal_value = 5}),
                  RefusalCode::ShapeInvalid);
  // A generation older than the last one written is refused.
  RingSlotDesc old = slot;
  old.generation = 0;
  require_refusal(ops.write_ring(t->tensor(), old, {.wait_value = 4, .signal_value = 5}),
                  RefusalCode::FieldOutOfRange);
}

// The grade before the warp (chain/run/source_grade.h): the written slot is read back into a tensor, to the
// code.
TEST_CASE("KernelOps : relecture d'un slot du ring", "[vk_backend][kernels]") {
  TempDir dir("ring_read");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  auto image = vk::StorageImage::create(backend->context(), backend->memory(), 20, 12);
  if (!image && image.error().code == RefusalCode::FeatureUnavailable) SKIP(describe(image.error()));
  REQUIRE(image);
  auto semaphore = require_value(vk::TimelineSemaphore::create(backend->context(), 0));
  const auto bits = [](auto handle) { return vk::detail::to_bits(handle); };
  const RingSlotDesc slot{.index = 0,
                          .generation = 1,
                          .width = 20,
                          .height = 12,
                          .image = bits(image->image()),
                          .semaphore = bits(semaphore.handle())};
  std::uint64_t wait = 0;
  for (const TensorType type : types_of(*backend)) {
    const k::RgbImage rgb = stored(synthetic_rgb(20, 12, 33, 0.0F, 1.0F), type);
    auto t = rgb_tensor(*backend, 20, 12, type);
    write_tensor(*backend, t->tensor(), rgb_bytes(rgb, type));
    require_ok(ops.write_ring(t->tensor(), slot, {.wait_value = wait, .signal_value = wait + 1}));
    auto back = rgb_tensor(*backend, 20, 12, type);
    require_ok(ops.read_ring(slot, {.wait_value = wait + 1, .signal_value = wait + 2}, back->tensor()));
    require_ok(backend->context().wait_on_host(semaphore.at(wait + 2)));
    // RGBA16 between the two: half a 16-bit code, plus the fp16 rounding for this type.
    const float tolerance = type == TensorType::F32 ? 0.5F / 65535.0F + 1e-6F : k::tolerance::kRgbF16;
    CHECK(max_abs_diff(download(*backend, *back, 20, 12), stored(rgb, TensorType::F32)) <= tolerance);
    wait += 2;
  }
  // Even wait, signal that does not follow, other size: refused.
  auto t = rgb_tensor(*backend, 20, 12, TensorType::F32);
  require_refusal(ops.read_ring(slot, {.wait_value = wait, .signal_value = wait + 1}, t->tensor()),
                  RefusalCode::FieldOutOfRange);
  require_refusal(ops.read_ring(slot, {.wait_value = wait + 1, .signal_value = wait + 3}, t->tensor()),
                  RefusalCode::FieldOutOfRange);
  auto other = rgb_tensor(*backend, 22, 12, TensorType::F32);
  require_refusal(ops.read_ring(slot, {.wait_value = wait + 1, .signal_value = wait + 2}, other->tensor()),
                  RefusalCode::ShapeInvalid);
}

// The recordings of a ring are keyed on the handle of its view. A view of a past generation, destroyed, goes
// into the destruction log: its recording is forgotten, and is not replayed if the driver gives the same
// handle to a following view.
TEST_CASE("KernelOps : les enregistrements d'un ring changé de génération s'oublient",
          "[vk_backend][kernels]") {
  TempDir dir("ring-generations");
  auto backend = make_backend(dir.path());
  auto& vulkan = dynamic_cast<vk::VulkanKernelOps&>(*backend->kernels());
  auto image = vk::StorageImage::create(backend->context(), backend->memory(), 20, 12);
  if (!image && image.error().code == RefusalCode::FeatureUnavailable) SKIP(describe(image.error()));
  REQUIRE(image);
  auto semaphore = require_value(vk::TimelineSemaphore::create(backend->context(), 0));
  const auto bits = [](auto handle) { return vk::detail::to_bits(handle); };
  const k::RgbImage rgb = stored(synthetic_rgb(20, 12, 21, -0.2F, 1.2F), TensorType::F32);
  auto t = rgb_tensor(*backend, 20, 12, TensorType::F32);
  write_tensor(*backend, t->tensor(), rgb_bytes(rgb, TensorType::F32));
  const std::size_t before = vulkan.recordings();
  const std::uint64_t destroyed_before = backend->context().destroyed().mark();
  constexpr std::uint32_t kGenerations = 6;
  for (std::uint32_t generation = 1; generation <= kGenerations; ++generation) {
    const RingSlotDesc slot{.index = 0,
                            .generation = generation,
                            .width = 20,
                            .height = 12,
                            .image = bits(image->image()),
                            .semaphore = bits(semaphore.handle())};
    const std::uint64_t wait = 2ULL * (generation - 1);
    if (wait > 0) require_ok(semaphore.signal(wait));
    require_ok(vulkan.write_ring(t->tensor(), slot, {.wait_value = wait, .signal_value = wait + 1}));
    require_ok(backend->context().wait_on_host(semaphore.at(wait + 1)));
  }
  // The views of past generations are destroyed: each one went into the log (without which the recording
  // keyed on its handle would stay, and would be replayed if the driver gives it again to a following view).
  CHECK(backend->context().destroyed().mark() - destroyed_before >= kGenerations - 2);
  CHECK(vulkan.recordings() - before < kGenerations);
}

TEST_CASE("Voies : les dépendances d'une voie à l'autre se déduisent des tampons", "[vk_backend][kernels]") {
  // The extra lanes take the main queue again if the device lacks physical queues. Each has its timeline and
  // its waits, which the validation layer checks (its synchronization validation too,
  // VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT). Under lavapipe, a single
  // queue: submission order is enough there, the test only bites on a device with several queues.
  TempDir dir("voies");
  auto backend = make_backend(dir.path(), {.alias_lanes = true});
  REQUIRE(backend->capabilities().lanes == 3);
  KernelOps& ops = *backend->kernels();
  // Two input images with distinct values, and their witnesses at 20 × 12 then 10 × 6 (the two lanes used to
  // write the same values, and the image was compared with itself).
  struct Source {
    std::unique_ptr<TensorBuffer> in;
    k::RgbImage half;     // the reduction of in
    k::RgbImage quarter;  // that of half
  };
  std::array<Source, 2> sources;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const k::RgbImage image =
        stored(synthetic_rgb(40, 24, 9 + static_cast<std::uint32_t>(i)), TensorType::F32);
    sources[i].in = rgb_tensor(*backend, 40, 24, TensorType::F32);
    write_tensor(*backend, sources[i].in->tensor(), rgb_bytes(image, TensorType::F32));
    const auto half = k::ref::resize(image, 20, 12, k::Filter::Area);
    REQUIRE(half);
    sources[i].half = stored(*half, TensorType::F32);
    const auto quarter = k::ref::resize(sources[i].half, 10, 6, k::Filter::Area);
    REQUIRE(quarter);
    sources[i].quarter = stored(*quarter, TensorType::F32);
  }
  auto half = rgb_tensor(*backend, 20, 12, TensorType::F32);
  auto quarter = rgb_tensor(*backend, 10, 6, TensorType::F32);
  for (int round = 0; round < 4; ++round) {
    const Source& now = sources[static_cast<std::size_t>(round % 2)];
    const Source& next = sources[static_cast<std::size_t>((round + 1) % 2)];
    // Written on one lane, read on a second, rewritten on a third while the second reads it.
    backend->use_lane(Lane::Upscale);
    require_ok(ops.resample(now.in->tensor(), k::Filter::Area, half->tensor()));
    backend->use_lane(Lane::Interpolate);
    require_ok(ops.resample(half->tensor(), k::Filter::Area, quarter->tensor()));
    backend->use_lane(Lane::Measure);
    require_ok(ops.resample(next.in->tensor(), k::Filter::Area, half->tensor()));
    backend->use_lane(Lane::Upscale);
    INFO("tour " << round);
    // The read saw the first lane's write, and not the third's.
    CHECK(max_abs_diff(download(*backend, *quarter, 10, 6), now.quarter) <= k::tolerance::kRgbF16);
    CHECK(max_abs_diff(download(*backend, *half, 20, 12), next.half) <= k::tolerance::kRgbF16);
  }
}
