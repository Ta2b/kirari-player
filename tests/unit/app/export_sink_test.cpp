// Export through the CUDA sink (export_sink.h) without a GPU: the sink on NV12 host frames held like those of
// NVENC's pool, which blocks it, and the gpu stage that writes its outputs in YUV into the slots' frames
// instead of the ring.
#include "app/play/export/export_sink.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
}

#include "app/play/player/options.h"
#include "chain/run/live_settings.h"
#include "stage_rig.h"

namespace kirari::app::play {
namespace {

constexpr int kWidth = 64;
constexpr int kHeight = 36;

// A fake pool: NV12 host frames of the given size, of which it keeps a reference to know which are still held
// elsewhere.
struct HostPool {
  int width = kWidth;
  int height = kHeight;
  std::vector<AVBufferRef*> made;
  ~HostPool() {
    for (AVBufferRef*& buffer : made) av_buffer_unref(&buffer);
  }
  FrameSource source() {
    return [this]() -> std::expected<kirari::exporter::OwnedFrame, Refusal> {
      kirari::exporter::OwnedFrame frame(av_frame_alloc());
      frame->format = AV_PIX_FMT_NV12;
      frame->width = width;
      frame->height = height;
      if (av_frame_get_buffer(frame.get(), 0) < 0) {
        return std::unexpected(Refusal{RefusalCode::GpuMemoryExhausted, "fake pool"});
      }
      made.push_back(av_buffer_ref(frame->buf[0]));
      return frame;
    };
  }
  // Frames still held outside the fake pool.
  std::size_t held() const {
    std::size_t n = 0;
    for (AVBufferRef* buffer : made) n += av_buffer_get_ref_count(buffer) > 1 ? 1U : 0U;
    return n;
  }
};

ExportSinkSetup setup_for(HostPool& pool, std::uint32_t slots = 4) {
  return sink_setup(pool.source(), {.width = kWidth, .height = kHeight}, exporter::Layout::Nv12,
                    ColorInfo{.matrix = ColorMatrix::Bt709, .siting = ChromaSiting::TopLeft}, slots);
}

}  // namespace

TEST_CASE("CUDA sink: what prevents it, and the stream it writes", "[app][export][sink]") {
  const ExportSize size{.width = 3840, .height = 2160};
  CHECK_FALSE(sink_blocker(true, true, exporter::Layout::P010, ColorMatrix::Bt709, size, size));
  CHECK_FALSE(sink_blocker(true, true, exporter::Layout::Nv12, ColorMatrix::Bt2020Ncl, size, size));
  CHECK(sink_blocker(false, true, exporter::Layout::P010, ColorMatrix::Bt709, size, size));
  CHECK(sink_blocker(true, false, exporter::Layout::P010, ColorMatrix::Bt709, size, size));
  CHECK(sink_blocker(true, true, exporter::Layout::Yuv420p10, ColorMatrix::Bt709, size, size));
  CHECK(sink_blocker(true, true, exporter::Layout::P010, ColorMatrix::Rgb, size, size));
  const auto grain =
      sink_blocker(true, true, exporter::Layout::P010, ColorMatrix::Bt709, size, size, {.av1_grain = true});
  REQUIRE(grain);
  CHECK(*grain == "AV1 grain added back at render");
  // F41-04, F41-03: sharpening and debanding are libplacebo passes the sink cannot apply.
  const auto sharpened =
      sink_blocker(true, true, exporter::Layout::P010, ColorMatrix::Bt709, size, size, {.sharpened = true});
  REQUIRE(sharpened);
  CHECK(*sharpened == "sharpening applied at render");
  CHECK(sink_blocker(true, true, exporter::Layout::P010, ColorMatrix::Bt709, size, size, {.deband = true}));
  // A frame between black bars: the sink fills the whole picture.
  CHECK(sink_blocker(true, true, exporter::Layout::P010, ColorMatrix::Bt709, size, size, {.placed = true}));
  // Anime4K restores the lines at render, at the size of the work image too.
  const auto anime4k =
      sink_blocker(true, true, exporter::Layout::P010, ColorMatrix::Bt709, size, size, {.anime4k = true});
  REQUIRE(anime4k);
  CHECK(*anime4k == "Anime4K applied at render");
  const auto scaled = sink_blocker(true, true, exporter::Layout::P010, ColorMatrix::Bt709,
                                   {.width = 1920, .height = 1080}, size);
  REQUIRE(scaled);
  CHECK(*scaled == "encoded size 1920x1080 differs from the chain output 3840x2160");

  const ExportSinkSetup s = sink_setup(
      {}, size, exporter::Layout::P010,
      ColorInfo{.matrix = ColorMatrix::Bt2020Ncl, .range = ColorRange::Full, .siting = ChromaSiting::TopLeft},
      8);
  CHECK(s.format == kernels::Format::P010);
  CHECK(s.matrix == kernels::Matrix::Bt2020Ncl);
  CHECK(s.range == kernels::Range::Full);
  CHECK(s.siting == kernels::Siting::TopLeft);
  CHECK(s.slots == 8);
}

TEST_CASE("CUDA sink: one frame per slot, taken finished, replaced by a fresh one", "[app][export][sink]") {
  HostPool pool;
  auto sink = ExportSink::open(setup_for(pool));
  REQUIRE(sink);
  REQUIRE((*sink)->slots().size() == 4);
  CHECK(pool.held() == 4);
  for (std::uint32_t i = 0; i < 4; ++i) {
    const RingSlotDesc& desc = (*sink)->slots()[i];
    CHECK(desc.index == i);
    CHECK(desc.width == kWidth);
    CHECK(desc.height == kHeight);
    CHECK(desc.image == 0);
  }
  // The gpu thread receives the slot's frame and its signal.
  const gpu::YuvTarget target = (*sink)->target(2, 5);
  CHECK(target.luma != 0);
  CHECK(target.chroma != 0);
  CHECK(target.luma_pitch >= kWidth);
  CHECK(target.width == kWidth);
  CHECK(target.format == kernels::Format::Nv12);
  CHECK(target.siting == kernels::Siting::TopLeft);
  CHECK(target.dither == kernels::Dither::Bayer8);
  REQUIRE(target.done != nullptr);
  CHECK(target.done_value == 5);
  const RingFrame frame{.slot = 2, .generation = 1, .pts_us = 40'000, .ready_value = 5};
  CHECK_FALSE((*sink)->ready(frame));
  target.done->store(5);  // the backend's callback
  CHECK((*sink)->ready(frame));
  // The finished frame leaves, a new one takes its place: the slot starts again without waiting for the
  // encoder.
  auto taken = (*sink)->take(2);
  REQUIRE(taken);
  CHECK(reinterpret_cast<std::uintptr_t>((*taken)->data[0]) == target.luma);
  CHECK(pool.held() == 5);
  CHECK((*sink)->target(2, 7).luma != target.luma);
  (*sink)->target(2, 7).done->store(7);
  taken->reset();  // the writer encoded it
  CHECK(pool.held() == 4);
  sink->reset();  // all promised writes are signalled: the frames come back
  CHECK(pool.held() == 0);
}

// A pair of the heaviest chain on a modest card takes seconds: the sink waits for its writes as long as the
// GPU keeps signalling some, instead of giving them up after a fixed delay and freeing frames it still
// writes.
TEST_CASE("CUDA sink: slow writes are waited for while signals keep coming", "[app][export][sink]") {
  HostPool pool;
  auto sink = ExportSink::open(setup_for(pool));
  REQUIRE(sink);
  std::atomic<std::uint64_t>* first = (*sink)->target(0, 1).done;
  std::atomic<std::uint64_t>* second = (*sink)->target(1, 1).done;
  CHECK((*sink)->signalled() == 0);
  std::jthread gpu([first, second] {
    std::this_thread::sleep_for(std::chrono::milliseconds(1'500));
    first->store(1, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(1'500));
    second->store(1, std::memory_order_release);
  });
  const auto start = std::chrono::steady_clock::now();
  // Destroyed at once: the second write is signalled 3 s later, beyond a fixed 2 s, but the first one comes
  // in between and shows that the GPU progresses.
  sink->reset();
  CHECK(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(2'900));
  CHECK(pool.held() == 0);
  static_assert(ExportSink::kStallTimeoutUs >= 30'000'000);
}

TEST_CASE("CUDA sink: size, format and slot-count refusals", "[app][export][sink]") {
  HostPool pool;
  ExportSinkSetup none = setup_for(pool, 0);
  CHECK(ExportSink::open(std::move(none)).error().code == RefusalCode::FieldOutOfRange);
  ExportSinkSetup p016 = setup_for(pool);
  p016.format = kernels::Format::P016;
  CHECK(ExportSink::open(std::move(p016)).error().code == RefusalCode::FormatUnsupported);
  // Pool frames smaller than the export: refused, and returned.
  HostPool small;
  small.width = kWidth / 2;
  auto refused = ExportSink::open(setup_for(small));
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::ShapeInvalid);
  CHECK(small.held() == 0);
}

TEST_CASE("gpu stage: with the export sink, each output goes as YUV into its slot's frame",
          "[app][export][sink][stage]") {
  test::StageRig rig;
  test::FakeEngine span{"span", {"input"}, {"output"}};
  test::FakeEngine motion{"rife_motion", {"input"}, {"flow", "mask"}};
  rig.backend.offer_ring_targets(true);  // the sink wins over the ring's direct write
  rig.backend.offer_yuv_targets(true);
  HostPool pool;
  pool.width = kWidth * kSpanFactor;
  pool.height = kHeight * kSpanFactor;
  auto sink = ExportSink::open(sink_setup(pool.source(), {.width = pool.width, .height = pool.height},
                                          exporter::Layout::Nv12, ColorInfo{}, 4));
  REQUIRE(sink);
  auto live = std::make_shared<LiveSettings>();
  live->set_rife_factor(Factor{.num = 2, .den = 1});
  UpscaleSetup setup{.backend = &rig.backend,
                     .engine = &span,
                     .rife_motion = &motion,
                     .live = live,
                     .source_width = kWidth,
                     .source_height = kHeight,
                     .warp_after_span = true,
                     .slots = (*sink)->slots(),
                     .yuv_slots = *sink};
  auto started = UpscaleStage::start(rig.init(), std::move(setup));
  REQUIRE(started);
  rig.stage = std::move(*started);
  for (std::uint32_t id = 1; id <= 3; ++id)
    REQUIRE(rig.push(test::host_frame(id, kWidth, kHeight, std::int64_t{id} * 40'000)));
  REQUIRE(rig.collect(5));  // four slots: each returned as soon as its frame is received
  std::vector<RingFrame> frames = rig.sink.frames();
  rig.stage.reset();
  const std::vector<test::YuvWritten> written = rig.backend.yuv_written();
  REQUIRE(written.size() == frames.size());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    INFO("output " << i);
    CHECK(written[i].done_value == frames[i].ready_value);
    CHECK((*sink)->ready(frames[i]));
  }
  CHECK(rig.backend.written().empty());  // neither write_ring nor a warp in the ring
  CHECK(rig.backend.count("warp_blend_ring") == 0);
  CHECK(rig.backend.count("warp_blend") == 2);
  CHECK(rig.backend.count("write_yuv") == frames.size());
  CHECK(rig.backend.count("enqueue_ring") == 0);  // in export, the YUV path is unchanged
  CHECK(rig.reported().empty());
}

TEST_CASE("gpu stage: the export sink requires the backend's write_yuv", "[app][export][sink][stage]") {
  test::StageRig rig;
  test::FakeEngine span{"span", {"input"}, {"output"}};
  HostPool pool;
  pool.width = kWidth * kSpanFactor;
  pool.height = kHeight * kSpanFactor;
  auto sink = ExportSink::open(sink_setup(pool.source(), {.width = pool.width, .height = pool.height},
                                          exporter::Layout::Nv12, ColorInfo{}, 4));
  REQUIRE(sink);
  UpscaleSetup setup{.backend = &rig.backend,
                     .engine = &span,
                     .source_width = kWidth,
                     .source_height = kHeight,
                     .slots = (*sink)->slots(),
                     .yuv_slots = *sink};
  auto started = UpscaleStage::start(rig.init(), std::move(setup));
  REQUIRE_FALSE(started);
  CHECK(started.error().code == RefusalCode::FormatUnsupported);
}

}  // namespace kirari::app::play
