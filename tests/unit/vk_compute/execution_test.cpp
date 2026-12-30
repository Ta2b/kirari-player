// Execution: replayed recording, timeline semaphores, barriers, Recorder refusals and pipeline cache.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <span>
#include <stop_token>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/compute/descriptors.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/spirv_access.h"
#include "gpu/vulkan/compute/sync.h"
#include "kirari_vk_compute_spirv.h"
#include "rig.h"
#include "transfer_kernel.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

// Two dependent dispatches: inverse PQ into an intermediate tensor, then PQ EOTF.
std::unique_ptr<Recording> round_trip(Rig& rig, const TensorView& src, const TensorView& middle,
                                      const TensorView& dst) {
  return record(rig, [&](Recorder& r) -> Done {
    if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, src, middle); !ok) return ok;
    return transfer(rig, r, TransferOp::PqEotf, middle, dst);
  });
}

}  // namespace

TEST_CASE("execution: a replayed recording gives the same result", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(33, 17, 5, 0.0F, 1000.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 33, 17, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 33, 17, 3, Precision::F32);
  const std::unique_ptr<Recording> recording = round_trip(rig, src.view, middle.view, dst.view);
  CHECK(recording->dispatches() == 2);
  run(rig, *recording);
  const kernels::RgbImage first = download_rgb(rig, dst);
  // The second pass reads what the first writes: without a barrier, the round trip would fail.
  CHECK(max_abs_diff(first, image) <= 1000.0F * 1e-3F);
  for (int replay = 0; replay < 3; ++replay) {
    run(rig, *recording);
    CHECK(download_rgb(rig, dst) == first);
  }
  CHECK(recording->submitted() == 4);
  // The replay reads its inputs again: a new frame gives a new result.
  const kernels::RgbImage other = synthetic_rgb(33, 17, 6, 0.0F, 1000.0F);
  TensorBuffer replacement = upload_rgb(rig, other, Precision::F32);
  write_bytes(rig, src.buffer, read_bytes(rig, replacement.buffer, src.view.buffer.size));
  run(rig, *recording);
  const kernels::RgbImage second = download_rgb(rig, dst);
  CHECK(max_abs_diff(second, other) <= 1000.0F * 1e-3F);
  CHECK(max_abs_diff(second, first) > 1.0F);
}

TEST_CASE("execution: a recording larger than its first descriptor pool", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(33, 17, 5, 0.0F, 1000.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 33, 17, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 33, 17, 3, Precision::F32);
  // One set and two buffers per pool: the second dispatch opens the second pool.
  Recorder recorder =
      require_value(Recorder::begin(*rig.context, *rig.memory, {.sets = 1, .buffers = 2, .images = 1}));
  require_ok(transfer(rig, recorder, TransferOp::PqInverseEotf, src.view, middle.view));
  require_ok(transfer(rig, recorder, TransferOp::PqEotf, middle.view, dst.view));
  const std::unique_ptr<Recording> recording = require_value(recorder.finish());
  CHECK(recording->dispatches() == 2);
  for (int replay = 0; replay < 2; ++replay) {
    run(rig, *recording);
    CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1000.0F * 1e-3F);
  }
}

TEST_CASE("execution: a retired recording lives until the end of its last run", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(33, 17, 5, 0.0F, 1000.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 33, 17, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 33, 17, 3, Precision::F32);
  RetiredRecordings retired;
  // Never submitted: stopped, freed at once.
  retired.retire(round_trip(rig, src.view, middle.view, dst.view));
  CHECK(retired.size() == 0);
  // Still in the batch: kept without waiting, then freed once executed.
  std::unique_ptr<Recording> recording = round_trip(rig, src.view, middle.view, dst.view);
  require_ok(rig.context->enqueue(*recording));
  const TimelinePoint last = recording->last_run();
  CHECK_FALSE(recording->idle());
  retired.retire(std::move(recording));
  CHECK(retired.size() == 1);
  retired.collect();
  CHECK(retired.size() == 1);
  require_ok(rig.context->wait_on_host(last));
  retired.collect();
  CHECK(retired.size() == 0);
  CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1000.0F * 1e-3F);
}

// A refused flush (the upload thread gone) cancels its batch: the signals go out without the commands, so
// that a wait does not hang, and no recording destroyed afterwards stays in the batch.
TEST_CASE("execution: a refused flush cancels its batch", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(16, 8, 5, 0.0F, 1000.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 16, 8, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 16, 8, 3, Precision::F32);
  std::unique_ptr<Recording> recording = round_trip(rig, src.view, middle.view, dst.view);
  require_ok(rig.context->enqueue(*recording));
  const TimelinePoint last = recording->last_run();
  rig.context->before_flush([]() -> Done { return refuse(RefusalCode::DeviceLost, "upload thread gone"); });
  require_refusal(rig.context->flush(), RefusalCode::DeviceLost);
  // Nothing left to submit: the hook is not called again, and the signal already went out.
  require_ok(rig.context->wait_on_host(last));
  recording.reset();
  rig.context->before_flush({});
  require_ok(rig.context->flush());
}

TEST_CASE("execution: a barrier between dependent commands only", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(24, 20, 3, 0.0F, 1000.0F);
  const kernels::RgbImage other = synthetic_rgb(24, 20, 4, 0.0F, 1000.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer src2 = upload_rgb(rig, other, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 24, 20, 3, Precision::F32);
  TensorBuffer aside = tensor_target(rig, 24, 20, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 24, 20, 3, Precision::F32);
  // Three dispatches: the second touches nothing of the first (no barrier), the third reads what the first
  // wrote (one barrier).
  const std::unique_ptr<Recording> recording = record(rig, [&](Recorder& r) -> Done {
    if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, src.view, middle.view); !ok) return ok;
    if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, src2.view, aside.view); !ok) return ok;
    return transfer(rig, r, TransferOp::PqEotf, middle.view, dst.view);
  });
  CHECK(recording->dispatches() == 3);
  CHECK(recording->barriers() == 1);
  run(rig, *recording);
  CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1000.0F * 1e-3F);
  // A fill of a touched range places its barrier; of another range, none.
  const std::unique_ptr<Recording> fills = record(rig, [&](Recorder& r) -> Done {
    if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, src.view, middle.view); !ok) return ok;
    if (auto ok = r.fill(aside.view.buffer, 0); !ok) return ok;
    return r.fill(middle.view.buffer, 0);
  });
  CHECK(fills->barriers() == 1);
  // A copy waits for what it reads, and only then: the next one reads the same range.
  const std::unique_ptr<Recording> copies = record(rig, [&](Recorder& r) -> Done {
    if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, src.view, middle.view); !ok) return ok;
    if (auto ok = r.copy(middle.view.buffer, aside.view.buffer); !ok) return ok;
    return r.copy(middle.view.buffer, dst.view.buffer);
  });
  CHECK(copies->barriers() == 1);
  run(rig, *copies);
  CHECK(max_abs_diff(download_rgb(rig, aside), download_rgb(rig, middle)) == 0.0F);
  CHECK(max_abs_diff(download_rgb(rig, dst), download_rgb(rig, middle)) == 0.0F);
  // Two reads of the same buffer (readonly binding of the shader) do not get in each other's way; writing
  // what an earlier dispatch only read needs the barrier.
  const std::unique_ptr<Recording> reads = record(rig, [&](Recorder& r) -> Done {
    if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, src.view, middle.view); !ok) return ok;
    if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, src.view, aside.view); !ok) return ok;
    return transfer(rig, r, TransferOp::PqEotf, src2.view, src.view);
  });
  CHECK(reads->dispatches() == 3);
  CHECK(reads->barriers() == 1);
  run(rig, *reads);
  CHECK(max_abs_diff(download_rgb(rig, middle), download_rgb(rig, aside)) == 0.0F);
}

TEST_CASE("execution: pieces go beside the commands that wait", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(24, 20, 3, 0.0F, 1000.0F);
  const kernels::RgbImage other = synthetic_rgb(24, 20, 4, 0.0F, 1000.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer src2 = upload_rgb(rig, other, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 24, 20, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 24, 20, 3, Precision::F32);
  TensorBuffer aside = tensor_target(rig, 24, 20, 3, Precision::F32);
  TensorBuffer back = tensor_target(rig, 24, 20, 3, Precision::F32);
  const auto piece = [&](TransferOp op, const TensorView& from, const TensorView& to) {
    return [&rig, op, from, to](Recorder& r) { return transfer(rig, r, op, from, to); };
  };
  // Three dispatches in a row, and two pieces of which the second one reads what the first one writes: the
  // two barriers of the row are enough.
  const auto row = [&](std::vector<Recorder::Piece> pieces) {
    return record(rig, [&, pieces](Recorder& r) -> Done {
      r.beside(pieces);
      if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, src.view, middle.view); !ok) return ok;
      if (auto ok = transfer(rig, r, TransferOp::PqEotf, middle.view, dst.view); !ok) return ok;
      if (auto ok = transfer(rig, r, TransferOp::PqInverseEotf, dst.view, middle.view); !ok) return ok;
      return r.settle();
    });
  };
  const Recorder::Piece away = piece(TransferOp::PqInverseEotf, src2.view, aside.view);
  const Recorder::Piece home = piece(TransferOp::PqEotf, aside.view, back.view);
  const std::unique_ptr<Recording> both = row({away, home});
  CHECK(both->dispatches() == 5);
  CHECK(both->barriers() == 2);
  run(rig, *both);
  CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1000.0F * 1e-3F);
  CHECK(max_abs_diff(download_rgb(rig, back), other) <= 1000.0F * 1e-3F);
  // More pieces than barriers: settle records the last one, which waits for the one before it.
  const std::unique_ptr<Recording> more =
      row({away, home, piece(TransferOp::PqInverseEotf, back.view, aside.view)});
  CHECK(more->dispatches() == 6);
  CHECK(more->barriers() == 3);
}

TEST_CASE("execution: the readonly bindings read in the SPIR-V", "[vk_compute][execution][no_device]") {
  // transfer: readonly source (0), writeonly destination (1).
  CHECK(spirv_readonly_bindings(transfer_spirv()) == 0b01U);
  // gmfss_splat: source, motion and instant read (0, 1, 3), sums read and written (2).
  CHECK(spirv_readonly_bindings(spirv::words("gmfss_splat_f16")) == 0b1011U);
  // rife_fused_glue: instant read (0), X written (1); its images are the caller's to declare.
  CHECK(spirv_readonly_bindings(spirv::words("rife_fused_glue_f16")) == 0b01U);
  CHECK(spirv_readonly_bindings({}) == 0U);
}

TEST_CASE("execution: the recordings of a batch share a VkSubmitInfo", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(16, 16, 7, 0.0F, 1.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer middle2 = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer dst2 = tensor_target(rig, 16, 16, 3, Precision::F32);
  const std::unique_ptr<Recording> a = round_trip(rig, src.view, middle.view, dst.view);
  const std::unique_ptr<Recording> b = round_trip(rig, src.view, middle2.view, dst2.view);
  // a, b, then a replayed: its wait on its first execution is signalled by the group, which already orders
  // it; a single VkSubmitInfo.
  const std::uint64_t submits = rig.context->queue_submits();
  const std::uint64_t infos = rig.context->submit_infos();
  require_ok(rig.context->enqueue(*a));
  require_ok(rig.context->enqueue(*b));
  require_ok(rig.context->enqueue(*a));
  require_ok(rig.context->flush());
  CHECK(rig.context->queue_submits() == submits + 1);
  CHECK(rig.context->submit_infos() == infos + 1);
  // The signals of the same VkSubmitInfo are not seen at once by the host: lavapipe sets them one after the
  // other, and under load b can still be 0 when a is 2.
  require_ok(rig.context->wait_on_host(a->last_run()));
  require_ok(rig.context->wait_on_host(b->last_run()));
  CHECK(require_value(a->runs().value()) == 2);
  CHECK(require_value(b->runs().value()) == 1);
  CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1e-3F);
  CHECK(max_abs_diff(download_rgb(rig, dst2), image) <= 1e-3F);
  // A wait from elsewhere opens a group: a goes out without waiting for b's gate. The two host read-backs
  // above each submitted their copy: the count restarts from here.
  TimelineSemaphore gate = require_value(TimelineSemaphore::create(*rig.context, 0));
  const std::array waits{gate.at(1)};
  const std::uint64_t before_gate = rig.context->submit_infos();
  require_ok(rig.context->enqueue(*a));
  require_ok(rig.context->enqueue(*b, waits));
  require_ok(rig.context->flush());
  CHECK(rig.context->submit_infos() == before_gate + 2);
  require_ok(rig.context->wait_on_host(a->last_run()));
  CHECK(require_value(a->runs().value()) == 3);
  CHECK(require_value(b->runs().value()) == 1);
  require_ok(gate.signal(1));
  require_ok(rig.context->wait_on_host(b->last_run()));
  CHECK(require_value(b->runs().value()) == 2);
}

TEST_CASE("execution: submissions chained on the GPU side, a single host wait", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(64, 64, 9, 0.0F, 1.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 64, 64, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 64, 64, 3, Precision::F32);
  const std::unique_ptr<Recording> recording = round_trip(rig, src.view, middle.view, dst.view);
  const std::uint64_t waits = rig.context->host_waits();
  for (int i = 0; i < 5; ++i) require_ok(rig.context->submit(*recording));
  // No submission waited for the host: each one waits for the previous one on the runs semaphore.
  CHECK(rig.context->host_waits() == waits);
  CHECK(recording->last_run().value == 5);
  require_ok(rig.context->wait_on_host(recording->last_run()));
  CHECK(rig.context->host_waits() == waits + 1);
  CHECK(require_value(recording->runs().value()) == 5);
}

TEST_CASE("execution: the host wait polls the value first, then blocks", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(32, 32, 4, 0.0F, 1.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 32, 32, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 32, 32, 3, Precision::F32);
  const std::unique_ptr<Recording> recording = round_trip(rig, src.view, middle.view, dst.view);
  const std::uint64_t waits = rig.context->host_waits();
  require_ok(rig.context->submit(*recording));
  // A short execution: polling sees it finished, or the blocking wait takes over.
  require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(10), kQueryBeforeWait));
  CHECK(rig.context->host_waits() == waits + 1);
  CHECK(require_value(recording->runs().value()) == 1);
  CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1e-3F);
  // A point never signalled: polling runs out, the blocking wait expires and cites its call.
  TimelineSemaphore never = require_value(TimelineSemaphore::create(*rig.context, 0));
  const Done late = rig.context->wait_on_host(never.at(1), std::chrono::milliseconds(1), kQueryBeforeWait);
  require_refusal(late, RefusalCode::VulkanCallFailed);
  CHECK(late.error().detail.find("vkWaitSemaphores") != std::string::npos);
}

TEST_CASE("execution: wait and signal of external timeline semaphores", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(16, 16, 2, 0.0F, 1.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 16, 16, 3, Precision::F32);
  const std::unique_ptr<Recording> recording = round_trip(rig, src.view, middle.view, dst.view);
  TimelineSemaphore gate = require_value(TimelineSemaphore::create(*rig.context, 0));
  TimelineSemaphore done = require_value(TimelineSemaphore::create(*rig.context, 0));
  const std::array waits{gate.at(1)};
  const std::array signals{done.at(5)};
  require_ok(rig.context->submit(*recording, waits, signals));
  // The GPU waits for the gate: nothing is signalled as long as the host does not open it.
  CHECK(require_value(done.value()) == 0);
  CHECK(require_value(recording->runs().value()) == 0);
  require_ok(gate.signal(1));
  require_ok(rig.context->wait_on_host(done.at(5)));
  CHECK(require_value(done.value()) == 5);
  CHECK(require_value(recording->runs().value()) == 1);
  CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1e-3F);
  // A host wait that expires is a refusal that cites the call.
  const Done late = rig.context->wait_on_host(done.at(6), std::chrono::milliseconds(1));
  require_refusal(late, RefusalCode::VulkanCallFailed);
  CHECK(late.error().detail.find("vkWaitSemaphores") != std::string::npos);
  CHECK(late.error().detail.find("VK_TIMEOUT") != std::string::npos);
}

// A resource destroyed late only looks at stalled(): as long as one of the submissions waited for in vain
// still runs, the end of another one must not lift it, or the buffers of the first go under the GPU's reads.
TEST_CASE("execution: a finished resource does not rearm a GPU still at work", "[vk_compute][execution]") {
  Rig rig = make_rig({.settle_floor = std::chrono::milliseconds(50)});
  const kernels::RgbImage image = synthetic_rgb(16, 16, 2, 0.0F, 1.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 16, 16, 3, Precision::F32);
  TimelineSemaphore gate = require_value(TimelineSemaphore::create(*rig.context, 0));
  const std::unique_ptr<Recording> early = round_trip(rig, src.view, middle.view, dst.view);
  const std::unique_ptr<Recording> late = round_trip(rig, src.view, middle.view, dst.view);
  require_ok(rig.context->submit(*early));
  require_ok(rig.context->wait_on_host(early->last_run()));
  const std::array waits{gate.at(1)};
  require_ok(rig.context->submit(*late, waits));

  CHECK_FALSE(rig.context->settle(late->last_run()));
  REQUIRE(rig.context->stalled());
  CHECK(rig.context->settle(early->last_run()));  // finished: this one can go
  CHECK(rig.context->stalled());                  // but the other still runs

  require_ok(gate.signal(1));
  require_ok(rig.context->wait_on_host(late->last_run()));
  CHECK(rig.context->settle(early->last_run()));  // nothing runs any more: rearmed, whoever asks
  CHECK_FALSE(rig.context->stalled());
}

TEST_CASE("execution: the drain outlasts the end-of-life timeout", "[vk_compute][execution]") {
  Rig rig = make_rig({.settle_floor = std::chrono::milliseconds(20)});
  const kernels::RgbImage image = synthetic_rgb(16, 16, 2, 0.0F, 1.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 16, 16, 3, Precision::F32);
  TimelineSemaphore gate = require_value(TimelineSemaphore::create(*rig.context, 0));
  const std::unique_ptr<Recording> slow = round_trip(rig, src.view, middle.view, dst.view);
  const std::array waits{gate.at(1)};
  require_ok(rig.context->submit(*slow, waits));
  CHECK_FALSE(rig.context->settle(slow->last_run()));  // taken as stuck
  bool signalled = false;
  std::jthread gpu([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    signalled = gate.signal(1).has_value();
  });
  rig.context->drain();
  CHECK(slow->idle());
  CHECK_FALSE(rig.context->stalled());
  gpu.join();
  CHECK(signalled);
}

TEST_CASE("execution: a refused vkQueueSubmit does not freeze what follows (A45-05)",
          "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(16, 16, 4, 0.0F, 1.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 16, 16, 3, Precision::F32);
  const std::unique_ptr<Recording> recording = round_trip(rig, src.view, middle.view, dst.view);
  TimelineSemaphore done = require_value(TimelineSemaphore::create(*rig.context, 0));
  require_ok(rig.context->submit(*recording));

  // The card briefly out of memory: the submission is refused, and says so.
  rig.context->fail_next_submits(1);
  const std::array signals{done.at(3)};
  const Done refused = rig.context->submit(*recording, {}, signals);
  require_refusal(refused, RefusalCode::GpuMemoryExhausted);
  CHECK(refused.error().detail.find("vkQueueSubmit") != std::string::npos);
  CHECK_FALSE(rig.context->lost());
  // Its signals went out without it: neither the promised execution nor the semaphore from elsewhere stays
  // pending, which used to freeze every following submission.
  CHECK(recording->last_run().value == 2);
  require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(10)));
  require_ok(rig.context->wait_on_host(done.at(3), std::chrono::seconds(10)));
  // What follows runs as before.
  require_ok(rig.context->submit(*recording));
  require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(10)));
  CHECK(require_value(recording->runs().value()) == 3);
  CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1e-3F);
}

TEST_CASE("execution: without catch-up signals, the context is held as lost (A45-05)",
          "[vk_compute][execution]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(16, 16, 5, 0.0F, 1.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 16, 16, 3, Precision::F32);
  const std::unique_ptr<Recording> recording = round_trip(rig, src.view, middle.view, dst.view);
  require_ok(rig.context->submit(*recording));
  require_ok(rig.context->wait_on_host(recording->last_run()));
  // The submission then its signals alone are refused: nothing will send them any more.
  rig.context->fail_next_submits(2);
  require_refusal(rig.context->submit(*recording), RefusalCode::GpuMemoryExhausted);
  CHECK(rig.context->lost());
  CHECK(recording->last_run().value == 1);  // the refused execution is no longer waited for
  // Each following submission is refused at once, without waiting.
  require_refusal(rig.context->submit(*recording), RefusalCode::DeviceLost);
}

TEST_CASE("execution: refusals of the Recorder and of the submissions", "[vk_compute][execution]") {
  Rig rig = make_rig();
  TensorBuffer a = tensor_target(rig, 16, 16, 3, Precision::F32);
  TensorBuffer b = tensor_target(rig, 16, 16, 3, Precision::F32);
  const Pipeline& pipeline = *require_value(rig.pipelines->get({.shader = "transfer",
                                                                .constants = {},
                                                                .buffers = 2,
                                                                .images = 0,
                                                                .push_bytes = 32,
                                                                .spirv = transfer_spirv("transfer")}));
  const std::array<std::byte, 32> push{};
  const std::array buffers{a.view.buffer, b.view.buffer};

  Recorder recorder =
      require_value(Recorder::begin(*rig.context, *rig.memory, {.sets = 1, .buffers = 8, .images = 1}));
  require_refusal(recorder.dispatch(pipeline, std::span(buffers).first(1), {}, push, {1, 1, 1}),
                  RefusalCode::InputMismatch);
  require_refusal(recorder.dispatch(pipeline, buffers, {}, std::span(push).first(16), {1, 1, 1}),
                  RefusalCode::InputMismatch);
  require_refusal(recorder.dispatch(pipeline, buffers, {}, push, {0, 1, 1}), RefusalCode::FeatureUnavailable);
  const std::uint32_t too_many = rig.context->caps().max_workgroup_count[0] + 1U;
  require_refusal(recorder.dispatch(pipeline, buffers, {}, push, {too_many, 1, 1}),
                  RefusalCode::FeatureUnavailable);
  const std::array empty{BufferView{}, b.view.buffer};
  require_refusal(recorder.dispatch(pipeline, empty, {}, push, {1, 1, 1}), RefusalCode::InputMismatch);
  require_refusal(recorder.fill({.buffer = a.view.buffer.buffer, .offset = 2, .size = 8}, 0),
                  RefusalCode::InputMismatch);
  require_refusal(recorder.copy(a.view.buffer, {.buffer = b.view.buffer.buffer, .offset = 0, .size = 8}),
                  RefusalCode::InputMismatch);
  // The pool only holds one set: each dispatch opens another, up to kMaxPools; the next one is refused before
  // the driver.
  for (std::size_t n = 0; n < DescriptorArena::kMaxPools; ++n) {
    require_ok(recorder.dispatch(pipeline, buffers, {}, push, {1, 1, 1}));
  }
  require_refusal(recorder.dispatch(pipeline, buffers, {}, push, {1, 1, 1}), RefusalCode::GpuMemoryExhausted);
  const std::unique_ptr<Recording> recording = require_value(recorder.finish());
  require_refusal(recorder.finish(), RefusalCode::InputMismatch);
  require_refusal(recorder.dispatch(pipeline, buffers, {}, push, {1, 1, 1}), RefusalCode::InputMismatch);

  // A recording is only submitted on its own context.
  Rig other = make_rig();
  require_refusal(other.context->submit(*recording), RefusalCode::InputMismatch);
  const std::array null_wait{TimelinePoint{}};
  require_refusal(rig.context->submit(*recording, null_wait), RefusalCode::InputMismatch);
  require_refusal(rig.context->wait_on_host({}), RefusalCode::InputMismatch);
  // The kernel only touches the limits of its arguments.
  require_refusal(Recorder::begin(*rig.context, *rig.memory, {.sets = 0}), RefusalCode::FieldOutOfRange);
}

TEST_CASE("execution: a misaligned view is refused", "[vk_compute][execution]") {
  Rig rig = make_rig();
  const VkDeviceSize alignment = rig.context->caps().min_storage_buffer_alignment;
  if (alignment <= 4) SKIP("minStorageBufferOffsetAlignment of " << alignment << ": any word offset fits");
  Buffer buffer = make_buffer(rig, 4096);
  const Pipeline& pipeline = *require_value(rig.pipelines->get({.shader = "transfer",
                                                                .constants = {},
                                                                .buffers = 2,
                                                                .images = 0,
                                                                .push_bytes = 32,
                                                                .spirv = transfer_spirv("transfer")}));
  const std::array<std::byte, 32> push{};
  const std::array buffers{BufferView{.buffer = buffer.handle(), .offset = 4, .size = 1024}, buffer.view()};
  Recorder recorder = require_value(Recorder::begin(*rig.context, *rig.memory));
  require_refusal(recorder.dispatch(pipeline, buffers, {}, push, {1, 1, 1}), RefusalCode::InputMismatch);
}

TEST_CASE("pipelines: in-memory cache by shader and constants", "[vk_compute][execution]") {
  Rig rig = make_rig();
  PipelineCache& cache = *rig.pipelines;
  const std::array pq{0U};
  const std::array srgb{5U};
  const PipelineDesc desc{.shader = "transfer",
                          .constants = pq,
                          .buffers = 2,
                          .images = 0,
                          .push_bytes = 32,
                          .spirv = transfer_spirv("transfer")};
  const Pipeline* first = require_value(cache.get(desc));
  CHECK(require_value(cache.get(desc)) == first);
  CHECK(cache.size() == 1);
  PipelineDesc other = desc;
  other.constants = srgb;
  CHECK(require_value(cache.get(other)) != first);
  CHECK(cache.size() == 2);
  CHECK(cache.shader_modules() == 1);
  PipelineDesc wrong = desc;
  wrong.buffers = 3;
  require_refusal(cache.get(wrong), RefusalCode::InputMismatch);
  require_refusal(cache.get({.shader = "absent", .buffers = 1}), RefusalCode::FeatureUnavailable);
  require_refusal(cache.get({.shader = "transfer_f16",
                             .buffers = 2,
                             .push_bytes = 30,
                             .spirv = transfer_spirv("transfer_f16")}),
                  RefusalCode::InputMismatch);
  const std::uint32_t over = rig.context->caps().max_push_constants + 4U;
  require_refusal(cache.get({.shader = "transfer_f16",
                             .buffers = 2,
                             .push_bytes = over,
                             .spirv = transfer_spirv("transfer_f16")}),
                  RefusalCode::FeatureUnavailable);
}

namespace {

// The pipelines of eight transfer functions.
std::vector<PipelineDesc> eight_pipelines() {
  static constexpr std::array<std::uint32_t, 8> kOperations{0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<PipelineDesc> descs;
  for (const std::uint32_t& operation : kOperations) {
    descs.push_back({.shader = "transfer",
                     .constants = std::span(&operation, 1),
                     .buffers = 2,
                     .push_bytes = 32,
                     .spirv = transfer_spirv("transfer")});
  }
  return descs;
}

}  // namespace

TEST_CASE("pipelines: created together, those refused left to get", "[vk_compute][execution]") {
  Rig rig = make_rig();
  PipelineCache& cache = *rig.pipelines;
  const std::vector<PipelineDesc> descs = eight_pipelines();
  const Pipeline* before = require_value(cache.get(descs[3]));
  std::vector<PipelineDesc> asked = descs;
  asked.push_back(descs[5]);
  asked.push_back({.shader = "absent", .buffers = 1});
  cache.prepare(asked);
  CHECK(cache.size() == descs.size());
  CHECK(cache.compiled() == descs.size());  // nothing was given to this cache
  CHECK(cache.shader_modules() == 1);
  std::set<const Pipeline*> distinct;
  for (const PipelineDesc& desc : descs) distinct.insert(require_value(cache.get(desc)));
  CHECK(distinct.size() == descs.size());
  CHECK(require_value(cache.get(descs[3])) == before);
  CHECK(cache.size() == descs.size());
  require_refusal(cache.get(asked.back()), RefusalCode::FeatureUnavailable);
  // They compute: an image goes to PQ and back.
  const kernels::RgbImage image = synthetic_rgb(33, 17, 5, 0.0F, 1000.0F);
  TensorBuffer src = upload_rgb(rig, image, Precision::F32);
  TensorBuffer middle = tensor_target(rig, 33, 17, 3, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 33, 17, 3, Precision::F32);
  run(rig, *round_trip(rig, src.view, middle.view, dst.view));
  CHECK(max_abs_diff(download_rgb(rig, dst), image) <= 1000.0F * 1e-3F);
}

TEST_CASE("pipelines: a rehearsal creates those of a recording, and dispatches nothing",
          "[vk_compute][execution]") {
  Rig rig = make_rig();
  const TensorBuffer src = upload_rgb(rig, synthetic_rgb(32, 16, 5), Precision::F32);
  const TensorBuffer dst = tensor_target(rig, 64, 32, 3, Precision::F32);
  const auto resized = [&](Rig& on) {
    return record(on, [&](Recorder& r) {
      return on.kernels().resize(r, src.view, dst.view, kernels::Filter::Spline36);
    });
  };
  std::unique_ptr<Recording> rehearsed;
  rig.pipelines->rehearse([&] { rehearsed = resized(rig); });
  CHECK(rehearsed->dispatches() == 0);
  CHECK(rig.pipelines->size() == 1);
  const std::unique_ptr<Recording> recording = resized(rig);
  CHECK(recording->dispatches() == 1);
  CHECK(rig.pipelines->size() == 1);
}

TEST_CASE("pipelines: a stop leaves those not begun, the progress is said by the caller",
          "[vk_compute][execution]") {
  Rig rig = make_rig();
  PipelineCache& cache = *rig.pipelines;
  const std::vector<PipelineDesc> descs = eight_pipelines();
  std::stop_source source;
  source.request_stop();
  cache.prepare(descs, {.stop = source.get_token()});
  CHECK(cache.size() == 0);
  (void)require_value(cache.get(descs[0]));
  CHECK(cache.size() == 1);

  std::vector<std::size_t> said;
  const std::thread::id caller = std::this_thread::get_id();
  bool alone = true;
  cache.prepare(descs, {.report = [&](std::size_t done, std::size_t missing) {
                  alone = alone && std::this_thread::get_id() == caller && missing == 7;
                  said.push_back(done);
                }});
  CHECK(alone);
  CHECK(std::ranges::is_sorted(said));
  REQUIRE_FALSE(said.empty());
  CHECK(said.back() == 7);
  CHECK(cache.size() == descs.size());
}
