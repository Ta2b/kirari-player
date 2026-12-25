// Output ring: the final frames that gpu writes and that render (main thread) presents. Part of core_types:
// standard library only.
//
// Protocol of a slot. Each slot has its timeline semaphore, whose values alternate:
// 1. gpu waits for the release value (0 on the first round), writes the slot, then signals ready_value, which
//      is odd, and sends RingFrame to the main thread;
// 2. main waits for ready_value on the GPU, samples the slot, signals ready_value + 1 at the end of its
//      render, then sends release_of(frame) back to gpu: SlotFree{slot, ready_value + 1, generation};
//   3. gpu waits for this value before rewriting the slot.
// A single writer at a time per slot: the sequence of values therefore always increases, as a timeline
// semaphore requires, without either side waiting on the host.
//
// Each received RingFrame returns its slot, even a dropped frame (past epoch, late): main then submits the
// wait for ready_value and the signal of ready_value + 1 without drawing anything, then sends the SlotFree
// back. A slot never returned starves gpu, which only writes into a free slot; a signal from the host, before
// the GPU's, would break the increasing order.
//
// Passing a slot between main and gpu, in both directions: the image is in kRingLayout
// (VK_IMAGE_LAYOUT_GENERAL). Toward another API (CUDA), main releases it to VK_QUEUE_FAMILY_EXTERNAL and
// acquires it back from there; on the same VkDevice, without ownership transfer: libplacebo shares its
// images between the families of its pools, and the device is created so that the engines' family is one
// of them (placebo_open.cpp). render creates it sampleable and writable (VK_IMAGE_USAGE_STORAGE_BIT): gpu
// writes it.
//
// A recreated ring (output size or format changed by a new Plan) takes the next generation. gpu stops writing
// the old one as soon as it receives the new one and ignores a SlotFree of another generation. main no longer
// presents a RingFrame of an old generation. The ring is only created when a chain opens, nothing of the old
// one is in flight then: render destroys it at once (PlaceboRing::create).
#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "core/between.h"
#include "core/frame.h"
#include "core/messages.h"
#include "core/types.h"

namespace kirari {

// Rgba16Unorm by default; Rgb10a2Unorm (VK_FORMAT_A2B10G10R10_UNORM_PACK32, half the memory) with
// --ring-rgb10a2. The values cross the backend ABI (gpu/backend.h): 1 stays unused.
enum class RingFormat : std::uint8_t { Rgba16Unorm = 0, Rgb10a2Unorm = 2 };

// Layout of a slot when it passes from main to gpu or from gpu to main: VK_IMAGE_LAYOUT_GENERAL.
inline constexpr std::uint32_t kRingLayout = 1;

// System handle exported by Vulkan for another API (CUDA, D3D11, another VkDevice).
enum class HandleKind : std::uint8_t {
  None,
  OpaqueFd,     // Linux: descriptor (VK_EXTERNAL_*_HANDLE_TYPE_OPAQUE_FD_BIT)
  OpaqueWin32,  // Windows: NT HANDLE (VK_EXTERNAL_*_HANDLE_TYPE_OPAQUE_WIN32_BIT)
};

// The ring's creator owns the original and closes it when the ring is destroyed; a module that imports it
// imports a copy (dup, DuplicateHandle), because importing an fd takes ownership of it.
struct ExportedHandle {
  HandleKind kind = HandleKind::None;
  std::uintptr_t value = 0;  // OpaqueFd: the descriptor; OpaqueWin32: the HANDLE
};

// A ring slot, as render allocated and exported it.
struct RingSlotDesc {
  std::uint32_t index = 0;
  std::uint32_t generation = 0;
  int width = 0;
  int height = 0;
  RingFormat format = RingFormat::Rgba16Unorm;
  std::uint64_t image = 0;          // VkImage, 64-bit non-dispatchable handle
  ExportedHandle memory;            // the image memory
  std::uint64_t memory_size = 0;    // bytes of the exported allocation
  std::uint64_t memory_offset = 0;  // start of the image in the allocation
  // The allocation is dedicated to the image (VkMemoryDedicatedAllocateInfo): CUDA only takes the
  // cudaExternalMemoryDedicated flag in that case. On Windows, the driver also accepts it on memory shared by
  // several images (offset 0) and then reads the image with a wrong layout.
  bool dedicated = false;
  std::uint64_t semaphore = 0;      // timeline VkSemaphore of the slot
  ExportedHandle semaphore_handle;  // the same semaphore, exported
};

// A frame written into the ring, sent by gpu to the main thread.
struct RingFrame {
  std::uint32_t slot = 0;
  std::uint32_t generation = 0;
  std::int64_t pts_us = kNoPts;  // presentation timestamp, microseconds
  // A source shown as is: its own pts, which pts_us leaves for a vsync in Fast mode at a fixed rate, or for
  // an earlier instant of its pair (a pose copied). kNoPts: an interpolated frame. See content_us.
  std::int64_t source_us = kNoPts;
  // The film taken out of a telecine: the instant of the file the frame shows (DecodedFrame::file_us), in
  // proportion between two sources, and that of the source that follows, if the stage already has it. kNoPts:
  // content_us is the file's. See shot_us.
  std::int64_t file_us = kNoPts;
  std::int64_t next_file_us = kNoPts;
  // An interpolated frame: where its picture stands between its sources. Nothing: a source shown as is.
  std::optional<Between> between;
  // The pair the frame comes from: left == right for a source shown as is.
  SourceId left;
  SourceId right;
  // The arriving frame whose pair made this one, under which its cost is counted (LiveSettings::auto_expect);
  // not always right: a held drawing blended into the motion goes toward a later source. A source shown
  // before its pair carries its own number: it does not count there.
  SourceId pair;
  // Instant in the pair, t = t_num / t_den in [0, 1[: 0 is the left source.
  std::int64_t t_num = 0;
  std::int64_t t_den = 1;
  bool repeated = false;  // REPEATED: the frame of an instant already computed, nothing recomputed
  // The pair that ends on this frame was left without intermediate frames on purpose (scene cut, held
  // drawing): the pts gap before it is not a missing frame.
  bool uninterpolated = false;
  // Fast mode: the pts gap that the producer planned since the previous instant (including one skipped for
  // being late); 0: unknown, the expected gap is then the output period. A heavy step, a starved pair or one
  // more vsync wanted by the free grid are not missed frames.
  std::int64_t planned_gap_us = 0;
  // Outside Fast mode: the pts gap between two outputs that the dates of the frame's own pair give; 0:
  // unknown. On a slow passage of a variable-rate file it is longer than the announced rate says, and no
  // frame is missing.
  std::int64_t spacing_us = 0;
  // The frame's sources were debanded before SPAN (KernelOps::deband): the display no longer debands.
  bool debanded = false;
  // The frame's sources were graded at the output of SPAN (chain/run/source_grade.h): the display shows it
  // without going through the grade again, in the color space of the output it was graded for. 0: not graded;
  // otherwise that output's serial (SourceGradeState::output), which the display turns back into its color
  // space: after an HDR/SDR switch, the frames already graded are not those of the new output.
  std::uint32_t graded = 0;
  std::uint32_t epoch = 0;        // from a past epoch: main does not present it, but returns the slot
  std::uint64_t ready_value = 0;  // value of the slot's semaphore to wait for before reading
  // Host instant (host_now_us) when gpu submitted the write of the slot; 0: unknown. main derives the frame
  // latency from it (chain/run/frame_latency.h).
  std::int64_t submitted_us = 0;
  // The pixel shape (SAR, width / height) of the source shown as is, or that ends the pair; 0: it does not
  // say.
  double sample_aspect = 0.0;
  // The AV1 grain of the source shown as is, or that ends the pair, set aside at decoding
  // (DecodedFrame::grain): the display resynthesizes it on the shown frame, with a seed of its own at each
  // instant (render/film_grain.h). Nothing without grain.
  std::shared_ptr<const Av1Grain> grain;
  // That seed (core/film_grain.h, grain_salt): the frame's instant in its pair, or the instant where a source
  // already on screen is shown again, whose t is 0.
  std::uint64_t grain_salt = 0;
};

// The instant of the video the frame shows, for what goes with the picture (flash limiter, subtitles, shots,
// position, seeks). pts_us is when it is due on screen, for what paces it.
constexpr std::int64_t content_us(const RingFrame& frame) {
  return frame.source_us != kNoPts ? frame.source_us : frame.pts_us;
}

// The same among the shots of the pre-analysis and their gains (core/frame.h).
constexpr std::int64_t shot_us(const RingFrame& frame) {
  return frame.file_us != kNoPts ? frame.file_us : content_us(frame);
}

// The frame shows the video past at_us, the content_us of a frame of that epoch: the same source shown again
// at another vsync does not.
constexpr bool shows_past(const RingFrame& frame, std::int64_t at_us, std::uint32_t epoch) {
  return frame.epoch != epoch || content_us(frame) == kNoPts || content_us(frame) > at_us;
}

// From this frame on, the picture takes a change decided after the last frame received (shows_past): or as
// soon as the shot that starts at shot_start_us (shot_us, kNoPts: none), which that frame may already show, a
// held drawing before a cut being not sent.
constexpr bool takes_change(const RingFrame& frame, std::int64_t after_us, std::uint32_t epoch,
                            std::int64_t shot_start_us) {
  return shows_past(frame, after_us, epoch) || (shot_start_us != kNoPts && shot_us(frame) >= shot_start_us);
}

// The SlotFree that returns the slot of a received frame, presented or dropped (step 2 of the protocol).
constexpr SlotFree release_of(const RingFrame& frame) {
  return SlotFree{
      .slot = frame.slot, .semaphore_value = frame.ready_value + 1, .generation = frame.generation};
}

}  // namespace kirari
