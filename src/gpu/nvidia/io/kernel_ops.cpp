// KernelOps of the CUDA backend: ingestion of NVDEC frames or of software decoding (4:2:0, 4:2:2 and 4:4:4,
// chroma upsampled with the requested filter), and ring writing.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda.h>
#include <format>
#include <span>

#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/io/deband_kernels.h"
#include "gpu/nvidia/io/host_upload.h"
#include "gpu/nvidia/io/slice_kernels.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/spec/color.h"

namespace kirari::gpu::cuda {
namespace {

std::unexpected<Refusal> not_here(std::string_view kernel) {
  return refuse(RefusalCode::FormatUnsupported, std::format("{}: not in the CUDA backend", kernel));
}

// The formats the ingestion reads: NVDEC's (interleaved 4:2:0), and the planar YUV of software decoding in
// 4:2:0, 4:2:2 and 4:4:4. scale: the format whose normalization applies (Yuv422p16 stores its codes like
// Yuv444p16); chroma: the chroma layout (slice_kernels.h).
struct IngestFormat {
  kernels::Format scale = kernels::Format::Nv12;
  int chroma = kChroma420;
};

std::optional<IngestFormat> ingest_format(PixelFormat format, bool host) {
  switch (format) {
    case PixelFormat::Nv12:
      return IngestFormat{.scale = kernels::Format::Nv12};
    case PixelFormat::P010:
      return IngestFormat{.scale = kernels::Format::P010};
    case PixelFormat::P016:
      return IngestFormat{.scale = kernels::Format::P016};
    case PixelFormat::Yuv420p:
      if (host) return IngestFormat{.scale = kernels::Format::Yuv420p};
      return std::nullopt;
    case PixelFormat::Yuv420p10:
      if (host) return IngestFormat{.scale = kernels::Format::Yuv420p10};
      return std::nullopt;
    case PixelFormat::Yuv422p16:
      if (host) return IngestFormat{.scale = kernels::Format::Yuv444p16, .chroma = kChroma422};
      return std::nullopt;
    case PixelFormat::Yuv444p16:
      if (host) return IngestFormat{.scale = kernels::Format::Yuv444p16, .chroma = kChroma444};
      return std::nullopt;
    default:
      return std::nullopt;
  }
}

const char* format_refusal(bool host) {
  return host ? "host ingestion: NV12, P010, P016, YUV 4:2:0 8 or 10 bits, 4:2:2 or 4:4:4 16 bits"
              : "ingestion: NV12, P010 or P016 in YUV, upscaling chain";
}

kernels::Siting siting_of(ChromaSiting siting) {
  switch (siting) {
    case ChromaSiting::Left:
      return kernels::Siting::Left;
    case ChromaSiting::Center:
      return kernels::Siting::Center;
    case ChromaSiting::TopLeft:
      return kernels::Siting::TopLeft;
  }
  return kernels::Siting::Left;
}

std::optional<kernels::Matrix> matrix_of(ColorMatrix matrix) {
  switch (matrix) {
    case ColorMatrix::Bt601:
      return kernels::Matrix::Bt601;
    case ColorMatrix::Bt709:
      return kernels::Matrix::Bt709;
    case ColorMatrix::Bt2020Ncl:
      return kernels::Matrix::Bt2020Ncl;
    case ColorMatrix::Rgb:
      return std::nullopt;
  }
  return std::nullopt;
}

kernels::Range range_of(ColorRange range) {
  return range == ColorRange::Full ? kernels::Range::Full : kernels::Range::Limited;
}

}  // namespace

std::expected<void, Refusal> CudaBackend::hold(const DecodedFrame& frame) {
  // Returns to FFmpeg's pool the frames whose ingestion is finished; if there is no room left, waits for the
  // oldest (rare case: the GPU is more than kHeldFrames frames behind).
  Held* free = nullptr;
  for (Held& held : held_) {
    if (held.data && cudaEventQuery(held.done) == cudaSuccess) held.data.reset();
    if (!held.data && free == nullptr) free = &held;
  }
  if (free == nullptr) {
    free = &*std::ranges::min_element(held_, {}, &Held::sequence);
    if (auto ok = wait_event(free->done); !ok) return ok;
    free->data.reset();
  }
  free->data = frame.data;
  free->sequence = ++held_sequence_;
  return cuda_check(cudaEventRecord(free->done, stream_), "cudaEventRecord");
}

std::expected<void, Refusal> CudaBackend::ingest(const DecodedFrame& frame, const IngestSpec& spec,
                                                 const Tensor& rgb) {
  const bool host = frame.data && frame.data->memory() == FrameMemory::Host;
  if (!frame.data || (!host && frame.data->memory() != FrameMemory::Cuda)) {
    return refuse(RefusalCode::FormatUnsupported,
                  "ingestion: CUDA (NVDEC) or host (software decoding) frame expected");
  }
  const auto format = ingest_format(frame.format, host);
  const auto matrix = matrix_of(frame.color.matrix);
  if (!format || !matrix) return refuse(RefusalCode::FormatUnsupported, format_refusal(host));
  // Tensor at the image's size, or smaller: fused Area reduction (slice_kernels.h).
  const int out_width = static_cast<int>(rgb.shape.dims[3]);
  const int out_height = static_cast<int>(rgb.shape.dims[2]);
  if (out_width < 1 || out_height < 1 || out_width > frame.width || out_height > frame.height ||
      !rgb_tensor(rgb, out_width, out_height)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("ingestion: FP16 tensor 1×3×h×w expected, at most {}×{} (Area only reduces)",
                              frame.height, frame.width));
  }
  pair_levels_ = kernels::pair_levels(range_of(frame.color.range));  // luma steps of the source
  const kernels::YuvScale scale = kernels::yuv_scale(format->scale, range_of(frame.color.range));
  const kernels::Coefficients k = kernels::coefficients(*matrix);
  pair_k_ = k;  // the luma of the pair measurements is the source's
  IngestParams params{
      .luma =
          reinterpret_cast<const void*>(frame.data->native_plane(0)),  // NOLINT(performance-no-int-to-ptr)
      .chroma =
          reinterpret_cast<const void*>(frame.data->native_plane(1)),  // NOLINT(performance-no-int-to-ptr)
      .luma_pitch = frame.data->native_pitch(0),
      .chroma_pitch = frame.data->native_pitch(1),
      .width = frame.width,
      .height = frame.height,
      .out_width = out_width,
      .out_height = out_height,
      .reduce_kind = spec.reduce.kind == ReduceKind::Triangle   ? kReduceTriangle
                     : spec.reduce.kind == ReduceKind::Cubic    ? kReduceCubic
                     : spec.reduce.kind == ReduceKind::Spline36 ? kReduceSpline36
                                                                : kReduceArea,
      .reduce_b = spec.reduce.b,
      .reduce_c = spec.reduce.c,
      .sixteen_bits = kernels::info(format->scale).bytes == 2,
      .yoff = scale.yoff,
      .yscale = scale.yscale,
      .coff = scale.coff,
      .cscale = scale.cscale,
      .kr = k.kr,
      .kb = k.kb,
      .rgb = tensor_address(rgb),
  };
  if (!host && (params.luma == nullptr || params.chroma == nullptr || params.luma_pitch == 0 ||
                params.chroma_pitch == 0)) {
    return refuse(RefusalCode::FormatUnsupported, "ingestion: CUDA planes or line pitches missing");
  }
  std::optional<HostUploads::Layout> layout;
  if (host) {
    layout = HostUploads::layout(frame.format, frame.width, frame.height);
    if (!layout) return refuse(RefusalCode::FormatUnsupported, "host ingestion: format without a layout");
  }
  if (auto ok = bind(); !ok) return ok;
  // The chroma with the requested filter, like the Vulkan ingestion.
  if (auto ok = chroma_tables(params, format->chroma, siting_of(frame.color.siting), spec.chroma); !ok)
    return ok;
  const std::size_t rows = ingest_rows_bytes(params);
  if (rows > ingest_rows_size_) {
    // All lanes may still read the old buffer: it is retired, freed when they have left it, without stopping
    // the device in the middle of playback.
    if (ingest_rows_ != nullptr) free_after_lanes(ingest_rows_);
    ingest_rows_ = nullptr;
    ingest_rows_size_ = 0;
    if (auto ok = cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&ingest_rows_), rows, stream_),
                             "cudaMallocAsync");
        !ok)
      return ok;
    ingest_rows_size_ = rows;
  }
  params.rows = ingest_rows_;
  // Debanding: at the same size, in the ingestion itself; reduced, the ingestion writes into the work buffer
  // and the debanding into rgb.
  const bool same_size = out_width == frame.width && out_height == frame.height;
  params.deband = spec.deband && same_size;
  const bool deband_pass = spec.deband && !same_size;
  const std::size_t deband_bytes =
      std::size_t{3} * static_cast<std::size_t>(out_width) * static_cast<std::size_t>(out_height) * 2U;
  if (deband_pass) {
    if (auto ok = reserve_deband(deband_bytes); !ok) return ok;
    params.rgb = deband_out_;
  }
  // The chroma rows (4:2:0) are rewritten at each frame: a written resource, like rows.
  const std::array<std::uintptr_t, 4> writes{rgb.handle, reinterpret_cast<std::uintptr_t>(&ingest_rows_),
                                             reinterpret_cast<std::uintptr_t>(&chroma_.rows),
                                             reinterpret_cast<std::uintptr_t>(&deband_out_)};
  const std::array<std::uintptr_t, 1> reads{reinterpret_cast<std::uintptr_t>(&deband_out_)};
  if (auto ok =
          order(std::span(reads).first(deband_pass ? 1 : 0), std::span(writes).first(deband_pass ? 4 : 3));
      !ok)
    return ok;
  if (host) {
    // Pinned copy then upload on the transfer stream, waited for by the current lane.
    if (!uploads_) uploads_ = std::make_unique<HostUploads>();
    auto planes = uploads_->upload(frame, *layout, stream_, stage("upload of the decoded frame"));
    if (!planes) return std::unexpected(std::move(planes.error()));
    params.luma = planes->luma;
    params.chroma = planes->chroma;
    params.chroma_v = planes->chroma_v;
    params.luma_pitch = planes->luma_pitch;
    params.chroma_pitch = planes->chroma_pitch;
  } else if (frame.data->ready_event() != 0) {
    auto* ready =
        reinterpret_cast<cudaEvent_t>(frame.data->ready_event());  // NOLINT(performance-no-int-to-ptr)
    if (auto ok = cuda_check(cudaStreamWaitEvent(stream_, ready, 0), "cudaStreamWaitEvent"); !ok) return ok;
  }
  chain_span_->start(rgb.handle, stream_);  // the source, until the end of its SPAN
  GpuTiming& timing = stage("ingestion");
  timing.begin(stream_);
  if (auto ok = cuda_check(launch_ingest(params, stream_), "ingest<<<>>>"); !ok) return ok;
  // Held from the moment the ingestion is queued, before the debanding (release_source).
  if (auto ok = release_source(host, frame); !ok) return ok;
  if (deband_pass) {
    const DebandParams deband{
        .in = deband_out_, .out = tensor_address(rgb), .width = out_width, .height = out_height};
    if (auto ok = cuda_check(launch_deband(deband, stream_), "deband<<<>>>"); !ok) return ok;
  }
  timing.end(stream_);
  return {};
}

std::expected<void, Refusal> CudaBackend::release_source(bool host, const DecodedFrame& frame) {
  // The source is held as soon as the ingestion that reads it is queued: a debanding refused afterwards does
  // not return it to the decoder (nor the pinned buffer to the next upload) during this read. A host image is
  // already copied: it goes back to the decoder without waiting for the GPU.
  if (host) return uploads_->consumed(stream_);
  return hold(frame);
}

std::expected<void, Refusal> CudaBackend::reserve_deband(std::size_t bytes) {
  if (bytes <= deband_out_size_) return {};
  // The old buffer is retired, like the ingestion's.
  if (deband_out_ != nullptr) free_after_lanes(deband_out_);
  deband_out_ = nullptr;
  deband_out_size_ = 0;
  if (auto ok = cuda_check(cudaMallocAsync(&deband_out_, bytes, stream_), "cudaMallocAsync"); !ok) return ok;
  deband_out_size_ = bytes;
  return {};
}

std::optional<KernelOps::DeviceMemory> CudaBackend::device_memory() {
  if (!bind()) return std::nullopt;
  std::size_t free = 0;
  std::size_t total = 0;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess) return std::nullopt;
  std::size_t used = total - free;
  // The pool keeps the returned memory (release threshold at the maximum): reserved but free, it serves the
  // next allocation and is not "full" for the OSD.
  cudaMemPool_t pool = nullptr;
  std::uint64_t reserved = 0;
  std::uint64_t taken = 0;
  if (cudaDeviceGetDefaultMemPool(&pool, device_) != cudaSuccess ||
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) != cudaSuccess ||
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &taken) != cudaSuccess) {
    static_cast<void>(clear_error());  // a refusal of the pool does not remain at the next call
  } else if (reserved > taken) {
    used -= std::min(used, static_cast<std::size_t>(reserved - taken));
  }
  return DeviceMemory{.used = used, .total = total};
}

std::expected<ImportedSlot*, Refusal> CudaBackend::slot(const RingSlotDesc& desc) {
  if (desc.index >= 64)
    return refuse(RefusalCode::FieldOutOfRange, std::format("slot {}: 64 at most", desc.index));
  if (desc.generation < generation_) {
    return refuse(RefusalCode::SequenceOrder, std::format("slot {}: generation {} replaced by {}", desc.index,
                                                          desc.generation, generation_));
  }
  if (desc.generation > generation_) {
    // Ring recreated (kernel_ops.h): the imports of the old generation are released as soon as their already
    // queued writes are finished. The host waits for them here, once per generation: released only at the
    // next write, they held the memory of the old ring (66 MB per slot in 4K) during a whole pause.
    if (auto ok = cuda_check(cudaEventRecord(retired_done_, stream_), "cudaEventRecord"); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = cuda_check(cudaEventSynchronize(retired_done_), "cudaEventSynchronize"); !ok)
      return std::unexpected(ok.error());
    slots_.clear();
    generation_ = desc.generation;
  }
  if (slots_.size() <= desc.index) slots_.resize(desc.index + 1);
  std::unique_ptr<ImportedSlot>& imported = slots_[desc.index];
  if (!imported) {
    auto fresh = ImportedSlot::import(desc);
    if (!fresh) return std::unexpected(std::move(fresh.error()));
    imported = std::move(*fresh);
    log(BackendLogLevel::Info,
        std::format("ring: slot {} {}x{} imported into CUDA, {} memory (offset {}, {} bytes)",  // i18n-ok
                    desc.index, desc.width, desc.height, desc.dedicated ? "dedicated" : "shared",
                    desc.memory_offset, desc.memory_size));
  }
  const RingSlotDesc& known = imported->desc();
  if (known.width != desc.width || known.height != desc.height || known.format != desc.format) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("slot {}: size or format changed without a new generation", desc.index));
  }
  return imported.get();
}

std::expected<ImportedSlot*, Refusal> CudaBackend::begin_write(const Tensor& rgb, const RingSlotDesc& desc,
                                                               const RingWrite& sync,
                                                               std::uintptr_t scratch) {
  if (!rgb_tensor(rgb, desc.width, desc.height)) {
    return refuse(RefusalCode::ShapeInvalid, std::format("slot {}: FP16 tensor 1×3×{}×{} expected",
                                                         desc.index, desc.height, desc.width));
  }
  if (auto ok = bind_joined(&desc); !ok) return std::unexpected(std::move(ok.error()));
  const std::array scratch_writes{scratch};
  if (auto ok = order(std::span(&rgb.handle, 1), std::span(scratch_writes).first(scratch != 0 ? 1 : 0)); !ok)
    return std::unexpected(std::move(ok.error()));
  return begin_slot(desc, sync);
}

std::expected<void, Refusal> CudaBackend::bind_joined(const RingSlotDesc* desc) {
  if (auto ok = bind(); !ok) return ok;
  // Ring recreated: the writes of the old generation, on all lanes, before releasing its imports (slot). Done
  // before order() of the operation that writes the generation's first slot: in the middle, the operation's
  // event would be set before its last kernels, and another lane that waits for this rank would read a
  // half-written output.
  if (desc == nullptr || desc->generation <= generation_) return {};
  return join();
}

std::expected<ImportedSlot*, Refusal> CudaBackend::begin_slot(const RingSlotDesc& desc,
                                                              const RingWrite& sync) {
  if (sync.signal_value <= sync.wait_value || sync.signal_value % 2 == 0) {
    return refuse(RefusalCode::SequenceOrder, std::format("slot {}: odd value to signal {} > {} expected",
                                                          desc.index, sync.signal_value, sync.wait_value));
  }
  // The join of a recreated ring is already done (bind_joined, before the operation's order).
  auto imported = slot(desc);
  if (!imported) return std::unexpected(std::move(imported.error()));
  if (sync.wait_value != 0) {
    if (auto ok = (*imported)->wait(sync.wait_value, stream_); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  return *imported;
}

std::expected<void, Refusal> CudaBackend::write_ring(const Tensor& rgb, const RingSlotDesc& desc,
                                                     const RingWrite& sync) {
  auto imported = begin_write(rgb, desc, sync);
  if (!imported) return std::unexpected(std::move(imported.error()));
  const WriteParams params{.rgb = tensor_address(rgb),
                           .width = desc.width,
                           .height = desc.height,
                           .surface = (*imported)->surface()};
  GpuTiming& timing = stage("ring write");
  timing.begin(stream_);
  if (auto ok = cuda_check(launch_write_rgba16(params, stream_), "write_rgba16<<<>>>"); !ok) return ok;
  timing.end(stream_);
  return finish_slot(**imported, sync);
}

// The counterpart of write_ring (the grade before the warp, chain/run/source_grade.h): waits for wait_value
// (odd, libplacebo's render finished), reads the slot back into the tensor, then returns it by signalling
// wait_value + 1.
std::expected<void, Refusal> CudaBackend::read_ring(const RingSlotDesc& desc, const RingWrite& sync,
                                                    const Tensor& rgb) {
  if (desc.format != RingFormat::Rgba16Unorm)
    return refuse(RefusalCode::FormatUnsupported, "ring: only an Rgba16Unorm slot is read back");
  if (!rgb_tensor(rgb, desc.width, desc.height)) {
    return refuse(RefusalCode::ShapeInvalid, std::format("slot {} read back: FP16 tensor 1×3×{}×{} expected",
                                                         desc.index, desc.height, desc.width));
  }
  if (sync.wait_value % 2 != 1 || sync.signal_value != sync.wait_value + 1) {
    return refuse(RefusalCode::SequenceOrder,
                  std::format("slot {} read back: odd wait {} then next signal {} expected", desc.index,
                              sync.wait_value, sync.signal_value));
  }
  if (auto ok = bind_joined(&desc); !ok) return ok;
  if (auto ok = order({}, {rgb.handle}); !ok) return ok;
  auto imported = slot(desc);
  if (!imported) return std::unexpected(std::move(imported.error()));
  if (auto ok = (*imported)->wait(sync.wait_value, stream_); !ok) return ok;
  const ReadParams params{.rgb = tensor_address(rgb),
                          .width = desc.width,
                          .height = desc.height,
                          .surface = (*imported)->surface().object};
  GpuTiming& timing = stage("ring readback");
  timing.begin(stream_);
  if (auto ok = cuda_check(launch_read_rgba16(params, stream_), "read_rgba16<<<>>>"); !ok) return ok;
  timing.end(stream_);
  return finish_slot(**imported, sync);
}

std::expected<void, Refusal> CudaBackend::finish_slot(const ImportedSlot& slot, const RingWrite& sync) {
  return slot.signal(sync.signal_value, stream_);
}

// At equal shape, a resampling is the identity: a device → device copy, in stream order (DistilDRBA, held
// side). Smaller, in Area: the area_reduce reduction (nets/rife/kernels.h), which the per-pair scale requests
// for a and b at half size (upscale_half.cpp). Larger, in Spline36: GMFSS's middle image brought to the
// warp's size (upscale_gmfss.cpp). The other shapes and the other filters stay refused (not_here).
std::expected<void, Refusal> CudaBackend::resample(const Tensor& in, kernels::Filter filter,
                                                   const Tensor& out) {
  if (in.handle == 0 || out.handle == 0 || in.type != out.type || in.type != TensorType::F16) {
    return not_here("resample");
  }
  if (in.shape != out.shape) return rescale(in, filter, out);
  const std::size_t bytes =
      static_cast<std::size_t>(in.shape.dims[0] * in.shape.dims[1] * in.shape.dims[2] * in.shape.dims[3]) *
      sizeof(std::uint16_t);
  if (auto ok = bind(); !ok) return ok;
  if (auto ok = order({in.handle}, {out.handle}); !ok) return ok;
  const CUresult copied = cuMemcpyDtoDAsync(static_cast<CUdeviceptr>(out.handle) + out.offset,
                                            static_cast<CUdeviceptr>(in.handle) + in.offset, bytes, stream_);
  if (copied != CUDA_SUCCESS)
    return refuse(RefusalCode::VendorCallFailed,
                  std::format("cuMemcpyDtoDAsync: error {}", static_cast<int>(copied)));
  return {};
}

std::expected<void, Refusal> CudaBackend::rescale(const Tensor& in, kernels::Filter filter,
                                                  const Tensor& out) {
  const auto rgb = [](const Tensor& t) {
    return t.shape.dims[0] == 1 && t.shape.dims[1] == 3 && t.shape.dims[2] > 0 && t.shape.dims[3] > 0;
  };
  if (!rgb(in) || !rgb(out)) return not_here("resample");
  const bool smaller = out.shape.dims[2] <= in.shape.dims[2] && out.shape.dims[3] <= in.shape.dims[3];
  const bool larger = out.shape.dims[2] >= in.shape.dims[2] && out.shape.dims[3] >= in.shape.dims[3];
  if (!(smaller && filter == kernels::Filter::Area) && !(larger && filter == kernels::Filter::Spline36))
    return not_here("resample");
  const AreaReduceParams params{.in = tensor_address(in),
                                .in_width = static_cast<int>(in.shape.dims[3]),
                                .in_height = static_cast<int>(in.shape.dims[2]),
                                .out = tensor_address(out),
                                .out_width = static_cast<int>(out.shape.dims[3]),
                                .out_height = static_cast<int>(out.shape.dims[2])};
  if (auto ok = bind(); !ok) return ok;
  if (auto ok = order({in.handle}, {out.handle}); !ok) return ok;
  if (!smaller) {
    GpuTiming& timing = stage("Spline36 upscale");
    timing.begin(stream_);
    auto launched = cuda_check(launch_spline36_enlarge(params, stream_), "spline36_enlarge<<<>>>");
    timing.end(stream_);
    return launched;
  }
  GpuTiming& timing = stage("Area reduction");
  timing.begin(stream_);
  auto launched = cuda_check(launch_area_reduce(params, stream_), "area_reduce<<<>>>");
  timing.end(stream_);
  return launched;
}

// --- Host copies of the verdict ---

namespace {

std::expected<void*, Refusal> dense_address(const Tensor& tensor, std::size_t bytes) {
  if (tensor.handle == 0 || dense_tensor_bytes(tensor.type, tensor.shape) != bytes)
    return refuse(RefusalCode::ShapeInvalid, "host copy: different tensor size");
  return tensor_address(tensor);
}

}  // namespace

std::expected<void, Refusal> CudaBackend::write_tensor(const Tensor& tensor,
                                                       std::span<const std::byte> bytes) {
  auto device = dense_address(tensor, bytes.size());
  if (!device) return std::unexpected(std::move(device.error()));
  if (auto ok = bind(); !ok) return ok;
  // The kept copies of the warp (RGB layout, global motion) no longer hold for this tensor.
  invalidate_warp_pack(std::span(&tensor.handle, 1));
  // A write like any other: after the readers of the other lanes, and known to the next ones (gpu/lanes.h).
  if (auto ok = order({}, {tensor.handle}); !ok) return ok;
  if (auto ok =
          cuda_check(cudaMemcpyAsync(*device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream_),
                     "cudaMemcpyAsync");
      !ok)
    return ok;
  return cuda_check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
}

std::expected<void, Refusal> CudaBackend::read_tensor(const Tensor& tensor, std::span<std::byte> bytes) {
  auto device = dense_address(tensor, bytes.size());
  if (!device) return std::unexpected(std::move(device.error()));
  if (auto ok = bind(); !ok) return ok;
  // After the writer, even on another lane.
  if (auto ok = order({tensor.handle}, {}); !ok) return ok;
  if (auto ok =
          cuda_check(cudaMemcpyAsync(bytes.data(), *device, bytes.size(), cudaMemcpyDeviceToHost, stream_),
                     "cudaMemcpyAsync");
      !ok)
    return ok;
  return cuda_check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
}

}  // namespace kirari::gpu::cuda
