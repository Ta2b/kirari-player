// Ingestion of the CUDA backend: the chroma upsampling tables. Same weights as the Vulkan ingestion and as
// kernels/ref/color.cpp (kernels::ref::compute_weights, offsets of chroma_shift_up), copied to the device
// once per size, layout, siting and filter.
#include <format>

#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/io/slice_kernels.h"
#include "kernels/ref/resample.h"

namespace kirari::gpu::cuda {
namespace {

// A table copied to the device: start of each output and weights, in a row. In the pool, on the lane's
// stream; cudaMemcpyAsync from the host's pageable memory has copied the tables when it returns, the stream
// is waited for all the same before returning (once per size change).
std::expected<void, Refusal> upload_table(const kernels::ref::Weights& table, int*& start, float*& weights,
                                          cudaStream_t stream) {
  const std::size_t starts = table.start.size() * sizeof(int);
  const std::size_t taps = table.w.size() * sizeof(float);
  if (auto ok =
          cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&start), starts, stream), "cudaMallocAsync");
      !ok)
    return ok;
  if (auto ok =
          cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&weights), taps, stream), "cudaMallocAsync");
      !ok)
    return ok;
  if (auto ok = cuda_check(cudaMemcpyAsync(start, table.start.data(), starts, cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync");
      !ok)
    return ok;
  if (auto ok = cuda_check(cudaMemcpyAsync(weights, table.w.data(), taps, cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync");
      !ok)
    return ok;
  return cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

}  // namespace

void CudaBackend::release_chroma_tables(bool behind_lanes) {
  // The ingestion that reads these tables may be in flight on another lane: in playback, returned behind all
  // lanes; at destruction, cudaFree waits for the end of everything the device runs.
  for (void* p : {static_cast<void*>(chroma_.x_start), static_cast<void*>(chroma_.x_weights),
                  static_cast<void*>(chroma_.y_start), static_cast<void*>(chroma_.y_weights),
                  static_cast<void*>(chroma_.rows), static_cast<void*>(chroma_.full)}) {
    if (p == nullptr) continue;
    if (behind_lanes) {
      free_after_lanes(p);
    } else {
      cuda_warn(cudaFree(p), "cudaFree");
    }
  }
  chroma_ = ChromaTables{};
}

std::expected<void, Refusal> CudaBackend::chroma_tables(IngestParams& params, int layout,
                                                        kernels::Siting siting, kernels::Filter filter) {
  if (filter != kernels::Filter::Spline36 && filter != kernels::Filter::Bilinear)
    return refuse(RefusalCode::FormatUnsupported, "ingestion: Spline36 or bilinear chroma expected");
  params.chroma_layout = layout;
  params.chroma_width = layout == kChroma444 ? params.width : (params.width + 1) / 2;
  params.chroma_height = layout == kChroma420 ? (params.height + 1) / 2 : params.height;
  if (params.chroma_layout == kChroma444) return {};  // read at the point, without a table
  const bool same = chroma_.width == params.width && chroma_.height == params.height &&
                    chroma_.layout == params.chroma_layout && chroma_.siting == siting &&
                    chroma_.filter == filter;
  if (!same) {
    release_chroma_tables(true);
    const kernels::ChromaShift shift = kernels::chroma_shift_up(siting);
    const bool vertical = params.chroma_layout == kChroma420;
    const auto wx = kernels::ref::compute_weights(params.chroma_width, params.width, shift.x, filter);
    if (!wx)
      return refuse(RefusalCode::ShapeInvalid, std::format("ingestion: chroma table {}", wx.error().detail));
    if (auto ok = upload_table(*wx, chroma_.x_start, chroma_.x_weights, stream_); !ok) {
      release_chroma_tables(true);
      return ok;
    }
    chroma_.x_taps = wx->taps;
    if (vertical) {
      const auto wy = kernels::ref::compute_weights(params.chroma_height, params.height, shift.y, filter);
      if (!wy) {
        release_chroma_tables(true);
        return refuse(RefusalCode::ShapeInvalid,
                      std::format("ingestion: chroma table {}", wy.error().detail));
      }
      if (auto ok = upload_table(*wy, chroma_.y_start, chroma_.y_weights, stream_); !ok) {
        release_chroma_tables(true);
        return ok;
      }
      chroma_.y_taps = wy->taps;
      if (auto ok = cuda_check(
              cudaMallocAsync(reinterpret_cast<void**>(&chroma_.rows), chroma_rows_bytes(params), stream_),
              "cudaMallocAsync");
          !ok) {
        release_chroma_tables(true);
        return ok;
      }
    }
    chroma_.width = params.width;
    chroma_.height = params.height;
    chroma_.layout = params.chroma_layout;
    chroma_.siting = siting;
    chroma_.filter = filter;
  }
  params.x_start = chroma_.x_start;
  params.x_weights = chroma_.x_weights;
  params.x_taps = chroma_.x_taps;
  params.y_start = chroma_.y_start;
  params.y_weights = chroma_.y_weights;
  params.y_taps = chroma_.y_taps;
  params.chroma_rows = chroma_.rows;
  params.chroma_full = chroma_.full;
  return chroma_full_for_deband(params);
}

std::expected<void, Refusal> CudaBackend::chroma_full_for_deband(IngestParams& params) {
  if (params.chroma_layout != kChroma420 || !params.deband) return {};
  if (chroma_.full == nullptr) {
    if (auto ok = cuda_check(
            cudaMallocAsync(reinterpret_cast<void**>(&chroma_.full), chroma_full_bytes(params), stream_),
            "cudaMallocAsync");
        !ok) {
      chroma_.full = nullptr;
      return ok;
    }
  }
  params.chroma_full = chroma_.full;
  return {};
}

}  // namespace kirari::gpu::cuda
