// Compilation autonome : mêmes noyaux et même index que le produit. Rien n'est lié au module de lecture.
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "capture_job.h"
#include "gpu/cuda/backend/gmfss_splat_indexed.cu"

namespace kirari::gpu::cuda::splat_probe {
namespace {

constexpr int kRoiPixels = 16;
static_assert(kSlots == 12 && kDenseThreshold == 128 && kMaxIndexedSplatChannels == 192);
static_assert(sizeof(float) == 4 && sizeof(std::uint16_t) == 2 && sizeof(std::uint32_t) == 4);
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

struct CapturedDestination {
  std::uint32_t count, status;
  std::uint16_t out[kMaxIndexedSplatChannels + 1];
  std::uint32_t keys[kDenseThreshold];
  float weights[kDenseThreshold];
  std::uint16_t values[kDenseThreshold][kMaxIndexedSplatChannels];
};
static_assert(sizeof(CapturedDestination) * kRoiPixels < 1024 * 1024);

__global__ void snapshot(SoftSplatParams p, SplatIndex index, Roi roi, CapturedDestination* output) {
  const int at = static_cast<int>(threadIdx.x);
  if (at >= roi.width * roi.height) return;
  const int x = roi.x + at % roi.width, y = roi.y + at / roi.width;
  const int pixels = p.width * p.height, dest = y * p.width + x;
  auto& row = output[at];
  const auto count = index.counts[dest];
  row.count = count;
  row.status = 0;
  if (count > kDenseThreshold) return;  // L'arbre du warp et l'ordre des atomiques ne sont pas dans l'index.

  const auto* source = static_cast<const __half*>(p.source);
  int node = count > kSlots ? index.heads[dest] : -1;
  for (unsigned rank = 0; rank < count; ++rank) {
    int src, key;
    float weight;
    if (rank < kSlots) {
      const auto item = index.entries[static_cast<std::size_t>(rank) * pixels + dest];
      src = item.index;
      weight = item.weight;
      // Le slot ne mémorise que src. Même projection du TU stock pour identifier le coin de ce dst.
      // Ne jamais recalculer le poids ; celui consommé par gather est déjà dans item.weight.
      Projection q;
      if (src < 0 || src >= pixels || !project(p, src, pixels, q)) {
        row.status = 1;
        return;
      }
      const int dx = x - q.left, dy = y - q.top;
      if (dx < 0 || dx > 1 || dy < 0 || dy > 1) {
        row.status = 2;
        return;
      }
      key = 4 * src + 2 * dy + dx;
    } else {
      if (node < 0 || node >= 4 * pixels) {
        row.status = 3;
        return;
      }
      key = node;
      src = node / 4;
      const auto item = index.overflow[node];
      weight = item.weight;
      node = item.index;
    }
    row.keys[rank] = static_cast<std::uint32_t>(key);
    row.weights[rank] = weight;
    for (int c = 0; c < p.channels; ++c) row.values[rank][c] = __half_as_ushort(source[c * pixels + src]);
  }
  if (node != -1) {
    row.status = 4;
    return;
  }

  const auto* values = static_cast<const __half*>(p.out);
  for (int c = 0; c < p.channels + p.coverage; ++c) {
    std::size_t offset;
    if (p.out_pitch == 0) {
      offset = static_cast<std::size_t>(c) * pixels + dest;
    } else if (p.out_pitch > 0) {
      offset = static_cast<std::size_t>(dest) * p.out_pitch + c;
    } else {
      const int n = c + p.out_first;
      offset = static_cast<std::size_t>(n / 8) * 8 * pixels + dest * 8 + n % 8;
    }
    row.out[c] = __half_as_ushort(values[offset]);
  }
}

void check(cudaError_t result, const char* where) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string(where) + " : " + cudaGetErrorString(result));
}

class Buffer {
 public:
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes), "cudaMalloc"); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(data); }
  void* data = nullptr;
};

class Stream {
 public:
  Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  ~Stream() { cudaStreamDestroy(handle); }
  cudaStream_t handle = nullptr;
};

void save_packet(const char* filename, SoftSplatParams p, Roi roi,
                 const std::vector<CapturedDestination>& rows) {
  const auto close_file = [](std::FILE* file) noexcept { std::fclose(file); };
  std::unique_ptr<std::FILE, decltype(close_file)> fp(std::fopen(filename, "wbx"), close_file);
  if (!fp) throw std::runtime_error("paquet existant ou impossible à créer");
  const auto write = [&](const void* data, std::size_t bytes) {
    if (std::fwrite(data, 1, bytes, fp.get()) != bytes)
      throw std::runtime_error("écriture du paquet incomplète");
  };
  constexpr char magic[8] = "KGSPLT1";
  const std::uint32_t header[]{
      static_cast<std::uint32_t>(p.width),    static_cast<std::uint32_t>(p.height),
      static_cast<std::uint32_t>(p.channels), static_cast<std::uint32_t>(roi.x),
      static_cast<std::uint32_t>(roi.y),      static_cast<std::uint32_t>(roi.width),
      static_cast<std::uint32_t>(roi.height), static_cast<std::uint32_t>(p.coverage)};
  write(magic, sizeof(magic));
  write(header, sizeof(header));
  for (const auto& row : rows) {
    write(&row.count, sizeof(row.count));
    write(&row.status, sizeof(row.status));
    if (row.count > kDenseThreshold || row.status != 0) continue;
    write(row.out, (p.channels + p.coverage) * sizeof(row.out[0]));
    for (unsigned i = 0; i < row.count; ++i) {
      write(&row.keys[i], sizeof(row.keys[0]));
      write(&row.weights[i], sizeof(row.weights[0]));
      write(row.values[i], p.channels * sizeof(row.values[0][0]));
    }
  }
  if (std::fclose(fp.release()) != 0) throw std::runtime_error("fermeture du paquet incomplète");
}

}  // namespace

void capture_job(SoftSplatParams p, Roi roi, const char* filename) {
  const auto scratch_bytes = indexed_splat_bytes(p.width, p.height);
  if (scratch_bytes == 0 || p.channels < 1 || p.channels > kMaxIndexedSplatChannels || !std::isfinite(p.s) ||
      p.s < 0.F || p.s > 1.F || p.source == nullptr || p.motion == nullptr || p.coverage < 0 ||
      p.coverage > 1 || (p.coverage && p.out_pitch != 0) || roi.width < 1 || roi.width > kRoiPixels ||
      roi.height < 1 || roi.height > kRoiPixels / roi.width || roi.x < 0 || roi.x > p.width - roi.width ||
      roi.y < 0 || roi.y > p.height - roi.height)
    throw std::invalid_argument("paramètres ou rectangle hors limites (16 destinations maximum)");
  const auto pixels = static_cast<std::size_t>(p.width) * p.height;
  const int stored_channels = p.out_pitch == 0  ? p.channels + p.coverage
                              : p.out_pitch < 0 ? -(p.out_pitch / 2)
                                                : p.out_pitch;
  if (stored_channels < p.channels || stored_channels > 2 * kMaxIndexedSplatChannels)
    throw std::invalid_argument("nombre de canaux de sortie hors limites");

  std::vector<CapturedDestination> host(static_cast<std::size_t>(roi.width) * roi.height);
  const auto capture_bytes = host.size() * sizeof(CapturedDestination);
  const auto out_bytes = pixels * stored_channels * sizeof(std::uint16_t);
  const Buffer out(out_bytes), scratch(scratch_bytes), captured(capture_bytes);
  const Stream stream;
  p.out = out.data;
  check(cudaMemsetAsync(out.data, 0xff, out_bytes, stream.handle), "sentinelle sortie");
  SoftSplatBatch batch{};
  batch.jobs[0] = p;
  batch.count = 1;
  check(launch_indexed_splats(batch, scratch.data, scratch_bytes, stream.handle), "splat indexé stock");
  const auto index = index_at(scratch.data, pixels);
  check(cudaMemsetAsync(captured.data, 0, capture_bytes, stream.handle), "initialisation du paquet");
  snapshot<<<1, 32, 0, stream.handle>>>(p, index, roi, static_cast<CapturedDestination*>(captured.data));
  check(cudaGetLastError(), "instantané de l'index");
  check(cudaMemcpyAsync(host.data(), captured.data, capture_bytes, cudaMemcpyDeviceToHost, stream.handle),
        "relecture de la ROI");
  check(cudaStreamSynchronize(stream.handle), "ROI prête");
  save_packet(filename, p, roi, host);
}

}  // namespace kirari::gpu::cuda::splat_probe
