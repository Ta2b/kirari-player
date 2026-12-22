// The networks of resident convolutions (kernels/conv/net.h): what a card asks for, the tensors placed in
// their area, the waves launched.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/kernels/conv/winograd.cuh"

namespace kirari::gpu::cuda::resident {
namespace {

constexpr std::int64_t kAlign = 256;
constexpr std::int64_t aligned(std::int64_t bytes) {
  return (bytes + kAlign - 1) / kAlign * kAlign;
}
constexpr std::int64_t row_bytes(const Tensor& t) {
  return std::int64_t{t.width} * t.channels * 2;
}

// The strides of a tensor kept on so many rows.
Stride stride(const Tensor& t, int rows) {
  if (t.form == Form::kGroups) return {.row = t.width * 16, .pixel = 16, .piece = rows * t.width * 16};
  if (t.form == Form::kPlanes) return {.row = t.width * 2, .pixel = 2, .piece = 0};
  return {.row = t.width * t.channels * 2, .pixel = t.channels * 2, .piece = 16};
}

// A whole tensor of the area, alive from a chain to another.
struct Item {
  std::size_t tensor = 0;
  std::int64_t bytes = 0;
  int first = 0, last = 0;
};

}  // namespace

// --- Card ---

bool supported() {
  int device = 0, major = 0, shared = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return major >= 8 && shared >= winograd::Shape<64>::kShared;
}

bool read_card(bands::Card& card, std::string& error) {
  int device = 0, l2 = 0, sms = 0, clock = 0, memory = 0, width = 0;
  cudaError_t result = cudaGetDevice(&device);
  const auto read = [&](int& value, cudaDeviceAttr attribute) {
    if (result == cudaSuccess) result = cudaDeviceGetAttribute(&value, attribute, device);
  };
  read(l2, cudaDevAttrL2CacheSize);
  read(sms, cudaDevAttrMultiProcessorCount);
  read(clock, cudaDevAttrClockRate);
  read(memory, cudaDevAttrMemoryClockRate);
  read(width, cudaDevAttrGlobalMemoryBusWidth);
  if (result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("properties of the card: ") + cudaGetErrorString(result);
    return false;
  }
  // Two transfers per clock on each bit of the bus, of which nine tenths are data in practice.
  card = {
      .cache = l2, .sms = std::max(sms, 1), .memory = .9 * 2. * memory * (width / 8.) / std::max(clock, 1)};
  return true;
}

// --- Plan ---

void Net::plan(std::vector<Tensor> tensors, std::vector<Layer> layers, const bands::Card& card) {
  tensors_ = std::move(tensors);
  layers_ = std::move(layers);
  bands::Net net;
  for (const Tensor& t : tensors_)
    net.tensors.push_back(
        {.height = t.height, .row = row_bytes(t), .kept = t.bound >= 0 || t.before || t.after});
  for (const Layer& l : layers_)
    net.layers.push_back(
        {.reach = l.unit->reach(), .from = l.from, .skip = l.skip, .to = l.to, .cost = l.unit->cost()});
  chains_ = bands::split(net, card);
  place();
}

// The rings of all the chains start the area: what one leaves in the L2 is written over by the next, and does
// not go to the memory. Then the whole tensors, the largest first, each as low as possible without covering
// one that lives at the same time.
void Net::place() {
  std::int64_t rings = 0;
  spaces_.clear();
  for (const bands::Plan& chain : chains_) {
    std::int64_t end = 0;
    std::vector<std::int64_t>& starts = spaces_.emplace_back();
    for (const bands::Space& s : chain.spaces) {
      starts.push_back(end);
      end += aligned(s.row * s.rows);
    }
    rings = std::max(rings, end);
  }

  offsets_.assign(tensors_.size(), -1);
  const auto end = static_cast<int>(chains_.size());
  std::vector<Item> items;
  for (std::size_t t = 0; t < tensors_.size(); ++t) {
    if (tensors_[t].bound >= 0) continue;
    Item item{
        .tensor = t, .bytes = aligned(row_bytes(tensors_[t]) * tensors_[t].height), .first = end, .last = -1};
    for (int c = 0; c < end; ++c) {
      const bands::Plan& chain = chains_[static_cast<std::size_t>(c)];
      for (int i = chain.first; i < chain.last; ++i) {
        const Layer& l = layers_[static_cast<std::size_t>(i)];
        const auto id = static_cast<int>(t);
        const bool ring = l.to == id && chain.places[static_cast<std::size_t>(i - chain.first)].space >= 0;
        if (ring) item.bytes = 0;
        if (l.from == id || l.skip == id || l.to == id) item.first = std::min(item.first, c), item.last = c;
      }
    }
    if (tensors_[t].before) item.first = -1;
    if (tensors_[t].after) item.last = end;
    if (item.bytes > 0 && item.first <= item.last) items.push_back(item);
  }
  std::ranges::stable_sort(items, [](const Item& a, const Item& b) { return a.bytes > b.bytes; });
  bytes_ = std::max(rings, kAlign);
  for (std::size_t i = 0; i < items.size(); ++i) {
    std::vector<std::pair<std::int64_t, std::int64_t>> taken;
    for (std::size_t j = 0; j < i; ++j)
      if (items[j].first <= items[i].last && items[i].first <= items[j].last)
        taken.emplace_back(offsets_[items[j].tensor], offsets_[items[j].tensor] + items[j].bytes);
    std::ranges::sort(taken);
    std::int64_t offset = rings;
    for (const auto& [from, to] : taken) {
      if (offset + items[i].bytes <= from) break;
      offset = std::max(offset, to);
    }
    offsets_[items[i].tensor] = offset;
    bytes_ = std::max(bytes_, offset + items[i].bytes);
  }
}

// --- Run ---

// lowest: the first row of the tensor the launch touches.
Place Net::at(const bands::Plan& chain, int tensor, int lowest, char* area,
              std::span<void* const> bound) const {
  const Tensor& t = tensors_[static_cast<std::size_t>(tensor)];
  for (std::size_t i = 0; i < chain.places.size(); ++i) {
    const bands::Place& place = chain.places[i];
    if (place.space < 0 || layers_[static_cast<std::size_t>(chain.first) + i].to != tensor) continue;
    const auto space = static_cast<std::size_t>(place.space);
    const int rows = chain.spaces[space].rows, from = lowest + place.shift;
    const int turns = from >= 0 ? from / rows : -((rows - 1 - from) / rows);
    const auto index = static_cast<std::size_t>(&chain - chains_.data());
    return {.data = area + spaces_[index][space],
            .ring = {.rows = rows, .origin = turns * rows - place.shift},
            .at = stride(t, rows)};
  }
  char* const data = t.bound >= 0 ? static_cast<char*>(bound[static_cast<std::size_t>(t.bound)])
                                  : area + offsets_[static_cast<std::size_t>(tensor)];
  return {.data = data, .ring = {.rows = t.height, .origin = 0}, .at = stride(t, t.height)};
}

void Net::run(cudaStream_t stream, void* area, std::span<void* const> bound) const {
  auto* const base = static_cast<char*>(area);
  for (const bands::Plan& chain : chains_)
    for (const std::vector<bands::Rows>& wave : chain.waves)
      for (std::size_t i = 0; i < wave.size(); ++i) {
        const bands::Rows rows = wave[i];
        if (rows.empty()) continue;
        const Layer& l = layers_[static_cast<std::size_t>(chain.first) + i];
        const Place from = at(chain, l.from, bands::first_read(l.unit->reach(), rows.from), base, bound);
        const Place to = at(chain, l.to, rows.from, base, bound);
        const Place more = l.skip >= 0 ? at(chain, l.skip, rows.from, base, bound) : Place{};
        l.unit->launch(stream, from, l.skip >= 0 ? &more : nullptr, to, rows);
      }
}

}  // namespace kirari::gpu::cuda::resident
