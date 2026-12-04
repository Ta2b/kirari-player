// Les compteurs GPU de Windows : le contrat est dans gpu_counters.h ; ici, les lectures pures, puis le relevé
// par PDH et la taille de la mémoire vidéo par DXGI.
#include "app/play/player/gpu_counters.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <windows.h>
#endif

namespace kirari::app::play {

// --- Lectures pures ---

namespace {

char lower(char c) {
  return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

// La position de luid_text dans name, sans tenir compte de la casse ; npos si absent.
std::size_t find_luid(std::string_view name, std::string_view luid_text) {
  if (luid_text.empty() || name.size() < luid_text.size()) return std::string_view::npos;
  for (std::size_t at = 0; at + luid_text.size() <= name.size(); ++at) {
    bool same = true;
    for (std::size_t i = 0; i < luid_text.size() && same; ++i)
      same = lower(name[at + i]) == lower(luid_text[i]);
    if (same) return at;
  }
  return std::string_view::npos;
}

}  // namespace

std::string pdh_luid_text(const DeviceLuid& luid) {
  // LUID { DWORD LowPart ; LONG HighPart } : les quatre premiers octets, puis les quatre suivants.
  std::uint32_t low = 0;
  std::uint32_t high = 0;
  std::memcpy(&low, luid.data(), sizeof(low));
  std::memcpy(&high, luid.data() + sizeof(low), sizeof(high));
  return std::format("luid_0x{:08x}_0x{:08x}", high, low);
}

unsigned engine_percent(std::span<const CounterValue> engines, std::string_view luid_text) {
  // Le moteur est la fin du nom à partir du LUID : « luid_…_phys_0_eng_0_engtype_3D », sans le pid.
  std::map<std::string, double> by_engine;
  for (const CounterValue& item : engines) {
    const std::size_t at = find_luid(item.name, luid_text);
    if (at == std::string_view::npos || !(item.value >= 0.0)) continue;
    std::string key = item.name.substr(at);
    std::ranges::transform(key, key.begin(), lower);
    by_engine[key] += item.value;
  }
  double busiest = 0.0;
  for (const auto& [engine, percent] : by_engine) busiest = std::max(busiest, percent);
  return static_cast<unsigned>(std::lround(std::min(busiest, 100.0)));
}

unsigned adapter_mib(std::span<const CounterValue> memory, std::string_view luid_text) {
  double bytes = 0.0;
  for (const CounterValue& item : memory) {
    if (find_luid(item.name, luid_text) != std::string_view::npos && item.value > 0.0) bytes += item.value;
  }
  return static_cast<unsigned>(bytes / (1024.0 * 1024.0));
}

// --- Relevé (Windows) ---

#if defined(_WIN32)

namespace {

// Une carte intégrée annonce quelques centaines de Mio « dédiés » ; sa mémoire est celle du système,
// partagée.
constexpr std::uint64_t kDedicatedFloor = 1024ULL * 1024ULL * 1024ULL;

// Les instances d'un compteur à joker, lues après PdhCollectQueryData. Les noms sont en ASCII.
std::vector<CounterValue> instances(PDH_HCOUNTER counter) {
  DWORD bytes = 0;
  DWORD count = 0;
  if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &bytes, &count, nullptr) != PDH_MORE_DATA)
    return {};
  std::vector<std::byte> buffer(bytes);
  auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
  if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &bytes, &count, items) != ERROR_SUCCESS)
    return {};
  std::vector<CounterValue> out;
  out.reserve(count);
  for (DWORD i = 0; i < count; ++i) {
    const PDH_FMT_COUNTERVALUE& value = items[i].FmtValue;
    if (value.CStatus != PDH_CSTATUS_VALID_DATA && value.CStatus != PDH_CSTATUS_NEW_DATA) continue;
    CounterValue item;
    for (const wchar_t* c = items[i].szName; c != nullptr && *c != L'\0'; ++c)
      item.name.push_back(*c < 128 ? static_cast<char>(*c) : '?');
    item.value = value.doubleValue;
    out.push_back(std::move(item));
  }
  return out;
}

// La mémoire de la carte annoncée par DXGI : dédiée, et partagée pour une carte intégrée.
std::pair<std::uint64_t, std::uint64_t> adapter_sizes(const DeviceLuid& luid) {
  IDXGIFactory4* factory = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) return {0, 0};
  LUID id{};
  std::memcpy(&id, luid.data(), sizeof(id));
  IDXGIAdapter1* adapter = nullptr;
  std::pair<std::uint64_t, std::uint64_t> sizes{0, 0};
  if (SUCCEEDED(
          factory->EnumAdapterByLuid(id, __uuidof(IDXGIAdapter1), reinterpret_cast<void**>(&adapter)))) {
    DXGI_ADAPTER_DESC1 desc{};
    if (SUCCEEDED(adapter->GetDesc1(&desc))) sizes = {desc.DedicatedVideoMemory, desc.SharedSystemMemory};
    adapter->Release();
  }
  factory->Release();
  return sizes;
}

}  // namespace

struct WindowsGpuCounters::Impl {
  PDH_HQUERY query = nullptr;
  PDH_HCOUNTER engines = nullptr;
  PDH_HCOUNTER memory = nullptr;  // dédiée, ou partagée pour une carte intégrée
  std::string luid_text;
  unsigned total_mib = 0;

  ~Impl() {
    if (query != nullptr) PdhCloseQuery(query);
  }
};

WindowsGpuCounters::WindowsGpuCounters(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
WindowsGpuCounters::~WindowsGpuCounters() = default;

std::unique_ptr<WindowsGpuCounters> WindowsGpuCounters::open(const DeviceLuid& luid) {
  auto impl = std::make_unique<Impl>();
  impl->luid_text = pdh_luid_text(luid);
  const auto [dedicated, shared] = adapter_sizes(luid);
  const bool integrated = dedicated < kDedicatedFloor && shared > 0;
  impl->total_mib = static_cast<unsigned>((integrated ? shared : dedicated) / (1024ULL * 1024ULL));
  // Les noms anglais : ceux des compteurs suivent la langue de Windows.
  if (PdhOpenQueryW(nullptr, 0, &impl->query) != ERROR_SUCCESS) return nullptr;
  if (PdhAddEnglishCounterW(impl->query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &impl->engines) !=
      ERROR_SUCCESS)
    return nullptr;
  const wchar_t* memory =
      integrated ? L"\\GPU Adapter Memory(*)\\Shared Usage" : L"\\GPU Adapter Memory(*)\\Dedicated Usage";
  if (PdhAddEnglishCounterW(impl->query, memory, 0, &impl->memory) != ERROR_SUCCESS) impl->memory = nullptr;
  // Un pourcentage se calcule entre deux relevés : le premier sert de départ.
  if (PdhCollectQueryData(impl->query) != ERROR_SUCCESS) return nullptr;
  return std::unique_ptr<WindowsGpuCounters>(new WindowsGpuCounters(std::move(impl)));
}

std::optional<GpuSample> WindowsGpuCounters::sample() {
  Impl& i = *impl_;
  if (PdhCollectQueryData(i.query) != ERROR_SUCCESS) return std::nullopt;
  const std::vector<CounterValue> engines = instances(i.engines);
  if (engines.empty()) return std::nullopt;
  GpuSample s;
  s.gpu_percent = engine_percent(engines, i.luid_text);
  if (i.memory != nullptr && i.total_mib > 0) {
    s.vram_used_mib = adapter_mib(instances(i.memory), i.luid_text);
    s.vram_total_mib = i.total_mib;
  }
  return s;
}

#else

struct WindowsGpuCounters::Impl {};
WindowsGpuCounters::WindowsGpuCounters(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
WindowsGpuCounters::~WindowsGpuCounters() = default;
std::unique_ptr<WindowsGpuCounters> WindowsGpuCounters::open(const DeviceLuid& /*luid*/) {
  return nullptr;
}
std::optional<GpuSample> WindowsGpuCounters::sample() {
  return std::nullopt;
}

#endif

}  // namespace kirari::app::play
