// CUDA driver loaded at run time (cuda_driver.h): opening the library, function table, contexts, imported
// memory, streams, events and copies.
//
// Types and signatures of the CUDA driver from nv-codec-headers n13.0.19.0 (include/ffnvcodec/dynlink_cuda.h,
// dynlink_loader.h), which FFmpeg loads the same way. No CUDA header is needed for the build.
#include "media/cuda_driver.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace kirari::media {
namespace {

// --- Driver types ---

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
struct CUctxOpaque;
struct CUstreamOpaque;
struct CUeventOpaque;
struct CUextMemoryOpaque;
struct CUarrayOpaque;
using CUcontext = CUctxOpaque*;
using CUstream = CUstreamOpaque*;
using CUevent = CUeventOpaque*;
using CUexternalMemory = CUextMemoryOpaque*;
using CUarray = CUarrayOpaque*;
struct CUuuid {
  std::array<char, 16> bytes;
};
// CUDA_EXTERNAL_MEMORY_HANDLE_DESC and CUDA_EXTERNAL_MEMORY_BUFFER_DESC, identical.
struct ExternalMemoryHandleDesc {
  int type = 0;
  union {
    int fd;
    struct {
      void* handle;
      const void* name;
    } win32;
  } handle{};
  unsigned long long size = 0;
  unsigned flags = 0;
  std::array<unsigned, 16> reserved{};
};
struct ExternalMemoryBufferDesc {
  unsigned long long offset = 0;
  unsigned long long size = 0;
  unsigned flags = 0;
  std::array<unsigned, 16> reserved{};
};
// CUDA_MEMCPY2D, identical: the memory types are enums (unsigned), followed by a pointer, hence the same
// padding.
struct Memcpy2D {
  std::size_t src_x_bytes = 0;
  std::size_t src_y = 0;
  unsigned src_memory_type = 0;
  const void* src_host = nullptr;
  CUdeviceptr src_device = 0;
  CUarray src_array = nullptr;
  std::size_t src_pitch = 0;
  std::size_t dst_x_bytes = 0;
  std::size_t dst_y = 0;
  unsigned dst_memory_type = 0;
  void* dst_host = nullptr;
  CUdeviceptr dst_device = 0;
  CUarray dst_array = nullptr;
  std::size_t dst_pitch = 0;
  std::size_t width_bytes = 0;
  std::size_t height = 0;
};

constexpr CUresult kCudaSuccess = 0;
constexpr unsigned kMemoryTypeDevice = 2;    // CU_MEMORYTYPE_DEVICE
constexpr unsigned kStreamNonBlocking = 1;   // CU_STREAM_NON_BLOCKING
constexpr unsigned kEventDisableTiming = 2;  // CU_EVENT_DISABLE_TIMING
constexpr unsigned kBlockingSync = 4;        // CU_CTX_SCHED_BLOCKING_SYNC
#if defined(_WIN32)
constexpr int kHandleOpaqueWin32 = 2;  // CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32
#else
constexpr int kHandleOpaqueFd = 1;  // CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD
#endif
constexpr unsigned kMemoryDedicated = 1;  // CUDA_EXTERNAL_MEMORY_DEDICATED

// --- Opening the library ---

#if defined(_WIN32)
constexpr const char* kLibrary = "nvcuda.dll";
// The driver is in System32, and nowhere else: an nvcuda.dll placed next to the video or in the current
// folder is never loaded.
void* open_library() {
  return reinterpret_cast<void*>(LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
}
void* find_symbol(void* library, const char* name) {
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
}
void close_library(void* library) {
  FreeLibrary(static_cast<HMODULE>(library));
}
#else
constexpr const char* kLibrary = "libcuda.so.1";
// The driver is first looked for in the system folders, by absolute path, like NVML (gpu_telemetry.cpp): a
// libcuda.so.1 dropped next to the player or in LD_LIBRARY_PATH does not come before it. The bare name as a
// last resort, for a distribution that stores it elsewhere.
void* open_library() {
  static constexpr std::array<const char*, 6> kFolders{
      "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/lib/nvidia", "/usr/lib/wsl/lib", "/lib64"};
  for (const char* folder : kFolders) {
    const std::string path = std::string(folder) + "/" + kLibrary;
    if (access(path.c_str(), R_OK) != 0) continue;
    if (void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL); library != nullptr) return library;
  }
  return dlopen(kLibrary, RTLD_NOW | RTLD_LOCAL);
}
void* find_symbol(void* library, const char* name) {
  return dlsym(library, name);
}
void close_library(void* library) {
  dlclose(library);
}
#endif

std::unexpected<Refusal> refuse_cuda(std::string_view where, CUresult result) {
  return std::unexpected(
      Refusal{RefusalCode::HwDecodeUnavailable, std::format("CUDA {} : erreur {}", where, result)});
}

}  // namespace

// --- Function table and loading ---

struct CudaDriver::Api {
  CUresult (*cuInit)(unsigned) = nullptr;
  CUresult (*cuDeviceGetCount)(int*) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetUuid)(CUuuid*, CUdevice) = nullptr;
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
  CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
  CUresult (*cuDevicePrimaryCtxGetState)(CUdevice, unsigned*, int*) = nullptr;
  CUresult (*cuDevicePrimaryCtxSetFlags)(CUdevice, unsigned) = nullptr;
  CUresult (*cuCtxPushCurrent)(CUcontext) = nullptr;
  CUresult (*cuCtxPopCurrent)(CUcontext*) = nullptr;
  CUresult (*cuStreamCreate)(CUstream*, unsigned) = nullptr;
  CUresult (*cuStreamDestroy)(CUstream) = nullptr;
  CUresult (*cuEventCreate)(CUevent*, unsigned) = nullptr;
  CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
  CUresult (*cuEventDestroy)(CUevent) = nullptr;
  CUresult (*cuImportExternalMemory)(CUexternalMemory*, const ExternalMemoryHandleDesc*) = nullptr;
  CUresult (*cuExternalMemoryGetMappedBuffer)(CUdeviceptr*, CUexternalMemory,
                                              const ExternalMemoryBufferDesc*) = nullptr;
  CUresult (*cuDestroyExternalMemory)(CUexternalMemory) = nullptr;
  CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
  CUresult (*cuMemcpy2DAsync)(const Memcpy2D*, CUstream) = nullptr;
  CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
};

namespace {

template <class Fn>
bool bind(void* library, const char* name, Fn& slot) {
  void* symbol = find_symbol(library, name);
  if (symbol == nullptr) return false;
  // Object pointer to function pointer: a conversion POSIX (dlsym) and Windows (GetProcAddress) allow.
  slot = reinterpret_cast<Fn>(symbol);
  return true;
}

// Makes the context current for the duration of a call, like FFmpeg around NVDEC.
class ContextScope {
 public:
  ContextScope(const CudaDriver::Api& api, std::uintptr_t context) : api_(api) {
    ok_ = api_.cuCtxPushCurrent(std::bit_cast<CUcontext>(context)) == kCudaSuccess;
  }
  ~ContextScope() {
    CUcontext previous = nullptr;
    if (ok_) api_.cuCtxPopCurrent(&previous);
  }
  ContextScope(const ContextScope&) = delete;
  ContextScope& operator=(const ContextScope&) = delete;
  bool ok() const { return ok_; }

 private:
  const CudaDriver::Api& api_;
  bool ok_ = false;
};

}  // namespace

CudaDriver::CudaDriver(std::unique_ptr<Api> api) : api_(std::move(api)) {}

// No dlclose (nor FreeLibrary): see the header.
CudaDriver::~CudaDriver() = default;

std::expected<std::shared_ptr<CudaDriver>, Refusal> CudaDriver::load() {
  void* library = open_library();
  if (library == nullptr) {
    return std::unexpected(
        Refusal{RefusalCode::HwDecodeUnavailable, std::format("{} introuvable", kLibrary)});
  }
  auto api = std::make_unique<Api>();
  const bool bound = bind(library, "cuInit", api->cuInit) &&
                     bind(library, "cuDeviceGetCount", api->cuDeviceGetCount) &&
                     bind(library, "cuDeviceGet", api->cuDeviceGet) &&
                     bind(library, "cuDeviceGetUuid", api->cuDeviceGetUuid) &&
                     bind(library, "cuDevicePrimaryCtxRetain", api->cuDevicePrimaryCtxRetain) &&
                     bind(library, "cuDevicePrimaryCtxRelease_v2", api->cuDevicePrimaryCtxRelease) &&
                     bind(library, "cuDevicePrimaryCtxGetState", api->cuDevicePrimaryCtxGetState) &&
                     bind(library, "cuDevicePrimaryCtxSetFlags_v2", api->cuDevicePrimaryCtxSetFlags) &&
                     bind(library, "cuCtxPushCurrent_v2", api->cuCtxPushCurrent) &&
                     bind(library, "cuCtxPopCurrent_v2", api->cuCtxPopCurrent) &&
                     bind(library, "cuStreamCreate", api->cuStreamCreate) &&
                     bind(library, "cuStreamDestroy_v2", api->cuStreamDestroy) &&
                     bind(library, "cuEventCreate", api->cuEventCreate) &&
                     bind(library, "cuEventRecord", api->cuEventRecord) &&
                     bind(library, "cuEventDestroy_v2", api->cuEventDestroy) &&
                     bind(library, "cuImportExternalMemory", api->cuImportExternalMemory) &&
                     bind(library, "cuExternalMemoryGetMappedBuffer", api->cuExternalMemoryGetMappedBuffer) &&
                     bind(library, "cuDestroyExternalMemory", api->cuDestroyExternalMemory) &&
                     bind(library, "cuMemFree_v2", api->cuMemFree) &&
                     bind(library, "cuMemcpy2DAsync_v2", api->cuMemcpy2DAsync) &&
                     bind(library, "cuStreamSynchronize", api->cuStreamSynchronize);
  if (!bound) {
    close_library(library);
    return std::unexpected(
        Refusal{RefusalCode::HwDecodeUnavailable, std::format("{} : symbole absent", kLibrary)});
  }
  // From this call on, the library stays loaded, even if cuInit fails: it may have started its threads before
  // returning the error.
  if (const CUresult result = api->cuInit(0); result != kCudaSuccess) return refuse_cuda("cuInit", result);
  return std::shared_ptr<CudaDriver>(new CudaDriver(std::move(api)));
}

// --- Devices and primary context ---

std::expected<std::vector<CudaUuid>, Refusal> CudaDriver::uuids() const {
  int count = 0;
  if (const CUresult result = api_->cuDeviceGetCount(&count); result != kCudaSuccess) {
    return refuse_cuda("cuDeviceGetCount", result);
  }
  std::vector<CudaUuid> found(static_cast<std::size_t>(count));
  for (int ordinal = 0; ordinal < count; ++ordinal) {
    CUdevice device = 0;
    if (const CUresult result = api_->cuDeviceGet(&device, ordinal); result != kCudaSuccess) {
      return refuse_cuda("cuDeviceGet", result);
    }
    CUuuid uuid{};
    if (const CUresult result = api_->cuDeviceGetUuid(&uuid, device); result != kCudaSuccess) {
      return refuse_cuda("cuDeviceGetUuid", result);
    }
    std::memcpy(found[static_cast<std::size_t>(ordinal)].data(), uuid.bytes.data(), uuid.bytes.size());
  }
  return found;
}

std::expected<int, Refusal> CudaDriver::ordinal_of(const CudaUuid& uuid) const {
  auto all = uuids();
  if (!all) return std::unexpected(all.error());
  const auto it = std::ranges::find(*all, uuid);
  if (it != all->end()) return static_cast<int>(it - all->begin());
  return std::unexpected(
      Refusal{RefusalCode::HwDecodeUnavailable,
              std::format("aucun appareil CUDA n'a l'UUID du rendu ({} appareils)", all->size())});
}

std::expected<std::uintptr_t, Refusal> CudaDriver::primary_context(int ordinal) const {
  CUdevice device = 0;
  if (const CUresult result = api_->cuDeviceGet(&device, ordinal); result != kCudaSuccess)
    return refuse_cuda("cuDeviceGet", result);
  CUcontext context = nullptr;
  if (const CUresult result = api_->cuDevicePrimaryCtxRetain(&context, device); result != kCudaSuccess)
    return refuse_cuda("cuDevicePrimaryCtxRetain", result);
  if (const CUresult result = api_->cuDevicePrimaryCtxRelease(device); result != kCudaSuccess)
    return refuse_cuda("cuDevicePrimaryCtxRelease", result);
  return std::bit_cast<std::uintptr_t>(context);
}

std::expected<PrimaryContext, Refusal> CudaDriver::retain_primary(int ordinal) const {
  CUdevice device = 0;
  if (const CUresult result = api_->cuDeviceGet(&device, ordinal); result != kCudaSuccess)
    return refuse_cuda("cuDeviceGet", result);
  // When inactive, it takes the blocking wait that FFmpeg requires from an already active context: the
  // pre-analysis stream sometimes activates it first (Vulkan engine), before NVENC chosen along the way.
  unsigned flags = 0;
  int active = 0;
  if (api_->cuDevicePrimaryCtxGetState(device, &flags, &active) == kCudaSuccess && active == 0 &&
      flags != kBlockingSync)
    api_->cuDevicePrimaryCtxSetFlags(device, kBlockingSync);
  CUcontext context = nullptr;
  if (const CUresult result = api_->cuDevicePrimaryCtxRetain(&context, device); result != kCudaSuccess)
    return refuse_cuda("cuDevicePrimaryCtxRetain", result);
  std::shared_ptr<const CudaDriver> driver = shared_from_this();
  std::shared_ptr<const void> owner(
      context, [driver, device](CUctxOpaque*) { driver->api_->cuDevicePrimaryCtxRelease(device); });
  return PrimaryContext{.context = std::bit_cast<std::uintptr_t>(context), .owner = std::move(owner)};
}

// --- Imported Vulkan memory ---

std::expected<ImportedMemory, Refusal> CudaDriver::import_memory(std::uintptr_t context,
                                                                 std::uintptr_t handle, std::size_t size,
                                                                 std::size_t offset, std::size_t bytes,
                                                                 bool dedicated) const {
  const ContextScope scope(*api_, context);
  if (!scope.ok()) return refuse_cuda("cuCtxPushCurrent", -1);
  ExternalMemoryHandleDesc desc{};
  desc.size = size;
  if (dedicated) desc.flags = kMemoryDedicated;
#if defined(_WIN32)
  desc.type = kHandleOpaqueWin32;
  desc.handle.win32.handle = std::bit_cast<void*>(handle);
#else
  // CUDA takes the imported descriptor; Vulkan keeps its own, closed with the buffer.
  desc.type = kHandleOpaqueFd;
  desc.handle.fd = dup(static_cast<int>(handle));
  if (desc.handle.fd < 0) return std::unexpected(Refusal{RefusalCode::IoFailed, "dup du descripteur Vulkan"});
#endif
  CUexternalMemory memory = nullptr;
  if (const CUresult result = api_->cuImportExternalMemory(&memory, &desc); result != kCudaSuccess) {
#if !defined(_WIN32)
    close(desc.handle.fd);  // taken by CUDA only on success
#endif
    return refuse_cuda("cuImportExternalMemory", result);
  }
  const ExternalMemoryBufferDesc buffer{.offset = offset, .size = bytes};
  CUdeviceptr pointer = 0;
  if (const CUresult result = api_->cuExternalMemoryGetMappedBuffer(&pointer, memory, &buffer);
      result != kCudaSuccess) {
    api_->cuDestroyExternalMemory(memory);
    return refuse_cuda("cuExternalMemoryGetMappedBuffer", result);
  }
  // The mapped buffer is freed before the imported memory, in the context, by the last owner, from any
  // thread.
  std::shared_ptr<const CudaDriver> driver = shared_from_this();
  std::shared_ptr<const void> owner(memory, [driver, context, pointer](CUextMemoryOpaque* m) {
    const ContextScope destroy_scope(*driver->api_, context);
    driver->api_->cuMemFree(pointer);
    driver->api_->cuDestroyExternalMemory(m);
  });
  return ImportedMemory{.pointer = static_cast<std::uintptr_t>(pointer), .owner = std::move(owner)};
}

// --- Streams and events ---

std::expected<std::uintptr_t, Refusal> CudaDriver::create_stream(std::uintptr_t context) const {
  const ContextScope scope(*api_, context);
  if (!scope.ok()) return refuse_cuda("cuCtxPushCurrent", -1);
  CUstream stream = nullptr;
  if (const CUresult result = api_->cuStreamCreate(&stream, kStreamNonBlocking); result != kCudaSuccess) {
    return refuse_cuda("cuStreamCreate", result);
  }
  return std::bit_cast<std::uintptr_t>(stream);
}

void CudaDriver::destroy_stream(std::uintptr_t context, std::uintptr_t stream) const {
  const ContextScope scope(*api_, context);
  api_->cuStreamDestroy(std::bit_cast<CUstream>(stream));
}

class CudaDriver::EventPool {
 public:
  EventPool(std::shared_ptr<const CudaDriver> driver, std::uintptr_t context)
      : driver_(std::move(driver)), context_(context) {}
  ~EventPool() {
    const ContextScope scope(*driver_->api_, context_);
    for (CUevent event : free_) driver_->api_->cuEventDestroy(event);
  }
  EventPool(const EventPool&) = delete;
  EventPool& operator=(const EventPool&) = delete;

  std::uintptr_t context() const { return context_; }
  // A free event, or null: to be created.
  CUevent take() {
    const std::scoped_lock lock(mutex_);
    if (free_.empty()) return nullptr;
    CUevent event = free_.back();
    free_.pop_back();
    return event;
  }
  void created() {
    const std::scoped_lock lock(mutex_);
    ++created_;
  }
  std::size_t created_count() const {
    const std::scoped_lock lock(mutex_);
    return created_;
  }
  // By the thread that releases the image's last copy (gpu); beyond kMaxFreeEvents free ones, destroyed in
  // the context as FFmpeg destroys its own.
  void give_back(CUevent event) {
    {
      const std::scoped_lock lock(mutex_);
      if (free_.size() < kMaxFreeEvents) {
        free_.push_back(event);
        return;
      }
    }
    const ContextScope scope(*driver_->api_, context_);
    driver_->api_->cuEventDestroy(event);
  }

 private:
  std::shared_ptr<const CudaDriver> driver_;
  std::uintptr_t context_;
  mutable std::mutex mutex_;
  std::vector<CUevent> free_;
  std::size_t created_ = 0;
};

std::shared_ptr<CudaDriver::EventPool> CudaDriver::event_pool(std::uintptr_t context) const {
  return std::make_shared<EventPool>(shared_from_this(), context);
}

std::size_t CudaDriver::created(const EventPool& pool) {
  return pool.created_count();
}

std::expected<ReadyEvent, Refusal> CudaDriver::record(const std::shared_ptr<EventPool>& pool,
                                                      std::uintptr_t stream) const {
  const ContextScope scope(*api_, pool->context());
  if (!scope.ok()) return refuse_cuda("cuCtxPushCurrent", -1);
  CUevent event = pool->take();
  if (event == nullptr) {
    if (const CUresult result = api_->cuEventCreate(&event, kEventDisableTiming); result != kCudaSuccess) {
      return refuse_cuda("cuEventCreate", result);
    }
    pool->created();
  }
  if (const CUresult result = api_->cuEventRecord(event, std::bit_cast<CUstream>(stream));
      result != kCudaSuccess) {
    pool->give_back(event);
    return refuse_cuda("cuEventRecord", result);
  }
  std::shared_ptr<const void> owner(event, [pool](CUeventOpaque* e) { pool->give_back(e); });
  return ReadyEvent{.handle = std::bit_cast<std::uintptr_t>(event), .owner = std::move(owner)};
}

// --- Copy and wait ---

std::expected<void, Refusal> CudaDriver::copy_2d(std::uintptr_t context, std::uintptr_t stream,
                                                 std::uintptr_t dst, std::size_t dst_pitch,
                                                 std::uintptr_t src, std::size_t src_pitch,
                                                 std::size_t width_bytes, std::size_t height) const {
  const ContextScope scope(*api_, context);
  if (!scope.ok()) return refuse_cuda("cuCtxPushCurrent", -1);
  Memcpy2D copy{};
  copy.src_memory_type = kMemoryTypeDevice;
  copy.src_device = static_cast<CUdeviceptr>(src);
  copy.src_pitch = src_pitch;
  copy.dst_memory_type = kMemoryTypeDevice;
  copy.dst_device = static_cast<CUdeviceptr>(dst);
  copy.dst_pitch = dst_pitch;
  copy.width_bytes = width_bytes;
  copy.height = height;
  if (const CUresult result = api_->cuMemcpy2DAsync(&copy, std::bit_cast<CUstream>(stream));
      result != kCudaSuccess) {
    return refuse_cuda("cuMemcpy2DAsync", result);
  }
  return {};
}

std::expected<void, Refusal> CudaDriver::synchronize(std::uintptr_t context, std::uintptr_t stream) const {
  const ContextScope scope(*api_, context);
  if (!scope.ok()) return refuse_cuda("cuCtxPushCurrent", -1);
  if (const CUresult result = api_->cuStreamSynchronize(std::bit_cast<CUstream>(stream));
      result != kCudaSuccess)
    return refuse_cuda("cuStreamSynchronize", result);
  return {};
}

}  // namespace kirari::media
