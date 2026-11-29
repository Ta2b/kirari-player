#include <array>
#include <charconv>
#include <cuda.h>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>

#include "core/dynamic_library.h"
#include "core/file_sync.h"
#include "gpu/vulkan/backend/entry_points.h"
#include "gpu/zml/cuda_timeline.h"
#include "prepare/sha256.h"

namespace {
using namespace kirari;
using namespace kirari::gpu;
namespace net = vk::net;
namespace fs = std::filesystem;
constexpr std::string_view kBalanced = "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c";
constexpr Shape kX{{1, 3, 1080, 1920}}, kY{{1, 3, 2160, 3840}};

auto error(std::string msg) {
  return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "Triton SPAN : " + msg});
}
void check(CUresult status, std::string_view action) {
  if (status == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(status, &message);
  throw std::runtime_error(std::format("{} : {} ({})", action, message ? message : "CUDA", int(status)));
}
std::string hash(const fs::path& path) {
  auto output = prepare::sha256_file(path);
  if (!output) throw std::runtime_error(output.error().detail);
  return *output;
}
unsigned number(const std::string& field) {
  unsigned value = 0;
  auto [end, ec] = std::from_chars(field.data(), field.data() + field.size(), value);
  if (ec != std::errc{} || end != field.data() + field.size()) throw std::runtime_error("nombre invalide");
  return value;
}
struct Gpu {
  std::shared_ptr<media::CudaDriver> driver;
  media::PrimaryContext ctx;
  std::uintptr_t stream = 0;
  std::shared_ptr<zml::CudaTimeline> timeline;
  std::mutex sequence;
  ~Gpu() {
    if (stream) driver->destroy_stream(ctx.context, stream);
  }
  CUstream cuda_stream() const { return reinterpret_cast<CUstream>(stream); }
  template <class F>
  vk::Done in_context(F f) {
    std::string failure;
    auto ok = driver->in_context(ctx.context, [&] {
      try {
        f();
      } catch (const std::exception& e) {
        failure = e.what();
      }
    });
    if (!ok) return ok;
    if (!failure.empty()) return error(std::move(failure));
    return {};
  }
};

struct Kernel {
  CUfunction function{};
  unsigned grid{}, block{}, shared{};
};
struct Launch {
  Kernel kernel;
  std::vector<void*> args;
};
struct Program {
  std::shared_ptr<Gpu> gpu;
  fs::path root;
  std::map<std::string, CUdeviceptr> variables{{"X", 0}, {"Y", 0}, {"0", 0}};
  std::vector<CUdeviceptr> owned;
  std::vector<CUmodule> modules;
  std::map<std::string, Kernel> kernels;
  std::vector<Launch> launches;
  std::set<std::string> files;
  explicit Program(std::shared_ptr<Gpu> handle, fs::path dir)
      : gpu(std::move(handle)), root(std::move(dir)) {}
  ~Program() {
    static_cast<void>(gpu->in_context([&] {
      cuStreamSynchronize(gpu->cuda_stream());
      for (auto mod : modules) cuModuleUnload(mod);
      for (auto ptr : owned) cuMemFree(ptr);
    }));
  }
  void verify() {
    if (hash(root / "SHA256SUMS") != TRITON_PACKAGE_SHA) throw std::runtime_error("empreinte du paquet");
    std::ifstream checks(root / "SHA256SUMS");
    std::string digest, name;
    while (checks >> digest >> name) {
      if (fs::path(name).filename() != name || name == "." || name == ".." || !files.insert(name).second ||
          hash(root / name) != digest)
        throw std::runtime_error("empreinte de " + name);
    }
    if (!files.contains("plan.tsv")) throw std::runtime_error("plan absent du paquet");
  }
  fs::path asset(const std::string& file) const {
    if (!files.contains(file)) throw std::runtime_error("fichier absent du manifeste : " + file);
    return root / file;
  }
  void buffer(const std::vector<std::string>& f) {
    const auto size = number(f[2]);
    if (!size || variables.contains(f[1])) throw std::runtime_error("tampon invalide");
    CUdeviceptr ptr{};
    check(cuMemAlloc(&ptr, size), f[1]);
    owned.push_back(ptr);
    variables.emplace(f[1], ptr);
    if (f[3] == "-") return;
    auto path = asset(f[3]);
    if (fs::file_size(path) != size) throw std::runtime_error("taille de " + f[3]);
    std::vector<char> bytes(size);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(bytes.data(), size)) throw std::runtime_error("lecture de " + f[3]);
    check(cuMemcpyHtoD(ptr, bytes.data(), size), f[1]);
  }
  void kernel(const std::vector<std::string>& f) {
    if (kernels.contains(f[1])) throw std::runtime_error("noyau dupliqué");
    CUmodule mod{};
    check(cuModuleLoad(&mod, asset(f[2]).c_str()), f[2]);
    modules.push_back(mod);
    Kernel k{.grid = number(f[4]), .block = number(f[5]), .shared = number(f[6])};
    check(cuModuleGetFunction(&k.function, mod, f[3].c_str()), f[3]);
    if (k.shared > 49152)
      check(cuFuncSetAttribute(k.function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(k.shared)),
            f[3]);
    kernels.emplace(f[1], k);
  }
  void load() {
    std::ifstream plan(asset("plan.tsv"));
    std::string line;
    if (!std::getline(plan, line) || line != std::format("span-triton-v1\t1920\t1080\t{}", kBalanced))
      throw std::runtime_error("entête du programme");
    while (std::getline(plan, line)) {
      std::vector<std::string> f;
      std::istringstream parser(line);
      for (std::string field; std::getline(parser, field, '\t');) f.push_back(field);
      if (f.size() == 4 && f[0] == "buffer")
        buffer(f);
      else if (f.size() == 7 && f[0] == "kernel")
        kernel(f);
      else if (f.size() >= 5 && f[0] == "launch" && f.back() == "0" && f[f.size() - 2] == "0") {
        Launch cmd{kernels.at(f[1]), {}};
        for (std::size_t i = 2; i < f.size(); ++i) cmd.args.push_back(&variables.at(f[i]));
        launches.push_back(std::move(cmd));
      } else
        throw std::runtime_error("instruction de plan invalide : " + line);
    }
    const bool direct = launches.size() == 36 && kernels.size() == 7;
    const bool fused = launches.size() == 28 && kernels.size() == 6 &&
                       kernels.contains("stencil_gate");
    if (!direct && !fused) throw std::runtime_error("plan SPAN Balanced inattendu");
    std::fprintf(stderr, "Triton SPAN direct : %zu lancements, %zu CUBIN, paquet %s\n", launches.size(),
                 modules.size(), TRITON_PACKAGE_SHA);
  }
  void execute(std::uintptr_t x, std::uintptr_t y) {
    variables.at("X") = x;
    variables.at("Y") = y;
    for (auto& cmd : launches) {
      const auto& k = cmd.kernel;
      check(cuLaunchKernel(k.function, k.grid, 1, 1, k.block, 1, 1, k.shared, gpu->cuda_stream(),
                           cmd.args.data(), nullptr),
            "cuLaunchKernel");
    }
  }
};

class Network final : public net::RuntimeNet {
 public:
  Network(std::shared_ptr<Program> program, net::IoNames names)
      : p_(std::move(program)), names_(std::move(names)) {}
  std::span<const std::string> input_names() const override { return names_.inputs; }
  std::span<const std::string> output_names() const override { return names_.outputs; }
  vk::Done run(std::span<const net::HostBinding>, std::span<const net::HostBinding>) override {
    return error("interop GPU nécessaire");
  }
  static bool matches(std::span<const net::HostBinding> binding, const Shape& shape) {
    return binding.size() == 1 && binding[0].device && binding[0].type == TensorType::F16 &&
           binding[0].shape == shape && binding[0].bytes >= std::uint64_t(shape.dims[2] * shape.dims[3] * 6);
  }
  std::expected<std::shared_ptr<void>, Refusal> run_device(std::span<const net::HostBinding> xs,
                                                           std::span<const net::HostBinding> ys,
                                                           std::uint64_t wait, std::uint64_t done) override {
    auto& gpu = *p_->gpu;
    std::lock_guard lock(gpu.sequence);
    if (!matches(xs, kX) || !matches(ys, kY) || !gpu.timeline)
      return error("tenseurs ou timeline incompatibles");
    if (auto ok = gpu.timeline->wait(gpu.stream, wait); !ok) return std::unexpected(ok.error());
    if (auto ok = gpu.in_context([&] { p_->execute(xs[0].device, ys[0].device); }); !ok) {
      static_cast<void>(gpu.driver->synchronize(gpu.ctx.context, gpu.stream));
      return std::unexpected(ok.error());
    }
    if (auto ok = gpu.timeline->signal(gpu.stream, done); !ok) {
      static_cast<void>(gpu.driver->synchronize(gpu.ctx.context, gpu.stream));
      return std::unexpected(ok.error());
    }
    return p_;
  }

 private:
  std::shared_ptr<Program> p_;
  net::IoNames names_;
};

class Runtime final : public net::Runtime {
 public:
  Runtime(std::shared_ptr<Gpu> gpu, std::string device, fs::path folder)
      : gpu_(std::move(gpu)), device_(std::move(device)), folder_(std::move(folder)) {}
  std::string_view name() const override { return "triton"; }
  std::string device_name() const override { return device_; }
  std::string version() const override { return "3.8.0"; }
  std::string_view recipe() const override { return TRITON_PACKAGE_SHA; }
  std::string_view extension() const override { return ".triton"; }
  bool shares_device_memory() const override { return true; }
  vk::Done import_timeline(int fd) override {
    auto timeline = zml::CudaTimeline::import(gpu_->driver, gpu_->ctx, fd);
    if (!timeline) return std::unexpected(timeline.error());
    gpu_->timeline = *timeline;
    return {};
  }
  std::expected<net::DeviceMemory, Refusal> import_device(std::uintptr_t fd, std::size_t size,
                                                          std::size_t bytes) override {
    auto mem = gpu_->driver->import_memory(gpu_->ctx.context, fd, size, 0, bytes, true);
    if (!mem) return std::unexpected(mem.error());
    return net::DeviceMemory{mem->pointer, std::move(mem->owner)};
  }
  vk::Done build(const ModelSpec& model, std::span<const net::InputShape> inputs, const fs::path& out,
                 Progress& progress) override {
    if (progress.stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "Triton"});
    if (model.precision != TensorType::F16 || inputs.size() != 1 ||
        !std::ranges::equal(inputs[0].dims, kX.dims))
      return error("seul Balanced FP16 1920×1080 est reconnu dans ce banc");
    auto sha = prepare::sha256_file(model.onnx_path);
    if (!sha || *sha != kBalanced || model.sha256 != kBalanced)
      return error("SHA-256 ONNX Balanced inattendu");
    return core::write_text_atomically(out, TRITON_PACKAGE_SHA);
  }
  std::expected<std::unique_ptr<net::RuntimeNet>, Refusal> load(const fs::path& path) override {
    auto names = net::read_io_names(path);
    if (!names) return std::unexpected(names.error());
    auto p = std::make_shared<Program>(gpu_, folder_);
    try {
      p->verify();
    } catch (const std::exception& e) {
      return error(e.what());
    }
    if (auto ok = gpu_->in_context([&] { p->load(); }); !ok) return std::unexpected(ok.error());
    return std::make_unique<Network>(std::move(p), std::move(*names));
  }

 private:
  std::shared_ptr<Gpu> gpu_;
  std::string device_;
  fs::path folder_;
};
std::expected<std::shared_ptr<net::Runtime>, Refusal> make(const vk::DeviceCaps& caps) {
  if (caps.vendor_id != 0x10de) return error("GPU NVIDIA requis");
  auto driver = media::CudaDriver::load();
  if (!driver) return std::unexpected(driver.error());
  auto ordinal = (*driver)->ordinal_of(caps.uuid);
  if (!ordinal) return std::unexpected(ordinal.error());
  auto ctx = (*driver)->retain_primary(*ordinal);
  if (!ctx) return std::unexpected(ctx.error());
  auto stream = (*driver)->create_stream(ctx->context);
  if (!stream) return std::unexpected(stream.error());
  auto gpu = std::make_shared<Gpu>();
  gpu->driver = *driver;
  gpu->ctx = *ctx;
  gpu->stream = *stream;
  auto folder = library_containing(reinterpret_cast<const void*>(&make)).parent_path() / "paquet";
  return std::make_shared<Runtime>(std::move(gpu), caps.device_name, std::move(folder));
}
vk::BackendOptions options() {
  return {.runtime = &make};
}
}  // namespace
KIRARI_VULKAN_BACKEND_ENTRY_POINTS("Triton", options)
