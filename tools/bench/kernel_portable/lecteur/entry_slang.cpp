// Module du clone de banc. Les 36 dispatchs touchent directement les tampons Vulkan partagés.
// Les appels du second appareil chargent les prototypes Vulkan avant le socle VK_NO_PROTOTYPES.
#include "slang_import.h"

// API du lecteur.
#include "core/dynamic_library.h"
#include "core/file_sync.h"
#include "gpu/vulkan/backend/entry_points.h"
#include "prepare/sha256.h"

namespace {
using namespace kirari;
using namespace kirari::gpu;
namespace net = vk::net;
namespace fs = std::filesystem;
using slang_reader::Imported;
using slang_reader::Recording;
using slang_reader::Session;
constexpr std::string_view kBalanced = "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c";
constexpr Shape kX{{1, 3, 1080, 1920}}, kY{{1, 3, 2160, 3840}};

auto error(std::string msg) {
  return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "Slang SPAN : " + msg});
}
std::string hash(const fs::path& path) {
  auto output = prepare::sha256_file(path);
  if (!output) throw std::runtime_error(output.error().detail);
  return *output;
}
c64::balanced::Plan verified(const fs::path& root) {
  c64::require(hash(root / "SHA256SUMS") == SLANG_PACKAGE_SHA, "empreinte du paquet Slang incorrecte");
  std::ifstream sums(root / "SHA256SUMS");
  std::string digest, name;
  std::map<fs::path, bool> files;
  while (sums >> digest >> name) {
    c64::require(fs::path(name).filename() == name && name != "." && name != ".." &&
                     files.emplace(root / name, true).second && hash(root / name) == digest,
                 "fichier de paquet Slang incorrect");
  }
  c64::require(files.contains(root / "plan.tsv"), "plan absent du manifeste");
  auto plan = c64::balanced::load_plan(root);
  for (const auto& [_, k] : plan.kernels) c64::require(files.contains(k.file), "SPIR-V hors du manifeste");
  for (const auto& [_, v] : plan.views)
    c64::require(v.file.empty() || files.contains(v.file), "poids hors du manifeste");
  return plan;
}

struct Program {
  std::shared_ptr<Session> session;
  c64::balanced::Plan plan;
  c64::balanced::Network network;
  std::deque<std::shared_ptr<Recording>> cache;
  Program(std::shared_ptr<Session> s, const fs::path& root)
      : session(std::move(s)), plan(verified(root)), network(session->gpu, plan, 1) {
    std::scoped_lock lock(session->queue);
    network.initialize();
    std::fprintf(stderr, "Slang SPAN direct : %zu lancements, %zu SPIR-V, paquet %s, X/Y Vulkan sans copie\n",
                 plan.launches.size(), plan.kernels.size(), SLANG_PACKAGE_SHA);
  }
  std::shared_ptr<Recording> commands(Imported& x, Imported& y) {
    for (const auto& r : cache)
      if (r->tensors[0].get() == &x && r->tensors[1].get() == &y) return r;
    auto r = std::make_shared<Recording>(session, x, y);
    r->record(network);
    cache.push_back(r);
    if (cache.size() > 4) cache.pop_front();
    return r;
  }
};

class Network final : public net::RuntimeNet {
  std::shared_ptr<Program> program_;
  net::IoNames names_;
  struct Loan {
    std::shared_ptr<Program> program;
    std::shared_ptr<Recording> record;
  };
  static bool matches(std::span<const net::HostBinding> binding, const Shape& shape) {
    return binding.size() == 1 && binding[0].device && binding[0].type == TensorType::F16 &&
           binding[0].shape == shape && binding[0].bytes >= std::uint64_t(shape.dims[2] * shape.dims[3] * 6);
  }

 public:
  Network(std::shared_ptr<Program> p, net::IoNames n) : program_(std::move(p)), names_(std::move(n)) {}
  std::span<const std::string> input_names() const override { return names_.inputs; }
  std::span<const std::string> output_names() const override { return names_.outputs; }
  vk::Done run(std::span<const net::HostBinding>, std::span<const net::HostBinding>) override {
    return error("interop Vulkan nécessaire");
  }
  std::expected<std::shared_ptr<void>, Refusal> run_device(std::span<const net::HostBinding> xs,
                                                           std::span<const net::HostBinding> ys,
                                                           std::uint64_t wait, std::uint64_t signal) override
      try {
    if (!matches(xs, kX) || !matches(ys, kY)) return error("les deux tenseurs FP16 NCHW du film sont requis");
    auto& x = *reinterpret_cast<Imported*>(xs[0].device);
    auto& y = *reinterpret_cast<Imported*>(ys[0].device);
    if (x.session != program_->session || y.session != program_->session || x.bytes < xs[0].bytes ||
        y.bytes < ys[0].bytes)
      return error("vue Vulkan incompatible");
    std::scoped_lock lock(program_->session->queue);
    auto r = program_->commands(x, y);
    auto loan = std::make_shared<Loan>(program_, r);
    r->submit(wait, signal);
    return loan;
  } catch (const std::exception& e) {
    return error(e.what());
  }
};

class Runtime final : public net::Runtime {
  std::shared_ptr<Session> session_;
  std::string device_;
  fs::path folder_;

 public:
  Runtime(std::shared_ptr<Session> s, std::string device, fs::path folder)
      : session_(std::move(s)), device_(std::move(device)), folder_(std::move(folder)) {}
  std::string_view name() const override { return "slang"; }
  std::string device_name() const override { return device_; }
  std::string version() const override { return "spirv-v1"; }
  std::string_view recipe() const override { return SLANG_PACKAGE_SHA; }
  std::string_view extension() const override { return ".slang"; }
  bool shares_device_memory() const override { return true; }
  vk::Done import_timeline(int fd) override try {
    session_->import_timeline(fd);
    return {};
  } catch (const std::exception& e) {
    return error(e.what());
  }
  std::expected<net::DeviceMemory, Refusal> import_device(std::uintptr_t fd, std::size_t allocation,
                                                          std::size_t bytes) override try {
    auto memory = std::make_shared<Imported>(session_);
    memory->load(static_cast<int>(fd), allocation, bytes);
    return net::DeviceMemory{reinterpret_cast<std::uintptr_t>(memory.get()), memory};
  } catch (const std::exception& e) {
    return error(e.what());
  }
  vk::Done build(const ModelSpec& model, std::span<const net::InputShape> inputs, const fs::path& out,
                 Progress& progress) override {
    if (progress.stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "Slang"});
    if (model.precision != TensorType::F16 || inputs.size() != 1 ||
        !std::ranges::equal(inputs[0].dims, kX.dims))
      return error("Balanced FP16 1920×1080 requis");
    auto sha = prepare::sha256_file(model.onnx_path);
    if (!sha || *sha != kBalanced || model.sha256 != kBalanced)
      return error("SHA-256 ONNX Balanced inattendu");
    return core::write_text_atomically(out, SLANG_PACKAGE_SHA);
  }
  std::expected<std::unique_ptr<net::RuntimeNet>, Refusal> load(const fs::path& path) override try {
    auto names = net::read_io_names(path);
    if (!names) return std::unexpected(names.error());
    return std::make_unique<Network>(std::make_shared<Program>(session_, folder_), std::move(*names));
  } catch (const std::exception& e) {
    return error(e.what());
  }
};

std::expected<std::shared_ptr<net::Runtime>, Refusal> make(const vk::DeviceCaps& caps) try {
  auto s = std::make_shared<Session>(caps.uuid);
  auto dir = library_containing(reinterpret_cast<const void*>(&make)).parent_path() / "paquet";
  return std::make_shared<Runtime>(std::move(s), caps.device_name, std::move(dir));
} catch (const std::exception& e) {
  return error(e.what());
}
vk::BackendOptions options() {
  return {.runtime = &make};
}
}  // namespace
KIRARI_VULKAN_BACKEND_ENTRY_POINTS("Slang", options)
