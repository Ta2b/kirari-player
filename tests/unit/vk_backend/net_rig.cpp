#include "net_rig.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stop_token>

#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "kirari_vk_backend_tests_spirv.h"
#include "lower/graph.h"
#include "vulkan_validation.h"

namespace kirari::gpu::vk::test {
namespace {

std::vector<std::byte> to_bytes(const kirari::lower::Value& value, kirari::lower::DataType type) {
  std::vector<std::byte> out(value.f.size() * (type == kirari::lower::DataType::F16 ? 2 : 4));
  for (std::size_t k = 0; k < value.f.size(); ++k) {
    if (type == kirari::lower::DataType::F16) {
      const std::uint16_t bits = kernels::ref::float_to_half(value.f[k]);
      std::memcpy(out.data() + (2 * k), &bits, 2);
    } else {
      std::memcpy(out.data() + (4 * k), &value.f[k], 4);
    }
  }
  return out;
}

kirari::lower::Value from_bytes(std::span<const std::byte> bytes, const kirari::lower::Tensor& tensor) {
  kirari::lower::Value v{.type = tensor.type, .dims = tensor.dims};
  const std::size_t count = kirari::lower::element_count(tensor.dims);
  v.f.resize(count);
  for (std::size_t k = 0; k < count; ++k) {
    if (tensor.type == kirari::lower::DataType::F16) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + (2 * k), 2);
      v.f[k] = kernels::ref::half_to_float(bits);
    } else {
      std::memcpy(&v.f[k], bytes.data() + (4 * k), 4);
    }
  }
  return v;
}

}  // namespace

std::string describe(const Refusal& refusal) {
  return std::format("{}: {}", name(refusal.code), refusal.detail);
}

NetRig make_net_rig() {
  auto context = kirari::test::with_validation([](bool validation, kirari::test::ValidationSink sink) {
    return VkContext::create(
        {.validation = validation, .validation_sink = std::move(sink), .cooperative_matrix = true});
  });
  if (!context) {
    const RefusalCode code = context.error().code;
    if (code == RefusalCode::LibraryUnavailable || code == RefusalCode::DeviceUnavailable) {
      SKIP("no Vulkan: " << describe(context.error()));
    }
    FAIL(describe(context.error()));
  }
  NetRig rig;
  rig.context = std::move(*context);
  rig.memory = require_value(MemoryAllocator::create(*rig.context));
  rig.pipelines = require_value(PipelineCache::create(*rig.context));
  rig.target = profile_device(*rig.context).target;
  return rig;
}

void release_pipelines(NetRig& rig) {
  rig.pipelines.reset();
  rig.pipelines = require_value(PipelineCache::create(*rig.context));
}

void require_f16(const NetRig& rig) {
  if (!rig.target.f16_storage) SKIP("no 16-bit storage on " << rig.context->caps().device_name);
}

void dirty_shared_memory(NetRig& rig) {
  // Groups enough for each thread of a CPU driver, and each unit of a card, to run one.
  constexpr std::uint32_t kGroups = 256;
  const auto shader = std::ranges::find(spirv::shaders(), "shared_remains", &spirv::SpirvShader::name);
  REQUIRE(shader != spirv::shaders().end());
  const std::array places{rig.context->caps().max_shared_memory / 16U};
  const Pipeline* pipeline = require_value(rig.pipelines->get(
      {.shader = shader->name, .constants = places, .buffers = 1, .spirv = shader->words}));
  Recorder recorder = require_value(Recorder::begin(*rig.context, *rig.memory));
  const std::array seen{require_value(recorder.scratch(VkDeviceSize{kGroups} * 4))};
  require_ok(recorder.dispatch(*pipeline, seen, {}, {}, {kGroups, 1, 1}));
  const std::unique_ptr<Recording> recording = require_value(recorder.finish());
  require_ok(rig.context->submit(*recording));
  require_ok(rig.context->wait_on_host(recording->last_run()));
}

std::vector<net::MatrixForm> matrix_forms(NetRig& rig) {
  // The cache keeps the first module loaded under a name: a stop asked beforehand leaves the pipelines out.
  std::vector<PipelineDesc> modules;
  for (const spirv::SpirvShader& shader : spirv::shaders())
    modules.push_back({.shader = shader.name, .spirv = shader.words});
  std::stop_source stop;
  stop.request_stop();
  rig.pipelines->prepare(modules, {.stop = stop.get_token()});
  std::vector<net::MatrixForm> forms{net::MatrixForm::Emulated};
  if (!rig.target.matrix_units || net::detail::matrix_subgroup(rig.target) != 32) return forms;
  forms.push_back(net::MatrixForm::Whole);
  if (profile_device(*rig.context).matrix_shapes.contains("16×8×8 f16→f16"))
    forms.push_back(net::MatrixForm::ByEight);
  return forms;
}

std::string_view form_name(net::MatrixForm form) {
  constexpr std::array<std::string_view, 3> kNames{"whole products", "products by eight inputs",
                                                   "products written out"};
  return kNames.at(static_cast<std::size_t>(form));
}

net::Target target_in(const NetRig& rig, net::MatrixForm form) {
  net::Target target = rig.target;
  target.matrix_units = form != net::MatrixForm::Emulated;
  target.matrix_by_eight = form == net::MatrixForm::ByEight;
  return target;
}

std::vector<kirari::lower::Value> run_on_device(NetRig& rig, const kirari::lower::Graph& graph,
                                                std::span<const kirari::lower::NamedValue> inputs,
                                                std::span<const net::KernelChoice> choices,
                                                std::chrono::nanoseconds timeout) {
  std::vector<net::KernelChoice> chosen(choices.begin(), choices.end());
  if (chosen.empty()) chosen = require_value(net::default_choices(graph, rig.target));
  return run_program(rig, graph, require_value(net::lower(graph, chosen, rig.target)), inputs, timeout);
}

std::vector<kirari::lower::Value> run_program(NetRig& rig, const kirari::lower::Graph& graph,
                                              net::Program program,
                                              std::span<const kirari::lower::NamedValue> inputs,
                                              std::chrono::nanoseconds timeout) {
  // A sentinel (0x7F: NaN in FP16, 3.4e38 in FP32), like vk_compute: a region that the engine does not write
  // does not pass for a zero of the reference, nor for what the kernel tried before left there.
  constexpr std::uint8_t kSentinel = 0x7F;
  auto engine = require_value(net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph,
                                                     std::move(program), {.fill = 0x01010101U * kSentinel}));

  std::vector<Buffer> in_buffers;
  std::vector<BufferView> in_views;
  for (std::size_t k = 0; k < graph.inputs.size(); ++k) {
    const kirari::lower::Tensor& t = graph.tensors[graph.inputs[k]];
    const auto found = std::ranges::find(inputs, t.name, &kirari::lower::NamedValue::name);
    REQUIRE(found != inputs.end());
    const std::vector<std::byte> bytes = to_bytes(found->value, t.type);
    Buffer buffer = require_value(Buffer::create(*rig.context, *rig.memory, bytes.size(), MemoryUse::Device));
    require_ok(upload(*rig.context, *rig.memory, buffer, 0, bytes));
    in_views.push_back(buffer.view());
    in_buffers.push_back(std::move(buffer));
  }
  std::vector<Buffer> out_buffers;
  std::vector<BufferView> out_views;
  for (std::size_t k = 0; k < graph.outputs.size(); ++k) {
    Buffer buffer =
        require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(k), MemoryUse::Device));
    require_ok(upload(*rig.context, *rig.memory, buffer, 0,
                      std::vector<std::byte>(engine->output_bytes(k), std::byte{kSentinel})));
    out_views.push_back(buffer.view());
    out_buffers.push_back(std::move(buffer));
  }
  dirty_shared_memory(rig);
  Recording* recording = require_value(engine->recording(in_views, out_views));
  require_ok(rig.context->submit(*recording));
  require_ok(rig.context->wait_on_host(recording->last_run(), timeout));

  std::vector<kirari::lower::Value> out;
  for (std::size_t k = 0; k < graph.outputs.size(); ++k) {
    std::vector<std::byte> bytes(engine->output_bytes(k));
    require_ok(download(*rig.context, *rig.memory, out_buffers[k], 0, bytes));
    out.push_back(from_bytes(bytes, graph.tensors[graph.outputs[k]]));
  }
  return out;
}

std::vector<float> measured_output(const kirari::lower::Graph& graph, std::size_t node,
                                   const net::Measured& measured) {
  REQUIRE(measured.output.has_value());
  const std::span<const std::byte> bytes(measured.output->mapped(), measured.output->size());
  std::vector<float> out;
  if (graph.tensors[graph.nodes[node].outputs[0]].type == kirari::lower::DataType::F16) {
    std::vector<std::uint16_t> halves(bytes.size() / 2);
    std::memcpy(halves.data(), bytes.data(), bytes.size());
    out.resize(halves.size());
    kernels::ref::halves_to_floats(halves, out);
  } else {
    out.resize(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
  }
  return out;
}

std::vector<kirari::lower::Value> run_reference(const kirari::lower::Graph& graph,
                                                std::span<const kirari::lower::NamedValue> inputs) {
  std::vector<kirari::lower::NamedValue> outputs = require_value(kirari::lower::run(graph, inputs));
  std::vector<kirari::lower::Value> out;
  for (kirari::lower::NamedValue& o : outputs) out.push_back(std::move(o.value));
  return out;
}

void require_close(const kirari::lower::Value& got, const kirari::lower::Value& want, Tolerance tolerance,
                   const std::string& what) {
  REQUIRE(got.f.size() == want.f.size());
  std::size_t worst = 0;
  float worst_excess = -1.0F;
  std::size_t failures = 0;
  for (std::size_t k = 0; k < got.f.size(); ++k) {
    const float bound = tolerance.atol + (tolerance.rtol * std::fabs(want.f[k]));
    const float error = std::fabs(got.f[k] - want.f[k]);
    const bool bad = !(error <= bound) && !(std::isnan(got.f[k]) && std::isnan(want.f[k]));
    if (bad) ++failures;
    if (error - bound > worst_excess || (bad && failures == 1)) {
      worst_excess = error - bound;
      worst = k;
    }
  }
  INFO(std::format("{}: {} deviations out of {}, worst at {}: {} instead of {}", what, failures, got.f.size(),
                   worst, got.f.empty() ? 0.0F : got.f[worst], want.f.empty() ? 0.0F : want.f[worst]));
  CHECK(failures == 0);
}

void check_graph(NetRig& rig, const kirari::lower::Graph& graph,
                 std::span<const kirari::lower::NamedValue> inputs, Tolerance tolerance,
                 std::span<const net::KernelChoice> choices, std::chrono::nanoseconds timeout) {
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  const std::vector<kirari::lower::Value> got = run_on_device(rig, graph, inputs, choices, timeout);
  REQUIRE(got.size() == want.size());
  for (std::size_t k = 0; k < got.size(); ++k) {
    require_close(got[k], want[k], tolerance, graph.tensors[graph.outputs[k]].name);
  }
}

kirari::lower::Value test_values(kirari::lower::DataType type, const kirari::lower::Dims& dims,
                                 std::size_t seed, float lo, float hi) {
  kirari::lower::Value v{.type = type, .dims = dims};
  const std::size_t count = kirari::lower::element_count(dims);
  v.f.resize(count);
  // Fractional part of (k + seed) × φ: a deterministic and well-spread sequence.
  constexpr double kPhi = 0.6180339887498949;
  for (std::size_t k = 0; k < count; ++k) {
    const double u = std::fmod(static_cast<double>(k + (seed * 7919)) * kPhi, 1.0);
    float x = lo + static_cast<float>(u) * (hi - lo);
    if (type == kirari::lower::DataType::F16) x = kernels::ref::round_to_half(x);
    v.f[k] = x;
  }
  return v;
}

std::vector<double> conv_transpose_of(const net::ConvTail& tail, const std::vector<double>& f, int h, int w) {
  const int ci = tail.in_channels;
  const int co = tail.out_channels;
  const int oh = 2 * h;
  const int ow = 2 * w;
  std::vector<double> out(static_cast<std::size_t>(co * oh * ow));
  for (int o = 0; o < co; ++o) {
    for (int oy = 0; oy < oh; ++oy) {
      for (int ox = 0; ox < ow; ++ox) {
        double sum = tail.bias[static_cast<std::size_t>(o)];
        for (int ky = 0; ky < 4; ++ky) {
          for (int kx = 0; kx < 4; ++kx) {
            if ((oy + 1 - ky) % 2 != 0 || (ox + 1 - kx) % 2 != 0) continue;
            const int iy = (oy + 1 - ky) / 2;
            const int ix = (ox + 1 - kx) / 2;
            if (oy + 1 - ky < 0 || ox + 1 - kx < 0 || iy >= h || ix >= w) continue;
            for (int c = 0; c < ci; ++c)
              sum += tail.weights[static_cast<std::size_t>(((c * co + o) * 4 + ky) * 4 + kx)] *
                     f[static_cast<std::size_t>((iy * w + ix) * ci + c)];
          }
        }
        out[static_cast<std::size_t>((o * oh + oy) * ow + ox)] = sum;
      }
    }
  }
  return out;
}

}  // namespace kirari::gpu::vk::test
