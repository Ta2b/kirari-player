#include <cctype>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <ncnn/blob.h>
#include <ncnn/gpu.h>
#include <ncnn/layer.h>
#include <ncnn/layer_type.h>
#include <ncnn/net.h>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if !NCNN_VULKAN || !NCNN_VALIDATION || !NCNN_STRING || !NCNN_STDIO
#error Le SDK NCNN avec Vulkan, validation, noms et E/S fichier est requis.
#endif

namespace {

// NCNN 20261020, get_masked_option() et Net::load_param() dans src/net.cpp.
constexpr int disable_vulkan = 1 << 4;
static_assert(NCNN_VERSION_NUMBER == 20261020);

void require(bool ok, const char* message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

void json_string(std::ostream& out, std::string_view value) {
  constexpr std::string_view hex = "0123456789abcdef";
  out << '"';
  for (std::size_t offset = 0; offset < value.size();) {
    const unsigned char c = value[offset];
    if (c == '"' || c == '\\') {
      out << '\\' << static_cast<char>(c);
    } else if (c < 0x20) {
      out << "\\u00" << hex[c >> 4] << hex[c & 15];
    } else if (c < 0x80) {
      out << static_cast<char>(c);
    } else {
      const std::size_t size = c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
      bool valid = c >= 0xc2 && c <= 0xf4 && size <= value.size() - offset;
      if (valid) {
        const unsigned char next = value[offset + 1];
        valid = !(c == 0xe0 && next < 0xa0) && !(c == 0xed && next >= 0xa0) && !(c == 0xf0 && next < 0x90) &&
                !(c == 0xf4 && next >= 0x90);
        for (std::size_t i = 1; valid && i < size; ++i) {
          valid = (static_cast<unsigned char>(value[offset + i]) & 0xc0) == 0x80;
        }
      }
      if (valid) {
        out << value.substr(offset, size);
        offset += size;
        continue;
      }
      out << "\\ufffd";
    }
    ++offset;
  }
  out << '"';
}

struct Instance {
  Instance() { require(ncnn::create_gpu_instance() == 0, "initialisation Vulkan refusée"); }
  ~Instance() { ncnn::destroy_gpu_instance(); }
  Instance(const Instance&) = delete;
  Instance& operator=(const Instance&) = delete;
};

struct DeviceId {
  int index = -1;
  std::uint32_t vendor = 0;
  std::string_view name;
};

unsigned long integer(const char* text, unsigned long max) {
  std::size_t used{};
  require(std::isdigit(static_cast<unsigned char>(*text)) != 0, "entier attendu");
  const auto value = std::stoul(text, &used, 0);
  require(text[used] == '\0' && value <= max, "entier hors contrat");
  return value;
}

DeviceId parse_device(int argc, char** argv) {
  require(argc == 3 || argc == 9, "usage: ncnn_audit PARAM BIN [--device INDEX --vendor ID --name NAME]");
  DeviceId id;
  for (int i = 3; i < argc; i += 2) {
    const std::string_view flag = argv[i];
    if (flag == "--device" && id.index < 0) {
      id.index = static_cast<int>(integer(argv[i + 1], std::numeric_limits<int>::max()));
    } else if (flag == "--vendor" && id.vendor == 0) {
      id.vendor = static_cast<std::uint32_t>(integer(argv[i + 1], std::numeric_limits<std::uint32_t>::max()));
      require(id.vendor != 0, "identifiant constructeur nul");
    } else if (flag == "--name" && id.name.empty()) {
      id.name = argv[i + 1];
      require(!id.name.empty(), "nom GPU vide");
    } else {
      throw std::runtime_error("option inconnue ou dupliquée");
    }
  }
  return id;
}

const ncnn::VulkanDevice* select_device(const DeviceId& id) {
  require(id.index < ncnn::get_gpu_count(), "index GPU NCNN indisponible");
  const auto& info = ncnn::get_gpu_info(id.index);
  require(info.type() == 0 || info.type() == 1, "dispositif logiciel ou virtuel interdit");
  require(info.vendor_id() == id.vendor && info.device_name() == id.name, "identité GPU différente");
  const auto* device = ncnn::get_gpu_device(id.index);
  require(device && device->is_valid(), "GPU Vulkan non valide");
  return device;
}

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

File open_file(const char* path) {
  File file(std::fopen(path, "rb"), &std::fclose);
  require(file != nullptr, "fichier NCNN illisible");
  return file;
}

void load_param(ncnn::Net& net, const char* path) {
  const auto file = open_file(path);
  require(net.load_param(file.get()) == 0, "load_param refusé");
  int tail = std::fgetc(file.get());
  while (tail != EOF && std::isspace(tail)) {
    tail = std::fgetc(file.get());
  }
  require(tail == EOF && std::ferror(file.get()) == 0, "fin du paramètre NCNN invalide");
}

void load_model(ncnn::Net& net, const char* path) {
  const auto file = open_file(path);
  require(net.load_model(file.get()) == 0, "load_model refusé");
  require(std::fgetc(file.get()) == EOF && std::ferror(file.get()) == 0, "fin des poids NCNN invalide");
}

void emit_ports(std::ostream& out, const ncnn::Net& net, const std::vector<int>& ports) {
  require(!ports.empty(), "entrées ou sorties NCNN absentes");
  out << '[';
  bool first = true;
  for (const int index : ports) {
    require(index >= 0 && static_cast<std::size_t>(index) < net.blobs().size(),
            "index d'entrée ou sortie NCNN invalide");
    const auto& blob = net.blobs()[index];
    const auto& shape = blob.shape;
    require(!blob.name.empty() && shape.dims >= 0 && shape.dims <= 4,
            "métadonnées d'entrée ou sortie NCNN invalides");
    if (!first) {
      out << ',';
    }
    first = false;
    out << "{\"index\":" << index << ",\"name\":";
    json_string(out, blob.name);
    out << ",\"shape\":[";
    if (shape.dims >= 3) {
      out << shape.c << ',';
    }
    if (shape.dims == 4) {
      out << shape.d << ',';
    }
    if (shape.dims >= 2) {
      out << shape.h << ',';
    }
    if (shape.dims >= 1) {
      out << shape.w;
    }
    out << "]}";
  }
  out << ']';
}

bool audit_layers(std::ostream& out, const ncnn::Net& net, const ncnn::VulkanDevice* device) {
  bool supported = true;
  std::size_t compute_count = 0;
  out << '[';
  const auto& layers = net.layers();
  for (std::size_t index = 0; index < layers.size(); ++index) {
    const auto* layer = layers[index];
    require(layer && !layer->name.empty() && !layer->type.empty(), "couche NCNN incomplète");
    const bool compute = layer->typeindex != ncnn::LayerType::Input;
    compute_count += compute;
    bool vulkan = layer->support_vulkan;
    if (compute && !device) {
      // Le Net CPU ne contient que les classes CPU. Interroger le registre Vulkan
      // sans initialiser de dispositif ni appeler les méthodes de pipeline.
      const std::unique_ptr<ncnn::Layer> candidate(ncnn::create_layer_vulkan(layer->typeindex));
      vulkan = candidate && candidate->support_vulkan;
    }
    vulkan = vulkan && (layer->featmask & disable_vulkan) == 0;
    if (compute && device) {
      vulkan = vulkan && layer->vkdev == device;
    }
    supported = supported && (!compute || vulkan);
    if (index != 0) {
      out << ',';
    }
    out << "{\"index\":" << index << ",\"type\":";
    json_string(out, layer->type);
    out << ",\"name\":";
    json_string(out, layer->name);
    out << ",\"compute\":" << compute << ",\"support_vulkan\":" << vulkan
        << ",\"featmask\":" << layer->featmask << '}';
  }
  require(compute_count != 0, "aucune couche de calcul NCNN");
  out << ']';
  return supported;
}

int run(int argc, char** argv) {
  const auto id = parse_device(argc, argv);
  std::optional<Instance> instance;
  const ncnn::VulkanDevice* device = nullptr;
  if (id.index >= 0) {
    instance.emplace();
    device = select_device(id);
  }
  ncnn::Net net;
  auto& opt = net.opt;
  opt.num_threads = 2;
  opt.use_vulkan_compute = device != nullptr;
  // Profil FP32 de la sonde de résidence. Les poids peuvent être stockés en FP16.
  opt.use_fp16_storage = false;
  opt.use_fp16_packed = false;
  opt.use_fp16_arithmetic = false;
  opt.use_fp16_uniform = false;
  opt.use_bf16_storage = false;
  opt.use_bf16_packed = false;
  opt.use_int8_inference = false;
  opt.use_int8_storage = false;
  opt.use_int8_packed = false;
  opt.use_int8_arithmetic = false;
  opt.use_int8_uniform = false;
  opt.use_packing_layout = false;
  if (device) {
    net.set_vulkan_device(device);
  }
  load_param(net, argv[1]);
  std::ostringstream layers;
  layers << std::boolalpha;
  std::string_view proof = "cpu_loaded";
  bool supported = true;
  if (device) {
    require(opt.use_vulkan_compute && net.vulkan_device() == device,
            "Vulkan désactivé au chargement du graphe");
    supported = audit_layers(layers, net, device);
    proof = "vulkan_param";
  }
  if (supported) {
    load_model(net, argv[2]);
    if (device) {
      require(opt.use_vulkan_compute && net.vulkan_device() == device,
              "Vulkan désactivé après création des pipelines");
      proof = "vulkan_pipeline";
      layers.str({});
      layers.clear();
    }
    supported = audit_layers(layers, net, device);
  }

  std::ostringstream result;
  result << "{\"proof\":";
  json_string(result, proof);
  result << ",\"status\":\"" << (supported ? "pass" : "rejected") << "\",\"inputs\":";
  emit_ports(result, net, net.input_indexes());
  result << ",\"outputs\":";
  emit_ports(result, net, net.output_indexes());
  result << ",\"layers\":" << layers.str() << '}';
  std::cout << result.str() << '\n';
  return supported ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cout << "{\"proof\":null,\"status\":\"error\",\"error\":";
    json_string(std::cout, error.what());
    std::cout << "}\n";
    return 2;
  }
}
