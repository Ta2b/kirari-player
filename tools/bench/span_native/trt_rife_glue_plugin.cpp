// Greffon TensorRT de banc uniquement : enveloppe la vraie colle CUDA B1 -> B2 de RIFE 4.25.
// Aucun changement du calcul ou layout : pas de workspace, allocation ni synchronisation.
#include <NvInferRuntime.h>
#include <cstdint>
#include <new>

#include "gpu/cuda/backend/rife_fused_kernels.h"

namespace {
using namespace nvinfer1;
using namespace kirari::gpu::cuda;

constexpr char kName[] = "KirariBenchRifeB1B2Glue";
constexpr char kVersion[] = "1";
constexpr PluginFieldCollection kFields{0, nullptr};

bool dims(const Dims& d, int64_t n, int64_t c, int64_t h, int64_t w) noexcept {
  return d.nbDims == 4 && d.d[0] == n && d.d[1] == c && d.d[2] == h && d.d[3] == w;
}

TensorFormat format(int position) noexcept {
  // Y0, Y1, X2 sont HWC8. Source CHW, encodeurs logiquement NHWC et stockés en LINEAR : les quatre
  // demi-flottants contigus par pixel de production, sans Reformat.
  return position == 0 || position == 1 || position == 5 ? TensorFormat::kHWC8 : TensorFormat::kLINEAR;
}

bool validate(const PluginTensorDesc* in, const PluginTensorDesc* out) noexcept {
  if (in[2].dims.nbDims != 4) return false;
  const auto h = in[2].dims.d[2], w = in[2].dims.d[3];
  if (h <= 0 || w <= 0 || h % 32 != 0 || w % 32 != 0 || h > 8192 || w > 8192) return false;
  for (int i = 0; i < 5; ++i)
    if (in[i].type != DataType::kHALF || in[i].format != format(i)) return false;
  return out[0].type == DataType::kHALF && out[0].format == format(5) &&
         dims(in[0].dims, 1, 52, h / 16, w / 16) && dims(in[1].dims, 1, 52, h / 16, w / 16) &&
         dims(in[2].dims, 1, 7, h, w) && dims(in[3].dims, 1, h, w, 4) && dims(in[4].dims, 1, h, w, 4) &&
         dims(out[0].dims, 1, 28, h / 4, w / 4);
}

class GluePlugin final : public IPluginV3,
                         public IPluginV3OneCore,
                         public IPluginV3OneBuild,
                         public IPluginV3OneRuntime {
 public:
  IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
    switch (type) {
      case PluginCapabilityType::kCORE:
        return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD:
        return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME:
        return static_cast<IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }
  IPluginV3* clone() noexcept override { return new (std::nothrow) GluePlugin; }
  AsciiChar const* getPluginName() const noexcept override { return kName; }
  AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
  AsciiChar const* getPluginNamespace() const noexcept override { return ""; }

  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t getOutputDataTypes(DataType* out, int32_t nbOut, const DataType* in,
                             int32_t nbIn) const noexcept override {
    if (nbIn != 5 || nbOut != 1) return -1;
    for (int i = 0; i < nbIn; ++i)
      if (in[i] != DataType::kHALF) return -1;
    out[0] = DataType::kHALF;
    return 0;
  }
  int32_t getOutputShapes(const DimsExprs* in, int32_t nbIn, const DimsExprs*, int32_t nbShapeIn,
                          DimsExprs* out, int32_t nbOut, IExprBuilder& b) noexcept override {
    if (nbIn != 5 || nbShapeIn != 0 || nbOut != 1 || in[2].nbDims != 4) return -1;
    out[0].nbDims = 4;
    out[0].d[0] = b.constant(1);
    out[0].d[1] = b.constant(28);
    out[0].d[2] = b.operation(DimensionOperation::kFLOOR_DIV, *in[2].d[2], *b.constant(4));
    out[0].d[3] = b.operation(DimensionOperation::kFLOOR_DIV, *in[2].d[3], *b.constant(4));
    return 0;
  }
  bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* inOut, int32_t nbIn,
                                 int32_t nbOut) noexcept override {
    return nbIn == 5 && nbOut == 1 && pos >= 0 && pos < 6 && inOut[pos].desc.type == DataType::kHALF &&
           inOut[pos].desc.format == format(pos);
  }
  int32_t configurePlugin(const DynamicPluginTensorDesc* in, int32_t nbIn, const DynamicPluginTensorDesc* out,
                          int32_t nbOut) noexcept override {
    if (nbIn != 5 || nbOut != 1) return -1;
    const PluginTensorDesc inputs[]{in[0].desc, in[1].desc, in[2].desc, in[3].desc, in[4].desc};
    return validate(inputs, &out[0].desc) ? 0 : -1;
  }
  int32_t onShapeChange(const PluginTensorDesc* in, int32_t nbIn, const PluginTensorDesc* out,
                        int32_t nbOut) noexcept override {
    return nbIn == 5 && nbOut == 1 && validate(in, out) ? 0 : -1;
  }
  int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* inputs,
                  void* const* outputs, void*, cudaStream_t stream) noexcept override {
    if (!validate(in, out)) return -1;
    const int h = static_cast<int>(in[2].dims.d[2]), w = static_cast<int>(in[2].dims.d[3]);
    FusedGlueParams p{.height = h,
                      .width = w,
                      .reduce = 4,
                      .out_height = h / 4,
                      .out_width = w / 4,
                      .flows = 2,
                      .input = inputs[2],
                      .encode = inputs[3],
                      .encode_b = inputs[4],
                      .x = outputs[0],
                      .x_pitch = 32,
                      .encode_hwc4 = true};
    p.source[0] = {.y = inputs[0], .height = h / 16, .width = w / 16, .scale = 8, .pitch = 56};
    p.source[1] = {.y = inputs[1], .height = h / 16, .width = w / 16, .scale = 8, .pitch = 56};
    return launch_fused_glue(p, stream) == cudaSuccess ? 0 : -1;
  }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
  const PluginFieldCollection* getFieldsToSerialize() noexcept override { return &kFields; }
};

class GlueCreator final : public IPluginCreatorV3One {
 public:
  IPluginV3* createPlugin(AsciiChar const*, const PluginFieldCollection* fields,
                          TensorRTPhase) noexcept override {
    if (fields && fields->nbFields != 0) return nullptr;
    return new (std::nothrow) GluePlugin;
  }
  const PluginFieldCollection* getFieldNames() noexcept override { return &kFields; }
  AsciiChar const* getPluginName() const noexcept override { return kName; }
  AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
  AsciiChar const* getPluginNamespace() const noexcept override { return ""; }
};

REGISTER_TENSORRT_PLUGIN(GlueCreator);
}  // namespace
