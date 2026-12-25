// GMFlow's CNN backbone read for the native kernels of the CUDA backend (docs/engines.md): the weights taken
// by their names in the ONNX pair that tools/gmfss/export_gmfss.py exports (initializers
// "gmfss.flownet.backbone.*"), the attributes of its Convs and InstanceNormalizations (nodes
// "/flownet/backbone/…") and the image's normalization (/flownet/Sub, /flownet/Div). The structure (blocks,
// shortcuts, trident) is that of the exported graph, held here as a table: another graph gives itself away by
// a name, a shape or an attribute that is missing or differs.
#pragma once

#include <expected>

#include "core/types.h"
#include "onnx/gmflow_backbone.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmflow_upsampler.h"

namespace kirari::onnx {

// GMFlow reads the pair's halved images as they are (half0, half1): the whole flow. A pair at half flow,
// which halves them again, is refused (ModelMismatch).
std::expected<void, Refusal> gmflow_full_flow(const OnnxView& pair);

// The backbone and its plan: the stride-2 7 × 7, the six residual blocks (64, 96, 128 channels), the 1 × 1
// and the trident with shared weights (stride 1 toward the quarter, stride 2 toward the eighth). The pair can
// be in FP16 or in FP32. Refused: ModelMismatch (a name, a shape or an attribute the kernels do not do, with
// its name).
std::expected<GmflowBackbone, Refusal> gmflow_backbone(const OnnxView& pair,
                                                       GmflowStemInput input = GmflowStemInput::kFolded);

// The pair's 3 × 3 (xy flow then 128 features, Relu) and 1 × 1 (9 masks of 4 × 4).
std::expected<GmflowUpsampler, Refusal> gmflow_upsampler(const OnnxView& pair);

// Does the plan hold for the kernels? Each operation reads tensors already written and statistics already
// made on that tensor, writes a new tensor of the size its stride requires, and only asks for what the
// kernels do: the 7 × 7 on the image alone, input channels by 32, output by 16 (128 at most), normalization
// at read time for stride-1 3 × 3s only. ModelMismatch refusal.
std::expected<void, Refusal> gmflow_backbone_check(const GmflowBackbone& backbone);

}  // namespace kirari::onnx
