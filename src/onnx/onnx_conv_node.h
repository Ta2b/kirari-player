// Les formes d'opérateurs ONNX que relisent les lecteurs natifs (GMFlow, GMFSS) avant de prendre des poids :
// la convolution carrée et ses attributs (ONNX Conv et ConvTranspose, opset 11 et suivants), la somme d'un
// résiduel, et le PReLU à une pente tel que l'exporte torch.onnx, décomposé en
// Sub(Relu(x), Mul(pente, Relu(Neg(x)))).
#pragma once

#include <optional>
#include <string_view>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_onnx_view.h"

namespace kirari::onnx {

// La convolution node (Conv, ou ConvTranspose) est-elle carrée kernel × kernel, de pas stride et de bord pad
// sur les quatre côtés, sans groupes, dilatation, auto_pad ni (transposée) output_padding ou output_shape ?
// Rien : oui ; sinon l'attribut en cause.
const char* onnx_conv_problem(const lower::onnx::Node& node, int kernel, int stride, int pad);

// Les nœuds op qui lisent le poids weight : chacun prend (x, weight, bias) et écrit un tenseur. Vide si un
// lecteur du poids est autre chose.
std::vector<const lower::onnx::Node*> onnx_convs_of(const OnnxView& view, std::string_view weight,
                                                    std::string_view bias, std::string_view op);

// La somme (Add) qui lit la sortie out d'une convolution et le résiduel skip, dans un ordre ou l'autre, seule
// lectrice de out ; sinon nulle.
const lower::onnx::Node* onnx_sum_of(const OnnxView& view, std::string_view out, std::string_view skip);

// Le PReLU qui écrit tensor : sa pente et le tenseur qu'il lit ; rien si tensor vient d'autre chose.
struct OnnxPrelu {
  float slope = 0.0F;
  std::string_view input;
};
std::optional<OnnxPrelu> onnx_prelu(const OnnxView& view, std::string_view tensor);

}  // namespace kirari::onnx
