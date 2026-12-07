// Opérations de TemporalFix hors des familles habituelles : Equal et Where (sur les formes, pliés une fois la
// taille fixée), Expand (diffusion vers une forme), ConstantOfShape et CumSum (somme courante sur un axe).
// Les booléens d'ONNX vivent en I64, 0 ou 1 : Equal en rend, Where lit toute valeur non nulle comme vraie.
#include <cstdint>
#include <format>
#include <limits>
#include <utility>

#include "lower/graph.h"
#include "lower/op_impl.h"
#include "lower/op_util.h"

namespace kirari::lower::detail {
namespace {

// La forme que vise Expand : un vecteur d'entiers connu avant l'exécution.
std::expected<Dims, Refusal> target_dims(const Node& node, std::span<const Operand> in) {
  auto shape = const_ints(node, in, 1, "la forme");
  if (!shape) return std::unexpected(shape.error());
  if (in[1].dims->size() != 1) return graph_error(node, "la forme est un vecteur");
  for (const std::int64_t dim : *shape)
    if (dim < 0) return shape_error(node, std::format("dimension {} négative", dim));
  return Dims(shape->begin(), shape->end());
}

// Recopie x dans la sortie de forme out, diffusé.
Value broadcast_into(const Value& x, const OutputInfo& out) {
  Value result = make_output(out);
  const std::vector<std::size_t> strides = broadcast_strides(x.dims, out.dims);
  for_each_index(out.dims, [&](std::span<const std::int64_t> index, std::size_t pos) {
    std::size_t at = 0;
    for (std::size_t k = 0; k < index.size(); ++k) at += static_cast<std::size_t>(index[k]) * strides[k];
    if (x.type == DataType::I64) {
      result.i[pos] = x.i[at];
    } else {
      result.f[pos] = x.f[at];
    }
  });
  return result;
}

// Position d'un élément dans un opérande diffusé, à partir de son index dans la sortie.
std::size_t source_of(std::span<const std::int64_t> index, const std::vector<std::size_t>& strides) {
  std::size_t at = 0;
  for (std::size_t k = 0; k < index.size(); ++k) at += static_cast<std::size_t>(index[k]) * strides[k];
  return at;
}

// Equal, Greater, Less, GreaterOrEqual, et And des booléens (non nuls) ; les entiers des formes restent
// exacts en double jusqu'à 2^53.
bool compare(OpKind op, double x, double y) {
  switch (op) {
    case OpKind::Greater:
      return x > y;
    case OpKind::Less:
      return x < y;
    case OpKind::GreaterOrEqual:
      return x >= y;
    case OpKind::And:
      return x != 0.0 && y != 0.0;
    default:  // Equal
      return x == y;
  }
}

}  // namespace

// --- Comparaisons, Not et Where ---

Inferred infer_equal(const Node& node, std::span<const Operand> in) {
  if (in[0].type != in[1].type) {
    return graph_error(node, std::format("types {} et {} différents", name(in[0].type), name(in[1].type)));
  }
  auto dims = broadcast_dims(node, *in[0].dims, *in[1].dims);
  if (!dims) return std::unexpected(dims.error());
  return std::vector<OutputInfo>{{.type = DataType::I64, .dims = std::move(*dims)}};
}

Evaluated eval_equal(const Node& node, std::span<const Value* const> in, std::span<const OutputInfo> outs) {
  const Value& a = *in[0];
  const Value& b = *in[1];
  Value out = make_output(outs[0]);
  const std::vector<std::size_t> sa = broadcast_strides(a.dims, out.dims);
  const std::vector<std::size_t> sb = broadcast_strides(b.dims, out.dims);
  for_each_index(out.dims, [&](std::span<const std::int64_t> index, std::size_t pos) {
    const std::size_t ia = source_of(index, sa);
    const std::size_t ib = source_of(index, sb);
    const double x = a.type == DataType::I64 ? static_cast<double>(a.i[ia]) : a.f[ia];
    const double y = b.type == DataType::I64 ? static_cast<double>(b.i[ib]) : b.f[ib];
    out.i[pos] = compare(node.op, x, y) ? 1 : 0;
  });
  return std::vector<Value>{std::move(out)};
}

Inferred infer_not(const Node& node, std::span<const Operand> in) {
  if (in[0].type != DataType::I64) return graph_error(node, "Not lit un booléen (I64)");
  return std::vector<OutputInfo>{{.type = DataType::I64, .dims = *in[0].dims}};
}

Evaluated eval_not(const Node& /*node*/, std::span<const Value* const> in, std::span<const OutputInfo> outs) {
  Value out = make_output(outs[0]);
  for (std::size_t k = 0; k < in[0]->i.size(); ++k) out.i[k] = in[0]->i[k] == 0 ? 1 : 0;
  return std::vector<Value>{std::move(out)};
}

Inferred infer_where(const Node& node, std::span<const Operand> in) {
  if (in[0].type != DataType::I64) return graph_error(node, "la condition est booléenne (I64)");
  if (in[1].type != in[2].type) {
    return graph_error(node, std::format("types {} et {} différents", name(in[1].type), name(in[2].type)));
  }
  auto pair = broadcast_dims(node, *in[1].dims, *in[2].dims);
  if (!pair) return std::unexpected(pair.error());
  auto dims = broadcast_dims(node, *in[0].dims, *pair);
  if (!dims) return std::unexpected(dims.error());
  return std::vector<OutputInfo>{{.type = in[1].type, .dims = std::move(*dims)}};
}

Evaluated eval_where(const Node& /*node*/, std::span<const Value* const> in,
                     std::span<const OutputInfo> outs) {
  const Value& c = *in[0];
  const Value& x = *in[1];
  const Value& y = *in[2];
  Value out = make_output(outs[0]);
  const std::vector<std::size_t> sc = broadcast_strides(c.dims, out.dims);
  const std::vector<std::size_t> sx = broadcast_strides(x.dims, out.dims);
  const std::vector<std::size_t> sy = broadcast_strides(y.dims, out.dims);
  for_each_index(out.dims, [&](std::span<const std::int64_t> index, std::size_t pos) {
    const bool take_x = c.i[source_of(index, sc)] != 0;
    const Value& from = take_x ? x : y;
    const std::size_t at = source_of(index, take_x ? sx : sy);
    if (out.type == DataType::I64) {
      out.i[pos] = from.i[at];
    } else {
      out.f[pos] = from.f[at];
    }
  });
  return std::vector<Value>{std::move(out)};
}

// --- Expand et ConstantOfShape ---

Inferred infer_expand(const Node& node, std::span<const Operand> in) {
  auto target = target_dims(node, in);
  if (!target) return std::unexpected(target.error());
  // ONNX : diffusion bidirectionnelle, une dimension 1 de la forme garde celle de l'entrée.
  auto dims = broadcast_dims(node, *in[0].dims, *target);
  if (!dims) return std::unexpected(dims.error());
  return std::vector<OutputInfo>{{.type = in[0].type, .dims = std::move(*dims)}};
}

Evaluated eval_expand(const Node& /*node*/, std::span<const Value* const> in,
                      std::span<const OutputInfo> outs) {
  return std::vector<Value>{broadcast_into(*in[0], outs[0])};
}

Inferred infer_constant_of_shape(const Node& node, std::span<const Operand> in) {
  auto attrs = attrs_of<FillAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  auto shape = const_ints(node, in, 0, "la forme");
  if (!shape) return std::unexpected(shape.error());
  if (in[0].dims->size() != 1) return graph_error(node, "la forme est un vecteur");
  for (const std::int64_t dim : *shape)
    if (dim < 0) return shape_error(node, std::format("dimension {} négative", dim));
  return std::vector<OutputInfo>{{.type = (*attrs)->type, .dims = Dims(shape->begin(), shape->end())}};
}

Evaluated eval_constant_of_shape(const Node& node, std::span<const Value* const> /*in*/,
                                 std::span<const OutputInfo> outs) {
  auto attrs = attrs_of<FillAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  Value out = make_output(outs[0]);
  for (float& value : out.f) value = (*attrs)->f;
  for (std::int64_t& value : out.i) value = (*attrs)->i;
  return std::vector<Value>{std::move(out)};
}

// --- Tile ---

Inferred infer_tile(const Node& node, std::span<const Operand> in) {
  auto repeats = const_ints(node, in, 1, "les répétitions");
  if (!repeats) return std::unexpected(repeats.error());
  const Dims& dims = *in[0].dims;
  if (repeats->size() != dims.size()) return graph_error(node, "une répétition par axe");
  Dims out = dims;
  for (std::size_t a = 0; a < dims.size(); ++a) {
    if ((*repeats)[a] < 0) return shape_error(node, std::format("répétition {} négative", (*repeats)[a]));
    if (dims[a] > 0 && (*repeats)[a] > std::numeric_limits<std::int64_t>::max() / dims[a])
      return shape_error(node, std::format("axe {} : {} × {} déborde", a, dims[a], (*repeats)[a]));
    out[a] = dims[a] * (*repeats)[a];
  }
  return std::vector<OutputInfo>{{.type = in[0].type, .dims = std::move(out)}};
}

Evaluated eval_tile(const Node& /*node*/, std::span<const Value* const> in,
                    std::span<const OutputInfo> outs) {
  const Value& x = *in[0];
  Value out = make_output(outs[0]);
  const std::vector<std::size_t> from = row_strides(x.dims);
  const std::vector<std::size_t> to = row_strides(out.dims);
  const std::size_t count = element_count(out.dims);
  // Chaque élément de la sortie lit l'entrée à ses coordonnées modulo la forme de l'entrée.
  for (std::size_t k = 0; k < count; ++k) {
    std::size_t source = 0;
    std::size_t rest = k;
    for (std::size_t a = 0; a < to.size(); ++a) {
      const std::size_t coord = rest / to[a];
      rest %= to[a];
      source += (coord % static_cast<std::size_t>(x.dims[a])) * from[a];
    }
    if (out.type == DataType::I64) {
      out.i[k] = x.i[source];
    } else {
      out.f[k] = x.f[source];
    }
  }
  return std::vector<Value>{std::move(out)};
}

// --- CumSum ---

Inferred infer_cum_sum(const Node& node, std::span<const Operand> in) {
  if (auto ok = expect_float(node, in[0], "l'entrée"); !ok) return std::unexpected(ok.error());
  auto axis = const_ints(node, in, 1, "l'axe");
  if (!axis) return std::unexpected(axis.error());
  if (axis->size() != 1) return graph_error(node, "l'axe est un scalaire");
  if (auto a = normalize_axis(node, (*axis)[0], in[0].dims->size()); !a) return std::unexpected(a.error());
  if (auto attrs = attrs_of<CumSumAttrs>(node); !attrs) return std::unexpected(attrs.error());
  return std::vector<OutputInfo>{{.type = in[0].type, .dims = *in[0].dims}};
}

Evaluated eval_cum_sum(const Node& node, std::span<const Value* const> in, std::span<const OutputInfo> outs) {
  const Value& x = *in[0];
  auto attrs = attrs_of<CumSumAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  auto axis = normalize_axis(node, in[1]->i[0], x.dims.size());
  if (!axis) return std::unexpected(axis.error());
  const std::size_t stride = row_strides(x.dims)[*axis];
  const auto length = static_cast<std::size_t>(x.dims[*axis]);
  const std::size_t outer = length == 0 ? 0 : element_count(x.dims) / (length * stride);
  Value out = make_output(outs[0]);
  // Chaque ligne de l'axe : une somme en FP32, dans le sens demandé, l'élément courant compris ou non.
  for (std::size_t o = 0; o < outer; ++o) {
    for (std::size_t inner = 0; inner < stride; ++inner) {
      float sum = 0.0F;
      for (std::size_t step = 0; step < length; ++step) {
        const std::size_t k = (*attrs)->reverse ? length - 1 - step : step;
        const std::size_t at = (o * length * stride) + (k * stride) + inner;
        if ((*attrs)->exclusive) {
          out.f[at] = sum;
          sum += x.f[at];
        } else {
          sum += x.f[at];
          out.f[at] = sum;
        }
      }
    }
  }
  return std::vector<Value>{std::move(out)};
}

}  // namespace kirari::lower::detail
