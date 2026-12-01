namespace kirari::gpu::vk::net::private_gather {

struct Segment {
  std::uint32_t source;
  std::uint32_t destination;
  std::uint32_t count;
};

inline std::expected<std::vector<Segment>, Refusal> plan(const ir::Graph& graph, const ir::Node& node) {
  const auto fail = [&](std::string detail) {
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid, "Gather " + node.name + " : " + detail});
  };
  const auto& input = graph.tensors.at(node.inputs.at(0));
  const auto& index = graph.tensors.at(node.inputs.at(1));
  const auto& output = graph.tensors.at(node.outputs.at(0));
  const auto* attrs = std::get_if<ir::AxisAttrs>(&node.attrs);
  if (!attrs || !input.known || !output.known || !index.known || input.kind == ir::TensorKind::Constant ||
      input.layout != ir::Layout::Nchw || output.layout != ir::Layout::Nchw || input.type != output.type ||
      (input.type != ir::DataType::F16 && input.type != ir::DataType::F32) || input.dims.size() > 5 ||
      index.dims.size() > 1 || !ir::bounded_dims(input.dims) || !ir::bounded_dims(output.dims))
    return fail("tenseurs float contigus et indices scalaires ou vectoriels attendus");
  const auto rank = static_cast<std::int64_t>(input.dims.size());
  const auto axis = attrs->axis < 0 ? attrs->axis + rank : attrs->axis;
  if (axis < 0 || axis >= rank) return fail("axe hors tenseur");
  const auto axis_i = static_cast<std::size_t>(axis);
  auto shape = input.dims;
  const auto pos = shape.erase(shape.begin() + axis);
  shape.insert(pos, index.dims.begin(), index.dims.end());
  if (shape != output.dims) return fail("forme de sortie différente du Gather");
  if (std::ranges::any_of(std::span(input.dims).first(axis_i), [](auto size) { return size != 1; }))
    return fail("préfixe non contigu");
  const auto values = const_ints(graph, node, 1);
  if (!values) return fail("indices non constants");
  std::size_t inner = 1;
  for (const auto size : std::span(input.dims).subspan(axis_i + 1))
    inner *= static_cast<std::size_t>(size);
  const auto limit = std::size_t{1} << 31;
  if (inner == 0 || ir::element_count(input.dims) >= limit || ir::element_count(output.dims) >= limit ||
      values->size() != ir::element_count(index.dims) || values->size() * inner != ir::element_count(output.dims))
    return fail("nombre d’éléments hors contrat");
  const auto extent = input.dims[axis_i];
  const auto count = static_cast<std::uint32_t>(inner);
  std::vector<Segment> segments;
  std::uint32_t destination = 0;
  for (auto v : *values) {
    if (v < 0) v += extent;
    if (v < 0 || v >= extent) return fail("indice hors tenseur");
    const auto source = static_cast<std::uint32_t>(v) * count;
    if (!segments.empty() && segments.back().source + segments.back().count == source) {
      segments.back().count += count;
    } else {
      segments.push_back({source, destination, count});
    }
    destination += count;
  }
  return segments;
}

}  // namespace kirari::gpu::vk::net::private_gather
