bool same_without_leading_unit(const ir::Tensor& five, const ir::Tensor& four) {
  return five.known && four.known && five.layout == ir::Layout::Nchw && four.layout == ir::Layout::Nchw &&
         five.type == four.type && five.dims.size() == 5 && five.dims.front() == 1 &&
         std::ranges::equal(std::span(five.dims).subspan(1), four.dims);
}

void project_concat(ir::Graph& graph) {
  struct Projection {
    std::size_t concat;
    std::size_t reshape;
    std::vector<ir::TensorId> inputs;
    ir::TensorId output;
    std::int64_t axis;
  };
  ir::GraphIndex index(graph);
  std::vector<Projection> projections;
  for (std::size_t id = 0; id < graph.nodes.size(); ++id) {
    const auto& node = graph.nodes[id];
    if (node.op != ir::OpKind::Concat || node.outputs.size() != 1) continue;
    const auto* attrs = std::get_if<ir::AxisAttrs>(&node.attrs);
    if (!attrs) continue;
    const auto axis = attrs->axis < 0 ? attrs->axis + 5 : attrs->axis;
    if (axis < 1 || axis > 4) continue;
    const auto out = node.outputs.front();
    const auto user = index.sole_reader(out);
    if (!user) continue;
    const ir::Node& reshape = graph.nodes[*user];
    if (reshape.op != ir::OpKind::Reshape || reshape.outputs.size() != 1 || reshape.inputs.empty() ||
        reshape.inputs.front() != out)
      continue;
    const auto replacement = reshape.outputs.front();
    if (!same_without_leading_unit(graph.tensors[out], graph.tensors[replacement])) continue;

    std::vector<ir::TensorId> inputs;
    for (const auto input : node.inputs) {
      const auto producer = index.producer(input);
      if (producer == ir::kNoNode) break;
      const ir::Node& before = graph.nodes[producer];
      if (before.op != ir::OpKind::Reshape || before.inputs.empty()) break;
      const auto source = before.inputs.front();
      if (!same_without_leading_unit(graph.tensors[input], graph.tensors[source])) break;
      inputs.push_back(source);
    }
    if (inputs.size() != node.inputs.size()) continue;

    projections.push_back({id, *user, std::move(inputs), replacement, axis - 1});
  }
  std::vector<std::size_t> removed;
  for (auto& projection : projections) {
    // Le même stockage voyage entre les mêmes producteurs et le résultat public du Reshape.
    auto& node = graph.nodes[projection.concat];
    node.inputs = std::move(projection.inputs);
    node.outputs.front() = projection.output;
    std::get<ir::AxisAttrs>(node.attrs).axis = projection.axis;
    removed.push_back(projection.reshape);
  }
  std::ranges::sort(removed, std::greater{});
  for (const auto id : removed) graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(id));
  if (!removed.empty()) (void)ir::eliminate_dead_code(graph);
  check(ir::validate(graph));
}
