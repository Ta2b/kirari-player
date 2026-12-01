  for (std::size_t p = 0; p < kPrograms.size(); ++p) {
    const auto& net = pieces_[p]->net();
    const auto& graph = net.graph();
    const auto& dispatches = net.program().dispatches;
    const auto expected = kPrograms[p];
    if (!std::ranges::equal(dispatches, expected, [&](const auto& d, const auto& e) {
          return d.node == e.node && d.node < graph.nodes.size() && graph.nodes[d.node].name == e.name &&
                 d.shader == e.shader && d.groups == e.groups && d.subgroup == e.subgroup &&
                 d.bindings.size() == e.bindings;
        })) {
      return refuse(RefusalCode::InputMismatch, "Rejeu CUDA transcrit : programme Vulkan différent");
    }
  }

  DescriptorLimits limits{.sets = 0, .buffers = 0, .images = 1};
  for (const auto& op : order) {
    if (op.step == Step::Shift) continue;
    if (op.step == Step::Block || op.step == Step::EncodeA || op.step == Step::EncodeB) {
      const auto piece = op.step == Step::Block ? static_cast<std::size_t>(op.block) + 1 : 0;
      for (const auto& dispatch : pieces_[piece]->net().program().dispatches) {
        ++limits.sets;
        limits.buffers += static_cast<std::uint32_t>(dispatch.bindings.size());
      }
    } else {
      ++limits.sets;
    }
  }
  // Borne des liaisons manuelles de cast, entrée, colles et fin du rejeu B2.
  limits.buffers += 34;
  auto recorder = Recorder::begin(context_, memory_, limits);
  if (!recorder) return std::unexpected(recorder.error());
  const auto append_piece = [&](std::size_t index, BufferView in, BufferView out) {
    return pieces_[index]->net().append_to(*recorder, std::span(&in, 1), std::span(&out, 1));
  };
  const std::int64_t plane = std::int64_t{height_} * width_;
  const auto enc_planes = kFusedEncodePlanes / 2 * plane;
  const auto encode_a = scratch(layout_.encode, enc_planes, 4);
  const auto encode_b = scratch(layout_.encode + encode_a.size, enc_planes, 4);
  const auto append = [&](const Operation& op) -> Done {
    switch (op.step) {
      case Step::Cast: return append_cast(*recorder, input);
      case Step::Shift: return append_shift(*recorder);
      case Step::EncodeA: return append_piece(0, scratch(rgb32_offset_, 3 * plane, 4), encode_a);
      case Step::EncodeB:
        return append_piece(0, scratch(rgb32_offset_ + static_cast<std::size_t>(3 * plane) * 4U, 3 * plane, 4),
                            encode_b);
      case Step::Entry: return append_entry(*recorder, input);
      case Step::Interblock: return append_glue(*recorder, input, op.block);
      case Step::Block: {
        const auto i = static_cast<std::size_t>(op.block);
        const auto x = kernels::rife_fused_x(plan_, op.block, height_, width_);
        const auto y = kernels::rife_fused_y(plan_, op.block, height_, width_);
        return append_piece(i + 1, scratch(layout_.x[i], x.elements(), block_bytes(op.block)),
                            scratch(layout_.y[i], y.elements(), block_bytes(op.block)));
      }
      case Step::Finish: return append_finish(*recorder, input, outputs);
    }
    return refuse(RefusalCode::InputMismatch, "Rejeu CUDA transcrit : opération inconnue");
  };
  for (const auto& op : order) {
    if (auto ok = append(op); !ok) return std::unexpected(ok.error());
  }
