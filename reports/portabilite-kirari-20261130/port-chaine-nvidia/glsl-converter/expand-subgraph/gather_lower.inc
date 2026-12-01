    case ir::OpKind::Gather: {
      auto segments = private_gather::plan(graph_, n);
      if (!segments) return std::unexpected(segments.error());
      const auto input = n.inputs.at(0);
      const auto output = n.outputs.at(0);
      if (output < aliases_.size() && aliases_[output].parent == input) return {};
      const bool half = graph_.tensors[input].type == ir::DataType::F16;
      if (half && !target_.f16_storage)
        return refuse_node(RefusalCode::FeatureUnavailable, n, "Gather sans stockage 16 bits");
      for (const auto& segment : *segments) {
        // Même indexation linéaire et même stockage brut que le shader Expand.
        const std::uint32_t groups = (segment.count + 127) / 128;
        const std::uint32_t width = std::min(groups, 65535U);
        emit(index, half ? "net_gather_f16" : "net_gather", {segment.source, segment.destination},
             {{.kind = BindingKind::Tensor, .index = input}, {.kind = BindingKind::Tensor, .index = output}},
             {segment.count, 1, 1, 1, 1, segment.count, 0, 0, 0, 0, 1},
             {width, (groups + width - 1) / width, 1});
      }
      return {};
    }
