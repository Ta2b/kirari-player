    case ir::OpKind::Expand: {
      // Expand lit deux vues contiguës, sans imposer Desc4 aux opérateurs voisins.
      const auto input = n.inputs.at(0);
      const auto output = n.outputs.at(0);
      const auto& x = graph_.tensors.at(input);
      const auto& y = graph_.tensors.at(output);
      const auto floating = x.type == ir::DataType::F16 || x.type == ir::DataType::F32;
      if (!floating || x.type != y.type || !x.known || !y.known || x.layout != ir::Layout::Nchw ||
          y.layout != ir::Layout::Nchw || x.dims.size() > y.dims.size() || y.dims.size() > 5)
        return refuse_node(RefusalCode::ShapeInvalid, n, "Expand contigu de rang 5 au plus");
      const bool half = x.type == ir::DataType::F16;
      if (half && !target_.f16_storage)
        return refuse_node(RefusalCode::FeatureUnavailable, n, "Expand sans stockage 16 bits");
      const auto count = ir::element_count(y.dims);
      if (count == 0) return {};
      if (count >= (std::size_t{1} << 31))
        return refuse_node(RefusalCode::ShapeInvalid, n, "tenseur Expand trop grand");
      constexpr std::size_t rank = 5;
      std::vector<std::uint32_t> push(1 + 2 * rank, 0);
      push[0] = static_cast<std::uint32_t>(count);
      std::fill_n(push.begin() + 1, rank, 1);
      for (std::size_t i = 0; i < y.dims.size(); ++i)
        push[1 + rank - y.dims.size() + i] = static_cast<std::uint32_t>(y.dims[i]);
      std::uint32_t stride = 1;
      for (std::size_t remaining = x.dims.size(); remaining != 0; --remaining) {
        const auto axis = remaining - 1;
        const auto padded = rank - x.dims.size() + axis;
        const auto extent = static_cast<std::uint32_t>(x.dims[axis]);
        if (extent != 1 && extent != push[1 + padded])
          return refuse_node(RefusalCode::ShapeInvalid, n, "diffusion Expand incompatible");
        push[1 + rank + padded] = extent == 1 ? 0 : stride;
        stride *= extent;
      }
      Binding source{.kind = BindingKind::Tensor, .index = input};
      if (x.kind == ir::TensorKind::Constant) {
        auto found = constants_.find(input);
        if (found == constants_.end()) found = constants_.emplace(input, add_blob(constant_blob(x))).first;
        source = {.kind = BindingKind::Blob, .index = found->second};
      }
      const std::uint32_t groups = (push[0] + 127) / 128;
      const std::uint32_t width = std::min(groups, 65535U);
      emit(index, half ? "net_expand_f16" : "net_expand", {},
           {source, {.kind = BindingKind::Tensor, .index = output}}, std::move(push),
           {width, (groups + width - 1) / width, 1});
      return {};
    }
