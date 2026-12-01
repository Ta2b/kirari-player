void RifeFusedEngine::forget_destroyed() {
  retired_.collect();
  const DestroyedLog& log = context_.destroyed();
  if (log.mark() == destroyed_mark_) return;
  destroyed_buffers_.clear();
  const auto changes = log.since(destroyed_mark_, destroyed_buffers_);
  destroyed_mark_ = changes.mark;
  const auto gone = [&](const BufferView& view) {
    return !changes.complete || std::ranges::contains(destroyed_buffers_, handle_word(view.buffer));
  };
  if (encoded_from_ && gone(*encoded_from_)) {
    encoded_from_.reset();
    warm_ready_ = false;
  }
  std::erase_if(replays_, [&](Replay& replay) {
    if (!std::ranges::any_of(replay.io, gone)) return false;
    retired_.retire(std::move(replay.commands));
    return true;
  });
  std::erase_if(glues_, [&](const auto& glue) {
    if (!std::ranges::any_of(glue->io, gone)) return false;
    for (auto& step : glue->steps) retired_.retire(std::move(step));
    return true;
  });
}

std::expected<Recording*, Refusal> RifeFusedEngine::replay_for(const BufferView& input,
                                                              std::span<const BufferView> outputs,
                                                              ReplayEncode encode, int first_block) {
  const std::array<BufferView, 3> io{input, outputs[0], outputs.size() > 1 ? outputs[1] : BufferView{}};
  const auto same = [](const BufferView& a, const BufferView& b) {
    return a.buffer == b.buffer && a.offset == b.offset && a.size == b.size;
  };
  const auto cached = std::ranges::find_if(replays_, [&](const Replay& replay) {
    return replay.encode == encode && replay.first_block == first_block &&
           std::ranges::equal(replay.io, io, same);
  });
  if (cached != replays_.end()) {
    std::rotate(cached, cached + 1, replays_.end());
    return replays_.back().commands.get();
  }

  DescriptorLimits limits{.sets = 7, .buffers = 34, .images = 1};
  const auto add_piece = [&](std::size_t index) {
    const auto& dispatches = pieces_[index]->net().program().dispatches;
    limits.sets += static_cast<std::uint32_t>(dispatches.size());
    for (const auto& dispatch : dispatches) limits.buffers += static_cast<std::uint32_t>(dispatch.bindings.size());
  };
  if (encode == ReplayEncode::Both) add_piece(0);
  if (encode != ReplayEncode::None) add_piece(0);
  for (int block = first_block; block < plan_.blocks; ++block) add_piece(static_cast<std::size_t>(block) + 1);

  auto recorder = Recorder::begin(context_, memory_, limits);
  if (!recorder) return std::unexpected(recorder.error());
  const auto append_piece = [&](std::size_t index, BufferView in, BufferView out) {
    return pieces_[index]->net().append_to(*recorder, std::span(&in, 1), std::span(&out, 1));
  };
  if (encode != ReplayEncode::None) {
    const std::int64_t plane = std::int64_t{height_} * width_;
    const auto enc_planes = kFusedEncodePlanes / 2 * plane;
    const auto a = scratch(layout_.encode, enc_planes, 4);
    const auto b = scratch(layout_.encode + a.size, enc_planes, 4);
    if (auto ok = append_cast(*recorder, input); !ok) return std::unexpected(ok.error());
    if (encode == ReplayEncode::Both) {
      auto ok = append_piece(0, scratch(rgb32_offset_, 3 * plane, 4), a);
      if (!ok) return std::unexpected(ok.error());
    } else {
      if (auto ok = append_shift(*recorder); !ok) return std::unexpected(ok.error());
    }
    const auto image_b = scratch(rgb32_offset_ + static_cast<std::size_t>(3 * plane) * 4U, 3 * plane, 4);
    if (auto ok = append_piece(0, image_b, b); !ok) return std::unexpected(ok.error());
  }

  for (int block = first_block; block < plan_.blocks; ++block) {
    auto glue = block == 0 ? append_entry(*recorder, input) : append_glue(*recorder, input, block);
    if (!glue) return std::unexpected(glue.error());
    const auto i = static_cast<std::size_t>(block);
    const auto x = kernels::rife_fused_x(plan_, block, height_, width_);
    const auto y = kernels::rife_fused_y(plan_, block, height_, width_);
    auto ok = append_piece(i + 1, scratch(layout_.x[i], x.elements(), block_bytes(block)),
                          scratch(layout_.y[i], y.elements(), block_bytes(block)));
    if (!ok) return std::unexpected(ok.error());
  }
  if (auto ok = append_finish(*recorder, input, outputs); !ok) return std::unexpected(ok.error());
  auto ready = recorder->finish();
  if (!ready) return std::unexpected(ready.error());
  if (replays_.size() >= kMaxGlues) {
    retired_.retire(std::move(replays_.front().commands));
    replays_.erase(replays_.begin());
  }
  replays_.push_back({.io = io, .encode = encode, .first_block = first_block, .commands = std::move(*ready)});
  return replays_.back().commands.get();
}
