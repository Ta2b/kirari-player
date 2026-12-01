  // La troisième image seule produit le même pair12 utile, y compris au remplissage impair.
  constexpr int crop_h = h - 3;
  constexpr int crop_w = w - 3;
  auto a = rgb_tensor(*backend, crop_w, crop_h, TensorType::F16, 3);
  auto b = rgb_tensor(*backend, crop_w, crop_h, TensorType::F16, 3);
  auto c = rgb_tensor(*backend, crop_w, crop_h, TensorType::F16, 3);
  write_tensor(*backend, a->tensor(), planes_bytes(drawing(crop_h, crop_w, 0), TensorType::F16));
  write_tensor(*backend, b->tensor(), planes_bytes(drawing(crop_h, crop_w, 4), TensorType::F16));
  const auto third = planes_bytes(drawing(crop_h, crop_w, 8), TensorType::F16);
  write_tensor(*backend, c->tensor(), third);
  REQUIRE(backend->kernels()->rife_input(a->tensor(), b->tensor(), 0.75F, in01->tensor()));
  REQUIRE(backend->kernels()->rife_input(b->tensor(), c->tensor(), 0.75F, in12->tensor()));
  constexpr std::size_t plane_bytes = static_cast<std::size_t>(h * w * 2);
  const auto dense = read_tensor(*backend, in12->tensor(), 7 * plane_bytes);
  const auto expected = run(**fused, 3, 1);
  auto* writer = dynamic_cast<DrbaPair12Writer*>(fused->get());
  REQUIRE(writer != nullptr);
  CHECK(dynamic_cast<DrbaPair12Writer*>(whole->get()) == nullptr);
  auto poison = dense;
  std::ranges::fill(poison.begin(), poison.end(), std::byte{0x7e});
  write_tensor(*backend, in12->tensor(), poison);
  REQUIRE(writer->write_third_image(c->tensor(), in12->tensor()));
  const auto partial = read_tensor(*backend, in12->tensor(), 7 * plane_bytes);
  for (std::size_t i = 0; i < 7; ++i) {
    const auto& want = i >= 3 && i < 6 ? dense : poison;
    CHECK(std::ranges::equal(std::span(partial).subspan(i * plane_bytes, plane_bytes),
                             std::span(want).subspan(i * plane_bytes, plane_bytes)));
  }
  const auto same = [](const auto& got, const auto& want) {
    for (std::size_t i = 0; i < want.size(); ++i) CHECK(got[i].data == want[i].data);
  };
  same(run(**fused, 3, 1), expected);

  // Un refus doit consommer l'annonce et rendre l'encodage périmé.
  (*fused)->next_times_only();
  auto invalid = inputs;
  invalid[0].shape.dims[1] = 6;
  auto declined = rgb_tensor(*backend, w, h, TensorType::F16, 3);
  std::array declined_output{declined->tensor()};
  REQUIRE_FALSE(backend->enqueue(**fused, invalid, declined_output));
  REQUIRE(writer->write_third_image(a->tensor(), in12->tensor()));
  const auto after_refusal = run(**fused, 3, 1);
  const auto restarted = run(**fused, 3, 1);
  CHECK_FALSE(std::ranges::equal(restarted, expected, {}, &kernels::PlaneF::data, &kernels::PlaneF::data));
  same(after_refusal, restarted);

