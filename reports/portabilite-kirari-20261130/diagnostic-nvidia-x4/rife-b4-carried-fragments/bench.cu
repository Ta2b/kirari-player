// Réutilise les tampons, la fixture authentifiée et les témoins A/B sans les modifier.
#define main previous_ab_main
#include "../rife-b4-shared-phases/bench.cu"
#undef main

namespace kirari::gpu::cuda::rife_native {
cudaError_t probe_finish_four_c(const Params&, const FusedFinishParams&, cudaStream_t);
}

namespace {

void run_c(const Job& job) {
  cuda(rn::probe_finish_four_c(job.p, job.f, nullptr));
}

void verify_c(Job& job, std::span<const std::uint16_t> flow, std::span<const std::uint16_t> mask) {
  cuda(cudaMemset(job.flow.get(), 0x7f, flow.size_bytes()));
  cuda(cudaMemset(job.mask.get(), 0x7f, mask.size_bytes()));
  run_c(job);
  std::vector<std::uint16_t> actual_flow(flow.size()), actual_mask(mask.size());
  job.flow.download(actual_flow);
  job.mask.download(actual_mask);
  require(std::ranges::equal(actual_flow, flow) && std::ranges::equal(actual_mask, mask),
          "Parité de la variante C refusée");
}

float measure_c(const Job& job, int iterations) {
  Event before, after;
  cuda(cudaEventRecord(before.event));
  for (int i = 0; i < iterations; ++i) run_c(job);
  cuda(cudaEventRecord(after.event));
  cuda(cudaEventSynchronize(after.event));
  float elapsed = 0.0F;
  cuda(cudaEventElapsedTime(&elapsed, before.event, after.event));
  return elapsed * 1000.0F / static_cast<float>(iterations);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 2 && argc <= 4, "usage : bench FIXTURE_CUDA [AC|BC [itérations]]");
    const std::string_view pair = argc >= 3 ? argv[2] : "";
    require(argc == 2 || pair == "AC" || pair == "BC", "Comparer AC ou BC");
    int iterations = 64;
    if (argc == 4) {
      const std::string_view text = argv[3];
      const auto parsed = std::from_chars(text.data(), text.data() + text.size(), iterations);
      require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
                  iterations > 0 && iterations <= 512,
              "Itérations hors bornes");
    }
    cudaDeviceProp property{};
    cuda(cudaGetDeviceProperties(&property, 0));
    require(property.major == 8 && property.minor == 9, "La sonde exige SM89");
    const fs::path base = argv[1];
    const auto flow = load<std::uint16_t>(base / "expected-flow.f16", 4U * kPlane);
    const auto mask = load<std::uint16_t>(base / "expected-mask.f16", kPlane);
    Job job(base);
    job.verify(false, flow, mask);
    job.verify(true, flow, mask);
    verify_c(job, flow, mask);
    std::cout << "SM89, A/B/C, mots_capture_exacts=" << 5U * kPlane << '\n';
    if (pair.empty()) return 0;

    const bool reference_b = pair.front() == 'B';
    for (int i = 0; i < 8; ++i) {
      job.run(reference_b);
      run_c(job);
    }
    cuda(cudaDeviceSynchronize());
    for (int round = 0; round < 4; ++round) {
      const std::array schedule{pair.front(), 'C', 'C', pair.front()};
      for (char arm : schedule) {
        const auto mean = arm == 'C' ? measure_c(job, iterations) : job.measure(reference_b, iterations);
        std::cout << "round=" << round << " arm=" << arm << " mean_us=" << mean << '\n';
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
