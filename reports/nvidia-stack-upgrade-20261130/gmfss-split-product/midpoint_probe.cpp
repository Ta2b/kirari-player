// Diagnostic du rendu A,C -> B. Aucun constructeur, aucune recherche M3.
// Les utilitaires de capture historiques sont réutilisés à l'identique et attestés par le lanceur.
#define main previous_fusion_seed_main
#include "gmfss_fusion_seed.cpp"
#undef main

namespace {
constexpr std::array<std::string_view, 9> kFusionNames{
    "half0", "half1", "time", "warped0_1", "warped0_2", "warped0_3", "warped1_1", "warped1_2", "warped1_3"};

Shape fusion_shape(std::size_t i) {
  if (i == 2) return {.dims = {1, 1, 1, 1}};
  if (i < 2) return {.dims = {1, 3, kFusionH, kFusionW}};
  const auto level = (i - 3) % 3;
  return {.dims = {1, kChannels[level] + (level == 0 ? 3 : 0), kFusionH >> level, kFusionW >> level}};
}

void copy_input(const fs::path& path, const Tensor& tensor) {
  std::vector<std::uint16_t> raw(elements(tensor));
  need(fs::file_size(path) == raw.size() * sizeof(raw[0]), "taille entrée fusion");
  std::ifstream f(path, std::ios::binary);
  f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(raw[0])));
  need(bool(f) && finite(raw), "entrée fusion illisible/non finie");
  cuda_ok(cudaMemcpy(address(tensor), raw.data(), raw.size() * sizeof(raw[0]), cudaMemcpyHostToDevice),
          "copie entrée");
}

void capture(Backend& backend, Engine& engine, const fs::path& a, const fs::path& c, float t,
             const fs::path& dir) {
  need(fs::create_directory(dir), "sortie paire déjà présente");
  auto& ops = *backend.kernels();
  std::array<std::unique_ptr<TensorBuffer>, 2> ends;
  for (std::size_t i = 0; i < 2; ++i) {
    ends[i] =
        take(backend.alloc_tensor(TensorType::F16, Shape{.dims = {1, 3, kSourceH, kSourceW}}), "source");
    copy_input(i == 0 ? a : c, ends[i]->tensor());
  }
  cuda_ok(cudaDeviceSynchronize(), "sources disponibles");
  auto frames =
      take(backend.alloc_tensor(TensorType::F16, Shape{.dims = {1, 6, 2 * kFusionH, 2 * kFusionW}}), "paire");
  const auto order = name_order(engine);
  const auto buffers = allocate_outputs(backend, order);
  auto outputs = views(buffers);
  poison(outputs);
  submit(backend, ops, engine, ends[0]->tensor(), ends[1]->tensor(), frames->tensor(), outputs, false);
  // Conserver les sorties de la paire avant splat: permet d'attribuer la différence au flot/métrique.
  const auto pair = dir / "pair";
  need(fs::create_directory(pair), "répertoire paire");
  for (std::size_t i = 0; i < kOutputs; ++i) write_f16(pair, kNames[i], outputs[order[i]]);
  std::array<std::unique_ptr<TensorBuffer>, 6> warped;
  auto time = take(backend.alloc_tensor(TensorType::F16, fusion_shape(2)), "instant");
  std::vector<KernelOps::SplatJob> jobs;
  for (std::size_t side = 0; side < 2; ++side) {
    const float s = side == 0 ? t : 1.F - t;
    for (std::size_t level = 0; level < 3; ++level) {
      const auto i = side * 3 + level;
      warped[i] = take(backend.alloc_tensor(TensorType::F16, fusion_shape(3 + i)), "warped");
      const Tensor dst = warped[i]->tensor(), motion = outputs[order[kFirstMotion + i]];
      if (level == 0)
        jobs.push_back(
            {.source = outputs[order[side]], .motion = motion, .s = s, .out = channel_slice(dst, 0, 3)});
      jobs.push_back({.source = outputs[order[kFirstFeature + i]],
                      .motion = motion,
                      .s = s,
                      .out = level == 0 ? channel_slice(dst, 3, kChannels[level]) : dst});
      cuda_ok(cudaMemset(address(dst), 0xff, elements(dst) * sizeof(std::uint16_t)), "sentinelle splat");
    }
  }
  cuda_ok(cudaMemset(address(time->tensor()), 0xff, sizeof(std::uint16_t)), "sentinelle instant");
  cuda_ok(cudaDeviceSynchronize(), "sentinelles");
  need(jobs.size() == 8, "contrat huit splats");
  ok(ops.soft_splat_fill(jobs, time->tensor(), t), "splats lecteur");
  backend.drain();
  cuda_ok(cudaDeviceSynchronize(), "splats terminés");
  write_f16(dir, "half0", outputs[order[0]]);
  write_f16(dir, "half1", outputs[order[1]]);
  write_f16(dir, "time", time->tensor());
  for (std::size_t i = 0; i < warped.size(); ++i) write_f16(dir, kFusionNames[3 + i], warped[i]->tensor());
}

void fuse(Backend& backend, Engine& engine, const fs::path& dir, const fs::path& result) {
  need(fs::create_directory(result), "sortie fusion déjà présente");
  const auto names = engine.input_names();
  need(names.size() == kFusionNames.size() && engine.output_names().size() == 1, "noms fusion");
  std::array<std::unique_ptr<TensorBuffer>, 9> data;
  std::array<Tensor, 9> views;
  for (std::size_t i = 0; i < names.size(); ++i) {
    const auto found = std::ranges::find(kFusionNames, names[i]);
    need(found != kFusionNames.end(), "entrée fusion inconnue");
    data[i] = take(backend.alloc_tensor(TensorType::F16,
                                        fusion_shape(static_cast<std::size_t>(found - kFusionNames.begin()))),
                   "entrée fusion");
    views[i] = data[i]->tensor();
    copy_input(dir / (std::string(*found) + ".f16"), views[i]);
  }
  auto dst = take(backend.alloc_tensor(TensorType::F16, Shape{.dims = {1, 3, 2 * kFusionH, 2 * kFusionW}}),
                  "image fusion");
  std::array outputs{dst->tensor()};
  cuda_ok(cudaMemset(address(outputs.front()), 0xff, elements(outputs.front()) * sizeof(std::uint16_t)),
          "sentinelle image");
  cuda_ok(cudaDeviceSynchronize(), "entrées fusion disponibles");
  ok(backend.enqueue(engine, views, outputs), "fusion lecteur");
  backend.drain();
  cuda_ok(cudaDeviceSynchronize(), "fusion terminée");
  write_f16(result, "out", outputs.front());
}

int midpoint(int argc, char** argv) {
  need(argc >= 8,
       "usage : pair MODULE CACHE MANIFEST SHA A C t OUT ; fusion MODULE CACHE MANIFEST SHA INPUT OUT");
  const std::string_view mode = argv[1];
  const bool pair = mode == "pair";
  need((pair && argc == 10) || (mode == "fusion" && argc == 8), "arguments");
  const fs::path module = fs::absolute(argv[2]), cache = fs::absolute(argv[3]),
                 manifest = fs::absolute(argv[4]);
  Library library(module);
  ok(check_backend_abi(library.symbol<BackendAbiFn>("kirari_backend_abi")(),
                       library.symbol<BackendLayoutFn>("kirari_backend_layout")()),
     "frontière module");
  Receipt receipt;
  std::atomic<bool> combo = false;
  Refusal refusal{};
  const BackendInit init{.cache_dir = cache,
                         .log =
                             [&](BackendLogLevel, std::string_view m) {
                               receipt.line(m);
                               if (m.contains("GridNet CUDA combo14, sans fusion entière")) combo = true;
                             },
                         .trials = kTrialGmfssNative | kTrialGmfssFeatureReuse | kTrialTrtCacheOnly,
                         .refusal = &refusal};
  const auto create = library.symbol<BackendCreateFn>("kirari_backend_create");
  const auto destroy = library.symbol<BackendDestroyFn>("kirari_backend_destroy");
  std::unique_ptr<Backend, BackendDestroyFn> backend(create(kBackendAbi, &init), destroy);
  need(bool(backend) && backend->capabilities().gmfss && backend->kernels(), "backend GMFSS");
  backend->use_lane(pair ? Lane::Pair : Lane::Interpolate);
  const Shape shape =
      pair ? Shape{.dims = {1, 6, kFusionH * 2, kFusionW * 2}} : Shape{.dims = {1, 3, kFusionH, kFusionW}};
  Progress progress;
  auto artifact = take(
      backend->build(
          ModelSpec{.id = manifest.stem().string(), .onnx_path = manifest, .sha256 = argv[5], .tuned = false},
          ShapeSet{.min = shape, .opt = shape, .max = shape}, progress),
      "cache seul");
  auto engine = take(backend->load(artifact), "moteur");
  {
    std::scoped_lock lock(receipt.mutex);
    need(!receipt.bad && !receipt.builder && receipt.cache_only &&
             (pair ? (receipt.native_pair && receipt.flow_trt) : combo.load()),
         "route exacte non attestée");
  }
  if (pair) {
    const auto t = std::stof(argv[8]);
    need(t > 0.F && t < 1.F, "instant hors contrat");
    capture(*backend, *engine, argv[6], argv[7], t, argv[9]);
  } else
    fuse(*backend, *engine, argv[6], argv[7]);
  backend->drain();
  return 0;
}
}  // namespace

int main(int argc, char** argv) try { return midpoint(argc, argv); } catch (const std::exception& error) {
  std::cerr << "diagnostic interrompu : " << error.what() << '\n';
  return 2;
}
