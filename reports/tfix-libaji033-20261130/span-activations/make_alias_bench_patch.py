#!/usr/bin/env python3
"""Émet le patch du microbanc uniquement, sans écrire dans la copie source."""

import argparse
import difflib
import hashlib
from pathlib import Path
import sys


BASE = "src/gpu/cuda/backend/"
BEFORE = {
    "span_fp8_net.h": "c9127e6b84652bc2cebf822b5becf8188fbf60eaead834214b364db4d6687bf1",
    "span_fp8_net.cpp": "b146f2eb143adfb569b2bd437d508f6c8405056f146f4c094eaac73e59a84ee2",
    "span_fp8_run.cpp": "976f3046bcc9c3c558b23dde3b1943319332846e5844f77787bb39a2988cb9b2",
    "span_native16.cu": "b733311e83775176581c66ce73f27c434e38c34f6e5f8b47269645e81e259894",
    "CMakeLists.txt": "646bdad75cd1b26156baa0ac990c04c24482bc55b9bd1d809afe82a51955e32a",
}


def put(old, before, after):
    if old.count(before) != 1:
        raise ValueError(f"ancrage absent ou ambigu : {before!r}")
    return old.replace(before, after, 1)


def header(s):
    s = put(s, "#include <cstdint>", "#include <cstdio>\n#include <cstdint>")
    s = put(s, "// Le contenu d'un gpu/span_fp8/package.h", """// Uniquement pour le microbanc en copie de travail isolée.
enum class SpanBenchWork : std::uint8_t { Default, Separate, Alias, Compact };

// Le contenu d'un gpu/span_fp8/package.h""")
    return put(s, "  bool compact_workspace = false;", """  bool compact_workspace = false;
  SpanBenchWork bench_work = SpanBenchWork::Default;
  std::FILE* bench_gate_trace = nullptr;  // détenu par le microbanc jusqu'à la fin de launch()
""".rstrip())


def network(s):
    return put(s, "  const bool narrow48 =", """  if (weights.bench_work != SpanBenchWork::Default &&
      (!weights.fp16 || weights.sums != SpanNativeSums::F16 || weights.native_relu ||
       weights.width48 != SpanFp8Width::Native || weights.winograd == SpanWinograd::On ||
       ((weights.winograd == SpanWinograd::VerticalSecondDirect ||
         weights.winograd == SpanWinograd::VerticalDirectRelu) && weights.channels != 48) ||
       (weights.winograd == SpanWinograd::VerticalUnrolled && weights.channels != 64) ||
       weights.compact_workspace != (weights.bench_work == SpanBenchWork::Compact) ||
       (weights.compact_workspace && weights.winograd != SpanWinograd::Auto &&
        weights.winograd != SpanWinograd::Off))) {
    status = SpanFp8Status::Failed;
    error = "microbanc : dense FP16 sommes f16, direct ou Winograd vertical compatible seulement";
    return nullptr;
  }
  if (weights.bench_gate_trace != nullptr && weights.bench_work != SpanBenchWork::Separate &&
      weights.bench_work != SpanBenchWork::Alias) {
    status = SpanFp8Status::Failed;
    error = "trace des portes : seulement six ou cinq slots pleins";
    return nullptr;
  }
  const bool narrow48 =""")


def native(s):
    s = put(s, "    configure(weights);", """    configure(weights);
    bench_work_ = weights.bench_work;
    gate_trace_ = weights.bench_gate_trace;
    if (bench_work_ == SpanBenchWork::Compact && rolling_rows_ == 0) {
      status = SpanFp8Status::Failed;
      error = "microbanc : le repli demandé n'a pas activé l'anneau compact";
      return false;
    }""")
    s = put(s, "    return tensor_bytes(fh_) + (kTensors - 1) * tensor_bytes(rolling_rows_ ? rolling_rows_ : fh_);",
            """    const int slots_after_s0 = kTensors - 1 - (bench_work_ == SpanBenchWork::Alias ? 1 : 0);
    return tensor_bytes(fh_) + slots_after_s0 * tensor_bytes(rolling_rows_ ? rolling_rows_ : fh_);""")
    s = put(s, "    for (int i = 1; i < kTensors; ++i) t_[i] = reinterpret_cast<__half*>(bytes + full + (i - 1) * step);\n    bound_ = workspace != nullptr;",
            """    bound_ = workspace != nullptr;
    if (!bound_) return;
    const bool alias = bench_work_ == SpanBenchWork::Alias;
    for (int i = 1; i < kTensors; ++i) {
      const int slot_after_s0 = i - 1 - (alias && i >= kX1 ? 1 : 0);
      t_[i] = reinterpret_cast<__half*>(bytes + full + slot_after_s0 * step);
    }
    if (bench_work_ != SpanBenchWork::Default) {
      std::fprintf(stderr,
                   "alias-layout c=%d blocks=%d fh=%d fw=%d rolling=%d band=%d shared=%d "
                   "vertical=%d unrolled=%d c2_direct=%d fused=%d c2_compact=%d direct_relu=%d "
                   "vertical_l1=%d gate_cache=%d step=%lld bytes=%lld offsets=",
                   C, used_, fh_, fw_, rolling_rows_, band_, shared_, vertical_, unrolled_, second_direct_,
                   (gate_cat_ || vertical_gate_cat_), compact_second_, direct_relu_, vertical_l1_input_,
                   gate_cache_, static_cast<long long>(step),
                   static_cast<long long>(workspace_bytes()));
      for (int i = 0; i < kTensors; ++i)
        std::fprintf(stderr, "%s%td", i == 0 ? "" : ",", reinterpret_cast<std::uint8_t*>(t_[i]) - bytes);
      std::fputc('\\n', stderr);
    }""")
    for name in ("launch_body(cudaStream_t stream, const void* input, std::string& error)",
                 "launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring, std::string& error)"):
        start = f"  bool {name} override {{"
        s = put(s, start, start + "\n    if (!bench_dense(error)) return false;")
    s = put(s, """    for (int top = 0; top < fh_; top += band)
      wave(stream, static_cast<const __half*>(input),
           Front{.fh = fh_, .end = std::min(fh_, top + band), .done = done.data()});""", """    for (int top = 0; top < fh_; top += band) {
      if (!wave(stream, static_cast<const __half*>(input),
                Front{.fh = fh_, .end = std::min(fh_, top + band), .done = done.data()}, error))
        return false;
    }""")
    s = put(s, "  void wave(cudaStream_t stream, const __half* input, Front front) const {", """  bool wave(cudaStream_t stream, const __half* input, Front front, std::string& error) const {""")
    s = put(s, """      block<M::kGate, false>(stream, c3, rows);
    }
""", """      block<M::kGate, false>(stream, c3, rows);
      if (gate_trace_ != nullptr && !trace_gate(stream, b, rows, out, error)) return false;
    }
""")
    s = put(s, """    if (!fused) run<C, C, 1, 4, S::kNhwc, M::kPlain, false>(stream, cat, front.next(0));
  }""", """    if (!fused) run<C, C, 1, 4, S::kNhwc, M::kPlain, false>(stream, cat, front.next(0));
    return true;
  }

  bool bench_dense(std::string& error) const {
    if (bench_work_ == SpanBenchWork::Default || (region_ == nullptr && core_ == nullptr)) return true;
    error = "microbanc : région et cœur doivent être nuls";
    return false;
  }

  // Diagnostic hors chronométrage : copie chaque porte matérialisée avant toute réécriture.
  bool trace_gate(cudaStream_t stream, int b, Rows rows, const __half* out, std::string& error) const {
    if (rows.from >= rows.to) return true;
    if (failed(error)) return false;
    const auto before_read = cudaStreamSynchronize(stream);
    if (before_read != cudaSuccess) {
      error = std::string("trace de porte, synchronisation : ") + cudaGetErrorString(before_read);
      return false;
    }
    const std::uint32_t header[] = {static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(rows.from),
                                    static_cast<std::uint32_t>(rows.to), static_cast<std::uint32_t>(fw_), C};
    if (std::fwrite(header, sizeof(header), 1, gate_trace_) != 1) {
      error = "trace de porte, en-tête non écrit";
      return false;
    }
    constexpr int kChunkRows = 16;
    const auto row = static_cast<std::size_t>(fw_) * C;
    std::vector<std::uint16_t> slab(static_cast<std::size_t>(std::min(kChunkRows, rows.to - rows.from)) * row);
    for (int y = rows.from; y < rows.to; y += kChunkRows) {
      const auto count = static_cast<std::size_t>(std::min(kChunkRows, rows.to - y)) * row;
      const auto copy = cudaMemcpy(slab.data(), out + static_cast<std::size_t>(y) * row,
                                   count * sizeof(slab[0]), cudaMemcpyDeviceToHost);
      if (copy != cudaSuccess) {
        error = std::string("trace de porte, copie : ") + cudaGetErrorString(copy);
        return false;
      }
      if (std::fwrite(slab.data(), sizeof(slab[0]), count, gate_trace_) != count) {
        error = "trace de porte, données non écrites";
        return false;
      }
    }
    return true;
  }""")
    return put(s, "  bool bound_ = false;", """  bool bound_ = false;
  SpanBenchWork bench_work_ = SpanBenchWork::Default;
  std::FILE* gate_trace_ = nullptr;""")


def runner(s):
    s = put(s, "#include <fstream>", "#include <fstream>\n#include <iomanip>\n#include <limits>")
    s = put(s, "using kirari::gpu::cuda::SpanFp8Net;", """using kirari::gpu::cuda::SpanBenchWork;
using kirari::gpu::cuda::SpanFp8Net;
using kirari::gpu::cuda::SpanWinograd;""")
    s = put(s, "  int bench = 0;", """  int bench = 0;
  SpanBenchWork bench_work = SpanBenchWork::Default;
  const char* gate_trace = nullptr;
  std::string sample_path;
  int poison = -1;
  bool output_f16 = false;""")
    s = put(s, '    } else if (option == "--compare") {', """    } else if (option == "--winograd-vertical-unrolled") {
      options.winograd = SpanWinograd::VerticalUnrolled;
    } else if (option == "--winograd-vertical-c2-direct") {
      options.winograd = SpanWinograd::VerticalSecondDirect;
    } else if (option == "--winograd-vertical-direct-relu") {
      options.winograd = SpanWinograd::VerticalDirectRelu;
    } else if (option == "--alias-workspace" && i + 1 < argc) {
      const std::string_view mode(argv[++i]);
      if (mode == "separate") options.bench_work = SpanBenchWork::Separate;
      else if (mode == "alias") options.bench_work = SpanBenchWork::Alias;
      else if (mode == "compact") options.bench_work = SpanBenchWork::Compact;
      else return std::string(mode);
    } else if (option == "--alias-gate-trace" && i + 1 < argc) {
      options.gate_trace = argv[++i];
    } else if (option == "--alias-times" && i + 1 < argc) {
      options.sample_path = argv[++i];
    } else if (option == "--alias-poison" && i + 1 < argc && number(argv[i + 1], options.poison) &&
               options.poison >= 0 && options.poison <= 255) {
      ++i;
    } else if (option == "--alias-output-f16") {
      options.output_f16 = true;
    } else if (option == "--compare") {""")
    s = put(s, "  const auto weights = weights_for(*package, options);", """  const auto bench_work = options.bench_work;
  const bool experiment = bench_work != SpanBenchWork::Default;
  if (experiment && (!options.fp16 || reference_mode || options.compare || options.native_relu ||
                     options.acc16 || options.sums != kirari::gpu::cuda::SpanNativeSums::F16 ||
                     options.width48 != kirari::gpu::cuda::SpanFp8Width::Native ||
                     options.winograd == SpanWinograd::On))
    return fail("microbanc : --fp16, dense natif, sommes f16, sans --reference ni --compare");
  if ((options.gate_trace || options.poison >= 0 || options.output_f16 || !options.sample_path.empty()) &&
      !experiment)
    return fail("diagnostic alias sans --alias-workspace");
  if (options.gate_trace && (bench != 0 || bench_work == SpanBenchWork::Compact))
    return fail("trace de porte : ni chronométrage ni repli compact");
  if (!options.sample_path.empty() && (!options.output_f16 || bench <= 0))
    return fail("--alias-times demande --alias-output-f16 et --bench N positif");
  auto weights = weights_for(*package, options);
  weights.bench_work = bench_work;
  weights.compact_workspace = bench_work == SpanBenchWork::Compact;
  const auto close_trace = [](std::FILE* f) { std::fclose(f); };
  std::unique_ptr<std::FILE, decltype(close_trace)> trace(
      options.gate_trace ? std::fopen(options.gate_trace, "wb") : nullptr, close_trace);
  if (options.gate_trace && !trace) return fail("trace de porte non ouvrable");
  weights.bench_gate_trace = trace.get();""")
    s = put(s, "  CU(cudaMalloc(&workspace, net ? static_cast<std::size_t>(net->workspace_bytes()) : 1U));",
            """  const auto requested = net ? static_cast<std::size_t>(net->workspace_bytes()) : 1U;
  std::size_t free_before = 0, free_after = 0, total = 0;
  if (experiment) CU(cudaMemGetInfo(&free_before, &total));
  CU(cudaMalloc(&workspace, requested));
  if (experiment) {
    CU(cudaMemGetInfo(&free_after, &total));
    std::fprintf(stderr, "alias-allocation requested=%zu free_before=%zu free_after=%zu total=%zu\\n",
                 requested, free_before, free_after, total);
  }
  if (options.poison >= 0) CU(cudaMemset(workspace, options.poison, requested));""")
    s = put(s, "int width, void* input, void* output, cudaStream_t stream) {", """int width, void* input, void* output, cudaStream_t stream,
                const std::string& sample_path = {}) {""")
    s = put(s, "  std::ranges::sort(ms);", """  if (!sample_path.empty()) {
    std::ofstream samples(sample_path);
    samples << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (float sample : ms) samples << sample << '\\n';
    samples.close();
    if (!samples) return fail("chronos bruts non écrits");
  }
  std::ranges::sort(ms);""")
    s = put(s, "\n  std::vector<__half> out_half(pixels * 4);", """
  if (trace && std::fclose(trace.release()) != 0) return fail("trace de porte incomplète");
  if (options.output_f16 && bench > 0) {
    CU(cudaMemsetAsync(output, 0xff, pixels * 8, stream));
    CU(cudaStreamSynchronize(stream));
    if (const int result = bench_graph(*net, weights, bench, height, width, input, output, stream,
                                       options.sample_path); result != 0)
      return result;
  }

  std::vector<__half> out_half(pixels * 4);""")
    s = put(s, "  std::vector<float> out(pixels * 4);", """  if (options.output_f16) {
    std::ofstream raw(argv[5], std::ios::binary);
    raw.write(reinterpret_cast<const char*>(out_half.data()),
              static_cast<std::streamsize>(out_half.size() * sizeof(__half)));
    raw.close();
    if (!raw) return fail("sortie FP16 non écrite");
    return 0;
  }
  std::vector<float> out(pixels * 4);""")
    return s


def cmake(s):
    s = put(s, "if(KIRARI_WITH_SPAN_FP8)\n  add_executable(kirari_span_fp8_run",
            "if(KIRARI_WITH_SPAN_FP8 OR kirari_span_fp16)\n  add_executable(kirari_span_fp8_run")
    return put(s, "  kirari_set_warnings(kirari_span_fp8_run)\n", """  kirari_set_warnings(kirari_span_fp8_run)
endif()
if(KIRARI_WITH_SPAN_FP8)
""")


def patch(root):
    changes = []
    for name, change in zip(BEFORE, (header, network, runner, native, cmake), strict=True):
        rel = BASE + name
        data = (root / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != BEFORE[name]:
            raise ValueError(f"source différente de la base examinée : {rel}")
        old = data.decode()
        changes.extend(difflib.unified_diff(old.splitlines(True), change(old).splitlines(True),
                                           fromfile="a/" + rel, tofile="b/" + rel))
    return "".join(changes)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    try:
        sys.stdout.write(patch(args.root))
    except (OSError, ValueError) as exc:
        cli.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
