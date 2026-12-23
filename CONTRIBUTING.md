# Contributing to Kirari Player

Issues, GPU benchmarks, and pull requests in **English** or **French** are welcome.

- **Hardware testers & benchmarks:** you don't need to write C++ to make a huge impact. Testing on **AMD Radeon**, **Intel Arc / iGPU**, **Windows**, or **NVIDIA RTX 20/30/50** and sharing logs or `--debug --vk-autotune` results (Vulkan only: on an RTX card, choose it first in **Settings > Video > General > Backend**) via the [GPU Benchmark template](.github/ISSUE_TEMPLATE/benchmark.yml) directly improves Auto calibration and Vulkan presets for everyone.
- **Security vulnerabilities:** never open a public issue — see [`SECURITY.md`](SECURITY.md).
- **Code & architecture guide:** read [`CLAUDE.md`](CLAUDE.md) first (build, tests, layout, coding rules), then [`docs/README.md`](docs/README.md). Code comments and documents are written in English (older French comments are being translated); UI strings (`i18n::tr("…")`) are in English with French translations in `src/app/play/i18n/`.

## Pull Requests

- One focused topic per PR, with a title describing what changes for the user.
- Include a test that fails without the fix whenever practical; avoid duplicate tests.
- Run `clang-format-20 -i` on modified C++/CUDA files before pushing.
- Any PR touching `src/gpu` or `src/kernels` must cite a measurement (ABBA benchmark, `nsys`, parity test, or bit-exact reference witness) in its commit message, as a structured line checked by its form: `Measurement: <command> <before> -> <after> on <card>`, `Parity: pass <n> cases on <card>` or `Witness: <64 hex fingerprint>` (`tools/ci/check-pr-measurement.sh`).

## What CI Checks (Run by the Maintainer, by Hand)

No workflow runs on a pull request: `ci.yml` and CodeQL (the `codeql` job of `watch.yml`) are started by hand, in batches on `main`, and a PR merges on its local checks. Before opening one, run the scripts of `.github/workflows/rules.yml` (`tools/ci/check-*.sh`, `check-*.py`), `clang-format-20` and the tests of the modules you touched, and say so in the PR. When you changed a test, also run `KIRARI_TIDY_BASE=origin/main tools/ci/check-shadow.sh build/linux-prefix` once your changes are committed and the tests built: it reports a local variable that hides a constant of its file, which MSVC refuses (C4459) and `g++` lets through. What `ci.yml` checks: code formatting (`clang-format-20`), function complexity ratchet (`check-complexity.py`), acyclic module graph (`check-module-graph.py`), dated trial registry (`check-trial-options.py`), no stray `getenv`/`atoi`/raw threads, compiled GLSL shaders, `-Werror` on Linux and Windows, `clang-tidy` on changed files (`clang-tidy-src.sh` on `src/`, `check-shadow.sh` on the tests), unit & E2E tests on software Vulkan (`lavapipe`), CUDA compilation without a GPU, and SHA-pinned GitHub Actions.

## What You Should Verify Locally (and Note in Your PR)

- **Real GPU:** CI runs on software Vulkan (`lavapipe`). Visually verify pipeline changes (upscaling, interpolation, grading) on real hardware in both playback and export.
- **CUDA parity:** native kernel parity tests (`ctest -L parity`) require an NVIDIA GPU (`linux-prefix-cuda`).
- **HDR output:** verify PQ HDR10 output on a real HDR display (Windows and/or Linux Wayland/KDE).
- **Performance:** report frame times and dropped frames (`--stats=FILE`) before and after.
- **Settings compatibility:** older `play.toml` v2 and `user.toml` files must remain readable (add a round-trip test when removing keys).
- **UI strings:** any new `tr("…")` string needs a matching French entry in `src/app/play/i18n/i18n_fr_*.cpp` (`i18n_test.cpp` enforces this).
- **UI screenshots:** include a `--snapshot` capture for menu or OSD changes (see [`CLAUDE.md`](CLAUDE.md)).

## License

Contributions are licensed under the repository's license ([`LICENSE`](LICENSE), MPL-2.0).
