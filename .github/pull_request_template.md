## Goal
<!-- What the PR changes and why, in two or three sentences. -->

## Measurement before / after
<!-- Required when src/gpu or src/kernels changes: tools/bench/pr_bench.sh (ABBA under nsys), nsys or ncu, on a
     clip from tools/bench/clips.toml; card, driver, settings. tools/ci/check-pr-measurement.sh reads the commit
     messages and wants one of these lines, checked by its form (a keyword alone is refused):
       Measurement: <command> <before> -> <after> on <card>     (e.g. "pr_bench.sh 1.42 ms -> 1.15 ms on RTX 4070 Ti")
       Parity: pass <n> cases on <card>                         (ctest -L parity)
       Witness: <64 hex fingerprint>                            (bit-identical image, or unchanged code tokens) -->

## Fidelity
<!-- At the same PTS against main (FFV1 export or --snapshot): PSNR or bit-identical, on the clips concerned.
     "No effect on the image" has to be shown too. -->

## Risks
<!-- What can break, what was not checked; for src/gpu or src/kernels, the measurement and parity. -->
