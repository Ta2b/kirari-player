## But
<!-- Ce que la PR change et pourquoi, en deux ou trois phrases. -->

## Mesure avant / après
<!-- Obligatoire si src/gpu ou src/kernels change (tools/ci/check-pr-mesure.sh lit les messages de commit) :
     tools/bench/pr_bench.sh (ABBA sous nsys), nsys ou ncu, sur un clip de tools/bench/clips.toml ; carte, pilote,
     réglages. -->

## Fidélité
<!-- Aux mêmes PTS contre main (export FFV1 ou --snapshot) : PSNR ou identique au bit, sur les clips concernés.
     « Sans effet sur l'image » se démontre aussi. -->

## Risques
<!-- Ce qui peut casser, ce qui n'a pas été vérifié ; pour src/gpu ou src/kernels, la mesure et la parité. -->
