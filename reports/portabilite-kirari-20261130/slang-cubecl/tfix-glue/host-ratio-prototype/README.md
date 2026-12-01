# Ratios de pyramide TemporalFix calculés par l'hôte

Le premier banc Vulkan `gpu-quality-authorized-v1` a refusé `34x26-half` : 4 codes FP16 différents
parmi 8704, après quatre petits cas exacts. Le brut n'a pas survécu à son scratch éphémère, mais
son SHA complet a été conservé. **Le seuil reste bit-exact**, aucun oracle n'est substitué à l'ancien.

## Attribution

`../diagnose_pyramid_hash.py` reproduit CPU le SHA GPU entier
`979af9787d854de30399c4312c4e52be601b9a619c941e7ee02c24d7e4297924`, avec même pool, flou binomial,
bilinéaire FP32 sans contraction et ordre des lectures. L'unique vecteur de codes retrouvé parmi 26
combinaisons éligibles utilise au niveau s=4 `float(n)*float(1/n_out)` plutôt que
`float(n)/float(n_out)` ; s=8 et s=2 inchangés.

| Ratio | FP32 division | FP32 inverse puis produit |
|---|---|---|
| 34/9 | `0x4071c71c` | `0x4071c71d` |
| 26/7 | `0x406db6db` | `0x406db6dc` |

Les quatre codes exacts reconstruits sont tous au niveau s=4 : c1 y5 x6 (33380→33379), c3 y6 x0
(8283→8284), c5 y4 x0 (8387→8388), c5 y4 x5 (34965→34967). Max absolu 7,63e-6, hors padding.
L'hypothèse FP64 mathématique est réfutée (SHA différent) ; aucun des 18 schémas FMA uniformes à
ratios exacts testés ne reproduit le digest. L'ancien `OpFDiv` était décoré `NoContraction`, sans
garantir le même arrondi de division. L'explication « inverse puis produit » est compatible avec
tout le digest ; ce n'est pas un désassemblage du code exécutable NVIDIA du pilote. CUDA stock
définit le même Resize demi-pixel (`tfix::resize_axis`, `warp::coarse_axis/lerp2`), permet toutefois
les contractions FMA du compilateur. Le contrat portable reste la formulation FP32 sans contraction,
pas une identité non démontrée au CUDA compilé.

## Modification isolée

- `probe.cpp` calcule six ratios hôte par division IEEE binary64 puis cast binary32, dimensions
  entières bornées ≤1920 ; il sérialise leurs bits uint32 dans une vue résidente read-only de 24
  octets, binding 3 utilisé uniquement par la pyramide.
- `tfix_pyramid.comp` charge les bits via `uintBitsToFloat` avant la même coordonnée FP32. Aucun
  changement de coefficient, pool, interpolation, ordre, padding, forme ni modèle.
- L'oracle `fixture.py` et l'ancien harnais restent intacts. Pool/seed SPIR-V copiés byte-identiques.
  Le nouveau wrapper conserve en cas de résultat rouge les positions/codes et le petit brut synthétique.
- Le delta `host-ratio.delta.patch` compare uniquement les sources des prototypes, **pas** la
  production : SHA `f82602fe3a43fe6fa20934e17127b24c3818019fe0964808baa4e9293058b419`.

## Preuves CPU

Compilation Release `-O2 -Werror`, shader Vulkan1.2, spirv-val réussis. Le shader possède la seule
capacité `Shader`, zéro `OpFDiv`, 21/21 opérations FP Add/Mul/Sub restantes `NoContraction`.
Les 2859 ratios possibles pour dimensions paires 16–1920 sont bit-identiques à la division NumPy
FP32 indépendante, les 8 formes/modes passent le contrat ; les 5 SHA de fixtures déjà observées
sont inchangés. `cpu-contract.json` conserve les six ratios et SHA pour chaque cas.

| Artefact | SHA256 |
|---|---|
| `probe` | `93946e4b215b6f8b0d0a8fccdc2b1d280cb66264a2640f1d3adfbdafaad4fa21` |
| `tfix_pyramid.spv` | `9f50ff0685eb9dafe09a0419c2c71783f4d4f0bac35e94e1fa8ba3d6d0cc252e` |
| `tfix_pool.spv` | `feb07341d3569b2a6d3e6d5c3465f4ed7d79433440a58dd050b5f17864eefe89` |
| `tfix_seed.spv` | `8a4ceaa0f2f016d68a777a3b0c6c0ee837e613feb713ba1fe77bbe2717efe284` |

```sh
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/host-ratio-prototype"
glslangValidator -V --target-env vulkan1.2 -o "$d/tfix_pyramid.spv" "$d/tfix_pyramid.comp"
spirv-val --target-env vulkan1.2 "$d/tfix_pyramid.spv"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers -I"$PWD/src" \
    -I/home/ta2b/Documents/AnimeJaNai-AutoHDR/vulkan-headers/include "$d/probe.cpp" \
    -l:libvulkan.so.1 -o "$d/probe"
OPENBLAS_NUM_THREADS=1 python -B "$d/qualify.py"  # CPU seul
# GPU uniquement sous réservation exclusive explicite :
OPENBLAS_NUM_THREADS=1 python -B "$d/qualify.py" --local-authorized --out "$d/gpu-quality-v1"
```

Le prochain GPU vise une variante distincte, pas un reroll de l'ancienne. Il doit passer les 8 cas
contre l'oracle inchangé. En cas de résultat vert, étendre le passage de ratios à une nouvelle copie
privée fenêtre/backend (compléter le petit Shape existant de six mots plutôt que multiplier les
descripteurs), puis reprendre les portes définies. Aucune qualification GPU, mesure de performance,
promotion, ni modification des binaires privés antérieurs n'est revendiquée.
