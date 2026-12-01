# Expand de TemporalFix S1 dans le moteur Vulkan

L'extrait conserve les nœuds ONNX `/aligner/Unsqueeze_96`, `/aligner/Expand_3`, `/aligner/Reshape_18` et `/aligner/Concat_57` à l'octet. Le profil de S1 alimente les cinq entrées FP16 à partir d'une image synthétique déterministe passée dans le modèle complet. Trois paramètres de forme sont figés aux valeurs observées par ONNX Runtime. La sortie `[6,15,68,120]` de l'extrait retrouve les 734 400 codes FP16 du modèle complet sur le processeur.

L'abaissement privé ajoute une branche `Expand` contiguë de rang 5 au vrai `Lowerer`. Le plan mémoire alloue 293 888 octets d'arène au profil CPU. `Unsqueeze_96` et `Reshape_18` deviennent des vues à décalage nul, suivies par la suite de dispatchs `net_expand_f16`, puis cinq copies `net_copy_f16` du `Concat_57`. Les 44 octets de push et la grille `1148 × 1 × 1` concordent avec le contrat du vrai nœud. L'exécuteur, les vues, le cache de pipelines et le transport Vulkan proviennent des archives Release existantes. L'injection privée du SPIR-V passe par `NetEngineOptions::specialize`.

Sur S1 à `1×21×540×960`, la préparation du moteur courant plie les cinq `Expand` constants et garde les dix-huit qui traitent les activations. Avec l'abaissement Expand seul, le premier refus du graphe complet est `/Gather_6`. Ce `Gather` sélectionne l'indice constant scalaire `3`, axe `1`, dans l'entrée FP16 `[1,7,3,540,960]`. Les dix `Gather` restants ont tous des indices constants. Huit sélectionnent un indice scalaire et deux choisissent le vecteur `[0,1,2,4,5,6]`.

Prévol Release sans GPU, depuis la racine du dépôt.

```bash
Q=reports/portabilite-kirari-20261130/port-chaine-nvidia/glsl-converter
OPENBLAS_NUM_THREADS=1 /home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  "$Q/expand-subgraph/prepare.py" \
  --model build/chantier-nvidia/upgrade-11.5-20261130/glsl-constant-of-shape-v4/temporalfix_s1_v1.1_op18_fp16.onnx \
  --contract build/chantier-nvidia/graph-recipe-probe/expand-glsl-v1/tfix-s1-contract.json \
  --out "$Q/expand-subgraph/build"
```

Renseigner le `deviceUUID` Vulkan en 32 caractères hexadécimaux. La parité du sous-graphe est évaluée sur deux soumissions du même enregistrement avec deux valeurs initiales de la sortie. Le matériel reste réservé par les deux verrous pendant les 30 secondes au plus de cet essai.

```bash
flock -n "/run/user/$(id -u)/kirari-banc-zml-$(id -u).lock" \
  flock -n build/chantier-nvidia/rtx.lock \
  timeout 30 "$Q/expand-subgraph/build/runner" --run-local-authorized \
  "$Q/expand-subgraph/build" "$Q/expand-qualification/build/expand-16.spv" "$UUID"
```

## Gather scalaire et vectoriel

La variante privée accepte des tenseurs flottants contigus de rang au plus 5 et des indices scalaires ou vectoriels constants. Elle valide l'axe, la forme de sortie, les bornes, le préfixe contigu et la taille indexable. Les segments adjacents sont regroupés. Une sélection en un seul segment réutilise le planificateur de vues et ses gardes d'alignement, de taille et de durée de vie. Si la vue est refusée, les copies lisent et écrivent des codes entiers de 16 ou 32 bits. Les deux bases spécialisées sont ajoutées au shader brut Expand. La copie native `net_copy_f16` ferait une conversion flottante saturante pour les infinis.

L'audit Release des dix nœuds de S1 compare chaque sortie logique à `numpy.take` sur des codes bruts. Il teste le vrai plan mémoire avec les alignements 4, 16 et 256 octets. `/Gather_6` est une vue d'entrée à 9 331 200 octets aux trois alignements. Le planificateur conserve une copie pour `/Gather_7` selon sa garde de durée de vie. `/Gather_8` et `/Gather_9` exigent deux segments chacun. Les profils direct et matriciel donnent cinq vues et sept dispatchs à 4 octets, puis deux vues et dix dispatchs à 16 et 256 octets. Les deux SPIR-V de copie brute passent `spirv-val` Vulkan 1.2. L'exécution et les mesures de ce shader sur carte restent à faire.

L'abaissement du modèle complet franchit 32 nœuds, avec trois convolutions coopmat sur le profil matriciel et zéro sur le profil direct. Le premier refus devient `/aligner/Concat_40` sur `Desc4`. Il concatène `[1,6,3,135,240]` et `[1,6,4,135,240]` sur l'axe 2. Sa sortie `[1,6,7,135,240]` alimente immédiatement un Reshape en `[6,7,135,240]`. Le retrait de l'axe singleton 0 ramènerait ce Concat et son équivalent `/aligner/Concat_48` au noyau de rang 4. Le graphe conserve également `CumSum`, `ReduceSum`, `Abs` et `ReduceL2`, chacun hors du sélecteur Vulkan actuel.

```bash
OPENBLAS_NUM_THREADS=1 /home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  "$Q/expand-subgraph/qualify_gather.py" \
  --model build/chantier-nvidia/upgrade-11.5-20261130/glsl-constant-of-shape-v4/temporalfix_s1_v1.1_op18_fp16.onnx \
  --out "$Q/expand-subgraph/gather-build-v2"
```
