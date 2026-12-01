# C1/C2 SPAN Balanced avec transformée A partagée

Les variantes `sg2` et `sg4` exécutent deux ou quatre sous-groupes KHR M16N16K16 dans le même groupe de travail. Les sous-groupes traitent des canaux de sortie distincts pour les mêmes 16 pixels et la même paire Winograd. Ils partagent quatre plans de A de 18 colonnes, halo compris. Chaque prise horizontale commence sur l'une des trois premières colonnes de ce tableau. B et C ont des plages distinctes déterminées par le véritable identifiant Vulkan `SubgroupId`. Les sous-groupes consomment les mêmes fragments et gardent l'ordre des trois prises, des quatre tranches K16, des quatre accumulateurs FP16 et de l'épilogue N16. Les quatre barrières statiques du SPIR-V délimitent les publications de A, B et C au niveau du groupe.

| Propriété | N16 témoin | SG2 | SG4 |
|---|---:|---:|---:|
| Sous-groupes 32 par groupe | 1 | 2 | 4 |
| Canaux produits par groupe | 16 | 32 | 64 |
| Mémoire partagée A, octets | 24 576 | 9 216 | 9 216 |
| Mémoire partagée B et C, octets | 4 096 | 8 192 | 16 384 |
| Mémoire partagée totale par groupe, octets | 28 672 | 17 408 | 25 600 |
| Groupes de travail sur les 80 C1/C2 du plan 4K | 1 036 800 | 518 400 | 259 200 |
| Entrées transformées sur ce plan | 3 185 049 600 | 597 196 800 | 298 598 400 |
| Lectures logiques valides FP16 de l'entrée sur ce plan | 12 707 774 464 | 2 379 948 032 | 1 189 974 016 |
| Fragments MMA sur ce plan | 49 766 400 | 49 766 400 | 49 766 400 |

Les compteurs sont déduits des 80 dispatchs, de leurs bandes et des adresses valides du shader. Ils incluent les recouvrements entre bandes. Ils ne mesurent ni le trafic DRAM ni les conflits de banques. SG4 supprime 90,625 % des transformées A et conserve le même nombre de fragments matriciels. SG2 consomme 8 192 octets de mémoire partagée de moins par bloc que SG4. L'occupation effective, les accès A simultanés et les barrières entre sous-groupes peuvent modifier le résultat du banc.

## Preuves CPU et compilation

Les deux chemins Slang générés en C++ reproduisent exactement les 524 160 mots FP16 des 18 cas archivés. Ils comprennent les frontières des 16 C1/C2 de la capture ONNX, une bande masquée impaire et un cas dyadique. Le contrôle vérifie la provenance des poids et des témoins, l'adressage des fragments, la disjonction des plages B/C et une écriture dans chaque adresse active. Le CPU reproduit les indices et les arrondis aux frontières K16. Le banc RTX doit confirmer la parité matérielle, avec N16 du même pilote en témoin. [Rapport CPU](results-cpu.json)

`spirv-val --target-env vulkan1.2` accepte les deux modules. L'inspection du SPIR-V confirme le type FP16 et la portée sous-groupe de la MMA, l'usage de `SubgroupId`, les barrières de groupe, les allocations, les bindings et l'arrondi du stockage. [SG2](static-ir-sg2.json), [SG4](static-ir-sg4.json)

## Reproduction et sélection expérimentale

```bash
r=reports/portabilite-kirari-20261130/kirari-bake
d="$r/span-native-coop-shared-a"
b=build/kirari-bake/span-native-coop-shared-a
old=build/kirari-bake/span-native-coop
a=build/kirari-bake/span-native-graph/package-v2
bash "$d/compile.sh" build/rd-slang/usr "$b"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$d/check_shared.py" "$b" "$old/fixtures" "$r/span-native-coop/results-cpu.json" "$a/captured/graph.txt"
bash "$d/build-replay.sh" "$a" build/linux-prefix-cuda-release /home/ta2b/ajp-deps-main "$b"
"$b/span_coop_shared_a_vulkan" "$b/package-sg4" captured --verify
```

La sonde garde le plan et les buffers du graphe v2. Les copies `package-sg2` et `package-sg4` sélectionnent les variantes C1/C2 et intègrent leurs manifestes. Le code de la recette, du lecteur et des témoins n'est pas modifié. Les 12 prévalidations CPU passent sur les trois profils, pour les paquets scalaire, N16, SG2 et SG4. Un paquet SG4 déclaré SG2 est refusé. Avant la création du pipeline, la sonde vérifie la forme KHR annoncée, la taille et le nombre de sous-groupes, le modèle mémoire et la mémoire partagée nécessaire.

```bash
bash "$d/run-locked.sh" --local-authorized query
bash "$d/run-locked.sh" --local-authorized replay n16 small "$b/rtx-small-n16.f16" 3
bash "$d/run-locked.sh" --local-authorized replay sg4 small "$b/rtx-small-sg4.f16" 3
python3 "$r/span-native-coop/compare_replay.py" small "$b/rtx-small-sg4.f16" "$b/rtx-small-n16.f16" --require-exact
```

Choisir SG2 ou SG4 selon les indicateurs `N16_SG2` et `N16_SG4`. Rejouer ensuite `small-unbanded` pour vérifier l'indépendance du découpage. Sur `captured`, comparer d'abord les sorties FP16 à N16, puis mesurer le graphe complet en alternance avec le scalaire v2 qui reste le meilleur témoin connu sur RTX. Le wrapper prend les verrous RTX et ZML et vérifie le GPU et le pilote de la campagne. Aucun résultat GPU n'est archivé pour ces variantes.
