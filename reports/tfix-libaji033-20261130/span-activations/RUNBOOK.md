# SPAN : microbanc X0 = X1 en FP16 dense

**Statut : candidat isolé compilé en Release SM89 et prêt pour le premier essai GPU.** Base exacte `6a7fe551b8b9d149272efc0d48335818050f08fb`. Voir [les preuves et la commande unique](PREUVES-20261130.md) pour le chemin court. Aucun calcul GPU, aucune VRAM ou durée mesurée à ce stade. Les fichiers du produit, le stable, ses caches et la campagne 11.5 ne sont pas modifiés. Aucun code amont, aucune quantification, aucun changement de seuil.

## Ce qui est comparé

| Mode | Adresses liées à l'arène, dans l'ordre S0/K1/X0/X1/T1/T2 | Octets demandés |
|---|---|---|
| A `separate` | `0, F, 2F, 3F, 4F, 5F` | `6F` |
| B `alias` | `0, F, 2F, 2F, 3F, 4F` | `5F` |
| Challenger `compact` | `0, F, F+R, F+2R, F+3R, F+4R` | `F+5R` |

`F = align256(fh × fw × C × 2)`, `R` est le même calcul avec la profondeur de l'anneau. Hypothèse testée : A et B ont le même calcul, les mêmes poids, le même ordre de lancement et le même stream ; seule l'adresse des activations change. Le repli est une expérience distincte, sans alias et sans changer sa profondeur ou ses noyaux ; un `compact` incapable d'activer son anneau échoue. Le banc refuse F(2×2), la voie FP8, les sommes f32 et toute région ou tout cœur non nul. Deux plans concat restent vivants (`S0`, `K1`) et aucun slot ne chevauche `T1`/`T2` ; le dernier mot de chaque vue est dans l'allocation demandée.

Point délicat : en direct, `gate_tile` copie `skip` sans halo dans le CTA et attend avant l'épilogue ; en vertical, `vertical_gate` lit le pixel exact, suivi de la barrière de `finish_tile`. Les CTA ont des rectangles disjoints même quand l'écriture est coupée par la bande. Les lectures physiques hors des lignes actives d'une tuile partielle existent déjà : elles ne doivent pas alimenter une sortie valide ; un avertissement initcheck se juge sur A et B, à la même adresse logique/portée, puis par empoisonnement différentiel. Un avertissement nouveau, une lecture influente ou un doute non résolu arrête l'essai. Racecheck n'est pas une preuve d'absence de race globale ; la non-intersection des plages de CTA, le skip ponctuel et l'ordre stream sont les invariants. L'oracle CPU déjà présent couvre la provenance entre bandes, pas les instructions CUDA.

Le témoin et le candidat utilisent le **même** exécutable `kirari_span_fp8_run` du banc SPAN existant, avec le graphe CUDA et 50 relectures de préchauffage. Le générateur fait un diff borné, à cinq sources hachées avant modification. Les noyaux et leurs paramètres arithmétiques ne sont pas modifiés. La trace des portes est inactive lors du chronométrage. Elle compare les octets, avec validation de toutes les plages et rejet de NaN/Inf, pas seulement une empreinte. La dernière porte fusionnée n'a jamais de sortie globale : tester la dernière porte en désactivant la fusion, puis les portes matérialisées et la sortie avec fusion. En 1080p C64, prévoir **~570 Mio de RAM** au maximum pour la trace/tampons de comparaison en plus du processus (une trace anonyme, B en flux) ; ils ne créent aucun fichier volumineux sur disque. Éviter de lancer l'oracle FP32 et la comparaison d'un autre cas en parallèle, il peut demander plusieurs Gio supplémentaires.

## Matériel, build et preuve de compilation — après feu vert

Le chemin CMake ci-dessous est la procédure de référence complète, **pas** un prérequis au premier essai Ada : le build minimal déjà qualifié par le compilateur existe. La commande courte réutilise cet exécutable et prend les verrous avant d'interroger le GPU.

Ne commencer qu'après la campagne 11.5 et autorisation du GPU. Sur le poste de référence, prendre les verrous du chantier sans attendre ; s'ils sont pris, ne rien lancer. `repo` est le dépôt contenant le commit et `kit` ce dossier de rapport ; `out` est un répertoire de résultats neuf, non un arbre produit. Utiliser le préfixe de dépendances de la qualification stable et le compilateur hôte CUDA supporté sur ce poste.

```bash
set -euo pipefail
repo=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
kit="$repo/reports/tfix-libaji033-20261130/span-activations"
base=6a7fe551b8b9d149272efc0d48335818050f08fb
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$repo/build/chantier-nvidia/rtx.lock"
flock -n -x 8
scratch=$(mktemp -d /tmp/kirari-span-alias.XXXXXX)
src="$scratch/src"
out="$scratch/proofs"
mkdir -p "$src" "$out"
git -C "$repo" archive "$base" | tar -x -C "$src"
python3 -B "$kit/make_alias_bench_patch.py" "$src" > "$out/bench.patch"
git -C "$src" apply --check --whitespace=error "$out/bench.patch"
printf '%s\n' "$base" > "$out/source.txt"
sha256sum "$out/bench.patch" >> "$out/source.txt"
{ nvcc --version; ptxas --version; c++ --version; cmake --version; nvidia-smi; } > "$out/versions.txt"
cmake --preset linux-release -S "$src" -B "$scratch/build" \
  -DKIRARI_WITH_CUDA=ON -DKIRARI_WITH_SPAN_FP16=ON -DKIRARI_WITH_SPAN_FP8=OFF \
  -DKIRARI_BUILD_TESTS=OFF > "$out/configure.log" 2>&1

inspect_fp16() {
  local tag="$1"
  local object="$scratch/build/src/gpu/cuda/backend/libkirari_backend_span_fp16_kernels.a"
  cuobjdump --gpu-architecture sm_89 --dump-resource-usage "$object" > "$out/$tag.resources"
  cuobjdump --gpu-architecture sm_89 --dump-sass "$object" |
    awk '/Function *:/ { funcs++; print; next }
         /\/\*[[:xdigit:]]+\*\// { instrs++; print }
         END { if (!funcs || !instrs) exit 1 }' | sha256sum > "$out/$tag.sm89-sass.sha256"
}
cmake --build "$scratch/build" --target kirari_backend_span_fp16_kernels --verbose -j1 \
  > "$out/A.ptxas.log" 2>&1
inspect_fp16 A
git -C "$src" apply --whitespace=error "$out/bench.patch"
cmake --build "$scratch/build" --target kirari_span_fp8_run --verbose -j1 \
  > "$out/B.ptxas.log" 2>&1
inspect_fp16 B
cmp "$out/A.sm89-sass.sha256" "$out/B.sm89-sass.sha256"
diff -u "$out/A.resources" "$out/B.resources"
run="$scratch/build/src/gpu/cuda/backend/kirari_span_fp8_run"
```

La cible FP16 de cette base passe déjà `--ptxas-options=--verbose,--warn-on-spills`. Vérifier effectivement une compilation de `span_native16.cu` dans chaque journal et conserver SM, registres, SMEM, constante, stack et spills des noyaux direct/vertical, y compris les variantes C2 et porte+projection. Le hash SASS n'est pas une preuve si sa sélection est vide : contrôler les lignes `Function :` et instructions séparément, et en cas de différence identifier les instructions/ressources plutôt que passer outre. Le SM120 est construit s'il est dans la cible, mais la commande de comparaison proposée qualifie SM89 seulement. La désactivation FP8 ne change aucun noyau FP16 et évite de construire CUTLASS FP8. Le correctif CMake ouvre seulement le banc à FP16 seul dans ce scratch. Ne pas construire le lecteur avec le correctif.

## Entrées et parité exacte

Réutiliser le préparateur NCHW du banc `tools/bench/span_native/banc.sh` (même conversion `gbrpf32le` G/B/R → R/G/B en float32 little-endian) ou préparer une mire reproductible. Pour un PTS fixé (`0` pour un PPM), la recette ci-dessous est cette même conversion sans construire de moteur TensorRT. Ne stocker l'entrée volumineuse qu'en mémoire et traiter un cas à la fois. Archiver SHA des poids, source, entrée et `ffmpeg -version`, ainsi que PTS/recette de crop ou de mise à l'échelle. Ne pas supposer qu'une fixture sous `/tmp` existe encore : vérifier ses SHA avec la campagne FP8 du 29/11. Nia reste un corpus **rouge FP8**, ici utilisé uniquement comme entrée du banc FP16.

```bash
h=1080 w=1920 c=64
model=/chemin/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx
source=/chemin/clip-960.mkv
pts=6
in=$(mktemp /dev/shm/kirari-span-source.XXXXXX)
python3 -B - "$in" "$h" "$w" "$source" "$pts" <<'PY'
import array, math, subprocess, sys
path, h, w, video, pts = sys.argv[1:]
h, w = int(h), int(w)
if video:
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", pts, "-i", video, "-frames:v", "1",
                                   "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"])
    n = h*w*4
    if len(raw) != 3*n:
        raise ValueError("aucune image complète au PTS")
    content = raw[2*n:] + raw[:2*n]
else:
    content = array.array("f", (0.5 + 0.5 * math.sin(.013*x*(c+1) + .021*y)
                                 * (1 if (x//64 + y//64) % 2 else .6)
                                 for c in range(3) for y in range(h) for x in range(w))).tobytes()
with open(path, "wb") as f:
    f.write(content)
PY
sha256sum "$model" "$in" >> "$out/fixtures.sha256"

kit_python="$kit/check_alias_bench.py"
oracle="$src/tools/bench/span_native/justesse_cpu.py"
KIRARI_AB_SPAN_GATE_CAT=0 python3 -B "$kit_python" parity "$run" "$model" "$h" "$w" "$c" "$in" \
  "$out/parity-Balanced-direct" --route direct --cpu-oracle "$oracle" |
  tee "$out/parity-Balanced-direct.jsonl"
KIRARI_AB_SPAN_GATE_CAT=1 python3 -B "$kit_python" parity "$run" "$model" "$h" "$w" "$c" "$in" \
  "$out/parity-Balanced-direct-fused" --route direct | tee "$out/parity-Balanced-direct-fused.jsonl"
```

Campagne : `H×W` d'entrée `34×62`, `290×1826`, `1080×1920` (demi-formes `17×31`, `145×913`, `540×960`), et bords `2×2`; bandes explicites `1,3,31,127,128,0` puis auto (omettre `--band`), C48 b5 Performance/Sharp1 et C64 b8 Balanced. Couvrir direct, vertical, `vertical-unrolled` C64, `vertical-c2-direct` C48, et `vertical-direct-relu` si le stable l'active pour Performance. À 1080p sur Ada essayer vertical en environnement normal puis avec `KIRARI_AB_SPAN_GATE_CAT=0` ; les logs prouvent la route **effective** (dont fusion, C2 compact, réutilisation L1, cache de porte). Une voie non active ne compte pas comme cas de couverture. Inclusion minimum de mire, Nia sombre et extrait positif ; CPU ORT FP32 indépendant sur positif, Nia et mire dans une forme nativement supportée par le modèle. Garder l'ordre et les entrées identiques par paire, et ne pas substituer un graphe modifié à un modèle de forme fixe. Les scores FP32 A et B sont identiques puisque les sorties brutes sont identiques ; si le témoin s'écarte des références du modèle dans le même périmètre, examiner cet écart avant de poursuivre. Les seuils FP8 historiques restent hors du verdict FP16.

## Compute Sanitizer, puis mesures en processus neufs

Avant tout chrono, faire memcheck, initcheck, racecheck et synccheck sur A **et** B : au moins la dimension minimale et une dimension avec bandes partielles, direct et vertical, et un cas plein pour les épilogues exclusifs Ada. Exemple d'une route/cas ; garder toute erreur et tronquer seulement les répétitions triviales via les options validées de l'outil, pas les causes.

```bash
failed=0
for phase in separate alias; do
  for tool in memcheck initcheck racecheck synccheck; do
    if KIRARI_AB_SPAN_GATE_CAT=0 compute-sanitizer --tool "$tool" --error-exitcode 97 \
      "$run" "$model" "$h" "$w" "$in" /dev/null --fp16 --alias-workspace "$phase" \
      --alias-output-f16 --no-winograd --band 31 > "$out/sanitize-$phase-$tool.log" 2>&1; then
      rc=0
    else
      rc=$?
      failed=1
    fi
    printf '%s %s %d\n' "$phase" "$tool" "$rc" >> "$out/sanitize-status.txt"
  done
done
test "$failed" = 0
```

Faire d'abord l'initcheck sans remplissage. Si le témoin relève aussi des lectures hors bande préexistantes, conserver ces journaux, identifier les sites et répéter avec poisons `--alias-poison 60` et `165`, sans convertir ce diagnostic en « initcheck propre ». Toute divergence échoue. Confirmer que les masques ne sont pas qualifiés par ce protocole et que les routes F(2×2), sommes f32, compact avec vertical, ou compact sans anneau sont refusées dès configuration. Aucun profilleur pendant ABBA. Étudier L2/DRAM séparément après la parité. Échantillonner température, puissance, SM, mémoire et contexte au début/fin et au fil du banc (`nvidia-smi` en télémétrie seule).

```bash
KIRARI_AB_SPAN_GATE_CAT=0 python3 -B "$kit_python" abba "$run" "$model" "$h" "$w" "$c" "$in" \
  "$out/time-Balanced-direct" --route direct --rounds 5 --samples 300 | tee "$out/time-Balanced-direct.jsonl"
KIRARI_AB_SPAN_GATE_CAT=0 python3 -B "$kit_python" compact-parity "$run" "$model" "$h" "$w" "$c" "$in" \
  "$out/parity-Balanced-compact" --route direct --shared off --band 32 | tee "$out/parity-Balanced-compact.jsonl"
KIRARI_AB_SPAN_GATE_CAT=0 python3 -B "$kit_python" compact "$run" "$model" "$h" "$w" "$c" "$in" \
  "$out/time-Balanced-compact" --route direct --shared off --band 32 | tee "$out/time-Balanced-compact.jsonl"
```

Répéter ABBA sur les routes éligibles de performance en bandes auto, avec/sans pression contrôlée (pas de second job de calcul GPU). Chaque passage alloue réellement son arène via `cudaMalloc` ; `cudaMemGetInfo` encadre ce seul appel, après upload et avant les E/S. Le script vérifie à la fois les offsets **liés** et la taille demandée, puis rapporte le delta mémoire libre et le p50/p95/p99 par passage. Ce delta n'est pas la VRAM du lecteur : voir prédictions C48 `49 766 400` et C64 `66 355 200` octets ; les arrondis du pilote sont mesurés à part. Budget des artefacts : archiver patch, manifestes, traces numériques `.ms`, JSONL et logs ciblés à moins de 30 Mo ; ne pas archiver modèles, données brutes FP16, binaire, CMake ni désassemblage exhaustif. Pour chaque cas, retirer de `/dev/shm` le seul fichier d'entrée temporaire créé une fois ses SHA et résultats archivés.

**Arrêt préenregistré :** aucune divergence FP16 ; pas de dégradation p95 >2 % sur une variante éligible ; récupération d'au moins 90 % d'un tenseur en processus isolé ; gain de mémoire effectivement utile une fois la zone partagée examinée en chaîne. La porte calculée par le script est seulement la porte locale médiane, pas un verdict final ; examiner les passages, la chaleur et les cas adverses. Le repli compact est le challenger sous pression, pas une variante fusionnée avec B. Aucun gain de temps revendiqué sans ≥5 % stable en chaîne. Un résultat positif isolé n'autorise ni modification du lecteur, ni qualification des masques, caches/graphes, seek, coupe/EOF, ou des chemins Windows/Blackwell.

## Première préparation (hors matériel, historique)

- Diff généré contre `6a7fe551`, `git apply --check` vert ; appliqué seulement sur cinq fichiers recopiés dans `/tmp` pour un contrôle syntaxique C++23 des deux `.cpp` (GCC 16.2.1, en-têtes CUDA 13.5, avertissements Kirari sous `-Werror`). Aucun `.cu` compilé.
- `python3 -B test_alias_bench_tools.py` : cinq tests CPU (plages, tailles, anneau distinct, comparaison vraie, zéros signés, NaN/Inf, couverture et ancrages). `python3 -B alias_oracle.py` : 11 760 configurations × 2, 73 712 204 lectures de lignes et deux témoins négatifs détectés.
- Restent à faire : compilation Release/ptxas, parité et ORT avec les poids du banc, instrumentation GPU et qualification matérielle selon les étapes ci-dessus. Pas de temps/VRAM observés.
