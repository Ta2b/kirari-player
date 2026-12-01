# GMFSS GridNet — ordre CTA spatial inversé du consommateur

**Statut : prototype isolé, non compilé CUDA, non qualifié GPU.** Piste 5 de l'audit libaji 0.33 ; aucune copie de son code, aucun changement de Kirari ni du cache de formes utilisateur. Ne pas reprendre le pipeline K16 précédemment rejeté (gain bloc ~2 % sur Ada).

## Hypothèse et expérience

Le bloc réel head1.1 → head1.3 du GridNet construit sur 6a7fe (SM89, K16 puis K32, CT64, 4 warps, 1 ligne/warp, 3×3, pas 1, NHWC FP16, somme F16). A : forme native enregistrée pour les deux couches. B : même premier noyau, puis même deuxième noyau mais `bx = gridDim.x-1-blockIdx.x`, `by = gridDim.y-1-blockIdx.y`; coordonnées logiques `tx0=bx*32`, `ty0=by*4`. 30×144 CTA pour 960×576, z=1 ; ni transposition, ni nouvelle réduction, ni ordre K/tap/pente/biais changé. Les deux voies utilisent le même stream, les mêmes allocations/adresses et le même nombre de CTA. Aucun flush/attente entre les deux noyaux. `header.py` vérifie un SHA précis de l'en-tête stable et imprime uniquement ce delta + un bool template, jamais dans `src/`. Le test CPU prouve la bijection des tiles, y compris bords et 33/35 px (>1 CTA avec bord impair), pas le calcul GPU.

L'activation de 64 canaux intermédiaire vaut 70 778 880 o (67,5 MiB), supérieure à la L2 annoncée 48 MiB de la RTX 4070 Ti ; seule une tranche récente peut rester chaude, sans garantie de résidence. Commencer par la fin logique peut augmenter les hits L2 sur les derniers tiles produits. **Hypothèse, pas mesure :** CUDA ne garantit pas l'ordre d'affectation des CTA, ni le dernier tile terminé ; les autres lectures/écritures peuvent chasser les activations ; l'adressage inverse peut coûter des registres/instructions, modifier la localité spatiale ou la pression mémoire sans bénéfice. Inverser deux axes donne une inversion linéaire dans l'ordre nominal x-rapide, mais pas du calendrier réel. Le challenger A est déjà le stock qualifié, non un C64 arbitraire. Un futur challenger rayure/z-order serait une autre ablation, pas autorisé par ce test. Le résultat peut réfuter la piste : parité, trafic et latence ci-dessous.

## Prévol CPU, puis compilation au créneau GPU

Le prévol est CPU uniquement. `oracle_crop.py` vérifie par blocs les SHA historiques de l'oracle, des poids du GridNet ONNX et des deux entrées après warp, y compris la cible de chaque lien. Il refuse un fichier manquant ou différent. Si les entrées `/tmp` ont disparu, attendre leur reconstruction par le banc GMFSS de référence. Ne pas substituer d'entrée ni relancer de builder. L'extension n'écrit aucune copie : elle vérifie le code historique puis ne change que `x[:, :, 3:16, 5:24]` en `x[:, :, 3:16, 5:40]` pour `--odd35`. Les modes `--odd19` et `--full` ne modifient pas l'oracle historique. Le plein ne fait pas partie du prévol CPU.

```bash
set -euo pipefail
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
stable=/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
dir="$root/reports/tfix-libaji033-20261130/gmfss-cta-order"
oracle=/tmp/kirari-gmfss-reuse-abba.KKBK3Q/gridnet-oracle-v2
python=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
test "$(git -C "$stable" rev-parse HEAD)" = 6a7fe551b8b9d149272efc0d48335818050f08fb
python3 -B "$dir/test_cpu.py"
"$python" -B "$dir/oracle_crop.py" "$oracle" --preflight
"$python" -B "$dir/test_oracle.py" "$oracle"
```

La comparaison avec l'oracle historique vérifie les mêmes poids, pentes et mots d'entrée sur 19 colonnes, puis les 18 et 17 colonnes communes hors de l'influence du bord droit après une puis deux Conv 3×3. Elle exige aussi un changement au bord dans chaque sortie indépendante (nouveau contexte réel, pas du padding ajouté à l'ancienne sortie). Le crop est recalculé avec padding nul sur son périmètre, ce n'est pas une tranche de la sortie pleine. La source des deux convolutions ORT FP32 est l'ONNX OIHW, distinct du packing CUDA des poids envoyé dans le flux. L'ABI du flux est little-endian : `int32[H,W]`, `float32[pentes]`, poids CUDA `uint32[]` et biais `float32[]` alternés, puis `FP16 NHWC[entrée C128, sortie intermédiaire C64, sortie finale C64]`. Sur 13×35, 455 pixels et 29 120 mots FP16 par sortie ; CTA 2×4×1, bord spatial 3 colonnes × 1 ligne. L'en-tête CUDA borne les charges hors image et les stores aux pixels valides ; le test CPU démontre la couverture des coordonnées, pas l'exécution GPU.

N'exécuter ce qui suit qu'au créneau GPU autorisé, sans autre job GPU (y compris builders TensorRT). Réutiliser les variables ci-dessus dans le même shell. Ne pas dupliquer les flux ni générer de gros logs SASS. Conserver les logs d'une exécution précédente avant de relancer.

```bash
tmp=$(mktemp -d /tmp/kirari-gmfss-cta-order.XXXXXX)
exe="$tmp/cta-sm89"
python3 -B "$dir/header.py" "$stable/src/gpu/cuda/backend/rife_native_kernels.cuh" > "$tmp/rife_native_kernels_remap.cuh"
/opt/cuda/bin/nvcc --version
g++ --version
/opt/cuda/bin/nvcc -std=c++20 -O3 -lineinfo -arch=sm_89 -Xptxas=-v \
  -I"$tmp" -I"$stable/src" "$dir/cta.cu" -o "$exe" 2>&1 | tee "$dir/compile.log"
sha256sum "$dir/cta.cu" "$dir/header.py" "$dir/oracle_crop.py" "$tmp/rife_native_kernels_remap.cuh" \
  "$root/reports/gmfss-gridnet-k16-pipeline-20261129/oracle.py" \
  "$oracle/gridnet.onnx" "$oracle/inputs/warped0_1.f16" "$oracle/inputs/warped1_1.f16" > "$dir/sha256.txt"
/opt/cuda/bin/cuobjdump --dump-sass "$exe" | rg -n 'Function|HMMA|LDGSTS|BAR\.SYNC|S2R|S2UR' > "$dir/sass-key.log"
```

Ptxas : comparer les trois instanciations (K16 forward, K32 forward/inverse), reg/thread, shared dynamique/statique, stack, spill load/store, constant. Témoin historique K16 118, K32 114 registres sur 13.5.37, sans spill ni stack, partagé 18 432 o chaque lancement ; voir [trace GridNet, positions 4–5](../../gmfss-gridnet-k16-pipeline-20261129/timeline-gridnet.csv). Vérifier que le stock nouveau ne dérive pas, que l'inverse ne dépasse pas 128 registres (4 CTA/SM théoriques à 128 threads hors mémoire partagée) et aucun spill/stack. Chercher la différence des coordonnées sans changement des instructions HMMA/barrières ; examiner le SASS complet au besoin en flux par symbole. La ligne `abi=1` de la sonde doit confirmer dimensions, grille, K/CT/R/KH/S, strides, shared, taille/alignement/offsets de `Params` et alias producteur→consommateur. C'est l'ABI du microbanc, pas celle d'un module Kirari. Si échec, stopper.

## Parité et sécurité (avant chronos)

```bash
"$python" -B "$dir/oracle_crop.py" "$oracle" --odd19 | "$exe" | tee "$dir/parity-odd19.log"
"$python" -B "$dir/oracle_crop.py" "$oracle" --odd35 | "$exe" | tee "$dir/parity-odd35.log"
for tool in memcheck racecheck synccheck initcheck; do
  "$python" -B "$dir/oracle_crop.py" "$oracle" --odd35 | compute-sanitizer --tool "$tool" --error-exitcode 9 "$exe" > "$dir/$tool-odd35.log" 2>&1
done
"$python" -B "$dir/oracle_crop.py" "$oracle" --full | "$exe" | tee "$dir/parity-full.log"
"$python" -B "$dir/oracle_crop.py" "$oracle" --full | compute-sanitizer --tool memcheck --error-exitcode 9 "$exe" > "$dir/memcheck-full.log" 2>&1
```

0 mot FP16 différent A/B, aucun NaN/Inf, RMSE relative CPU ≤3 % (garde locale historique, non certification vidéo). Les deux stages doivent passer sur chaque forme, pas uniquement la sortie finale. Deux sorties préremplies avec le motif NaN avant chaque voie, mêmes pointeurs et même stream. `initcheck` seul ne prouve donc pas que chaque pixel a été écrit ; le contrôle fini des deux sorties complète ce point. Les lectures hôte ont lieu après la paire, jamais entre ses kernels. Pas de chronos sur les crops ; si un test, la parité ou un sanitizer échoue, conserver la preuve et arrêter sans changer les seuils. Vérifier les diagnostics des sanitizers même en cas de code retour nul.

## Diagnostic L2 et ABBA

NCU : profiler **uniquement le consommateur** (deuxième et dernier lancement). Éviter le replay application avec flux stdin non rejouable. Le replay kernel et `--cache-control none` gardent le producteur seulement au premier passage ; les autres passages réutilisent le cache du consommateur, donc tout rapport multipasse ne mesure pas l'hypothèse. Utiliser les noms disponibles (`ncu --query-metrics`, vérifier la cible SM89) avec groupes single-pass, au besoin un compteur de secteurs L2 lus, hits L2 et octets DRAM lus séparément sur chaque processus neuf. Exemples de compteurs à vérifier : `lts__t_sectors_op_read.sum`, `lts__t_sectors_op_read_lookup_hit.sum`, `dram__bytes_read.sum`. Ne pas interpréter un rapport dont NCU indique plus d'une passe. Répéter les contre-mesures en ABBA et archiver les logs/export. La réduction d'octets DRAM et le nombre de hits corroborent l'hypothèse ; le taux de hit seul, qui mélange poids et activations, ne la prouve pas. Le mode profile lance une seule paire, sans warm-up entre producteur et consommateur. Pour collecter registres/occupancy/stalls indépendamment (non preuve L2 chaude) utiliser les sections NCU usuelles.

```bash
for metric in lts__t_sectors_op_read.sum lts__t_sectors_op_read_lookup_hit.sum dram__bytes_read.sum; do
  for pair in A0 B0 B1 A1; do
    "$python" -B "$dir/oracle_crop.py" "$oracle" --full | ncu --replay-mode kernel --cache-control none \
      --kernel-name 'regex:conv_kernel' --launch-skip 1 --launch-count 1 --metrics "$metric" \
      --csv "$exe" "--profile=${pair:0:1}" > "$dir/ncu-${metric}-${pair}.csv" 2>&1
  done
done
```

Si profilage interdit ou aucun passage unique possible, diagnostic de cache **inconnu**, aucune promotion sur le seul p50. Puis mesurer hors profileur la paire (pas le consommateur seul : sans producteur voisin, ce serait une autre question). Mesures répétées de régime chaud (100 lancements alternés, puis 8 de chauffe/fenêtre, 24 chronos d'événements CUDA pour chacune : ABBA, BAAB). Les processus NCU neufs sont un diagnostic premier appel ; pas un chronométrage froid non biaisé. Le protocole s'applique sur l'entrée vraie 576×960.

```bash
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used --format=csv > "$dir/telemetry-before.csv"
"$python" -B "$dir/oracle_crop.py" "$oracle" --full | "$exe" --bench | tee "$dir/abba.log"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used --format=csv > "$dir/telemetry-after.csv"
python3 -B "$dir/summarize.py" "$dir/abba.log" | tee "$dir/verdict.log"
```

Porte prospective : **≥5 % p50 et p95 dans chaque cycle, p99 non dégradé dans chaque cycle** (percentiles rang supérieur sur 48 mesures/voie/cycle). Trafic DRAM lu réduit de manière répétable et diagnostic L2 cohérent, pas seulement un taux de hit. Arrêter si un critère échoue ; garder les mesures négatives. Une accélération inférieure à 5 % du bloc ~1,06 ms ne justifie pas de complexité supplémentaire. Si la porte passe, qualification supplémentaire obligatoire : interlayer GridNet réel, propagation des adresses et ordre alterné uniquement aux consommateurs choisis, parité et temps du GridNet entier puis lecture GMFSS seule et combinée (SDR/HDR, seeks, scènes, EOF, cadence), et banc sur OS et SM cibles. Aucun résultat local ne garantit le gain généralisé, surtout pour une activation entière en L2.

Au passage GridNet/lecteur, tenir la route fixe : enregistrer ABI et empreintes exactes du module et des modèles/moteurs, précision des deux couches, choix GridNet et GMFlow, mêmes entrées/PTS et mêmes sorties intermédiaires, y compris un A/A avant A/B s'il y a des splats atomiques. S'inspirer de la [garde même voie](../../gmfss-reuse-same-route-20261129.md) pour figer le moteur ; son banc paire seul ne qualifie pas la fusion. Conserver les gardes natives existantes et leur repli ; si A/A ou A/B diverge, ne pas présenter le résultat comme exact. Pas de patch produit, de changement d'ABI produit ni de calage de garde sur l'essai.

CPU vérifié le 30 novembre 2026 : 4 tests du banc (bijection/couverture, overlays et refus SHA, porte ABBA synthétique) ; contrôle ORT CPU 13×19 (348 176 o) contre 13×35 (454 672 o), intérieur exact et bords recalculés. SHA observé du flux 13×35 : `52c74354c2a11c4279f8b20d7f9a1674aab2af02e4046d082f74b6ef93a68c87`. Blocs de commandes vérifiés par `bash -n`. Aucun CUDA/NVCC, aucun résultat GPU, ptxas ou NCU pour cette variante.
