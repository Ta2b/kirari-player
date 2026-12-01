# TemporalFix S1 : N2 tête seule

Le pilote parent parcourt toujours B2 et tête. Ce chemin privé réutilise sa recette TensorRT 11.5 (5/3, FP16 LINEAR), ses deux inspections et ses gardes par appui, mais ne construit que **tête N6 originale et N2**, et ne lance jamais de chrono. Ni le moteur B2, ni la colle du lecteur ne sont modifiés ou exercés. La mauvaise décision combinée N3 demeure inchangée.

**Résultat GPU du 30/11 : garde rouge, témoin reconstruit différent.** `95877` exit1, même runtime et mêmes bindings, mais plan et Inspector N6 différents. N2 série/parallèle est bit à bit identique au N6 historique sur les trois entrées, vérifié sur les fichiers bruts par `audit_n6_drift.py`. Le N6 reconstruit a un PSNR minimal global légèrement meilleur pour les trois entrées, mais dépasse la limite d'erreur maximale sur certains appuis dans chacun des trois cas. Les gardes restent inchangées ; aucune régression visuelle ni performance démontrée par ce seul essai intermédiaire. Preuve `build/chantier-nvidia/tfix-partitions-head-n2-quality-20261130/decision.json`, SHA `1e32830d…`.

Avant tout accès au GPU, le contrôle externe vérifie les empreintes des manifestes CPU et GPU N3, les trois appuis collectifs (mire, first002, first013, six appuis chacun) et les mêmes oracles ORT CPU FP32, les octets des ONNX tête originaux/N2, les données FP16 archivées et l'alignement arithmétique 256 octets des vues N2. La nouvelle parité impose, en plus des gardes historiques contre l'oracle, **zéro mot FP16 différent entre N2 et N6** dans chacun des deux ordonnancements, pour éviter d'accepter un autre arrondi GPU. Le banc conserve des allocations séparées : les vues directes de la colle ne sont pas testées.

Depuis la racine du dépôt, sans GPU :

```bash
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
job="$PWD/reports/tfix-libaji033-20261130/partitions-head-n2"
"$py" -B "$job/test_head_n2.py" -v
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$py" -B "$job/head_n2.py" verify-cpu
```

Contrôle effectué : 5 tests CPU verts ; ORT a reproduit les 3 oracles archivés. Pour chacun, le N2 concaténé et le N6 original sans optimisation ORT ont donné les mêmes 777 600 mots FP32 (2 332 800 au total). Cela ne prédit pas les arrondis TensorRT FP16.

Uniquement après autorisation d'un créneau GPU, dossier neuf et hors de tout autre banc :

```bash
bash "$job/run-quality-under-lock.sh" --local-authorized \
  "$PWD/build/chantier-nvidia/tfix-partitions-head-n2-quality-20261130"
```

Le pilote exige les deux verrous, l'identité du GPU et du runtime, un espace libre ≥1 Gio, et écrit la décision même en cas d'échec. Le futur passage GPU conservera environ 18 Mio de sorties brutes, hors plans et journaux ; **rien de cela n'a été généré par le contrôle CPU**. Si le passage devient vert, évaluer séparément la colle sur la fenêtre entière ; aucun gain ni intégration n'est prouvé ici.

## Reprise au pilote 620.73.04

Le contrôle CPU de `n6-fixed` passe de nouveau. Les plans N6 `ee788dc186f6…`, N2 `a0ecae79d60ba…`, leurs Inspector et les six paires exactes sont authentifiés. Les deux captures temporaires ont été régénérées avec les mêmes manifestes et les mêmes entrées FP16. Le premier accès GPU historique exige toujours le pilote 620.70.06. La reprise sur 620.73.04 a sa propre commande.

Les essais suivants étaient déjà exécutés sur 620.70.06. [Fenêtre complète avec vrai blend et vues directes](../../tfix-window-n2-20261130/README.md), [lecteur cache seul et plan N2 construit localement](../../tfix-window-n2-20261130/candidate/README.md).

- En fenêtre isolée, N2 série gagne 13,71 % puis 16,88 % en p50 contre le vrai N6 stock. Sorties exactes, cache et slots vérifiés. Le plan N2 froid local reproduit également le gain de fenêtre.
- Dans le vrai lecteur, l’ABBA N2 perd 4,12 % en médiane TemporalFix et 5,58 % en p95. Le BAAB gagne 11,15 % et 2,16 %. La garde de 5 % sur les deux métriques échoue à chacun des passages. N6 reste le choix lecteur. Le bras parallèle reste écarté.
- Le passage court informatif est une seule paire Nsight Systems A/B en lecture cache seule, une fois la qualité à nouveau verte. Chercher une différence de recouvrement, d’attente ou d’occupation des streams entre TemporalFix, RIFE et SPAN. La mesure profilée ne sert pas au seuil de promotion. Un bras sans fenêtres steady exploitables, une route différente ou une charge graphique hors garde termine l’essai. [Hypothèse et méthode d’attribution](../../tfix-window-n2-20261130/candidate/NSYS-DIAGNOSTIC.md).

### Prévol et commande hôte

Depuis la racine du dépôt. Le prévol a été exécuté sans GPU, y compris les deux stages lecteur, le plan local et les onze/douze plans de cache.

```bash
job="$PWD/reports/tfix-libaji033-20261130/partitions-head-n2"
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
fixtures=/tmp/kirari-tfix-head-recover.coLb7l/window-fixtures
CUDA_VISIBLE_DEVICES='' "$py" -B "$job/resume_driver.py" "$fixtures" --trace-pair

# Après réservation explicite, qualité seule, sans chrono.
bash "$job/run-resume-under-lock.sh" --local-authorized "$fixtures" "$job/gpu-driver620073-quality"

# Choisir cette commande à la place de la précédente si le créneau inclut la paire diagnostique.
bash "$job/run-resume-under-lock.sh" --local-authorized "$fixtures" "$job/gpu-driver620073-nsys" --trace-pair
```

Le contrôle de qualité accepte uniquement la RTX archivée sous 620.73.04, les plans stock N6 `c7e0a946…` et N2 local `c1ef6334…`, les mêmes quatre plans d’encodeur et blocs, et les deux fenêtres régénérées. Il relance la qualité bit à bit de la vraie fenêtre, direct puis capturé, et l’oracle CPU indépendant à 52 dB, sans ajuster les seuils. La paire facultative exige les deux verrous, la charge limitée au bureau admissible, le chemin TensorRT cache-only, Light fusionné, même SPAN Winograd vertical et même RIFE repris du verdict. Les rapports restent en RAM avec leurs empreintes. La collecte est bornée à 50 s et 128 Mio par fichier, 512 Mio pour les traces. Consulter `decision.json` et `trace-path.json`. Les décisions actuelles sont archivées hors de cette reprise et aucun GPU n’a été invoqué par le prévol.

### Régénérer les données si le scratch disparaît

Le modèle, le clip et les manifestes originaux sont encore disponibles. FFmpeg système 9.1 a produit la capture 002 exacte mais des pixels différents pour 013. La version 9.0.2 mise en cache sur ce poste reproduit exactement les deux manifestes et les six fichiers de la fenêtre complète. Les paquets sont extraits dans un dossier temporaire, sans modifier FFmpeg système.

```bash
repo="$PWD"
work=$(mktemp -d)
codec="$work/ffmpeg"
mkdir "$codec"
packages=/var/cache/pacman/pkg
tar -xf "$packages/ffmpeg-2:9.0.2-5.1-x86_64_v3.pkg.tar.zst" -C "$codec" || exit
for pkg in sndio-1.10.0-1.4-x86_64_v3 libjxl-0.12.0-1.1-x86_64_v3; do
  tar -xf "$packages/$pkg.pkg.tar.zst" -C "$codec" usr/lib || exit
done
cap_py=/home/ta2b/ajp-nvof-venv/bin/python
commands="$repo/tools/bench/span_native/prepare_tfix_block_inputs.py"
for first in 2 13; do
  if [[ $first == 2 ]]; then
    archived="$repo/reports/tfix-s1-b2-conf-capture-first2-20261129.json"
    target=/tmp/kirari-tfix-s1-b2-conf-first2-20261129
  else
    archived="$repo/reports/tfix-s1-conf-capture-first13-20261129.json"
    target=/tmp/kirari-tfix-s1-conf-first13-20261129
  fi
  if [[ -e $target ]]; then
    cmp "$archived" "$target/manifest.json" || exit
    continue
  fi
  mapfile -t pieces < <(jq -r '.pieces[].piece' "$archived")
  args=()
  for piece in "${pieces[@]}"; do args+=(--piece "$piece"); done
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PATH="$codec/usr/bin:$PATH" LD_LIBRARY_PATH="$codec/usr/lib" \
    "$cap_py" -B "$commands" --model "$(jq -r .model "$archived")" \
      --video "$(jq -r .video "$archived")" --first "$first" --threads 2 \
      --out "$work/first$first" --execute "${args[@]}" > "$work/first$first.log" || exit
  cmp "$archived" "$work/first$first/manifest.json" || exit
  mv -T -n -- "$work/first$first" "$target" || exit
done
fixtures="$work/window-fixtures"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  PATH="$codec/usr/bin:$PATH" LD_LIBRARY_PATH="$codec/usr/lib" \
  "$py" -B "$repo/reports/tfix-window-n2-20261130/fixtures.py" "$fixtures" || exit
cmp "$repo/reports/tfix-window-n2-20261130/fixture-manifest.json" "$fixtures/manifest.json"
```
