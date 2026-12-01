# DRBA 4K 11.5.0.63 — expérimentation compacte privée

Ne pas lancer sans créneau GPU explicite et verrou de campagne externe. Aucun plan ni seed 11.3 ne doit être copié dans le runtime/cache 11.5. Le vrai modèle fixe est `33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648`, deux entrées FP16 NCHW `[1,7,2176,3840]`, sortie `[1,3,2176,3840]`. Le constructeur doit être celui du nouveau `.deb` authentifié et les ressources TRT/NVRTC officielles 11.5/CUDA13.5 doivent être dans le même runtime privé.

Les helpers `mire` et `inspect` sont déjà compilés avec succès, CPU seulement ; pour les reprendre :

```sh
out=/tmp/kirari-drba4k-115-runbook
stable=/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
sdk=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63
g++ -O3 -std=c++23 -ffp-contract=off -I "$stable/src" "$out/mire.cpp" "$stable/src/kernels/ref/half.cpp" -o "$out/mire"
g++ -O2 -std=c++23 -Wall -Wextra -Werror -isystem "$sdk/include" -isystem /opt/cuda/targets/x86_64-linux/include \
    "$out/inspect.cpp" -L "$sdk/lib" -lnvinfer -o "$out/inspect"
```

Le SHA des quatre entrées générées par `mire` est exactement celui des preuves historiques `synth-{0,1}/metrics.json`. Le venv ORT actuel est 1.31.0 comme le témoin. `inspect` vérifie les trois liaisons, type/rang/disposition statique, version runtime 110500/b63 et taille avant d'écrire le vrai Inspector contextualisé. Aucun GPU n'a été déclenché ici.

```sh
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
runtime=/CHEMIN/PRIVE/RUNTIME-11.5.0.63
sha=EMPREINTE_EPINGLEE_DU_CONSTRUCTEUR_OFFICIEL
work=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/drba4k-115-raw-compact-a
base=(--trtexec "$runtime/trtexec" --runtime-dir "$runtime" --builder-sha "$sha" \
      --work "$work" --model /tmp/kirari-drba4k-prewarm-20261129/model.onnx \
      --inspector "$out/inspect" --mire "$out/mire")
"$py" "$out/qualify.py" build "${base[@]}"     # répertoire neuf seulement, deux passes, plan ≤24 Mo
"$py" "$out/qualify.py" qualify "${base[@]}"   # triplet ORT archivé + deux mires CPU régénérées
```

La phase build limite chaque processus enfant à 64 Mio/fichier, fait le premier passage sans `--saveEngine`, exige le timing cache et les rapports détaillés identiques entre préchauffage et sérialisation (3/0). Aucun certificat d'Inspector ou de sorties 11.3 n'est accepté pour 11.5. La phase qualify vérifie les SHA de l'oracle et des entrées ; le seuil prospectif est la garde historique `candidate_eligible` : ≥50 dB, par canal/perte ≤0,5 dB, erreurs max/p99 bornées relativement. Les résultats sont comparés au témoin certifié (83,573 dB réel, mires 57,144 et 68,731 dB). Les sorties de la variante sont conservées ; les copies de fichiers d'entrée sont retirées après vérification. Prévoir ≥1 Gio libre et ne pas placer le travail sur `/tmp` presque saturé.

Si cette paire de passes est verte, répéter dans un **second** dossier vide avec `--work ...-b`. Exiger les mêmes rapports réels et les SHA de sortie si l'objectif est un certificat exact déterministe, sinon ne pas promouvoir une garde exacte. Si les deux passent numériquement mais donnent des tactiques différentes, conserver les deux artefacts et choisir une expérience de reproductibilité via seed **11.5 natif** ; ne pas sélectionner la meilleure a posteriori sans garde prédéfinie.

Ensuite seulement, ABBA 11.3 compact vs nouveau compact 11.5, chacun avec son propre runtime/trtexec et même entrée/forme. Utiliser `--loadEngine`, `--loadInputs` des deux vrais fichiers, `--useCudaGraph --warmUp=1000 --duration=0 --iterations=100 --exportTimes=...`, sans copies ni diagnostics dans le chrono. Porte proposée : p50/p95 11.5 ≤ 1,05 × témoin par cycle, aucune perte p99 répétée >5 %, même contrat mémoire (une mesure du 11.3 connu 6,703 ms p50, 7,875 ms p95 ne remplace pas le rôle A actuel). Inspecter VRAM, première présentation et cadence réelle du lecteur. Seulement après qualification d'une vraie recette 11.5, attribuer ses propres identités/cache/timing/Inspector/mires et vérifier l'activation réelle du module, import et cache seul ; ne jamais réécrire le certificat 11.3.
