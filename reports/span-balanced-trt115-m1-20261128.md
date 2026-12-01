# SPAN Balanced — TensorRT 11.5, M1 concat et formats

**État : étude statique uniquement.** Aucune construction, exécution CPU d'oracle, qualification de script,
commande GPU ou extrapolation de temps effectuée dans ce sous-lot. Le pilote expérimental
`tools/bench/span_native/span_concat_m1.py` est préparé mais non exécuté. Attendre une autorisation
explicite et le verrou du GPU avant toute commande de la section protocole.

## Motif attesté avant la recherche

Le modèle est AnimeJaNai Balanced V3.1 SPANF3 b8f64 unshuffle FP16, original SHA256
`b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c`, dérivation fixe
`build/chantier-nvidia/lot0-span-tactics/static.onnx` (SHA256
`c19e468e8e8abcf78516d6e515f61f5aa09438cdbd16479ed76fb786cc4e4a9b`). Ces empreintes proviennent du
manifeste du lot0. La dérivation ne changeait que les dimensions déclarées des E/S.
Le concat réel `/Concat_3` reçoit quatre opérandes C64 dans cet ordre (noms ONNX et code natif concordants) :

| Opérande | TensorRT 11.3 statique 1080p | Forme logique |
|---|---|---|
| `/conv_1/conv_1.1/eval_conv/Conv_output_0` | Reformat, `Origin=CONCAT` | 1×64×540×960 |
| `/block_8/Mul_output_0` | Reformat, `Origin=CONCAT` | 1×64×540×960 |
| `/block_1/Mul_output_0` | Reformat, `Origin=CONCAT` | 1×64×540×960 |
| `/block_8/act1/Relu_output_0` | la convolution Cask c1+Relu écrit déjà dans `/Concat_3_output_0` | 1×64×540×960 |

`/conv_cat/Conv` lit `/Concat_3_output_0` C256 et écrit C64 ; noyau 1×1, stride 1. Il ne s'agit
pas d'une simple mention d'un nom d'entrée : les trois copies ont `Metadata=[ONNX Layer: /Concat_3]`,
`LayerType=Reformat`, `ParameterType=Reformat`, `Origin=CONCAT`, `TacticValue=0x…03ea`, stream 0.
Une quatrième copie, distincte (`Origin=REFORMAT`), relie la sortie de l'unshuffle C12 à la première
convolution. Les deux plans historiques fixes 3/0 et 5/3 ont les mêmes 49 couches déclarées :
27 CaskConvolution, 8 CaskJitConv, 8 NoOp, 4 Reformat, 2 Shuffle ; E/S FP16 kLINEAR NCHW
1×3×1080×1920 → 1×3×2160×3840. Le rapport n'expose pas les strides internes de ces copies :
`Format not available due to dynamic shapes` y figure même après la fixation des E/S. Les tactiques
de convolution suggèrent NHWC, sans attester la disposition physique des sous-régions.

Volumes **logiques**, pas mesurés en DRAM : chaque copie C64 représente 63,28125 Mio d'entrée FP16
à 1080p, trois copies 189,844 Mio, soit 379,688 Mio si chaque octet était lu puis réécrit une fois.
Le C12 initial représente 11,865 Mio d'entrée. À 720p, le rapport 3/0 contient également trois
copies concat de 28,125 Mio chacune et un reformat initial. Le rapport 5/3 de 720p expose 55
`correlation` + 16 `kgen`, zéro Reformat apparent : classer **opaque**, pas « zéro copie ».
On ne peut déduire ni trafic L2/DRAM, ni latence économisable, ni gain total de ces volumes.

Sources :

- `build/chantier-nvidia/lot0-span-tactics/static-{30,53}.layers.json` ; `static-53-build.command`.
- `build/chantier-nvidia/lot0-span-720p-20261128/trt-{3-0,5-3}/layers.json`, manifeste du lot0 720p.
- `src/gpu/cuda/backend/span_native16.cu:446` et `span_native_vertical_cat.cuh`, `docs/span-native16.md` :
  le meilleur adversaire natif lit déjà les quatre tenseurs à leur emplacement producteur et peut garder
  la porte du dernier bloc en mémoire partagée. Comparer à cette voie, pas à une concat CUDA naïve.

Verdict statique : **M1 a un motif réel sur le SPAN 1080p 11.3**, à réattester en 11.5 avant les routes.
Il n'existe pas encore de preuve de *plusieurs* concat avec préfixe commun ; en particulier la présence
d'autres nœuds Concat de calcul de forme ne le prouve pas. L'axe `shared_prefix` pourrait ne rien apporter.
`concat_cop` et `keep_concat` ciblent plus directement la matérialisation observée. Les trois options,
valeurs et défauts sont présentes dans `trt-11.5-candidat/oss-tuner-help.log` :

```text
-concat_elim:shared_prefix=[-1|1|2] -formats:concat_cop=[off|on] -peep:keep_concat=[on|off]
```

`shared_prefix=-1` auto (niveau 2 sur cibles LPDDR) ; 1 queues en place, 2 cascade aussi les producteurs
de préfixe. `concat_cop=off` défaut (on contraint le choix de formats). `keep_concat=on` défaut
évite concat dans peephole si possible. Ne pas tester par cette matrice les hypothèses de padding externe,
les fusions de déconv ou le changement de précision. Aucun poids ni format externe changé.

## Protocole à exécuter plus tard, avec autorisation

Le témoin 11.5 doit être neuf : CLI corrigé 11.5.0.63 (`oss-build/trtexec`), mêmes bibliothèques
isolées, 5/3, batch1, forme statique, entrées/sorties `chw` FP16. Les flags 11.5 `--useCudaGraph` et
`--noDataTransfers` sont des no-op dépréciés : graph ON et pas de DMA sont les défauts, vérifier les logs.
La version 11.3 et son timing cache restent intacts. Archiver la configuration effective, SHA des sources,
plan et CLI, versions, GPU, télémétrie, Inspection détaillée et IO. Réutiliser l'image réelle RGB planaire
FP16 à 3 s de Re:Zero (`lot0-span-abba/input.f16`, SHA256 manifeste
`8c8b55645d1aec50a10d960b8f278f20fe2bfbbdf3ffc3eeef58cca7c41d137f`).

Une fois le verrou accordé, exemple depuis la racine du dépôt (dossier /tmp pour ne pas remplir le disque,
ne pas lancer si un autre procédé détient le GPU) :

```sh
trt115_dir="$PWD/build/chantier-nvidia/trt-11.5-candidat"
export LD_LIBRARY_PATH="$trt115_dir/TensorRT-11.5.0.63/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
flock -x build/chantier-nvidia/rtx.lock \
  /home/ta2b/ajp-nvof-venv/bin/python tools/bench/span_native/span_concat_m1.py \
  --trtexec "$trt115_dir/oss-build/trtexec" \
  --model build/chantier-nvidia/lot0-span-tactics/static.onnx \
  --real build/chantier-nvidia/lot0-span-abba/input.f16 \
  --out /tmp/kirari-span-m1-1080-fast --height 1080
```

Retirer le `flock` uniquement si le parent détient déjà exactement ce verrou ; ne pas tenter de le reprendre.
Le pilote construit et inspecte le témoin ; **si aucune concat n'est attestée, il s'arrête**. Si 5/3 est
opaque ou ne publie pas le motif, ne pas lancer M1 automatiquement. Une expérience 3/0 séparée, même
version et même recette, est possible seulement si son Inspector rend les copies visibles ; comparer son
meilleur challenger au meilleur vrai témoin TRT, jamais seulement à un preset moins rapide. Le pilote
préparé accepte `--builder-level 3 --tiling-level 0`, avec nouveau dossier.

Le pilote fixe une mire RGB [0,1] (traits 1 px, aplats sombres, rampes, isoluma rouge/vert, couleurs) et une
image réelle, oracle ORT CPU FP32 du modèle promu avec **la même entrée exactement arrondie en FP16**.
Seuil SPAN historique 55 dB à crête 1, ici exigé par canal RGB, par mire entière et sans NaN/Inf. La
relative garde Kirari est également appliquée : chute ≤0,5 dB par canal, augmentation max/p99 ≤10 %
avec planchers déjà utilisés .002/.0002 ; le script ne baisse ni l'une ni l'autre porte. Archiver l'écart
bit à bit au témoin, les limites et l'image sortie. Une sortie hors seuil, même si conforme au filtre
interne L∞ du tuner, interdit le chrono indépendant. Le filtre interne et la présélection du tuner ne
remplacent pas la mesure indépendante, et les deux entrées ne constituent pas une qualification temporelle.

Recherche **fast** : 5 routes attendues, dont celle des défauts ; délai borné, sauvegarde des plans et
résultats. Examiner chaque plan écrit et son actualité (tactiques, copies/origines/dimensions/layouts, contrat
de binding identique). Une différence de représentation Cask→kgen/correlation sans nouveau détail
observable ne compte pas comme suppression de copie. Aucun changement de copie et aucun gain >5 % en
présélection ⇒ arrêt. Tout candidat admissible est présélectionné avec la vraie entrée et 100 échantillons ;
le meilleur candidat est comparé au témoin par trois ABBA, 300 lancements par passage, chauffe 1000 ms,
GPU seulement, p50/p95/p99 et télémétrie. Aucun résultat n'est promu automatiquement : la décision est un
écart de p50 qui dépasse deux fois l'étendue maximale, même signe dans les trois ABBA, queues compatibles,
et surtout comparaison indépendante au CUDA Winograd vertical réellement retenu.

Extension **full 12 combinaisons** : seulement si les cinq routes ont été étudiées, au moins une copie
diffère de façon observable ou si un gain ABBA p50 est robuste sans régression de queues. Le pilote demande
un `--prior` identique, réutilise le témoin et l'identité des cinq plans, copie leurs résultats dans un
nouveau répertoire et transmet `--continue` au CLI (documenté). Si la reprise ne conserve pas les plans ou
refuse le changement de mode Fast→Full, arrêter et inspecter la cause ; ne pas annoncer sept nouvelles
constructions sans preuve. Exemple : reprendre exactement la commande, ajouter
`--search full --prior /tmp/kirari-span-m1-1080-fast`, choisir `--out /tmp/kirari-span-m1-1080-full`.

Si et seulement si la piste reste utile à 1080p, 720p répète la même méthode, avec la vraie entrée
`lot0-span-720p-20261128/input.f16` et une dérivation statique du **modèle original** : ne pas retoucher les
dimensions du fichier 1080p après coup sans vérifier les dimensions internes. La dérivation de référence
existante `span-tactics.sh` fixe les E/S avec ONNX ; utiliser [1,3,720,1280] et [1,3,1440,2560], vérifier
le modèle et son empreinte, puis `--height 720`. Le benchmark historique vertical CUDA 4,509 ms contre TRT
3/0 7,281 ms à 720p n'est pas une cible 11.5 directe : refaire le témoin versionné et la comparaison dans
la même nouvelle campagne. En 1080p la lecture SPAN native est également déjà meilleure que le chemin TRT
isolé (référence d'ablation réelle `lot3-ablation-span-trt-20261128`, 153,52 contre 130,50 visibles/s dans
la recette DRBA+TFix). Un gain marginal interne n'inverse pas nécessairement ces résultats.

## Si la matérialisation 11.5 n'est pas démontrée

Alternative CPU/ONNX à développer seulement si la piste est demandée : extraire la vraie frontière de
bloc final, pas des convolutions arbitraires. Entrées activations réelles C64 à 540×960 : sortie conv_1,
sortie block_1, sortie block_7. Garder **tout block_8** (ses c1/c2/c3/gate et premier ReLU), les quatre
opérandes concat exactes et `/conv_cat/Conv`, puis comparer la sortie C64 à ce consommateur réel. Variante
avec tail `to_pixel` pour couvrir le débouché pixel-shuffle du lecteur ; les trois entrées sont prélevées
du SPAN source par ORT CPU, consigner leurs strides et arrondis. Même graphe de calcul pour le témoin et
le candidat ; le sous-graphe réaliste expose l'effet des copies à cette frontière sans recalculer
les blocs 1–7. Le chemin CUDA natif `gate_cat` et le chemin sans fusion existent déjà ; ne pas comparer
un challenger optimisé à une concat naïve qui ne serait pas utilisée dans le produit.

Pour réfuter l'hypothèse M1 si Inspector et latence divergent, prendre une courte trace Nsight Systems des
copies et du consommateur `/conv_cat/Conv`, puis une mesure ciblée de L2/DRAM et des layouts réels ; la
décision reste en ABBA non profilé. Il est possible que le chemin 11.5 ait déjà éliminé ou redistribué les
copies, ou que leur prix soit amorti et que le coût dominant réside dans les convolutions C64. L'absence
de motif ou de changement de trafic clôt M1 sur cette forme ; elle ne démontre aucune victoire générale.

L'étape suivante, uniquement si le meilleur TRT gagne face au meilleur natif et conserve la qualité, est
la qualification du consommateur puis du lecteur complet (mêmes PTS, plans/caches isolés, vraie cadence
165/120 Hz, ABBA, VRAM, coupes/seek et contours). Aucun changement produit, aucun choix par défaut proposé.
