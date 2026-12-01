# SPAN C64 — fusion C3→gate, puis conv_cat optionnelle

30/11/2026 — **prototype isolé, compilé et étudié CPU uniquement**. Aucun changement de production, aucun GPU, aucun chrono. Cette expérimentation reprend le HALO GLSL et l'épiloque qualifiée CUDA `span_native_gate_cat.cuh`, avec un contrat stock Vulkan explicitement distinct. Formes HWC64 540×960, et odd 13×17. Le premier périmètre applicable est C3→gate dans chaque bloc; la fusion supplémentaire `conv_cat` concerne uniquement le dernier bloc (B8 du Balanced C64). Le Winograd vertical est un autre candidat non mesuré, pas combiné ici.

## L'arrondi est un contrat, pas un détail d'implémentation

`src/gpu/ir/pass_fuse.cpp::try_gate` fusionne déjà la Conv 1×1, Tanh, Add résiduel et Mul dans l'épilogue Vulkan `net_conv_coopmat.glsl`, `RESIDUAL=2`. Mais la Conv **C3** reste un dispatch à part ; sa sortie est écrite FP16 après biais et saturation (`net_tensor.glsl::to_half`). La porte lit donc **ce v16** comme opérande de sa 1×1 et dans le résidu. CUDA natif `span_native16_kernels.cuh::gate`, lui, garde le v32 somme+biais complet pour le résidu, et convertit seulement l'opérande A en FP16; il utilise aussi `tanh.approx.f32`. La variante CUDA qualifiée `gate_cat` utilise en outre une accumulation FP16 (scope `Acc::kF16`). Ces trois distinctions sont réelles, même si un circuit simple ne les expose pas.

| Frontière | Vulkan stock à conserver | Variante native-like distincte |
|---|---|---|
| C3 | `v32 = dot_FP32(C2, W3) + b3` | idem |
| Entrée 1×1 | `v16 = FP16(clamp(v32))` | `FP16(v32)` sans saturation (fixture finie in-range) |
| Contrôle gate | `tanh(clamp(dot_FP32(v16,Wg)+bg,−15,15))` | même GLSL, **pas** approximation PTX CUDA |
| Résidu gate | `(FP32(v16)+FP32(skip)) * contrôle` | `(v32+FP32(skip)) * contrôle` |
| Sortie | saturation puis FP16, Gate16 | saturation puis FP16 |
| Cat final si présent | Gate16 comme 2e source, dot FP32, biais puis FP16 | pas de comparaison CUDA acc16 ; pas de fusion native-like cat dans ce paquet |

Le port **primaire** `gate-stock` conserve l'arrondi C3→FP16, mais le garde dans la mémoire partagée, ne change pas le calcul d'entrée/résidu. `gate-native-like` est un bras de diagnostic séparé, non destiné à remplacer le stock : seulement le choix du résidu et la conversion A diffèrent. `gate-cat-stock` étend la première variante à la concat finale **stock Vulkan FP32**. Nul prétendu bit-exact CUDA. Les nan/inf/dépassements du natif CUDA f16, mécanisme `hit` et repli de session ne sont pas portés ; les fixtures restent finies. Ne pas transformer la garde de qualité Vulkan stricte pour accepter un port de précision différente.

## Ordre et dispositions réellement vérifiés

Modèle stock Balanced `b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c` ; extraction B8 C3 (`/block_8/c3_r/eval_conv/Conv`), att (`/block_8/att_conv/Conv`) et `/conv_cat/Conv`, poids FP16 et biais promus FP32. Les six SHA poids/biais bruts sont dans [`cpu-oracle.json`](cpu-oracle.json). L'ONNX effectivement lu confirme les ports :

```text
B8 C2 ReLU → C3 → v16 → gate 1×1 → tanh
                         └─ Add(B7 gate, v16) → Mul → Gate8
concat HWC256 = [stem conv_1, Gate8, Gate1, B8 C1 ReLU]
concat → conv_cat 1×1 C256→C64
```

`skip` est réellement `/block_7/Mul_output_0`, pas le stem ni C1. Le C3 reçoit `/block_8/act1_1/Relu_output_0`. L'ordre `/Concat_3` — stem, gate du dernier bloc, gate du premier bloc, premier ReLU du dernier bloc — est celui du code CUDA `span_native16.cu` et des poids stock. `oracle.py` refuse tout autre ordre. Tous les tenseurs d'activation du prototype sont **HWC64**, poids C3 `[ky][kx][CI][CO]`, porte `[CI][CO]`, cat `[source][CI][CO]`, biais C3/att/cat concaténés en FP32. Pas d'écriture du contrôle ni du résidu pour un pixel hors image ; zéros de halo complets, bords impairs testés. La sortie cat est une vue séparée ; la réutilisation *in-place* S0 de la voie CUDA dépend de la durée de vie des lignes, ici non qualifiée. Le pipelining par bandes et les consumer halos restent hors périmètre.

[`span_gate_cat.comp`](span_gate_cat.comp) : 128 fils, 4 SG de 32, tuile 16×4 pixels, tous les 64 CO par SG (aucun découpage qui empêcherait la 1×1 de lire tous les canaux). C3 utilise halo double-buffer par CI16 comme `net_conv_coopmat.glsl`; 4 matrices d'accumulation FP32. Les résultats C3+biais passent en shared packed half (deux codes/uint, un propriétaire du mot), puis coopMatLoad comme A de gate. L'épilogue contrôle+skip lit V16 partagé ; en mode V32, C3 acc est conservé et recomposé dans un deuxième scratch float. Cat optionnel réemploie le même shared V16 en Gate16 après que les A de gate sont consommées. Les trois autres sources cat sont chargées dans l'ancien halo, et chaque source est traitée dans l'ordre réel (CI16 croissants), avant biais et FP16. Barrières de sous-groupe entre couples écrire/lire et de groupe entre rechargements partagés. Le shader ne matérialise ni V16 ni Gate16 (si CAT) en VRAM.

| Shared déclaré | Octets |
|---|---:|
| HALO double-buffer 18×6×CI16 | 6 912 |
| scratch 4 matrices 16×16 float | 4 096 |
| tile V16/Gate16 HWC64 | 8 192 |
| total stock gate ou gate-cat | 19 200 |
| supplément V32 natif-like | 4 096 |

Ce sont des tailles déclarées, pas registre/occupation matériels mesurés. Une activation HWC64 540×960 = **66 355 200 octets**; supprimer son écrire+relire C3→gate enlève environ 132,71 Mo **logiques** par bloc, soit ~1,06 Go pour les huit. Le cat final peut omettre une frontière supplémentaire Gate16 si gardée en tuile. Ne pas confondre cette borne de matérialisation avec trafic DRAM, L2 ou débit, ni compter une concat supplémentaire que le Vulkan stock aliasait déjà. Les coûts possibles : plus de registres/phase coopmat, synchronisations, pression shared, huit ou quatre accumulations, moins de parallelisme par canal, et différences de géométrie. Aucun gain présumé.

## Vérifications CPU et oracle indépendant

[`oracle.py`](oracle.py) vérifie le vrai modèle/hashes, et calcule une référence **dense** FP64 C3, matérialise effectivement v16, gate 1×1/skip/tanh, Gate16 et concat à partir de quatre sources, puis cat FP64 et sortie FP16. Une seconde formulation simule l'ordre des paquets CI16 FP32 de C3/gate/cat et l'emplacement des conversions du shader. Les entrées sont de petits motifs périodiques ou activations FP16 synthétiques avec signes selon le vrai port (C2/C1 ReLU positives, skip/stem/gate1 signés). Les classes de voisinage physiques, bords et occurrence exacte couvrent tous pixels sans calcul CPU de 19 G MAC ni énorme dump. Audit direct scalaire `math.fsum` sur coins, centre et 6 canaux, C3 et cat, indépendamment de la matrice dense. Les vrais poids B8 ne signifient pas une activation vidéo capturée.

Trois fixtures par forme (6 CPU PASS, `cpu-oracle.json`, petites sorties odd authentifiées) :

- **control** : C3 et poids dyadiques, gate ±1/0 (biais ±16 après clamp et canaux strictement nuls), contrôle des signes exacts, sortie gate et cat bit-exactes à l'oracle FP64 après stockage dans les deux formes. Ce cas valide les positions/ordre/signes/skip, sans prendre une approximative transco pour une identité mathématique.
- **dyadic non trivial** : vraies sommes dyadiques C3 et logits non triviaux, tanh calculé FP32. Gate stock CPU bit-exacte avec la référence dense FP64 sur 33 177 600 codes, mais cat diffère sur 2 167 codes de seulement un plus petit sous-normal (5,96e−8) : ne pas promettre identité d'ordre mathématique FP32 vs FP64 hors control.
- **actual** : poids stock B8 et cat, synthèse FP16 périodique. Le passage V32→résidu au lieu de V16 donne en 540×960 **9 872 901 / 33 177 600 codes différents**, max 0,00390625, RMS 0,00025444, p99 0,00097656. C'est précisément pourquoi le bras native-like ne doit pas être assimilé au stock Vulkan. Permuter stem et Gate8 dans le cat produit max 5,58789 ; enlever le skip produit max 0,98254 (activation réelle synthétique, contrôle de sensibilité).

| 540×960, vrais poids B8 | max abs | RMS | codes non nuls |
|---|---:|---:|---:|
| Gate stock FP32 vs référence dense FP64 (stockage FP16) | 0,00097656 | 1,6053e−5 | 82 104 |
| Cat stock FP32 vs dense FP64 (stockage FP16) | 0,0019531 | 2,2794e−5 | 101 750 |
| Résidu V32 native-like vs stock V16 | 0,00390625 | 2,5444e−4 | 9 872 901 |

Ces écarts de l'oracle ne sont ni une erreur GPU, ni un verdict vidéo. L'expérience future impose identité même-stock sur **mêmes sorties** GPU avant toute mesure ; le vrai réseau complet garde ses portes existantes.

## Shaders, témoin et futur harnais

[`prepare.py`](prepare.py) compile avec le vrai `glslc -O -Werror --target-env=vulkan1.2` puis valide trois variantes fused + helper assemble ; disassembly trois variantes montre `OpTypeCooperativeMatrixKHR` A/B half, accumulator float. Également six modules GLSL stock issus du **vrai** `net_conv_coopmat_f16.spv` RC11 avec les constantes choisies pour B8 dans l'artefact lecteur `9964f00d…`: C3 TM4/8SG/KC16 HALO, att 1×1 TM1/16SG/KC16 `ACT=Tanh` `RESIDUAL=2`, cat C256→64 TM1/2SG/KC64. Les formes odd/540p et SHA sont épinglés `shader-plan.json`. Tous les modules `spirv-val` passent CPU. Aucun JIT/dispatch GPU effectué.

[`probe.cpp`](probe.cpp) compile/link CPU avec `-Werror`, réutilise Network Vulkan résident (`--help` CPU PASS), UUID RTX, capacité coopmat 16³ f16×f16→f32 et subgroup32, garde WG512/shared 48K pour le vrai témoin. Binaire SHA `2d16ed8a5d502a48d8aebec9534a1c8ed9207efb9330849a153d3a50de354443`. `split-gate` reproduit le stock : V16 C3 puis gate. `split-cat` ajoute `cat_assemble.comp` **pour la qualité uniquement** afin de présenter HWC256 au vrai shader cat ; cette copie est artificielle et ne doit jamais être chronométrée comme stock production, qui utilise l'alias concat. Harnais futur compare split/fused sur les mêmes données, outputs entiers, poison et finitude ; **contrôle exact CPU** et exact GPU split-vs-fused stock préfixés pour chaque fixture (aucun relâchement après résultat). Les écarts à l'oracle CPU réel sont aussi rapportés descriptivement ; ce n'est pas encore une porte vidéo ou une qualification native-like. `run_quality.py` CPU preflight PASS sur 10 modules/hôte/3 fixtures odd ; futur run sous deux locks, cap 90s/arm, stop au premier écart avec scratch conservé, aucune mesure.

```bash
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/fp16/gate-cat"
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
OPENBLAS_NUM_THREADS=1 "$py" "$d/oracle.py" --self-test
python "$d/prepare.py"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers \
  -I/home/ta2b/Documents/AnimeJaNai-AutoHDR/vulkan-headers/include "$d/probe.cpp" -l:libvulkan.so.1 -o "$d/probe"
"$py" "$d/run_quality.py" # CPU SHA, aucun GPU
# Réservation explicite seulement, d'abord gate odd, 6 cas ; pas de chrono :
"$py" "$d/run_quality.py" --local-authorized --out "$d/gpu-gate-odd-20261130"
# `--with-cat` pour contrôle cat (qualité seulement), `--shape both` pour 540p (scratch RAM plus élevé),
# `--native-like` pour une voie précision distincte. Pas d'activation automatique.
```

## Suite discriminante

Qualifier d'abord C3/gate stock sur RTX et comparer à l'alias/tanh réels, puis extrait vrai de C2/skip et B1/B8 (même PTS), sans toucher le réseau ni la garde `net::gate_network(strict=true)`. Si une fusion change le résultat, garder le stock et localiser C3 stockage/gate/épilogue ; distinguer mathématique vs ordre du pilote. Pour une future intégration Vulkan, la fusion doit être une **nouvelle candidate explicite**, pas écraser C3 ou gate; le lowerer et l'alias planner doivent vérifier sole-consumer, formes/layout, fusions existantes, poids packés et version de cache. Seule une boucle complète et mesurée avec le consommateur démontre un gain de service/lecteur. Le cat du dernier bloc est une expérience séparée, sans double compter les écritures déjà aliasées. Ne pas promouvoir le V32 native-like ni le CUDA acc16 implicite, ni supposer que Winograd vertical + fusion cumulent leurs gains. Autres cartes non qualifiées.
