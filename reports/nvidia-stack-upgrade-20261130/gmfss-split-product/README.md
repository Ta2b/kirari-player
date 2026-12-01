# GMFSS : préparation du premier démarrage sans fusion entière

Base immuable : RC11 `fb6b1b58d4d3054904bbaff3ec60e23b322b2168`. Le checkout RC11 et le code produit racine sont inchangés. Aucun GPU lancé par l'agent de préparation.

## Preuves et obstacle

- IFNet TRT 11.5 stock (3/0, `--noCompilationCache`) + GridNet CUDA fixe, sommes FP32, garde de deux vraies paires : **vert** (PSNR RGB 84,74–85,41 dB), rapport `../gmfss-ifnet-gridnet-split/graphics-diagnostic-20261130-expanded-context-v2`. Plan IFNet 118 940 004 octets, 104 étages Inspector, 15 reformats. Deux froids ont montré des signatures contextualisées différentes, donc ne pas imposer le SHA unique d'un plan comme mécanisme de disponibilité.
- Oracle synthétique autonome `generate_oracle.py` : 9 entrées dyadiques FP16 déterministes, trois zones de mouvement et caractéristiques, bords inclus, aucun contenu vidéo. ORT CPU FP32 intégral 26 542 080 octets, SHA `9792ec509781329280af30ffe816d0a04fe82db88269c2de6ac52dfd29f6153c`. Deflate brut exact 5 824 371 octets, SHA `39f24411e28d4423d0d651f8ba25fba28a729b406893749a1f3009910992c135`. Tous les SHA d'entrée sont archivés.
- Témoin 11.3 sur la fixture préfixée : **rouge** au floor 73 dB (69,70 / 71,90 / 69,54, max 0,0038958788, p99 0,00068965554). `calibration-sparse-v1/reference113-gate.json`. Le challenge distinct rejoue exactement ces octets et ces métriques, sans recalibrer ni changer la fixture. Le floor absolu demeure 73 dB, perte relative 0,25 dB, max/p99 au plus 1,10× le témoin. Le candidat stock 11.5 améliore PSNR à 80,99–81,73 dB et p99 à ~0,0001885 mais **rouge** au maximum 0,0052858 > 0,0042855. Aucune promotion.
- Localisation indépendante `localize-analysis-sparse-v1/localization.json` : découpe ORT FP32 bit-identique à l'oracle complet ; pic IFNet TRT 0,025548, final 0,005616. Au même pixel final, effets signés frontier FP16 +0,0000183, IFNet −0,0056864, GridNet CUDA +0,0000519. GridNet avec mid oracle max ~0,000480 ; répétition native bit-identique. Cause principale IFNet, pas GridNet.

## Variantes IFNet précises

`precise_ifnet.py` dérive et audite les ONNX exacts, entrée/sortie FP16 CHW, mêmes poids et graphes de base. Aucun changement des seuils. `--noTF32` à chaque construction diagnostique, même audit contextualisé ; les types de poids/tensors exposés sont vérifiés, aucune affirmation d'accumulation non exposée.

| Variante | Dérivé | Calcul | CPU IFNet vs oracle FP32 (descriptif) |
|---|---|---|---|
| full-f32 | 21,35 Mo, SHA `796bcaf9…` | FP32 entier, 4 casts de frontière | sortie bit-identique à oracle arrondi F16 ; max 0,0002441 |
| nonconv-f32 | 10,75 Mo, SHA `dbdaef15…` | 44 Conv/ConvTranspose F16, autres nœuds FP32, 92 casts ajoutés | max 0,0002556, PSNR ~100,5–101 dB |
| flow-f32 | 10,74 Mo, SHA `229ac937…` | les quatre tours Conv/LeakyReLU/résidus restent F16 (148 nœuds), flot/grilles/warps/Resize/PixelShuffle/mélange FP32, seulement 12 casts (8 tours + 4 I/O) | max 0,004128 mid ; conséquence CPU sur GridNet FP32 complet max 0,000579, p99 0,00001079 |

CPU EP peut promouvoir les Conv F16 en F32 : les mesures mixtes CPU ne prouvent ni la qualité ni le coût GPU. Shape inference stricte confirme les 44 convolutions, valeurs de poids identiques, dtypes et casts explicites, et pour flow-f32 les 148 nœuds du bloc F16. Le nonconv a dépassé le plafond plan de 192 Mio (`precise-nonconv-gpu-v1`, SIGXFSZ, poids annoncés 227 078 272 octets). `--expanded-plan-diagnostic` ne change que la borne en RAM (384 Mio, preuve de refus précédente obligatoire), aucune optimisation par sélection de résultat. La variante flow-f32 est plus crédible pour garder les fusions des tours que nonconv-f32 ; un seul plan par variante, challenge synthétique d'abord, deux paires réelles ensuite seulement si vert.

## Patch initial stock fail-closed (historique, pas produit)

`candidate-fail-closed.patch` est une préparation structurelle, **non activée** : `git apply --check` sur RC11 exact passe, les deux ressources `gmfss_split_oracle.deflate` et `gmfss_split_bounds.h` sont volontairement absentes du dossier sources de l'overlay. La dérivation candidate actuelle est celle de l'IFNet stock rouge : ne jamais l'activer ; remplacer SHA/manifeste/recette par la variante précise gagnante, puis revalider.

La modification réutilise `GmfssFusedEngine::enqueue_native` et `GmfssNativeNet` plutôt que créer un moteur parallèle : les neuf entrées et la sortie FP16 restent identiques, ordre canonique quand le monolithe n'est pas chargé, `direct()` distingue IFNet TRT+GridNet fixe du CUDA direct. Pas de splats packés, autotune, choix de mélange, IFNet CUDA ni variantes de queue ; sommes FP32 fixes identiques à la sonde. L'ancienne fusion entière est seulement le repli, cache et certificat historiques intacts. Le fallback app existant revient à RIFE en cas d'indisponibilité et ne relance jamais après annulation/perte de contexte. Le cache seul reste interdit au constructeur ; pas d'import d'un plan externe pour la nouvelle recette ; cache de timings non utilisé, verrou GPU partagé conservé, une construction locale limitée à 4 min. L'identité de cache distingue la recette et la dérivation ; l'artefact retient le SHA exact du plan qui a passé la garde et le revalide au chargement.

La garde C++ ne dépend pas de TRT entier : le dessin neuf et l'oracle FP32 complet sont reproduits et authentifiés, toute sortie non finie, hors [0,1], perte PSNR, pic ou p99 excédant le comparateur sont refusés avant la publication du plan puis sur reprise du cache. L'Inspector du moteur contextualisé est journalisé (SHA informatif), contrat source/bindings validé. Compilation à blanc des sept TU C++ (-Werror) réussie, `guard_cpu.cpp` compilé et exécuté sans GPU : neuf SHA d'entrée et oracle plein exacts, oracle arrondi accepté, pic isolé et NaN refusés. Le test CPU utilise les bornes préexistantes du challenge rouge à seule fin de tester le calcul de garde, ce n'est pas un certificat d'admission produit.

### Ressources, risque et prochain test

- Sonde stock : GridNet workspace 353 894 400 octets (~337,5 Mio), activation TRT ~64,3 Mio et poids annoncés ~112,2 Mio. La garde ajoute temporairement 252 149 762 octets d'entrées GPU (~240,5 Mio), sortie 13 271 040 (~12,7 Mio) et mid ~3,2 Mio, plus poids/allocations CUDA non mesurés. Pic hôte au moins oracle 26,54 Mo + plus grand input ~74 Mo ou erreurs 26,54 Mo + sortie 13,27 Mo ; lecture du plan potentiellement en plus. Ce sont bornes partielles, mesurer la VRAM du lecteur et les échéances, notamment en présence de la paire GMFlow.
- Prévoir la garde en première ouverture et à chaque reprise cache dans la proposition (deux chargements séquentiels du GridNet, diagnostic avant publication puis moteur réel). L'optimiser ensuite seulement si coût observé : conserver l'engine déjà validé pendant l'appel d'artefact demanderait de nouvelles durées de vie/cache, non nécessaires pour cette preuve.
- Le certificat final doit contenir une ressource reproductible référencée par SHA, pas un plan NVIDIA ni données vidéo. Le choix CMake proposé lie le deflate dans `.rodata` avec `.incbin` et check SHA exact ; sur Linux x86_64 seulement. Ajouter les données et bornes qualifiées aux entrées suivies de l'empreinte module, et vérifier une vraie reconstruction contrôlée. Aucun fichier de certificat admissible tant que le challenge est rouge.
- Les transformations précises Python restent hors production. Deux voies d'intégration : (1) port ciblé raw-protobuf C++ sur la source authentifiée pour reproduire la variante et éviter duplication de poids (préféré si coût raisonnable) ; (2) embarquer le dérivé exact généré hors-ligne, authenticité et empreinte incluses, +~10,7 Mo pour flow/nonconv ou 21,35 Mo full-f32 avant compression. Aucun `onnxruntime`/Python ajouté au lecteur. La qualification du plan réel, du cache froid/chaud, de l'annulation/refus et de la lecture combinée reste nécessaire après entrée d'une variante verte.

## 07:12 — candidat flow-f32 compilé et refusé au deuxième froid

Le premier build diagnostique `precise-flow-gpu-v1` est 3/3 vert : plan 158 328 796 octets ; synthetic
81,03 / 81,69 / 81,31 dB, max 0,003593 < 0,00428547 ; historiques 84,82–85,50 dB. Le nonconv-f32
`precise-nonconv-expanded-v1` est également 3/3 vert une fois (synthetic max 0,00319463) mais plan
228 760 108 octets, supérieur au cap flow-f32 de 192 Mio. Ces témoins ne prouvent pas la reproductibilité.

Le transformateur C++ autonome reproduit exactement flow-f32 **10 737 330 octets SHA
229ac9375c7228ea6bee9cb75412e0a6619ab2a6889745b91ec5ef8ef95b739b**, sans poids ni dépendance additionnels.
`candidate-flow115-experimental.patch` (18 fichiers ; `git apply --check` RC11 vert) l'intègre réellement à
la dérivation du lecteur, avec identité distincte, `--noTF32`, garde synthétique préfigée et option CMake
`KIRARI_EXPERIMENTAL_GMFSS_SPLIT115=OFF` par défaut. Pour le diagnostic, passer explicitement
`KIRARI_GMFSS_SPLIT_ORACLE` vers l'oracle authentifié `oracle-sparse-v1/oracle.deflate`.
La garde seule décide, jamais l'empreinte d'un Inspector. La ressource est synthétique, pas une vidéo
ni un plan TensorRT.

`relink_candidate.py 3` recompile 33 TU touchées ou dépendantes des headers selon le graphe exact
`ninja -t deps`, d'après les flags CMake Release (-O3 -DNDEBUG -Werror), et relie séparément les
archives prepare/app, le module, le lecteur et les tests CPU. Base RC11 et build historique intacts ;
aucun nouveau CUDA compilé (archive CUDA ptxas inchangée). Résultats :

- module `build/chantier-nvidia/upgrade-11.5-20261130/gmfss-flow-product-relink/src/gpu/cuda/backend/kirari_backend_tensorrt.so`,
  SHA `557a22b7196665a1eef3b8816bdafa3d57b8a09bc34c09743ec42c5cdf704b89` ;
- lecteur même dossier `src/app/kirari`, SHA `3e7b5034fb5a717f0df0b7cc0bef015073074b7e730a24cc7257a3694a78c0f7` ;
- Catch2 : 6 tests certifiés/55 assertions et 8 GMFSS/249 assertions verts ;
- `reader_candidate.py` stage deux lecteurs identiques, seul le stage chaud omet trtexec, profil/paramètres
  privés, garde grade/TemporalFix/SPAN off, ×2 1080p exact. Les deux plans de la paire qualifiés sont
  clonés Btrfs ; **aucun plan de fusion** n'est semé. Le test est un froid de fusion, pas une paire à froid.

Le premier lancement v1 en bac isolé a refusé l'accès SDL/pilote, sans aucun calcul. Le vrai froid v2
sur la RTX a généré le nouvel IFNet et échoué la garde produit : RGB 81,000 / 81,844 / 81,346 dB,
max **0,00437552** > 0,00428547, p99 0,000187069. Le candidat est donc **rouge reproductibilité à froid**.
Il n'a pas publié de plan IFNet ; repli historique indisponible puis RIFE tenté ; arrêt ciblé du lecteur
pendant la préparation RIFE, aucun enfant resté. Preuves `build/chantier-nvidia/upgrade-11.5-20261130/gmfss-flow-reader-v2/cold.log`,
`cold.command.json`, `cold.gpu.tsv`, profil privé. Pas de phase chaude split ni de promotion.

Prochain test décidé avant résultats : deuxième construction indépendante nonconv-f32 avec cap384
diagnostique, mêmes trois comparaisons strictes, aucune sélection arbitraire de tactiques ni seuils relâchés.
Si la deuxième nonconv passe, privilégier la précision avant la taille et qualifier à nouveau au vrai lecteur.
Si elle échoue, essayer le full-f32, témoin maximal avant nouveau compromis. Les trois graphes sont désormais
reproductibles sans ONNX Python au runtime : `nonconv_transform_cpp.cpp` produit exactement
10 749 750 octets SHA `dbdaef15d3b1809d35bd0c153b929acdbb0dd2b7551d030406afdfda1e3c0fde` (nonconv),
et 21 349 139 octets SHA `796bcaf98e0d3fa5b0cff301c45420a1449aeab470f10439867b617d3fd57863` (full).
Le banc isolé `benchmark_split.cpp` est compilé et prêt pour un plan admis : mêmes neuf entrées, flux CUDA
unique non bloquant, 8 échauffements/20 événements, médiane/p95, deltas VRAM avant/après, sortie réelle à
comparer à l'oracle. Comparer en ABBA sur la même RTX au monolithe certifié 11.5 ; pas de timing avant qualité.

## 07:32 — nonconv autonome, goulet GridNet identifié et combo14

Le deuxième build indépendant nonconv (`precise-nonconv-expanded-independent-v2`) est 3/3 vert,
228 746 932 octets, synthetic max 0,003286898. Les tactiques sont donc réellement différentes du
premier plan 228 760 108 octets, sans imposer leur hash. La recette avec cap384 Mio reste identique.
Le C++ produit `candidate-nonconv/src/prepare/gmfss_nonconv_precision.cpp` reproduit le SHA exact du
graphe et refuse une source modifiée d'un octet (`product_precision_check.cpp`).
`candidate-nonconv115-guard-receipt.patch` (SHA 6726dba53682fad579425ea3e0b9c673ab67055eecdbe2ca6c109e3fd4305edd)
journalise aussi les métrices positives ; `relink_nonconv.py` recompile sept TU C++ et quatre liens,
sans nouveau noyau. Modules, tests et base RC11 inchangée sauf fichiers isolés.

Le vrai froid fusion + chaud cache seul lecteur `build/chantier-nvidia/upgrade-11.5-20261130/gmfss-nonconv-reader-v1`
est 9/9 invariants chacun, même plan IFNet local 228 763 620 octets SHA
`f7243a3ab34b17c7dc3789df97e61a7d0c70cb8f019266b56d9e28017f8e5b8e`, garde 80,978/81,882/81,470 dB,
max 0,00319463, p99 0,000186116 ; 78,9s préparation fusion. Pas de constructeur à chaud, ni monolithe,
ni plan externe, ni changement du cache. **Performance insuffisante** : fusion 55,7/54,5ms en lecture.

Le banc exact `nonconv-product-fusion-abba-v1` confirme qualité indépendante et Inspector réel avant
mesure, ABBA monolithe 28,55/29,21ms contre split fixe 54,11/52,92ms : **IFNet TRT 2,42/2,50ms**,
GridNet CUDA fixe FP32 51,46/50,53ms. Le problème est le GridNet (formes fixes + sommes), pas TensorRT.
Le monolithe n'est qu'un témoin de ce banc, pas une dépendance du split produit.

`grid-hints-v1` réutilise les 66 formes historiques, SHA exact
`4732f89f606da377cfa4eafbebd3cb410e7cef677e9b71df8135df16cb000c31`, 72 mesures ciblées, 0 rejet,
66 restaurées, workspace 353 894 400 octets. Le réglage production tout-F16 est rouge au plancher
synthétique (69,72/72,34/66,02dB) malgré deux paires réelles vertes ; pas de suppression de cette garde.
Tout mixte/tête FP32 passe toutes les trois et réduit la fusion à 28,68ms.

Ablation préfixée `grid-ablation-v1` : la ligne 0 F16 seule est rouge synthétique, lignes 1, 2
et queue F16 seules passent. Leur combinaison, **combo14**, reste 3/3 verte :

| Route | Synth R/G/B dB | Synth max | Fusion médiane diagnostique |
|---|---|---:|---:|
| Tout mixte, tête FP32 | 80,53/75,99/76,54 | 0,00319463 | 28,76 / 29,95 ms (ABBA) |
| Ligne0 mixte, lignes1/2 F16, queue F16/tête FP32 et composée | 81,55/80,16/80,33 | 0,00348473 | 22,70 / 22,62 ms (ABBA) |

Combo14 rend aussi 82,94–83,32dB sur les deux paires réelles, max 0,001031/0,001087, p99 synth
0,00025424. C'est ~22,7% de gain sur le mixte et un candidat réel au lecteur. Le bureau actif
empêche une qualification définitive de cadence/puissance. Aucun nouveau noyau ; toutes les formes
ont exactement reproduit leur reçu local.

Le patch expérimental combo14 `candidate-gridfast115-experimental.patch` conserve octet pour octet
le prepare nonconv et sa clé IFNet ; nouvelle identité d'artefact GridNet `ifnet115-nonconv-f32-grid-combo14-hints-v1-`
avec le SHA du plan après garde, 66 formes locales embarquées versionnées et vérifiées. Le driver ABI
CUDA 13050 est requis pour la route rapide ; autre pilote ou garde rapide négative => tentative
du GridNet fixe FP32 avant publication, puis repli historique si lui aussi refuse. Le moteur combo14
effectivement renvoyé au lecteur repasse sa garde autonome après drainage de la zone d'activation,
puis jette les graphes temporaires avant la lecture. Un refus final ne peut pas renvoyer une route
incohérente avec la clé. La valeur de production de l'option CMake reste OFF.
`relink_gridfast.py` recompile six TU C++ (dépendants réels du header), relie module et lecteur,
module SHA `19171fde9e6f60a9a4ef667e4138cb7791605ebe3dc23225a68eb3242457e7d7`,
lecteur identique au relink nonconv `9e6a5ce8bf351c754af3923bce110493b2e46c18272ee2fbbbdf5e6ce7a5cfdd`.
`grid_recipe_cpu.cpp` vérifie le SHA/roundtrip des 66 formes et la clé d'artefact sans GPU.
Première ouverture combo14 et reprise cache seul restent à valider sur ce module, puis vrai froid de
toutes dépendances RAM vierges (`reader_gridfast_fullcold.py`, 720s, aucun plan semé).

## 07:51 — cascade par plan, sans tirage opportuniste

Le premier vrai froid combo14 (`gmfss-gridfast-reader-v1`) a correctement refusé un autre plan IFNet :
81,471/79,982/80,042dB, p99 0,000258565 mais max **0,0048638** > 0,00428547. Le runner
a interrompu pendant le repli fixe ; le plan rejeté n'existe plus et n'a jamais été publié.
Ce résultat interdit toute promotion directe du seul combo14. Ne pas tirer un autre plan pour le faire passer.
En revanche le plan indépendant nonconv v2 déjà présent en RAM (SHA 82a2f03b1e5e9fd4ac81793b0cc8a3be5bdc3e56cd524ab2375fa35496028c5a)
rejoue combo14 3/3 vert sans constructeur (`grid-ladder-plan-v2`). Le comportement dépend donc du plan.

Recette candidat suivante `candidate-grid-ladder115-v2-experimental.patch`
(SHA `6642568f3ac4da0fac4d0bfc955b3ded14e63c6d25d8a6cf759c74ae40c90ab5`) :
pour un **unique** plan IFNet, tenter dans un ordre immuable combo14, tout mixte/tête FP32, fixe FP32.
Chacun doit passer la même garde ; aucune sélection d'Inspector ni seuil adapté au candidat.
Les trois identités d'artefact distinctes incluent le SHA du plan, tandis que sa recette de construction,
son cache et son digest ONNX restent identiques. Le repli fixe désactive même son indicateur de queue
composée dès l'essai prépublication, exactement comme au chargement. Le moteur réellement chargé repasse
la garde quel que soit son mode, après drainage de sa zone d'activation ; aucun artefact de recette
différente n'est renvoyé. Le pilote 13050 est l'ABI CUDA retournée par `cudaDriverGetVersion` et non
un numéro de patch NVIDIA ; le périmètre matériel testé reste 620.70.06/RTX 4070 Ti/Linux.

Relinks CPU `relink_grid_ladder.py` (6 TU + 2 liens), puis `relink_grid_ladder_delta.py` (1 TU)
avec base RC11 intacte ; module final SHA `c943d9f00a26c5f037bca1145f0b56cb1964ffddcd754eea8a7718a3687af670`.
`grid_ladder_cpu.cpp` valide les trois tags sans recouvrement ; `guard_cpu_ladder.cpp` vérifie neuf
entrées, oracle exact, positif, pic isolé et NaN. Aucun noyau modifié ; archives CUDA déjà inspectées réutilisées.
`reader_grid_ladder_candidate.py` prépare un vrai froid fusion et reprise chaud cache seul en
RAM privée (paire seule semée), laisse toute la cascade se dérouler puis exige garde du moteur
réellement chargé et même route lors des deux ouvertures. Le vrai froid intégral reste
`reader_grid_ladder_fullcold.py` : RAM vierge, aucun plan injecté, plafond 720s.

## 08:08 — full-f32 résout le froid de l'IFNet, preuve complète

Le vrai froid nonconv de la cascade (`gmfss-grid-ladder-reader-v1`) est rouge sur les trois
routes : combo14/mixte max 0,0048638, fixe FP32 max 0,00446329, au-dessus de 0,00428547
malgré PSNR/p99 verts. Le problème est donc encore IFNet et non une précision GridNet particulière.
Pas de reroll : le témoin full-f32 indépendant est une nouvelle recette (tous opérateurs/poids FP32,
seules trois entrées et la sortie restent FP16, quatre casts de frontière, noTF32). Le C++ produit
reproduit 21 349 139 octets SHA `796bcaf98e0d3fa5b0cff301c45420a1449aeab470f10439867b617d3fd57863`
exactement et refuse la source modifiée.

`precise-full-gpu-v1`, un seul build 15,56s, plan 177 818 300 octets SHA
`ed841f66531d6ac7df07e7ab6cd828ce7b4500889acf7733f03d894083100ffb`.
La fusion avec GridNet fixe passe 3/3, synth max **0,000505924** (8,47× marge),
réelles max 0,000534/0,000521. Inspector contextualisé : poids Float des 44 convolutions,
298 tenseurs internes Float, 4 Half I/O, noTF32 transmis et aucune tactique explicitement TF32.
`grid-ladder-full-plan-v1` avec ce même plan et combo14 est encore 3/3 vert :
synth 82,20/80,46/80,63dB, max 0,00173542 ; fusion 23,32ms, IFNet 3,16ms, GridNet 20,21ms.

Le module full-f32 privé `candidate-fullf32-115-experimental.patch` (SHA
`3fb97eb6cc543e0319fbf205286b9d75a1a50881bad1c2cd1e559517cc532dd0`) dérive le nouveau graphe
et sa clé distincte (aucun cache IFNet nonconv repris). Relink 10 TU C++ Release,
module SHA `77cc92cbf497af3c06580437aac1ce10898534256815ffeecf72cc4fbc227410`,
lecteur SHA `3c0af35bc2ca930301cbc7cc9f553457ad10580ec37fa899d254cdb8b726154d`.

**Première ouverture toutes dépendances vierges** `build/chantier-nvidia/upgrade-11.5-20261130/gmfss-full-f32-fullcold-v1` :
profil HOME/XDG/temp/caches en RAM privé, aucun plan injecté, aucun constructeur externe, paire prête
en 155,5s, fusion prête en 24,0s. Froid puis chaud cache-only sans trtexec **11/11 invariants chacun**,
combo14 identique, garde du moteur effectivement chargé max 0,00168398, même SHA des trois plans :

| Plan | Taille octets | SHA256 |
|---|---:|---|
| Paire entière (référence/repli) | 1 015 743 028 | `495d87e898e6dabf05a2cc9eaa05ff72adc3101d4b7a45923e5508a16aa2d1c0` |
| Flot TensorRT consommé | 19 694 508 | `2a9fe9d6bbfe46e8d07fa8baf58236033f2c7793ba095331ad24d6f2b77fea9d` |
| IFNet full-f32 | 177 803 660 | `03ef8385e64178f1129a19a2591089306fc8d539cde055f18c40d1e8fbf6804d` |

Preuves textuelles des builds conservées dans `plan-receipts/`, moteurs lourds restent en RAM.
Fusion lecteur p50/p95 24,21/27,27ms froid et 25,22/28,41ms chaud, 103/102 fraîches en 3s,
24/23 pertes et 29/32 manquantes. Ces temps sous bureau actif sont diagnostiques ; la cadence
temps réel n'est pas encore qualifiée, la stabilité de démarrage l'est sur ce périmètre.
`grid-ladder-full-product-plan-v1` rejoue le plan réellement construit 03ef… **sans builder** :
3/3 verts, synth 82,20/80,46/80,63 dB max 0,00168398, réal 82,95–83,31 dB max 0,001024/0,001029,
23,84ms fusion (3,21 IFNet, 20,68 GridNet). Inspector build/contexte exact, 44 poids Float,
288 Float et 4 Half exposés, noTF32 effectif. Les tactiques ne sont pas pin : deux plans full-f32
indépendants, deux gardes intégrales vertes.

### Audit indépendant du flot et limite produit

Le moteur réellement consommé de la paire native est le morceau GMFlow 19,7 Mo,
pas le plan de référence intégrale de 1 Go. Audit `gmflow-fullcold-audit-v2` (v1 arrêté au prévol,
aucun calcul) : 4 cas M3, neuf sorties, mêmes oracles et garde historique, aucun constructeur ni
chrono. Verdict **8/36 seulement**, comme 11.3 et ancien11.5 ; les 8 half0/half1 sont toutes
bit-identiques à chacun, les flots/concat restent rouges. Le nouveau plan dégrade certains vrais
rôles par rapport aux deux historiques déjà rouges : AB concat min canal 21,23dB vs 23,94/24,90,
flot aller 22,60 vs 24,27/23,78 ; BC retour 21,75 vs 24,05/23,73. Inspector 460 couches,
37 reformats, 24 MHA. Il ne faut pas conclure que le flot est qualifié : ce chantier reste distinct
de la stabilité IFNet/GridNet, et GMFlow CUDA natif demeure refusé par la garde existante.

### Contre-revue et correctifs avant promotion

Le patch `candidate-fullf32-115-reviewed.patch` (SHA `5bee50788b38d0a19067ac89a153f011678ae3dfa165840556fd049e265876f3`)
corrige les points indépendamment signalés. Copie H2D/D2H explicitement enfilée sur le même
stream non bloquant et drain avant destruction du tampon hôte ; drain non prouvé passe par
`drain_trial` et devient DeviceLost (interdit la cascade et le repli). Les flags native/direct
et queue composée sont relus au chargement ; queue composée désactivée => combo14 interdit,
mixte reste admissible si garde verte. La route mixte ne marque plus la queue composée dans
le graphe ; le fixe reste identique prépublication/chargement. `TrtEngine::load_attested`
est une API additive : SHA des octets du tampon même passé au runtime, empreinte attendue
vérifiée avant désérialisation, empreinte du chemin revérifiée après garde. Aucun coût de SHA
ajouté à l'ancien `TrtEngine::load` des autres réseaux.
En cas de garde de chargement rouge, on refuse l'artefact (pas de moteur incohérent avec son tag) ;
le repli native→graphes entiers puis RIFE existant de l'app RC11 traite les refus récupérables,
jamais annulation/perte appareil. Les tests RC11 `[app][gmfss]` 423 assertions/23 cas et
`[gpu][fused-trial-refusal]` 31 assertions/5 cas passent. Injection CPU
`guard_copy_injection_cpu.cpp` : DMA retardé jusqu'au drain, même stream, refus nonsticky fatal.
Relink 29 TU dépendantes, module SHA
`8bda8d4ee6a70475f6e1622a538262c7e031a575aca63f7a43b31eb42a8019eb`.
Le second delta borne directement la lecture attested à 384 Mio avant allocation, avec contrôle EOF
contre remplacement concurrent, sans modifier la limite des consommateurs génériques. Tests CPU
`trt_attested_read_cpu.cpp` (taille cap−1/cap et octets exacts), `guard_copy_injection_cpu.cpp` verts.
Patch final `candidate-fullf32-115-reviewed-v2.patch`, SHA
`375bf58e50ab04982112a5e2b9256713c013187a92e0abfd43d84a21f07fe13e` (21 fichiers,
`git apply --check` sur RC11 vert), relink module SHA
`17cbb3d43b1b7271581b996014999b0818d2a6fd07815d759c8b67d0e3218d0f`.
Le lecteur exact reste SHA `3c0af35bc2ca930301cbc7cc9f553457ad10580ec37fa899d254cdb8b726154d`.

Reprise reviewed `build/.../gmfss-full-f32-reviewed-warm-v1` : **11/11** invariants pour
default combo14 (110 images fraîches) et folded-tail OFF mixte (90 images fraîches), aucune
construction/import/repli, les trois plans du fullcold sont bit-identiques avant/après.
Le froid IFNet seul `build/.../gmfss-full-f32-reviewed-cold-v1` utilise le module final et deux
plans de paire copiés exacts en RAM privée, **11/11**, combo14, 102 fraîches, p50/p95 23,77/26,00 ms
(bureau actif, diagnostic). Nouvelle sérialisation IFNet 177 832 596 o SHA
`f59f8483009722ec8298882ea5129da9fdb06ee75dce59bb34528807d5816228` ; SHA différent du fullcold
03ef mais résultat de garde bit-identique, prépublication/chargement RGB82,201/80,457/80,627 max
0,00168398 p99 0,000243664. La provenance et les trois plans initiaux restent intacts. Le gate autonome
est donc reproductible sur deux vraies constructions indépendantes (sur cette RTX/runtime), et
les réglages/replis refusés restent fermés. Le CMake expérimental est OFF par défaut, intégration
ressource et qualification autres matériels/OS restantes.

### Diagnostic image finale A,C→B (contrat, distinct de M3)

Deux triplets préfixés du clip `source-cut` SHA 00fc7e6e… : index 13, PTS 542/584/626, t=0,5 ;
index 18, PTS 751/792/834, t=41/83. Les six images RGB FP16 exactes sont attestées avec leurs
empreintes ; A,C seuls entrent dans le moteur, B est réservé à la comparaison. `midpoint_probe.cpp`
réemploie le capteur historique, même ABI/layout b7be1118b57903de de 11.3 et 11.5. Il capture les 14
sorties paire et les neuf entrées fusion après huit splats lecteur, instant de chaque côté t et 1−t.
La comparaison est **sur la même fusion locale 11.5 03ef/Combo14** pour les deux captures, pas
une comparaison entre deux GridNet différents. Le corpus n'est pas deux clips indépendants.
`run_midpoint.py` vérifie modules, runtime, plans, verrous, provenance et sorties, sans constructeur,
aucune recherche M3 ni chrono ; la revalidation normale du mélange natif existant reste obligatoire.
Les payloads lourds sont isolés en RAM. `midpoint_cpu.py` / `midpoint_ref_splat.cpp` permettent, outre
la référence ORT FP32 de la fusion de chaque payload, une référence paire entière ONNX FP32 (mêmes poids
FP16 promus, bord répliqué), huit splats équivalents CPU FP32 et fusion CPU FP32 intégrale. Les métrices
de sortie 1920×1080 recadrée incluent PSNR RGB, SSIM locale 8×8, max/p99, erreur des contours et
des régions mobiles, ainsi que PNG individuels. B est une image effectivement décodée, pas un
oracle physique : pose tenue, dessins discrets et occlusions peuvent rendre une interpolation
plausible différente. Le résultat de M3 à 8/36 demeure rouge quelles que soient ces métrices.

**Résultat 08:41** : `build/chantier-nvidia/upgrade-11.5-20261130/gmfss-midpoint-v1`,
les huit captures/fusions GPU et les deux oracles complets CPU terminés exit0, 3 plans actuels
et tous plans historiques copiés inchangés (`gpu.result.json`). Le module historique a relancé
son verdict natif normal (312 formes évaluées, aucune recherche M3), avec FeatureNet F16 et
MetricNet F16+tête FP32 pour real13, F16 pour real18 ; le nouveau a repris son vrai verdict
FeatureNet/MetricNet F16 dans les deux cas (27 formes reprises). Les deux utilisent le vrai
GMFlow TensorRT. La comparaison teste **la paire réellement retenue**, et real13 n'isole pas
le rôle GMFlow seul. Le CPU utilise ORT 1.32.0, poids FP16 promus par le helper `fp32.py`,
CPUExecutionProvider seul plus référence CPU C++ des splats. 4,27/4,09s calcul paire CPU,
7,91/8,00s fusion complète CPU (descriptif, pas un chrono concurrent GPU).

| Cas | Référence | Minimum PSNR RGB 11.3 → 11.5 | Max abs 11.3 → 11.5 | p99 abs 11.3 → 11.5 | SSIM locale 11.3 → 11.5 |
|---|---|---:|---:|---:|---:|
| real13 | B décodée (descriptif) | 41,721 → 41,711 | 0,50867 → 0,50885 | 0,015625 → 0,015869 | 0,990838 → 0,990819 |
| real18 | B décodée (descriptif) | 51,009 → 50,793 | 0,083984 → 0,087891 | 0,008423 → 0,008667 | 0,996689 → 0,996660 |
| real13 | paire + splat + fusion FP32 | 64,685 → 62,012 | 0,046119 → 0,067733 | 0,001879 → 0,002632 | 0,999943 → 0,999898 |
| real18 | paire + splat + fusion FP32 | 65,183 → 61,232 | 0,035877 → 0,069551 | 0,001716 → 0,002715 | 0,999950 → 0,999898 |

Les deux sorties de la **même fusion** contre leurs propres entrées oracle FP32 sont 82,83–83,27 dB,
pics 0,00106–0,00120 ; les deux sorties ORT FP32 des payloads sont elles aussi moins proches de
l'oracle complet pour 11.5. La perte mesurée vient donc de la paire/splats en amont, pas d'IFNet/GridNet.
Par rapport à l'oracle complet, MAE des contours real13 0,001565→0,002019 et real18
0,001534→0,002350. Les flots natifs comparés directement divergent de ~0,046–0,055px MAE à
la grille 1/2 en x, ~0,026–0,033px en y, métrique z distincte aussi. Ce ne sont pas des seuils M3.

L'étendue visuelle est localisée : real13 pixels avec erreur RGB max ≥1% : 1063→2253,
≥5% : 0→7 ; real18 957→2940 et 0→16 sur 2 073 600 pixels. Les deux pics du candidat sont
en (1784,1018), sur un contour d'une rose/ruban, très proche dans les crops 3× même au pic,
pas de dégradation flagrante à l'œil dans ces deux images. Les deux triplets proviennent du même
plan, largement statique (A,C différence ≥0,05 sur 0,75% puis 0% des pixels), donc **ne prouvent
pas la qualité sur mouvements rapides, occlusions, contours temps réel ou toute vidéo**. Même
l'oracle complet peut s'écarter fortement de B sur certains pixels : c'est un modèle, pas la vérité
physique. Les résultats B ne permettent ni d'abaisser ni de remplacer les 36 rôles M3 déjà rouges.

Preuves exactes : `real{13,18}/comparison/metrics.json` (RGB, zones, SHA des cinq sorties),
`real{13,18}/pair-oracle.json`, `oracle-pair-fusion.json`, `113-fusion-oracle.json`, `115-fusion-oracle.json`
(SHA du graphe, des tenseurs et providers), `payload-*.json` (14+9 tenseurs attribués à chaque route),
`raw-pair-diff.json`, `peak-visual/peaks.json` et PNG (crop 96×96 et visualisation d'amplitude),
`.argv.json`, `.exit`, `.log` et loader pour tous les processus. Fichiers lourds uniquement en RAM privée
référencée par `ram.txt` ; 61 Mio de reçus et visuels sur disque. Aucun plan externe ni changement de seuil.

**Verdict** : le candidat IFNet full-f32 + GridNet combo14 est reproductible et techniquement solide
sur la RTX 4070 Ti avec TRT 11.5, y compris après contre-revue, mais **GMFSS global n'est pas
qualifié stable**. Le défaut amont GMFlow/MetricNet s'observe jusqu'à l'image finale indépendante, surtout
sur les contours, contrairement à une simple différence numérique sans impact. L'écart visuel local
sur ces deux cas n'est pas catastrophique ; l'absence de preuve sur cas difficiles et les gardes toujours
rouges interdisent une promotion globale. La prochaine expérience informative est une localisation
unique `markDebug` des premières sorties GMFlow divergentes (préparation indépendante déjà en cours),
aucun reroll de plan ni nouvelle recherche de tactiques pour masquer le rouge. Ensuite seulement décider
si un îlot FP32 ciblé ou une recette full-f32 du flot est justifié avec le même oracle M3. Pas de promotion ici.
