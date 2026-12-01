# Tables mesurées des formes de convolution — audit 6a7fe551

**Outil hors ligne et preuve Ada partielle, pas de changement produit.** Aucune compilation, recherche de tactiques, exécution GPU ou extrapolation Ampere/Blackwell. Les entrées sont des candidats de présélection, pas des verdicts de production.

## Sélection effective de 6a7fe551

| Famille | Code et décision actuelle | Preuves disponibles |
|---|---|---|
| RIFE 4.25 / 4.22 Lite | rife_native_plan.h : Config/Extent. rife_native_net.cu::tune énumère rn::configs, formes en flux et K partagé, référence locale, chrono, puis essai résident. restore_tuned revalide forme/lanceur ; tensorrt_rife_fused.cpp vérifie le verdict du réseau, sinon refait l'essai. | Verdict v3 : 11 champs (pièce, couche, sommes, KC, CT, lignes, Ksplit, ahead, bands, compact, resident), 139 Lite et 171 4.25 observés. Ni dimensions ni temps par forme. **Aucune entrée mesurée**, malgré l'indice local valide. Nom de verdict = hash carte/UUID, pilote, artefact, digest natif, seuil, pas clé portable de forme. |
| GMFSS | gmfss_conv_tune.cu::ConvNet::tune mesure configurations et trois sommes sur bande/full ; réutilise les jumelles. restore_shape reteste l'indice face à la référence, sinon retune. Formes ordinaires sauvées **avant** variantes groupées, anneaux et queues. gmfss_mix.cpp sérialise 10 champs ; gmfss_trial.cpp lie carte, runtime/TRT, artefact, plans/manifeste, route, seuil, sources/flags. | 93 formes ordinaires révalidées aux passages chauds (27 paire, 66 fusion). Logs détaillent seulement certaines comparaisons flux/tuile. Les notes paire agrègent deux réseaux et répètent des numéros de couche ; pas de jointure forcée. 10 comparaisons fusion sans ambiguïté extractibles. |
| SPAN | span_native16.cu::auto_band choisit 128/64 lignes via L2, 64 en défaut ; configure choisit shared, Winograd, gates/relu selon C48/C64, shape, Ada et SMS. span_fp8_engine.cpp::try_vertical_net compare le réseau complet (marge 3 %, qualité). span_tile_bench.cu est un banc autonome. | Commentaire source 1080p Balanced 4070 Ti : 10,64 ms/128 lignes vs 10,98/64, mais pas de trace brute par tuile liée à un verdict dans les archives inspectées. Winograd 8,74 vs 10,56 ms du parcours GMFSS = **choix réseau**, pas choix de tuile. |
| TemporalFix | tfix_native_net.cu::build choisit KC par divisibilité de Cin/genre ; choose_tile teste CT64/32/16 sur deux vagues, multiplié par batch ; split_for découpe K pour occupation. Pas d'autotune par forme ici. | Heuristique, non-mesure : aucune entrée de table. Comparatifs TFix Light/Strong/chemins TensorRT ne prouvent pas KC/CT/Ksplit. Si libaji 0.33 modifie lot/partition, nouvelle clé. |

## Preuve Ada, liée aux octets

ada-evidence.json épingle SHA des fichiers froid/chaud, états de reprise, .formes, modèle/manifeste dérivés, deux empreintes SASS archivées, rapport de qualification et verdicts RIFE. Historique de reports/gmfss-conv-cache-20261129.md : Linux Release RTX 4070 Ti SM89, pilote 620.70.06, CUDA 13.5.37, TRT 11.3.0.99 ; intégration finale reportée à f39ab921, code audité à 6a7fe551. Digest CMake source/build effectivement compilé non exposé en clair dans ce log : **nul** dans la table, pas inventé. Le cache original nomme l'identité exacte de façon opaque et les SASS sont tracés ; aucun transfert automatique vers 6a7fe, 11.5 ou un nouveau GPU.

extract.py legacy vérifie les octets, le contexte de fusion, un unique résumé froid et chaud, absence de rejet/miss, 0→66 formes revalidées, même liste de caches et mélange retenu. Jointure seulement (fusion, couche, sommes). Contrôle du gagnant et de CT/bands du flux. Ignore notes sans les deux temps, ambiguës, incohérentes ou arrondies à égalité. 10 lignes ; les 56 autres formes fusion et 27 paire n'acquièrent pas de temps imaginaire. Les 310 formes RIFE sont comptées séparément, sans entrée déployable.

Le temps historique est celui du banc sur bande/full, arrondi en µs ; la hauteur de bande chronométrée n'est pas journalisée, donc **ne pas multiplier pour reconstruire la latence pleine**. Aucun oracle indépendant par couche n'est attaché à ces 10 mesures — garde du tuner et mélange revalidé, pas certificat de qualité vidéo.

Exemple, même convolution apparente C64→64, 960×576, sommes f16 :

| Couche fusion | KC × CT | Lignes/warp | Ahead | Tile (µs) | Flux (µs) |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 × 64 | 1 | 0 | 299 | 325 |
| 3 | 64 × 64 | 1 | 0 | 313 | 354 |
| 4 | 64 × 64 | 2 | 1 | 311 | 359 |
| 33 | 64 × 64 | 2 | 1 | 317 | 369 |
| 42 | 64 × 64 | 1 | 0 | 304 | 346 |

Les formes changent déjà à dimensions identiques. Ne pas agréger par seul (SM, H, W, C). Layout/strides, phase, activation, résiduel, batch et consommateur influencent l'espace de recherche. Les champs non attestés sont nuls et les lignes historical_context_only : l'outil ne les retournera jamais automatiquement.

## Format et repli

kirari-tile-samples/v1 (future trace complète) → kirari-tile-candidates/v1 :

- Clé exacte : plateforme/GPU/SM/SMS/UUID, pilote/CUDA/TRT/compilateur, ABI dispatch + hash complet source/build, modèle et recette/piece/couche, kind, Cin/Cout, dimensions E/S, batch, phases, LD, layout, stride/padding, stockage/accumulation, épilogue. Autres champs de clé restent hachés canoniquement. Aucun wildcard par famille.
- Forme exacte : KC, CT, rows, Ksplit, bands, ahead, compact, resident. Mesure GPU graph, hauteur de bande, nombre de candidats essayés, temps de référence/choisi finis et positifs, parité locale et hash de preuve. Mesures absentes, formes invalides et contre-exemples exclus ; gagnants contradictoires sous même clé → aucune entrée. Hash de trace d'entrée enregistré ; hash de preuve référencée à attester par producteur.
- lookup est un exemple CPU : clé **exacte**, un seul candidat instrumenté, version exacte. Modèle/disposition/GPU/ABI différent, collision ou entrée historique → None (= autotune). Même pour hit garder gardes de lancement, référence couche, précision réseau et refus fatal existants ; si invalide ou lent, retune. Pas de désactivation de l'autotune ni écriture d'un cache arbitraire. Distinct de la production TRT/cache plans.

## Instrumentation minimale manquante — proposition séparée

1. **GMFSS** : un événement machine au point de tuner.tuning.chosen.push_back(record_shape(...)), avant tune_shuffle/tune_up192. Aux 10 champs : numéro cumulatif, réseau/piece, dimensions/LD/layout/activation/résiduel/phase, band.oh, best.ms, temps du témoin réellement mesuré, compteurs testé/refusé, mesure/reprise. Ligne finale distincte si groupé, anneau ou tail remplace forme. Un seul candidat non mesuré ou une jumelle n'est pas preuve indépendante. L'identité actuelle du verdict est déjà calculée avec versions/flags : l'exposer dans l'entête.
2. **RIFE** : même événement dans rife_native_net.cu::tune à la sauvegarde at.tuned. Attention : try_resident reçoit fastest **par valeur** et peut changer best ; consigner avant/après et le temps réellement mesuré de la forme finale, pas attribuer l'ancien temps à la forme résidente. En-tête identité complète (compiler/flags/SM, pas seulement préfixe 16 chars des sources). Ne pas modifier le verdict v3.
3. **TFix** : tracer les décisions heuristiques sous autre type unmeasured, hors table. Banc KC/CT/Ksplit séparé avec rn::BatchParams exact, lots réellement demandés par partition, même consommateur/poids et oracle ; le banc RIFE mono-image ne prouve rien sur TFix.
4. **SPAN** : distinguer dimensions spatiales de tuile, bande, shared et route Winograd. Tracer auto_band/config et dimensions ; comparer 64/128 sur le vrai bloc+voisinage puis réseau, pas une géométrie simplifiée. Verdict réseau séparé.

Fichier JSON borné émis **au chargement**, derrière l'outillage banc existant, pas sur boucle vidéo. Archiver hash/commit/flags/arch, ptxas et oracle. Étape suivante seulement après qualification : exact-key lookup → validation locale → fallback autotune sans baisse de qualité.

Test A/B ouverture à cache de plans/verdict mélange identiques mais sans indice formes initial (A) ou table (B), ABBA séquentiel, mesurer réglage et première image réellement visible, p50/p95 + taux hit/refus ; débit stable/VRAM/parité ensuite. Témoin historique GMFSS ancien moteur chaud 23,009/22,857 s contre cache 13,444/13,445 s ; final froid 34,701 vs 13,284 s chaud. **Pas** un gain mesuré de la nouvelle table : jamais utilisée sur GPU.

## Reproduire sans GPU

```bash
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer/reports/tfix-libaji033-20261130/tiles
python3 -B -m unittest -v test_extract
out=$(mktemp -d /tmp/kirari-tiles-proof.XXXXXX)
python3 -B extract.py legacy --input ada-evidence.json --out "$out/ada.json"
cmp ada-candidates.json "$out/ada.json"
# Après production d'une trace complète authentifiée :
# python3 -B extract.py structured --input trace.json --out "$out/table.json"
```

9 tests synthétiques exit0 ; table Ada réelle générée puis reproduite à l'octet près, SHA dd167a4947f788d6400f19391bfc54a4f2c9b593f237d57dc594f919b65c2e2b, 10 entrées historiques. Les preuves /tmp sont éphémères : si elles disparaissent, l'extracteur échoue explicitement ; ne pas substituer une dérivation/verdict d'une autre configuration. Aucun résultat Ampere/Blackwell, Windows ou TFix libaji0.33 revendiqué.
