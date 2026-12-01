# TemporalFix Vulkan : diagnostic du catalogue stock public exact

Périmètre strictement privé : aucun changement main, aucun nouveau shader stock promu. RC11 public Linux et RTX 4070 Ti/NVIDIA 620.70.06 uniquement. Les prototypes TemporalFix private3 ont un namespace différent ; aucun de leurs plans n'est réétiqueté.

## Attribution et reconstruction CPU

Le précédent lecteur combiné OFF n'initialisait pas SPAN/RIFE avant son délai de 90 s. Le contrôle CPU avait montré que les programmes Vulkan locaux étaient différents des programmes stock contenus dans les empreintes des `.ajpvk` publics (2/2 entrées SPAN, 9/9 RIFE). Les bibliothèques publiques exactes seules ne suffisaient donc pas.

Extraction des objets ELF nommés d'un module public RC11 authentifié depuis son archive SHA256. Vérification indépendante des relocations dans les deux tables : 35/35 shaders réseau et 59/59 shaders calcul identiques octet pour octet. Ajout uniquement des 9 pièces glue TemporalFix précédemment qualifiées et du shader FP8 local optionnel hors chemin FP16. Réconciliation des catalogues réelle, pas réécriture d'empreinte d'artefact. Nouveau namespace `private4-public-stock-fixed` / `private4-public-stock-tuned`.

- `catalog-audit-receipt.json` : SHA256 et FNV des 104 shaders. `spirv-val` 2026.4 refuse 4 codes stock publics (`net_copy`, `net_pad`, `net_copy_f16`, `net_pad_f16`) pour `VUID-StandaloneSpirv-None-10684` ; ils ont été conservés tels qu'expédiés pour cette expérience privée autorisée. Ce n'est pas une validation complète du catalogue ni une base à promouvoir telle quelle. Les 9 shaders TFix et le shader optionnel supplémentaire sont verts.
- `relocation-cross-check.json` : extraction indépendante via les tables réelles, 94/94.
- `relink-receipt.json` et `relink-logs/check-stock-artifacts.log` : compilation Release CPU ciblée, autres membres d'archives inchangés, ABI66/layout `b7be1118b57903de`, vérification bit-exacte des 104 tableaux SPIR-V. Deux plans stock passent `net::check_artifact` ET `net::verify_artifact` avec le profil Ada documenté, alignements 4–128 (256 est refusé par la vérification de programme, résultat conservé).
- `stage-reader-receipt.json` : lecteur *diagnostic* levels exactement inchangé, module private4 nouveau, 15 librairies publiques RC11, vérification `ldd -r` et ABI. L'application RC11 publique n'orchestre pas TemporalFix Vulkan ; on ne prétend pas qualifier cette fonction sur le binaire public exact.

## Qualité fonctionnelle indépendante (fixe)

`qualify_s1.py` : oracles CPU FP32 du graphe S1 entier, données et cinq morceaux source authentifiés avant exécution. Même garde historique 52 dB, replay bord exact, refus de vues invalides, opt-in/namespace. Cache neuf, jamais de plan injecté ; disque privé borné.

Le reçu `gpu-s1-v1/summary.json` confirme trois contrôles : first013 froid **84,479927 dB**, first013 chaud strictement identique, first002 chaud bit-exact avec l'oracle (valeur sentinelle 3000 dB). Cinq plans neufs, SHA inchangés aux reprises, aucun rebuild chaud. Cette preuve couvre la fenêtre isolée *fixe*, pas les tactiques distinctes du futur cache tuned.

## Qualification lecteur

`qualify_reader.py` réutilise les gardes de présentation antérieures et uniquement les deux plans stock authentiques (SPAN/RIFE) et quatre caches de compilation publics. Aucune pièce TFix seedée. Source SNK 1080p PTS 220 s, 6 s, RIFE 4.25 ×2, SPAN Balanced, grade OFF, --no-shot-cuts, sans export ni bench-out. Le passage OFF doit être réellement chaud, le passage S1 froid doit construire exactement cinq morceaux private4 tuned sans toucher aux deux plans stock, le passage S1 chaud doit reprendre strictement ces sept plans. Délai 90/180/90 s, deux verrous, stop premier rouge.

Les mesures de durée et de pertes sont descriptives tant que le bureau est actif ; la garde fonctionnelle exige notamment couverture feedback ≥90 %, absence de pertes display, route attendue et exécution réelle SPAN + RIFE. Un passage fonctionnel à débit inférieur à 48 images/s n'est **pas** une qualification temps réel.

Résultat lecteur réel `gpu-reader-v1/result.json` : **3/3 fonctionnel**, RTX libérée. Les deux plans stock sont effectivement chargés, sans construction ; S1 froid construit seulement ses cinq plans tuned puis S1 chaud consomme les mêmes 7 SHA sans rebuild. Le défaut de catalogue était donc causal. Repli, perte display et analyse de plans absents.

| Phase | Fraîches / confirmées | FPS visibles | SPAN méd./p95 | RIFE méd./p95 | Passes TFix / encodes | Pertes GPU |
|--|--:|--:|--:|--:|--:|--:|
| OFF stock chaud | 137/136 | 22,73 | 30,32/35,98 ms | 62,49/69,80 ms | — | 137 |
| S1 tuned froid | 130/129 | 21,54 | 26,58/27,34 ms | 54,13/54,67 ms | 127/156 | 141 |
| S1 tuned chaud | 129/128 | 21,31 | 26,57/27,41 ms | 54,04/54,61 ms | 126/156 | 141 |

Le builder tuned a choisi pour chaque morceau le repli précision pleine après un test réduit insuffisant (gardes intactes) : 9,3 s encode, 14,2 s bloc0, 15,4 s bloc1, 16,4 s bloc2, 29,4 s conf. Cache cinq plans TFix total 2 018 599 octets. L'ordre des passages, la charge bureau et le nombre d'opérations diffèrent : les latences SPAN/RIFE ne constituent pas une accélération démontrée. La branche fused privée ne produit pas de mesure séparée TFix dans le journal ; sa latence isolée est inconnue. Un calcul résiduel à partir des FPS serait trompeur.

Prochain contrôle pertinent (non exécuté) : vérifier les cinq tactiques *tuned exactes* par la fenêtre oracle CPU FP32 complète sans autoriser de reconstruction, puis chronométrer séparément l'encode et la fenêtre (traits réutilisés), ainsi qu'un court ABBA OFF/ON chaud si nécessaire. Les preuves isolées S2/S3 private3 restent acquises pour ces anciens shaders ; elles ne certifient pas automatiquement le nouveau catalogue private4. Ne pas promouvoir les quatre shaders stock non validés ni la cadence très insuffisante de ce prototype.

## Vérification load-only des recettes réellement construites

Le harnais `private_window_loadonly_v2.cpp` n'appelle jamais `build` : il calcule la clé composite depuis les SHA exacts des morceaux existants, du manifeste et des neuf shaders, puis appelle `load`. La première campagne `gpu-loadonly-v1` a reproduit la qualité fixed first013/002 puis a refusé la recette tuned **avant toute inférence**, faute de trouver le bon nom d'artefact. Aucun chrono ni reroll, plans intacts.

Attribution CPU exacte : le profil lecteur `fast_precision=false` entraîne `kStrictPrecision`. Le harnais initial demandait à tort la variante non stricte. La clé `net::artifact_key` inclut `|strict`. `check_loadonly_keys.cpp` et `relink-logs/loadonly-key.run.log` reproduisent 10/10 clés à partir des octets désérialisés, même `device_key = 10de:2782:NVIDIA:620.70.06:9b118180`, fixed normal 5/5 et tuned strict 5/5. Ce n'est pas une différence de contexte Vk1.3/Vk1.4. La variante privée v3 compilée et vérifiée CPU sélectionne `strict_precision` conforme au cache existant, sans réétiquetage ni reconstruction. L'éventuel comparatif ABBA porte donc sur **les deux recettes exactes normal/fixed et strict/tuned**, pas l'effet isolé de l'autotune. Les 32 mesures par rôle mêlent exclusivement l'encode d'une source GPU déjà disponible et la fenêtre aux traits réutilisés (deux rôles distincts), GPU StageClock et service CPU synchronisé, warm 1 s par rôle.

Prévol `preflight-loadonly-v3.json` vert puis `gpu-loadonly-v2/summary.json` **exit0** : quatre fenêtres exactes load-only, cache 10 plans SHA intacts, `first013` fixed 84,479927 dB et tuned strict 84,488218 dB, `first002` bit-exact pour les deux. L'ABBA a ensuite été exécuté, 32 mesures par rôle et par bras ; les sorties chronométrées sont bit-exact aux sorties de qualification du même bras. RTX libérée.

| Recette / ordre | Encode GPU p50 / p95 | Fenêtre reuse GPU p50 / p95 | Fenêtre service p50 / p95 |
|--|--:|--:|--:|
| A fixed normal | 1,154 / 1,448 ms | 11,207 / 12,338 ms | 11,251 / 12,631 ms |
| B tuned strict | 1,197 / 1,747 ms | 10,743 / 12,614 ms | 10,957 / 12,678 ms |
| B tuned strict | 1,167 / 1,302 ms | 10,928 / 12,580 ms | 11,059 / 12,623 ms |
| A fixed normal | 1,191 / 1,521 ms | 11,045 / 12,972 ms | 11,257 / 13,005 ms |

Gain médian de fenêtre modeste (~2–4 %, même ordre de grandeur des p95), non attribuable exclusivement au réglage autotune. L'encode et la fenêtre réutilisée totalisent environ 12 ms/source en régime isolé (simple somme de médianes de deux rôles, pas mesure de chaîne ni débit réel). Très loin de la route NVIDIA optimisée. La reproductibilité du lecteur tuned à garde pleine est démontrée pour ces deux fenêtres, pas universellement. Pas de promotion : catalogue public non validé, cadence et AMD/Intel non qualifiés.

S2/S3 private4 sont désormais requalifiés sur ce catalogue : `gpu-s2-v1/summary.json` et `gpu-s3-v1/summary.json`, **6/6**. S2 first013 froid+chaud 84,361411 dB ; S3 84,315843 dB ; first002 bit-exact pour les deux. Chacun a construit ses cinq plans fixes neufs et a repris strictement les mêmes SHA ; mêmes guards de vues et bords. Le banc qualifié `gpu-levels-perf-v1/summary.json` confirme son ABBA load-only de 32 mesures/rôle/bras, sorties antérieures exactes et plans intacts :

| Recette / ordre | Encode GPU p50 / p95 | Fenêtre reuse GPU p50 / p95 |
|--|--:|--:|
| A S2 fixed | 1,180 / 1,315 ms | 11,063 / 13,838 ms |
| B S3 fixed | 1,166 / 1,328 ms | 11,382 / 13,938 ms |
| B S3 fixed | 1,163 / 1,518 ms | 10,907 / 12,137 ms |
| A S2 fixed | 1,179 / 1,540 ms | 10,843 / 12,006 ms |

S2/S3 de mêmes formes et topologie n'ont pas de différence de latence démontrée entre eux (comparaisons alternées proches de la dispersion). Rien ne qualifie encore leur cache *tuned*, l'orchestration en lecteur Normal/Strong ou les autres GPU.
