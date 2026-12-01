# Qualification combinée privée — TFix private4 + RIFE wide image

Périmètre : prototype privé, backend Vulkan compilé exact RC11. Pas de modification du produit, ni promotion. Le module et le lecteur sont attestés dans `../combined-private-wide-tfix-v1/build-receipt.json` ; cinq shaders de colle RIFE distincts, catalogue public private4 conservé. Le harnais lie précisément l'archive backend combinée **et** l'archive compute publique attestée, pas la version reconstruite locale.

## Données et garde préfixée

- Deux contrats indépendants 1920×1088, sortie image 1920×1080 ; RIFE 4.25 (5 blocs + encodeur) et 4.22 Lite (4 blocs + encodeur). Marches 8/8/4/2/1 et 8/4/2/1, sources ONNX et premiers trois morceaux promus FP32 exacts, derniers morceaux FP16. Sources persistantes des dérivés vérifiées contre `../rife-fused-diagnostic/wide-private/prepare-v1.json`. Les fichiers `.ajpvk` du précédent catalogue local ne sont **jamais** copiés.
- Flottants et grille d'entrée identiques au précédent contrôle : stress synthétique `c0845002…e008`, réel Nia A,C `31d9093d…0cc7`, B retenu pour diagnostic, PTS 751/792/834. Même source du modèle entier, même oracle ORT CPU FP32 indépendant ; sortie image et crop ≥55 dB chacun, fini, entrée/crop/ring RGBA16 byte-exact. Pas de baisse de seuil ni mesure si rouge.
- Stress froide distincte par modèle, cache vide y compris autotune ; Nia chaude uniquement si stress verte, exact même inventaire plans+autotune (SHA, inode, mtime). Les clés strictes attendues sont dérivées du contrat, version lowering 12, artefact 10, appareil exact Ada. Verrous RTX + banc Kirari, prévol processus, traces matérielles avant/après, limites froid 600 s / chaud 90 s, stop immédiat si clé inattendue ou quota <2 Gio. Le temps ORT ne constitue pas un chrono GPU.

## Incident de harnais v1 (conservé)

Le test 4.25 stress v1 a créé des clés non strictes. Arrêt SIGTERM pendant la construction, aucune sortie numérique évaluée et aucun verdict de qualité. `strict-v2/strict-abi-repair.json` montre que le `BackendOptions` du helper de test stock avait `strict_precision` à offset 2, celui privé à offset 3 après ajout `tfix_private`, taille identique 112. Les clés créées correspondent exactement au FNV **sans** `|strict`. Le module combiné reste inchangé. Le correctif v2 recompile `backend_rig.cpp` contre le même en-tête private4, réduit la fermeture du banc aux deux TU nécessaires, laisse uniquement `net_rig.cpp` neutre, impose assertions strict/rife/tfix avant création et vérifie le marqueur runtime. Aucun cache, plan ni sortie de v1 n'est réutilisé. Reçus et processus originels demeurent archivés ; pas de reroll d'un résultat numérique.

## Lecture combinée (après les deux gates du modèle)

`reader.py --strict-v2 --case … --require-stage` vérifie les sorties stress/Nia fraîches et prépare les profils. Le stock utilise les plans exacts publics SPAN et RIFE correspondant au modèle ; le mix utilise les six/cinq plans issus **de la construction stricte combinée nouvelle**, plus SPAN public exact ; états S1 ON utilisent les cinq plans private4 publiquement compatibles et déjà validés. Chaque cellule a un profil isolé, même PTS SNK 220, durée 6 s, 1080p×2, Wayland SDR, ordre SPAN après RIFE, `--rife-image`, grade OFF, aucun motion/shot cuts. L'opt-in d'environnement n'active que la voie demandée, stock-off / stock-on / mixed-on / mixed-off ; aucune reconstruction ne doit survenir. Garde présentation réelle exacte du banc TFix : feedback ≥90 %, premier PTS219970000 µs, fenêtre ≥5,9 s, dernier ≤226100000 µs, zéro perte d'affichage, passes RIFE/SPAN, TFix ON attesté et OFF absent. La cadence/GPU sont descriptives, pas un classement de performance.

Prévol CPU préparé pour les deux modèles (`strict-v2/reader-*-static-v1.json`). Les mesures et qualification matérielle restent conditionnelles aux reçus stage correspondants ; le chemin GPU nécessite une nouvelle réservation exclusive explicite. Aucun changement de production.

## Stage strict-v2 — RTX, 30 novembre 2026

Les quatre cellules ont terminé, **320 assertions Catch, 11 nouveaux plans stricts au total**, aucun plan transféré depuis le catalogue local. Nouveau module `e1aa2b2463…`, harnais v2 `1b15530988…`. Le test comprend la construction/charge du vrai backend, les opérations et la consommation crop/ring ; les deux passes Nia utilisent l'inventaire exact de leur stress froid. Source de vérité : reçus `strict-v2/*-1080.json`.

| Modèle | Entrée | Cache | PSNR entier (dB) | PSNR crop (dB) | Max absolu | Entrée/crop/ring |
|---|---|---|---:|---:|---:|---|
| 4.25 | stress | froid | 58.5021 | 58.4752 | 0.231533 | exact |
| 4.25 | Nia | chaud | 86.0263 | 85.9942 | 0.0003094 | exact |
| 4.22 Lite | stress | froid | 66.3263 | 66.2943 | 0.116811 | exact |
| 4.22 Lite | Nia | chaud | 86.0802 | 86.0481 | 0.0002985 | exact |

Les maxima stress importants sont conservés explicitement : le plancher PSNR préfixé est passé, mais l'essai n'est pas à lui seul une qualification vidéo universelle. Nia réelle est très proche de l'oracle. Aucun benchmark de débit ni promotion produit. Les prochains essais lecteur gardent les mêmes PTS et la garde de présentation, avant toute décision d'architecture.

## Lecteur — refus du contrat cubique v1, correction de configuration v2

`strict-v2/reader-425-1080-v1/` conserve le passage original. Stock OFF/ON a satisfait la garde fonctionnelle (141/130 images fraîches ; premier PTS exact 219970000 µs, feedback 99,29/99,23 %, zéro perte d'affichage). Le mixed-ON a ensuite refusé avant lecture : `prototype RIFE wide : modele/forme/grille hors contrat`, fallback RIFE entier. Arrêt sans évaluer une sortie/nouveau plan et sans lancer mixed-OFF. Ce n'est pas un verdict numérique sur le prototype ni un gain de chaîne. La différence est identifiable : la recette TFix n'explicitait pas `cubic_warp`, dont le défaut RC11 est `true`; le manifest créé était `output image-cubic` alors que le stage wide qualifié est `output image`. Les deux manifests capturés diffèrent **seulement** de cette ligne. `rife_fused_output(false,true)` produit `ImageCubic` ; le garde privé le refuse normalement. Les anciens témoins wide utilisaient déjà `cubic_warp = false`.

La reprise distincte autorisée `--strict-v2 --bilinear-v2` impose le réglage bilinéaire dans **quatre** nouvelles cellules, stock inclus ; les deux mesures stock v1 ne constituent donc pas une référence comparable. Jamais de changement du défaut produit, jamais de qualification cubique revendiquée. Le lecteur ne relance aucun ancien cas rouge, il compare un contrat différent et pré-qualifié (même manifest `image`, même stage). Un watchdog interrompt immédiatement un fallback/rebuild explicite sans attendre la construction de voie de secours. Toutes les autres gardes restent identiques. Prévol : `reader.py --strict-v2 --bilinear-v2 --case 425-1080 --require-stage` (idem Lite); `--local-authorized` uniquement sur créneau RTX dédié.

La lecture bilinéaire 4.25 a validé stock OFF (140 fraîches) et stock ON (125 fraîches), puis mixed ON a **réellement terminé** avec voie fused image 5 blocs + TFix 144 passes, 137 fraîches, 99,27 % feedback, PTS exact 219970000 µs, fenêtre 5,922 s, zéro perte d'affichage, 10 interpolations, tous les plans/autotune inchangés. Le validateur initial attendait le libellé stock `rife_v4.25` alors que le lecteur indique `rife_v4.25 fused` : aucun échec d'exécution ou de qualité, mais parser arrêté avant mixed OFF. Le reçu original `strict-v2/reader-425-1080-bilinear-v2/summary.json` est préservé ; la revalidation CPU de la capture existante (`mixed-on.cpu-validated-v2.json`) exige précisément le suffixe fused et conserve toutes les autres gardes. La quatrième cellule seule reste à exécuter (`--resume-missing-mixed-off`, sortie distincte, aucun rerun des trois cellules), avec nouvelle autorisation. La fenêtre n'est dès lors pas contiguë : ces résultats ne sont pas un ABBA de débit.

La continuation mixed-OFF a terminé verte, 162 images fraîches, cache exact, PTS et présentation valides, aucune reconstruction/repli. Ainsi les quatre cellules 4.25 bilinéaires sont fonctionnellement qualifiées sur ce cas. Le lecteur Lite a ensuite commencé une campagne distincte à paramètres identiques : stock-OFF a passé, mais **stock-ON a échoué la garde de fenêtre PTS** : 5,797 s < 5,900 s (premier PTS 219970000 µs, dernier 225767000 µs), malgré sortie normale, feedback 99,21875 %, zéro perte d'affichage et 135 passes TFix (155 encodages). Arrêt immédiat, aucun mixed-OFF/ON Lite exécuté, aucun reroll et aucune baisse du seuil. Ce rouge porte sur le témoin stock+S1 ; il ne constitue pas un échec numérique du stage mixed Lite (précédemment vert) ni la preuve d'une interaction du wide Lite, qui reste non testée dans la chaîne.

| Lecteur 4.25 bilinéaire | Fraîches | Hz confirmés | p95 visible (ms) | p99 visible (ms) | Pertes GPU / affichage | RIFE GPU p50 (ms) | SPAN GPU p50 (ms) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stock OFF | 140 | 23,23 | 90,91 | 90,92 | 134 / 0 | 57,97 | 28,53 | fonctionnel |
| Stock ON | 125 | 20,68 | 96,97 | 103,04 | 144 / 0 | 57,15 | 28,16 | fonctionnel |
| Mixed ON | 137 | 22,77 | 54,54 | 66,67 | 139 / 0 | 20,52 | 28,03 | fonctionnel |
| Mixed OFF | 162 | 26,88 | 54,55 | 60,61 | 121 / 0 | 20,37 | 29,47 | fonctionnel, continuation |

Les quatre mesures sont des diagnostics du vrai lecteur à même début PTS et configuration de qualité ; les nombres d'interpolations diffèrent (stock OFF/ON 30/18, mixed ON/OFF 10/42), les p99 et fréquences sont descriptifs, le mixed-OFF n'est pas contigu aux autres. Aucun ne satisfait 48 Hz, donc aucune preuve de temps réel. Source brute : `strict-v2/reader-425-1080-bilinear-v2/`, `strict-v2/reader-425-1080-bilinear-v2-mixed-off-continuation/`. Lite : `strict-v2/reader-422lite-1080-bilinear-v2/` (rejet documenté à part). Stock Lite OFF 23,19 Hz, p99 94,69 ms ; stock Lite ON 21,34 Hz, p99 103,04 ms, mais fenêtre hors garde. Pas de comparaison mixed Lite.
