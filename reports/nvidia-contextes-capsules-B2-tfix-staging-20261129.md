# B2 TemporalFix — candidat de migration isolé (29 novembre 2026)

**Non appliqué, qualification GPU restante.** Staging repris dans
`build/chantier-nvidia/B2-tfix.8HVKX3/`. Le patch
`reports/nvidia-contextes-capsules-B2-tfix-20261129.patch` s'applique au worktree
après DRBA + RIFE B2.1 ; `git apply --check` est vert. Ne l'appliquer qu'après
la validation RIFE/DRBA du parent, sans promotion de route.

## Contrat de calcul et de durée de vie

- Encodeur : mêmes plans image/traits, pyramide et traitement demi-taille,
  aucune capture extérieure. Son `enqueue_plain` délègue au direct suivi
  (`enqueue_direct`, événement/stream et changement d'arène). Le contrôle
  Debug `cudaStreamIsCapturing` refuse un appel direct pendant une capture.
- Fenêtre : quatre sous-moteurs TRT passent par Dispatch/occurrences dédiées,
  ou aucun sous-moteur si route entièrement native. Clé de capture = table GPU,
  région, route, flux/arène/génération (registre commun). Les 14 adresses
  d'entrée et la sortie ne sont pas des paramètres figés : table réécrite à
  chaque appel sur le même flux. Pas de nouvelle allocation/copie d'activation,
  aucun nouveau noyau ni attente CPU par image ; `used` est vrai même au hit.
- Le chargement exécute quatre passes synchronisées (direct, warm, capture,
  replay si admis). Le garde est déclaré après Scratch, l'arène privée et les
  tableaux de moteurs. Le registre est drainé avant les contextes directs et
  avant la destruction des buffers/poids, aussi en cas de refus. L'encodeur
  sans registre composé possède le même garde adapté, qui draine tout le flux
  via son TrtEngine y compris si le dernier calcul est natif.
- Pour l'essai natif, tout changement de route demande une fin GPU prouvée.
  Comparer les deux routes après chauffe synchronisée hors événement. Si les
  deux ont un replay prouvé, exiger un replay de chaque passe chronométrée ;
  sinon comparaison directe symétrique. Même précision, seuil 45 dB, marge de
  gain, poids et ordre du calcul ; aucune promotion d'un autre mode.
- Remonter DeviceLost ou un nettoyage non propre à `load_tfix_fused`, au lieu
  de masquer le backend inutilisable derrière un repli TensorRT. Les refus
  ordinaires drainés conservent le comportement historique.

## Preuves statiques effectuées

- `git apply --check` et formatage clang-format-20 de tous les fichiers du
  staging, `-Werror` syntaxe C++23 avec les options du compile database Release
  pour `tfix_fused_engine.cpp`, `tfix_fused_native.cpp`, `tensorrt_tfix_fused.cpp`,
  `trt_engine.cpp`, `tfix_fused_test.cpp` (include staging prioritaire).
- `trt_engine.cpp` également vérifié avec `-UNDEBUG` pour compiler la garde
  de capture Debug. Après migration DRBA et RIFE, grep des appelants hors
  staging + remplacement TFix confirme que l'encodeur TFix devient le seul
  appelant de `enqueue_plain`. Ce n'est pas une preuve GPU d'absence de capture.
- Nouveau fixture S3, `[.tfix_fused]` : réseau 48×64 plein/demi, plans et poids
  identiques, direct forcé/graphes, sortie + traits packed + Y2 + confiance
  bit à bit, entrées et sorties tournantes (2 fenêtres), modification de contenu
  à adresse égale, canari sortie et voisin, alternance de voie, compteur de
  replays/captures et aucun refus de préparation au runtime. Le test couvre
  une alternance de zone si le backend expose des voies distinctes ; pas une
  croissance forcée de génération. `diagnostic_intermediates()` expose des
  vues éphémères de diagnostic après synchronisation uniquement.
- `[.tfix_native_trials]` : exerce le chargement/essai natif et l'usage après
  retour à la voie de lecture ; une route native peut être écartée normalement,
  on ne l'exige pas. Les oracles et critères de promotion internes restent
  inchangés ; ce test n'est pas un résultat de qualité contre FP32.

## Gates avant intégration

1. Recompiler (pas de mélange des anciennes classes privées entre module et
   fixture). La liste CMake des tests cachés comprend `tfix_fused` et
   `tfix_native_trials`, dossier du modèle `KIRARI_TFIX_MODEL_DIR`.
2. Lancer les deux filtres ci-dessus et refaire `[.trt_capsules]`,
   `[.fused_capture_registry]`, `[.rife_fused]`, `[.rife_partitioned]`,
   `[.drba_fused]` avec le même module candidat. Les seuls fichiers actuellement
   en place restent ceux de RIFE/DRBA ; ne pas supposer les tests verts parce
   que la syntaxe l'est.
3. Tester les plans réels S3 540×960 demi (lot1, bloc0/1/2/conf + encodeur) et
   le mode plein choisi, sur vraies sources, comparer les octets/PTS et les
   intermédiaires. Provoquer une croissance d'arène, vérifier l'épreuve
   seek/coupe/EOF, absence de DeviceLost, et lancer Compute Sanitizer si
   disponible. Les plans du petit fixture ne qualifient pas 1080p.
4. ABBA sous verrou GPU : maintenir route/poids/cache/qualité/mêmes plans,
   direct vs graphes, puis comparer à l'ancien module sur la même route. Le
   natif sélectionné au chargement est un autre axe à qualifier séparément,
   pas un gain imputable aux capsules. Archiver inspection moteur, captures,
   rapports p95/VRAM/présentation et tous cas négatifs.

**Arrêt** : écart numérique non expliqué, erreur GPU durable, replays absents
ou régression de cadence à même route. Aucun assouplissement du seuil de
qualité, de la limite de huit contextes ou des replis pour faire passer le banc.
