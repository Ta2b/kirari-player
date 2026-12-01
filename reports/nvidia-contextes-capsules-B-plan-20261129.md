# Lot B — capsules des chaînes TensorRT + CUDA

Contre-expertise statique du 29/11/2026, complément au [plan A/B](nvidia-contextes-capsules-plan-20261129.md). Le lot A a passé sa qualification ciblée sur RTX 4070 Ti avec TensorRT 11.3 (SPAN NCHW FP16 fixe et dynamique, 1 836 assertions). Cela ne qualifie ni les chaînes mixtes, ni les plans HWC8 avec auxiliaires non nuls, ni la performance du lecteur. Aucun nouveau chronométrage dans cette revue.

**Objectif :** conserver les routes hybrides et leurs noyaux CUDA, tout en retirant le contexte direct de toutes les captures TensorRT. Ne pas modifier les poids, les formats, l'ordre des kernels ni les seuils de qualité. Commencer par l'infrastructure B1, puis migrer les consommateurs B2 et les essayer sous une seule porte de livraison.

## B1 — Infrastructure commune

### Ressources et invariants

- Extraire de A un `TrtCapturedCall` non copiable : `IExecutionContext` kUSER_MANAGED, bindings immuables, auxiliaires dédiés, signature du moteur et de l'occurrence (adresses effectives E/S, formes validées, stream, arène objet/adresse/génération), jeton de résidence propriétaire. Le même plan exécuté deux fois dans un graphe possède **deux** contextes, même si ses formes ou certaines adresses coïncident.
- `TrtEngine::prepare_call` valide et admet hors capture ; la zone d'activation existe déjà et suffit (taille majorante du moteur). Aucune réserve, aucun changement de profil, aucune reconfiguration de bindings pendant la capture. Le jeton est acquis avant création du contexte et rendu seulement après destruction du contexte. Réutiliser les primitives de création de A, sans second chemin concurrent.
- Un slot `FusedGraphs` possède le graphe exécutable, la liste ordonnée d'appels, une référence à l'arène, un stream et un événement de fin de chaîne. Destruction exec → contexte(s) → auxiliaires, après preuve de fin. L'événement est **par chaîne**, non par occurrence ou rejeu.
- Les contextes capturés et directs sont distincts. `enqueue_plain` devient exclusivement direct, avec suivi de la dernière soumission et de la transition stream/arène comme A ; contrôle Debug/qualification que le stream n'est pas en capture. La même arena et ses scratch restent sérialisés par `LaneHazards` et les chaînes existantes ; aucune nouvelle concurrence GPU.
- Préserver les graphes natifs purs avec liste vide, zéro contexte TensorRT et leurs capacités logiques actuelles. Une seule interface de dispatch (`Direct/Warm/Capture`) pour les appels mixtes ; une voie native sans TensorRT peut rester légère. Pas de setter, d'allocation ni de vérification CUDA additionnelle par hit sauf celles déjà nécessaires pour préparer la chaîne hôte.

### Transitions du registre

| Étape | Contrat |
|---|---|
| Direct | Contexte de secours uniquement ; exécution réelle, une seule fois. Premier calcul utile direct pour amorcer le repli. |
| Warm | Prépare un appel par occurrence traversée, dans l'ordre, en exécute réellement les kernels. Pose une marque après la chaîne. |
| Capture | `NotReady` sur la marque de warm : direct pour ce ticket, conserve le warm. Quand prête, reposer les auxiliaires des occurrences **avant** BeginCapture, puis consommer la liste immuable et vérifier signature et cardinal final. |
| Replay | Seulement lancement du graphe, sans rappel du corps ou enregistrement d'événement par hit. |
| Retrait | Invalide immédiatement ; enregistre une marque sur le stream d'origine, sonde la fin, destruction. Un slot en retrait compte encore comme résident. |

Un refus d'admission avant l'enqueue d'une occurrence de warm entraîne l'exécution directe de cette occurrence puis du suffixe ; le préfixe déjà soumis ne doit pas être répété. En fin de chaîne, retirer la liste incomplète et temporiser la clé (pas une erreur de capture). Si la première utilisation directe d'un sous-moteur n'a pas encore été amorcée, notamment après une nouvelle route d'essai, la faire utilement puis réessayer au prochain ticket, sans monopoliser la réserve. Une erreur de calcul ou de device perdu est remontée, pas compensée par un nouveau calcul.

Si la capture diverge de la liste préparée ou échoue sans erreur collante, terminer `EndCapture`, détruire le graphe, rewarm/retire et exécuter **une seule** chaîne directe (aucun kernel capturé n'a tourné). Si un launch échoue, reprendre le contrat de A et traiter les erreurs collantes avant tout repli. Le plan de secours n'est pas déclaré corrompu par un refus d'admission.

`clear` invalide et retire sans bloquer la lecture ; `clear_and_drain` attend aux frontières de durée de vie (fin d'essai, changement de propriétaire, fermeture). Si un ancien slot de même index reste en vol, direct puis rewarm, jamais création d'un emplacement physique supplémentaire. Collecter les retraits seulement lorsqu'il y en a. Un drain sans aucune preuve de fin GPU ne doit pas permettre la réutilisation silencieuse du backend/arène ; préserver un `DeviceLost` de l'essai en priorité.

### Clé, activation et génération

Compléter les sept champs actuels `FusedGraphs::Key` par stream, identité objet de l'arène et scratch offset explicite, conserver adresse/génération et tous les discriminants de variante. RIFE : `encode_hybrid_` n'est pas explicite dans la clé actuelle (invalidation manuelle) ; le rendre discriminant ou faire une époque de route. Si les valeurs L2 changent dans la séance, leur simple booléen ne garantit pas les mêmes paramètres capturés : invalider lors du changement. DRBA : variante de queue et disposition de scratch changent avec la route ; invalider. TFix : table des adresses reste uploadée hors graphe, voie native/disposition dans la clé.

- Déclarer `arena->used(parent, own_activation_)` (ou maximum effectivement requis et calculé hors capture) avant lancement, même lors des hits. Conserver `wrote` et `keep` historiques, `keep` sur succès seulement. `region_offset` décide du scratch ; les activations de tous les contextes se réutilisent sous lui.
- Les `reserve` de l'arène backend rendent l'ancienne adresse derrière les voies ; les générations rendent les anciens graphes non lançables. La référence à l'objet ne garantit pas la vie de l'ancienne adresse. Les streams privés d'essai ne sont pas couverts par `free_after_lanes` : attendre leur fin avant un reserve/release, ou utiliser une zone privée à l'essai. Sur la voie de lecture, pas de synchronisation générale supplémentaire si libération ordonnée et retrait par marque sont acquis.

### Saturation : contrainte et alternatives

Garder la garde d'admission 256 Mio de A (provisoire, non qualifiée sur petites cartes) et **huit contextes résidents par moteur TensorRT**, y compris ordinaires, mixtes et retraits. C'est un plafond de nombre, non une borne mémoire exacte ; relever contextes alloués, VA/VRAM de pointe, mémoire libre, admissions et refus. Aucune augmentation sans mesure. Un RIFE `Both` utilise deux jetons de son encodeur, les autres blocs un chacun.

**Risque concret de la politique actuelle :** RIFE a 64 clés logiques. Avec un plafond physique de huit contextes par moteur, le registre peut conserver des capsules qui ne servent plus sans devenir logiquement plein ; les nouvelles clés sont alors refusées à chaque réessai. La période de vieillissement de 64 × capacité ne résout pas cette pression si le registre n'est jamais rempli. Un nouveau jeu d'adresses sans changement d'arène suffit.

Deux politiques crédibles, à départager sur distribution de clés et churn réels :

1. Conserver la capacité logique et, sur refus **de jeton**, retirer uniquement une capsule ancienne qui détient un jeton de ce moteur saturé. Ne pas chasser une capsule chaude ; un retrait en vol ne libère pas le jeton. Cela conserve les graphes natifs purs et les variantes mixtes à occurrences différentes, mais ajoute une politique d'éviction ciblée.
2. Limiter séparément la capacité logique des seules chaînes contenant TRT (p. ex. 4–8 slots selon occurrences), garder les capacités RIFE64/DRBA16/TFix4 pour le natif pur. Plus simple, mais peut réduire les hits pour des variantes `Both/Second/None` ou réintroduire du churn.

Ne pas globalement couper les hits prêts pour une admission refusée. Un préfixe déjà chaud sert toujours le calcul ; temporiser la clé concernée. Une politique d'admission après deux touches est une piste ultérieure si les clés transitoires monopolisent les jetons, pas une optimisation acquise.

### Tests B1 (RED d'abord)

- CPU : ordre des occurrences et deux occurrences du même moteur, signature divergente, préparation partielle puis suffixe direct sans doubler le préfixe, erreur d'enqueue sans rerun, warm différé, mark not ready, retrait en attente, réadmission et saturation par moteur. Force direct durable, une clé prête reste prête pendant un refus ailleurs. Éviction stale sans chasser une clé active. Utiliser une couture de test pour les événements et allocations, pas d'environnement produit.
- GPU `[.trt_fused_capsules]` : petit plan réel, chaîne de deux occurrences du même moteur (A/B distincts), intercalage d'un direct C, sorties empoisonnées, parité bit à bit, vraies captures/rejeux prouvés par compteurs. Saturation/retrait en vol, nouvelle clé après croissance de zone, stream différent, fin scratch. Ajouter HWC8 et auxiliaires non nuls dès plan disponible/inspecté. Tester erreur de capture/launch avec injection contrôlée si possible.
- Natif-only : zéro contexte TensorRT et capture/rejeu réels, variantes historiques ; clearance et ablation direct. Aucun bénéfice annoncé par le seul passage de ce test.
- Rejouer le test A `[.trt_capsules]` 11.3 ; vérifier compilation MSVC et package ciblé plus tard. Contrôle statique des sites : après B2, `enqueue_plain` n'apparaît que dans le dispatch Direct / TFix encodeur direct et essais explicitement directs ; aucune capture brute de celui-ci. Les `cudaStreamBeginCapture` natifs purs demeurent valides.

## B2 — Familles et essais

Inventaire exact (lignes au moment de la revue, à confirmer si le fichier bouge) :

| Fichier | Site et contrat |
|---|---|
| `rife_fused_engine.cpp:182-195,255-274,277+,469-497` | `run_trt_encoder` A/B (encode_ ou corps hybride `encode_body_` + tail CUDA), `run_block` B0…B4, `run`, `enqueue_chain`. Maximum sept occurrences ; `Both/Second/None`, a_slot, warm first block, fenêtre et fin fusionnée. Threader le dispatch sans changer les kernels. |
| `rife_fused_native.cpp:204-231` | `run_piece` des essais utilise les mêmes helpers. Déclarer les activations à l'appelant, pas dans une capture. |
| `rife_native_trial.cpp:184-205,218,299` | `capture` brute fait kReps=2 ; deux appels préparés si TRT, ne jamais capturer le direct. Remplacer l'Exec nu par un graphe possédant ses calls (ou `FusedGraphs` local à la variante, capacité1). Les variantes native-only et le profil de couches `:376` restent natifs. |
| `rife_native_mix.cpp:195-218,223-238,241+,362+` | Essai encodeur hybride, changement/renoncement route, `keep_route` détruit actuellement les autres réseaux avant `forget_passes`. Drainer avant suppression des ressources (contextes et poids), y compris sortie anticipée. Chaque Pair scratch a une garde. |
| `drba_fused_engine.cpp:211-319,378-392` | Encode batch3 (`:249`) seulement en non-times_only, blocs (`:282`) sauf B2 natif, `scalar_time`, image ou flot/masque. Max quatre occurrences. |
| `drba_fused_native.cpp:96,111,165` | Graphe local du B2 mode 0 appelle TRT ; modes1/2 sont natifs direct/reuse. Migrer ensemble. La règle de choix `captures==3` reste une preuve symétrique. |
| `tfix_fused_engine.cpp:112,251-296,299-342` | Encodeur TFix seul direct (pas de capture) ; fenêtre 3 blocs + tête conf (`:272,294`), ou natif. Table uploadée en dehors du graphe, disposition dépend route. |
| `tfix_fused_native.cpp:216+,300-309,351-439` | Essais encodeur/fenêtre sur scratch, alternance arènes privées/voie. `back_to_trt:361-363` détruit native_ avant invalidation : inverser. Drainer avant changement layout/reserve en essai, avant chaque remplacement du net. |
| `gmfss_fused_trial.cpp:71-80` | `FusedGraphs` du PixelShuffle natif : aucune occurrence TRT, ne pas lui imposer d'allocation de contexte. Les essais GMFSS ordinaires A ont déjà leur frontière `finish_trial`. |

### Points de durée de vie (P1)

Les parent RIFE/DRBA/TFix possèdent `TrtEngine` et nets natifs ; leur `FusedGraphs` doit rendre toutes ses capsules avant ces propriétaires. Les destructeurs existants ne font que `drop_region` (RIFE `:30`, DRBA `:20`, TFix `:122`) : drainer avant le drop. Une garde d'essai générique prend le parent `FusedGraphs` et ses moteurs directs, se déclare après Scratch, et nettoie dans cet ordre : graphe/calls → `finish_trial` des directs → destruction Scratch/stream. Sur succès, remonter le résultat de nettoyage ; sur refus ou exception, même garde. Le lot A a déjà montré une erreur de handle si cette frontière est oubliée. Un simple `cudaGraphExecDestroy` ne prouve pas que ses contextes, poids ou tampons sont hors d'usage GPU.

`keep_route`, `back_to_trt`, `use_native` et les retours d'échec doivent pouvoir propager un drain refusé ; ne pas s'en remettre à la destruction de `ChainEngines`. La qualification temporaire doit terminer avant de reprendre une arène de voie. L'événement de fin de chaîne couvre les auxiliaires si TensorRT termine son enqueue en reconnectant le stream principal, comme confirmé par l'en-tête local pour A.

### Chronos de sélection : éviter un biais de route (P1 de qualification)

Le warm nouvellement asynchrone rend certains chronos existants non probants. `rife_fused_native.cpp:142-145`, `gmfss_trial.h::times` et `tfix_fused_native.cpp:382-388` enfilent des passes sans synchroniser chacune des premières chauffes. La marque Warm peut rester `NotReady` au moment de mesurer. La nouvelle préparation doit chauffer et synchroniser **hors chrono**, puis vérifier qu'un vrai graphe prêt se rejoue lors de la fenêtre chronométrée. Le chronométrage des variantes ne doit pas utiliser un mélange asymétrique de direct et replay.

- RIFE : lors de `trial_times` par route, amorcer `Both` en direct puis warm/capture/sync les deux clés `Second` d'emplacement A, qui sont les clés réellement mesurées. Avec deux ou trois routes, capturer tous les `Both` transitoires pourrait épuiser les huit jetons de l'encodeur avant les variantes utiles. Au changement de route, conserver les clés valides si le propriétaire et layout sont identiques ; sinon drainer avant mutation.
- `RifeNativeTrial::capture` : aider par le même slot prepared que B1. Deux occurrences de l'encodeur/bloc. Si préparation/capture refusée pour une variante, comparer toutes les variantes du morceau (ou de l'encodeur hybride) en direct, ou refuser le benchmark ; pas de décision plus favorable uniquement à une route. Les variantes natives pures sont inchangées.
- DRBA B2 : vérifier trois captures réelles si chronométrage graphes. Ne pas assouplir la garde de validité pour sauver la route native.
- TFix fenêtre : `use_native` change la disposition et l'arène à chaque alternance ; réchauffer et capturer en dehors de la fenêtre de mesure. Si une variante ne capture pas, comparaison symétrique directe ou refus expliqué.

### Tests B2

- RIFE `[.rife_fused]` + `rife_fused_encode_test.cpp`: même route en direct/captures, `Both/Second/None`, A/B, hybride encodeur, natif intégral, TRT complet/mixte, blocs initiaux repris et fenêtre, sorties image et flow/mask, test du keep avec SPAN intercalé. Captures et hits prouvés, poison de sorties, parité bit à bit d'ordonnancement ; qualité de la route native reste son oracle existant.
- DRBA `[.drba_fused]`: deux paires, times_only et scalar_time, natif tail ou TensorRT, image/flow/mask, essai B2 ; changer les entrées à adresse égale.
- TFix : encodeur direct, fenêtre sur table variable, layout natif/TRT, sortie et Y2/conf, arène privée/voie ; test copie de table hors graphe.
- Qualification des changements de propriétaire et flux : suppression de `encode_body_/tail_`, keep_route, remplacement du natif TFix, erreur de warm après plusieurs sous-moteurs, retour anticipé de scratch, génération et changement de voie. Pas de capsule en vie après son dernier consommateur ou sur un stream détruit. Compter les réadmissions, caps et les retraits.

## Gate finale

Ordre de livraison : B1 API/registre + tests de capsule mixte → B2 familles et essais → revue de tous appels `enqueue_plain` et `cudaStreamBeginCapture` → build/tests ciblés, parité et qualification réelle. Ne pas considérer l'intermédiaire A/B1 comme un backend globalement conforme tant qu'une capture de contexte direct demeure dans les essais. Si livraison intermédiaire indispensable, désactiver uniquement les captures contenant TRT non migrées (y compris au chargement), garder le natif pur et comparer les variantes symétriquement.

Après tests de justesse, Release sous verrou GPU : ABBA direct/capsules de la **même recette** (choix natif/recette figé pour isoler ce changement), même plan/format/GPU, sondes taux de hits, réchauffements, retraits, refus de jetons et pics de contextes, démarrage, temps GPU et CPU, p50/p95/p99, pertes/répétitions et présentations réelles, VRAM de régime/pointe. SPAN + RIFE hybride 1080p ×2 + HDR/écran, DRBA/TFix si disponibles, autres plans ordinaires non régressés. Vérifier les seuils de garde sur 6–8 Gio, auxiliaires non nuls, dimensions et plateformes ; un résultat Ada ne qualifie pas Windows/Ampere/Blackwell. Inspector et parité avant tout gain. Une augmentation du plafond ou une nouvelle politique de staging/copie n'est décidée qu'à partir de ces résultats, pas de la seule réussite du microbanc.
