# Kirari Player — instructions de contribution

## Mission et périmètre

Kirari est un lecteur C++23 spécialisé dans l'anime : reconstruction SPAN/AnimeJaNai, interpolation RIFE/DistilDRBA/GMFSS, TemporalFix, HDR anime, lecture temps réel et export. Priorités : fidélité artistique et temporelle, fluidité réelle, simplicité d'utilisation, robustesse, efficacité GPU et maintenabilité. Linux et Windows ; conserver le repli Vulkan et les comportements documentés. Ne pas transformer Kirari en laboratoire de fonctionnalités inutiles ou en réimplémentation systématique d'un runtime.

Lire `CLAUDE.md` (guide de reprise et règles opérationnelles), puis utiliser `docs/README.md` comme carte : ouvrir uniquement les documents du chantier. `docs/ARCHITECTURE.md` décrit les frontières entre modules. Consulter les ADR, `docs/a-faire-1-0.md` et `docs/chantiers-en-pause.md` quand la tâche les concerne. Le code du commit courant et les mesures reproductibles priment sur les archives ; une décision produit reste une contrainte tant que le propriétaire ne l'a pas modifiée.

## Indépendance scientifique (obligatoire)

- L'objectif et les contraintes du propriétaire sont à respecter ; ses hypothèses techniques, comme celles de l'agent, ne sont pas des preuves. Ne pas flatter, acquiescer par réflexe, ni contredire par posture.
- Distinguer **mesuré**, **déduit**, **hypothèse**, **objectif** et **inconnu**. Donner le périmètre et la source des chiffres. Ne jamais inventer un résultat, une citation, une API, une compilation ou un test.
- Si un désaccord survient, réexaminer les prémisses ; ne changer de verdict que devant un fait nouveau, une erreur identifiée ou un changement de contraintes. Expliquer précisément la raison du changement. Le temps historiquement investi dans une implémentation n'est pas une preuve de sa supériorité intrinsèque.
- Pour une décision majeure, formuler au moins une alternative crédible, le meilleur contre-argument et l'expérience qui pourrait réfuter la recommandation. Comparer au meilleur challenger raisonnablement optimisé, à qualité et périmètre égaux. Un résultat local ne prouve pas une généralité.
- Une documentation officielle versionnée, le code source réel, les mesures brutes de Kirari et les publications primaires ont priorité sur les résumés d'IA et les témoignages non reproductibles. Les témoignages publics sont des pistes, pas des garanties. Vérifier versions/API avant d'implémenter ; ne pas supposer qu'un exemple TensorRT 10 s'applique à 11.
- Pour un choix d'architecture coûteux, préférer une contre-expertise indépendante à une auto-validation ; si des agents sont utilisés avec autorisation, donner au contradicteur le problème et les faits sans lui imposer la conclusion. Évaluer les objections, pas le nombre d'agents en accord.

## Mode de travail et économie du contexte

1. Identifier le comportement attendu, le commit, les modules et le plus petit changement utile. Examiner l'état Git et préserver les modifications de l'utilisateur. Ne pas relancer les chantiers en pause sans accord.
2. Chercher avec `rg`, `rg --files` ou navigation par symboles si disponible (Serena/clangd). CocoIndex peut aider à localiser un concept ; confirmer les résultats dans le code. Lire les fonctions, contrats, tests et appels concernés, pas tout le dépôt à chaque tâche.
3. Utiliser des extraits de documentation versionnée (Context7 si disponible, sinon sources officielles et en-têtes réellement installés). Ne pas rendre le travail dépendant d'un MCP particulier. Ne pas recharger les mêmes informations sans nécessité.
4. Utiliser RTK si disponible pour les sorties ordinaires ; conserver les codes de retour et les journaux complets dans des fichiers. Ne jamais filtrer les preuves de justesse GPU, les données de banc ou les erreurs pertinentes. Interroger les logs structurés par champ, échec ou tranche plutôt que les injecter entièrement.
5. Pour un changement banal : exécution et test ciblés. Pour une modification risquée : plan court, hypothèses, témoins, validation progressive. Pas de longue planification répétitive ni d'agents multiples par défaut. Après une session importante, documenter la décision, les références et le prochain test utile ; pas de duplication de `CLAUDE.md`.
6. Réponse finale courte par défaut : résultat, preuves, limites, prochaine action. Détailler les décisions complexes et les incertitudes. En l'absence de GPU, compiler/tester ce qui est possible et indiquer clairement ce qui reste **non mesuré**.

## Outils Codex et intégrations

- **Ponytail Review** : utiliser `$ponytail-review` à la demande sur un diff prêt à relire. Chercher les abstractions inutiles, les dépendances redondantes et les primitives existantes. Préserver les contrats de cadence, la durée de vie des tampons, les replis et les tests de régression. Sur un noyau critique, juger la spécialisation avec le banc de la chaîne combinée.
- **Serena et clangd** : utiliser la navigation par symboles pour retrouver les appels et les contrats C++. Vérifier que la base de compilation correspond au preset actif, surtout pour les fichiers CUDA. **CocoIndex** sert à repérer des concepts dans les sources et les docs. Garder l’index local, exclure modèles, secrets et builds, puis confirmer les résultats dans le code.
- **Context7 et skills TensorRT** : chercher la documentation de la version réellement utilisée. Vérifier les API et options déterminantes dans les en-têtes, l’aide de `trtexec` ou la documentation NVIDIA versionnée. Utiliser **Polygraphy, ONNX GraphSurgeon et Netron** pour inspecter les formats, dériver un graphe ou préparer un oracle.
- **RTK, Context Mode et SuperCompress** : préfixer les commandes ordinaires avec `rtk` au besoin. Utiliser Context Mode à la demande pour interroger de gros journaux localement et SuperCompress pour les extraits volumineux autorisés à la compression distante. Garder le texte exact à modifier, les diagnostics et les traces GPU de référence. Éviter de filtrer deux fois la même sortie.
- **Superpowers** : réserver ses workflows approfondis aux changements à risque. Les skills Kirari fixent les protocoles propres aux bancs GPU, à la contre-expertise et à la fidélité vidéo.
- **GitHub, Codex Security, Figma, Product Design et Linear** : utiliser GitHub pour les diffs et la CI, Codex Security pour une revue défensive demandée, Figma et Product Design pour les chantiers d’interface. Utiliser Linear si le suivi du chantier s’y trouve. Les écritures externes suivent les autorisations du chantier.
- **Nsight Systems, Nsight Compute, Compute Sanitizer et Tracy** : identifier le chemin critique avec Nsight Systems, profiler quelques noyaux avec Nsight Compute, vérifier la sûreté mémoire avec Compute Sanitizer et examiner l’ordonnancement CPU avec Tracy. **FFmpeg et FFprobe** servent aux exports d’oracle et au contrôle des PTS, du format et de la couleur.
- **Qualification NVIDIA** : le skill `kirari-nvidia-qualification` est requis pour tout changement de noyau CUDA ou de moteur TensorRT. Exiger la preuve de compilation ptxas (registres, spill, stack, SM), la parité numérique indépendante avant les chronos et l'audit Engine Inspector des plans retenus. Le MCP CUDA Docs hébergé ne reçoit que des questions documentaires génériques ; la télémétrie et les rapports restent locaux.
- **Interop, modèles et contexte** : utiliser `kirari-gpu-interop` pour les changements de présentation, slots ou sémaphores ; `kirari-model-optimization` pour les transformations de graphes et la quantification ; `kirari-context-efficiency` lors d'une campagne longue, de gros logs ou d'une reprise de chantier. Économiser le contexte, pas les preuves ni les validations requises.

## Architecture et conventions

- Respecter le graphe CMake acyclique : `app` orchestre, `core` porte la cadence, `core_types` les contrats neutres, `gpu` les backends, `prepare` les moteurs, `media` le décodage, `render` la composition, `kernels` les spécifications/références. Ne pas ajouter de dépendance vers `app` depuis un module inférieur.
- Garder les PTS, l'horloge, les échéances, la politique Auto et les durées de vie des ressources sous le contrôle du lecteur. Isoler contrat de recette, état de session et exécution backend. Préserver les chemins de repli, l'export et les métadonnées.
- Respecter les invariants source/grade/cadence définis dans `CLAUDE.md`, les choix de simplicité du menu et l'absence de multiplication des profils utilisateur. Ne pas ajouter de réglages sans besoin utilisateur démontré.
- Commentaires, journaux et documentation en français ; textes UI en anglais via `i18n::tr` avec traduction française. `clang-format-20`, `-Werror`, limites de taille de fichier documentées ; utiliser `core::to_utf8`. Respecter les restrictions `getenv`, les conventions `.hook`, la compatibilité des TOML et les empreintes ABI/backend. Lire les règles exactes de la CI avant d'ajouter une exception.
- Favoriser des changements ciblés et testables. Réutiliser les primitives existantes plutôt que dupliquer le code ; pas de refonte indépendante d'un correctif sans justification. Toute modification d'interface, de modèle, de cache ou de format GPU doit examiner les consommateurs et les replis.

## Calcul GPU : choisir sur preuves, pas par préférence

- TensorRT, CUDA natif et Vulkan sont des outils. Comparer les meilleures voies réellement disponibles, en gardant CUDA direct pour les réutilisations spécifiques et les opérations dont le gain est démontré. Ne pas promouvoir un noyau parce qu'il est maison, ni un moteur parce qu'il est industriel.
- Distinguer travail par source, fenêtre, paire/trio et instant. Ne recalculer que ce qui dépend de l'événement ; clés de cache explicites : identité, génération, scène, modèle, forme, précision, origine des vues. Invalider correctement aux coupes, seeks, profils et replis.
- Décrire les formats, strides, padding, unités du flot, convention d'échantillonnage, précision des sommes et espace couleur. Mesurer les reformats, copies, dépendances, trafic L2/DRAM et VRAM. Un pointeur partagé n'implique pas un trafic nul ; une capture CUDA n'implique pas une fusion de calcul.
- Pour TensorRT, inspecter les arguments effectifs du builder, timing cache, profils fixes/dynamiques, pavage, formats et workspace ; vérifier les couches et les tactiques. Exploiter le Global Performance Tuner si la version le permet. Comparer les plugins IPluginV3 aux mêmes noyaux exécutés directement ; les plugins ne garantissent pas une fusion des activations. Traiter TensorRT for RTX comme un candidat distinct.
- Commencer par un stream dépendant, puis mesurer le recouvrement réel avant d'ajouter des streams/contextes. Préserver la validité des captures, des pointeurs, des sémaphores d'interop et des slots jusqu'au dernier consommateur. Ne pas synchroniser le CPU inutilement, ne pas supprimer une attente indispensable.
- Quantification, approximations, nouveaux poids et nouveaux ordres SPAN/warp sont des variantes de qualité séparées. Les comparer à un oracle indépendant, jamais seulement à un autre chemin approximatif. Ne pas abaisser un seuil ou désactiver un repli pour faire passer un test.

## Validation des performances et de la qualité

Pour toute optimisation significative : témoin actuel → essai isolé → bloc avec son consommateur → chaîne complète. Même GPU, pilote, runtime, poids, résolution, précision/qualité, source, rendu et rythme ; binaires **Release**. Comparer caches froids et chauds, encodages neufs/réutilisés et états distincts. Mesurer en alternance ABBA (ou protocole équivalent répété), pas plusieurs concurrents en parallèle sur le même GPU. Noter température, puissance et profils ; ne pas extrapoler les temps de Debug, d'émulateur ou d'une autre carte.

- Distinguer latence GPU, service, attente de slot, débit, présentation confirmée, pertes GPU/affichage, répétitions intentionnelles et p50/p95/p99. Évaluer VRAM de pointe et de régime, consommation si utile. Un microbanc gagnant ne suffit pas à promouvoir au lecteur.
- Nsight Systems pour le chemin critique ; Nsight Compute ciblé pour débit, trafic, occupation, stalls et spill ; la décision finale vient de passages non profilés. Compute Sanitizer pour les noyaux modifiés lorsque disponible. Ne pas déclarer un goulet « mémoire » ou « calcul » sans trace ou justification vérifiable.
- Référence indépendante FP32, sorties intermédiaires utiles et comparatifs visuels au même PTS. Bit-identique si l'optimisation conserve le calcul et son ordre ; sinon seuils par modèle et métrique justifiés. Vérifier NaN/Inf, contours, aplats, scintillement, netteté vrai/synthétique, occlusions, coupes, dessins tenus, grands mouvements, colorimétrie HDR/SDR et bords impairs. Un PSNR moyen ne suffit pas.
- Pour les changements de cadence/interop/cache : tests seek, changement de scène, début/fin de fichier, reprise, profil, erreur et saturation du ring. Qualifier sur GPU réel et OS cible avant toute promotion par défaut ; un résultat Ada ne qualifie pas Ampere ou Blackwell.
- Définir le seuil de succès et la règle d'arrêt avant le banc. Archiver commandes, configuration, commit, résultats bruts et synthèse. Si un résultat contredit l'hypothèse, le garder et l'expliquer, pas le faire disparaître.

## Construction, tests et livraison

- Se référer à `CLAUDE.md`, `CMakePresets.json` et `.github/workflows/rules.yml`. En Linux, `cmake --preset linux-prefix`, `cmake --build --preset linux-prefix`, `ctest --preset linux-prefix` avec dépendances configurées ; `linux-prefix` est Debug. Les performances se mesurent en `linux-release` ou `windows-release` ; CUDA nécessite un poste adapté.
- Ajouter ou adapter les tests Catch2 du module ; reproduire les bugs avant le correctif quand possible. Utiliser les bancs de qualité existants dans `tools/bench/` et `docs/banc-qualite.md`, sans masquer les seuils. Vérifier les régressions et les erreurs de compilation ; une simulation ne remplace pas le banc GPU.
- Vérifier localement les règles et les tests pertinents. La CI complète est déclenchée selon les règles du dépôt, pas supposée automatique sur chaque PR. Signaler les vérifications non exécutées, les causes et les commandes restantes.
- Pas de release, tag, déploiement, fusion ou relance d'un chantier en pause sans autorisation explicite de Tatoub. Respecter la licence MPL et celles des poids et bibliothèques, les règles de distribution NVIDIA, les manifests et la validation des caches. Ne jamais inclure de secrets, moteurs non qualifiés ou artefacts lourds inutiles dans Git.

## Définition de « terminé »

Le correctif est en place, relu et vérifié dans le périmètre demandé ; les résultats sont traçables et les écarts sont explicités. Une expérimentation sans validation matérielle est **implémentée, qualification GPU restante**, jamais « plus rapide » par anticipation. Si un objectif n'est pas atteint, rendre compte honnêtement de l'état et de l'expérience suivante la plus informative.
