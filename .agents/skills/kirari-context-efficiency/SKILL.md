---
name: kirari-context-efficiency
description: Keep long-running Kirari coding, benchmarking and research sessions token-efficient without losing correctness evidence. Use for large builds, logs, diffs, multi-step objectives, code navigation and handoffs.
---

# Contexte efficace sans sacrifier les preuves

- Définir le prochain jalon et le fichier/contrat à examiner. Lire `CLAUDE.md` puis la carte `docs/README.md`, seulement les documents du chantier. Préférer Serena/clangd pour les symboles, `rg -l` puis les extraits exacts ; CocoIndex seulement pour localiser. Ne pas charger l'ensemble du dépôt, un énorme diff ou un fichier déjà lu.
- Faire analyser les traces et les logs en local : résultats bruts dans un fichier, code de retour et quelques lignes décisives dans le contexte. `rtk` pour les sorties ordinaires seulement, context-mode pour filtrer, compter et indexer localement. Ne pas filtrer une preuve de justesse, une erreur complète utile ou un résultat GPU brut à archiver ; ne pas appliquer deux filtres au même flux.
- SuperCompress : suivre les règles AGENTS sur les gros résultats ; aucune compression du texte utilisateur ou du code à patcher. Pas de contenu sensible, poids, traces vidéo, secrets ni code privé vers un fournisseur de compression. Préférer un résumé local structuré si l'envoi externe n'est pas autorisé.
- Pour les plans et benchmarks, conserver un manifeste court et une matrice exigences→preuves dans le dossier de résultats. Après une étape, noter uniquement résultat, fichier/commande, incertitude et prochaine action. Avant reprise, lire ce checkpoint et vérifier l'état réel au lieu de répéter l'exploration.
- Préférer une courte commande ciblée et un seul banc GPU séquentiel à des répétitions coûteuses. Attendre un job vivant par son handle, ne pas relancer sur simple timeout ; ne pas répéter les états inchangés. Ne pas lancer d'agents multiples par défaut. Les quotas et limites utilisateur restent des contraintes ; vérifier leur solde avant une campagne longue.
- Les réductions de tokens portent sur le contexte, jamais sur les tests nécessaires, les seuils, la vérification des API, les données brutes, les mesures de fidélité ou l'audit final.
