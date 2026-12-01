---
name: kirari-gpu-bench
description: Concevoir, lancer ou relire un banc GPU de Kirari (CUDA, TensorRT, Vulkan, performances de lecture ou de noyaux). Pour la fidélité visuelle seule, utiliser kirari-video-quality.
---

# Banc GPU de Kirari

- Partir de `CLAUDE.md`, de `docs/banc-qualite.md` et des scripts pertinents de `tools/bench/`. Fixer le témoin, la commande, les poids, le commit, le mode de rendu, le runtime et les échéances avant les passages. Mesurer sur un binaire Release et sur le GPU cible.
- Garder un seul essai GPU à la fois, y compris les constructions TensorRT qui chronomètrent leurs tactiques. Employer ABBA répété ou un protocole équivalent, avec préchauffage et états froid/chaud ou neuf/réutilisé documentés.
- Passer du noyau au bloc avec son consommateur, puis à la chaîne combinée. Distinguer coût GPU, attente de slot, échéances et images réellement présentées. Quand le compositeur ne renseigne pas une présentation, garder un compteur distinct. Rapporter p50/p95/p99, répétitions et VRAM avec le périmètre exact.
- Utiliser Nsight Systems pour le chemin critique puis Nsight Compute pour un noyau ciblé. Décider sur des passages sans profileur. Garder les données brutes dans des fichiers et qualifier les modifications de noyaux avec Compute Sanitizer si disponible.
- Archiver l'exécution, y compris les essais perdants. Séparer les mesures, les estimations de plafond et la qualification encore à faire.
