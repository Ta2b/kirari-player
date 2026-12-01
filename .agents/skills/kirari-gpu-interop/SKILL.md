---
name: kirari-gpu-interop
description: Qualify CUDA/Vulkan interoperability, FFmpeg NVDEC surfaces, libplacebo presentation, semaphore and ring-slot lifetimes, and real-time GPU scheduling in Kirari Player.
---

# Interop et présentation Kirari

- Lire `docs/ARCHITECTURE.md`, les contrats du ring et les chemins CUDA/Vulkan réellement concernés. Dessiner le cycle producteur → slot → consommateur → libération avec propriétaire, PTS, génération, dernier lecteur et signalement. Ne pas supposer que le partage de pointeur élimine la copie ou le trafic DRAM.
- Vérifier UUID de GPU, formats, strides, alignement, allocation/export/import, familles de files, type de sémaphore (binaire/timeline), valeur et sens des signalements, réutilisation après la dernière consommation, visibilité et transitions de layout. Ne pas remplacer une dépendance GPU indispensable par une hypothèse de cadence.
- Tester le témoin et le changement à parité : saturation, slots sautés, seek, coupes, fin/début, changement de recette, erreur/repli, export et arrêt. Utiliser Vulkan Validation Layers et Compute Sanitizer selon le périmètre, préserver le repli Vulkan.
- Nsight Systems : mesurer chemin critique et chevauchement avant d'ajouter des streams ; Nvtx par source/pair/instant, attente de slot, disponibilité, GPU→soumission et GPU→présentation. RenderDoc pour vérifier texture/layout/composition, pas pour conclure sur les performances. Passages ABBA non profilés sous verrou GPU.
- Avant une lecture mesurée, vérifier écran déverrouillé, mode physique, backend de présentation et retours du compositeur. Compter séparément soumissions, feedback confirmé/écarté, nouvelles images, répétitions et échéances manquées. Les retours écartés ne sont pas des présentations. Aucun débit visible sans preuve correspondante.
- Sauver traces, commandes, versions et résultat brut localement ; seuils/qualité selon `kirari-nvidia-qualification` et `kirari-video-quality`. Ne pas envoyer de données de l'utilisateur à des services de profilage distants.
