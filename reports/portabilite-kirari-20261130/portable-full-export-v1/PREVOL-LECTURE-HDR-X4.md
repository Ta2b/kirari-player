# Prévol de lecture SPAN ×2 et RIFE 4.25 ×4 en 4K HDR

Le passage reprend le même épisode SDR 1080p et la fenêtre 220–226 s du comparatif ×2. `ffprobe` retrouve les PTS source à 24000/1001 i/s. La grille de lecture fixe cible 96000/1001 i/s, soit 95,904 i/s. Le harnais exige des PTS réellement confirmés par Wayland aux quarts de l’intervalle entre deux sources et des fenêtres média équivalentes entre les passages. Le mode d’écran attendu est 165 Hz sur la RTX 4070 Ti, pilote 620.70.06.

Les deux bras demandent SPAN C64 Balanced en image entière, RIFE 4.25 avec warp bilinéaire, une sortie 3840 × 2160 HDR10 avec grade actif, TemporalFix désactivé et « Afficher les FPS » actif. Les réglages sont écrits dans un profil isolé pour chaque passage. La commande porte `--rife=4` et le profil porte `auto = false`. Chaque passage doit aussi annoncer `RIFE ×4` en début de lecture et dans les compteurs finaux.

Le témoin NVIDIA utilise le lecteur Release avec vidage des horodatages GPU, SPAN natif et sortie RIFE flot et masque. Le candidat Vulkan par défaut utilise le prototype B2 FP32 et le plan SPAN 4×8 déjà qualifiés. Les deux appliquent le grade avant le warp. `--vulkan-route image` sélectionne le témoin Vulkan à sortie RIFE image, dont le grade s’applique à l’écran.

Le protocole ouvre un nouveau processus à chaque passage, avec les caches moteurs chauds et vérifiés. Une chauffe par moteur précède l’ordre NVIDIA, Vulkan, Vulkan, NVIDIA. Le harnais archive les commandes, les réglages, les journaux, les traces GPU et Wayland, les instantanés GPU et les compteurs de perte par passage. La campagne couvre six secondes de lecture par passage.

```sh
/home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  reports/portabilite-kirari-20261130/portable-full-export-v1/run_reader_fixed_x4.py
```

Cette commande exécute le prévol CPU. L’option `--local-authorized` lance la campagne GPU séquentielle lorsque la carte est disponible et écrit `reader-gpu-hdr-fixed-x4-v1/summary.json`. `--output` permet d’archiver une autre série sous un nouveau nom.

Prévol CPU réussi le 30 novembre 2026 avec la variante Vulkan mouvement. Le contrôle a validé les empreintes des binaires et des caches déjà qualifiés, les poids SPAN et RIFE réellement cités par les deux commandes, la grille issue des PTS du fichier et les deux profils avec affichage FPS actif. Les mesures GPU ×4 restent à exécuter après l’intégration portable.
