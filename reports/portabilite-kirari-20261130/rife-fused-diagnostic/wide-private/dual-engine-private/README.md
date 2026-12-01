# RIFE Vulkan dual image / mouvement — préparation CPU locale

Convergence **privée et distincte** de la convergence TFix/RIFE catalogue public du propriétaire. La branche locale réunit uniquement les deux précisions déjà testées sur ce même catalogue :

| Voie acceptée | Modèle / forme | Calcul réel |
|---|---|---|
| Image, bilinear | 4.25 + 4.22 Lite, 384×640 et 1088×1920 | encode + B0/B1 FP32, suivants F16 |
| Motion, bilinear | **4.25 seulement 1088×1920** | encode + B0/B1/B2 FP32, B3/B4 F16 |

Pas de Lite motion ni 4.25 motion360 ni cubic. Aucun élargissement de qualification. `mixed_dual_engine.py` s'appuie sur le véritable overlay source `mixed_motion_engine.py`, écrit dans `dual-engine-private/overlay/src/...` uniquement ; aucun fichier production ou travail parallèle modifié.

Chaque instance calcule la taille du scratch via son mode (`block_bytes(k,motion_)`), valide forme/type graphe et absence de dispatch basse précision pour le prefix FP32. Compile-time layout contracts pour les quatre formes images et l'unique motion. Même shaders cast, entry, early, finish ; deux late SPIR-V distincts nommés `rife_mixed_glue_late` (image, Y2 half) et `rife_mixed_glue_late_b2` (motion, Y2 float). En motion, k2 utilise le glue early déjà attesté, alias des bindings absents au dernier produit FP32. Les cinq SPIR-V image et le late B2 réel sont byte-exacts aux anciennes voies ; aucune math refaite ni accumulation changée. La signature de l'ancien helper glue reste disponible pour la voie image ; l'instance appelle le nouveau helper interne qui sélectionne explicitement la recette.

Le loader reconstruit les chemins et SHA d'origine et du lift selon **mode**, shape et plan ; un unique B2 lift `2eef05fd…` est exigé en motion, jamais en image. À 4251080, les cinq autres artefacts sont communs SHA exact ; B2 image clé `…bloc2-49f52f405d381e32.ajpvk`, motion `…bloc2.fp32-127d80e724877a1e.ajpvk` (distincts). Le nouveau composite `rife-fused-vk-mixed-dual-v1:` inclut `image|motion`, réductions et les six paths explicitement ; les anciens prefixes sont refusés. À la charge, chaque path est revérifié contre le `ModelSpec` mode-specific (`vulkan_rife_fused.cpp` overlay), puis backend existant charge graphe exact. L'étape de parsing seule n'est pas une qualification du rejet chargeur sur GPU.

`build-v1.json` : quatre TU compilées `-Werror`, archive trois membres remplacés (consommateurs privés vérifiés), ABI66/layout/ensembles complets exports exact stock, module SHA `6a27953da996e4afdaa40b065256c34e91e34a5103bf584f1855a83e2991cc23`, app stock byte-exact. Scratch module 32,609,255 octets, plus petit probe CPU. Opt-in module `KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE=1`. L'app stock RC11 force encore image Vulkan ; le lecteur privé motion app déjà qualifié demande son propre opt-in B2. Le test dual futur pourra utiliser les deux opt-ins explicites, jamais activer par défaut.

`key-audit-v1.json` et `mixed_dual_key_audit.py` : calcul FNV strict de toutes les clés et vérification des vrais caches image/motion à 4251080, 5/5 partagés exacts, B2 distinct, C++ probe du parser **CPU exit0** (roundtrip des deux modes, ancien namespace refusé). Tout sans création de contexte Vulkan, sans mutation ni copie de gros profils. Les six SPIR-V embarqués vérifiés byte-exacts dans le vrai module.

**Limite :** aucune exécution GPU de ce nouveau binaire. Prochaine expérience informative conditionnelle et réservée : un profil distinct 4251080 contenant les sept pièces uniques (E/B0/B1/B3/B4 partagés et B2 f16/f32 distincts), deux manifestes et mêmes fixtures, mode image→motion→image dans une génération/session contrôlée, charge croisée explicitement refusée, sorties et ancien cache SHA/inode/mtime exacts, puis seek/changement profil/repli. Ne pas déduire une qualification matérielle de la simple compilation ou des tests de clés CPU.
