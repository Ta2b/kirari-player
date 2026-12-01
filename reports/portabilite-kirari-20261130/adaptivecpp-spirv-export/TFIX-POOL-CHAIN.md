# Variantes privées du pool TemporalFix pour l’export intégral

Les trois modules Vulkan ont été compilés sur CPU à partir de la chaîne privée `dual_conf` avec les chronos par étape. Chaque module remplace le pool d’encodage `tfix_vk_pool`. Les 103 autres blobs du catalogue et les six shaders de RIFE sont identiques au témoin. La lecture et les mesures de chaîne restent à qualifier sur la RTX.

| Variante | Contrat pool | SHA du module |
|---|---|---|
| Slang | 3 SSBO existants, 128 fils linéaires, source moteur identique | `609c2598cb69d18fe7ec5e9b160b3ad7ddffc9b214f1fc22f4864a535affeba6` |
| SYCLomatic / AdaptiveCpp | 2 SSBO, 8 octets de push hauteur/largeur, tuiles 16×16 | `f6c76368b001c6b15e32014d64def2abf55704e4e3581109993bc18a8d154d31` |
| MLIR | 2 SSBO, forme 960×540 fixée dans le shader, tuiles 16×16 | `8f8d9d0e9fa41aa5667c1b0ef35e36d1667f1980d862b207de62a76e510c564c` |

La voie Slang conserve les trois liaisons et le calcul des groupes du moteur. SYCL et MLIR adapteraient seulement `TfixFusedVkEngine::create` et le branchement `shader == 0` de `record`. La vue de sortie est limitée aux 3 110 400 octets de l’image moyennée située au début de la zone `packed`. Le code vérifie la forme, le décalage, le nombre de vues et leur taille avant d’enregistrer le dispatch. Le shader SYCL est l’export logique validé via le Recorder RC11. Le shader MLIR provient du travail de descente LLVM/MLIR manuel déjà qualifié. Son entrée `pool` a été renommée `main` avec contrôle de réversibilité binaire. Les trois modules SPIR-V passent `spirv-val --target-env vulkan1.2`.

L’application privée SYCL demande `shaderInt64` via libplacebo et vérifie la valeur effectivement activée sur le VkDevice. Le contrôle attendu est `banc pool SYCL : shaderInt64 actif sur le VkDevice adopté`. Le fichier `placebo_open.cpp` a été recompilé avec les en-têtes RC11 et substitué au membre d’archive au lien. L’application Slang et MLIR est une copie COW exacte de l’application export parent. Pour une comparaison à chaîne et capacités identiques, l’application privée demandant Int64 peut servir aux quatre bras Vulkan, témoin compris.

Le [générateur de sources](prepare_tfix_pool_sources.py) prépare les blobs et les deux sources de moteur dérivées. Le [relink](relink_tfix_pool_variants.py) conserve les commandes CMake Release, valide l’ABI 66, le layout `b7be1118b57903de` et les 49 exports. Le [contrôle des reçus et des clés](audit_tfix_pool_variants.py) recalcule les clés encodeur/fenêtre sur la forme S1 chaude du témoin. Chacune des six clés est distincte et les cinq plans individuels gardent le même SHA. La preuve se limite à ces cinq artefacts et à ce profil exact.

Les binaires privés et leurs reçus se trouvent dans `build/chantier-nvidia/upgrade-11.5-20261130/portable-pool-variants-v1/`. `build-receipt.json` atteste les modules, applications, compilations et archives. `key-audit.json` atteste les identités de shader, les clés composites et les cinq plans. L’espace exclusif Btrfs est de 76 963 840 octets. Les profils et le banc complet sont gérés par l’orchestrateur de l’export intégral.
