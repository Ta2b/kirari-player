# Branches de développement des moteurs et fonctions retirés

Contrôle GitHub du 30/11/2026, 08:27, après la demande de Tatoub de séparer les chantiers non utilisés. Le paquet public RC11 contient les deux backends TensorRT/CUDA et Vulkan ; le chemin CUDA direct indépendant n'est pas un moteur de production supplémentaire. Dans son arbre `src/gpu`, les trois anciens dossiers MIGraphX, OpenVINO et Windows ML ont été retirés. Leurs anciens réglages sont reconnus comme obsolètes, sans réactivation.

Les branches `codex/dev-coreml`, `codex/dev-cuda-direct`, `codex/dev-gmfss-rife-hybrid`, `codex/dev-hip`, `codex/dev-nvof`, `codex/dev-slang`, `codex/dev-triton`, `codex/dev-zml` existaient déjà. NVOF conserve les calques, décors, plaques et guides HDR dans son chantier séparé ; les deux hybridations RIFE/GMFSS restent archivées. Slang/Triton côté optimisation NVIDIA ne sont pas relancés par les essais portables.

Trois branches manquantes ont été créées depuis le dernier commit intact avant suppression des dossiers, `cf62be11cbbb6343a3c2a01abeaa0996679ef63d` (parent de `b2f52a891df293846d5c20d75736675b7aa89e20`, #567). Ce snapshot contient 6 fichiers `src/gpu/migraphx`, 8 `src/gpu/openvino` et 8 `src/gpu/winml`. Les trois snapshots sont identiques à leur point de départ historique, mais les branches sont distinctes et peuvent évoluer indépendamment.

| Branche vérifiée | SHA du commit |
|---|---|
| [codex/dev-migraphx](https://github.com/Ta2b/kirari-player/tree/codex/dev-migraphx) | `cf62be11cbbb6343a3c2a01abeaa0996679ef63d` |
| [codex/dev-openvino](https://github.com/Ta2b/kirari-player/tree/codex/dev-openvino) | `cf62be11cbbb6343a3c2a01abeaa0996679ef63d` |
| [codex/dev-winml](https://github.com/Ta2b/kirari-player/tree/codex/dev-winml) | `cf62be11cbbb6343a3c2a01abeaa0996679ef63d` |

Les trois créations GitHub et leur lecture de vérification ont retourné les refs et SHA attendus. `main` vérifié après l'opération : `6a7fe551b8b9d149272efc0d48335818050f08fb`, inchangé. Aucun tag, release, merge, relance CI volontaire ni changement de code source. La RC11 publiée auparavant reste `fb6b1b58d4d3054904bbaff3ec60e23b322b2168`. Ces archives ne constituent pas une qualification des moteurs retirés.
