# SPAN Sharp1 Balanced C64 — qualification isolée 1080p→4K

RTX 4070 Ti/Ada, TensorRT 11.3, modèle `2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx`, même image et oracle ORT CPU FP32. Les cinq routes testées sont admissibles au seuil 55 dB : CUDA direct 68,36, vertical 71,20, 2D 72,56, TRT 3/0 70,08, TRT 5/3 70,07 dB ; aucune valeur non finie. Inspector et SHA des plans, commandes, mesures et input FP16 conservés dans `build/chantier-nvidia/span-sharp1-balanced-1080-20261129/` ; sorties brutes temporaires `/tmp/kirari-sharp1-balanced-1080-reboot/` (SHA dans `parity.json`). Binaire CUDA SHA `662ea933cb12bbe610c6f05bd7846578c64b68c08400bb68c27c549f04d2c71c`.

| Meilleur candidat présélectionné par outil | p50 des quatre passages ABBA (ms) | p95 (ms) |
|---|---:|---:|
| CUDA vertical | 9,834 / 9,870 / 10,059 / 9,796 | 11,044 / 11,142 / 11,449 / 11,065 |
| TensorRT 5/3 | 15,659 / 15,484 / 15,655 / 15,628 | 17,222 / 16,928 / 17,556 / 17,282 |

Conclusion isolée : CUDA vertical est sensiblement plus rapide (~37 % de latence en moins) ET passe la parité de ce poids, donc bonne voie interne du moteur **TensorRT hybride**. Cette comparaison ne qualifie ni les autres poids C48, ni la lecture complète ou le nouveau candidat release ABI66. Pas de changement de mode par défaut.
