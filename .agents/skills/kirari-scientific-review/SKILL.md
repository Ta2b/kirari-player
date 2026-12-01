---
name: kirari-scientific-review
description: Mettre à l'épreuve une décision d'architecture, une borne de débit, une mesure de performance ou une conclusion de recherche de Kirari avant une décision coûteuse.
---

# Contre-expertise Kirari

- Figer le commit, le périmètre et les versions. Vérifier les preuves dans le code, les données brutes et la documentation officielle versionnée. Les témoignages externes servent à formuler des expériences.
- Séparer les faits mesurés, les déductions, les hypothèses, les objectifs et les inconnues. Pour une borne, expliciter le décompte, la précision et l'accumulation, le trafic, le recouvrement supposé et le chemin critique. Comparer la borne et les temps sur un périmètre identique.
- Donner au challenger une configuration réaliste et le même budget de qualité. Indiquer sa meilleure objection et l'expérience susceptible de faire changer la décision. Préserver les artefacts qui contredisent le résultat attendu.
- Pour CUDA/TensorRT, distinguer la réduction des lancements, les copies, les reformats entre opérateurs, la matérialisation, le trafic cache/DRAM et les changements dans les réutilisations par source, fenêtre, paire/trio ou instant.
- Conclure par une décision réversible, le périmètre qualifié et l'incertitude restante. Pour une véritable mesure, suivre kirari-gpu-bench.
