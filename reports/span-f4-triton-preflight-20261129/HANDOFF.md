# SPAN Balanced C64 — F4 à V calculé une seule fois, arrêt CPU

**Rouge à la présélection locale, aucune exécution GPU.** Trois kernels
Triton séparés dans `f4.py` : transformée séparable de 36 positions d'entrée
chargées une fois par tuile/canal, GEMM en lots de phases, transformée de
sortie. Pas de F2, aucun changement produit.

Modèle `build/chantier-nvidia/lot0-span-tactics/static.onnx`, SHA
`c19e468e8e8abcf78516d6e515f61f5aa09438cdbd16479ed76fb786cc4e4a9b`,
vraie convolution `/block_4/c1_r/eval_conv/Conv` et ReLU. Poids FP16 réels;
activation du bloc 4 régénérée par ORT CPU FP32, puis arrondie une fois,
SHA HWC8 **identique** au précédent manifeste :
`81e023338a7be9e82e73e58437857c4d954b495b35c92ca66c48e99295c7cd95`.
Crop 19×47 en (211,401), bords impairs, et bruit signé de même écart-type.
Oracle de sortie : vraie Conv+Relu ONNX en ORT CPU FP32. Sommes du témoin
direct et F4 en pas K16, chaque pas calculé FP32 puis arrondi FP16 ; poids
et V transformés en FP32 puis arrondis FP16 ; transformée de sortie FP32,
arrondi avant biais comme CUDA `wino_plain`. Le calcul F4 numpy par phases
est **égal mot à mot** à `winograd_db.conv_winograd(..., 'wino43', 'f16')`
suivi du même épilogue. Aucun seuil baissé.

| Cas | Direct PSNR min canal | F4 staged PSNR min canal | Max direct → F4 | p99 direct → F4 |
|---|---:|---:|---:|---:|
| Réel 19×47 | 72,4629 dB | 68,0348 dB | 0,002863 → 0,006238 | 0,000477 → 0,000915 |
| Synthétique signé | 71,7237 dB | 59,3075 dB | 0,002333 → 0,014659 | 0,000708 → 0,003117 |

Garde inchangée `qualify_trt_linear.candidate_eligible(...,55,groups)` :
chaque canal ≥55 dB, pas de recul >0,5 dB, max/p99 bornés relativement au
témoin. **Les deux cas staged sont refusés**. Ce résultat est local à cette
convolution et ces crops, distinct des dB RGB historiques du réseau entier.
Le témoin direct est son émulation FP16 exacte par pas, pas le chrono
vertical CUDA. Pas de conclusion qualité vidéo globale.

Limite du banc Triton interprété : V correspond **bit à bit** au calcul
numpy sur toutes les bandes, y compris dernière bande partielle et padding.
En revanche, `np.einsum(...).reshape(36,64,64)` produit les poids U avec
strides (8192,2,128) octets (ils ne sont pas C-contigus). Le prototype
attend U contigu phase/C/O ; le harnais leur passe ce mauvais rangement,
d'où l'échec Triton M et sa sortie incohérente. Le code de test issu du run
reste tel quel ; corriger `torch.from_numpy(np.ascontiguousarray(u))` avant
tout nouveau test. Aucune validation interpréteur de M ou Y revendiquée ;
cela n'affecte pas le veto **staged** numpy indépendant. Pas de rerun CPU
pendant le prochain banc GPU du pilote.

## Compilation hors GPU SM89

| Étape | Regs | Shared dynamique | Stack/spill | SASS |
|---|---:|---:|---:|---|
| Input transform | 54 | 0 | 0 | 0 barrière |
| Phase MMA | 47 | 4096 | 0 | 16 HMMA.16816.F32, 9 bar.sync PTX |
| Output transform | 40 | 0 | 0 | 0 barrière |

Triton 3.8.0, target SM89 et capacité 1920 tuiles, `aot.log`, `sm89/`.
MMA **FP32** observé du fait de l'arrondi explicitement prescrit par pas
K16 ; ne pas appliquer le plafond FP16/FP16. Aucune mesure matériel.

## Borne du chemin séparé, avec bande

540×960 internes : 32 400 tuiles de 4×4. V et M chacun 36×32 400×64×2 =
149 299 200 octets, contre 66 355 200 octets par activation HWC64. Bandes
de 8 lignes de tuiles (1920 tuiles) : 8 847 360 octets V et M chacun,
16,875 MiB cumulés, 17 bandes (51 lancements par conv). Trafic logique
minimal : quatre transferts V/M = 597 196 800 octets + I/O activation
132 710 400 octets = 729 907 200 octets par convolution, sans relecture
des poids ni chevauchement des halos. Avec la bande, ces transferts
peuvent rester en L2 ; aucune attribution DRAM mesurée. Au débit L2
historique observé 2,77 TB/s, repère 0,264 ms; en calcul séparé FP32
HMMA (9,555 GFLOP / 80,2 TFLOP/s) le repère des trois stages séquentiels
sur roofline est ~0,275 ms. Face au meilleur vertical historique
~0,332 ms (objectif 5 % ≤0,315 ms), marge très étroite avant lancement,
transformées, relectures physiques. Les requêtes U du pavage choisi
représentent jusqu'à ~301 MB, et les X halo ~149 MB ; leur niveau de
cache est à mesurer, pas à supposer. Ces repères ne sont pas des bornes
universelles de débit L2 ni des estimations d'accélération.

Conclusion : arrêter cette variante séparée à la porte numérique ; une
arithmétique ou fusion différente est une autre expérience. Pas de
nouveau moteur, ni qualification GPU ou mise en production.
