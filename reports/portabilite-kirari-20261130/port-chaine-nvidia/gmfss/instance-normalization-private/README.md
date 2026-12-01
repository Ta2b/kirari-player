# InstanceNormalization NCHW FP16 sur Vulkan

Le shader GLSL couvre les quinze nœuds atteignables de chacun des deux modèles GMFSS pair, au profil de travail 1920 × 1152. Les deux modèles utilisent ONNX 17, une échelle FP16 de 1 et un biais FP16 de 0 pour chaque canal. Le shader accepte aussi des valeurs d’échelle et de biais distinctes. [Inventaire et empreintes](receipt.json) · [Spécification ONNX](https://onnx.ai/onnx/operators/onnx__InstanceNormalization.html#instancenormalization-6)

| Modèle | Signature NCHW | Nœuds |
|---|---|---:|
| Pair pleine résolution | 2 × 64 × 288 × 480 | 5 |
| Pair pleine résolution | 2 × 96 × 144 × 240 | 5 |
| Pair pleine résolution | 2 × 128 × 144 × 240 | 5 |
| Pair demi-résolution | 2 × 64 × 144 × 240 | 5 |
| Pair demi-résolution | 2 × 96 × 72 × 120 | 5 |
| Pair demi-résolution | 2 × 128 × 72 × 120 | 5 |

Chaque groupe de 128 invocations couvre un plan spatial d’un seul canal et d’une seule instance. Deux réductions arborescentes FP32 calculent la moyenne centrée puis la variance de population. Les calculs gardent ce repère centré jusque dans l’épilogue. Une barrière empêche la seconde réduction de réécrire en mémoire partagée le résultat de la première tant qu’il peut être lu. L’épilogue applique epsilon, l’échelle et le biais avant la conversion FP16 de sortie. [Source GLSL](instance_normalization.comp) · [Désassemblage](instance_normalization.spvasm)

L’ensemble 0 lie source, échelle, biais et destination aux bindings 0 à 3. Les paramètres push contiennent, aux offsets 0, 4 et 8, `uint32 C`, `uint32 H*W` et `float32 epsilon`. La grille vaut `(C,N,1)`. La mémoire partagée occupe 512 octets par groupe. Le module requiert le stockage 16 bits en SSBO et utilise des opérations arithmétiques FP32. `spirv-val` a validé le module pour Vulkan 1.3.

La simulation CPU de la réduction GLSL passe 25 comparaisons à l’oracle FP64 indépendant. Les aplats et quasi-aplats sont identiques en FP16. Dix-sept valeurs sur des données signées diffèrent d’une ULP FP16, sans écart supérieur. Sur le quasi-aplat de contrôle de 138 240 pixels, la variance calculée en FP32 par différence des moments vaut zéro, contre 0,000115740 pour l’oracle. Le test couvre aussi les longueurs 1 et 129, qui exercent les lanes vides et une boucle partielle. [Résultats CPU](receipt.json)

## Reproduction

```bash
P=reports/portabilite-kirari-20261130/port-chaine-nvidia/gmfss/instance-normalization-private
OPENBLAS_NUM_THREADS=1 /home/ta2b/ajp-nvof-venv/bin/python -B "$P/qualify_cpu.py"
python3 -B "$P/build_probe.py"
```

La sonde Vulkan est compilée en Release et son prévol CPU passe. Sous réservation de la carte, elle vérifie quatre longueurs de plans, deux instances et trois canaux, avec un oracle FP64 et deux préremplissages de sortie différents. Elle ne crée aucun fichier vidéo ni capture brute. [Prévol de la sonde](probe/receipt.json)

```bash
timeout 30 "$P/probe/probe" --run-local-authorized "$UUID" "$P/instance_normalization.spv"
```
