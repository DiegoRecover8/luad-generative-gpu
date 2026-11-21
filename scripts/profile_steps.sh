#!/usr/bin/env bash
# Experimento de profiling: calidad vs. velocidad al reducir pasos de muestreo.
# Genera la galería con 10, 20 y 50 pasos, mide img/s y VRAM, y evalúa cada una.
set -euo pipefail
CFG=${1:-configs/default.yaml}
for S in 10 20 50; do
  python scripts/sample.py   --config "$CFG" --steps "$S" --out "outputs/gallery_${S}steps"
  python scripts/evaluate.py --config "$CFG" --fake_dir "outputs/gallery_${S}steps" --tag "steps${S}"
done
echo "Resultados en results/metrics.csv y results/sampling_profile_*.json"
