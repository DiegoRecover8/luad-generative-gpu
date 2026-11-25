# Resultados

Ficheros pequeños de cada experimento (los pesos, la galería y los latentes van por enlace, no aquí).

```
results/
  run01/   metrics.csv, sampling_profile_*.json, train_log.csv, train_profile*.txt, config.yaml
  run02/   ídem + latent_norm.json
report/figures/   samples_*.png, sweep_sampler*.png, vae_recon*.png ...
```

- `metrics.csv`: una fila por clase y una GLOBAL por evaluación (columna `tag`).
- `sampling_profile_*.json`: img/s y VRAM del muestreo para cada número de pasos.
- `train_log.csv`: pérdida, img/s y LR cada 50 pasos.
