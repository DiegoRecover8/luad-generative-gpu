# Generación de patrones histológicos LUAD en GPU

Práctica extra del **Tema 5: Aceleradores (GPUs y TPUs)** de *Arquitecturas para el Procesamiento
Masivo de Datos* (Grado en Ciencia de Datos e IA, UPM-ETSISI).

El proyecto entrena un **generador condicionado por clase** (Latent Flow Matching) que sintetiza
parches H&E de 256×256 de los 5 patrones del adenocarcinoma de pulmón (lepídico, acinar, papilar,
micropapilar y sólido) usando el dataset **ANORAK**. Se evalúa con FID, precision, recall y DCR,
y se mide el rendimiento en GPU.

> 📘 **Explicación completa del proyecto, conocimientos previos y plan:** [`docs/GUIA.md`](docs/GUIA.md)

## Estructura

```
configs/default.yaml     hiperparámetros (semilla, modelo, entrenamiento, muestreo, evaluación)
src/luad_gen/            código de librería: datos, modelo y utilidades
scripts/
  prepare_data.py        data/raw -> data/processed/{train,holdout}/<clase>  (+ --inspect/--preview/--overlay)
  encode_latents.py      codifica los parches con el VAE UNA vez -> data/latents_train.pt
  train.py               entrenamiento sobre latentes en GPU (AMP, grad. accumulation, EMA, --resume)
  sample.py              galería de 200 parches × 5 clases, con img/s y VRAM
  evaluate.py            FID, precision, recall y DCR por clase y global
  profile_steps.sh       comparación calidad/velocidad con 10, 20 y 50 pasos
  vae_recon.py           techo de calidad del VAE (reconstrucción de parches reales)
  sweep_sampler.py       comparativa visual de pasos × guidance sin reentrenar
notebooks/colab_runner.ipynb   ejecución completa en Google Colab (GPU)
notebooks/kaggle_run02.ipynb   run02 en Kaggle (Save & Run All, 12 h en segundo plano)
report/                  informe técnico (formato paper)
results/                 métricas (CSV/JSON), que sí se suben al repo
data/, checkpoints/, outputs/   NO se suben (ver .gitignore)
```

## Uso rápido

```bash
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/encode_latents.py --config configs/default.yaml
python scripts/train.py --config configs/default.yaml --max_steps 300   # prueba rápida
python scripts/train.py --config configs/default.yaml                   # entrenamiento completo
python scripts/sample.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml
bash scripts/profile_steps.sh
```

## Entregables

| Entregable | Ubicación |
|---|---|
| Código reproducible (semilla 42) | este repositorio |
| Pesos del generador | _enlace pendiente_ |
| Galería de 1.000 parches | _enlace pendiente_ |
| Informe técnico (4-6 págs.) | `report/` |

## Resultados

Modelo final (60k pasos, 20 pasos de ODE, guidance 2) en una T4. Detalle completo en [`docs/RESULTADOS.md`](docs/RESULTADOS.md).

| | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR | img/s muestreo | img/s entrenamiento |
|---|---|---|---|---|---|---|---|
| Modelo (60k) | 216,2 | 245,5 | 0,080 | 0,196 | 1,33 | 6,0 | 143 |
| Techo del VAE | 32,2 | 13,7 | 0,844 | 0,720 | 1,04 | — | — |
