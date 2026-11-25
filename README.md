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
| Pesos del generador (run02, 60k pasos) | [Drive: `Entrega/generador_run02/`](https://drive.google.com/drive/folders/1O1JK944SJ7foT6Me0Fm31i8MKUJF1xnr) |
| Galería de 1.000 parches (200 × 5, 50 pasos) | [Drive: `gallery_run02_50steps.zip`](https://drive.google.com/file/d/1lbfOkL_n0tbw4Id3_eNgBiFqlh57f4bJ/view) |
| Carpeta completa de entrega | [Drive: `Entrega/`](https://drive.google.com/drive/folders/1N6tVltHftmxD39ZhV9fSANM4Lqwsdi_D) |
| Informe técnico (4-6 págs.) | `report/` |

**Generar con el modelo publicado:** descarga `generador_run02/` (los tres archivos: `config.json`,
`diffusion_pytorch_model.safetensors` y `latent_norm.json`, imprescindible para deshacer la normalización) y ejecuta:

```bash
python scripts/sample.py --config configs/run02.yaml --checkpoint ruta/a/generador_run02 --steps 50
```

## Resultados

Modelos de 60k pasos, guidance 2, en una T4. Detalle completo en [`docs/RESULTADOS.md`](docs/RESULTADOS.md).

| | Pasos ODE | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR | img/s muestreo |
|---|---|---|---|---|---|---|---|
| run01 (aumento en el latente) | 20 | 216,2 | 245,5 | 0,080 | 0,196 | 1,33 | 6,0 |
| **run02 (aumento en la imagen + normalización)** | 20 | 52,4 | 48,6 | 0,611 | 0,514 | 1,03 | 5,6 |
| **run02** | **50** | **46,0** | **39,2** | **0,631** | **0,554** | **1,02** | 3,2 |
| Techo del VAE | — | 33,2 | 15,5 | 0,742 | 0,732 | 1,05 | — |

Entrenamiento: 0,455 s/paso, 141 img/s, 8,2 GB de VRAM (run02).
