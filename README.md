# Generación de patrones histológicos LUAD en GPU

Práctica extra del **Tema 5: Aceleradores (GPUs y TPUs)** de *Arquitecturas para el Procesamiento
Masivo de Datos* (Grado en Ciencia de Datos e IA, UPM-ETSISI).

El proyecto entrena un **generador condicionado por clase** (Latent Flow Matching) que sintetiza
parches H&E de 256×256 de los 5 patrones del adenocarcinoma de pulmón (lepídico, acinar, papilar,
micropapilar y sólido) usando el dataset **ANORAK**. Se evalúa con FID, precision, recall y DCR,
y se mide el rendimiento en GPU.

| 📄 Informe | 📊 Resultados | 🔬 Investigación posterior | 📘 Guía del proyecto |
|:---:|:---:|:---:|:---:|
| [**Paper en PDF**](report/main.pdf)<br>6 páginas | [Métricas y profiling](docs/RESULTADOS.md)<br>run01 y run02 | [Fases 1, 1b y 1c](docs/INVESTIGACION.md)<br>VAE, curva y color | [Contexto y método](docs/GUIA.md)<br>conceptos y pasos |

## Estructura

```
configs/
  run02.yaml             configuración del modelo final (aumento en la imagen + normalización por canal)
  default.yaml           configuración de run01 (se conserva para reproducir el diagnóstico)
src/luad_gen/            código de librería: datos, modelo y utilidades
scripts/
  prepare_data.py        ANORAK (imágenes + máscaras) -> parches 256x256 train/holdout (+ --inspect/--preview/--overlay)
  encode_latents.py      codifica los parches con el VAE una sola vez (run02: 8 orientaciones)
  train.py               entrenamiento sobre latentes en GPU (FP16, EMA, --resume, --time_limit_min)
  sample.py              galería de N parches por clase, con img/s y VRAM
  evaluate.py            FID, KID, precision, recall y DCR por clase y global
  profile_steps.sh       calidad frente a velocidad con 10, 20 y 50 pasos
  vae_recon.py           techo del VAE y diagnóstico del aumento de datos (--compare_aug)
  sweep_sampler.py       comparativa visual de pasos x guidance
  latent_stats.py        escala de los latentes por canal
  vae_ceiling.py, subset_gallery.py, summarize_fase1.py, color_check.py   investigación posterior
notebooks/
  kaggle_run02.ipynb     entrenamiento y evaluación del modelo final en Kaggle
  colab_runner.ipynb     ejecución en Google Colab (run01 y run02)
  kaggle_fase1*.ipynb    investigación posterior (fases 1, 1b y 1c)
report/                  informe en LaTeX (main.tex), PDF compilado y figuras
results/
  run01/, run02/         métricas, profiling y registros de entrenamiento de cada modelo
  fase1/, fase1b/, fase1c/   resultados de la investigación posterior
data/, checkpoints/, outputs/   no se suben (ver .gitignore)
```

## Reproducir el modelo final (run02)

Requiere una GPU NVIDIA (probado en una T4 de 16 GB) y el dataset ANORAK en `data/raw/` (ver "Datos y licencia").

```bash
pip install -r requirements.txt
python scripts/prepare_data.py                                       # parches y partición por región (semilla 42)
python scripts/encode_latents.py --config configs/run02.yaml         # ~1,8 h en una T4
python scripts/train.py --config configs/run02.yaml --resume         # 60k pasos, ~7,6 h en una T4
python scripts/sample.py --config configs/run02.yaml --steps 50      # galería de 200 x 5
python scripts/evaluate.py --config configs/run02.yaml --tag run02
bash scripts/profile_steps.sh configs/run02.yaml checkpoints/run02/final
```

En Kaggle, `notebooks/kaggle_run02.ipynb` hace todo lo anterior en una sola ejecución en segundo plano.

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

## Datos y licencia

Este repositorio **no contiene el dataset**. Los datos de entrenamiento de ANORAK
([Zenodo 10016027](https://zenodo.org/records/10016027)) se distribuyen bajo una licencia de **uso académico no
comercial**; hay que descargarlos desde su registro y aceptar sus condiciones. Las figuras de `report/figures/`
incluyen algunos recortes de esas imágenes con fines ilustrativos, y los pesos y la galería sintética se derivan de
ellos, por lo que su uso queda sujeto a las mismas condiciones. Si usas los datos, cita a Pan et al. (2024),
*Nature Cancer*, y el registro de Zenodo.

## Uso de herramientas de IA

El trabajo se desarrolló con la ayuda de un asistente de IA (Claude, de Anthropic) para el diseño de los
experimentos, la programación y la revisión del texto. Los experimentos se ejecutaron y sus resultados se
verificaron y analizaron personalmente.
