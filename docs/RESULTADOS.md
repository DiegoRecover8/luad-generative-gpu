# Resultados del experimento (para el informe)

Todo se ha medido en una **NVIDIA Tesla T4 (16 GB)** de Google Colab, con semilla 42.
Modelo: Latent Flow Matching con UNet condicionado por clase (89,5 M parámetros), VAE `sd-vae-ft-ema`.

## 1. Datos

| Clase | Parches train | Parches holdout | Regiones de origen |
|---|---|---|---|
| Lepídico | 4.831 | 406 | 88 |
| Acinar | 5.578 | 662 | 202 |
| Papilar | 4.256 | 345 | 137 |
| **Micropapilar** | **551** | **66** | 87 |
| Sólido | 8.822 | 742 | 113 |
| **Total** | 24.038 | 2.221 | 731 regiones ANORAK |

Criterio: parche de 256×256 con ≥30 % anotado y ≥90 % de lo anotado de un único patrón.
Split por región (sin fuga de datos). Muestreo de entrenamiento ∝ 1/√n por clase.

Escala de los latentes en H&E (`latent_stats.py`, con `latent_scale = 0.18215`): desviación global de 0,82
(aceptable). Por canal, las medias son [0,31; 0,12; −0,43; −0,85] y las desviaciones [0,81; 0,74; 0,60; 0,53].
Los canales 3 y 4 están desplazados → normalizar por canal queda como trabajo futuro.

## 2. Calidad: evolución con el entrenamiento (20 pasos de ODE, guidance 2, 200 imágenes por clase)

### Global (1.000 generadas frente a 26.259 reales)

| Modelo | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR (≈1) |
|---|---|---|---|---|---|
| 30k pasos | 226,0 | 258,5 | 0,068 | 0,052 | 1,33 |
| **60k pasos** | **216,2** | **245,5** | **0,080** | **0,196** | 1,33 |
| Techo del VAE* | 32,2 | 13,7 | 0,844 | 0,720 | 1,04 |
| Objetivo del enunciado | < 25 | — | > 0,75 | > 0,65 | ≈ 1 |

\* Techo del VAE: parches reales del holdout codificados y decodificados (866 imágenes; micropapilar solo tiene 66).
Es la mejor calidad alcanzable en este espacio latente.

### Por clase (60k pasos; entre paréntesis, el valor a 30k)

| Clase | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR | FID techo VAE |
|---|---|---|---|---|---|---|
| Lepídico | 198,5 (200,8) | 171,7 (178,3) | 0,095 (0,095) | 0,378 (0,194) | 1,40 | 70,4 |
| Acinar | 240,1 (252,2) | 277,6 (299,0) | 0,030 (0,010) | 0,205 (0,030) | 1,27 | 60,4 |
| Papilar | 250,2 (254,8) | 272,3 (281,0) | 0,035 (0,030) | 0,133 (0,015) | 1,31 | 73,4 |
| Micropapilar | 240,3 (253,3) | 264,7 (285,7) | 0,240 (0,265) | 0,279 (0,029) | 1,26 | 130,6 |
| Sólido | 314,2 (325,7) | 404,4 (426,9) | 0,040 (0,025) | 0,159 (0,011) | 1,44 | 57,4 |

Tramo 30k → 60k: LR con bajada lineal de 1e-4 a 1e-5 + muestreo logit-normal de t (SD3).
Son tres cambios a la vez (más pasos, LR y t), así que la mejora no se puede atribuir a uno solo.

## 3. Profiling del muestreo (modelo de 60k, lote de 50, fp16, guidance 2)

| Pasos ODE | Evaluaciones UNet/img | img/s | FID | KID×1000 | Recall | VRAM pico |
|---|---|---|---|---|---|---|
| 10 | 20 | 8,36 | 221,5 | 256,6 | 0,102 | 2,81 GB |
| **20** | 40 | **6,00** | **216,2** | **245,5** | 0,196 | 2,81 GB |
| 50 | 100 | 3,40 | 219,3 | 248,0 | 0,219 | 2,81 GB |

Ajuste lineal tiempo/imagen = a + b·pasos → a ≈ 76 ms (fijo: decoder del VAE y sobrecarga),
b ≈ 4,4 ms por paso (2 pasadas de UNet en un lote). **A 20 pasos, el decoder del VAE es ~47 % del tiempo.**
Juntar las dos pasadas de CFG en un lote de 2B no cambió el throughput (6,05 → 6,00 img/s): con B = 50 la T4
ya está saturada.

## 4. Profiling del entrenamiento

| Versión | s/paso (64 img) | img/s | VRAM pico | Cambio |
|---|---|---|---|---|
| Inicial | 2,47 | ~26 | 12,8 GB | VAE en el bucle, PNG desde disco con 2 CPU, cuDNN determinista |
| Latentes en GPU (32×2 acum.) | 0,48 | 130 | 5,0 GB | `encode_latents.py` + cuDNN benchmark + pérdida acumulada en GPU |
| Latentes en GPU (64×1) | 0,45 | 141-143 | 6,2 GB | Sin acumulación de gradientes |

**Aceleración ≈ 5,5×** y **la mitad de VRAM**. Codificación única de los latentes: 739 s (33 img/s) → 394 MB
residentes en GPU.

**Corrección (medida en run02):** al principio atribuí los 33 img/s a la lectura de PNG con 2 CPU. En run02 cada PNG
se lee una sola vez y se codifica 8 veces en la GPU, y la velocidad es la misma (192.304 codificaciones en 6.374 s
= 30 img/s, T4 de Kaggle). **El cuello de botella es el encoder del VAE, no la CPU.** Esto también explica la
versión inicial del entrenamiento: codificar 64 imágenes a ~30 img/s cuesta ~2,1 s de los 2,47 s por paso. La
aceleración vino sobre todo de **sacar el VAE del bucle**.

Coste del VAE a 256 px en una T4: encoder ~30 img/s, decoder ~13 img/s (~76 ms/imagen, ver §3). Ambos son mucho más
lentos que el UNet en el espacio latente.
Coste total: ~7,8 h de T4 (30k pasos a 0,48 s + 30k a 0,45 s), repartidas en varias sesiones con `--resume`.

## 5. Diagnóstico

- **VAE:** las reconstrucciones conservan núcleos, cromatina y hematíes (`vae_recon.png`), así que no es el límite.
- **Muestreador:** 20 → 50 pasos no cambia la imagen (`sweep_sampler.png`), así que tampoco lo es. Guidance 1 → 2 sí
  define mejor las estructuras; 2 → 3 apenas cambia.
- **Generador:** aprende la disposición espacial de cada patrón (lepídico y micropapilar, los más reconocibles), pero
  no la textura fina. Precision muy baja: Inception considera "no real" la gran mayoría de lo generado.
- **Sesgo del FID con pocas muestras:** incluso el techo del VAE da FID 57-73 por clase con 200 imágenes (130 con 66).
  El "< 25 por clase" del enunciado es inalcanzable con 200 imágenes por clase, incluso para imágenes perfectas.
- **DCR > 1 en todas las clases:** no hay memorización. Junto a la precision baja, indica que las imágenes caen fuera
  de la distribución real, no que sean "más originales".

## 6. Causa del límite de run01: el aumento de datos en el espacio latente

run01 aumentaba los datos girando/volteando el **latente** (7 de cada 8 muestras transformadas), suponiendo que
equivale a girar la imagen. `vae_recon.py --compare_aug` lo comprueba con 866 parches reales del holdout
y la misma transformación por parche:

| GLOBAL | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR |
|---|---|---|---|---|---|
| (a) girar la imagen → VAE | 33,2 | 15,5 | 0,742 | 0,732 | 1,05 |
| (b) girar el latente → decoder (lo que hacía run01) | **237,1** | **266,0** | 0,037 | 0,042 | 1,37 |
| Modelo run01 (60k) | 216,2 | 245,5 | 0,080 | 0,196 | 1,33 |

**Parches reales con el latente girado dan peor FID que el propio modelo.** El VAE no es equivariante a giros:
el decoder convierte esos latentes en texturas con vetas azules y blancas (`vae_recon_aug.png`, tercera fila de cada
clase), el mismo aspecto "pictórico" de las muestras de run01. El generador aprendió bien una distribución de
entrenamiento que ya estaba degradada → **la calidad de run01 estaba acotada por el aumento de datos, no por el
modelo ni por el tiempo de entrenamiento**. Esto explica también por qué doblar los pasos (30k → 60k) apenas
mejoró el FID.

Corrección (run02, `configs/run02.yaml`): codificar las 8 orientaciones girando la **imagen** (24.038 × 8 latentes,
~3,2 GB residentes en la GPU), normalización por canal y logit-normal + bajada de LR desde el principio.
