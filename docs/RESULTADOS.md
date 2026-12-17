# Resultados

Este documento recoge todas las cifras de los dos modelos que he entrenado. Todas las mediciones se hicieron en una
**NVIDIA Tesla T4 (16 GB)**, en Google Colab (run01) y en Kaggle (run02), con semilla 42. Ambos modelos usan
*Latent Flow Matching* con un UNet condicionado por clase de 89,5 millones de parámetros y el VAE `sd-vae-ft-ema`.
Los ficheros originales están en `results/run01/` y `results/run02/`.

## 1. Datos

| Clase | Parches de entrenamiento | Parches de evaluación | Regiones de origen |
|---|---|---|---|
| Lepídico | 4.831 | 406 | 88 |
| Acinar | 5.578 | 662 | 202 |
| Papilar | 4.256 | 345 | 137 |
| **Micropapilar** | **551** | **66** | 87 |
| Sólido | 8.822 | 742 | 113 |
| **Total** | 24.038 | 2.221 | 731 regiones de ANORAK |

Un parche de 256×256 se acepta cuando al menos el 30 % está anotado y al menos el 90 % de lo anotado corresponde a un
único patrón. La partición es por región, para evitar fugas de datos, y durante el entrenamiento cada clase se
muestrea con probabilidad proporcional a la raíz cuadrada de su tamaño.

Con el factor de escala estándar del VAE (0,18215), los latentes de las imágenes H&E tienen una desviación global de
0,82, que es aceptable. Por canal, sin embargo, las medias son 0,31, 0,12, −0,43 y −0,85, y las desviaciones 0,81,
0,74, 0,60 y 0,53. Como los canales 3 y 4 están desplazados, en run02 normalicé cada canal a media cero y desviación
uno.

## 2. run01: primer modelo

En run01 aumentaba los datos girando y volteando directamente el latente. Lo entrené 30.000 pasos con tasa de
aprendizaje constante y otros 30.000 con una bajada lineal de la tasa y muestreo logit-normal del instante *t*.

### Calidad global (1.000 imágenes generadas frente a 26.259 reales, 20 pasos, guidance 2)

| Modelo | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR (≈1) |
|---|---|---|---|---|---|
| run01, 30.000 pasos | 226,0 | 258,5 | 0,068 | 0,052 | 1,33 |
| **run01, 60.000 pasos** | **216,2** | **245,5** | **0,080** | **0,196** | 1,33 |
| Techo del VAE* | 32,2 | 13,7 | 0,844 | 0,720 | 1,04 |
| Objetivo del enunciado | < 25 | — | > 0,75 | > 0,65 | ≈ 1 |

\* Parches reales de evaluación codificados y decodificados con el VAE (866 imágenes, porque el micropapilar solo
tiene 66). Representa la mejor calidad alcanzable en este espacio latente.

### Por clase (60.000 pasos; entre paréntesis, el valor a 30.000)

| Clase | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR | FID techo VAE |
|---|---|---|---|---|---|---|
| Lepídico | 198,5 (200,8) | 171,7 (178,3) | 0,095 (0,095) | 0,378 (0,194) | 1,40 | 70,4 |
| Acinar | 240,1 (252,2) | 277,6 (299,0) | 0,030 (0,010) | 0,205 (0,030) | 1,27 | 60,4 |
| Papilar | 250,2 (254,8) | 272,3 (281,0) | 0,035 (0,030) | 0,133 (0,015) | 1,31 | 73,4 |
| Micropapilar | 240,3 (253,3) | 264,7 (285,7) | 0,240 (0,265) | 0,279 (0,029) | 1,26 | 130,6 |
| Sólido | 314,2 (325,7) | 404,4 (426,9) | 0,040 (0,025) | 0,159 (0,011) | 1,44 | 57,4 |

Doblar el entrenamiento multiplicó el recall por casi cuatro, pero solo mejoró el FID un 4 %. En la segunda mitad
cambié a la vez la tasa de aprendizaje y el muestreo de *t*, por lo que no puedo atribuir la mejora a uno solo de
estos cambios.

### Profiling del muestreo (lotes de 50, FP16, guidance 2)

| Pasos ODE | Evaluaciones del UNet por imagen | img/s | FID | KID×1000 | Recall | VRAM pico |
|---|---|---|---|---|---|---|
| 10 | 20 | 8,36 | 221,5 | 256,6 | 0,102 | 2,81 GB |
| **20** | 40 | **6,00** | **216,2** | **245,5** | 0,196 | 2,81 GB |
| 50 | 100 | 3,40 | 219,3 | 248,0 | 0,219 | 2,81 GB |

Ajustando el tiempo por imagen a una parte fija más una parte proporcional al número de pasos, obtengo unos 76 ms
fijos, que corresponden casi por completo al decodificador del VAE, y unos 4,4 ms por paso. Con 20 pasos, el
decodificador supone casi la mitad del tiempo de generación. También probé a agrupar las dos pasadas de la guidance
en un único lote del doble de tamaño, sin mejora (6,05 y 6,00 img/s), porque con lotes de 50 imágenes la T4 ya está
saturada.

### Diagnóstico de run01

- **El VAE no era el límite.** Sus reconstrucciones conservan núcleos, cromatina y hematíes (`vae_recon.png`).
- **El número de pasos de generación tampoco.** Con 20 y 50 pasos las imágenes son prácticamente iguales
  (`sweep_sampler_run01.png`). La guidance sí influye: con 2 las estructuras se definen mejor que con 1, y con 3
  apenas cambian.
- **El generador aprendía la disposición espacial de cada patrón, pero no la textura fina.** La precision era muy baja,
  es decir, InceptionV3 consideraba no realista la gran mayoría de las imágenes.
- **El FID por clase está muy sesgado con pocas muestras.** Incluso el techo del VAE obtiene entre 57 y 73 por clase
  con 200 imágenes, y 130 en el micropapilar con 66. El objetivo de FID inferior a 25 por clase no es alcanzable con
  200 imágenes, ni siquiera con imágenes perfectas.
- **No había memorización** (DCR superior a 1 en todas las clases), aunque, junto a la precision tan baja, ese DCR
  indicaba que las imágenes caían fuera de la distribución real.

## 3. Causa del límite de run01: el aumento de datos en el espacio latente

En run01, siete de cada ocho latentes de entrenamiento estaban girados o volteados, suponiendo que equivale a girar la
imagen. Lo comprobé con `vae_recon.py --compare_aug`, aplicando a 866 parches reales de evaluación la misma
transformación de dos maneras:

| Global | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR |
|---|---|---|---|---|---|
| Girar la imagen y después codificar | 33,2 | 15,5 | 0,742 | 0,732 | 1,05 |
| Codificar y después girar el latente (run01) | **237,1** | **266,0** | 0,037 | 0,042 | 1,37 |
| run01, 60.000 pasos | 216,2 | 245,5 | 0,080 | 0,196 | 1,33 |

**Los propios parches reales, con el latente girado, obtienen peor FID que el modelo run01.** El VAE no es equivariante
a los giros, y su decodificador convierte esos latentes en texturas con vetas azules y blancas
(`vae_recon_aug.png`, tercera fila de cada clase), el mismo aspecto que tenían las muestras de run01. El generador
había aprendido bien una distribución de entrenamiento que ya estaba degradada. Por eso la calidad de run01 estaba
limitada por el aumento de datos, y no por el modelo ni por el tiempo de entrenamiento, y doblar los pasos apenas la
mejoró.

## 4. run02: aumento de datos corregido

En run02 (`configs/run02.yaml`) codifiqué las ocho orientaciones de cada parche girando la imagen (192.304 latentes,
3,15 GB en la memoria de la GPU), normalicé los latentes por canal y utilicé desde el principio el muestreo
logit-normal y la bajada lineal de la tasa de aprendizaje de 10⁻⁴ a 10⁻⁵ a partir del paso 30.000. Lo entrené 60.000
pasos con lotes de 64.

### Calidad global (1.000 imágenes generadas frente a 26.259 reales, guidance 2)

| Modelo | Pasos ODE | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | Density | Coverage | DCR (≈1) |
|---|---|---|---|---|---|---|---|---|
| run01 | 20 | 216,2 | 245,5 | 0,080 | 0,196 | 0,033 | 0,013 | 1,33 |
| **run02** | 10 | 71,9 | 76,9 | 0,492 | 0,368 | 0,272 | 0,091 | 1,05 |
| **run02** | 20 | 52,4 | 48,6 | 0,611 | 0,514 | 0,433 | 0,148 | 1,03 |
| **run02** | **50** | **46,0** | **39,2** | **0,631** | **0,554** | 0,477 | 0,165 | **1,02** |
| Techo del VAE (imagen girada y codificada, 866 imágenes) | — | 33,2 | 15,5 | 0,742 | 0,732 | 0,571 | 0,175 | 1,05 |
| Objetivo del enunciado | — | < 25 | — | > 0,75 | > 0,65 | — | — | ≈ 1 |

Con 20 pasos de generación, run02 obtiene un FID cuatro veces menor que run01 y un KID cinco veces menor, multiplica
la precision por 7,6 y el recall por 2,6, y su DCR se acerca a 1. El modelo, el número de pasos de entrenamiento y la
GPU son los mismos, de modo que la diferencia se debe al aumento de datos y, en menor medida, a la normalización por
canal.

### Por clase (50 pasos; entre paréntesis, con 20 pasos)

| Clase | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ | DCR | FID techo VAE |
|---|---|---|---|---|---|---|
| Lepídico | 63,8 (65,5) | 26,0 (27,9) | 0,650 (0,595) | 0,689 (0,626) | 1,04 | 71,8 |
| Acinar | 76,0 (80,9) | 44,0 (53,5) | 0,555 (0,560) | 0,478 (0,433) | 1,00 | 61,1 |
| Papilar | 75,2 (80,4) | 44,0 (51,6) | 0,470 (0,495) | 0,530 (0,516) | 0,96 | 73,6 |
| Micropapilar | 74,9 (83,1) | 40,5 (55,5) | 0,650 (0,630) | 0,663 (0,561) | 0,96 | 130,9* |
| Sólido | 64,5 (70,2) | 38,6 (48,5) | 0,565 (0,555) | 0,548 (0,515) | 1,00 | 55,5 |

\* El techo del micropapilar se calculó con 66 imágenes y no es comparable con las 200 generadas.

- **El FID por clase está prácticamente en el mínimo que permite el tamaño de muestra.** El techo del VAE ya obtiene
  entre 55 y 74 con 200 imágenes. El KID sí muestra margen de mejora (entre 26 y 44 frente a entre 13 y 26).
- **El micropapilar**, la clase más escasa, obtiene de los mejores valores de precision y recall y un DCR de 0,96, sin
  colapso ni copia de los datos de entrenamiento.
- **El acinar y el papilar** son las clases con menor precision. Son los patrones más difíciles de distinguir, también
  para ANORAK, y su arquitectura apenas cabe en 256 píxeles.
- **La pérdida final** (alrededor de 1,30) no es comparable con la de run01, porque la normalización de los latentes y
  el muestreo logit-normal cambian su escala.

### Profiling de run02

| Pasos ODE | img/s | VRAM pico en el muestreo |
|---|---|---|
| 10 | 7,49 | 2,81 GB |
| 20 | 5,56 | 2,81 GB |
| 50 | 3,15 | 2,81 GB |

- **Con run02 sí compensa dar más pasos.** De 20 a 50 pasos, el FID baja de 52,4 a 46,0 y el KID de 48,6 a 39,2, a
  cambio de una generación 1,8 veces más lenta. En run01 no había diferencia porque la calidad estaba limitada por el
  aumento de datos y no por la discretización de la ecuación diferencial. Como el enunciado prioriza la calidad,
  generé la galería final con 50 pasos.
- El tiempo por imagen se descompone en unos 88 ms fijos (decodificador del VAE) y unos 4,6 ms por paso.
- El muestreo es un 7 % más lento que en run01 (5,56 frente a 6,00 img/s con 20 pasos) con el mismo código. Lo
  atribuyo a la variabilidad entre las T4 de Kaggle y de Colab, no al modelo.
- El entrenamiento tardó 0,455 s por paso (141 img/s) con un pico de 8,21 GB de VRAM, unos 2 GB más que run01 por el
  banco de latentes con ocho orientaciones. Los 60.000 pasos duraron 455 minutos en una sola ejecución en segundo
  plano, y la codificación de las ocho orientaciones, 106 minutos (30 img/s).
- En total, run02 costó unas 10 horas de T4: 1,8 de codificación, 7,6 de entrenamiento y 0,6 de evaluación.

## 5. Profiling del entrenamiento

| Versión | s/paso (64 imágenes) | img/s | VRAM pico | Cambio |
|---|---|---|---|---|
| Inicial | 2,47 | ~26 | 12,8 GB | VAE dentro del bucle, lectura de PNG desde disco y cuDNN determinista |
| Latentes en GPU (32 × 2 acumulaciones) | 0,48 | 130 | 5,0 GB | Codificación única, autoajuste de cuDNN y pérdida acumulada en GPU |
| Latentes en GPU (64 × 1) | 0,45 | 141-143 | 6,2 GB | Sin acumulación de gradientes |
| run02, ocho orientaciones en GPU | 0,455 | 141 | 8,2 GB | Banco de latentes ocho veces mayor |

El entrenamiento pasó a ser unas 5,4 veces más rápido con la mitad de memoria. Al principio atribuí la lentitud de
la codificación a la lectura de imágenes con las dos CPU de Colab. En run02 cada imagen se lee una sola vez y se
codifica ocho veces en la GPU, y la velocidad fue la misma (192.304 codificaciones en 6.374 s, 30 img/s), de modo que
**el cuello de botella era el codificador del VAE**. Eso explica también la versión inicial, en la que codificar 64
imágenes por paso costaba unos 2,1 de los 2,47 segundos. La aceleración se debe sobre todo a haber sacado el VAE del
bucle de entrenamiento.

En una T4, a 256 píxeles, el codificador del VAE procesa unas 30 img/s y el decodificador unas 13 img/s. Ambos son
mucho más lentos que el UNet en el espacio latente.
