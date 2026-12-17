# Guía del proyecto

Este documento resume el contexto, los conceptos y las decisiones de diseño del proyecto. Los resultados
están en [`RESULTADOS.md`](RESULTADOS.md) y la investigación adicional en [`INVESTIGACION.md`](INVESTIGACION.md).

## 1. Objetivo

He entrenado en una GPU un **modelo generativo condicionado** que, dada una etiqueta de patrón (lepídico, acinar,
papilar, micropapilar o sólido), sintetiza **parches de tejido H&E de 256×256 píxeles** realistas, variados y que no
copian los de entrenamiento. Además de la calidad de las imágenes, he medido el **rendimiento en GPU**: velocidad de
entrenamiento y de generación, y memoria utilizada.

La motivación es práctica. Los patrones más agresivos, sobre todo el micropapilar, suponen menos del 5 % de las
muestras de los biobancos, y un generador de este tipo permitiría equilibrar los conjuntos con los que se entrenan
los clasificadores automáticos.

## 2. Contexto clínico

El adenocarcinoma de pulmón (LUAD) supone más del 40 % de los carcinomas de pulmón. Se estudia en láminas teñidas con
hematoxilina y eosina (H&E), en las que los núcleos de las células aparecen en morado y el citoplasma y el estroma en
rosa. El tumor crece siguiendo cinco patrones, que de menor a mayor agresividad son:

| Patrón | Aspecto | Grado |
|---|---|---|
| Lepídico | Células que tapizan las paredes alveolares sin invadirlas | 1 (bajo) |
| Acinar | Glándulas redondeadas con una luz central | 2 |
| Papilar | Estructuras ramificadas con un eje fibrovascular central | 2 |
| Micropapilar | Pequeños grupos de células flotando, sin eje vascular | 3 (alto) |
| Sólido | Láminas compactas de células, sin glándulas | 3 (alto) |

El grado histológico resume cuánto se parece el tumor al tejido normal y, por tanto, lo agresivo que es. La gradación
de la IASLC y la OMS de 2020 asigna grado 3 a cualquier tumor con al menos un 20 % de patrones de alto grado. Bossé
et al. (2023) mostraron que una versión simplificada, que solo cuenta como alto grado el sólido y el micropapilar,
pronostica incluso mejor que la oficial. Por eso he trabajado exactamente con estas cinco clases.

## 3. Relación con el Tema 5: aceleradores

| Concepto del tema | Cómo aparece en el proyecto |
|---|---|
| CPU secuencial frente a GPU con paralelismo SIMD masivo | Entrenar una red generativa consiste casi por completo en convoluciones y productos de matrices, inviables en CPU a esta escala |
| SIMD, *warps* de 32 hilos y *Streaming Multiprocessors* | Cada convolución del UNet se reparte en bloques de hilos entre los SM de la T4 |
| Memoria de la GPU orientada a ancho de banda | El VAE comprime cada parche 48 veces, de modo que todos los datos de entrenamiento caben en la memoria de la GPU |
| Tensor Cores y precisión reducida | Entreno en precisión mixta FP16, que reduce la memoria y aprovecha los Tensor Cores |
| Memoria limitada de la GPU | Decodifico por trozos y vigilo la VRAM pico en cada fase |
| Throughput frente a latencia | Mido las imágenes por segundo al entrenar y al generar, y el compromiso entre pasos de generación y calidad |
| TPU y unidades MXU | Lo menciono como alternativa en el informe |

## 4. Conceptos utilizados

- **Autocodificador variacional (VAE).** Utilizo el VAE de Stable Diffusion, ya entrenado y congelado. Su codificador
  comprime cada parche a un latente de 4×32×32 valores y su decodificador lo convierte de nuevo en imagen. El modelo
  generativo trabaja en ese espacio latente, mucho más barato que el de los píxeles.
- **Flow Matching y Rectified Flow.** La red aprende un campo de velocidades que transporta ruido gaussiano hasta
  latentes reales siguiendo trayectorias rectas. En la recta que une un latente real con un ruido, la velocidad es
  constante, y la red aprende a predecirla. Para generar, parto de ruido y avanzo en unos pocos pasos del método de
  Euler. Aplicar esta idea en el espacio latente se conoce como *Latent Flow Matching* (Dao et al., 2023).
- **Classifier-free guidance.** Durante el entrenamiento oculto la clase en el 10 % de los ejemplos, lo que permite
  combinar al generar la predicción con clase y sin ella para marcar más el patrón pedido.
- **Métricas.** Uso FID y KID (distancia entre las distribuciones de características de InceptionV3 de imágenes reales
  y generadas), *precision* y *recall* (calidad y variedad) y DCR relativo (detecta si el modelo copia los datos de
  entrenamiento).

## 5. Flujo de trabajo

| Paso | Qué hago | Script |
|---|---|---|
| 1 | Inspecciono las máscaras de ANORAK y verifico a qué patrón corresponde cada valor | `prepare_data.py --inspect`, `--preview` y `--overlay` |
| 2 | Recorto parches de 256×256 y separo entrenamiento y evaluación por región | `prepare_data.py` |
| 3 | Codifico los parches con el VAE una sola vez; en run02, las 8 orientaciones de cada imagen | `encode_latents.py` |
| 4 | Hago una prueba corta para medir el tiempo por paso y la VRAM | `train.py --max_steps 300` |
| 5 | Entreno el modelo completo, reanudable si se corta la sesión | `train.py --resume` |
| 6 | Genero la galería de 200 parches por clase | `sample.py` |
| 7 | Evalúo la calidad por clase y global | `evaluate.py` |
| 8 | Mido calidad y velocidad con 10, 20 y 50 pasos de generación | `profile_steps.sh` |
| 9 | Analizo los límites del modelo (techo del VAE, aumento de datos, muestreador) | `vae_recon.py`, `sweep_sampler.py` |

El modelo final (run02) lo entrené en Kaggle con `notebooks/kaggle_run02.ipynb`, que ejecuta todos los pasos en una
sola sesión en segundo plano. La configuración está en `configs/run02.yaml`; `configs/default.yaml` conserva la del
primer modelo (run01) para poder reproducir el diagnóstico.

## 6. Decisiones sobre los datos

| Decisión | Motivo |
|---|---|
| Uso los valores 2 (micropapilar), 3 (sólido), 4 (papilar), 5 (acinar) y 6 (lepídico) y descarto el 0 y el 1 (cribiforme) | Es la correspondencia del código oficial de ANORAK, que verifiqué superponiendo las máscaras sobre las imágenes |
| Considero el valor 0 como "no anotado", no solo como fondo | Las anotaciones son dispersas y siguen el contorno de las células, de modo que también hay tumor sin anotar |
| Acepto un parche si al menos el 30 % está anotado y al menos el 90 % de lo anotado es de un único patrón | Exigir el 90 % de todo el parche eliminaba el lepídico y el espacio aéreo que define al micropapilar |
| Separo entrenamiento y evaluación por región, no por parche | Los parches vecinos se solapan, y repartirlos entre ambos conjuntos inflaría las métricas |
| Muestreo cada clase con probabilidad proporcional a la raíz cuadrada de su tamaño | Con un muestreo uniforme por clase, cada parche micropapilar se repetiría 16 veces más que uno sólido; con la raíz cuadrada, unas 4 veces |
| Calculo FID, KID, precision y recall frente a todos los parches reales de cada clase | El conjunto de evaluación del micropapilar solo tiene 66 parches |
| Añado el KID a las métricas del enunciado | No está sesgado con pocas muestras, a diferencia del FID |

## 7. Decisiones de rendimiento en GPU

La primera versión del entrenamiento tardaba 2,47 s por paso en una T4. Estas son las causas que identifiqué y cómo
las resolví:

| Problema | Solución | Principio |
|---|---|---|
| El VAE codificaba en cada paso las mismas 64 imágenes, unos 2,1 s de los 2,47 s | Codifico una sola vez y mantengo todos los latentes en la memoria de la GPU (`encode_latents.py`) | No repetir cálculos costosos que no cambian |
| Lectura de imágenes desde disco en cada paso | El bucle de entrenamiento ya no accede al disco ni a la CPU | Evitar transferencias CPU-GPU |
| cuDNN en modo determinista | Activo el autoajuste de cuDNN, que elige el algoritmo de convolución más rápido | Ajustar los *kernels* a la GPU concreta |
| Lectura de la pérdida en cada paso | La acumulo en la GPU y la leo cada 50 pasos | Evitar sincronizaciones CPU-GPU |
| Picos de memoria al decodificar | Decodifico por trozos de 8 imágenes | La memoria de la GPU es limitada |
| Las muestras de control salían de una red casi aleatoria | Añado un calentamiento a la media móvil (EMA) de los pesos | Afecta a la calidad, no al rendimiento |

Con estos cambios, el entrenamiento pasó a 0,45 s por paso con la mitad de memoria.

## 8. Elección del modelo

Elegí *Latent Flow Matching* con un UNet condicionado por varios motivos:

- Genera con pocos pasos (de 10 a 50), lo que facilita el análisis de rendimiento en inferencia.
- Trabajar en el espacio latente hace viable el entrenamiento en una GPU T4 de 16 GB.
- La librería `diffusers` proporciona el VAE y el UNet ya probados, de modo que el código propio se centra en los
  datos, el entrenamiento y la evaluación.

Consideré también otras alternativas del enunciado. DDPM necesita más pasos de generación. Un *Diffusion Transformer*
(DiT) suele dar mejor calidad pero requiere más datos y cómputo. StyleGAN2-ADA genera en una sola pasada, pero es más
inestable de entrenar y tiene más riesgo de colapso.
