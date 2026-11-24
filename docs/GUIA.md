# Guía del proyecto: qué es, qué hay que saber y cómo hacerlo

## 1. El problema en una frase

Entrenar en **GPU** un **modelo generativo condicionado** que, dada una etiqueta (lepídico, acinar,
papilar, micropapilar o sólido), **invente parches de tejido H&E de 256×256** que parezcan reales,
sin copiar los de entrenamiento. Después hay que **medir la calidad** (4 métricas) y **medir el
rendimiento en GPU** (img/s y VRAM).

**¿Para qué sirve?** Los patrones más letales (micropapilar) son menos del 5 % de los biobancos.
Con datos sintéticos se pueden **rebalancear** los datasets y entrenar mejores clasificadores.

## 2. Contexto clínico (lo justo para explicarlo)

- El **LUAD** (adenocarcinoma de pulmón) es más del 40 % de los carcinomas de pulmón.
- Se estudia en láminas teñidas con **Hematoxilina-Eosina (H&E)**: los núcleos salen morados y el estroma rosa.
- Hay **5 patrones de crecimiento**, de menos a más agresivo:

| Patrón | Aspecto | Grado |
|---|---|---|
| Lepídico | Células tapizando las paredes alveolares, sin invadir | 1 (bajo) |
| Acinar | Glándulas redondas con una luz central | 2 |
| Papilar | "Dedos" ramificados con un eje fibrovascular central | 2 |
| Micropapilar | Pequeños grupos de células flotando, **sin** eje vascular | 3 (alto) |
| Sólido | Láminas compactas de células, sin glándulas | 3 (alto) |

- **Gradación IASLC/OMS 2020:** con **≥ 20 % de sólido + micropapilar** el tumor pasa directamente a **Grado 3**.
  El paper que nos han dado (Bossé et al., 2023) muestra que una versión **simplificada** (s-GS),
  que solo suma sólido + micropapilar y deja fuera los patrones glandulares complejos (cribiforme o glándulas fusionadas),
  pronostica **mejor** que la oficial (I-GS). Esto **justifica** que generemos exactamente esas 5 clases:
  con ellas basta para gradar.

## 3. Conexión con la teoría del Tema 5 (lo que más valorará el profesor)

| Concepto del tema | Dónde aparece en la práctica |
|---|---|
| CPU secuencial frente a GPU SIMD masiva | Entrenar una red generativa es casi todo productos de matrices y convoluciones, que en CPU serían inviables |
| **SIMD / warps de 32 hilos / SM** | Cada convolución del UNet se reparte en bloques de hilos por los SM. Por eso conviene usar batch sizes y canales múltiplos de 8 o 32 |
| **Memoria de la GPU: ancho de banda > latencia** | El VAE comprime 256×256×3 a 32×32×4 (48 veces menos datos), así que movemos menos memoria y cabemos en 16 GB |
| **Tensor Cores / MXU (TPU)**, fp16 | *Mixed precision* (fp16/bf16): la mitad de VRAM y unas 2 veces más throughput |
| Memoria limitada de la GPU ("Low memory") | *Gradient accumulation* para simular un batch de 64-128 |
| Throughput frente a latencia | Métrica de **img/s** en el muestreo; menos pasos de ODE dan más img/s |
| TPU (VM de TPU, JAX/Flax) | Se puede comentar como alternativa en el informe (el enunciado acepta JAX) |

## 4. Conocimientos previos que necesitas

1. **Python + PyTorch básico:** tensores, `Dataset`/`DataLoader`, bucle de entrenamiento y `.to("cuda")`.
2. **Redes convolucionales y UNet** (encoder-decoder con *skip connections*).
3. **Modelos generativos:**
   - *Difusión (DDPM):* se añade ruido poco a poco y la red aprende a quitarlo.
   - *Flow Matching / Rectified Flow:* la red aprende la velocidad `v = ruido − imagen` en la línea recta
     entre la imagen y el ruido. Para generar se integra una ODE con 10-20 pasos de Euler. **Es lo que usamos.**
   - *Latent diffusion:* todo lo anterior se hace en el espacio latente de un **VAE** preentrenado.
   - *Classifier-free guidance (CFG):* se entrena a veces sin la etiqueta. Al generar se mezcla
     `v = v_sin_clase + w·(v_con_clase − v_sin_clase)` para reforzar el patrón pedido.
4. **Métricas:** FID (distancia entre gaussianas de embeddings Inception), precision/recall de
   variedad (k vecinos más cercanos) y DCR (distancia al vecino más cercano del set de entrenamiento).
5. **GPU en la práctica:** Google Colab (T4 de 16 GB gratis, A100 de pago), `nvidia-smi`, AMP, EMA y
   `torch.cuda.max_memory_allocated()`.

## 5. Pasos a realizar

| # | Paso | Script | Resultado |
|---|---|---|---|
| 0 | Montar el entorno (Colab con GPU + clonar repo + `pip install -r requirements.txt`) | `notebooks/colab_runner.ipynb` | GPU visible |
| 1 | Explorar el dataset: cuántos parches hay por clase, ver ejemplos y comprobar el desbalanceo | notebook | Figura para el informe |
| 2 | Preparar los datos en `train/` y `holdout/` (90/10 estratificado, semilla fija) | `scripts/prepare_data.py` | `data/processed/` |
| 3 | Codificar los parches con el VAE **una sola vez** (los latentes caben en la GPU) | `scripts/encode_latents.py` | `data/latents_train.pt` |
| 4 | Prueba rápida de 300 pasos para medir s/paso y VRAM | `train.py --max_steps 300` | Muestras y `train_profile.txt` |
| 5 | Entrenamiento completo (se reanuda con `--resume` si Colab se corta) | `scripts/train.py` | Pesos EMA + `train_log.csv` |
| 5 | Generar la galería de 200 parches × 5 clases = 1.000 imágenes | `scripts/sample.py` | `outputs/gallery/` |
| 6 | Evaluar FID (por clase y global), precision, recall y DCR | `scripts/evaluate.py` | `results/metrics.csv` |
| 7 | Profiling: img/s y VRAM con 10, 20 y 50 pasos, y fp32 frente a fp16 | `scripts/profile_steps.sh` | Tabla calidad/velocidad |
| 8 | Subir pesos y galería (Drive o Hugging Face Hub) y poner los enlaces en el README | — | Enlaces |
| 9 | Escribir el informe de 4-6 páginas en formato paper | `report/` | PDF |

## 6. Qué se entrega (según el enunciado)

1. **Repositorio:** código reproducible con semilla fija (este repo).
2. **Checkpoints:** enlace de descarga de los pesos del generador.
3. **Galería:** 200 parches por patrón (1.000 imágenes) en un `.zip` enlazado.
4. **Informe técnico de 4-6 páginas** en formato paper, con una **tabla multiaxial** (FID, precision, recall
   y DCR por clase, más img/s y VRAM) y un análisis crítico.

**Ponderación:** fidelidad estadística y de variedad 65 %, rigor y reproducibilidad 20 %, profiling GPU 15 %.
Ojo: *"un generador rápido que sintetice ruido suspende"*. La calidad va primero.

## 7. Objetivos de las métricas

| Métrica | Objetivo |
|---|---|
| FID | < 25 notable, < 15 excelente (menor es mejor) |
| Precision | > 0.75 (mayor es mejor) |
| Recall | > 0.65 (mayor es mejor) |
| DCR relativo | ≈ 1.0 (si se acerca a 0, el modelo está memorizando) |
| VRAM pico | Que quepa con holgura en 16 GB |

## 8. Por qué esta arquitectura (para defenderla)

Elegimos **Latent Flow Matching con UNet condicionado** porque:
- El enunciado lo presenta como *estado del arte*: inferencia en 10-20 pasos y, por tanto, buen profiling.
- Trabajar en espacio latente reduce mucho el coste y hace viable entrenar en una T4 de Colab.
- La librería `diffusers` da el VAE y el UNet ya probados, así que nuestro código se centra en lo importante.
- Alternativas para comentar en el informe: DDPM (más pasos y más lento), DiT (mejor, pero necesita más
  datos y más GPU) y StyleGAN2-ADA (muy rápido, pero más inestable y con riesgo de *mode collapse*).

## 9. Decisiones sobre los datos (para el informe)

| Decisión | Motivo |
|---|---|
| Etiquetas: 2 micropapilar, 3 sólido, 4 papilar, 5 acinar, 6 lepídico; se descartan 0 y 1 (cribiforme) | Tabla del repositorio oficial de ANORAK, verificada visualmente con `--overlay` |
| El 0 no es solo fondo: también es tumor **sin anotar** | Las anotaciones son dispersas y ceñidas al epitelio |
| Parche válido: ≥30 % anotado y ≥90 % de lo anotado de un único patrón | Exigir el 90 % del parche entero eliminaba el lepídico (capa fina) y el contexto aéreo que define al micropapilar |
| Split train/holdout **por región**, no por parche | Los parches vecinos solapan: si cayeran en los dos lados habría fuga de datos y métricas falsamente buenas |
| Muestreo ∝ 1/√n por clase | Con 1/n, cada parche micropapilar se vería unas 16 veces más que uno sólido (riesgo de memorizar); con √n, unas 4 veces |
| FID, KID, precision y recall contra train+holdout; DCR con holdout frente a train | El holdout de micropapilar tiene solo 66 parches: el FID sería muy ruidoso. El DCR vigila la copia |
| Se añade KID | Es insesgado con pocas muestras, a diferencia del FID |

Parches obtenidos (train / holdout / regiones de origen): lepídico 4831/406/88 · acinar 5578/662/202 ·
papilar 4256/345/137 · **micropapilar 551/66/87** · sólido 8822/742/113.

## 10. Optimizaciones de GPU tras la primera prueba (para la sección de profiling)

Primera prueba en una T4: **2,47 s/paso**, con la GPU casi siempre esperando. Causas y soluciones:

| Problema | Solución | Concepto del Tema 5 |
|---|---|---|
| El VAE recodificaba 64 imágenes 256×256 en cada paso: ~2,1 s de los 2,47 s (encoder a ~30 img/s) | `encode_latents.py`: se codifica una vez y los latentes (~400 MB) quedan **residentes en la memoria de la GPU** | No repetir cómputo caro e invariante; la GPU se dedica a lo que cambia en cada paso |
| Lectura de PNG desde disco en cada paso | Desaparece: el bucle no toca disco ni CPU | E/S fuera del bucle (no era el cuello principal: medido en run02) |
| `cudnn.deterministic=True` | `deterministic: false` → cuDNN elige el algoritmo de convolución más rápido | Autotuning de *kernels* para la arquitectura concreta |
| `loss.item()` en cada micro-paso | La pérdida se acumula en la GPU y se lee cada 50 pasos | Cada `.item()` es una **sincronización** CPU-GPU que rompe el solapamiento |
| Avisos OOM al decodificar | Decodificación por trozos de 8 | La memoria de la GPU es limitada ("low memory") |
| EMA sin calentamiento (muestras = red aleatoria) | Decay creciente `min(0.9999, (1+t)/(10+t))` | No es de GPU, pero afecta a la calidad |

Comparar s/paso e img/s **antes y después** es un resultado directo para el informe.
