# Investigación adicional

Una vez terminado el modelo final (run02), realicé una serie de experimentos para comprobar si los objetivos del
enunciado eran alcanzables con más trabajo. Ninguno requirió volver a entrenar. Dos de sus resultados aparecen en el
análisis crítico del informe: el sesgo del FID con el tamaño de muestra y la curva de aprendizaje de run02.

La versión entregada es la rama `main`. Los notebooks de estos experimentos son `notebooks/kaggle_fase1.ipynb`,
`kaggle_fase1b.ipynb` y `kaggle_fase1c.ipynb`, y sus resultados están en `results/fase1/`, `results/fase1b/` y
`results/fase1c/`.

## Fase 1: techo de varios VAE y sesgo de las métricas

### Comparación de autocodificadores

Reconstruí los mismos 866 parches reales de evaluación con cinco VAE distintos y evalué las reconstrucciones como si
fueran imágenes generadas.

| VAE | Canales | PSNR | FID ↓ | KID×1000 ↓ | Precision ↑ | Recall ↑ |
|---|---|---|---|---|---|---|
| sd-vae-ft-ema (el utilizado) | 4 | 24,7 dB | 32,2 | 14,0 | 0,84 | 0,72 |
| sd-vae-ft-mse | 4 | 25,6 dB | 37,3 | 19,8 | 0,79 | 0,72 |
| SDXL | 4 | 25,8 dB | 37,1 | 20,8 | 0,84 | 0,66 |
| **Stable Diffusion 3** | **16** | **30,3 dB** | **27,9** | **10,0** | **0,92** | 0,70 |

El VAE de FLUX no se pudo evaluar porque su repositorio exige aceptar previamente unas condiciones de uso.

El VAE de Stable Diffusion 3 es claramente el mejor. Reconstruye con 5,5 dB más de PSNR y obtiene los mejores FID,
KID y precision, con la misma velocidad que el utilizado. Los de SD-MSE y SDXL reconstruyen mejor píxel a píxel que el
utilizado pero obtienen peor FID, lo que muestra que el PSNR y el FID no miden lo mismo. Antes del experimento fijé
como criterio para entrenar un tercer modelo que algún VAE tuviera un techo con FID claramente inferior a 25 y
precision superior a 0,85. El de SD3 cumple la condición de precision, pero no la de FID.

### Sesgo de las métricas con el tamaño de muestra

Generé 1.000 imágenes por clase con run02 y evalué la misma generación de dos formas, con sus 200 primeras imágenes
de cada clase y con las 1.000.

| Evaluación | FID global | KID×1000 | Precision | Recall | FID por clase |
|---|---|---|---|---|---|
| 200 imágenes por clase | 48,2 | 41,9 | 0,58 | 0,57 | entre 64 y 80 |
| 1.000 imágenes por clase | 37,6 | 41,8 | 0,63 | 0,49 | entre 38 y 58 |

Con más imágenes, el FID de cada clase baja entre 15 y 33 puntos, aunque las imágenes son las mismas, mientras que el
KID prácticamente no varía. Por eso utilicé el KID para comparar los experimentos siguientes.

### Conclusión de la fase 1

Medido con el KID, run02 está unos 28 puntos por encima de su techo, y cambiar al VAE de SD3 solo bajaría el techo
unos 4 puntos. El principal límite es el generador, no el autocodificador.

## Fase 1b: curva de aprendizaje de run02 y efecto de la guidance

Evalué con 500 imágenes por clase y 20 pasos los checkpoints intermedios de run02 y distintas escalas de guidance
sobre el modelo final.

| Experimento | FID | KID×1000 | Precision | Recall |
|---|---|---|---|---|
| run02, paso 20.000 | 54,3 | 61,1 | 0,60 | 0,34 |
| run02, paso 40.000 | 48,1 | 52,2 | 0,62 | 0,43 |
| run02, paso 60.000 (guidance 2) | 46,4 | 50,6 | 0,59 | 0,46 |
| Guidance 1,5 | 45,6 | 50,0 | 0,61 | 0,48 |
| Guidance 3 | 50,0 | 52,6 | 0,61 | 0,47 |
| Guidance 4 | 53,5 | 54,6 | 0,61 | 0,48 |

- **El entrenamiento muestra rendimientos decrecientes.** El KID mejora unos 9 puntos entre los pasos 20.000 y 40.000,
  y solo 1,6 entre los pasos 40.000 y 60.000, cuando la tasa de aprendizaje ya estaba en su mínimo. Entrenar más con
  la misma configuración aportaría poco.
- **La precision se mantiene en torno a 0,6** durante todo el entrenamiento y con cualquier guidance, aunque el techo
  del VAE es 0,84. Esto sugería un defecto sistemático. Como las imágenes sintéticas parecían algo más pálidas, una
  primera medida con 20 imágenes de cada tipo apuntaba a un contraste un 17 % menor.
- Una guidance de 1,5 da resultados ligeramente mejores que 2, aunque la diferencia es del orden del ruido de la
  medida.

## Fase 1c: corrección de color

Para comprobar si el color limitaba la precision, comparé el color de reales y sintéticos en el espacio CIELAB y
evalué una copia de la galería corregida con la transferencia de color de Reinhard (`scripts/color_check.py`), que
ajusta la media y la desviación del color de cada imagen sintética a las de un parche real de su clase.

| Galería (500 por clase, 20 pasos) | FID | KID×1000 | Precision | Recall | DCR |
|---|---|---|---|---|---|
| Original | 46,4 | 50,9 | 0,595 | 0,465 | 1,03 |
| Con corrección de color | 47,0 | 50,7 | 0,542 | 0,524 | 1,04 |

- Con 1.000 parches reales y 500 sintéticos por clase, **el color medio es prácticamente igual** y el contraste de los
  sintéticos solo es un 7 % menor en luminosidad. La diferencia del 17 % de la primera medida se debía al tamaño tan
  pequeño de la muestra.
- La corrección **no mejora** el FID ni el KID y **reduce la precision**, aunque sube el recall. Copiar el color de un
  parche real cualquiera añade variedad, pero a veces produce un color que no encaja con la estructura de la imagen.
- **El color no es la causa.** El límite está en la estructura y la textura fina que el generador todavía no reproduce
  del todo, como la nitidez de los núcleos o la presencia de hematíes.

## Conclusiones

1. El VAE de Stable Diffusion 3 eleva el techo de calidad, pero el generador está lejos de su propio techo, de modo que
   cambiar de VAE aportaría poco.
2. Entrenar más con la misma configuración tiene rendimientos decrecientes.
3. Ni la guidance ni la corrección de color mejoran la precision.
4. El FID por clase con 200 imágenes está muy sesgado, mientras que el KID es estable.

Alcanzar los objetivos del enunciado requeriría cambios de mayor alcance en el generador, como un modelo de mayor
capacidad o un *Diffusion Transformer* con entrenamientos mucho más largos. Por su coste en GPU y su incertidumbre, no
encajaban en el plazo de la práctica, de modo que mantuve run02 como modelo final.
