# Investigación posterior a la entrega (no forma parte de la entrega)

La entrega es la rama `entrega` (paper revisado). Este documento recoge los experimentos para ver si los
objetivos del enunciado son alcanzables con más trabajo.

## Fase 1 (29/11): techo de varios VAE y sesgo de las métricas

Datos completos en `results/fase1/resumen.md`; notebook `notebooks/kaggle_fase1.ipynb` (~70 min de T4).

**VAE.** El VAE de SD3 (16 canales) es claramente el mejor: +5,5 dB de PSNR, techo con FID 27,9, KID 10,0 y
precision 0,92, frente a 32,2, 14,0 y 0,84 del actual. Codifica y decodifica a la misma velocidad.
SD-MSE y SDXL reconstruyen mejor píxel a píxel (más PSNR) pero obtienen peor FID: el PSNR y el FID no miden lo mismo.
Criterio fijado de antemano (FID claramente < 25 y precision > 0,85): SD3 cumple el de precision pero no el de FID.

**Sesgo de las métricas.** Con la misma generación de run02, pasar de 200 a 1.000 imágenes por clase baja el FID
global de 48 a 38 y el FID por clase entre 15 y 30 puntos. El KID no cambia (41,9 frente a 41,8). El KID es la
métrica adecuada para comparar entre experimentos.

**Conclusión.** En KID, run02 está a ~28 puntos de su techo y cambiar a SD3 solo baja el techo ~4 puntos. El
cuello de botella es el generador, no el VAE. Antes de un run03 hay que saber si run02 seguía mejorando.

## Fase 1b (29/11): curva de aprendizaje de run02 y barrido de guidance

Datos en `results/fase1b/`; 500 imágenes por clase y 20 pasos en todos los casos.

| Experimento | FID | KID×1000 | Precision | Recall |
|---|---|---|---|---|
| run02, paso 20.000 | 54,3 | 61,1 | 0,60 | 0,34 |
| run02, paso 40.000 | 48,1 | 52,2 | 0,62 | 0,43 |
| run02, paso 60.000 (guidance 2) | 46,4 | 50,6 | 0,59 | 0,46 |
| guidance 1,5 | 45,6 | 50,0 | 0,61 | 0,48 |
| guidance 3 | 50,0 | 52,6 | 0,61 | 0,47 |
| guidance 4 | 53,5 | 54,6 | 0,61 | 0,48 |

- **Rendimientos decrecientes.** El KID mejora 9 puntos de 20k a 40k pasos y solo 1,6 de 40k a 60k (con el LR ya
  en su mínimo). Entrenar más con la misma receta daría mejoras pequeñas.
- **La precision no se mueve (~0,6)** ni con el entrenamiento ni con la guidance, aunque su techo es 0,84. Eso apunta
  a un defecto sistemático. Candidato: los sintéticos se ven más pálidos. Una primera medida con 20 imágenes de cada
  tipo indica el mismo tono medio pero ~17 % menos contraste de luminosidad y color, sobre todo en el sólido.
- Una guidance algo menor (1,5) es ligeramente mejor que 2, dentro del ruido de la medida.

## Fase 1c (30/11): ¿la precision está limitada por el color? No

Datos en `results/fase1c/` (500 por clase, 20 pasos, guidance 2).

| Galería | FID | KID×1000 | Precision | Recall | DCR |
|---|---|---|---|---|---|
| Original | 46,4 | 50,9 | 0,595 | 0,465 | 1,03 |
| Con corrección de color de Reinhard | 47,0 | 50,7 | 0,542 | 0,524 | 1,04 |

- Con 1.000 parches reales y 500 sintéticos por clase, **el color medio es prácticamente igual** y el contraste de
  los sintéticos solo es algo menor (~7 % en luminosidad). La diferencia de ~17 % de la medida preliminar con 20
  imágenes era ruido de muestra pequeña.
- La corrección **no mejora** FID ni KID y **baja la precision**, a cambio de subir el recall: copiar el color de un
  parche real cualquiera añade variedad, pero a veces un color que no encaja con la estructura del parche.
- **Hipótesis descartada.** El límite de precision no es el color, sino la estructura y la textura fina que el
  generador aún no reproduce del todo (por ejemplo, núcleos menos nítidos y menos hematíes que en los reales).

## Conclusión de la investigación

1. El VAE de SD3 sube el techo, pero el generador está lejos de su propio techo, así que cambiar de VAE ayuda poco.
2. Entrenar más con la misma receta tiene rendimientos decrecientes.
3. La guidance y el color no mueven la precision.
4. El FID por clase con 200 imágenes está muy sesgado; el KID es estable.

Alcanzar los objetivos exigiría cambios de mayor alcance en el generador (un modelo mayor o un DiT, y entrenamientos
mucho más largos), con un coste de GPU y una incertidumbre que no encajan en el plazo. **La entrega se mantiene
(rama `entrega`).** Los puntos 2 y 4 se pueden mencionar en el análisis crítico como resultados adicionales.
