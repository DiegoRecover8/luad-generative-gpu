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

## Fase 1b: curva de aprendizaje de run02 y barrido de guidance

Notebook `notebooks/kaggle_fase1b.ipynb` (~75 min de T4). Pendiente de ejecutar.
- Si la calidad sube claramente entre 40k y 60k pasos, entrenar más tiene sentido (run03 con SD3 y más pasos).
- Si está estancada, hacen falta cambios de mayor alcance (modelo más grande o DiT) con poco margen de tiempo.
