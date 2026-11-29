# Fase 1: resumen (Kaggle, Tesla T4, 29/11)

## Techo de cada VAE (reales del holdout reconstruidos, GLOBAL, 866 imágenes)

| VAE | Canales | PSNR (dB) | FID | KID×1000 | Precision | Recall | DCR | Codifica img/s | Decodifica img/s | VRAM |
|---|---|---|---|---|---|---|---|---|---|---|
| sd_ema | 4 | 24.73 | 32.2 | 14.0 | 0.841 | 0.720 | 1.04 | 36.7 | 13.1 | 4.16 GB |
| sd_mse | 4 | 25.55 | 37.3 | 19.8 | 0.792 | 0.716 | 1.06 | 33.8 | 12.3 | 4.17 GB |
| sdxl | 4 | 25.82 | 37.1 | 20.8 | 0.835 | 0.663 | 1.04 | 33.0 | 12.1 | 4.17 GB |
| flux | 16 | — | omitido: repositorio con acceso restringido en Hugging Face |||||||| 
| sd3 | 16 | 30.26 | 27.9 | 10.0 | 0.921 | 0.704 | 1.01 | 33.4 | 12.2 | 4.17 GB |

## Sesgo con el tamaño de muestra (run02, 50 pasos, misma generación)

| Evaluación | Imágenes/clase | FID global | KID×1000 | Precision | Recall |
|---|---|---|---|---|---|
| run02_n200 | 200 | 48.2 | 41.9 | 0.581 | 0.565 |
| run02_n1000 | 1000 | 37.6 | 41.8 | 0.627 | 0.489 |

FID por clase:

| Clase | n=200 | n=1000 |
|---|---|---|
| acinar | 79.4 | 46.8 |
| lepidic | 63.8 | 38.1 |
| micropapillary | 73.4 | 57.9 |
| papillary | 80.4 | 52.7 |
| solid | 67.7 | 41.3 |
