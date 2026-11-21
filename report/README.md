# Informe técnico (4-6 páginas, formato paper)

Esqueleto propuesto (en `main.tex`, compilable en Overleaf):

1. **Abstract**: problema, método, resultado principal (FID, img/s).
2. **Introducción**: LUAD, los 5 patrones, gradación IASLC o simplificada (Bossé et al., 2023) y desbalanceo de biobancos.
3. **Fundamento hardware**: por qué GPU (SIMD, warps, SM, ancho de banda, Tensor Cores) y comparación CPU/GPU/TPU (Tema 5).
4. **Método**: dataset ANORAK y split, VAE latente, UNet condicionado, Flow Matching, CFG, AMP, gradient accumulation y EMA.
5. **Resultados**:
   - Tabla multiaxial: FID, precision, recall y DCR por clase y global.
   - Tabla de profiling: pasos frente a img/s, VRAM y FID.
   - Figura: galería real frente a sintético por clase.
6. **Análisis crítico**: qué clases salen peor y por qué (por ejemplo, micropapilar por tener pocos datos), limitaciones y trabajo futuro.
7. **Conclusiones**.
8. **Referencias**.
