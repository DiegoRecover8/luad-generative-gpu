# Datos

- `raw/`: aquí va el dataset **ANORAK (LUAD)** tal cual se descarga. **No se sube a GitHub** (pesa ~1.8 GB).
- `processed/`: lo genera `scripts/prepare_data.py`:

```
processed/
  train/<clase>/*.png      (≈90 %, para entrenar)
  holdout/<clase>/*.png    (≈10 %, referencia real para FID y DCR; nunca se entrena con él)
```

Clases: `lepidic`, `acinar`, `papillary`, `micropapillary`, `solid`.

En Colab, lo recomendable es subir el `.zip` a Google Drive y descomprimirlo en el disco local de la VM
(`/content`), porque leer miles de PNG directamente desde Drive es muy lento.
