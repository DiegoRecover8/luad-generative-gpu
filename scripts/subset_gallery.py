"""Crea una galería con las N primeras imágenes de cada clase de otra galería (enlaces simbólicos).

Sirve para medir el sesgo de las métricas con el tamaño de muestra: se evalúa la MISMA generación con
200 y con 1.000 imágenes por clase, de modo que la única diferencia es el número de muestras.

Uso:
    python scripts/subset_gallery.py outputs/gallery_n1000 outputs/gallery_n1000_sub200 200
"""
import os
import sys
from pathlib import Path

src, dst, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
for cls in sorted(p for p in src.iterdir() if p.is_dir()):
    out = dst / cls.name
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(cls.glob("*.png"))[:n]:
        link = out / f.name
        if not link.exists():
            os.symlink(f.resolve(), link)
    print(f"{cls.name}: {len(list(out.glob('*.png')))} imágenes")
