"""Organiza el dataset ANORAK (LUAD) en la estructura que usa el proyecto.

    data/processed/train/<clase>/*.png
    data/processed/holdout/<clase>/*.png

⚠️  PENDIENTE: el formato exacto de tu descarga de ANORAK (carpetas, nombres, máscaras .mat)
    aún no lo hemos visto. Cuando subas el dataset a data/raw/, inspeccionamos su estructura
    y completamos `iter_raw_patches()`. El resto del script (split estratificado y copia) ya funciona.

Uso:
    python scripts/prepare_data.py --raw data/raw --out data/processed
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from luad_gen import CLASSES  # noqa: E402

# Normaliza los nombres que pueda traer el dataset a nuestras 5 clases.
ALIASES = {
    "lepidic": "lepidic", "lepidico": "lepidic",
    "acinar": "acinar",
    "papillary": "papillary", "papilar": "papillary",
    "micropapillary": "micropapillary", "micropapilar": "micropapillary",
    "solid": "solid", "solido": "solid",
}


def iter_raw_patches(raw: Path):
    """Devuelve (ruta_imagen, clase). Versión por defecto: raw/<clase>/*.png (o subcarpetas).

    Si ANORAK viene como imágenes grandes + máscaras .mat, aquí se recortarán parches 256x256
    cuya máscara sea ≥95% de un único patrón (parches "puros").
    """
    for p in raw.rglob("*"):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            continue
        for part in reversed(p.parts[:-1]):
            cls = ALIASES.get(part.lower())
            if cls:
                yield p, cls
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    by_cls: dict[str, list[Path]] = defaultdict(list)
    for p, c in iter_raw_patches(Path(args.raw)):
        by_cls[c].append(p)
    if not by_cls:
        sys.exit("No se encontraron parches. Revisa la estructura de data/raw y adapta iter_raw_patches().")

    rng = random.Random(args.seed)
    for c in CLASSES:
        files = sorted(by_cls.get(c, []))
        rng.shuffle(files)
        n_h = max(1, int(len(files) * args.holdout)) if files else 0
        for split, subset in (("holdout", files[:n_h]), ("train", files[n_h:])):
            d = Path(args.out) / split / c
            d.mkdir(parents=True, exist_ok=True)
            for f in subset:
                shutil.copy2(f, d / f"{f.parent.name}_{f.name}")
        print(f"{c:15s} total={len(files):6d}  train={len(files) - n_h:6d}  holdout={n_h:5d}")


if __name__ == "__main__":
    main()
