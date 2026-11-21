"""Convierte ANORAK (imágenes grandes + máscaras .mat píxel a píxel) en parches 256x256 "puros".

Estructura de entrada (descarga de figshare 10016027):
    data/raw/LUAD/anorakGradingData/10016027/trainset/image/<id>.png|.jpg
    data/raw/LUAD/anorakGradingData/10016027/trainset/mask/<id>.mat

Salida:
    data/processed/train/<clase>/*.png
    data/processed/holdout/<clase>/*.png
    data/processed/patches_index.csv   (trazabilidad: imagen origen, coordenadas, pureza)

Decisiones de diseño (explicarlas en el informe):
  * Parche "puro": ≥ `min_purity` de sus píxeles pertenecen a UN mismo patrón (por defecto 0.9).
  * El split train/holdout se hace POR IMAGEN, no por parche: parches vecinos de la misma imagen
    se parecen mucho, y si cayeran en ambos lados el FID y el DCR saldrían falsamente buenos (fuga de datos).
  * `--downscale 2` si las imágenes están a 40x (0.25 µm/px) para llevarlas a 20x (0.5 µm/px), como pide el enunciado.

Uso:
    # 1) Ver qué hay dentro de las máscaras (valores, claves, tamaños) -> fijar LABEL_MAP
    python scripts/prepare_data.py --inspect
    # 2) Generar los parches
    python scripts/prepare_data.py
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from luad_gen import CLASSES  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
DEFAULT_RAW = "data/raw/LUAD/anorakGradingData/10016027/trainset"

# Valor de la máscara -> clase. ⚠️ PENDIENTE DE CONFIRMAR con `--inspect` y el README del dataset.
# Los valores que no aparecen aquí (fondo, no tumoral, cribiforme...) se ignoran.
LABEL_MAP: dict[int, str] = {
    # 1: "lepidic",
    # 2: "acinar",
    # 3: "papillary",
    # 4: "micropapillary",
    # 5: "solid",
}


# ----------------------------------------------------------------------------- lectura
def load_mask(path: Path) -> np.ndarray:
    """Devuelve una máscara 2D de enteros. Soporta .mat v5 (scipy) y v7.3 (HDF5)."""
    try:
        import scipy.io as sio

        d = {k: v for k, v in sio.loadmat(path).items() if not k.startswith("__")}
    except NotImplementedError:  # .mat v7.3
        import h5py

        with h5py.File(path, "r") as f:
            d = {k: np.array(f[k]).T for k in f.keys()}
    arrays = [v for v in d.values() if isinstance(v, np.ndarray) and v.ndim >= 2]
    if not arrays:
        raise ValueError(f"{path.name}: no hay arrays 2D. Claves: {list(d)}")
    m = max(arrays, key=lambda a: a.size)
    if m.ndim == 3:  # one-hot HxWxC -> índice de clase
        m = m.argmax(-1) if m.shape[-1] < m.shape[0] else m.argmax(0)
    return m.astype(np.int64)


def pairs(raw: Path):
    imgs = {p.stem: p for p in (raw / "image").iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif"}}
    masks = {p.stem: p for p in (raw / "mask").glob("*.mat")}
    common = sorted(imgs.keys() & masks.keys())
    if len(common) != len(imgs):
        print(f"Aviso: {len(imgs)} imágenes, {len(masks)} máscaras, {len(common)} emparejadas por nombre.")
    return [(imgs[k], masks[k]) for k in common]


# ----------------------------------------------------------------------------- inspección
def inspect(raw: Path, n: int = 15):
    import scipy.io as sio

    ps = pairs(raw)
    print(f"Pares imagen/máscara: {len(ps)}\n")
    p_img, p_mask = ps[0]
    try:
        d = sio.loadmat(p_mask)
        print(f"Claves en {p_mask.name}:")
        for k, v in d.items():
            if not k.startswith("__"):
                print(f"   {k}: {type(v).__name__} {getattr(v, 'shape', '')} {getattr(v, 'dtype', '')}")
    except NotImplementedError:
        print(f"{p_mask.name} es .mat v7.3 (HDF5)")

    sizes, px = Counter(), Counter()
    for p_img, p_mask in random.Random(0).sample(ps, min(n, len(ps))):
        im = Image.open(p_img)
        m = load_mask(p_mask)
        sizes[(im.size, m.shape[::-1])] += 1
        vals, cnt = np.unique(m, return_counts=True)
        px.update(dict(zip(vals.tolist(), cnt.tolist())))
    print("\nTamaños (imagen WxH, máscara WxH) en la muestra:")
    for k, v in sizes.most_common():
        print(f"   {k}  x{v}")
    tot = sum(px.values())
    print(f"\nValores de máscara en {min(n, len(ps))} imágenes (valor: % píxeles):")
    for v, c in sorted(px.items()):
        print(f"   {v:>4}: {100 * c / tot:6.2f} %")
    print("\n-> Con esto y el README/MetaData del dataset rellenamos LABEL_MAP.")


# ----------------------------------------------------------------------------- recorte
def extract(img_p: Path, mask_p: Path, patch: int, stride: int, min_purity: float, downscale: int):
    im = Image.open(img_p).convert("RGB")
    m = load_mask(mask_p)
    if (m.shape[1], m.shape[0]) != im.size:
        m = np.array(Image.fromarray(m.astype(np.int32)).resize(im.size, Image.NEAREST))
    if downscale > 1:
        im = im.resize((im.width // downscale, im.height // downscale), Image.LANCZOS)
        m = np.array(Image.fromarray(m.astype(np.int32)).resize(im.size, Image.NEAREST))
    arr = np.asarray(im)
    H, W = m.shape
    for y in range(0, H - patch + 1, stride):
        for x in range(0, W - patch + 1, stride):
            win = m[y:y + patch, x:x + patch]
            vals, cnt = np.unique(win, return_counts=True)
            i = cnt.argmax()
            label, purity = int(vals[i]), cnt[i] / win.size
            if label in LABEL_MAP and purity >= min_purity:
                yield LABEL_MAP[label], x, y, purity, arr[y:y + patch, x:x + patch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128, help="128 = solapamiento del 50%%")
    ap.add_argument("--min_purity", type=float, default=0.9)
    ap.add_argument("--downscale", type=int, default=1)
    ap.add_argument("--holdout", type=float, default=0.1, help="fracción de IMÁGENES reservadas")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    raw = Path(args.raw)

    if args.inspect:
        return inspect(raw)
    if not LABEL_MAP:
        sys.exit("LABEL_MAP está vacío: ejecuta primero --inspect y rellénalo en este script.")

    ps = pairs(raw)
    rng = random.Random(args.seed)
    rng.shuffle(ps)
    n_h = max(1, int(len(ps) * args.holdout))
    split_of = {img.stem: ("holdout" if i < n_h else "train") for i, (img, _) in enumerate(ps)}

    out = Path(args.out)
    for s in ("train", "holdout"):
        for c in CLASSES:
            (out / s / c).mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    with open(out / "patches_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clase", "archivo", "imagen_origen", "x", "y", "pureza"])
        for k, (img_p, mask_p) in enumerate(ps, 1):
            s = split_of[img_p.stem]
            for cls, x, y, pur, tile in extract(img_p, mask_p, args.patch, args.stride, args.min_purity, args.downscale):
                name = f"{img_p.stem}_{x}_{y}.png"
                Image.fromarray(tile).save(out / s / cls / name)
                w.writerow([s, cls, name, img_p.name, x, y, f"{pur:.3f}"])
                counts[s][cls] += 1
            if k % 50 == 0:
                print(f"{k}/{len(ps)} imágenes procesadas")

    print(f"\n{'clase':15s} {'train':>8s} {'holdout':>8s}")
    for c in CLASSES:
        print(f"{c:15s} {counts['train'][c]:8d} {counts['holdout'][c]:8d}")


if __name__ == "__main__":
    main()
