"""Convierte ANORAK (imágenes grandes + máscaras .mat píxel a píxel) en parches 256x256 "puros".

Estructura de entrada (descarga de figshare 10016027):
    data/raw/LUAD/anorakGradingData/10016027/trainset/image/<id>.png|.jpg
    data/raw/LUAD/anorakGradingData/10016027/trainset/mask/<id>.mat

Salida:
    data/processed/train/<clase>/*.png
    data/processed/holdout/<clase>/*.png
    data/processed/patches_index.csv   (trazabilidad: imagen origen, coordenadas, pureza, cobertura)

Decisiones de diseño (explicarlas en el informe):
  * Las anotaciones de ANORAK son DISPERSAS y CEÑIDAS al epitelio: el patólogo rodea solo algunos
    grupos de células, y el espacio aéreo de alrededor (clave para reconocer micropapilar o lepídico)
    queda como 0. Por eso un parche se acepta si:
      - cobertura = píxeles anotados / píxeles del parche ≥ `min_coverage` (0.3 por defecto), y
      - pureza    = píxeles del patrón mayoritario / píxeles ANOTADOS ≥ `min_purity` (0.9).
    Exigir el 90 % del parche entero dejaba fuera el contexto y casi todos los parches lepídicos.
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

# Valor de la máscara -> clase.
# Fuente: repositorio oficial de ANORAK (github.com/xi11/AIgrading, inference_slide/ss1_final.py y
# predict_gp.py): 0 fondo, 1 cribiforme, 2 micropapilar, 3 sólido, 4 papilar, 5 acinar, 6 lepídico.
# Esa tabla es la de la SALIDA del modelo; se asume que las máscaras de entrenamiento usan la misma.
# Verificado visualmente con `--overlay` sobre regiones reales: el 2 son grupos flotantes sin eje
# (micropapilar), el 4 estructuras ramificadas con eje fibrovascular (papilar), el 1 nidos con luces
# "perforadas" (cribiforme) y el 5 glándulas con luz (acinar). 0 = no anotado (fondo, estroma o tumor sin rodear).
# 0 (fondo / no tumoral) y 1 (cribiforme, no es uno de los 5 patrones del enunciado) se ignoran.
LABEL_MAP: dict[int, str] = {
    2: "micropapillary",
    3: "solid",
    4: "papillary",
    5: "acinar",
    6: "lepidic",
}
# Sin tildes: la fuente por defecto de Pillow no las dibuja.
ALL_VALUES_HINT = {0: "fondo?", 1: "cribiforme?", 2: "micropapilar?", 3: "solido?",
                   4: "papilar?", 5: "acinar?", 6: "lepidico?"}
# Colores del repositorio oficial de ANORAK (RGB), para las superposiciones.
VALUE_COLORS = {1: (0, 255, 255), 2: (255, 0, 255), 3: (136, 0, 0), 4: (255, 255, 0),
                5: (255, 0, 0), 6: (0, 0, 255)}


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


def patch_label(win: np.ndarray, min_coverage: float, min_purity: float):
    """(valor, pureza, cobertura) si el parche es aceptable; None si no.

    La pureza se mide sobre los píxeles ANOTADOS (≠ 0), así el parche conserva su contexto
    (espacio aéreo, estroma) sin mezclar dos patrones distintos.
    """
    annotated = win[win != 0]
    coverage = annotated.size / win.size
    if coverage < min_coverage:
        return None
    vals, cnt = np.unique(annotated, return_counts=True)
    i = cnt.argmax()
    purity = cnt[i] / annotated.size
    if purity < min_purity:
        return None
    return int(vals[i]), float(purity), float(coverage)


# ----------------------------------------------------------------------------- verificación visual
def preview(raw: Path, out_png: Path, per_value: int = 8, patch: int = 256, seed: int = 0,
            min_coverage: float = 0.3, min_purity: float = 0.9):
    """Lámina con `per_value` parches de cada valor anotado (1-6), con el MISMO criterio que el recorte.

    Sirve para comprobar a ojo qué patrón es cada número antes de fiarse de LABEL_MAP.
    """
    from PIL import ImageDraw

    rng = random.Random(seed)
    ps = pairs(raw)
    rng.shuffle(ps)
    found: dict[int, list[np.ndarray]] = defaultdict(list)
    per_img: Counter = Counter()
    for img_p, mask_p in ps:
        m = load_mask(mask_p)
        arr = None
        H, W = m.shape
        for y in range(0, H - patch + 1, patch):
            for x in range(0, W - patch + 1, patch):
                win = m[y:y + patch, x:x + patch]
                res = patch_label(win, min_coverage, min_purity)
                if res is None:
                    continue
                v = res[0]
                # como mucho 1 parche por imagen y valor, para ver variedad
                if len(found[v]) >= per_value or per_img[(v, img_p.stem)] >= 1:
                    continue
                if arr is None:
                    arr = np.asarray(Image.open(img_p).convert("RGB"))
                found[v].append(arr[y:y + patch, x:x + patch])
                per_img[(v, img_p.stem)] += 1
        if all(len(found[v]) >= per_value for v in range(1, 7)):
            break

    values = sorted(v for v in found if found[v])
    th, label_w = 160, 170
    sheet = Image.new("RGB", (label_w + per_value * th, len(values) * th), "white")
    draw = ImageDraw.Draw(sheet)
    for r, v in enumerate(values):
        draw.text((8, r * th + th // 2 - 14), f"valor {v}\n{ALL_VALUES_HINT.get(v, '')}", fill="black")
        for c, tile in enumerate(found[v][:per_value]):
            sheet.paste(Image.fromarray(tile).resize((th, th)), (label_w + c * th, r * th))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    print(f"Lámina guardada en {out_png}  (parches encontrados por valor: "
          f"{ {v: len(found[v]) for v in values} })")


def overlays(raw: Path, out_dir: Path, n: int = 6, seed: int = 0, max_side: int = 1000):
    """Guarda n regiones completas: original a la izquierda y máscara coloreada encima a la derecha.

    A 256 px solo se ven células; la arquitectura (glándulas, papilas, alvéolos) se aprecia
    mucho mejor viendo la región entera con los contornos de cada patrón.
    """
    from PIL import ImageDraw

    ps = pairs(raw)
    # prioriza regiones con varios patrones distintos para que la comparación sea útil
    rng = random.Random(seed)
    rng.shuffle(ps)
    chosen = []
    for img_p, mask_p in ps:
        m = load_mask(mask_p)
        present = [v for v in np.unique(m).tolist() if v != 0 and (m == v).mean() > 0.03]
        if len(present) >= 2:
            chosen.append((img_p, m, present))
        if len(chosen) >= n:
            break
    out_dir.mkdir(parents=True, exist_ok=True)
    for img_p, m, present in chosen:
        im = Image.open(img_p).convert("RGB")
        scale = min(1.0, max_side / max(im.size))
        size = (int(im.width * scale), int(im.height * scale))
        im = im.resize(size, Image.LANCZOS)
        ms = np.array(Image.fromarray(m.astype(np.uint8)).resize(size, Image.NEAREST))
        color = np.zeros((*ms.shape, 3), np.uint8)
        for v, c in VALUE_COLORS.items():
            color[ms == v] = c
        alpha = np.where(ms > 0, 0.45, 0.0)[..., None]
        over = (np.asarray(im) * (1 - alpha) + color * alpha).astype(np.uint8)
        legend_h = 22 * len(present) + 10
        canvas = Image.new("RGB", (size[0] * 2 + 10, size[1] + legend_h), "white")
        canvas.paste(im, (0, 0))
        canvas.paste(Image.fromarray(over), (size[0] + 10, 0))
        d = ImageDraw.Draw(canvas)
        for i, v in enumerate(present):
            y = size[1] + 5 + 22 * i
            d.rectangle([10, y, 28, y + 16], fill=VALUE_COLORS.get(v, (128, 128, 128)))
            d.text((36, y + 3), f"valor {v} ({ALL_VALUES_HINT.get(v, '')}) {100 * (m == v).mean():.0f}% de la region",
                   fill="black")
        canvas.save(out_dir / f"overlay_{img_p.stem}.jpg", quality=90)
        print(f"{img_p.name}: valores {present}")
    print(f"Superposiciones guardadas en {out_dir}/")


# ----------------------------------------------------------------------------- recorte
def extract(img_p: Path, mask_p: Path, patch: int, stride: int, min_coverage: float, min_purity: float,
            downscale: int):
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
            res = patch_label(win, min_coverage, min_purity)
            if res is not None and res[0] in LABEL_MAP:
                label, purity, coverage = res
                yield LABEL_MAP[label], x, y, purity, coverage, arr[y:y + patch, x:x + patch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--preview", action="store_true", help="lámina de parches por valor de máscara")
    ap.add_argument("--overlay", type=int, default=0, help="guarda N regiones completas con la máscara superpuesta")
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128, help="128 = solapamiento del 50%%")
    ap.add_argument("--min_purity", type=float, default=0.9, help="sobre los píxeles anotados")
    ap.add_argument("--min_coverage", type=float, default=0.3, help="fracción mínima del parche anotada")
    ap.add_argument("--downscale", type=int, default=1)
    ap.add_argument("--holdout", type=float, default=0.1, help="fracción de IMÁGENES reservadas")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    raw = Path(args.raw)

    if args.inspect:
        return inspect(raw)
    if args.preview:
        return preview(raw, Path("report/figures/preview_valores_mascara.png"),
                       min_coverage=args.min_coverage, min_purity=args.min_purity)
    if args.overlay:
        return overlays(raw, Path("report/figures/overlays"), n=args.overlay)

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
    sources: dict[str, set] = defaultdict(set)
    with open(out / "patches_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clase", "archivo", "imagen_origen", "x", "y", "pureza", "cobertura"])
        for k, (img_p, mask_p) in enumerate(ps, 1):
            s = split_of[img_p.stem]
            for cls, x, y, pur, cov, tile in extract(img_p, mask_p, args.patch, args.stride,
                                                     args.min_coverage, args.min_purity, args.downscale):
                name = f"{img_p.stem}_{x}_{y}.png"
                Image.fromarray(tile).save(out / s / cls / name)
                w.writerow([s, cls, name, img_p.name, x, y, f"{pur:.3f}", f"{cov:.3f}"])
                counts[s][cls] += 1
                sources[cls].add(img_p.stem)
            if k % 50 == 0:
                print(f"{k}/{len(ps)} imágenes procesadas")

    print(f"\n{'clase':15s} {'train':>8s} {'holdout':>8s}  {'imgs_origen':>11s}")
    for c in CLASSES:
        print(f"{c:15s} {counts['train'][c]:8d} {counts['holdout'][c]:8d}  {len(sources[c]):11d}")
    print("\nimgs_origen = nº de regiones distintas de las que salen los parches (diversidad real).")


if __name__ == "__main__":
    main()
