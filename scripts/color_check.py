"""Fase 1c (investigación): ¿la precision está limitada por un desplazamiento de color?

En run02 la precision se queda en ~0,6 con cualquier número de pasos de entrenamiento o de muestreo y con
cualquier guidance, y los parches sintéticos se ven más pálidos que los reales. Este script:

  1. Compara por clase la estadística de color de reales y sintéticos en el espacio CIELAB
     (L = luminosidad, a = verde-rojo, b = azul-amarillo; en H&E, a y b recogen el rosa y el morado),
     usando la media y la desviación de cada imagen.
  2. Genera una copia corregida de la galería con la transferencia de color de Reinhard: a cada imagen
     sintética se le ajustan la media y la desviación de L, a y b a las de un parche real de su clase
     elegido al azar (así se conserva la variedad de tinción real en lugar de igualarlo todo a una media).

Después se evalúan ambas galerías con evaluate.py: si la precision sube claramente con la corrección,
el color es (al menos parte de) la causa.

Uso:
    python scripts/color_check.py --real_dir data/processed/train --fake_dir outputs/gal --out outputs/gal_color
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

# --- sRGB <-> CIELAB (iluminante D65), en numpy ------------------------------------------------
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_MINV = np.linalg.inv(_M)
_WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb2lab(rgb: np.ndarray) -> np.ndarray:
    """rgb en [0,1], forma (..., 3) -> lab."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def lab2rgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    lin = np.clip(xyz @ _MINV.T, 0, None)
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1)


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def lab_stats(lab: np.ndarray):
    flat = lab.reshape(-1, 3)
    return flat.mean(0), flat.std(0) + 1e-6


def summarize(stats):
    m = np.array([s[0] for s in stats])
    s = np.array([s[1] for s in stats])
    return {"media_L_a_b": m.mean(0).round(2).tolist(), "desv_media_L_a_b": s.mean(0).round(2).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir", default="data/processed/train")
    ap.add_argument("--fake_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_real", type=int, default=1000, help="parches reales por clase para las estadísticas")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report", default="results/color_check.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    report = {}
    for cdir in sorted(p for p in Path(args.fake_dir).iterdir() if p.is_dir()):
        c = cdir.name
        reals = sorted((Path(args.real_dir) / c).glob("*.png"))
        rng.shuffle(reals)
        real_stats = [lab_stats(rgb2lab(load(p))) for p in reals[: args.n_real]]
        fakes = sorted(cdir.glob("*.png"))
        fake_stats, out_c = [], Path(args.out) / c
        out_c.mkdir(parents=True, exist_ok=True)
        for p in fakes:
            lab = rgb2lab(load(p))
            mu, sd = lab_stats(lab)
            fake_stats.append((mu, sd))
            rmu, rsd = real_stats[rng.randrange(len(real_stats))]  # parche real de referencia al azar
            corr = (lab - mu) / sd * rsd + rmu
            Image.fromarray((lab2rgb(corr) * 255 + 0.5).astype(np.uint8)).save(out_c / p.name)
        report[c] = {"real": summarize(real_stats), "sintetico": summarize(fake_stats),
                     "n_real": len(real_stats), "n_sintetico": len(fakes)}
        r, f = report[c]["real"], report[c]["sintetico"]
        print(f"{c:15s} real L,a,b = {r['media_L_a_b']} (desv {r['desv_media_L_a_b']}) | "
              f"sintético L,a,b = {f['media_L_a_b']} (desv {f['desv_media_L_a_b']})")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Estadísticas -> {args.report} | galería corregida -> {args.out}")


if __name__ == "__main__":
    main()
