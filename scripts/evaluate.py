"""Las 4 métricas del enunciado (+ KID), por clase y global.

  1. FID (clean-fid)              -> menor es mejor  (<25 notable, <15 excelente)
  2. Manifold precision (prdc)    -> mayor es mejor  (>0.75)
  3. Manifold recall   (prdc)     -> mayor es mejor  (>0.65)
  4. DCR relativo                 -> ≈1.0  (si ~0, el modelo está copiando parches de entrenamiento)
  +  KID (×1000)                  -> menor es mejor; insesgado con pocas muestras (complementa al FID)

Referencias (decisión de diseño, explicarla en el informe):
  * FID/KID/precision/recall comparan lo generado con TODOS los parches reales de la clase
    (train + holdout, `eval.reference: all`). El holdout de micropapilar tiene solo 66 parches y el
    FID con tan pocas muestras está muy sesgado y es inestable. Comparar con el train premiaría
    copiar, pero eso lo vigila precisamente el DCR.
  * DCR relativo = mediana( dist(sintético -> train) ) / mediana( dist(holdout -> train) ).
    Usa el holdout como "lo que se aleja del train un parche real nuevo": ≈1 es lo sano.

Todas las métricas usan los mismos embeddings InceptionV3 (2048-d) de clean-fid.

Uso:
    python scripts/evaluate.py --config configs/default.yaml [--fake_dir outputs/gallery] [--tag run01]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from cleanfid import fid
from prdc import compute_prdc
from sklearn.neighbors import NearestNeighbors

from luad_gen.utils import load_config


_MODEL = None


def _inception():
    """InceptionV3 de clean-fid, cargado una sola vez. `get_folder_features` NO lo construye por sí
    misma: si no se le pasa `model`, falla con "'NoneType' object is not callable"."""
    global _MODEL
    if _MODEL is None:
        import torch
        from cleanfid.features import build_feature_extractor

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _MODEL = (build_feature_extractor("clean", device=dev, use_dataparallel=False), dev)
    return _MODEL


def feats(folder: Path, cache_dir: Path | None = None) -> np.ndarray:
    """Embeddings InceptionV3 de una carpeta. Los de imágenes reales se guardan en caché."""
    if cache_dir is not None:
        files = sorted(p.name for p in folder.iterdir())
        key = hashlib.md5(("|".join(files) + str(folder.resolve())).encode()).hexdigest()[:12]
        f = cache_dir / f"{folder.parent.name}_{folder.name}_{key}.npy"
        if f.exists():
            return np.load(f)
    model, dev = _inception()
    x = fid.get_folder_features(str(folder), model=model, mode="clean", num_workers=2, device=dev,
                                description=f"{folder.parent.name}/{folder.name} ", verbose=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(f, x)
    return x


def fid_from_feats(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    """FID = ||μa − μb||² + Tr(Σa + Σb − 2·(Σa·Σb)^½).

    Implementación propia: `cleanfid.fid.frechet_distance` llama a `scipy.linalg.sqrtm(..., disp=False)`,
    argumento que las versiones recientes de SciPy ya no aceptan.
    """
    from scipy import linalg

    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():  # matriz casi singular: se estabiliza con un pequeño offset
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def kid_from_feats(a: np.ndarray, b: np.ndarray) -> float:
    return float(fid.kernel_distance(a, b)) * 1000


def dcr_ratio(f_train, f_holdout, f_fake) -> float:
    nn = NearestNeighbors(n_neighbors=1).fit(f_train)
    d_fake = nn.kneighbors(f_fake)[0][:, 0]
    d_real = nn.kneighbors(f_holdout)[0][:, 0]
    return float(np.median(d_fake) / np.median(d_real))


def subsample(x: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if len(x) <= n:
        return x
    return x[np.random.default_rng(seed).choice(len(x), n, replace=False)]


def row(tag, clase, f_ref, f_train, f_hold, f_fake, k, max_prdc=10_000):
    # prdc calcula distancias N×N entre reales: con 26k parches serían >5 GB de RAM -> submuestreo fijo
    ref = subsample(f_ref, max_prdc)
    k = max(1, min(k, len(ref) - 2, len(f_fake) - 2))  # prdc necesita más de k+1 muestras por conjunto
    pr = compute_prdc(ref, f_fake, nearest_k=k)
    return {
        "tag": tag, "clase": clase, "n_ref": len(f_ref), "n_fake": len(f_fake),
        "FID": fid_from_feats(f_ref, f_fake), "KIDx1000": kid_from_feats(f_ref, f_fake),
        "precision": float(pr["precision"]), "recall": float(pr["recall"]),
        "density": float(pr["density"]), "coverage": float(pr["coverage"]),
        "DCR_ratio": dcr_ratio(f_train, f_hold, f_fake),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fake_dir", default=None)
    ap.add_argument("--tag", default="run01")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ec, classes = cfg["eval"], cfg["data"]["classes"]
    hold, train, fake = Path(ec["real_dir"]), Path(ec["train_dir"]), Path(args.fake_dir or ec["fake_dir"])
    cache = Path(ec.get("cache_dir", "results/feature_cache"))
    use_all = ec.get("reference", "all") == "all"

    rows, acc = [], {"ref": [], "train": [], "hold": [], "fake": []}
    for c in classes:
        fh, ft, ff = feats(hold / c, cache), feats(train / c, cache), feats(fake / c)
        fref = np.concatenate([ft, fh]) if use_all else fh
        for k, v in zip(acc, (fref, ft, fh, ff)):
            acc[k].append(v)
        rows.append(row(args.tag, c, fref, ft, fh, ff, ec["nearest_k"]))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()})

    g = {k: np.concatenate(v) for k, v in acc.items()}
    rows.append(row(args.tag, "GLOBAL", g["ref"], g["train"], g["hold"], g["fake"], ec["nearest_k"]))

    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format="%.3f"))
    out = Path(ec["results_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    main()
