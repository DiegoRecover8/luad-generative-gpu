"""Las 4 métricas del enunciado, por clase y global.

  1. FID (clean-fid)              -> menor es mejor  (<25 notable, <15 excelente)
  2. Manifold precision (prdc)    -> mayor es mejor  (>0.75)
  3. Manifold recall   (prdc)     -> mayor es mejor  (>0.65)
  4. DCR relativo                 -> ≈1.0  (si ~0, el modelo está copiando parches de entrenamiento)

DCR relativo = mediana( dist(sintético -> train) ) / mediana( dist(holdout real -> train) )

Uso:
    python scripts/evaluate.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from cleanfid import fid
from prdc import compute_prdc
from sklearn.neighbors import NearestNeighbors

from luad_gen.utils import load_config


def feats(folder: Path) -> np.ndarray:
    # Embeddings InceptionV3 (2048-d), los mismos que usa FID -> métricas coherentes entre sí
    return fid.get_folder_features(str(folder), mode="clean", num_workers=2, verbose=False)


def dcr_ratio(f_train, f_holdout, f_fake) -> float:
    nn = NearestNeighbors(n_neighbors=1).fit(f_train)
    d_fake = nn.kneighbors(f_fake)[0][:, 0]
    d_real = nn.kneighbors(f_holdout)[0][:, 0]
    return float(np.median(d_fake) / np.median(d_real))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fake_dir", default=None)
    ap.add_argument("--tag", default="run01")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ec, classes = cfg["eval"], cfg["data"]["classes"]
    real, train, fake = Path(ec["real_dir"]), Path(ec["train_dir"]), Path(args.fake_dir or ec["fake_dir"])

    rows, all_r, all_t, all_f = [], [], [], []
    for c in classes:
        fr, ft, ff = feats(real / c), feats(train / c), feats(fake / c)
        all_r.append(fr), all_t.append(ft), all_f.append(ff)
        pr = compute_prdc(fr, ff, nearest_k=ec["nearest_k"])
        rows.append({
            "tag": args.tag, "clase": c,
            "FID": fid.compute_fid(str(real / c), str(fake / c), mode="clean", verbose=False),
            "precision": pr["precision"], "recall": pr["recall"],
            "density": pr["density"], "coverage": pr["coverage"],
            "DCR_ratio": dcr_ratio(ft, fr, ff),
        })
        print(rows[-1])

    fr, ft, ff = map(np.concatenate, (all_r, all_t, all_f))
    pr = compute_prdc(fr, ff, nearest_k=ec["nearest_k"])
    # FID global: se calcula con las estadísticas de todos los embeddings juntos
    mu_r, mu_f = fr.mean(0), ff.mean(0)
    s_r, s_f = np.cov(fr, rowvar=False), np.cov(ff, rowvar=False)
    rows.append({
        "tag": args.tag, "clase": "GLOBAL",
        "FID": float(fid.frechet_distance(mu_r, s_r, mu_f, s_f)),
        "precision": pr["precision"], "recall": pr["recall"],
        "density": pr["density"], "coverage": pr["coverage"],
        "DCR_ratio": dcr_ratio(ft, fr, ff),
    })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format="%.3f"))
    out = Path(ec["results_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    main()
