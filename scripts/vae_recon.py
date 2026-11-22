"""Techo de calidad del VAE: codifica y decodifica parches REALES del holdout (sin generador).

Pregunta que responde: ¿el emborronado de las muestras viene del VAE o del generador?
  * Si las reconstrucciones ya pierden nitidez en los núcleos, ningún generador que trabaje en este
    espacio latente podrá superarlo -> el límite es el VAE (se podría probar otro VAE o un f=4).
  * Si las reconstrucciones son nítidas, el margen de mejora está en el generador (más pasos, etc.).

Además, el FID de las reconstrucciones frente a los reales es el MEJOR FID alcanzable con este VAE:
una cifra de referencia muy útil para interpretar el FID del modelo en el informe.

Uso:
    python scripts/vae_recon.py --config configs/default.yaml
    python scripts/evaluate.py  --config configs/default.yaml --fake_dir outputs/vae_recon --tag techo_vae
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from luad_gen.data import LUADPatches
from luad_gen.model import build_vae, decode
from luad_gen.utils import get_device, load_config, set_seed


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n_per_class", type=int, default=200, help="como la galería, para comparar FID en igualdad")
    ap.add_argument("--out", default="outputs/vae_recon")
    ap.add_argument("--figure", default="report/figures/vae_recon.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg["data"], cfg["model"]
    set_seed(cfg["seed"])
    device = get_device()
    vae = build_vae(mc["vae"], device)
    use_fp16 = device.type == "cuda"
    out = Path(args.out)

    pairs = []  # (real, recon) de los primeros 4 parches de cada clase para la figura
    for ci, c in enumerate(dc["classes"]):
        ds = LUADPatches(Path(dc["processed_dir"]) / "holdout", [c], dc["image_size"], augment=False)
        g = torch.Generator().manual_seed(cfg["seed"])
        idx = torch.randperm(len(ds), generator=g)[: args.n_per_class].tolist()
        sub = torch.utils.data.Subset(ds, idx)
        (out / c).mkdir(parents=True, exist_ok=True)
        k = 0
        for x, _ in tqdm(DataLoader(sub, batch_size=32, num_workers=dc["num_workers"]), desc=c):
            x = x.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                z = vae.encode(x).latent_dist.mean * mc["latent_scale"]
                rec = decode(vae, z, mc["latent_scale"])
            rec = rec.float() * 0.5 + 0.5
            if k == 0:
                pairs.append((x[:4].float() * 0.5 + 0.5, rec[:4]))
            for img in rec:
                save_image(img, out / c / f"{c}_{k:04d}.png")
                k += 1
        print(f"{c}: {k} reconstrucciones")

    # Figura: por clase, fila de reales y debajo sus reconstrucciones
    rows = [t for real, rec in pairs for t in (real, rec)]
    Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat(rows), args.figure, nrow=4, padding=2, pad_value=1.0)
    print(f"Figura real (fila impar) vs reconstrucción (fila par) por clase -> {args.figure}")


if __name__ == "__main__":
    main()
