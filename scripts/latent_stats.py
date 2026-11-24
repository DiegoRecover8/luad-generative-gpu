"""Comprueba la escala de los latentes del VAE sobre NUESTROS datos (H&E), no sobre fotos naturales.

Flow Matching parte de ruido N(0, 1). `latent_scale = 0.18215` es el valor de Stable Diffusion para que
los latentes de fotos naturales tengan desviación ≈ 1. Si en histología la desviación sale muy distinta
de 1, el modelo trabaja con una relación señal/ruido desplazada y suele perder detalle fino.

Uso:
    python scripts/latent_stats.py [--bank data/latents_train.pt]
"""
from __future__ import annotations

import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/latents_train.pt")
    args = ap.parse_args()

    b = torch.load(args.bank, map_location="cpu")
    g = torch.Generator().manual_seed(0)
    mean, std = b["mean"], b["std"]
    if mean.dim() == 5:  # banco con varias orientaciones (run02): se usa una muestra de 4000 parches
        idx = torch.randperm(mean.shape[0], generator=g)[:4000]
        mean, std = mean[idx].flatten(0, 1), std[idx].flatten(0, 1)
    mean, std = mean.float(), std.float()
    z = (mean + std * torch.randn(mean.shape, generator=g)) * b["latent_scale"]  # como en el entrenamiento

    s, m = z.std().item(), z.mean().item()
    print(f"latent_scale actual = {b['latent_scale']}")
    print(f"latentes escalados: media = {m:+.3f}   desviación = {s:.3f}   (ideal ≈ 0 y ≈ 1)")
    print("por canal  media:", [round(v, 3) for v in z.mean(dim=(0, 2, 3)).tolist()])
    print("por canal  desv.:", [round(v, 3) for v in z.std(dim=(0, 2, 3)).tolist()])
    print(f"escala que daría desviación 1: {b['latent_scale'] / s:.5f}")
    if 0.8 <= s <= 1.25:
        print("VEREDICTO: escala adecuada (dentro de 0.8-1.25). Se puede continuar el entrenamiento.")
    else:
        print("VEREDICTO: escala desajustada. Conviene corregir latent_scale y reentrenar desde cero.")


if __name__ == "__main__":
    main()
