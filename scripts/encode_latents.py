"""Precalcula los latentes del VAE para todos los parches de entrenamiento (se hace UNA vez).

Por qué (sección de profiling del informe):
  En la prueba de humo cada paso tardaba ~2,5 s y la GPU estaba casi todo el tiempo esperando:
    * el VAE volvía a codificar 64 imágenes 256×256 en cada paso (siempre las mismas), y
    * las 2 CPU de Colab tenían que leer y decodificar los PNG.
  Codificando una sola vez, el entrenamiento solo mueve latentes 32×32×4 que caben enteros en la
  memoria de la GPU (~400 MB para 24k parches): desaparece el cuello de botella de E/S y de CPU.

Se guarda la media y la desviación del VAE (no una muestra), así en cada paso se puede volver a
muestrear z = μ + σ·ε, igual que si se codificara de nuevo.

Uso:
    python scripts/encode_latents.py --config configs/default.yaml [--out data/latents_train.pt]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from luad_gen.data import LUADPatches
from luad_gen.model import build_vae
from luad_gen.utils import get_device, load_config, set_seed


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg["data"], cfg["model"]
    out = Path(args.out or dc["latent_cache"])
    set_seed(cfg["seed"])
    device = get_device()

    ds = LUADPatches(Path(dc["processed_dir"]) / "train", dc["classes"], dc["image_size"], augment=False)
    print("Parches por clase:", ds.class_counts())
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=dc["num_workers"],
                    pin_memory=device.type == "cuda")
    vae = build_vae(mc["vae"], device)
    use_fp16 = device.type == "cuda"

    means, stds, labels = [], [], []
    t0 = time.time()
    for x, y in tqdm(dl, desc="codificando"):
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
            dist = vae.encode(x.to(device, non_blocking=True)).latent_dist
        means.append(dist.mean.half().cpu())
        stds.append(dist.std.half().cpu())
        labels.append(y)
    elapsed = time.time() - t0

    bank = {
        "mean": torch.cat(means), "std": torch.cat(stds), "labels": torch.cat(labels),
        "classes": dc["classes"], "latent_scale": mc["latent_scale"], "vae": mc["vae"],
        "files": [str(p.relative_to(ds.root)) for p, _ in ds.samples],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, out)
    mb = (bank["mean"].numel() + bank["std"].numel()) * 2 / 1e6
    print(f"{len(ds)} parches en {elapsed:.0f} s ({len(ds) / elapsed:.0f} img/s) -> {out} ({mb:.0f} MB)")
    if not torch.isfinite(bank["mean"].float()).all():
        sys.exit("ERROR: hay NaN/inf en los latentes (VAE en fp16). Repite con CUDA desactivando autocast.")


if __name__ == "__main__":
    main()
